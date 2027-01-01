//! Volta `sm_70` **Task 2C Batched Tensor-Core (`HMMA.884`) Prefill Kernels**
//! (Pure `std` Rust, Zero CUDA, Zero External Crates).
//!
//! ## Scientific Lineage & Engineering Credits
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `GV100` (`sm_70`) `HMMA.884` Tensor Core pipeline, `SHFL.BFLY`, and top-2 reserved GPR rules.
//! - **M. Milakov & N. Gimelshein** (2018) & **T. Dao et al.** (FlashAttention, 2022) — online
//!   safe-softmax tiled causal attention (`emit_attn_prefill_d256_gated_sm70`).
//! - **B. Widrow & M. E. Hoff** (1960), **J. Schmidhuber** (1992), & **S. Yang et al.** (Gated
//!   DeltaNet, 2024) — gated delta-rule linear-attention recurrence (`emit_deltanet_prefill_d128_sm70`).
//! - **B. Zhang & R. Sennrich** (2019) — RMSNorm; **J. Su et al.** (2021) — Rotary Position
//!   Embeddings (`RoPE`); **G. Gerganov & `ggml`/`llama.cpp` contributors** — GGUF `Q*_K`/`IQ*`
//!   quantization formats.
//!
//! Enables chunked (`CHUNK_M = 512`, dynamic `m_pad = align128(m_real)`) Tensor-Core prefill
//! (`pp512` / `pp2048`) across BOTH `TP=1` and `TP=4` for every Qwen3.5 format (`GGUF`
//! `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`Q3_K`/`IQ2_S`/`IQ2_XS`/`Q2_K`/`Q8_0` AND
//! `SafeTensors` `BF16`):
//!
//! 1. **12 Straight-Line Coalesced Dequant-to-FP16 Kernels** (`smem = 0`, `bar = 0`, `block = 128`):
//!    - 1 thread decodes 8 contiguous weights and emits ONE coalesced `STG.E.128` (`512 B/warp`!).
//!    - Automatic `row >= N` zero-padding so tiny projections (`w_ab` with `N < 128`) pad cleanly
//!      to `N_pad = 128` for `emit_gemm_128x128x32_sm70(SassGemmMode::Nt)`!
//! 2. **5 Multi-Token Non-Linear Prefill Kernels** (supporting strided concatenated projections with
//!    ZERO de-interleave copy kernels!):
//!    - `emit_conv1d_silu_prefill_k4_sm70`: register-resident `t = 0..m_real` depthwise Conv1D + SiLU.
//!    - `emit_deltanet_prefill_d128_sm70`: register-resident `M[h, j, 0..128]` `t = 0..m_real` loop
//!      (**up to 512× less HBM2 state traffic**, bit-exact with `M=1` `deltanet_step`!).
//!    - `emit_rmsnorm_gated_prefill_d128_sm70`: `grid = (hv_loc, m_real, 1)` per-head gated RMSNorm.
//!    - `emit_gqa_norm_rope_kv_prefill_sm70`: `grid = (nh_loc + nkv_loc, m_real, 1)` fused Q/K-norm + RoPE + KV write.
//!    - `emit_attn_prefill_d256_gated_sm70`: `grid = (nh_loc, m_real, 1)` 8-warp causal FlashPrefill + sigmoid gate.
//! 3. **4 Coalesced BF16 Prefill AllReduce Kernels** (`TP = 2, 3, 4`):
//!    - `emit_pack_f32_to_bf16_128_sm70`: coalesced `STG.E.128` (`512 B/warp`) RNE BF16 pack to
//!      pinned PCIe sysmem + local VRAM copy (eliminates scalar 4B PCIe GEMM writes & own-shard PCIe reads).
//!    - `emit_prefill_ar_bf16_rmsnorm_sm70(tp)`: coalesced `LDG.E.64` 3-peer BF16 AllReduce +
//!      canonical `(s0+s1)+(s2+s3)+x` residual add + optional fused RMSNorm (`p_w == 0` skips norm).

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};

const P0: u16 = 0x160;

const IQ4NL_U8_LUT0: u32 = u32::from_le_bytes([
    (KVALUES_IQ4NL[0] as i32 + 128) as u8,
    (KVALUES_IQ4NL[1] as i32 + 128) as u8,
    (KVALUES_IQ4NL[2] as i32 + 128) as u8,
    (KVALUES_IQ4NL[3] as i32 + 128) as u8,
]);
const IQ4NL_U8_LUT1: u32 = u32::from_le_bytes([
    (KVALUES_IQ4NL[4] as i32 + 128) as u8,
    (KVALUES_IQ4NL[5] as i32 + 128) as u8,
    (KVALUES_IQ4NL[6] as i32 + 128) as u8,
    (KVALUES_IQ4NL[7] as i32 + 128) as u8,
]);
const IQ4NL_U8_LUT2: u32 = u32::from_le_bytes([
    (KVALUES_IQ4NL[8] as i32 + 128) as u8,
    (KVALUES_IQ4NL[9] as i32 + 128) as u8,
    (KVALUES_IQ4NL[10] as i32 + 128) as u8,
    (KVALUES_IQ4NL[11] as i32 + 128) as u8,
]);
const IQ4NL_U8_LUT3: u32 = u32::from_le_bytes([
    (KVALUES_IQ4NL[12] as i32 + 128) as u8,
    (KVALUES_IQ4NL[13] as i32 + 128) as u8,
    (KVALUES_IQ4NL[14] as i32 + 128) as u8,
    (KVALUES_IQ4NL[15] as i32 + 128) as u8,
]);
const IQ2_MAG_LUT: u32 = u32::from_le_bytes([8, 25, 43, 0]);

#[inline]
fn add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_warp_sum_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

fn emit_rsqrt_nr_f32(a: &mut Sm70Asm, dst: u8, x: u8, t0: u8, t1: u8, t2: u8, wr_bar: u8) {
    a.mufu_rsq(dst, x, Ctrl::stall(5).with_wr(wr_bar));
    a.fmul(t0, x, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(t2, Src::Imm(1.5f32.to_bits()), Ctrl::stall(5));
    a.fmul(t1, dst, Src::Reg(dst), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.ffma(t1, t0, Src::Reg(t1), Src::Reg(t2), Ctrl::stall(6));
    a.fmul(dst, dst, Src::Reg(t1), Ctrl::stall(6));
}

fn emit_sigmoid_f32(a: &mut Sm70Asm, dst: u8, x: u8, t0: u8, t1: u8, wr_bar: u8) {
    a.fmul(t0, x, Src::Imm((-std::f32::consts::LOG2_E).to_bits()), Ctrl::stall(6));
    a.mufu_ex2(t0, t0, Ctrl::stall(5).with_wr(wr_bar));
    a.mov(t1, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
    a.fadd(t0, t0, Src::Reg(t1), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.mufu_rcp(dst, t0, Ctrl::stall(5).with_wr(wr_bar));
    a.nop(Ctrl::stall(1).with_wait(1 << wr_bar));
}

/// Unpack 4 unsigned bytes in `r_u8` into `256.0f + byte[k]` in 4 floats `r_dst[0..4]` (0 I2F).
fn emit_unpack_u8x4_f32_256(a: &mut Sm70Asm, r_u8: u8, dsts: [u8; 4], r_256f: u8) {
    a.shf_l(dsts[0], r_u8, Src::Imm(15), RZ, Ctrl::stall(1));
    a.shf_l(dsts[1], r_u8, Src::Imm(7), RZ, Ctrl::stall(1));
    a.shf_r_u32(dsts[2], RZ, Src::Imm(1), r_u8, Ctrl::stall(1));
    a.shf_r_u32(dsts[3], RZ, Src::Imm(9), r_u8, Ctrl::stall(6));
    for (k, &d) in dsts.iter().enumerate() {
        a.lop3(d, d, Src::Imm(0x007F_8000), r_256f, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
    }
}

/// Pure-register 0-SMEM `PRMT` decode of 8 nibbles in `r_q` into unsigned `u8` (`KVALUES_IQ4NL + 128`).
#[allow(clippy::too_many_arguments)]
fn emit_iq4nl_prmt_u8x8(
    a: &mut Sm70Asm,
    r_q: u8,
    r_u0: u8,
    r_u1: u8,
    r_l0: u8,
    r_l1: u8,
    r_l2: u8,
    r_l3: u8,
    r_256f: u8,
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
    a.prmt(r_u0, r_l0, Src::Reg(r_t0), r_l1, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0x2222), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t3, r_t3, Src::Imm(0x2222), RZ, 0xC0, Ctrl::stall(1));
    a.prmt(r_u1, r_l0, Src::Reg(r_t2), r_l1, Ctrl::stall(1));
    a.lop3(r_t3, r_t4, Src::Imm(0x8888), r_t3, 0xEA, Ctrl::stall(1));
    a.prmt(r_t4, r_l2, Src::Reg(r_t0), r_l3, Ctrl::stall(1));
    a.lop3(r_t0, r_q, Src::Imm(0x8888), r_t1, 0xEA, Ctrl::stall(1));
    a.prmt(r_t2, r_l2, Src::Reg(r_t2), r_l3, Ctrl::stall(3));
    a.prmt(r_t0, r_256f, Src::Reg(r_t0), RZ, Ctrl::stall(1));
    a.prmt(r_t3, r_256f, Src::Reg(r_t3), RZ, Ctrl::stall(4));
    a.lop3(r_u0, r_u0, Src::Reg(r_t4), r_t0, 0xD8, Ctrl::stall(1));
    a.lop3(r_u1, r_u1, Src::Reg(r_t2), r_t3, 0xD8, Ctrl::stall(4));
}

// ============================================================================
// Shared Straight-Line Dequant-to-FP16 Prologue & Coalesced STG.E.128 Epilogue
// ============================================================================

/// Standard straight-line dequant-to-FP16 thread setup (`block = 128`, 4 warps = 4 rows/CTA):
/// - `row = cta_x * 4 + (tid >> 5)`
/// - `k0  = cta_y * 256 + (tid & 31) * 8`
/// - Exits immediately if `k0 >= K`.
/// - Computes `r_pout = p_dst + (row * K + k0) * 2` (`STG.E.128` writes 8 FP16 = 16 B!).
/// - Jumps to `l_zero` (writes 16 zero bytes) if `row >= N` (automatic padding for `N < 128`!).
#[allow(clippy::too_many_arguments)]
fn emit_dequant_prologue(
    a: &mut Sm70Asm,
    p_dst: u16,
    p_n: u16,
    p_k: u16,
    r_pout: u8,
    r_row: u8,
    r_k0: u8,
    r_k: u8,
    r_lane: u8,
    r_t0: u8,
    r_t1: u8,
    l_zero: crate::sass_sm70::Label,
    l_exit: crate::sass_sm70::Label,
) {
    a.shfl_war();
    a.s2r(r_t0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(r_row, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(r_k0, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(r_k, Src::Cbuf(0, p_k), Ctrl::stall(1));

    a.lop3(r_lane, r_t0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(r_t1, RZ, Src::Imm(5), r_t0, Ctrl::stall(6)); // warp 0..3
    a.lea(r_row, r_row, Src::Reg(r_t1), 2, None, Ctrl::stall(1)); // cta_x*4 + warp
    a.shf_l(r_t0, r_lane, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8
    a.lea(r_k0, r_k0, Src::Reg(r_t0), 8, None, Ctrl::stall(6)); // cta_y*256 + lane*8

    a.isetp(0, IntCmp::Ge, false, r_k0, Src::Reg(r_k), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // p_out = p_dst + (row * K + k0) * 2
    a.imad(r_t0, r_row, Src::Reg(r_k), Src::Reg(r_k0), false, Ctrl::stall(6));
    a.mov(r_t1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(r_pout, r_t0, Src::Reg(r_t1), Src::Cbuf(0, p_dst), false, Ctrl::stall(6));

    // Zero-pad rows >= N cleanly!
    a.isetp(0, IntCmp::Ge, false, r_row, Src::Cbuf(0, p_n), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_zero, Ctrl::stall(5));
}

/// Convert 8 FP32 weights in `r_f..r_f+7` -> 8 FP16 packed in 4-aligned `r_out..r_out+3` -> `STG.E.128`,
/// plus the `l_zero` zero-padding handler and `l_exit`.
fn emit_f32x8_to_f16x8_epilogue(
    a: &mut Sm70Asm,
    r_f: u8,
    r_out: u8,
    r_pout: u8,
    l_zero: crate::sass_sm70::Label,
    l_exit: crate::sass_sm70::Label,
) {
    debug_assert_eq!(r_out % 4, 0);
    for i in 0..8u8 {
        a.f2f_f16_f32(r_f + i, Src::Reg(r_f + i), Ctrl::stall(if i == 7 { 5 } else { 1 }).with_wr(0));
    }
    for j in 0..4u8 {
        let w = if j == 0 { 1 << 0 } else { 0 };
        a.prmt(r_out + j, r_f + 2 * j, Src::Imm(0x5410), r_f + 2 * j + 1, Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
    }
    a.stg_e(MemSize::B128, r_pout, r_out, 0, Ctrl::stall(5));
    a.bra(Pred::TRUE, l_exit, Ctrl::stall(5));

    a.bind(l_zero);
    for j in 0..4u8 {
        a.mov(r_out + j, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(5));
    a.stg_e(MemSize::B128, r_pout, r_out, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
}

// ============================================================================
// 1..12. Straight-Line Coalesced Dequant-to-FP16 Kernels (All 12 Formats!)
// ============================================================================

/// Dequant `Q4_G32_BF16` -> FP16 `[N_pad, K]`.
/// Params 32B: `[p_qs(0), p_dm(8), p_dst(16), N(24), K(28)]`.
pub fn emit_dequant_q4g32_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_POUT: u8 = 12;  // 12..13
    const R_PQS: u8 = 14;   // 14..15
    const R_PDM: u8 = 16;   // 16..17
    const R_ROW: u8 = 18;
    const R_K0: u8 = 19;
    const R_K: u8 = 20;
    const R_LANE: u8 = 21;
    const R_Q: u8 = 22;
    const R_DM: u8 = 23;
    const R_D: u8 = 24;
    const R_NB: u8 = 25;
    const R_16F: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;    // max GPR = R28 <= 29 under regs=32!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 16, P0 + 24, P0 + 28, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    // p_qs = base + row*(K/2) + k0/2
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    // p_dm = base + (row*(K/32) + (k0>>5))*4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_K0, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PDM, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));

    a.ldg_e_const(MemSize::B32, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_DM, R_PDM, 0, Ctrl::stall(1).with_wr(1));
    a.mov(R_16F, Src::Imm(0x4180_0000u32), Ctrl::stall(5));

    // Scale d and neg_bias = -(m + 16*d)
    a.shf_l(R_D, R_DM, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 1));
    a.lop3(R_NB, R_DM, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
    a.ffma(R_NB, R_D, Src::Reg(R_16F), Src::Reg(R_NB), Ctrl::stall(6));
    a.lop3(R_NB, R_NB, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(1));

    // Unpack 8 nibbles -> 16.0f + nib[0..8] -> w = d * f + neg_bias
    a.shf_l(R_F, R_Q, Src::Imm(19), RZ, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_l(R_F + 1, R_Q, Src::Imm(15), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 2, R_Q, Src::Imm(11), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 3, R_Q, Src::Imm(7), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 4, R_Q, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_r_u32(R_F + 5, RZ, Src::Imm(1), R_Q, Ctrl::stall(1));
    a.shf_r_u32(R_F + 6, RZ, Src::Imm(5), R_Q, Ctrl::stall(1));
    a.shf_r_u32(R_F + 7, RZ, Src::Imm(9), R_Q, Ctrl::stall(6));
    for i in 0..8u8 {
        a.lop3(R_F + i, R_F + i, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.ffma(R_F + i, R_D, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_q4g32_f16_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `Q5_G32_BF16` -> FP16 `[N_pad, K]`.
/// Params 32B: `[p_qs(0), p_aux(8), p_dst(16), N(24), K(28)]`.
pub fn emit_dequant_q5g32_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_AUX: u8 = 12;   // 12..13 (B64: dm, qh)
    const R_POUT: u8 = 14;  // 14..15
    const R_PQS: u8 = 16;   // 16..17
    const R_PAX: u8 = 18;   // 18..19
    const R_H: u8 = 20;     // 20..27 (8 high-bit temps)
    const R_ROW: u8 = 28;
    const R_K0: u8 = 29;
    const R_K: u8 = 30;
    const R_LANE: u8 = 31;
    const R_Q: u8 = 32;
    const R_D: u8 = 33;
    const R_NB: u8 = 34;
    const R_32F: u8 = 35;
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;    // max GPR = R37 <= 37 under regs=40!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 16, P0 + 24, P0 + 28, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_K0, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PAX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));

    a.ldg_e_const(MemSize::B32, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_AUX, R_PAX, 0, Ctrl::stall(1).with_wr(1));
    a.mov(R_32F, Src::Imm(0x4200_0000u32), Ctrl::stall(1));
    // sub_shift = (lane & 3) * 8 -> shift R_AUX+1 right so bits 0..7 are this lane's 8 high bits!
    a.lop3(R_T0, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(3), RZ, Ctrl::stall(6));

    a.shf_l(R_D, R_AUX, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 1));
    a.lop3(R_NB, R_AUX, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_AUX + 1, RZ, Src::Reg(R_T0), R_AUX + 1, Ctrl::stall(6));
    a.ffma(R_NB, R_D, Src::Reg(R_32F), Src::Reg(R_NB), Ctrl::stall(6));
    a.lop3(R_NB, R_NB, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(1));

    a.shf_l(R_F, R_Q, Src::Imm(18), RZ, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_l(R_F + 1, R_Q, Src::Imm(14), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 2, R_Q, Src::Imm(10), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 3, R_Q, Src::Imm(6), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 4, R_Q, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_r_u32(R_F + 5, RZ, Src::Imm(2), R_Q, Ctrl::stall(1));
    a.shf_r_u32(R_F + 6, RZ, Src::Imm(6), R_Q, Ctrl::stall(1));
    a.shf_r_u32(R_F + 7, RZ, Src::Imm(10), R_Q, Ctrl::stall(1));
    for i in 0..8u32 {
        a.shf_l(R_H + i as u8, R_AUX + 1, Src::Imm(22 - i), RZ, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_F + i, Src::Imm(0x003C_0000), R_32F, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_H + i, Src::Imm(0x0040_0000), R_F + i, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.ffma(R_F + i, R_D, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_q5g32_f16_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `Q6_G16_BF16` -> FP16 `[N_pad, K]`.
/// Params 40B: `[p_qs(0), p_qh(8), p_sc(16), p_dst(24), N(32), K(36)]`.
pub fn emit_dequant_q6g16_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_POUT: u8 = 12;  // 12..13
    const R_PQS: u8 = 14;   // 14..15
    const R_PQH: u8 = 16;   // 16..17
    const R_PSC: u8 = 18;   // 18..19
    const R_H: u8 = 20;     // 20..27
    const R_ROW: u8 = 28;
    const R_K0: u8 = 29;
    const R_K: u8 = 30;
    const R_LANE: u8 = 31;
    const R_Q: u8 = 32;
    const R_QH: u8 = 33;
    const R_SC: u8 = 34;
    const R_NB: u8 = 35;
    const R_64F: u8 = 36;
    const R_T0: u8 = 37;
    const R_T1: u8 = 38;    // max GPR = R38 <= 45 under regs=48!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 24, P0 + 32, P0 + 36, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    // p_qs = base + row*(K/2) + k0/2
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    // p_qh = base + row*(K/4) + k0/4
    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQH, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQH, R_PQH, R_T1, 0);

    // p_sc = base + row*(K/8) + (k0>>4)*2
    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_K0, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_PSC, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC, R_PSC, R_T1, 0);

    a.ldg_e_const(MemSize::B32, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B16, R_QH, R_PQH, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B16, R_SC, R_PSC, 0, Ctrl::stall(1).with_wr(1));
    a.mov(R_64F, Src::Imm(0x4280_0000u32), Ctrl::stall(5));

    a.shf_l(R_SC, R_SC, Src::Imm(16), RZ, Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_NB, R_SC, Src::Imm((-96.0f32).to_bits()), Ctrl::stall(1));

    a.shf_l(R_F, R_Q, Src::Imm(17), RZ, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_l(R_F + 1, R_Q, Src::Imm(13), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 2, R_Q, Src::Imm(9), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 3, R_Q, Src::Imm(5), RZ, Ctrl::stall(1));
    a.shf_l(R_F + 4, R_Q, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(R_F + 5, RZ, Src::Imm(3), R_Q, Ctrl::stall(1));
    a.shf_r_u32(R_F + 6, RZ, Src::Imm(7), R_Q, Ctrl::stall(1));
    a.shf_r_u32(R_F + 7, RZ, Src::Imm(11), R_Q, Ctrl::stall(1));
    for i in 0..8u32 {
        a.shf_l(R_H + i as u8, R_QH, Src::Imm(21 - 2 * i), RZ, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_F + i, Src::Imm(0x001E_0000), R_64F, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_H + i, Src::Imm(0x0060_0000), R_F + i, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.ffma(R_F + i, R_SC, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_q6g16_f16_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant native `IQ4_XS` (`4.25 bpw`, nibble order `[w0,w4,w1,w5,w2,w6,w3,w7]`) -> FP16 `[N_pad, K]`.
/// Params 32B: `[p_qs(0), p_hdr(8), p_dst(16), N(24), K(28)]`.
pub fn emit_dequant_iq4xs_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_HD: u8 = 12;    // 12..13 (B64)
    const R_POUT: u8 = 14;  // 14..15
    const R_PQS: u8 = 16;   // 16..17
    const R_PHD: u8 = 18;   // 18..19
    const R_ROW: u8 = 20;
    const R_K0: u8 = 21;
    const R_K: u8 = 22;
    const R_LANE: u8 = 23;
    const R_Q: u8 = 24;
    const R_L0: u8 = 25;
    const R_L1: u8 = 26;
    const R_L2: u8 = 27;
    const R_L3: u8 = 28;
    const R_256F: u8 = 29;
    const R_DL: u8 = 30;
    const R_NB: u8 = 31;
    const R_U0: u8 = 32;
    const R_U1: u8 = 33;
    const R_T0: u8 = 34;
    const R_T1: u8 = 35;
    const R_T2: u8 = 36;
    const R_T3: u8 = 37;
    const R_T4: u8 = 38;    // max GPR = R38 <= 45 under regs=48!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 16, P0 + 24, P0 + 28, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.mov(R_L0, Src::Imm(IQ4NL_U8_LUT0), Ctrl::stall(1));
    a.mov(R_L1, Src::Imm(IQ4NL_U8_LUT1), Ctrl::stall(1));
    a.mov(R_L2, Src::Imm(IQ4NL_U8_LUT2), Ctrl::stall(1));
    a.mov(R_L3, Src::Imm(IQ4NL_U8_LUT3), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1));

    // p_qs = base + row*(K/2) + k0/2
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    // p_hdr = base + (row*(K/256) + (k0>>8))*8
    a.shf_r_u32(R_T0, RZ, Src::Imm(8), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(8), R_K0, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PHD, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));

    a.ldg_e_const(MemSize::B32, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_HD, R_PHD, 0, Ctrl::stall(1).with_wr(1));

    // ib = lane >> 2 (0..7); ib4 = ib*4, ib2_16 = 16 + ib*2
    a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_LANE, Ctrl::stall(6));
    a.shf_l(R_T3, R_T2, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(R_T4, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
    a.iadd3(R_T4, R_T4, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));

    a.hadd2_f32_from_f16(R_DL, R_HD, false, Ctrl::stall(1).with_wait(1 << 1));
    a.shf_r_u32(R_T0, RZ, Src::Reg(R_T3), R_HD + 1, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Reg(R_T4), R_HD, Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T1, Src::Imm(0x03), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T0, R_T1, Src::Reg(R_T0), 4, None, Ctrl::stall(6)); // ls in 0..63
    a.imad(R_T0, R_T0, Src::Imm(1 << 17), Src::Reg(RZ), false, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm((-96.0f32).to_bits()), Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Imm(0x4280_0000), RZ, 0xFC, Ctrl::stall(6)); // 64 + ls
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));                  // ls - 32
    a.fmul(R_DL, R_DL, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_NB, R_DL, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(1));

    // IQ4_XS nibble order: R_U0 = [w0, w4, w1, w5], R_U1 = [w2, w6, w3, w7]!
    emit_iq4nl_prmt_u8x8(&mut a, R_Q, R_U0, R_U1, R_L0, R_L1, R_L2, R_L3, R_256F, R_T0, R_T1, R_T2, R_T3, R_T4, 1 << 0);
    emit_unpack_u8x4_f32_256(&mut a, R_U0, [R_F, R_F + 4, R_F + 1, R_F + 5], R_256F);
    emit_unpack_u8x4_f32_256(&mut a, R_U1, [R_F + 2, R_F + 6, R_F + 3, R_F + 7], R_256F);
    for i in 0..8u8 {
        a.ffma(R_F + i, R_DL, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_iq4xs_f16_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `IQ4_G32_F32` (linear nibble order `[w0..w7]`) -> FP16 `[N_pad, K]`.
/// Params 32B: `[p_qs(0), p_sc(8), p_dst(16), N(24), K(28)]`.
pub fn emit_dequant_iq4g32_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_POUT: u8 = 12;  // 12..13
    const R_PQS: u8 = 14;   // 14..15
    const R_PSC: u8 = 16;   // 16..17
    const R_ROW: u8 = 18;
    const R_K0: u8 = 19;
    const R_K: u8 = 20;
    const R_LANE: u8 = 21;
    const R_Q: u8 = 22;
    const R_L0: u8 = 23;
    const R_L1: u8 = 24;
    const R_L2: u8 = 25;
    const R_L3: u8 = 26;
    const R_256F: u8 = 27;
    const R_DL: u8 = 28;
    const R_NB: u8 = 29;
    const R_U0: u8 = 30;
    const R_U1: u8 = 31;
    const R_T0: u8 = 32;
    const R_T1: u8 = 33;
    const R_T2: u8 = 34;
    const R_T3: u8 = 35;
    const R_T4: u8 = 36;    // max GPR = R36 <= 37 under regs=40!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 16, P0 + 24, P0 + 28, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.mov(R_L0, Src::Imm(IQ4NL_U8_LUT0), Ctrl::stall(1));
    a.mov(R_L1, Src::Imm(IQ4NL_U8_LUT1), Ctrl::stall(1));
    a.mov(R_L2, Src::Imm(IQ4NL_U8_LUT2), Ctrl::stall(1));
    a.mov(R_L3, Src::Imm(IQ4NL_U8_LUT3), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_K0, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PSC, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));

    a.ldg_e_const(MemSize::B32, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_DL, R_PSC, 0, Ctrl::stall(1).with_wr(1));

    emit_iq4nl_prmt_u8x8(&mut a, R_Q, R_U0, R_U1, R_L0, R_L1, R_L2, R_L3, R_256F, R_T0, R_T1, R_T2, R_T3, R_T4, 1 << 0);
    a.fmul(R_NB, R_DL, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(1).with_wait(1 << 1));
    emit_unpack_u8x4_f32_256(&mut a, R_U0, [R_F, R_F + 1, R_F + 2, R_F + 3], R_256F);
    emit_unpack_u8x4_f32_256(&mut a, R_U1, [R_F + 4, R_F + 5, R_F + 6, R_F + 7], R_256F);
    for i in 0..8u8 {
        a.ffma(R_F + i, R_DL, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_iq4g32_f16_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant native `IQ3_S` (`is_s = true`) or `IQ3_XXS` (`is_s = false`) -> FP16 `[N_pad, K]`.
/// Uses L1 constant-cached LUT (`p_lut`, 1–2 KiB, ZERO SMEM, ZERO barriers!).
/// Params 48B: `[p_qs(0), p_sgn(8), p_meta(16), p_lut(24), p_dst(32), N(40), K(44)]`.
pub fn emit_dequant_iq3_f16_sm70(is_s: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_MT: u8 = 12;    // 12..15 (B128 for IQ3_S; B64 in 12..13 for IQ3_XXS)
    const R_POUT: u8 = 16;  // 16..17
    const R_P0: u8 = 18;    // 18..19 (p_qs -> p_lut0)
    const R_P1: u8 = 20;    // 20..21 (p_sgn -> p_lut1)
    const R_P2: u8 = 22;    // 22..23 (p_meta)
    const R_ROW: u8 = 24;
    const R_K0: u8 = 25;
    const R_K: u8 = 26;
    const R_LANE: u8 = 27;
    const R_Q: u8 = 28;
    const R_SGN: u8 = 29;
    const R_G0: u8 = 30;
    const R_G1: u8 = 31;
    const R_DL: u8 = 32;
    const R_NB: u8 = 33;
    const R_BIAS: u8 = 34;
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_T2: u8 = 37;
    const R_T3: u8 = 38;    // max GPR = R38 <= 45 under regs=48!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 32, P0 + 40, P0 + 44, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    // p_qs = base + row*(K/4) + k0/4
    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_K0, Ctrl::stall(6));
    a.imad_wide(R_P0, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_P0, R_P0, R_T1, 0);

    // p_sgn = base + row*(K/8) + k0/8
    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(3), R_K0, Ctrl::stall(6));
    a.imad_wide(R_P1, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_P1, R_P1, R_T1, 0);

    // p_meta = base + (row*(K/256) + (k0>>8)) * (16 if is_s else 8)
    let meta_bytes = if is_s { 16u32 } else { 8u32 };
    a.shf_r_u32(R_T0, RZ, Src::Imm(8), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(8), R_K0, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(meta_bytes), Ctrl::stall(6));
    a.imad_wide(R_P2, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    a.ldg_e_const(MemSize::B16, R_Q, R_P0, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B8, R_SGN, R_P1, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(if is_s { MemSize::B128 } else { MemSize::B64 }, R_MT, R_P2, 0, Ctrl::stall(1).with_wr(1));

    let bias_bits = if is_s { 0x4180_0000u32 } else { 0x4280_0000u32 }; // 16.0f / 64.0f
    let neg_bias_f = if is_s { -16.0f32 } else { -64.0f32 };
    a.mov(R_BIAS, Src::Imm(bias_bits), Ctrl::stall(1));

    // ib = lane >> 2 (0..7); ib4 = ib*4; sub2 = (lane & 15) * 2
    a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_LANE, Ctrl::stall(1));
    a.lop3(R_T3, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T0, R_T2, Src::Imm(2), RZ, Ctrl::stall(1)); // ib4
    a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(1)); // sub2
    if is_s {
        a.isetp(3, IntCmp::Ge, false, R_T2, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(6));
    } else {
        a.nop(Ctrl::stall(5));
    }

    // Scale dl = f16(meta[d_off]) * ((1 + 2*sc_nib) * (1.0 if is_s else 0.25))
    let d_off = if is_s { 3u8 } else { 1u8 };
    let sc_off = if is_s { 2u8 } else { 0u8 };
    let base_bits = if is_s { 0x4200_0000u32 } else { 0x4100_0000u32 };
    let sub_f = if is_s { -32.0f32 } else { -8.0f32 };
    a.hadd2_f32_from_f16(R_DL, R_MT + d_off, false, Ctrl::stall(1).with_wait(1 << 1));
    a.shf_r_u32(R_T1, RZ, Src::Reg(R_T0), R_MT + sc_off, Ctrl::stall(6));
    a.lop3(R_T1, R_T1, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T1, R_T1, Src::Imm(1), 1, None, Ctrl::stall(6));
    a.imad(R_T1, R_T1, Src::Imm(1 << 18), Src::Reg(RZ), false, Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(sub_f.to_bits()), Ctrl::stall(6));
    a.lop3(R_T1, R_T1, Src::Imm(base_bits), RZ, 0xFC, Ctrl::stall(6));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fmul(R_DL, R_DL, Src::Reg(R_T1), Ctrl::stall(6));
    a.fmul(R_NB, R_DL, Src::Imm(neg_bias_f.to_bits()), Ctrl::stall(1));

    // LUT indices idx0, idx1 (0..511 for IQ3_S, 0..255 for IQ3_XXS)
    a.lop3(R_G0, R_Q, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_r_u32(R_G1, RZ, Src::Imm(8), R_Q, Ctrl::stall(1));
    if is_s {
        a.sel(R_T0, R_MT + 1, Src::Reg(R_MT), Pred::p(3), Ctrl::stall(6));
        a.shf_r_u32(R_T0, RZ, Src::Reg(R_T3), R_T0, Ctrl::stall(6));
        a.lop3(R_T1, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T0, R_T0, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_G0, R_T1, Src::Reg(R_G0), 8, None, Ctrl::stall(1));
        a.lea(R_G1, R_T0, Src::Reg(R_G1), 7, None, Ctrl::stall(6));
    } else {
        a.nop(Ctrl::stall(5));
    }

    // Load U8x4 grid quads directly from L1 constant cache (wait RD bar 4 before reusing R_P0/R_P1!)
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P0, R_G0, Src::Reg(R_T0), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_P1, R_G1, Src::Reg(R_T0), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_G0, R_P0, 0, Ctrl::stall(1).with_wr(2));
    a.ldg_e_const(MemSize::B32, R_G1, R_P1, 0, Ctrl::stall(5).with_wr(2));

    // Unpack R_G0 -> R_F[0..4], R_G1 -> R_F[4..8]
    let (m0, m1, m2, s3, mask3) = if is_s {
        (1u32 << 19, 1u32 << 11, 1u32 << 3, 5u32, 0x0078_0000u32)
    } else {
        (1u32 << 17, 1u32 << 9, 1u32 << 1, 7u32, 0x007E_0000u32)
    };
    for &(greg, fbase, wait_g) in &[(R_G0, R_F, 1u8 << 2), (R_G1, R_F + 4, 0u8)] {
        a.lop3(fbase, greg, Src::Imm(0x0000_00FF), RZ, 0xC0, Ctrl::stall(1).with_wait(wait_g));
        a.lop3(fbase + 1, greg, Src::Imm(0x0000_FF00), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(fbase + 2, greg, Src::Imm(0x00FF_0000), RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32(fbase + 3, RZ, Src::Imm(s3), greg, Ctrl::stall(6));
        a.imad(fbase, fbase, Src::Imm(m0), Src::Reg(R_BIAS), false, Ctrl::stall(1));
        a.imad(fbase + 1, fbase + 1, Src::Imm(m1), Src::Reg(R_BIAS), false, Ctrl::stall(1));
        a.imad(fbase + 2, fbase + 2, Src::Imm(m2), Src::Reg(R_BIAS), false, Ctrl::stall(1));
        a.lop3(fbase + 3, fbase + 3, Src::Imm(mask3), R_BIAS, 0xEA, Ctrl::stall(6));
    }
    // Scale to |w[i]| = dl * (bias + g[i]) + (-bias * dl), then apply exact sign bits from R_SGN!
    for i in 0..8u8 {
        a.ffma(R_F + i, R_DL, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for pair in 0..2u32 {
        let base = pair * 4;
        for k in 0..4u32 {
            a.shf_l(R_T0 + k as u8, R_SGN, Src::Imm(31 - (base + k)), RZ, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lop3(R_F + base as u8 + k, R_T0 + k, Src::Imm(0x8000_0000), R_F + base as u8 + k, 0x6A, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: if is_s { "qwen35_dequant_iq3s_f16_sm70" } else { "qwen35_dequant_iq3xxs_f16_sm70" }.into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `Q3_G16_F16` (`Q3_K`) -> FP16 `[N_pad, K]`.
/// Params 40B: `[p_qs(0), p_qh(8), p_sc(16), p_dst(24), N(32), K(36)]`.
pub fn emit_dequant_q3g16_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_POUT: u8 = 12;  // 12..13
    const R_PQS: u8 = 14;   // 14..15
    const R_PQH: u8 = 16;   // 16..17
    const R_PSC: u8 = 18;   // 18..19
    const R_H: u8 = 20;     // 20..27
    const R_ROW: u8 = 28;
    const R_K0: u8 = 29;
    const R_K: u8 = 30;
    const R_LANE: u8 = 31;
    const R_Q: u8 = 32;
    const R_QH: u8 = 33;
    const R_SC: u8 = 34;
    const R_DL: u8 = 35;
    const R_NB: u8 = 36;
    const R_8F: u8 = 37;
    const R_T0: u8 = 38;
    const R_T1: u8 = 39;    // max GPR = R39 <= 45 under regs=48!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 24, P0 + 32, P0 + 36, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(3), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQH, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQH, R_PQH, R_T1, 0);

    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_K0, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_PSC, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC, R_PSC, R_T1, 0);

    a.ldg_e_const(MemSize::B16, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B8, R_QH, R_PQH, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B16, R_SC, R_PSC, 0, Ctrl::stall(1).with_wr(1));
    a.mov(R_8F, Src::Imm(0x4100_0000u32), Ctrl::stall(5));

    a.hadd2_f32_from_f16(R_DL, R_SC, false, Ctrl::stall(8).with_wait(1 << 1));
    a.fmul(R_NB, R_DL, Src::Imm((-12.0f32).to_bits()), Ctrl::stall(1));

    for i in 0..8u32 {
        let w = if i == 0 { 1 << 0 } else { 0 };
        a.shf_l(R_F + i as u8, R_Q, Src::Imm(20 - 2 * i), RZ, Ctrl::stall(1).with_wait(w));
    }
    for i in 0..8u32 {
        a.shf_l(R_H + i as u8, R_QH, Src::Imm(22 - i), RZ, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_F + i, Src::Imm(0x0030_0000), R_8F, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_H + i, Src::Imm(0x0040_0000), R_F + i, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.ffma(R_F + i, R_DL, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_q3g16_f16_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `IQ2_G16_F16` (`IQ2_S` / `IQ2_XS`) -> FP16 `[N_pad, K]`.
/// Params 40B: `[p_qs(0), p_sgn(8), p_sc(16), p_dst(24), N(32), K(36)]`.
pub fn emit_dequant_iq2g16_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_POUT: u8 = 12;  // 12..13
    const R_PQS: u8 = 14;   // 14..15
    const R_PSG: u8 = 16;   // 16..17
    const R_PSC: u8 = 18;   // 18..19
    const R_ROW: u8 = 20;
    const R_K0: u8 = 21;
    const R_K: u8 = 22;
    const R_LANE: u8 = 23;
    const R_Q: u8 = 24;
    const R_SGN: u8 = 25;
    const R_SC: u8 = 26;
    const R_DL: u8 = 27;
    const R_NB: u8 = 28;
    const R_LUT: u8 = 29;
    const R_256F: u8 = 30;
    const R_U8: u8 = 31;
    const R_T0: u8 = 32;    // 32..35 (R_T0..R_T0+3) <= 37 under regs=40!
    const R_T1: u8 = 33;

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 24, P0 + 32, P0 + 36, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.mov(R_LUT, Src::Imm(IQ2_MAG_LUT), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1));

    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(3), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PSG, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSG, R_PSG, R_T1, 0);

    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_K0, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_PSC, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC, R_PSC, R_T1, 0);

    a.ldg_e_const(MemSize::B16, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B8, R_SGN, R_PSG, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B16, R_SC, R_PSC, 0, Ctrl::stall(5).with_wr(1));

    a.hadd2_f32_from_f16(R_DL, R_SC, false, Ctrl::stall(8).with_wait(1 << 1));
    a.fmul(R_DL, R_DL, Src::Imm(0.25f32.to_bits()), Ctrl::stall(6));
    a.fmul(R_NB, R_DL, Src::Imm((-256.0f32).to_bits()), Ctrl::stall(1));

    // Decode low 4 and high 4 via exact 2-IMAD 16-bit PRMT selector + unpack + scale + sign-flip
    for half in 0..2u32 {
        let q_src = if half == 0 {
            R_Q
        } else {
            a.shf_r_u32(R_U8, RZ, Src::Imm(8), R_Q, Ctrl::stall(6));
            R_U8
        };
        let w = if half == 0 { 1 << 0 } else { 0 };
        a.lop3(R_T0, q_src, Src::Imm(0x33), RZ, 0xC0, Ctrl::stall(1).with_wait(w));
        a.lop3(R_T1, q_src, Src::Imm(0xCC), RZ, 0xC0, Ctrl::stall(6));
        a.imad(R_T0, R_T0, Src::Imm(0x11), Src::Reg(RZ), false, Ctrl::stall(1));
        a.imad(R_T1, R_T1, Src::Imm(0x44), Src::Reg(RZ), false, Ctrl::stall(6));
        a.lop3(R_T0, R_T0, Src::Imm(0x0303), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_T1, Src::Imm(0x3030), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T0, R_T0, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6));
        a.prmt(R_U8, R_LUT, Src::Reg(R_T0), RZ, Ctrl::stall(6));
        let fb = R_F + (half as u8) * 4;
        emit_unpack_u8x4_f32_256(&mut a, R_U8, [fb, fb + 1, fb + 2, fb + 3], R_256F);
        for k in 0..4u8 {
            a.ffma(fb + k, R_DL, Src::Reg(fb + k), Src::Reg(R_NB), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u32 {
            a.shf_l(R_T0 + k as u8, R_SGN, Src::Imm(31 - (half * 4 + k)), RZ, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.lop3(fb + k, R_T0 + k, Src::Imm(0x8000_0000), fb + k, 0x6A, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_iq2g16_f16_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `Q2_G16_BF16` (`Q2_K`) -> FP16 `[N_pad, K]`.
/// Params 32B: `[p_qs(0), p_dm(8), p_dst(16), N(24), K(28)]`.
pub fn emit_dequant_q2g16_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_POUT: u8 = 12;  // 12..13
    const R_PQS: u8 = 14;   // 14..15
    const R_PDM: u8 = 16;   // 16..17
    const R_ROW: u8 = 18;
    const R_K0: u8 = 19;
    const R_K: u8 = 20;
    const R_LANE: u8 = 21;
    const R_Q: u8 = 22;
    const R_DM: u8 = 23;
    const R_D: u8 = 24;
    const R_NB: u8 = 25;
    const R_4F: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;    // max GPR = R28 <= 29 under regs=32!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 16, P0 + 24, P0 + 28, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_K0, Ctrl::stall(6));
    a.imad_wide(R_PQS, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_T1, 0);

    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_K0, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PDM, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PDM, R_PDM, R_T1, 0);

    a.ldg_e_const(MemSize::B16, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_DM, R_PDM, 0, Ctrl::stall(1).with_wr(1));
    a.mov(R_4F, Src::Imm(0x4080_0000u32), Ctrl::stall(5));

    a.shf_l(R_D, R_DM, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 1));
    a.lop3(R_NB, R_DM, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
    a.ffma(R_NB, R_D, Src::Reg(R_4F), Src::Reg(R_NB), Ctrl::stall(6));
    a.lop3(R_NB, R_NB, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(1));

    for i in 0..8u32 {
        let w = if i == 0 { 1 << 0 } else { 0 };
        a.shf_l(R_F + i as u8, R_Q, Src::Imm(21 - 2 * i), RZ, Ctrl::stall(if i == 7 { 6 } else { 1 }).with_wait(w));
    }
    for i in 0..8u8 {
        a.lop3(R_F + i, R_F + i, Src::Imm(0x0060_0000), R_4F, 0xEA, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    for i in 0..8u8 {
        a.ffma(R_F + i, R_D, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_q2g16_f16_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `Q8_G32_F32` (`Q8_0`) -> FP16 `[N_pad, K]` (with automatic `row >= N` zero-padding for `w_ab`!).
/// Params 32B: `[p_qs(0), p_sc(8), p_dst(16), N(24), K(28)]`.
pub fn emit_dequant_q8g32_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128)
    const R_Q: u8 = 12;     // 12..13 (B64: 8 signed i8)
    const R_POUT: u8 = 14;  // 14..15
    const R_PQS: u8 = 16;   // 16..17
    const R_PSC: u8 = 18;   // 18..19
    const R_ROW: u8 = 20;
    const R_K0: u8 = 21;
    const R_K: u8 = 22;
    const R_LANE: u8 = 23;
    const R_SC: u8 = 24;
    const R_NB: u8 = 25;
    const R_256F: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;    // max GPR = R28 <= 29 under regs=32!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 16, P0 + 24, P0 + 28, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    // p_qs = base + row*K + k0
    a.imad(R_T0, R_ROW, Src::Reg(R_K), Src::Reg(R_K0), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PQS, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(1));

    // p_sc = base + (row*(K/32) + (k0>>5))*4
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_K, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_K0, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PSC, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));

    a.ldg_e_const(MemSize::B64, R_Q, R_PQS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_SC, R_PSC, 0, Ctrl::stall(1).with_wr(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(5));

    // Signed i8 -> u8 (q + 128) via XOR 0x8080_8080 -> unpack 256 + q + 128 -> ffma(s, f, -384*s)
    a.lop3(R_Q, R_Q, Src::Imm(0x8080_8080), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 0));
    a.lop3(R_Q + 1, R_Q + 1, Src::Imm(0x8080_8080), RZ, 0x3C, Ctrl::stall(1));
    a.fmul(R_NB, R_SC, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(6).with_wait(1 << 1));
    emit_unpack_u8x4_f32_256(&mut a, R_Q, [R_F, R_F + 1, R_F + 2, R_F + 3], R_256F);
    emit_unpack_u8x4_f32_256(&mut a, R_Q + 1, [R_F + 4, R_F + 5, R_F + 6, R_F + 7], R_256F);
    for i in 0..8u8 {
        a.ffma(R_F + i, R_SC, Src::Reg(R_F + i), Src::Reg(R_NB), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_q8g32_f16_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Dequant `BF16` -> FP16 `[N_pad, K]` (with automatic `row >= N` zero-padding for small-`N` `w_ab`!).
/// Params 24B: `[p_w(0), p_dst(8), N(16), K(20)]`.
pub fn emit_dequant_bf16_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_F: u8 = 0;      // 0..7
    const R_OUT: u8 = 8;    // 8..11 (B128: reused for LDG.128 raw BF16!)
    const R_POUT: u8 = 12;  // 12..13
    const R_PW: u8 = 14;    // 14..15
    const R_ROW: u8 = 16;
    const R_K0: u8 = 17;
    const R_K: u8 = 18;
    const R_LANE: u8 = 19;
    const R_T0: u8 = 20;
    const R_T1: u8 = 21;    // max GPR = R21 <= 21 under regs=24!

    let l_zero = a.label();
    let l_exit = a.label();
    emit_dequant_prologue(&mut a, P0 + 8, P0 + 16, P0 + 20, R_POUT, R_ROW, R_K0, R_K, R_LANE, R_T0, R_T1, l_zero, l_exit);

    a.imad(R_T0, R_ROW, Src::Reg(R_K), Src::Reg(R_K0), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PW, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_OUT, R_PW, 0, Ctrl::stall(5).with_wr(0));

    for k in 0..4u8 {
        let w = if k == 0 { 1 << 0 } else { 0 };
        a.shf_l(R_F + k * 2, R_OUT + k, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(w));
        a.lop3(R_F + k * 2 + 1, R_OUT + k, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
    }
    emit_f32x8_to_f16x8_epilogue(&mut a, R_F, R_OUT, R_POUT, l_zero, l_exit);

    GeneratedKernel {
        name: "qwen35_dequant_bf16_f16_sm70".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

// ============================================================================
// 13. Register-Resident Multi-Token Causal Conv1D + SiLU (`t = 0..m_real`)
// ============================================================================

/// Multi-token causal 4-tap depthwise Conv1D + SiLU with register-resident rolling history!
/// Reads `p_state` ONCE, loops `t = 0..m_real` entirely in registers, writes `p_state` ONCE.
/// Supports arbitrary `in_stride >= c_dim` so fused `w_qkvz` output needs ZERO de-interleave copy!
/// Params 44B: `[p_in(0), p_state(8), p_w(16), p_out(24), c_dim(32), in_stride(36), m_real(40)]`.
/// Launch: `grid = ((c_dim + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 40`.
pub fn emit_conv1d_silu_prefill_k4_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_W: u8 = 0;      // 0..3 (B128)
    const R_PIN: u8 = 4;    // 4..5
    const R_PS0: u8 = 6;    // 6..7
    const R_PS1: u8 = 8;    // 8..9
    const R_PS2: u8 = 10;   // 10..11
    const R_PW: u8 = 12;    // 12..13
    const R_POUT: u8 = 14;  // 14..15
    const R_TID: u8 = 16;
    const R_BX: u8 = 17;
    const R_C: u8 = 18;
    const R_CDIM: u8 = 19;
    const R_IN_B: u8 = 20;  // in_stride * 4
    const R_OUT_B: u8 = 21; // c_dim * 4
    const R_T_CUR: u8 = 22;
    const R_MREAL: u8 = 23;
    const R_CUR: u8 = 24;
    const R_S0: u8 = 25;
    const R_S1: u8 = 26;
    const R_S2: u8 = 27;
    const R_Y: u8 = 28;
    const R_T: u8 = 29;
    const R_4: u8 = 30;
    const R_16: u8 = 31;
    const R_ONE: u8 = 32;   // max GPR = R32 <= 37 under regs=40!

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_CDIM, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_IN_B, Src::Cbuf(0, P0 + 36), Ctrl::stall(1));
    a.mov(R_MREAL, Src::Cbuf(0, P0 + 40), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_C, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));

    let l_exit = a.label();
    a.isetp(0, IntCmp::Ge, false, R_C, Src::Reg(R_CDIM), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_OUT_B, R_CDIM, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(R_IN_B, R_IN_B, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PIN, R_C, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PS0, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_C, Src::Reg(R_16), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_POUT, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PS1, R_PS0, R_OUT_B, 0);
    add_u64_reg(&mut a, R_PS2, R_PS1, R_OUT_B, 0);

    a.ldg_e(MemSize::B32, R_S0, R_PS0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S1, R_PS1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S2, R_PS2, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_W, R_PW, 0, Ctrl::stall(5).with_wr(1));
    a.mov(R_T_CUR, Src::Reg(RZ), Ctrl::stall(6).with_wait((1 << 0) | (1 << 1)));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_T_CUR, Src::Reg(R_MREAL), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.ldg_e(MemSize::B32, R_CUR, R_PIN, 0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_Y, R_S0, Src::Reg(R_W), Ctrl::stall(6));
    a.ffma(R_Y, R_S1, Src::Reg(R_W + 1), Src::Reg(R_Y), Ctrl::stall(6));
    a.ffma(R_Y, R_S2, Src::Reg(R_W + 2), Src::Reg(R_Y), Ctrl::stall(6));
    a.ffma(R_Y, R_CUR, Src::Reg(R_W + 3), Src::Reg(R_Y), Ctrl::stall(6).with_wait(1 << 0));

    // Shift history in registers!
    a.mov(R_S0, Src::Reg(R_S1), Ctrl::stall(1));
    a.mov(R_S1, Src::Reg(R_S2), Ctrl::stall(1));
    a.mov(R_S2, Src::Reg(R_CUR), Ctrl::stall(1));

    emit_sigmoid_f32(&mut a, R_T, R_Y, R_T, R_ONE, 0);
    a.fmul(R_Y, R_Y, Src::Reg(R_T), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_POUT, R_Y, 0, Ctrl::stall(1).with_rd(4));

    a.iadd3(R_T_CUR, R_T_CUR, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_reg(&mut a, R_PIN, R_PIN, R_IN_B, 0);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    add_u64_reg(&mut a, R_POUT, R_POUT, R_OUT_B, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    // Write final rolling conv state ONCE back to VRAM!
    a.stg_e(MemSize::B32, R_PS0, R_S0, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PS1, R_S1, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B32, R_PS2, R_S2, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_conv1d_silu_prefill_k4_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 14. Register-Resident Multi-Token Gated DeltaNet (`t = 0..m_real`, ZERO State Traffic!)
// ============================================================================

/// Multi-token register-resident Gated DeltaNet recurrence (`S = 128`, ANY `H_k_local`, `H_v_local`):
/// Loads `M[h, j, 0..128]`, `dt_bias[h]`, and `ssm_a[h]` ONCE before the `t = 0..m_real` loop,
/// updates `M` purely in registers for all `m_real` tokens (**128× less HBM2 traffic**, bit-exact!),
/// and writes `M` back to VRAM ONCE at the end!
///
/// Params 76B:
///   `+0x00: p_qkv_conv (u64)`, `+0x08: p_alpha (u64)`, `+0x10: p_beta (u64)`,
///   `+0x18: p_dt_bias (u64)`, `+0x20: p_ssm_a (u64)`, `+0x28: p_state (u64)`,
///   `+0x30: p_out (u64)`, `+0x38: eps (f32)`, `+0x3c: h_k_local (u32)`,
///   `+0x40: h_v_local (u32)`, `+0x44: ab_stride (u32)`, `+0x48: m_real (u32)`.
/// Launch: `grid = ((H_v_local * 128 + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `regs = 64`, `smem = 0`.
pub fn emit_deltanet_prefill_d128_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_Q: u8 = 0;        // 0..3 (B128)
    const R_K: u8 = 4;        // 4..7 (B128)
    const R_M: u8 = 8;        // 8..11 (B128, resident in registers for ALL m_real tokens!)
    const R_PSTATE: u8 = 12;  // 12..13
    const R_PQ: u8 = 14;      // 14..15
    const R_PK: u8 = 16;      // 16..17
    const R_PV: u8 = 18;      // 18..19
    const R_PA: u8 = 20;      // 20..21
    const R_PB: u8 = 22;      // 22..23
    const R_PO: u8 = 24;      // 24..25
    const R_LANE: u8 = 26;
    const R_ROW: u8 = 27;
    const R_H: u8 = 28;
    const R_KH: u8 = 29;
    const R_HK: u8 = 30;
    const R_HV: u8 = 31;
    const R_QKV_B: u8 = 32;   // conv_ch_local * 4
    const R_AB_B: u8 = 33;    // ab_stride * 4
    const R_OUT_B: u8 = 34;   // hv_local * 512
    const R_TCUR: u8 = 35;
    const R_MREAL: u8 = 36;
    const R_DT: u8 = 37;
    const R_A: u8 = 38;
    const R_VJ: u8 = 39;
    const R_ALPHA: u8 = 40;
    const R_BETA: u8 = 41;
    const R_DECAY: u8 = 42;
    const R_S0: u8 = 43;
    const R_T0: u8 = 44;
    const R_T1: u8 = 45;
    const R_T2: u8 = 46;
    const R_T3: u8 = 47;
    const R_4: u8 = 48;       // max GPR = R48 <= 61 under regs=64!

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_HK, Src::Cbuf(0, P0 + 60), Ctrl::stall(1));
    a.mov(R_HV, Src::Cbuf(0, P0 + 64), Ctrl::stall(1));
    a.mov(R_AB_B, Src::Cbuf(0, P0 + 68), Ctrl::stall(1));
    a.mov(R_MREAL, Src::Cbuf(0, P0 + 72), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_T3, R_HV, Src::Imm(7), RZ, Ctrl::stall(6)); // hv * 128
    a.lea(R_ROW, R_T1, Src::Reg(R_T2), 3, None, Ctrl::stall(6));
    let l_exit = a.label();
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_T3), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // h = row >> 7, kh = h % hk
    a.shf_r_u32(R_H, RZ, Src::Imm(7), R_ROW, Ctrl::stall(6));
    a.mov(R_KH, Src::Reg(R_H), Ctrl::stall(6));
    a.lop3(R_T2, R_HK, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    let l_mod = a.label();
    let l_mod_done = a.label();
    a.bind(l_mod);
    a.isetp(0, IntCmp::Lt, false, R_KH, Src::Reg(R_HK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_mod_done, Ctrl::stall(5));
    a.iadd3(R_KH, R_KH, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_mod, Ctrl::stall(5));
    a.bind(l_mod_done);

    // Byte strides per token:
    //   R_OUT_B = hv * 512
    //   R_QKV_B = (2*hk + hv) * 512 = hk * 1024 + hv * 512
    //   R_AB_B  = ab_stride * 4
    a.shf_l(R_OUT_B, R_HV, Src::Imm(9), RZ, Ctrl::stall(1));
    a.shf_l(R_T0, R_HK, Src::Imm(10), RZ, Ctrl::stall(1));
    a.shf_l(R_AB_B, R_AB_B, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_QKV_B, R_T0, Src::Reg(R_OUT_B), Src::Reg(RZ), None, Ctrl::stall(1));

    // Load per-head constants dt_bias[h] & ssm_a[h] ONCE (using R_PA/R_PB temporarily with RD bar 4!)
    a.imad_wide(R_PA, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    a.imad_wide(R_PB, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_DT, R_PA, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_A, R_PB, 0, Ctrl::stall(1).with_wr(1).with_rd(4));

    // Load state M[h, j, lane*4] ONCE!
    a.mov(R_T0, Src::Imm(512), Ctrl::stall(6));
    a.imad_wide(R_PSTATE, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 40), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSTATE, R_PSTATE, R_T0, 0);
    a.ldg_e(MemSize::B128, R_M, R_PSTATE, 0, Ctrl::stall(1).with_wr(2));

    // Setup token-0 pointers: R_PQ, R_PK, R_PV, R_PA (alpha), R_PB (beta), R_PO (out)
    a.shf_l(R_T0, R_KH, Src::Imm(7), RZ, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PQ, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_HK, Src::Imm(9), RZ, Ctrl::stall(6)); // hk * 512 bytes
    add_u64_reg(&mut a, R_PK, R_PQ, R_T1, 0);

    a.shf_l(R_T0, R_HK, Src::Imm(8), RZ, Ctrl::stall(6)); // 2 * hk * 128
    a.iadd3(R_T0, R_T0, Src::Reg(R_ROW), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PV, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));

    a.imad_wide(R_PA, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PB, R_H, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_ROW, Src::Reg(R_4), Src::Cbuf(0, P0 + 48), false, Ctrl::stall(1));
    a.mov(R_TCUR, Src::Reg(RZ), Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2)));

    // Lane 0 predicate P2 = (lane == 0) preserved across loop!
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // Main token loop: t = 0..m_real with ZERO state VRAM loads/stores!
    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_TCUR, Src::Reg(R_MREAL), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.ldg_e(MemSize::B128, R_Q, R_PQ, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_K, R_PK, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_VJ, R_PV, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_ALPHA, R_PA, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_BETA, R_PB, 0, Ctrl::stall(5).with_wr(1));

    // L2-norm Q * (1/sqrt(128))
    a.fmul(R_S0, R_Q, Src::Reg(R_Q), Ctrl::stall(6).with_wait(1 << 0));
    a.ffma(R_S0, R_Q + 1, Src::Reg(R_Q + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_Q + 2, Src::Reg(R_Q + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_Q + 3, Src::Reg(R_Q + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);
    a.mov(R_T0, Src::Cbuf(0, P0 + 56), Ctrl::stall(6));
    a.fadd(R_S0, R_S0, Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_T0, R_S0, R_T1, R_T2, R_T3, 3);
    a.fmul(R_T0, R_T0, Src::Imm((1.0f32 / 128.0f32.sqrt()).to_bits()), Ctrl::stall(6));
    for r in 0..4u8 {
        a.fmul(R_Q + r, R_Q + r, Src::Reg(R_T0), Ctrl::stall(if r == 3 { 6 } else { 1 }));
    }

    // L2-norm K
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

    // beta_sig = sigmoid(beta), decay = exp2(softplus(alpha + dt_bias) * ssm_a * LOG2_E)
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_sigmoid_f32(&mut a, R_BETA, R_BETA, R_T0, R_T1, 3);

    a.fadd(R_T0, R_ALPHA, Src::Reg(R_DT), Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(20.0f32.to_bits()), Ctrl::stall(6));
    a.fmnmx(R_T2, R_T0, Src::Reg(R_T1), false, Ctrl::stall(6));
    a.fmul(R_T2, R_T2, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6));
    a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(3));
    a.mov(R_T3, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 3));
    a.mufu_lg2(R_T2, R_T2, Ctrl::stall(5).with_wr(3));
    a.fmul(R_T2, R_T2, Src::Imm(std::f32::consts::LN_2.to_bits()), Ctrl::stall(6).with_wait(1 << 3));
    a.fsetp(0, FloatCmp::OrdGt, R_T0, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_T2, R_T0, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6));
    a.fmul(R_T2, R_T2, Src::Reg(R_A), Ctrl::stall(6));
    a.fmul(R_T2, R_T2, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6));
    a.mufu_ex2(R_DECAY, R_T2, Ctrl::stall(5).with_wr(3));

    // 1. Decay M *= decay
    a.fmul(R_M, R_M, Src::Reg(R_DECAY), Ctrl::stall(1).with_wait(1 << 3));
    a.fmul(R_M + 1, R_M + 1, Src::Reg(R_DECAY), Ctrl::stall(1));
    a.fmul(R_M + 2, R_M + 2, Src::Reg(R_DECAY), Ctrl::stall(1));
    a.fmul(R_M + 3, R_M + 3, Src::Reg(R_DECAY), Ctrl::stall(6));

    // 2. sk = warp_sum(M * k)
    a.fmul(R_S0, R_M, Src::Reg(R_K), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 1, Src::Reg(R_K + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 2, Src::Reg(R_K + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 3, Src::Reg(R_K + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);

    // 3. d = (v_j - sk) * beta_sig ; 4. M += k * d
    a.fsub(R_S0, R_VJ, R_S0, Ctrl::stall(6));
    a.fmul(R_S0, R_S0, Src::Reg(R_BETA), Ctrl::stall(6));
    a.ffma(R_M, R_K, Src::Reg(R_S0), Src::Reg(R_M), Ctrl::stall(1));
    a.ffma(R_M + 1, R_K + 1, Src::Reg(R_S0), Src::Reg(R_M + 1), Ctrl::stall(1));
    a.ffma(R_M + 2, R_K + 2, Src::Reg(R_S0), Src::Reg(R_M + 2), Ctrl::stall(1));
    a.ffma(R_M + 3, R_K + 3, Src::Reg(R_S0), Src::Reg(R_M + 3), Ctrl::stall(6));

    // 5. o = warp_sum(M * q)
    a.fmul(R_S0, R_M, Src::Reg(R_Q), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 1, Src::Reg(R_Q + 1), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 2, Src::Reg(R_Q + 2), Src::Reg(R_S0), Ctrl::stall(6));
    a.ffma(R_S0, R_M + 3, Src::Reg(R_Q + 3), Src::Reg(R_S0), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S0, R_T0, 3);

    a.guarded(Pred::p(2), |a| {
        a.stg_e(MemSize::B32, R_PO, R_S0, 0, Ctrl::stall(1).with_rd(4));
    });
    a.iadd3(R_TCUR, R_TCUR, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_reg(&mut a, R_PQ, R_PQ, R_QKV_B, 0);
    add_u64_reg(&mut a, R_PK, R_PK, R_QKV_B, 0);
    add_u64_reg(&mut a, R_PV, R_PV, R_QKV_B, 0);
    add_u64_reg(&mut a, R_PA, R_PA, R_AB_B, 0);
    add_u64_reg(&mut a, R_PB, R_PB, R_AB_B, 0);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    add_u64_reg(&mut a, R_PO, R_PO, R_OUT_B, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    // Write final updated M[h, j, 0..128] ONCE back to VRAM!
    a.stg_e(MemSize::B128, R_PSTATE, R_M, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_deltanet_prefill_d128_sm70".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 15. Multi-Token Per-Head Gated RMSNorm (`d = 128`, `grid = (hv_loc, m_real, 1)`)
// ============================================================================

/// Multi-token per-head gated RMSNorm (`d = 128`) supporting arbitrary `z_stride`:
/// `out[t, h, d] = RMSNorm(in[t, h, d], w[d], eps) * SiLU(z[t * z_stride + h * 128 + d])`.
/// Params 44B: `[p_in(0), p_w(8), p_z(16), p_out(24), eps(32), hv_loc(36), z_stride(40)]`.
/// Launch: `grid = (hv_loc, m_real, 1)`, `block = (128, 1, 1)`, `smem = 32 B`, `bar = 1`, `regs = 32`.
pub fn emit_rmsnorm_gated_prefill_d128_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V: u8 = 0;      // 0..3 (LDS.128)
    const R_PIN: u8 = 4;    // 4..5
    const R_PW: u8 = 6;     // 6..7
    const R_PZ: u8 = 8;     // 8..9
    const R_PO: u8 = 10;    // 10..11
    const R_TID: u8 = 12;
    const R_H: u8 = 13;
    const R_TOK: u8 = 14;
    const R_X: u8 = 15;
    const R_W: u8 = 16;
    const R_Z: u8 = 17;
    const R_SS: u8 = 18;
    const R_RSTD: u8 = 19;
    const R_T0: u8 = 20;
    const R_T1: u8 = 21;
    const R_T2: u8 = 22;
    const R_T3: u8 = 23;
    const R_4: u8 = 24;     // max GPR = R24 <= 29 under regs=32!

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b111));

    // in/out elem idx = (tok * hv_loc + h) * 128 + d
    a.imad(R_T0, R_TOK, Src::Cbuf(0, P0 + 36), Src::Reg(R_H), false, Ctrl::stall(6));
    a.lea(R_T0, R_T0, Src::Reg(R_TID), 7, None, Ctrl::stall(1));
    // z elem idx = tok * z_stride + (h * 128 + d)
    a.lea(R_T1, R_H, Src::Reg(R_TID), 7, None, Ctrl::stall(6));
    a.imad(R_T1, R_TOK, Src::Cbuf(0, P0 + 40), Src::Reg(R_T1), false, Ctrl::stall(6));

    a.imad_wide(R_PIN, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PZ, R_T1, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_X, R_PIN, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_W, R_PW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_Z, R_PZ, 0, Ctrl::stall(5).with_wr(2));

    a.fmul(R_SS, R_X, Src::Reg(R_X), Ctrl::stall(6).with_wait(1 << 0));
    emit_warp_sum_f32(&mut a, R_SS, R_T0, 0);
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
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

    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    emit_sigmoid_f32(&mut a, R_T0, R_Z, R_T0, R_T1, 0);
    a.fmul(R_Z, R_Z, Src::Reg(R_T0), Ctrl::stall(6));

    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_X, R_X, Src::Reg(R_Z), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PO, R_X, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_rmsnorm_gated_prefill_d128_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 128,
    }
}

// ============================================================================
// 16. Multi-Token Fused GQA `Q/K-Norm + Partial RoPE + KV-Append`
// ============================================================================

/// Multi-token fused Full-GQA pre-attention kernel (`d = 256`, `rot_dim = 64`):
/// `grid = (nh_loc + nkv_loc, m_real, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`, `bar = 1`, `regs = 48`.
/// Params 108B:
///   `+0x00: p_q_raw`, `+0x08: p_k_tmp`, `+0x10: p_v_tmp`, `+0x18: p_q_w`, `+0x20: p_k_w`,
///   `+0x28: p_cos_tbl`, `+0x30: p_sin_tbl`, `+0x38: p_q_out`, `+0x40: p_k_cache`, `+0x48: p_v_cache`,
///   `+0x50: nh_loc`, `+0x54: nkv_loc`, `+0x58: q_stride`, `+0x5c: k_stride`, `+0x60: v_stride`,
///   `+0x64: start_pos`, `+0x68: eps`.
pub fn emit_gqa_norm_rope_kv_prefill_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V0: u8 = 0;     // 0..3 (LDS.128)
    const R_V1: u8 = 4;     // 4..7 (LDS.128)
    const R_PS: u8 = 8;     // 8..9
    const R_PW: u8 = 10;    // 10..11
    const R_PC: u8 = 12;    // 12..13
    const R_PSIN: u8 = 14;  // 14..15
    const R_PD: u8 = 16;    // 16..17
    const R_PVS: u8 = 18;   // 18..19
    const R_PVD: u8 = 20;   // 20..21
    const R_D: u8 = 22;
    const R_CTA: u8 = 23;
    const R_TOK: u8 = 24;
    const R_POS: u8 = 25;
    const R_H: u8 = 26;
    const R_X: u8 = 27;
    const R_W: u8 = 28;
    const R_V: u8 = 29;
    const R_SS: u8 = 30;
    const R_RSTD: u8 = 31;
    const R_XP: u8 = 32;
    const R_COS: u8 = 33;
    const R_SIN: u8 = 34;
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_T2: u8 = 37;
    const R_T3: u8 = 38;
    const R_4: u8 = 39;     // max GPR = R39 <= 45 under regs=48!

    a.shfl_war();
    a.s2r(R_D, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 80), Ctrl::stall(6).with_wait(0b111)); // nh_loc
    a.iadd3(R_POS, R_TOK, Src::Cbuf(0, P0 + 100), Src::Reg(RZ), None, Ctrl::stall(1)); // start_pos + tok

    a.isetp(2, IntCmp::Ge, false, R_CTA, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_kv = a.label();
    let l_norm = a.label();
    a.bra(Pred::p(2), l_kv, Ctrl::stall(5));

    // Q CTA: h = cta
    //   src = p_q_raw + (tok * q_stride + h * 512 + d) * 4
    //   dst = p_q_out + ((tok * nh_loc + h) * 256 + d) * 4
    a.mov(R_H, Src::Reg(R_CTA), Ctrl::stall(6));
    a.lea(R_T1, R_H, Src::Reg(R_D), 9, None, Ctrl::stall(6)); // h * 512 + d
    a.imad(R_T1, R_TOK, Src::Cbuf(0, P0 + 88), Src::Reg(R_T1), false, Ctrl::stall(1));
    a.imad(R_T2, R_TOK, Src::Reg(R_T0), Src::Reg(R_H), false, Ctrl::stall(6)); // tok*nh_loc + h
    a.lea(R_T2, R_T2, Src::Reg(R_D), 8, None, Ctrl::stall(6));
    a.imad_wide(R_PS, R_T1, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    a.imad_wide(R_PD, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 56), false, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_norm, Ctrl::stall(5));

    // KV CTA: kvh = cta - nh_loc
    //   k_src = p_k_tmp + (tok * k_stride + kvh * 256 + d) * 4
    //   v_src = p_v_tmp + (tok * v_stride + kvh * 256 + d) * 4
    //   k_dst/v_dst = p_k_cache/p_v_cache + ((pos * nkv_loc + kvh) * 256 + d) * 4
    a.bind(l_kv);
    a.lop3(R_T1, R_T0, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_H, R_CTA, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6)); // kvh
    a.lea(R_T3, R_H, Src::Reg(R_D), 8, None, Ctrl::stall(6)); // kvh * 256 + d
    a.imad(R_T1, R_TOK, Src::Cbuf(0, P0 + 92), Src::Reg(R_T3), false, Ctrl::stall(1)); // k_src idx
    a.imad(R_T2, R_TOK, Src::Cbuf(0, P0 + 96), Src::Reg(R_T3), false, Ctrl::stall(1)); // v_src idx
    a.imad(R_T3, R_POS, Src::Cbuf(0, P0 + 84), Src::Reg(R_H), false, Ctrl::stall(6)); // pos*nkv + kvh
    a.lea(R_T3, R_T3, Src::Reg(R_D), 8, None, Ctrl::stall(6)); // kv_dst idx
    a.imad_wide(R_PS, R_T1, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(1));
    a.imad_wide(R_PD, R_T3, Src::Reg(R_4), Src::Cbuf(0, P0 + 64), false, Ctrl::stall(1));
    a.imad_wide(R_PVS, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PVD, R_T3, Src::Reg(R_4), Src::Cbuf(0, P0 + 72), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_V, R_PVS, 0, Ctrl::stall(5).with_wr(2));
    a.stg_e(MemSize::B32, R_PVD, R_V, 0, Ctrl::stall(1).with_wait(1 << 2));

    // Shared d=256 RMSNorm + partial NeoX RoPE (rot_dim = 64, cos/sin at pos * 32 + j)
    a.bind(l_norm);
    a.ldg_e(MemSize::B32, R_X, R_PS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_W, R_PW, 0, Ctrl::stall(5).with_wr(1));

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

    a.mov(R_T0, Src::Cbuf(0, P0 + 104), Ctrl::stall(1)); // eps
    a.mov(R_T1, Src::Imm((1.0f32 / 256.0f32).to_bits()), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.shf_l(R_T0, R_D, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Lt, false, R_D, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_X, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let l_store = a.label();
    a.isetp(0, IntCmp::Ge, false, R_D, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_store, Ctrl::stall(5));

    a.lop3(R_T0, R_D, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_D, Src::Imm(32), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_XP, R_T1, 0, Ctrl::stall(1).with_wr(0));

    // cos/sin idx = pos * 32 + (d & 31)
    a.lea(R_T0, R_POS, Src::Reg(R_T0), 5, None, Ctrl::stall(6));
    a.imad_wide(R_PC, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 40), false, Ctrl::stall(1));
    a.imad_wide(R_PSIN, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 48), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_COS, R_PC, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_SIN, R_PSIN, 0, Ctrl::stall(5).with_wr(1));

    a.fmul(R_T0, R_X, Src::Reg(R_COS), Ctrl::stall(1).with_wait(1 << 1));
    a.fmul(R_T1, R_XP, Src::Reg(R_SIN), Ctrl::stall(6).with_wait(1 << 0));
    a.fsub(R_T2, R_T0, R_T1, Ctrl::stall(1));
    a.fadd(R_T3, R_T0, Src::Reg(R_T1), Ctrl::stall(1));
    a.isetp(0, IntCmp::Lt, false, R_D, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_X, R_T2, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));

    a.bind(l_store);
    a.stg_e(MemSize::B32, R_PD, R_X, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_gqa_norm_rope_kv_prefill_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 256,
    }
}

// ============================================================================
// 17. Multi-Token 8-Warp Causal FlashPrefill (`d = 256`) + Sigmoid Gate
// ============================================================================

/// Multi-token 8-warp causal FlashPrefill (`head_dim = 256`, `block = 256`) + fused sigmoid output gate!
/// `grid = (nh_loc, m_real, 1)`, `block = (256, 1, 1)`, `smem = 8448 B`, `bar = 1`, `regs = 64`.
/// For CTA `(h, tok)`: attends causally over `0 .. start_pos + tok + 1`, reads Q from
/// `p_q[(tok * nh_loc + h) * 256]`, reads gate from `p_q_full[tok * q_stride + h * 512 + 256]`,
/// writes `O[(tok * nh_loc + h) * 256]`.
/// Params 64B:
///   `+0x00: p_q`, `+0x08: p_k`, `+0x10: p_v`, `+0x18: p_q_full`, `+0x20: p_o`,
///   `+0x28: start_pos`, `+0x2c: nh_loc`, `+0x30: nkv_loc`, `+0x34: gqa_ratio`,
///   `+0x38: q_stride`, `+0x3c: scale`.
pub fn emit_attn_prefill_d256_gated_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_Q0: u8 = 0;     // 0..3
    const R_Q1: u8 = 4;     // 4..7
    const R_A0: u8 = 8;     // 8..11
    const R_A1: u8 = 12;    // 12..15
    const R_K0: u8 = 16;    // 16..19
    const R_K1: u8 = 20;    // 20..23
    const R_V0: u8 = 24;    // 24..27
    const R_V1: u8 = 28;    // 28..31
    const R_PK: u8 = 32;    // 32..33
    const R_PV: u8 = 34;    // 34..35
    const R_PG: u8 = 36;    // 36..37
    const R_PO: u8 = 38;    // 38..39
    const R_M: u8 = 40;
    const R_L: u8 = 41;
    const R_T: u8 = 42;
    const R_SEQ: u8 = 43;
    const R_KVS: u8 = 44;
    const R_LANE: u8 = 45;
    const R_H: u8 = 46;
    const R_KVH: u8 = 47;
    const R_S: u8 = 48;
    const R_WARP: u8 = 49;
    const R_SMOFF: u8 = 50;
    const R_TOK: u8 = 51;
    const R_T0: u8 = 52;
    const R_T1: u8 = 53;
    const R_T2: u8 = 54;
    const R_T3: u8 = 55;
    const R_T4: u8 = 56;    // max GPR = R56 <= 61 under regs=64!

    a.shfl_war();
    a.s2r(R_T3, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_SEQ, Src::Cbuf(0, P0 + 40), Ctrl::stall(1)); // start_pos
    a.mov(R_KVS, Src::Cbuf(0, P0 + 48), Ctrl::stall(1)); // nkv_loc
    a.mov(R_T0, Src::Cbuf(0, P0 + 52), Ctrl::stall(6).with_wait(0b111)); // gqa_ratio

    // seq_len = start_pos + tok + 1
    a.iadd3(R_SEQ, R_SEQ, Src::Imm(1), Src::Reg(R_TOK), None, Ctrl::stall(1));
    a.lop3(R_LANE, R_T3, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_T3, Ctrl::stall(6));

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

    // Q & O byte offset: (tok * nh_loc + h) * 1024 + lane * 16
    a.imad(R_T0, R_TOK, Src::Cbuf(0, P0 + 44), Src::Reg(R_H), false, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6)); // lane * 16
    a.lea(R_T0, R_T0, Src::Reg(R_T1), 10, None, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_Q0, R_PK, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_Q1, R_PK, 512, Ctrl::stall(5).with_wr(0).with_rd(4));

    // Gate byte offset: (tok * q_stride + h * 512 + 256 + lane * 4) * 4
    a.shf_l(R_T3, R_H, Src::Imm(9), RZ, Ctrl::stall(1)); // h * 512
    a.shf_l(R_T4, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4
    a.iadd3(R_T3, R_T3, Src::Imm(256), Src::Reg(R_T4), None, Ctrl::stall(6));
    a.imad(R_T3, R_TOK, Src::Cbuf(0, P0 + 56), Src::Reg(R_T3), false, Ctrl::stall(1));
    a.mov(R_T4, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PG, R_T3, Src::Reg(R_T4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));

    // Initial K/V pointers at t = warp: (warp * nkv + kvh) * 1024 + lane * 16
    a.imad(R_T3, R_WARP, Src::Reg(R_KVS), Src::Reg(R_KVH), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_T3, Src::Imm(10), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PV, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    a.shf_l(R_T0, R_WARP, Src::Imm(10), RZ, Ctrl::stall(6));
    a.iadd3(R_SMOFF, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_KVS, R_KVS, Src::Imm(13), RZ, Ctrl::stall(1)); // nkv * 8192

    for r in 0..8u8 {
        a.mov(R_A0 + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.mov(R_M, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));
    a.mov(R_L, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T, Src::Reg(R_WARP), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 60), Ctrl::stall(6)); // scale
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
    a.iadd3(R_T, R_T, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(1));

    a.fmul(R_S, R_Q0, Src::Reg(R_K0), Ctrl::stall(1).with_wait(1 << 0));
    a.fmul(R_T0, R_Q0 + 1, Src::Reg(R_K0 + 1), Ctrl::stall(1));
    a.fmul(R_T1, R_Q0 + 2, Src::Reg(R_K0 + 2), Ctrl::stall(1));
    a.fmul(R_T2, R_Q0 + 3, Src::Reg(R_K0 + 3), Ctrl::stall(3));
    a.ffma(R_S, R_Q1, Src::Reg(R_K1), Src::Reg(R_S), Ctrl::stall(1));
    a.ffma(R_T0, R_Q1 + 1, Src::Reg(R_K1 + 1), Src::Reg(R_T0), Ctrl::stall(1));
    a.ffma(R_T1, R_Q1 + 2, Src::Reg(R_K1 + 2), Src::Reg(R_T1), Ctrl::stall(1));
    a.ffma(R_T2, R_Q1 + 3, Src::Reg(R_K1 + 3), Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_S, R_S, Src::Reg(R_T0), Ctrl::stall(1));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_S, R_S, Src::Reg(R_T1), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_S, R_T0, 2);

    a.fmnmx(R_T0, R_M, Src::Reg(R_S), true, Ctrl::stall(6));
    a.fsub(R_T1, R_M, R_T0, Ctrl::stall(1));
    a.fsub(R_T2, R_S, R_T0, Ctrl::stall(6));
    a.mufu_ex2(R_T1, R_T1, Ctrl::stall(1).with_wr(2));
    a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(2));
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
    a.shf_l(R_T0, R_WARP, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_M, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_L, 32, Ctrl::stall(1).with_rd(4));
    });
    a.sts(MemSize::B128, R_SMOFF, R_A0, 128, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, R_SMOFF, R_A1, 640, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let l_exit = a.label();
    a.isetp(0, IntCmp::Ne, false, R_WARP, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.lds(MemSize::B128, R_Q0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_Q1, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_V0, RZ, 32, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B128, R_V1, RZ, 48, Ctrl::stall(5).with_wr(1));

    a.fmnmx(R_T0, R_Q0, Src::Reg(R_Q0 + 1), true, Ctrl::stall(1).with_wait(1 << 0));
    a.fmnmx(R_T1, R_Q0 + 2, Src::Reg(R_Q0 + 3), true, Ctrl::stall(1));
    a.fmnmx(R_T2, R_Q1, Src::Reg(R_Q1 + 1), true, Ctrl::stall(1));
    a.fmnmx(R_T3, R_Q1 + 2, Src::Reg(R_Q1 + 3), true, Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_T1), true, Ctrl::stall(1));
    a.fmnmx(R_T2, R_T2, Src::Reg(R_T3), true, Ctrl::stall(6));
    a.fmnmx(R_M, R_T0, Src::Reg(R_T2), true, Ctrl::stall(6));

    a.mov(R_L, Src::Reg(RZ), Ctrl::stall(1).with_wait(1 << 1));
    for w in 0..8u8 {
        a.fsub(R_T0, R_Q0 + w, R_M, Ctrl::stall(6));
        a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
        a.fsetp(1, FloatCmp::OrdGt, R_V0 + w, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6));
        a.fsel(R_Q0 + w, R_T0, Src::Reg(RZ), Pred::p(1), Ctrl::stall(6).with_wait(1 << 0));
        a.ffma(R_L, R_V0 + w, Src::Reg(R_Q0 + w), Src::Reg(R_L), Ctrl::stall(6));
    }

    for i in 0..8u8 {
        a.fmul(R_A0 + i, R_A0 + i, Src::Reg(R_Q0), Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    a.shf_l(R_SMOFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    for w in 1..8usize {
        let base = 128 + (w as i32) * 1024;
        a.lds(MemSize::B128, R_K0, R_SMOFF, base, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_K1, R_SMOFF, base + 512, Ctrl::stall(5).with_wr(0));
        let sw = R_Q0 + (w as u8);
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        for i in 0..8u8 {
            a.ffma(R_A0 + i, R_K0 + i, Src::Reg(sw), Src::Reg(R_A0 + i), Ctrl::stall(if i == 7 { 6 } else { 1 }));
        }
    }

    a.ldg_e(MemSize::B128, R_K0, R_PG, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B128, R_K1, R_PG, 512, Ctrl::stall(1).with_wr(1));
    a.mufu_rcp(R_L, R_L, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait((1 << 0) | (1 << 1)));

    for i in 0..8u8 {
        a.fmul(R_A0 + i, R_A0 + i, Src::Reg(R_L), Ctrl::stall(1));
        emit_sigmoid_f32(&mut a, R_T3, R_K0 + i, R_T4, R_T0, 2);
        a.fmul(R_A0 + i, R_A0 + i, Src::Reg(R_T3), Ctrl::stall(6));
    }
    a.stg_e(MemSize::B128, R_PO, R_A0, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B128, R_PO, R_A1, 512, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_attn_prefill_d256_gated_sm70".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 8448,
        block_x: 256,
    }
}

// ============================================================================
// 18. Coalesced FP32 -> BF16 Dual-Output Pack (`STG.E.128` PCIe Burst + VRAM)
// ============================================================================

/// Coalesced `STG.E.128` FP32 -> BF16 (round-to-nearest-even) pack for `TP > 1` prefill AllReduce!
/// Reads 8 contiguous FP32 (`2 × LDG.E.128`) from VRAM, packs to 8 BF16 (`16 B`), and emits ONE
/// coalesced `STG.E.128` (`512 B/warp`!) to pinned PCIe sysmem (`p_dst_sys`) PLUS a local HBM2 copy
/// (`p_dst_vram`) so rank `r` NEVER reads its own shard back over PCIe while staying 0-ULP identical!
///
/// Params 32B: `[p_src_f32(0), p_dst_sys_bf16(8), p_dst_vram_bf16(16), n_elems(24)]` (`n_elems % 8 == 0`).
/// Launch: `grid = ((n_elems / 8 + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`, `smem = 0`.
pub fn emit_pack_f32_to_bf16_128_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_A: u8 = 0;      // 0..3 (LDG.E.128)
    const R_B: u8 = 4;      // 4..7 (LDG.E.128)
    const R_OUT: u8 = 8;    // 8..11 (STG.E.128)
    const R_PS: u8 = 12;    // 12..13
    const R_PD0: u8 = 14;   // 14..15
    const R_PD1: u8 = 16;   // 16..17
    const R_TID: u8 = 18;
    const R_BX: u8 = 19;
    const R_IDX: u8 = 20;
    const R_N8: u8 = 21;
    const R_T0: u8 = 22;
    const R_T1: u8 = 23;
    const R_C7F: u8 = 24;
    const R_16: u8 = 25;
    const R_32: u8 = 26;    // max GPR = R26 <= 29 under regs=32!

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_C7F, Src::Imm(0x7FFF), Ctrl::stall(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_32, Src::Imm(32), Ctrl::stall(5));
    a.shf_r_u32(R_N8, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));

    let l_exit = a.label();
    a.isetp(0, IntCmp::Ge, false, R_IDX, Src::Reg(R_N8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.imad_wide(R_PS, R_IDX, Src::Reg(R_32), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PD0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PD1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B128, R_A, R_PS, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_B, R_PS, 16, Ctrl::stall(5).with_wr(1));

    for pair in 0..4u8 {
        let (ra, rb) = if pair < 2 {
            (R_A + pair * 2, R_A + pair * 2 + 1)
        } else {
            (R_B + (pair - 2) * 2, R_B + (pair - 2) * 2 + 1)
        };
        let w = match pair {
            0 => 1 << 0,
            2 => 1 << 1,
            _ => 0,
        };
        a.shf_r_u32(R_T0, RZ, Src::Imm(16), ra, Ctrl::stall(1).with_wait(w));
        a.shf_r_u32(R_T1, RZ, Src::Imm(16), rb, Ctrl::stall(6));
        a.lop3(R_T0, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.iadd3(ra, ra, Src::Reg(R_C7F), Src::Reg(R_T0), None, Ctrl::stall(1));
        a.iadd3(rb, rb, Src::Reg(R_C7F), Src::Reg(R_T1), None, Ctrl::stall(6));
        a.prmt(R_OUT + pair, ra, Src::Imm(0x7632), rb, Ctrl::stall(if pair == 3 { 6 } else { 1 }));
    }

    a.stg_e(MemSize::B128, R_PD0, R_OUT, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B128, R_PD1, R_OUT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_pack_f32_to_bf16_128_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 19-21. Prefill BF16 AllReduce + Residual Add + Optional RMSNorm (`TP = 2..4`)
// ============================================================================

/// Multi-row BF16 AllReduce + Residual Add + optional RMSNorm (`tp = 2, 3, 4`, `block = 1024`):
/// - Reads `p_s0..p_s{tp-1}` as coalesced `LDG.E.64` BF16 (2.67× less PCIe read traffic on `TP=4`
///   when `p_s[my_rank]` points to local VRAM BF16!), unpacks to exact FP32 in 4 integer ops,
///   reduces in canonical `(s0 + s1) + (s2 + s3) + x` order (0-ULP identical across all ranks!).
/// - When `p_w == 0`: skips `w` loads, SMEM reduction, and `p_y` write (final layer Add-only!).
/// - Supports any `H <= 8192` divisible by 4 (`H = 4096` CTA-uniformly skips Chunk 1!).
///
/// Params (`52 / 60 / 68 B` for `tp = 2 / 3 / 4`):
///   `+0x00: p_x (u64)`, `+0x08: p_w (u64, 0=skip norm)`, `+0x10: p_y (u64)`,
///   `+0x18..: p_s0..p_s{tp-1} (u64 BF16)`, then `H (u32)`, `inv_h (f32)`, `eps (f32)`.
/// Launch: `grid = (m_real, 1, 1)`, `block = (1024, 1, 1)`, `smem = 128 B`, `bar = 1`, `regs = 64`.
pub fn emit_prefill_ar_bf16_rmsnorm_sm70(tp: u8) -> GeneratedKernel {
    assert!((2..=4).contains(&tp), "prefill AR BF16 supports tp=2..4");
    let mut a = Sm70Asm::new();

    const R_X0: u8 = 0;     // 0..3
    const R_X1: u8 = 4;     // 4..7
    const R_W0: u8 = 8;     // 8..11
    const R_W1: u8 = 12;    // 12..15
    const R_S0: u8 = 16;    // 16..19
    const R_S1: u8 = 20;    // 20..23
    const R_S2: u8 = 24;    // 24..27
    const R_S3: u8 = 28;    // 28..31
    const R_PX: u8 = 32;    // 32..33
    const R_PY: u8 = 34;    // 34..35
    const R_P0: u8 = 36;    // 36..37
    const R_P1: u8 = 38;    // 38..39
    const R_P2: u8 = 40;    // 40..41
    const R_P3: u8 = 42;    // 42..43 (reused temporarily for p_w)
    const R_TID: u8 = 44;
    const R_ROW: u8 = 45;
    const R_H: u8 = 46;
    const R_BASE: u8 = 47;
    const R_SS: u8 = 48;
    const R_RSTD: u8 = 49;
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_T2: u8 = 52;
    const R_T3: u8 = 53;
    const R_MASK: u8 = 54;  // 0xFFFF_0000
    const R_2: u8 = 55;     // max GPR = R55 <= 61 under regs=64!

    let p_x = P0;
    let p_w = P0 + 8;
    let p_y = P0 + 16;
    let p_s0 = P0 + 24;
    let p_s1 = P0 + 32;
    let p_s2 = P0 + 40;
    let p_s3 = P0 + 48;
    let p_h = P0 + 24 + (tp as u16) * 8;
    let p_invh = p_h + 4;
    let p_eps = p_h + 8;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, p_h), Ctrl::stall(1));
    a.mov(R_SS, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MASK, Src::Imm(0xFFFF_0000), Ctrl::stall(1));
    a.mov(R_2, Src::Imm(2), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_T2, Src::Cbuf(0, p_w), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, p_w + 4), Ctrl::stall(6));
    a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(2, IntCmp::Ne, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6)); // P2 = do_norm

    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6).with_wait(0b11)); // tid * 4
    a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P1: chunk0
    a.isetp(5, IntCmp::Gt, false, R_H, Src::Imm(4096), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P5: H > 4096
    a.iadd3(R_T2, R_T0, Src::Imm(4096), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(6, IntCmp::Lt, false, R_T2, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P6: chunk1

    // Prefetch `w0` / `w1` early into bar 3 when `p_w != 0` (CTA-uniform branch!)
    let l_skip_w = a.label();
    a.bra(Pred::not_p(2), l_skip_w, Ctrl::stall(5));
    a.imad_wide(R_P3, R_T0, Src::Reg(R_T1), Src::Cbuf(0, p_w), false, Ctrl::stall(6));
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_P3, 0, Ctrl::stall(1).with_wr(3).with_rd(4));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B128, R_W1, R_P3, 16384, Ctrl::stall(1).with_wr(3).with_rd(4));
    });
    a.bind(l_skip_w);

    // Row element base = row * H + tid * 4
    a.imad(R_BASE, R_ROW, Src::Reg(R_H), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.imad_wide(R_PX, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_x), false, Ctrl::stall(1));
    a.imad_wide(R_PY, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_y), false, Ctrl::stall(1));
    a.imad_wide(R_P0, R_BASE, Src::Reg(R_2), Src::Cbuf(0, p_s0), false, Ctrl::stall(1));
    a.imad_wide(R_P1, R_BASE, Src::Reg(R_2), Src::Cbuf(0, p_s1), false, Ctrl::stall(1));
    if tp >= 3 {
        a.imad_wide(R_P2, R_BASE, Src::Reg(R_2), Src::Cbuf(0, p_s2), false, Ctrl::stall(1));
    }
    if tp == 4 {
        a.imad_wide(R_P3, R_BASE, Src::Reg(R_2), Src::Cbuf(0, p_s3), false, Ctrl::stall(1).with_wait(1 << 4));
    }
    a.nop(Ctrl::stall(6));

    // Unpack BF16x4 loaded into (rs, rs+1) in-place backwards -> 4 FP32 in (rs..rs+3)
    let emit_unpack_bf16_inplace = |a: &mut Sm70Asm, rs: u8, wait_mask: u8, end_stall: u8| {
        a.lop3(rs + 3, rs + 1, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(1).with_wait(wait_mask));
        a.shf_l(rs + 2, rs + 1, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(rs + 1, rs, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(1));
        a.shf_l(rs, rs, Src::Imm(16), RZ, Ctrl::stall(end_stall));
    };

    let emit_pass1_chunk = |a: &mut Sm70Asm, pred_idx: u8, rx: u8, off_f32: i32| {
        let off_bf16 = off_f32 / 2;
        a.guarded(Pred::p(pred_idx), |a| {
            // Single parallel HBM2 + PCIe BF16 burst!
            a.ldg_e(MemSize::B128, rx, R_PX, off_f32, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, R_S0, R_P0, off_bf16, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, R_S1, R_P1, off_bf16, Ctrl::stall(if tp == 2 { 5 } else { 1 }).with_wr(0));
            if tp >= 3 {
                a.ldg_e(MemSize::B64, R_S2, R_P2, off_bf16, Ctrl::stall(if tp == 3 { 5 } else { 1 }).with_wr(0));
            }
            if tp == 4 {
                a.ldg_e(MemSize::B64, R_S3, R_P3, off_bf16, Ctrl::stall(5).with_wr(0));
            }

            emit_unpack_bf16_inplace(a, R_S0, 1 << 0, 1);
            emit_unpack_bf16_inplace(a, R_S1, 0, if tp == 2 { 6 } else { 1 });
            if tp >= 3 {
                emit_unpack_bf16_inplace(a, R_S2, 0, if tp == 3 { 6 } else { 1 });
            }
            if tp == 4 {
                emit_unpack_bf16_inplace(a, R_S3, 0, 6);
            }

            // Canonical pairwise sum: 0-ULP identical across all ranks!
            if tp == 2 {
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S1 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
            } else if tp == 3 {
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S1 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S2 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
            } else {
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S1 + k), Ctrl::stall(1));
                }
                for k in 0..4u8 {
                    a.fadd(R_S2 + k, R_S2 + k, Src::Reg(R_S3 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S2 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
            }
            for k in 0..4u8 {
                a.fadd(rx + k, rx + k, Src::Reg(R_S0 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            a.stg_e(MemSize::B128, R_PX, rx, off_f32, Ctrl::stall(1));
            for k in 0..4u8 {
                a.ffma(R_SS, rx + k, Src::Reg(rx + k), Src::Reg(R_SS), Ctrl::stall(6));
            }
        });
    };

    emit_pass1_chunk(&mut a, 1, R_X0, 0);
    let l_p1_done = a.label();
    a.bra(Pred::not_p(5), l_p1_done, Ctrl::stall(5));
    emit_pass1_chunk(&mut a, 6, R_X1, 16384);
    a.bind(l_p1_done);

    // If `p_w == 0` (final layer), skip RMSNorm and exit cleanly!
    let l_exit = a.label();
    a.bra(Pred::not_p(2), l_exit, Ctrl::stall(5));

    // 32-warp single-barrier SMEM reduction (smem[0..128])
    emit_warp_sum_f32(&mut a, R_SS, R_T1, 0);
    a.lop3(R_T1, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T2, R_SS, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, R_S0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_S1, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_S2, RZ, 32, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_S3, RZ, 48, Ctrl::stall(5).with_wr(0));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_S0 + 2, R_S0 + 2, Src::Reg(R_S0 + 3), Ctrl::stall(1));
    a.fadd(R_S1, R_S1, Src::Reg(R_S1 + 1), Ctrl::stall(1));
    a.fadd(R_S1 + 2, R_S1 + 2, Src::Reg(R_S1 + 3), Ctrl::stall(1));
    a.fadd(R_S2, R_S2, Src::Reg(R_S2 + 1), Ctrl::stall(1));
    a.fadd(R_S2 + 2, R_S2 + 2, Src::Reg(R_S2 + 3), Ctrl::stall(1));
    a.fadd(R_S3, R_S3, Src::Reg(R_S3 + 1), Ctrl::stall(1));
    a.fadd(R_S3 + 2, R_S3 + 2, Src::Reg(R_S3 + 3), Ctrl::stall(6));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 2), Ctrl::stall(1));
    a.fadd(R_S1, R_S1, Src::Reg(R_S1 + 2), Ctrl::stall(1));
    a.fadd(R_S2, R_S2, Src::Reg(R_S2 + 2), Ctrl::stall(1));
    a.fadd(R_S3, R_S3, Src::Reg(R_S3 + 2), Ctrl::stall(6));
    a.fadd(R_SS, R_S0, Src::Reg(R_S1), Ctrl::stall(1));
    a.fadd(R_T1, R_S2, Src::Reg(R_S3), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T1), Ctrl::stall(1));

    a.lds(MemSize::B128, R_S0, RZ, 64, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_S1, RZ, 80, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_S2, RZ, 96, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_S3, RZ, 112, Ctrl::stall(5).with_wr(0));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_S0 + 2, R_S0 + 2, Src::Reg(R_S0 + 3), Ctrl::stall(1));
    a.fadd(R_S1, R_S1, Src::Reg(R_S1 + 1), Ctrl::stall(1));
    a.fadd(R_S1 + 2, R_S1 + 2, Src::Reg(R_S1 + 3), Ctrl::stall(1));
    a.fadd(R_S2, R_S2, Src::Reg(R_S2 + 1), Ctrl::stall(1));
    a.fadd(R_S2 + 2, R_S2 + 2, Src::Reg(R_S2 + 3), Ctrl::stall(1));
    a.fadd(R_S3, R_S3, Src::Reg(R_S3 + 1), Ctrl::stall(1));
    a.fadd(R_S3 + 2, R_S3 + 2, Src::Reg(R_S3 + 3), Ctrl::stall(6));
    a.fadd(R_S0, R_S0, Src::Reg(R_S0 + 2), Ctrl::stall(1));
    a.fadd(R_S1, R_S1, Src::Reg(R_S1 + 2), Ctrl::stall(1));
    a.fadd(R_S2, R_S2, Src::Reg(R_S2 + 2), Ctrl::stall(1));
    a.fadd(R_S3, R_S3, Src::Reg(R_S3 + 2), Ctrl::stall(6));
    a.fadd(R_T1, R_S0, Src::Reg(R_S1), Ctrl::stall(1));
    a.fadd(R_T2, R_S2, Src::Reg(R_S3), Ctrl::stall(6));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T1), Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, p_invh), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, p_eps), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T0), Src::Reg(R_T1), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    // Wait for prefetched `w0/w1` (bar 3), scale & store `y`!
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    a.guarded(Pred::p(1), |a| {
        for k in 0..4u8 {
            a.fmul(R_X0 + k, R_X0 + k, Src::Reg(R_RSTD), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.fmul(R_X0 + k, R_X0 + k, Src::Reg(R_W0 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.stg_e(MemSize::B128, R_PY, R_X0, 0, Ctrl::stall(1));
    });
    a.bra(Pred::not_p(5), l_exit, Ctrl::stall(5));
    a.guarded(Pred::p(6), |a| {
        for k in 0..4u8 {
            a.fmul(R_X1 + k, R_X1 + k, Src::Reg(R_RSTD), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        for k in 0..4u8 {
            a.fmul(R_X1 + k, R_X1 + k, Src::Reg(R_W1 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.stg_e(MemSize::B128, R_PY, R_X1, 16384, Ctrl::stall(5));
    });

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("qwen35_prefill_ar{tp}_bf16_rmsnorm_sm70"),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 128,
        block_x: 1024,
    }
}

/// Collect ALL 21 Volta `sm_70` Task 2C prefill kernels for `--audit-sass`.
pub fn all_sm70_qwen35_prefill_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_dequant_q4g32_f16_sm70(),
        emit_dequant_q5g32_f16_sm70(),
        emit_dequant_q6g16_f16_sm70(),
        emit_dequant_iq4xs_f16_sm70(),
        emit_dequant_iq4g32_f16_sm70(),
        emit_dequant_iq3_f16_sm70(true),
        emit_dequant_iq3_f16_sm70(false),
        emit_dequant_q3g16_f16_sm70(),
        emit_dequant_iq2g16_f16_sm70(),
        emit_dequant_q2g16_f16_sm70(),
        emit_dequant_q8g32_f16_sm70(),
        emit_dequant_bf16_f16_sm70(),
        emit_conv1d_silu_prefill_k4_sm70(),
        emit_deltanet_prefill_d128_sm70(),
        emit_rmsnorm_gated_prefill_d128_sm70(),
        emit_gqa_norm_rope_kv_prefill_sm70(),
        emit_attn_prefill_d256_gated_sm70(),
        emit_pack_f32_to_bf16_128_sm70(),
        emit_prefill_ar_bf16_rmsnorm_sm70(2),
        emit_prefill_ar_bf16_rmsnorm_sm70(3),
        emit_prefill_ar_bf16_rmsnorm_sm70(4),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_21_qwen35_prefill_sm70_kernels_pass_static_audit() {
        let ks = all_sm70_qwen35_prefill_kernels();
        assert_eq!(ks.len(), 21);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(rep.ok(), "audit failed for {}: {:?}", k.name, rep.violations);
        }
    }
}
