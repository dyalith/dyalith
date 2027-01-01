//! Pure-Rust NVIDIA Volta (`GV100` / `sm_70`) SASS kernels for modular **Qwen3.5-MoE**,
//! **Qwen4Exp** (`Qwen4-35B-A3B`), and **Qwen3-MoE** inference.
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! ## Hardware Invariants
//! Every emitted kernel obeys GV100 `sm_70` hardware rules and is registered in
//! [`crate::audit_sass`] (`--audit-sass` verifies 0 violations):
//! - Never emits illegal Volta `FADD form=4/5 (0x821/0xA21)` (constants move to GPR first).
//! - Obeys the top-2 reserved GPR rule (`max_gpr_used <= declared_regs - 3`).
//! - Uses explicit `.with_rd(bar)` WAR barriers before modifying `LDG`/`STS` address registers.
//! - Uses warp-uniform loop exits before `SHFL` reductions (zero ITS divergence).
//!
//! ## Kernel Catalog
//! 1. `emit_gemv_f32_f32_sm70`: Exact FP32 GEMV for MoE router logits (`N=64..512`).
//! 2. `emit_moe_router_topk_softmax_sm70`: Single-warp GPU softmax + top-k (`n_expert <= 512`,
//!    `top_k <= 16`, lower-index tie break, optional renorm with `2^-14` lower clamp matching Strata).
//! 3. `emit_moe_expert_gate_up_swiglu_{q8g32,q4g32,q5g32,q6g16,iq4g32,bf16}_sm70`:
//!    Indexed active-expert fused Gate + Up + SiLU*Up GEMV (`grid.y = top_k`).
//! 4. `emit_moe_expert_down_weighted_{q8g32,q4g32,q5g32,q6g16,iq4g32,bf16}_sm70`:
//!    Indexed active-expert Down GEMV with ordered FMA weighted reduction across `0..top_k`.
//! 5. `emit_moe_shared_expert_gate_add_sm70`: Fused `routed + sigmoid(dot(x, w_gate)) * shared`.
//! 6. `qwen4exp` Hyper-Connections, sigmoid-gated GDN RMSNorm, and layer-1 PLE kernels:
//!    - `emit_rmsnorm_gated_sigmoid_d128_f32_sm70`
//!    - `emit_rmsnorm_per_stream_f32_sm70`
//!    - `emit_hc_silu_scale_f32_sm70`
//!    - `emit_hc_mix_mean_sigmoid_f32_sm70`
//!    - `emit_hc_combine_f32_sm70`
//!    - `emit_ple_gate_f32_sm70`
//!    - `emit_ple_conv_dilated3_silu_add_f32_sm70`

use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_LANEID, SR_TID_X,
};

const P0: u16 = 0x160;

#[inline]
fn add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_warp_sum_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

fn emit_warp_max_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fmnmx(val, val, Src::Reg(tmp), true, Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

/// Full 24-bit FP32 `dst = rsqrt(x)` (SFU `MUFU.RSQ` + 1 Newton-Raphson step).
fn emit_rsqrt_nr_f32(a: &mut Sm70Asm, dst: u8, x: u8, t1: u8, t2: u8, t3: u8, wr_bar: u8) {
    a.mufu_rsq(dst, x, Ctrl::stall(5).with_wr(wr_bar));
    a.fmul(t1, dst, Src::Reg(dst), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.mov(t2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(t3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(t2, x, Src::Reg(t2), Ctrl::stall(6));
    a.ffma(t1, t2, Src::Reg(t1), Src::Reg(t3), Ctrl::stall(6));
    a.fmul(dst, dst, Src::Reg(t1), Ctrl::stall(6));
}

/// `dst = 1.0 / (1.0 + exp2(-x * LOG2_E))`. `one_tmp` must not alias `x` or `tmp`.
fn emit_sigmoid_f32(a: &mut Sm70Asm, dst: u8, x: u8, tmp: u8, one_tmp: u8, wr_bar: u8) {
    a.fmul(tmp, x, Src::Imm((-std::f32::consts::LOG2_E).to_bits()), Ctrl::stall(6));
    a.mufu_ex2(tmp, tmp, Ctrl::stall(5).with_wr(wr_bar));
    a.mov(one_tmp, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
    a.fadd(tmp, tmp, Src::Reg(one_tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.mufu_rcp(dst, tmp, Ctrl::stall(5).with_wr(wr_bar));
    a.nop(Ctrl::stall(1).with_wait(1 << wr_bar));
}

// ============================================================================
// 1. Exact FP32 GEMV (Router Logits) & GPU MoE Router Softmax + Top-K + Renorm
// ============================================================================

/// Exact FP32 decode GEMV: `y[0..N] = W[N, K] * x[0..K]` (`LDG.E.128`, 1 warp/row, 8 rows/CTA).
///
/// Params at `c[0][0x160]` (32 bytes): `[p_w: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 32`.
pub fn emit_gemv_f32_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_W: u8 = 0;    // 0..3 (LDG.128)
    const R_X: u8 = 4;    // 4..7 (LDG.128)
    const R_ACC: u8 = 8;  // 8..11
    const R_PW: u8 = 12;  // 12..13
    const R_PX: u8 = 14;  // 14..15
    const R_PY: u8 = 16;  // 16..17
    const R_K: u8 = 18;
    const R_KBASE: u8 = 19;
    const R_KPOS: u8 = 20;
    const R_LANE: u8 = 21;
    const R_ROW: u8 = 22;
    const R_T0: u8 = 23;
    const R_T1: u8 = 24; // max R24 <= 29 under regs=32

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 28), Ctrl::stall(1));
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

    // p_w = p_w_base + row * (K * 4) + lane * 16
    a.shf_l(R_T0, R_K, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PW, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PW, R_PW, R_T0, 0);

    // p_x = p_x_base + lane * 16
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_W, R_PW, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
        a.ldg_e_const(MemSize::B128, R_X, R_PX, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
    });
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(128), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(128), Src::Reg(RZ), None, Ctrl::stall(1));
    a.guarded(Pred::p(2), |a| {
        a.ffma(R_ACC, R_W, Src::Reg(R_X), Src::Reg(R_ACC), Ctrl::stall(1).with_wait(0b11));
        a.ffma(R_ACC + 1, R_W + 1, Src::Reg(R_X + 1), Src::Reg(R_ACC + 1), Ctrl::stall(1));
        a.ffma(R_ACC + 2, R_W + 2, Src::Reg(R_X + 2), Src::Reg(R_ACC + 2), Ctrl::stall(1));
        a.ffma(R_ACC + 3, R_W + 3, Src::Reg(R_X + 3), Src::Reg(R_ACC + 3), Ctrl::stall(6));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    add_u64_imm(&mut a, R_PW, 512, 0);
    add_u64_imm(&mut a, R_PX, 512, 0);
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

    GeneratedKernel {
        name: "qwen35moe_gemv_f32_f32_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// GPU MoE router softmax + top-k selection + optional renormalization (`n_expert <= 512`, `top_k <= 16`).
///
/// Exact tie-breaking picks the lower expert index when two probabilities are equal.
/// When `renorm != 0`, normalizes selected weights by `max(sum(selected), 2^-14)` (matching
/// Strata `native_router.cu` and `llama.cpp`).
///
/// Params at `c[0][0x160]` (36 bytes):
///   `[p_logits: u64, p_ids: u64, p_weights: u64, n_expert: u32, top_k: u32, renorm: u32]`.
/// Launch: `grid = (1, 1, 1)`, `block = (32, 1, 1)`, `smem = 2112 B`, `regs = 32`, `barriers = 1`.
pub fn emit_moe_router_topk_softmax_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_PL: u8 = 0;     // 0..1
    const R_PI: u8 = 2;     // 2..3
    const R_PW: u8 = 4;     // 4..5
    const R_LANE: u8 = 6;
    const R_NE: u8 = 7;
    const R_TOPK: u8 = 8;
    const R_RENORM: u8 = 9;
    const R_BASE: u8 = 10;
    const R_IDX: u8 = 11;
    const R_SO: u8 = 12;
    const R_V: u8 = 13;
    const R_MAX: u8 = 14;
    const R_SUM: u8 = 15;
    const R_INV: u8 = 16;
    const R_RANK: u8 = 17;
    const R_BV: u8 = 18;
    const R_BI: u8 = 19;
    const R_TV: u8 = 20;
    const R_TI: u8 = 21;
    const R_SELSUM: u8 = 22;
    const R_NEGINF: u8 = 23;
    const R_4: u8 = 24;
    const R_T0: u8 = 25; // max R25 <= 29 under regs=32

    a.shfl_war();
    a.s2r(R_LANE, SR_LANEID, Ctrl::stall(5).with_wr(0));
    a.mov(R_NE, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 28), Ctrl::stall(1));
    a.mov(R_RENORM, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_NEGINF, Src::Imm(0xFF80_0000u32), Ctrl::stall(1)); // -INFINITY
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_MAX, Src::Reg(R_NEGINF), Ctrl::stall(1));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(1 << 0));

    // Pass 1: Load logits[0..n_expert] into SMEM[0..n_expert*4] and find max.
    let l_p1 = a.label();
    let l_p1_done = a.label();
    a.bind(l_p1);
    a.isetp(0, IntCmp::Ge, false, R_BASE, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p1_done, Ctrl::stall(5));
    a.iadd3(R_IDX, R_BASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.imad_wide(R_PL, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_V, R_PL, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        a.shf_l(R_SO, R_IDX, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_SO, R_V, 0, Ctrl::stall(5).with_wait(1 << 0).with_rd(4));
        a.fmnmx(R_MAX, R_MAX, Src::Reg(R_V), true, Ctrl::stall(6));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.iadd3(R_BASE, R_BASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_p1, Ctrl::stall(5));
    a.bind(l_p1_done);

    emit_warp_max_f32(&mut a, R_MAX, R_T0, 0);

    // Pass 2: exp2((v - max) * LOG2_E) into SMEM and accumulate sum.
    a.mov(R_SUM, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let l_p2 = a.label();
    let l_p2_done = a.label();
    a.bind(l_p2);
    a.isetp(0, IntCmp::Ge, false, R_BASE, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p2_done, Ctrl::stall(5));
    a.iadd3(R_IDX, R_BASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_SO, R_IDX, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_V, R_SO, 0, Ctrl::stall(5).with_wr(0));
        a.fsub(R_V, R_V, R_MAX, Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(R_V, R_V, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6));
        a.mufu_ex2(R_V, R_V, Ctrl::stall(5).with_wr(1));
        a.sts(MemSize::B32, R_SO, R_V, 0, Ctrl::stall(5).with_wait(1 << 1).with_rd(4));
        a.fadd(R_SUM, R_SUM, Src::Reg(R_V), Ctrl::stall(6));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_BASE, R_BASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_p2, Ctrl::stall(5));
    a.bind(l_p2_done);

    emit_warp_sum_f32(&mut a, R_SUM, R_T0, 0);
    a.mufu_rcp(R_INV, R_SUM, Ctrl::stall(5).with_wr(0));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(1 << 0));

    // Pass 3: Normalize probabilities in SMEM.
    let l_p3 = a.label();
    let l_p3_done = a.label();
    a.bind(l_p3);
    a.isetp(0, IntCmp::Ge, false, R_BASE, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p3_done, Ctrl::stall(5));
    a.iadd3(R_IDX, R_BASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_SO, R_IDX, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_V, R_SO, 0, Ctrl::stall(5).with_wr(0));
        a.fmul(R_V, R_V, Src::Reg(R_INV), Ctrl::stall(6).with_wait(1 << 0));
        a.sts(MemSize::B32, R_SO, R_V, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_BASE, R_BASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_p3, Ctrl::stall(5));
    a.bind(l_p3_done);

    // Pass 4: Iterative top-k selection (`rank = 0..top_k`) with exact lower-index tie-breaking.
    a.mov(R_SELSUM, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_RANK, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(3, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    let l_rk = a.label();
    let l_rk_done = a.label();
    a.bind(l_rk);
    a.isetp(0, IntCmp::Ge, false, R_RANK, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_rk_done, Ctrl::stall(5));

    a.mov(R_BV, Src::Reg(R_NEGINF), Ctrl::stall(1));
    a.mov(R_BI, Src::Imm(0x7FFF_FFFFu32), Ctrl::stall(1));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));

    let l_sc = a.label();
    let l_sc_done = a.label();
    a.bind(l_sc);
    a.isetp(0, IntCmp::Ge, false, R_BASE, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_sc_done, Ctrl::stall(5));
    a.iadd3(R_IDX, R_BASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_NE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_SO, R_IDX, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_V, R_SO, 0, Ctrl::stall(5).with_wr(0));
        // P1 = (v == bv) && (idx < bi); P0 = (v > bv)
        a.fsetp(1, FloatCmp::OrdEq, R_V, Src::Reg(R_BV), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
        a.fsetp(0, FloatCmp::OrdGt, R_V, Src::Reg(R_BV), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(1, IntCmp::Lt, false, R_IDX, Src::Reg(R_BI), Pred::p(1), PredOp::And, Ctrl::stall(13));
        a.sel(R_BI, R_IDX, Src::Reg(R_BI), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_BV, R_V, Src::Reg(R_BV), Pred::p(0), Ctrl::stall(1));
        a.sel(R_BI, R_IDX, Src::Reg(R_BI), Pred::p(0), Ctrl::stall(6));
    });
    a.iadd3(R_BASE, R_BASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_sc, Ctrl::stall(5));
    a.bind(l_sc_done);

    // Warp butterfly argmax with exact tie-breaking (all 32 lanes converge to identical winner).
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_TV, R_BV, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_TI, R_BI, delta, Ctrl::stall(5).with_wr(0));
        a.fsetp(1, FloatCmp::OrdEq, R_TV, Src::Reg(R_BV), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
        a.fsetp(0, FloatCmp::OrdGt, R_TV, Src::Reg(R_BV), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(1, IntCmp::Lt, false, R_TI, Src::Reg(R_BI), Pred::p(1), PredOp::And, Ctrl::stall(13));
        a.sel(R_BI, R_TI, Src::Reg(R_BI), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_BV, R_TV, Src::Reg(R_BV), Pred::p(0), Ctrl::stall(1));
        a.sel(R_BI, R_TI, Src::Reg(R_BI), Pred::p(0), Ctrl::stall(6));
    }

    // All 32 lanes accumulate R_SELSUM identically; lane 0 masks SMEM[bi] = -INF,
    // stores id to global memory, and stages bv in SMEM[2048 + rank*4] (zero global L1 RAW hazard!).
    a.fadd(R_SELSUM, R_SELSUM, Src::Reg(R_BV), Ctrl::stall(6));
    a.guarded(Pred::p(3), |a| {
        a.shf_l(R_SO, R_BI, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_SO, R_NEGINF, 0, Ctrl::stall(1).with_rd(4));
        a.shf_l(R_T0, R_RANK, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T0, R_BV, 2048, Ctrl::stall(1).with_rd(4));
        a.imad_wide(R_PI, R_RANK, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PI, R_BI, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.bar_sync(Ctrl::stall(5));
    a.iadd3(R_RANK, R_RANK, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_rk, Ctrl::stall(5));
    a.bind(l_rk_done);

    // Pass 5: Finalize and store weights[0..top_k] from SMEM[2048..], applying optional renorm
    // by `max(selected_sum, 2^-14)`.
    a.mov(R_INV, Src::Imm(1.0f32.to_bits()), Ctrl::stall(1));
    let l_store_w = a.label();
    a.isetp(0, IntCmp::Eq, false, R_RENORM, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_store_w, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(6.103515625e-5f32.to_bits()), Ctrl::stall(6)); // 2^-14 lower clamp
    a.fmnmx(R_SELSUM, R_SELSUM, Src::Reg(R_T0), true, Ctrl::stall(6));
    a.mufu_rcp(R_INV, R_SELSUM, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    a.bind(l_store_w);
    a.isetp(2, IntCmp::Lt, false, R_LANE, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_SO, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_V, R_SO, 2048, Ctrl::stall(5).with_wr(1));
        a.imad_wide(R_PW, R_LANE, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
        a.fmul(R_V, R_V, Src::Reg(R_INV), Ctrl::stall(6).with_wait(1 << 1));
        a.stg_e(MemSize::B32, R_PW, R_V, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_router_topk_softmax_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 2112,
        block_x: 32,
    }
}

// ============================================================================
// 2. Indexed MoE Active-Expert Fused Gate+Up+SiLU GEMVs (`grid.y = top_k`)
// ============================================================================

/// Indexed MoE active-expert fused Gate+Up+SiLU GEMV (`Q8_G32_F32`).
///
/// Computes `act[k_slot, row] = silu(dot(W_gate[ids[k_slot], row], x)) * dot(W_up[ids[k_slot], row], x)`.
/// Params at `c[0][0x160]` (72 bytes):
///   `+0x00: p_g_qs (u64)`, `+0x08: p_g_sc (u64)`, `+0x10: p_u_qs (u64)`, `+0x18: p_u_sc (u64)`,
///   `+0x20: p_x (u64)`, `+0x28: p_ids (u64)`, `+0x30: p_act (u64)`,
///   `+0x38: N (u32)`, `+0x3C: K (u32)`, `+0x40: qs_stride (u32)`, `+0x44: sc_stride (u32)`.
/// Launch: `grid = ((N + 7) / 8, top_k, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 56`.
pub fn emit_moe_expert_gate_up_swiglu_q8g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X: u8 = 4;       // 4..7
    const R_W: u8 = 8;       // 8..11
    const R_DQ: u8 = 12;     // 12..15
    const R_PQS_G: u8 = 16;  // 16..17
    const R_PS_G: u8 = 18;   // 18..19
    const R_PQS_U: u8 = 20;  // 20..21
    const R_PS_U: u8 = 22;   // 22..23
    const R_PX: u8 = 24;     // 24..25
    const R_PY: u8 = 26;     // 26..27
    const R_ACC_G: u8 = 28;
    const R_ACC_U: u8 = 29;
    const R_SC: u8 = 30;
    const R_K: u8 = 31;
    const R_KPOS: u8 = 32;
    const R_KBASE: u8 = 33;
    const R_LANE: u8 = 34;
    const R_ROW: u8 = 35;
    const R_KSLOT: u8 = 36;
    const R_EID: u8 = 37;
    const R_256F: u8 = 38;
    const R_M384: u8 = 39;
    const R_XOR: u8 = 40;
    const R_T0: u8 = 41;
    const R_T1: u8 = 42;
    const R_T2: u8 = 43; // max R43 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_KSLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_K, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1));
    a.mov(R_M384, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC_U, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b111));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Cbuf(0, P0 + 0x38), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // Load active expert_id = p_ids[k_slot]
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_KSLOT, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PY, 0, Ctrl::stall(5).with_wr(0).with_rd(4));

    // Compute row + lane offsets for qs and sc
    a.imad(R_T1, R_ROW, Src::Reg(R_K), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_qs_off

    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_K, Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T2, R_ROW, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_sc_off

    // Base pointers = bank_base + eid * stride + row_off
    a.mov(R_T0, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6).with_wait(1 << 0)); // qs_stride
    a.imad_wide(R_PQS_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS_G, R_PQS_G, R_T1, 0);
    add_u64_reg(&mut a, R_PQS_U, R_PQS_U, R_T1, 0);

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x44), Ctrl::stall(6)); // sc_stride
    a.imad_wide(R_PS_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    a.imad_wide(R_PS_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PS_G, R_PS_G, R_T2, 0);
    add_u64_reg(&mut a, R_PS_U, R_PS_U, R_T2, 0);

    a.mov(R_T0, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Process GATE then UP for this 512-elem K-step (x stays hot in L1).
    for is_up in [false, true] {
        let pqs = if is_up { R_PQS_U } else { R_PQS_G };
        let ps = if is_up { R_PS_U } else { R_PS_G };
        let acc = if is_up { R_ACC_U } else { R_ACC_G };

        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_QS, pqs, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
            a.ldg_e_const(MemSize::B32, R_SC, ps, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
        });
        for r in 0..4u8 {
            a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
        }
        for chunk in 0..4usize {
            let qreg = R_QS + (chunk as u8);
            a.guarded(Pred::p(2), |a| {
                a.ldg_e_const(MemSize::B128, R_X, R_PX, (chunk as i32) * 16, Ctrl::stall(5).with_wr(2).with_rd(4));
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
            a.ffma(acc, R_SC, Src::Reg(R_DQ), Src::Reg(acc), Ctrl::stall(6));
        });
    }

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm(&mut a, R_PQS_G, 512, 0);
    add_u64_imm(&mut a, R_PS_G, 64, 0);
    add_u64_imm(&mut a, R_PQS_U, 512, 0);
    add_u64_imm(&mut a, R_PS_U, 64, 0);
    add_u64_imm(&mut a, R_PX, 2048, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC_G, R_T0, 0);
    emit_warp_sum_f32(&mut a, R_ACC_U, R_T0, 0);

    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // Fused SiLU(acc_g) * acc_u -> p_act[(k_slot * N + row) * 4]
    emit_sigmoid_f32(&mut a, R_T0, R_ACC_G, R_T0, R_T1, 0);
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_ACC_U), Ctrl::stall(6));
    a.imad(R_T0, R_KSLOT, Src::Cbuf(0, P0 + 0x38), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x30), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC_G, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_gate_up_swiglu_q8g32_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Indexed MoE active-expert fused Gate+Up+SiLU GEMV (`Q4_G32_BF16`, lossless for `Q4_K`/`Q4_0`/`Q4_1`).
/// Loads each 1024-elem `x` tile into SMEM once and reuses it for both Gate and Up.
/// Params (72 bytes) identical to `emit_moe_expert_gate_up_swiglu_q8g32_sm70`.
/// Launch: `grid = ((N + 7) / 8, top_k, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 56`, `barriers = 1`.
pub fn emit_moe_expert_gate_up_swiglu_q4g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS_G: u8 = 12;  // 12..13
    const R_PDM_G: u8 = 14;  // 14..15
    const R_PQS_U: u8 = 16;  // 16..17
    const R_PDM_U: u8 = 18;  // 18..19
    const R_PX: u8 = 20;     // 20..21
    const R_PY: u8 = 22;     // 22..23
    const R_W: u8 = 24;      // 24..27
    const R_DQ: u8 = 28;     // 28..31
    const R_SX: u8 = 32;     // 32..35
    const R_ACC_G: u8 = 36;
    const R_ACC_U: u8 = 37;
    const R_DM: u8 = 38;
    const R_NG: u8 = 39;
    const R_GBASE: u8 = 40;
    const R_GTID: u8 = 41;
    const R_LANE: u8 = 42;
    const R_ROW: u8 = 43;
    const R_SROW: u8 = 44;
    const R_SMST: u8 = 45;
    const R_SMLD: u8 = 46;
    const R_16F: u8 = 47;
    const R_KSLOT: u8 = 48;
    const R_EID: u8 = 49;
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_T2: u8 = 52; // max R52 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_KSLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_16F, Src::Imm(0x4180_0000u32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1)); // K
    a.mov(R_ACC_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC_U, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b111));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(6)); // N
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    // Cooperative SMEM offsets
    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(1));

    // Load expert_id = p_ids[k_slot]
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_KSLOT, Src::Reg(R_T2), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PY, 0, Ctrl::stall(5).with_wr(0).with_rd(4));

    // row_qs_off = srow * (K/2) + lane * 16 ; row_dm_off = (srow * ng + lane) * 4
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1)); // K/2
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6)); // ng = K/32
    a.imad(R_T1, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_qs_off

    a.shf_l(R_T2, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T2, R_SROW, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_dm_off

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6).with_wait(1 << 0)); // qs_stride
    a.imad_wide(R_PQS_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS_G, R_PQS_G, R_T1, 0);
    add_u64_reg(&mut a, R_PQS_U, R_PQS_U, R_T1, 0);

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x44), Ctrl::stall(6)); // dm_stride
    a.imad_wide(R_PDM_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    a.imad_wide(R_PDM_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PDM_G, R_PDM_G, R_T2, 0);
    add_u64_reg(&mut a, R_PDM_U, R_PDM_U, R_T2, 0);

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
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.bar_sync(Ctrl::stall(5));

    // Reuse SMEM x-tile for both GATE and UP!
    for is_up in [false, true] {
        let pqs = if is_up { R_PQS_U } else { R_PQS_G };
        let pdm = if is_up { R_PDM_U } else { R_PDM_G };
        let acc = if is_up { R_ACC_U } else { R_ACC_G };

        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_QS, pqs, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
            a.ldg_e_const(MemSize::B32, R_DM, pdm, 0, Ctrl::stall(5).with_wr(2).with_rd(3));
        });
        for r in 0..4u8 {
            a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
            a.mov(R_SX + r, Src::Reg(RZ), Ctrl::stall(1));
        }

        for w in 0..4usize {
            let qreg = R_QS + (w as u8);
            let sm_off = (w as i32) * 32;
            a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
            a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

            let w1 = if w == 0 { 1 << 1 } else { 0 };
            a.shf_l(R_W, qreg, Src::Imm(19), RZ, Ctrl::stall(1).with_wait(w1));
            a.shf_l(R_W + 1, qreg, Src::Imm(15), RZ, Ctrl::stall(1));
            a.shf_l(R_W + 2, qreg, Src::Imm(11), RZ, Ctrl::stall(1));
            a.shf_l(R_W + 3, qreg, Src::Imm(7), RZ, Ctrl::stall(6));
            for k in 0..4u8 {
                a.lop3(R_W + k, R_W + k, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            a.ffma(R_DQ, R_W, Src::Reg(R_X0), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 0));
            for k in 1..4u8 {
                a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X0 + k), Ctrl::stall(1));
            }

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

        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(1));
        a.fadd(R_SX, R_SX, Src::Reg(R_SX + 1), Ctrl::stall(1));
        a.fadd(R_SX + 2, R_SX + 2, Src::Reg(R_SX + 3), Ctrl::stall(6));
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(1));
        a.fadd(R_SX, R_SX, Src::Reg(R_SX + 2), Ctrl::stall(6).with_wait(1 << 2));

        a.guarded(Pred::p(2), |a| {
            a.shf_l(R_T0, R_DM, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_T1, R_DM, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
            a.ffma(R_T1, R_T0, Src::Reg(R_16F), Src::Reg(R_T1), Ctrl::stall(6));
            a.lop3(R_T1, R_T1, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6));
            a.ffma(acc, R_T0, Src::Reg(R_DQ), Src::Reg(acc), Ctrl::stall(6));
            a.ffma(acc, R_T1, Src::Reg(R_SX), Src::Reg(acc), Ctrl::stall(6));
        });
    }

    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PQS_G, 512, 0);
    add_u64_imm(&mut a, R_PDM_G, 128, 0);
    add_u64_imm(&mut a, R_PQS_U, 512, 0);
    add_u64_imm(&mut a, R_PDM_U, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC_G, R_T0, 0);
    emit_warp_sum_f32(&mut a, R_ACC_U, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    emit_sigmoid_f32(&mut a, R_T0, R_ACC_G, R_T0, R_T1, 0);
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_ACC_U), Ctrl::stall(6));
    a.imad(R_T0, R_KSLOT, Src::Cbuf(0, P0 + 0x38), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x30), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC_G, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_gate_up_swiglu_q4g32_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// Indexed MoE active-expert fused Gate+Up+SiLU GEMV (`IQ4_G32_F32`, 0.0-error lossless for `IQ4_XS`/`IQ4_NL`).
/// Params (72 bytes) identical to `emit_moe_expert_gate_up_swiglu_q8g32_sm70`.
/// Launch: `grid = ((N + 7) / 8, top_k, 1)`, `block = (256, 1, 1)`, `smem = 4736 B`, `regs = 56`, `barriers = 1`.
pub fn emit_moe_expert_gate_up_swiglu_iq4g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS_G: u8 = 12;  // 12..13
    const R_PSC_G: u8 = 14;  // 14..15
    const R_PQS_U: u8 = 16;  // 16..17
    const R_PSC_U: u8 = 18;  // 18..19
    const R_PX: u8 = 20;     // 20..21
    const R_PY: u8 = 22;     // 22..23
    const R_W: u8 = 24;      // 24..27
    const R_DQ: u8 = 28;     // 28..31
    const R_NI: u8 = 32;     // 32..35
    const R_ACC_G: u8 = 36;
    const R_ACC_U: u8 = 37;
    const R_SC: u8 = 38;
    const R_NG: u8 = 39;
    const R_GBASE: u8 = 40;
    const R_GTID: u8 = 41;
    const R_LANE: u8 = 42;
    const R_ROW: u8 = 43;
    const R_SROW: u8 = 44;
    const R_SMST: u8 = 45;
    const R_SMLD: u8 = 46;
    const R_KSLOT: u8 = 47;
    const R_EID: u8 = 48;
    const R_T0: u8 = 49;
    const R_T1: u8 = 50;
    const R_T2: u8 = 51; // max R51 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_KSLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1));
    a.mov(R_ACC_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC_U, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b111));

    // Thread-0 init of 64B KVALUES_IQ4NL LUT in SMEM[4608..4672)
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
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(1));

    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_KSLOT, Src::Reg(R_T2), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PY, 0, Ctrl::stall(5).with_wr(0).with_rd(4));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad(R_T1, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    a.shf_l(R_T2, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T2, R_SROW, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(R_PQS_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS_G, R_PQS_G, R_T1, 0);
    add_u64_reg(&mut a, R_PQS_U, R_PQS_U, R_T1, 0);

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x44), Ctrl::stall(6));
    a.imad_wide(R_PSC_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    a.imad_wide(R_PSC_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC_G, R_PSC_G, R_T2, 0);
    add_u64_reg(&mut a, R_PSC_U, R_PSC_U, R_T2, 0);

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
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(5).with_wr(0).with_rd(5));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
    a.bar_sync(Ctrl::stall(5));

    for is_up in [false, true] {
        let pqs = if is_up { R_PQS_U } else { R_PQS_G };
        let psc = if is_up { R_PSC_U } else { R_PSC_G };
        let acc = if is_up { R_ACC_U } else { R_ACC_G };

        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_QS, pqs, 0, Ctrl::stall(1).with_wr(1).with_rd(5));
            a.ldg_e_const(MemSize::B32, R_SC, psc, 0, Ctrl::stall(5).with_wr(2).with_rd(5));
        });
        for r in 0..4u8 {
            a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
        }
        for w in 0..4usize {
            let qreg = R_QS + (w as u8);
            let sm_off = (w as i32) * 32;
            a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
            a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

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
            for k in 1..4u8 {
                a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
            }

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
            for k in 1..4u8 {
                a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X1 + k), Src::Reg(R_DQ + k), Ctrl::stall(if w == 3 && k == 3 { 6 } else { 1 }));
            }
        }
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
        a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(6));
        a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(6).with_wait(1 << 2));
        a.guarded(Pred::p(2), |a| {
            a.ffma(acc, R_SC, Src::Reg(R_DQ), Src::Reg(acc), Ctrl::stall(6));
        });
    }

    a.nop(Ctrl::stall(1).with_wait(1 << 5));
    add_u64_imm(&mut a, R_PQS_G, 512, 0);
    add_u64_imm(&mut a, R_PSC_G, 128, 0);
    add_u64_imm(&mut a, R_PQS_U, 512, 0);
    add_u64_imm(&mut a, R_PSC_U, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC_G, R_T0, 0);
    emit_warp_sum_f32(&mut a, R_ACC_U, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    emit_sigmoid_f32(&mut a, R_T0, R_ACC_G, R_T0, R_T1, 0);
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_ACC_U), Ctrl::stall(6));
    a.imad(R_T0, R_KSLOT, Src::Cbuf(0, P0 + 0x38), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x30), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC_G, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_gate_up_swiglu_iq4g32_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4736,
        block_x: 256,
    }
}

/// Indexed MoE active-expert fused Gate+Up+SiLU GEMV (`Q5_G32_BF16`, lossless for `Q5_K`).
/// Params (72 bytes) identical to `emit_moe_expert_gate_up_swiglu_q8g32_sm70`.
/// Launch: `grid = ((N + 7) / 8, top_k, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 64`, `barriers = 1`.
pub fn emit_moe_expert_gate_up_swiglu_q5g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS_G: u8 = 12;  // 12..13
    const R_PAX_G: u8 = 14;  // 14..15
    const R_PQS_U: u8 = 16;  // 16..17
    const R_PAX_U: u8 = 18;  // 18..19
    const R_PX: u8 = 20;     // 20..21
    const R_PY: u8 = 22;     // 22..23
    const R_AUX: u8 = 24;    // 24..25 (even pair: R24=dm, R25=qh)
    const R_W: u8 = 26;      // 26..29
    const R_H: u8 = 30;      // 30..33
    const R_DQ: u8 = 34;     // 34..37
    const R_SX: u8 = 38;     // 38..41
    const R_ACC_G: u8 = 42;
    const R_ACC_U: u8 = 43;
    const R_NG: u8 = 44;
    const R_GBASE: u8 = 45;
    const R_GTID: u8 = 46;
    const R_LANE: u8 = 47;
    const R_ROW: u8 = 48;
    const R_SROW: u8 = 49;
    const R_SMST: u8 = 50;
    const R_SMLD: u8 = 51;
    const R_32F: u8 = 52;
    const R_KSLOT: u8 = 53;
    const R_EID: u8 = 54;
    const R_T0: u8 = 55;
    const R_T1: u8 = 56;
    const R_T2: u8 = 57; // max R57 <= 61 under regs=64

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_KSLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_32F, Src::Imm(0x4200_0000u32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1));
    a.mov(R_ACC_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC_U, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b111));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(1));

    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_KSLOT, Src::Reg(R_T2), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PY, 0, Ctrl::stall(5).with_wr(0).with_rd(4));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad(R_T1, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    a.shf_l(R_T2, R_NG, Src::Imm(3), RZ, Ctrl::stall(6)); // ng * 8
    a.imad(R_T2, R_SROW, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8
    a.iadd3(R_T2, R_T2, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(R_PQS_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS_G, R_PQS_G, R_T1, 0);
    add_u64_reg(&mut a, R_PQS_U, R_PQS_U, R_T1, 0);

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x44), Ctrl::stall(6));
    a.imad_wide(R_PAX_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    a.imad_wide(R_PAX_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PAX_G, R_PAX_G, R_T2, 0);
    add_u64_reg(&mut a, R_PAX_U, R_PAX_U, R_T2, 0);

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
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.bar_sync(Ctrl::stall(5));

    for is_up in [false, true] {
        let pqs = if is_up { R_PQS_U } else { R_PQS_G };
        let pax = if is_up { R_PAX_U } else { R_PAX_G };
        let acc = if is_up { R_ACC_U } else { R_ACC_G };

        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_QS, pqs, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
            a.ldg_e_const(MemSize::B64, R_AUX, pax, 0, Ctrl::stall(5).with_wr(2).with_rd(3));
        });
        for r in 0..4u8 {
            a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
            a.mov(R_SX + r, Src::Reg(RZ), Ctrl::stall(1));
        }

        for w in 0..4usize {
            let qreg = R_QS + (w as u8);
            let sm_off = (w as i32) * 32;
            a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
            a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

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
            a.shf_l(R_T0, R_AUX, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_T1, R_AUX, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
            a.ffma(R_T1, R_T0, Src::Reg(R_32F), Src::Reg(R_T1), Ctrl::stall(6));
            a.lop3(R_T1, R_T1, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6));
            a.ffma(acc, R_T0, Src::Reg(R_DQ), Src::Reg(acc), Ctrl::stall(6));
            a.ffma(acc, R_T1, Src::Reg(R_SX), Src::Reg(acc), Ctrl::stall(6));
        });
    }

    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PQS_G, 512, 0);
    add_u64_imm(&mut a, R_PAX_G, 256, 0);
    add_u64_imm(&mut a, R_PQS_U, 512, 0);
    add_u64_imm(&mut a, R_PAX_U, 256, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC_G, R_T0, 0);
    emit_warp_sum_f32(&mut a, R_ACC_U, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    emit_sigmoid_f32(&mut a, R_T0, R_ACC_G, R_T0, R_T1, 0);
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_ACC_U), Ctrl::stall(6));
    a.imad(R_T0, R_KSLOT, Src::Cbuf(0, P0 + 0x38), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x30), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC_G, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_gate_up_swiglu_q5g32_sm70".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// Indexed MoE active-expert fused Gate+Up+SiLU GEMV (`Q6_G16_BF16`, lossless for `Q6_K`).
/// Params at `c[0][0x160]` (92 bytes):
///   `+0x00: p_g_qs, +0x08: p_g_qh, +0x10: p_g_sc`,
///   `+0x18: p_u_qs, +0x20: p_u_qh, +0x28: p_u_sc`,
///   `+0x30: p_x, +0x38: p_ids, +0x40: p_act`,
///   `+0x48: N, +0x4C: K, +0x50: qs_stride, +0x54: qh_stride, +0x58: sc_stride`.
/// Launch: `grid = ((N + 7) / 8, top_k, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 72`, `barriers = 1`.
pub fn emit_moe_expert_gate_up_swiglu_q6g16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS_G: u8 = 12;  // 12..13
    const R_PQH_G: u8 = 14;  // 14..15
    const R_PSC_G: u8 = 16;  // 16..17
    const R_PQS_U: u8 = 18;  // 18..19
    const R_PQH_U: u8 = 20;  // 20..21
    const R_PSC_U: u8 = 22;  // 22..23
    const R_PX: u8 = 24;     // 24..25
    const R_PY: u8 = 26;     // 26..27
    const R_QH: u8 = 28;     // 28..29 (even pair)
    const R_W: u8 = 30;      // 30..33
    const R_H: u8 = 34;      // 34..37
    const R_DQ: u8 = 38;     // 38..41
    const R_SX: u8 = 42;     // 42..45
    const R_ACC_G: u8 = 46;
    const R_ACC_U: u8 = 47;
    const R_SC: u8 = 48;
    const R_NG: u8 = 49;
    const R_GBASE: u8 = 50;
    const R_GTID: u8 = 51;
    const R_LANE: u8 = 52;
    const R_ROW: u8 = 53;
    const R_SROW: u8 = 54;
    const R_SMST: u8 = 55;
    const R_SMLD: u8 = 56;
    const R_64F: u8 = 57;
    const R_KSLOT: u8 = 58;
    const R_EID: u8 = 59;
    const R_T0: u8 = 60;
    const R_T1: u8 = 61;
    const R_T2: u8 = 62;
    const R_T3: u8 = 63; // max R63 <= 69 under regs=72

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_KSLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_64F, Src::Imm(0x4280_0000u32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x4C), Ctrl::stall(1));
    a.mov(R_ACC_G, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ACC_U, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b111));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x48), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_T0, Ctrl::stall(1));
    a.lop3(R_SMST, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x30), false, Ctrl::stall(1));

    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_KSLOT, Src::Reg(R_T2), Src::Cbuf(0, P0 + 0x38), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PY, 0, Ctrl::stall(5).with_wr(0).with_rd(4));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1)); // K/2
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6)); // ng
    a.imad(R_T1, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_qs_off

    a.shf_l(R_T2, R_NG, Src::Imm(3), RZ, Ctrl::stall(6)); // ng * 8
    a.imad(R_T2, R_SROW, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    a.iadd3(R_T2, R_T2, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_qh_off

    a.shf_l(R_T3, R_NG, Src::Imm(2), RZ, Ctrl::stall(6)); // ng * 4
    a.imad(R_T3, R_SROW, Src::Reg(R_T3), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_sc_off

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x50), Ctrl::stall(6).with_wait(1 << 0)); // qs_stride
    a.imad_wide(R_PQS_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQS_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS_G, R_PQS_G, R_T1, 0);
    add_u64_reg(&mut a, R_PQS_U, R_PQS_U, R_T1, 0);

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x54), Ctrl::stall(6)); // qh_stride
    a.imad_wide(R_PQH_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    a.imad_wide(R_PQH_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQH_G, R_PQH_G, R_T2, 0);
    add_u64_reg(&mut a, R_PQH_U, R_PQH_U, R_T2, 0);

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x58), Ctrl::stall(6)); // sc_stride
    a.imad_wide(R_PSC_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(1));
    a.imad_wide(R_PSC_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PSC_G, R_PSC_G, R_T3, 0);
    add_u64_reg(&mut a, R_PSC_U, R_PSC_U, R_T3, 0);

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
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    a.bar_sync(Ctrl::stall(5));

    for is_up in [false, true] {
        let pqs = if is_up { R_PQS_U } else { R_PQS_G };
        let pqh = if is_up { R_PQH_U } else { R_PQH_G };
        let psc = if is_up { R_PSC_U } else { R_PSC_G };
        let acc = if is_up { R_ACC_U } else { R_ACC_G };

        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_QS, pqs, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
            a.ldg_e_const(MemSize::B64, R_QH, pqh, 0, Ctrl::stall(1).with_wr(1).with_rd(3));
            a.ldg_e_const(MemSize::B32, R_SC, psc, 0, Ctrl::stall(5).with_wr(2).with_rd(3));
        });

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
                a.ffma(acc, R_T1, Src::Reg(R_DQ), Src::Reg(acc), Ctrl::stall(6));
            });
        }
    }

    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PQS_G, 512, 0);
    add_u64_imm(&mut a, R_PQH_G, 256, 0);
    add_u64_imm(&mut a, R_PSC_G, 128, 0);
    add_u64_imm(&mut a, R_PQS_U, 512, 0);
    add_u64_imm(&mut a, R_PQH_U, 256, 0);
    add_u64_imm(&mut a, R_PSC_U, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC_G, R_T0, 0);
    emit_warp_sum_f32(&mut a, R_ACC_U, R_T0, 0);

    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    emit_sigmoid_f32(&mut a, R_T0, R_ACC_G, R_T0, R_T1, 0);
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_ACC_G, R_ACC_G, Src::Reg(R_ACC_U), Ctrl::stall(6));
    a.imad(R_T0, R_KSLOT, Src::Cbuf(0, P0 + 0x48), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x40), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC_G, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_gate_up_swiglu_q6g16_sm70".into(),
        code: a.finish(),
        regs: 72,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// Indexed MoE active-expert fused Gate+Up+SiLU GEMV (`BF16`, native SafeTensors).
/// Reads `x` into `R_X0..R_X1` once per 256-elem step and reuses it in registers for both Gate and Up.
/// Params at `c[0][0x160]` (52 bytes):
///   `+0x00: p_g_w, +0x08: p_u_w, +0x10: p_x, +0x18: p_ids, +0x20: p_act, +0x28: N, +0x2C: K, +0x30: w_stride`.
/// Launch: `grid = ((N + 7) / 8, top_k, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 56`.
pub fn emit_moe_expert_gate_up_swiglu_bf16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_WRAW: u8 = 0;   // 0..3
    const R_X0: u8 = 4;     // 4..7
    const R_X1: u8 = 8;     // 8..11
    const R_W: u8 = 12;     // 12..19
    const R_PW_G: u8 = 20;  // 20..21
    const R_PW_U: u8 = 22;  // 22..23
    const R_PX: u8 = 24;    // 24..25
    const R_PY: u8 = 26;    // 26..27
    const R_ACCG: u8 = 28;  // 28..31
    const R_ACCU: u8 = 32;  // 32..35
    const R_K: u8 = 36;
    const R_KPOS: u8 = 37;
    const R_KBASE: u8 = 38;
    const R_LANE: u8 = 39;
    const R_ROW: u8 = 40;
    const R_KSLOT: u8 = 41;
    const R_EID: u8 = 42;
    const R_MASK: u8 = 43;
    const R_T0: u8 = 44;
    const R_T1: u8 = 45; // max R45 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_KSLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_K, Src::Cbuf(0, P0 + 0x2C), Ctrl::stall(1));
    a.mov(R_MASK, Src::Imm(0xFFFF_0000u32), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_ACCG + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_ACCU + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(0b111));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Cbuf(0, P0 + 0x28), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_KSLOT, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PY, 0, Ctrl::stall(5).with_wr(0).with_rd(4));

    a.shf_l(R_T0, R_K, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.imad(R_T1, R_ROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // row_w_off

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(6).with_wait(1 << 0)); // w_stride
    a.imad_wide(R_PW_G, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW_U, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PW_G, R_PW_G, R_T1, 0);
    add_u64_reg(&mut a, R_PW_U, R_PW_U, R_T1, 0);

    a.mov(R_T0, Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(R_PX, R_LANE, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
        a.ldg_e_const(MemSize::B128, R_X1, R_PX, 16, Ctrl::stall(5).with_wr(1).with_rd(4));
    });
    for is_up in [false, true] {
        let pw = if is_up { R_PW_U } else { R_PW_G };
        let acc = if is_up { R_ACCU } else { R_ACCG };
        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_WRAW, pw, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
            for k in 0..4u8 {
                let w = if k == 0 { 1 << 0 } else { 0 };
                a.shf_l(R_W + k * 2, R_WRAW + k, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(w));
                a.lop3(R_W + k * 2 + 1, R_WRAW + k, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            let wx = if !is_up { 1 << 1 } else { 0 };
            a.ffma(acc, R_W, Src::Reg(R_X0), Src::Reg(acc), Ctrl::stall(1).with_wait(wx));
            a.ffma(acc + 1, R_W + 1, Src::Reg(R_X0 + 1), Src::Reg(acc + 1), Ctrl::stall(1));
            a.ffma(acc + 2, R_W + 2, Src::Reg(R_X0 + 2), Src::Reg(acc + 2), Ctrl::stall(1));
            a.ffma(acc + 3, R_W + 3, Src::Reg(R_X0 + 3), Src::Reg(acc + 3), Ctrl::stall(1));
            a.ffma(acc, R_W + 4, Src::Reg(R_X1), Src::Reg(acc), Ctrl::stall(1));
            a.ffma(acc + 1, R_W + 5, Src::Reg(R_X1 + 1), Src::Reg(acc + 1), Ctrl::stall(1));
            a.ffma(acc + 2, R_W + 6, Src::Reg(R_X1 + 2), Src::Reg(acc + 2), Ctrl::stall(1));
            a.ffma(acc + 3, R_W + 7, Src::Reg(R_X1 + 3), Src::Reg(acc + 3), Ctrl::stall(6));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    add_u64_imm(&mut a, R_PW_G, 512, 0);
    add_u64_imm(&mut a, R_PW_U, 512, 0);
    add_u64_imm(&mut a, R_PX, 1024, 0);
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    for acc in [R_ACCG, R_ACCU] {
        a.fadd(acc, acc, Src::Reg(acc + 1), Ctrl::stall(1));
        a.fadd(acc + 2, acc + 2, Src::Reg(acc + 3), Ctrl::stall(6));
        a.fadd(acc, acc, Src::Reg(acc + 2), Ctrl::stall(6));
        emit_warp_sum_f32(&mut a, acc, R_T0, 0);
    }

    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    emit_sigmoid_f32(&mut a, R_T0, R_ACCG, R_T0, R_T1, 0);
    a.fmul(R_ACCG, R_ACCG, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_ACCG, R_ACCG, Src::Reg(R_ACCU), Ctrl::stall(6));
    a.imad(R_T0, R_KSLOT, Src::Cbuf(0, P0 + 0x28), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACCG, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_gate_up_swiglu_bf16_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 3. Indexed MoE Active-Expert Weighted Down GEMVs (Fused top-k Combine)
// ============================================================================

/// Indexed MoE active-expert weighted Down GEMV (`Q8_G32_F32`).
///
/// Computes `out[row] = sum_{k=0..top_k-1} weights[k] * dot(W_down[ids[k], row], act[k])`
/// using ordered FMA accumulation (first product rounded, subsequent experts FMA-accumulated).
/// Params at `c[0][0x160]` (68 bytes):
///   `+0x00: p_qs, +0x08: p_sc, +0x10: p_act, +0x18: p_ids, +0x20: p_weights, +0x28: p_out`,
///   `+0x30: N, +0x34: K, +0x38: top_k, +0x3C: qs_stride, +0x40: sc_stride`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 56`.
pub fn emit_moe_expert_down_weighted_q8g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X: u8 = 4;       // 4..7
    const R_W: u8 = 8;       // 8..11
    const R_DQ: u8 = 12;     // 12..15
    const R_PQS: u8 = 16;    // 16..17
    const R_PS: u8 = 18;     // 18..19
    const R_PX: u8 = 20;     // 20..21
    const R_PTR: u8 = 22;    // 22..23
    const R_TOT: u8 = 24;
    const R_ACC: u8 = 25;
    const R_SC: u8 = 26;
    const R_WT: u8 = 27;
    const R_EID: u8 = 28;
    const R_KS: u8 = 29;
    const R_TOPK: u8 = 30;
    const R_K: u8 = 31;
    const R_KPOS: u8 = 32;
    const R_KBASE: u8 = 33;
    const R_LANE: u8 = 34;
    const R_ROW: u8 = 35;
    const R_ROW_QS: u8 = 36;
    const R_ROW_SC: u8 = 37;
    const R_256F: u8 = 38;
    const R_M384: u8 = 39;
    const R_XOR: u8 = 40;
    const R_T0: u8 = 41;
    const R_T1: u8 = 42;
    const R_T2: u8 = 43; // max R43 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 0x34), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(1));
    a.mov(R_256F, Src::Imm(0x4380_0000u32), Ctrl::stall(1));
    a.mov(R_M384, Src::Imm((-384.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_TOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Cbuf(0, P0 + 0x30), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // Precompute per-row+lane offsets inside one expert.
    a.imad(R_ROW_QS, R_ROW, Src::Reg(R_K), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_QS, R_ROW_QS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_K, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_ROW_SC, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_LANE, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_SC, R_ROW_SC, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    // Outer loop over active experts `ks = 0..top_k`
    let l_exp = a.label();
    let l_exp_done = a.label();
    a.bind(l_exp);
    a.isetp(0, IntCmp::Ge, false, R_KS, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exp_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_WT, R_PTR, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    // p_qs = base + eid * qs_stride + row_qs ; p_s = base + eid * sc_stride + row_sc
    a.mov(R_T0, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6));
    a.imad_wide(R_PQS, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PS, R_EID, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_ROW_QS, 0);
    add_u64_reg(&mut a, R_PS, R_PS, R_ROW_SC, 0);

    // p_x = p_act + (ks * K + lane * 16) * 4
    a.shf_l(R_T0, R_K, Src::Imm(2), RZ, Ctrl::stall(6)); // K * 4
    a.imad_wide(R_PX, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6)); // lane * 64
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 0);

    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));

    let l_k = a.label();
    let l_k_done = a.label();
    a.bind(l_k);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_k_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
        a.ldg_e_const(MemSize::B32, R_SC, R_PS, 0, Ctrl::stall(5).with_wr(1).with_rd(4));
    });
    a.iadd3(R_KBASE, R_KBASE, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(1));
    for r in 0..4u8 {
        a.mov(R_DQ + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    for chunk in 0..4usize {
        let qreg = R_QS + (chunk as u8);
        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, R_X, R_PX, (chunk as i32) * 16, Ctrl::stall(5).with_wr(2).with_rd(4));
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
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PS, 64, 0);
    add_u64_imm(&mut a, R_PX, 2048, 0);
    a.bra(Pred::TRUE, l_k, Ctrl::stall(5));
    a.bind(l_k_done);

    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Eq, false, R_KS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.fmul(R_T0, R_ACC, Src::Reg(R_WT), Ctrl::stall(1));
    a.ffma(R_T1, R_ACC, Src::Reg(R_WT), Src::Reg(R_TOT), Ctrl::stall(6));
    a.fsel(R_TOT, R_T0, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_KS, R_KS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_exp, Ctrl::stall(5));

    a.bind(l_exp_done);
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T2), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_TOT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_down_weighted_q8g32_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Indexed MoE active-expert weighted Down GEMV (`Q4_G32_BF16`).
/// Params (68 bytes) identical to `emit_moe_expert_down_weighted_q8g32_sm70`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 56`, `barriers = 1`.
pub fn emit_moe_expert_down_weighted_q4g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS: u8 = 12;    // 12..13
    const R_PDM: u8 = 14;    // 14..15
    const R_PX: u8 = 16;     // 16..17
    const R_PTR: u8 = 18;    // 18..19
    const R_W: u8 = 20;      // 20..23
    const R_DQ: u8 = 24;     // 24..27
    const R_SX: u8 = 28;     // 28..31
    const R_TOT: u8 = 32;
    const R_ACC: u8 = 33;
    const R_DM: u8 = 34;
    const R_WT: u8 = 35;
    const R_EID: u8 = 36;
    const R_KS: u8 = 37;
    const R_TOPK: u8 = 38;
    const R_NG: u8 = 39;
    const R_GBASE: u8 = 40;
    const R_GTID: u8 = 41;
    const R_LANE: u8 = 42;
    const R_ROW: u8 = 43;
    const R_SROW: u8 = 44;
    const R_SMST: u8 = 45;
    const R_SMLD: u8 = 46;
    const R_16F: u8 = 47;
    const R_ROW_QS: u8 = 48;
    const R_ROW_DM: u8 = 49;
    const R_TID: u8 = 50;
    const R_T0: u8 = 51;
    const R_T1: u8 = 52; // max R52 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16F, Src::Imm(0x4180_0000u32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x34), Ctrl::stall(1)); // K
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(1));
    a.mov(R_TOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_TID, Ctrl::stall(1));
    a.lop3(R_SMST, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1)); // K/2
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6)); // ng
    a.imad(R_ROW_QS, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_QS, R_ROW_QS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_l(R_T1, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_ROW_DM, R_SROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_DM, R_ROW_DM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    let l_exp = a.label();
    let l_exp_done = a.label();
    a.bind(l_exp);
    a.isetp(0, IntCmp::Ge, false, R_KS, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exp_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_WT, R_PTR, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6));
    a.imad_wide(R_PQS, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PDM, R_EID, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_ROW_QS, 0);
    add_u64_reg(&mut a, R_PDM, R_PDM, R_ROW_DM, 0);

    // p_x = p_act + ks * (K * 4) + tid * 16
    a.shf_l(R_T0, R_NG, Src::Imm(7), RZ, Ctrl::stall(6)); // ng * 128 = K * 4
    a.imad_wide(R_PX, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_TID, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 0);

    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6));

    let l_k = a.label();
    let l_k_done = a.label();
    a.bind(l_k);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_k_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(5));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(5));
        a.ldg_e_const(MemSize::B32, R_DM, R_PDM, 0, Ctrl::stall(5).with_wr(2).with_rd(5));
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
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
    a.bar_sync(Ctrl::stall(5));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

        let w1 = if w == 0 { 1 << 1 } else { 0 };
        a.shf_l(R_W, qreg, Src::Imm(19), RZ, Ctrl::stall(1).with_wait(w1));
        a.shf_l(R_W + 1, qreg, Src::Imm(15), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 2, qreg, Src::Imm(11), RZ, Ctrl::stall(1));
        a.shf_l(R_W + 3, qreg, Src::Imm(7), RZ, Ctrl::stall(6));
        for k in 0..4u8 {
            a.lop3(R_W + k, R_W + k, Src::Imm(0x0078_0000), R_16F, 0xEA, Ctrl::stall(if k == 3 { 6 } else { 1 }));
        }
        a.ffma(R_DQ, R_W, Src::Reg(R_X0), Src::Reg(R_DQ), Ctrl::stall(1).with_wait(1 << 0));
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
        }
        for k in 0..4u8 {
            a.fadd(R_SX + k, R_SX + k, Src::Reg(R_X0 + k), Ctrl::stall(1));
        }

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

    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 1), Ctrl::stall(1));
    a.fadd(R_DQ + 2, R_DQ + 2, Src::Reg(R_DQ + 3), Ctrl::stall(1));
    a.fadd(R_SX, R_SX, Src::Reg(R_SX + 1), Ctrl::stall(1));
    a.fadd(R_SX + 2, R_SX + 2, Src::Reg(R_SX + 3), Ctrl::stall(6));
    a.fadd(R_DQ, R_DQ, Src::Reg(R_DQ + 2), Ctrl::stall(1));
    a.fadd(R_SX, R_SX, Src::Reg(R_SX + 2), Ctrl::stall(6).with_wait(1 << 2));

    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_T0, R_DM, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_T1, R_DM, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
        a.ffma(R_T1, R_T0, Src::Reg(R_16F), Src::Reg(R_T1), Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6));
        a.ffma(R_ACC, R_T0, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
        a.ffma(R_ACC, R_T1, Src::Reg(R_SX), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PDM, 128, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_k, Ctrl::stall(5));
    a.bind(l_k_done);

    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Eq, false, R_KS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.fmul(R_T0, R_ACC, Src::Reg(R_WT), Ctrl::stall(1));
    a.ffma(R_T1, R_ACC, Src::Reg(R_WT), Src::Reg(R_TOT), Ctrl::stall(6));
    a.fsel(R_TOT, R_T0, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_KS, R_KS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_exp, Ctrl::stall(5));

    a.bind(l_exp_done);
    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_TOT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_down_weighted_q4g32_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// Indexed MoE active-expert weighted Down GEMV (`IQ4_G32_F32`).
/// Params (68 bytes) identical to `emit_moe_expert_down_weighted_q8g32_sm70`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4736 B`, `regs = 56`, `barriers = 1`.
pub fn emit_moe_expert_down_weighted_iq4g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS: u8 = 12;    // 12..13
    const R_PSC: u8 = 14;    // 14..15
    const R_PX: u8 = 16;     // 16..17
    const R_PTR: u8 = 18;    // 18..19
    const R_W: u8 = 20;      // 20..23
    const R_DQ: u8 = 24;     // 24..27
    const R_NI: u8 = 28;     // 28..31
    const R_TOT: u8 = 32;
    const R_ACC: u8 = 33;
    const R_SC: u8 = 34;
    const R_WT: u8 = 35;
    const R_EID: u8 = 36;
    const R_KS: u8 = 37;
    const R_TOPK: u8 = 38;
    const R_NG: u8 = 39;
    const R_GBASE: u8 = 40;
    const R_GTID: u8 = 41;
    const R_LANE: u8 = 42;
    const R_ROW: u8 = 43;
    const R_SROW: u8 = 44;
    const R_SMST: u8 = 45;
    const R_SMLD: u8 = 46;
    const R_ROW_QS: u8 = 47;
    const R_ROW_SC: u8 = 48;
    const R_TID: u8 = 49;
    const R_T0: u8 = 50;
    const R_T1: u8 = 51; // max R51 <= 53 under regs=56

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x34), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(1));
    a.mov(R_TOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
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

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_TID, Ctrl::stall(1));
    a.lop3(R_SMST, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad(R_ROW_QS, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_QS, R_ROW_QS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_l(R_T1, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_ROW_SC, R_SROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_SC, R_ROW_SC, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    let l_exp = a.label();
    let l_exp_done = a.label();
    a.bind(l_exp);
    a.isetp(0, IntCmp::Ge, false, R_KS, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exp_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_WT, R_PTR, 0, Ctrl::stall(5).with_wr(5).with_rd(4));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6));
    a.imad_wide(R_PQS, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PSC, R_EID, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_ROW_QS, 0);
    add_u64_reg(&mut a, R_PSC, R_PSC, R_ROW_SC, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(7), RZ, Ctrl::stall(6));
    a.imad_wide(R_PX, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_TID, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 0);

    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6));

    let l_k = a.label();
    let l_k_done = a.label();
    a.bind(l_k);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_k_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
        a.ldg_e_const(MemSize::B32, R_SC, R_PSC, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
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
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X0 + k), Src::Reg(R_DQ + k), Ctrl::stall(1));
        }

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
        for k in 1..4u8 {
            a.ffma(R_DQ + k, R_W + k, Src::Reg(R_X1 + k), Src::Reg(R_DQ + k), Ctrl::stall(if w == 3 && k == 3 { 6 } else { 1 }));
        }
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
    a.bra(Pred::TRUE, l_k, Ctrl::stall(5));
    a.bind(l_k_done);

    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Eq, false, R_KS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 5));
    a.fmul(R_T0, R_ACC, Src::Reg(R_WT), Ctrl::stall(1));
    a.ffma(R_T1, R_ACC, Src::Reg(R_WT), Src::Reg(R_TOT), Ctrl::stall(6));
    a.fsel(R_TOT, R_T0, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_KS, R_KS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_exp, Ctrl::stall(5));

    a.bind(l_exp_done);
    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_TOT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_down_weighted_iq4g32_sm70".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4736,
        block_x: 256,
    }
}

/// Indexed MoE active-expert weighted Down GEMV (`Q5_G32_BF16`).
/// Params (68 bytes) identical to `emit_moe_expert_down_weighted_q8g32_sm70`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 64`, `barriers = 1`.
pub fn emit_moe_expert_down_weighted_q5g32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS: u8 = 12;    // 12..13
    const R_PAX: u8 = 14;    // 14..15
    const R_PX: u8 = 16;     // 16..17
    const R_PTR: u8 = 18;    // 18..19
    const R_AUX: u8 = 20;    // 20..21 (even pair)
    const R_W: u8 = 22;      // 22..25
    const R_H: u8 = 26;      // 26..29
    const R_DQ: u8 = 30;     // 30..33
    const R_SX: u8 = 34;     // 34..37
    const R_TOT: u8 = 38;
    const R_ACC: u8 = 39;
    const R_WT: u8 = 40;
    const R_EID: u8 = 41;
    const R_KS: u8 = 42;
    const R_TOPK: u8 = 43;
    const R_NG: u8 = 44;
    const R_GBASE: u8 = 45;
    const R_GTID: u8 = 46;
    const R_LANE: u8 = 47;
    const R_ROW: u8 = 48;
    const R_SROW: u8 = 49;
    const R_SMST: u8 = 50;
    const R_SMLD: u8 = 51;
    const R_32F: u8 = 52;
    const R_ROW_QS: u8 = 53;
    const R_ROW_AX: u8 = 54;
    const R_TID: u8 = 55;
    const R_T0: u8 = 56;
    const R_T1: u8 = 57; // max R57 <= 61 under regs=64

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_32F, Src::Imm(0x4200_0000u32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x34), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(1));
    a.mov(R_TOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_TID, Ctrl::stall(1));
    a.lop3(R_SMST, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad(R_ROW_QS, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_QS, R_ROW_QS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_l(R_T1, R_NG, Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad(R_ROW_AX, R_SROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_AX, R_ROW_AX, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    let l_exp = a.label();
    let l_exp_done = a.label();
    a.bind(l_exp);
    a.isetp(0, IntCmp::Ge, false, R_KS, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exp_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_WT, R_PTR, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(6));
    a.imad_wide(R_PQS, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PAX, R_EID, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_ROW_QS, 0);
    add_u64_reg(&mut a, R_PAX, R_PAX, R_ROW_AX, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(7), RZ, Ctrl::stall(6));
    a.imad_wide(R_PX, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_TID, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 0);

    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6));

    let l_k = a.label();
    let l_k_done = a.label();
    a.bind(l_k);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_k_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(5));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(5));
        a.ldg_e_const(MemSize::B64, R_AUX, R_PAX, 0, Ctrl::stall(5).with_wr(2).with_rd(5));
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
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
    a.bar_sync(Ctrl::stall(5));

    for w in 0..4usize {
        let qreg = R_QS + (w as u8);
        let sm_off = (w as i32) * 32;
        a.lds(MemSize::B128, R_X0, R_SMLD, sm_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_X1, R_SMLD, sm_off + 16, Ctrl::stall(5).with_wr(0));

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
        a.shf_l(R_T0, R_AUX, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_T1, R_AUX, Src::Imm(0xFFFF_0000), RZ, 0xC0, Ctrl::stall(6));
        a.ffma(R_T1, R_T0, Src::Reg(R_32F), Src::Reg(R_T1), Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Imm(0x8000_0000), RZ, 0x3C, Ctrl::stall(6));
        a.ffma(R_ACC, R_T0, Src::Reg(R_DQ), Src::Reg(R_ACC), Ctrl::stall(6));
        a.ffma(R_ACC, R_T1, Src::Reg(R_SX), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    add_u64_imm(&mut a, R_PQS, 512, 0);
    add_u64_imm(&mut a, R_PAX, 256, 0);
    add_u64_imm(&mut a, R_PX, 4096, 0);
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, l_k, Ctrl::stall(5));
    a.bind(l_k_done);

    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Eq, false, R_KS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.fmul(R_T0, R_ACC, Src::Reg(R_WT), Ctrl::stall(1));
    a.ffma(R_T1, R_ACC, Src::Reg(R_WT), Src::Reg(R_TOT), Ctrl::stall(6));
    a.fsel(R_TOT, R_T0, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_KS, R_KS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_exp, Ctrl::stall(5));

    a.bind(l_exp_done);
    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_TOT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_down_weighted_q5g32_sm70".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// Indexed MoE active-expert weighted Down GEMV (`Q6_G16_BF16`).
/// Params at `c[0][0x160]` (80 bytes):
///   `+0x00: p_qs, +0x08: p_qh, +0x10: p_sc, +0x18: p_act, +0x20: p_ids, +0x28: p_weights, +0x30: p_out`,
///   `+0x38: N, +0x3C: K, +0x40: top_k, +0x44: qs_stride, +0x48: qh_stride, +0x4C: sc_stride`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `regs = 72`, `barriers = 1`.
pub fn emit_moe_expert_down_weighted_q6g16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_QS: u8 = 0;      // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_PQS: u8 = 12;    // 12..13
    const R_PQH: u8 = 14;    // 14..15
    const R_PSC: u8 = 16;    // 16..17
    const R_PX: u8 = 18;     // 18..19
    const R_QH: u8 = 20;     // 20..21 (even pair)
    const R_PTR: u8 = 22;    // 22..23
    const R_W: u8 = 24;      // 24..27
    const R_H: u8 = 28;      // 28..31
    const R_DQ: u8 = 32;     // 32..35
    const R_SX: u8 = 36;     // 36..39
    const R_TOT: u8 = 40;
    const R_ACC: u8 = 41;
    const R_SC: u8 = 42;
    const R_WT: u8 = 43;
    const R_EID: u8 = 44;
    const R_KS: u8 = 45;
    const R_TOPK: u8 = 46;
    const R_NG: u8 = 47;
    const R_GBASE: u8 = 48;
    const R_GTID: u8 = 49;
    const R_LANE: u8 = 50;
    const R_ROW: u8 = 51;
    const R_SROW: u8 = 52;
    const R_SMST: u8 = 53;
    const R_SMLD: u8 = 54;
    const R_64F: u8 = 55;
    const R_ROW_QS: u8 = 56;
    const R_ROW_QH: u8 = 57;
    const R_ROW_SC: u8 = 58;
    const R_TID: u8 = 59;
    const R_T0: u8 = 60;
    const R_T1: u8 = 61; // max R61 <= 69 under regs=72

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_64F, Src::Imm(0x4280_0000u32), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x3C), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 0x40), Ctrl::stall(1));
    a.mov(R_TOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x38), Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_T1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.iadd3(R_SROW, R_T1, Src::Imm((-1i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SROW, R_ROW, Src::Reg(R_SROW), Pred::p(1), Ctrl::stall(6));

    a.shf_r_u32(R_GTID, RZ, Src::Imm(3), R_TID, Ctrl::stall(1));
    a.lop3(R_SMST, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SMST, R_SMST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(R_SMST, R_GTID, Src::Imm(144), Src::Reg(R_SMST), false, Ctrl::stall(1));
    a.imad(R_SMLD, R_LANE, Src::Imm(144), Src::Reg(RZ), false, Ctrl::stall(6));

    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_NG, Ctrl::stall(1));
    a.shf_r_u32(R_NG, RZ, Src::Imm(5), R_NG, Ctrl::stall(6));
    a.imad(R_ROW_QS, R_SROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_QS, R_ROW_QS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_l(R_T1, R_NG, Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad(R_ROW_QH, R_SROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_QH, R_ROW_QH, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_l(R_T1, R_NG, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_ROW_SC, R_SROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_SC, R_ROW_SC, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    let l_exp = a.label();
    let l_exp_done = a.label();
    a.bind(l_exp);
    a.isetp(0, IntCmp::Ge, false, R_KS, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exp_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x28), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_WT, R_PTR, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x44), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_T1, Src::Cbuf(0, P0 + 0x48), Ctrl::stall(6));
    a.imad_wide(R_PQS, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQH, R_EID, Src::Reg(R_T1), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 0x4C), Ctrl::stall(6));
    a.imad_wide(R_PSC, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQS, R_PQS, R_ROW_QS, 0);
    add_u64_reg(&mut a, R_PQH, R_PQH, R_ROW_QH, 0);
    add_u64_reg(&mut a, R_PSC, R_PSC, R_ROW_SC, 0);

    a.shf_l(R_T0, R_NG, Src::Imm(7), RZ, Ctrl::stall(6));
    a.imad_wide(R_PX, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_TID, Src::Imm(4), RZ, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 0);

    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GBASE, Src::Reg(RZ), Ctrl::stall(6));

    let l_k = a.label();
    let l_k_done = a.label();
    a.bind(l_k);
    a.isetp(0, IntCmp::Ge, false, R_GBASE, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_k_done, Ctrl::stall(5));

    a.iadd3(R_T0, R_GBASE, Src::Reg(R_GTID), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_T1, R_GBASE, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(5));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_QS, R_PQS, 0, Ctrl::stall(1).with_wr(1).with_rd(5));
        a.ldg_e_const(MemSize::B64, R_QH, R_PQH, 0, Ctrl::stall(1).with_wr(1).with_rd(5));
        a.ldg_e_const(MemSize::B32, R_SC, R_PSC, 0, Ctrl::stall(5).with_wr(2).with_rd(5));
    });
    a.iadd3(R_GBASE, R_GBASE, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 0));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_SMST, R_X0, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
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
    a.bra(Pred::TRUE, l_k, Ctrl::stall(5));
    a.bind(l_k_done);

    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Eq, false, R_KS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.fmul(R_T0, R_ACC, Src::Reg(R_WT), Ctrl::stall(1));
    a.ffma(R_T1, R_ACC, Src::Reg(R_WT), Src::Reg(R_TOT), Ctrl::stall(6));
    a.fsel(R_TOT, R_T0, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_KS, R_KS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_exp, Ctrl::stall(5));

    a.bind(l_exp_done);
    let l_exit = a.label();
    a.bra(Pred::not_p(1), l_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x30), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_TOT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_down_weighted_q6g16_sm70".into(),
        code: a.finish(),
        regs: 72,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// Indexed MoE active-expert weighted Down GEMV (`BF16`).
/// Params at `c[0][0x160]` (56 bytes):
///   `+0x00: p_w, +0x08: p_act, +0x10: p_ids, +0x18: p_weights, +0x20: p_out`,
///   `+0x28: N, +0x2C: K, +0x30: top_k, +0x34: w_stride`.
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_moe_expert_down_weighted_bf16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_WRAW: u8 = 0;    // 0..3
    const R_X0: u8 = 4;      // 4..7
    const R_X1: u8 = 8;      // 8..11
    const R_W: u8 = 12;      // 12..19
    const R_PW: u8 = 20;     // 20..21
    const R_PX: u8 = 22;     // 22..23
    const R_PTR: u8 = 24;    // 24..25
    const R_ACC: u8 = 26;    // 26..29
    const R_TOT: u8 = 30;
    const R_WT: u8 = 31;
    const R_EID: u8 = 32;
    const R_KS: u8 = 33;
    const R_TOPK: u8 = 34;
    const R_K: u8 = 35;
    const R_KPOS: u8 = 36;
    const R_KBASE: u8 = 37;
    const R_LANE: u8 = 38;
    const R_ROW: u8 = 39;
    const R_ROW_W: u8 = 40;
    const R_MASK: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43; // max R43 <= 45 under regs=48

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 0x2C), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(1));
    a.mov(R_MASK, Src::Imm(0xFFFF_0000u32), Ctrl::stall(1));
    a.mov(R_TOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_KS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_r_u32(R_ROW, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_ROW), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Cbuf(0, P0 + 0x28), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_T0, R_K, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad(R_ROW_W, R_ROW, Src::Reg(R_T0), Src::Reg(RZ), false, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_ROW_W, R_ROW_W, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    let l_exp = a.label();
    let l_exp_done = a.label();
    a.bind(l_exp);
    a.isetp(0, IntCmp::Ge, false, R_KS, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exp_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x10), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_EID, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.imad_wide(R_PTR, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_WT, R_PTR, 0, Ctrl::stall(5).with_wr(3).with_rd(4));

    a.mov(R_T0, Src::Cbuf(0, P0 + 0x34), Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(R_PW, R_EID, Src::Reg(R_T0), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    add_u64_reg(&mut a, R_PW, R_PW, R_ROW_W, 0);

    a.shf_l(R_T0, R_K, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_PX, R_KS, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6)); // lane * 32
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 0);

    for r in 0..4u8 {
        a.mov(R_ACC + r, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.mov(R_KBASE, Src::Reg(RZ), Ctrl::stall(1));
    a.shf_l(R_KPOS, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));

    let l_k = a.label();
    let l_k_done = a.label();
    a.bind(l_k);
    a.isetp(0, IntCmp::Ge, false, R_KBASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_k_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_KPOS, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_WRAW, R_PW, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
        a.ldg_e_const(MemSize::B128, R_X0, R_PX, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
        a.ldg_e_const(MemSize::B128, R_X1, R_PX, 16, Ctrl::stall(5).with_wr(1).with_rd(4));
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
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    add_u64_imm(&mut a, R_PW, 512, 0);
    add_u64_imm(&mut a, R_PX, 1024, 0);
    a.bra(Pred::TRUE, l_k, Ctrl::stall(5));
    a.bind(l_k_done);

    a.fadd(R_ACC, R_ACC, Src::Reg(R_ACC + 1), Ctrl::stall(1));
    a.fadd(R_ACC + 2, R_ACC + 2, Src::Reg(R_ACC + 3), Ctrl::stall(6));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_ACC + 2), Ctrl::stall(6));
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);

    a.isetp(0, IntCmp::Eq, false, R_KS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.fmul(R_T0, R_ACC, Src::Reg(R_WT), Ctrl::stall(1));
    a.ffma(R_T1, R_ACC, Src::Reg(R_WT), Src::Reg(R_TOT), Ctrl::stall(6));
    a.fsel(R_TOT, R_T0, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_KS, R_KS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_exp, Ctrl::stall(5));

    a.bind(l_exp_done);
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_TOT, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_expert_down_weighted_bf16_sm70".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 4. Shared Expert Sigmoid Gate + Routed Combine
// ============================================================================

/// Fused shared expert sigmoid gate and combine:
/// `out[i] = routed[i] + g * shared[i]`, where `g = has_gate ? sigmoid(dot(x, w_gate)) : 1.0`.
///
/// Params at `c[0][0x160]` (48 bytes):
///   `[p_x: u64, p_w_gate: u64, p_shared: u64, p_routed: u64, p_out: u64, H: u32, has_gate: u32]`.
/// Launch: `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
pub fn emit_moe_shared_expert_gate_add_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V0: u8 = 0;   // 0..3 (LDS.128)
    const R_V1: u8 = 4;   // 4..7 (LDS.128)
    const R_PX: u8 = 8;   // 8..9
    const R_PW: u8 = 10;  // 10..11
    const R_PS: u8 = 12;  // 12..13
    const R_PR: u8 = 14;  // 14..15
    const R_PO: u8 = 16;  // 16..17
    const R_TID: u8 = 18;
    const R_H: u8 = 19;
    const R_IDX: u8 = 20;
    const R_DOT: u8 = 21;
    const R_G: u8 = 22;
    const R_XV: u8 = 23;
    const R_WV: u8 = 24;
    const R_T0: u8 = 25;
    const R_T1: u8 = 26;
    const R_T2: u8 = 27;
    const R_4: u8 = 28; // max R28 <= 29 under regs=32

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.mov(R_H, Src::Cbuf(0, P0 + 40), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 44), Ctrl::stall(1)); // has_gate
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_G, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6).with_wait(1 << 0));

    let l_combine = a.label();
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_combine, Ctrl::stall(5));

    // Pass 1: dot(x, w_gate)
    a.mov(R_DOT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(1));
    a.imad_wide(R_PX, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));

    let l_dot = a.label();
    let l_dot_done = a.label();
    a.bind(l_dot);
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Ge, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), l_dot_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XV, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e_const(MemSize::B32, R_WV, R_PW, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
        a.ffma(R_DOT, R_XV, Src::Reg(R_WV), Src::Reg(R_DOT), Ctrl::stall(6).with_wait(0b11));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PX, 1024, 1);
    add_u64_imm(&mut a, R_PW, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_dot, Ctrl::stall(5));
    a.bind(l_dot_done);

    emit_warp_sum_f32(&mut a, R_DOT, R_T0, 0);
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_DOT, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, R_V0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_V1, RZ, 16, Ctrl::stall(5).with_wr(0));
    a.fadd(R_DOT, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T0, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(1));
    a.fadd(R_T1, R_V1, Src::Reg(R_V1 + 1), Ctrl::stall(1));
    a.fadd(R_T2, R_V1 + 2, Src::Reg(R_V1 + 3), Ctrl::stall(6));
    a.fadd(R_DOT, R_DOT, Src::Reg(R_T0), Ctrl::stall(1));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_DOT, R_DOT, Src::Reg(R_T1), Ctrl::stall(6));
    emit_sigmoid_f32(&mut a, R_G, R_DOT, R_T0, R_T1, 0);

    // Pass 2: out[i] = routed[i] + g * shared[i]
    a.bind(l_combine);
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(1));
    a.imad_wide(R_PS, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PR, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));

    let l_p2 = a.label();
    a.bind(l_p2);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XV, R_PS, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B32, R_WV, R_PR, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
        // Rounded product + add matches Strata `native_moe_combine_multi_hits_gated`!
        a.fmul(R_XV, R_XV, Src::Reg(R_G), Ctrl::stall(6).with_wait(1 << 0));
        a.fadd(R_XV, R_WV, Src::Reg(R_XV), Ctrl::stall(6).with_wait(1 << 1));
        a.stg_e(MemSize::B32, R_PO, R_XV, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PS, 1024, 1);
    add_u64_imm(&mut a, R_PR, 1024, 1);
    add_u64_imm(&mut a, R_PO, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_shared_expert_gate_add_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

// ============================================================================
// 5. Qwen4Exp Support Kernels (Sigmoid-Gated GDN Norm, Hyper-Connections, PLE)
// ============================================================================

/// Per-head `d=128` gated RMSNorm with **sigmoid** gate (`qwen4exp` GDN):
/// `out[h, d] = RMSNorm(in[h, d], w[d], eps) * sigmoid(z[h, d])`.
/// Launch: `grid = (h_v_local, 1, 1)`, `block = (128, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
/// Params at `c[0][0x160]` (36 bytes): `[p_in: u64, p_w: u64, p_z: u64, p_out: u64, eps: f32]`.
pub fn emit_rmsnorm_gated_sigmoid_d128_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V: u8 = 0;   // 0..3
    const R_PIN: u8 = 4; // 4..5
    const R_PW: u8 = 6;  // 6..7
    const R_PZ: u8 = 8;  // 8..9
    const R_PO: u8 = 10; // 10..11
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

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    a.lea(R_T0, R_H, Src::Reg(R_TID), 7, None, Ctrl::stall(6));
    a.imad_wide(R_PIN, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PZ, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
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
    a.mov(R_T0, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm((1.0f32 / 128.0f32).to_bits()), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    emit_sigmoid_f32(&mut a, R_Z, R_Z, R_T0, R_T1, 0);

    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_X, R_X, Src::Reg(R_Z), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PO, R_X, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_rmsnorm_gated_sigmoid_d128_f32_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 128,
    }
}

/// Per-stream RMSNorm where each stream `c = CTAID.X` has its own distinct gamma row `w[c, 0..H]`.
/// Used for `qwen4exp` `hc_*_norm`, `output_hc_norm`, and `ple_norm_{key,query,conv}`.
/// Params at `c[0][0x160]` (32 bytes): `[p_x: u64, p_w: u64, p_y: u64, H: u32, eps: f32]`.
/// Launch: `grid = (hc, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
pub fn emit_rmsnorm_per_stream_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_IDX: u8 = 4;
    const R_H: u8 = 5;
    const R_SS: u8 = 6;
    const R_RSTD: u8 = 7;
    const R_PX: u8 = 8;  // 8..9
    const R_PW: u8 = 10; // 10..11
    const R_PY: u8 = 12; // 12..13
    const R_XV: u8 = 14;
    const R_WV: u8 = 15;
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;
    const R_T2: u8 = 18;
    const R_T3: u8 = 19;
    const R_INVH: u8 = 20;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_SS, Src::Reg(RZ), Ctrl::stall(6));
    a.i2f_u32(R_INVH, Src::Reg(R_H), Ctrl::stall(5).with_wr(2));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.mufu_rcp(R_INVH, R_INVH, Ctrl::stall(5).with_wait(1 << 2).with_wr(2));

    a.imad(R_T0, R_ROW, Src::Reg(R_H), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));

    let l_p1 = a.label();
    a.bind(l_p1);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XV, R_PX, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        a.ffma(R_SS, R_XV, Src::Reg(R_XV), Src::Reg(R_SS), Ctrl::stall(6).with_wait(1 << 0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PX, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), l_p1, Ctrl::stall(5));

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

    a.mov(R_T0, Src::Cbuf(0, P0 + 28), Ctrl::stall(6).with_wait(1 << 2));
    a.ffma(R_T0, R_SS, Src::Reg(R_INVH), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    // Note: R_PW uses R_T0 = row * H + tid (distinct per-stream weight row)!
    a.imad(R_T0, R_ROW, Src::Reg(R_H), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));

    let l_p2 = a.label();
    a.bind(l_p2);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_XV, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e_const(MemSize::B32, R_WV, R_PW, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
        a.fmul(R_T0, R_XV, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(R_T0, R_T0, Src::Reg(R_WV), Ctrl::stall(6).with_wait(1 << 1));
        a.stg_e(MemSize::B32, R_PY, R_T0, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PX, 1024, 1);
    add_u64_imm(&mut a, R_PW, 1024, 1);
    add_u64_imm(&mut a, R_PY, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_rmsnorm_per_stream_f32_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Hyper-Connections bottleneck activation: `buf[i] = silu(buf[i] * inv_hc)`.
/// Params at `c[0][0x160]` (16 bytes): `[p_buf: u64, n: u32, inv_hc: f32]`.
/// Launch: `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_hc_silu_scale_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_4: u8 = 3;
    const R_PB: u8 = 4; // 4..5
    const R_V: u8 = 6;
    const R_T: u8 = 7;
    const R_ONE: u8 = 8;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, P0 + 8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::not_p(0), l_done, Ctrl::stall(5));

    a.imad_wide(R_PB, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_V, R_PB, 0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_V, R_V, Src::Cbuf(0, P0 + 12), Ctrl::stall(6).with_wait(1 << 0));
    emit_sigmoid_f32(&mut a, R_T, R_V, R_T, R_ONE, 0);
    a.fmul(R_V, R_V, Src::Reg(R_T), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PB, R_V, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_hc_silu_scale_f32_sm70".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Hyper-Connections stream mix:
/// `mixed[d] = inv_hc * sum_{c=0..hc-1} xn[c * H + d] * sigmoid(up[c * H + d])`.
/// Params at `c[0][0x160]` (36 bytes): `[p_xn: u64, p_up: u64, p_mixed: u64, H: u32, hc: u32, inv_hc: f32]`.
/// Launch: `grid = ((H + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`.
pub fn emit_hc_mix_mean_sigmoid_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_D: u8 = 2;
    const R_H: u8 = 3;
    const R_HC: u8 = 4;
    const R_C: u8 = 5;
    const R_STRIDE: u8 = 6;
    const R_PX: u8 = 8;  // 8..9
    const R_PU: u8 = 10; // 10..11
    const R_PM: u8 = 12; // 12..13
    const R_ACC: u8 = 14;
    const R_XV: u8 = 15;
    const R_UV: u8 = 16;
    const R_T0: u8 = 17;
    const R_T1: u8 = 18;
    const R_4: u8 = 19;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_HC, Src::Cbuf(0, P0 + 28), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_C, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.lea(R_D, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_D, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.shf_l(R_STRIDE, R_H, Src::Imm(2), RZ, Ctrl::stall(1));
    a.imad_wide(R_PX, R_D, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PU, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PM, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    let l_c = a.label();
    let l_c_done = a.label();
    a.bind(l_c);
    a.isetp(0, IntCmp::Ge, false, R_C, Src::Reg(R_HC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_c_done, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_XV, R_PX, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
    a.ldg_e(MemSize::B32, R_UV, R_PU, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_sigmoid_f32(&mut a, R_UV, R_UV, R_T0, R_T1, 2);
    a.ffma(R_ACC, R_XV, Src::Reg(R_UV), Src::Reg(R_ACC), Ctrl::stall(6).with_wait((1 << 0) | (1 << 3)));
    add_u64_reg(&mut a, R_PX, R_PX, R_STRIDE, 0);
    add_u64_reg(&mut a, R_PU, R_PU, R_STRIDE, 0);
    a.iadd3(R_C, R_C, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_c, Ctrl::stall(5));

    a.bind(l_c_done);
    a.fmul(R_ACC, R_ACC, Src::Cbuf(0, P0 + 32), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PM, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_hc_mix_mean_sigmoid_f32_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Hyper-Connections residual write-back (`build_hc_combine`):
/// `R[c * H + d] += block_out[d] * (2.0 * sigmoid(inject[c] * inv_hc))`.
/// Params at `c[0][0x160]` (36 bytes): `[p_r: u64, p_blk: u64, p_inj: u64, H: u32, hc: u32, inv_hc: f32]`.
/// Launch: `grid = ((H + 255) / 256, hc, 1)`, `block = (256, 1, 1)`, `regs = 24`.
pub fn emit_hc_combine_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_C: u8 = 2;
    const R_D: u8 = 3;
    const R_H: u8 = 4;
    const R_4: u8 = 5;
    const R_PR: u8 = 6;  // 6..7
    const R_PB: u8 = 8;  // 8..9
    const R_PI: u8 = 10; // 10..11
    const R_RV: u8 = 12;
    const R_BV: u8 = 13;
    const R_IV: u8 = 14;
    const R_T0: u8 = 15;
    const R_T1: u8 = 16;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_C, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_H, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b111));

    a.lea(R_D, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_D, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.imad(R_T0, R_C, Src::Reg(R_H), Src::Reg(R_D), false, Ctrl::stall(6));
    a.imad_wide(R_PR, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PB, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PI, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_RV, R_PR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_BV, R_PB, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_IV, R_PI, 0, Ctrl::stall(5).with_wr(2));

    a.fmul(R_IV, R_IV, Src::Cbuf(0, P0 + 32), Ctrl::stall(6).with_wait(1 << 2));
    emit_sigmoid_f32(&mut a, R_IV, R_IV, R_T0, R_T1, 2);
    a.fmul(R_IV, R_IV, Src::Imm(2.0f32.to_bits()), Ctrl::stall(6));
    a.fmul(R_BV, R_BV, Src::Reg(R_IV), Ctrl::stall(6).with_wait(1 << 1));
    a.fadd(R_RV, R_RV, Src::Reg(R_BV), Ctrl::stall(6).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_PR, R_RV, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_hc_combine_f32_sm70".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Qwen4Exp PLE signed-sqrt sigmoid gate + broadcast:
/// For stream `c = CTAID.X`: `s = dot(key[c], query[c]) * inv_sqrt_h`,
/// `g = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))`, `gated[c, d] = value[d] * g`.
/// Params at `c[0][0x160]` (40 bytes): `[p_key: u64, p_query: u64, p_val: u64, p_gated: u64, H: u32, inv_sqrt_h: f32]`.
/// Launch: `grid = (hc, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `regs = 32`, `barriers = 1`.
pub fn emit_ple_gate_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V0: u8 = 0;   // 0..3
    const R_V1: u8 = 4;   // 4..7
    const R_PK: u8 = 8;   // 8..9
    const R_PQ: u8 = 10;  // 10..11
    const R_PV: u8 = 12;  // 12..13
    const R_PG: u8 = 14;  // 14..15
    const R_TID: u8 = 16;
    const R_C: u8 = 17;
    const R_H: u8 = 18;
    const R_IDX: u8 = 19;
    const R_DOT: u8 = 20;
    const R_G: u8 = 21;
    const R_A: u8 = 22;
    const R_B: u8 = 23;
    const R_T0: u8 = 24;
    const R_T1: u8 = 25;
    const R_T2: u8 = 26;
    const R_4: u8 = 27; // max R27 <= 29 under regs=32

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_C, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_DOT, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.imad(R_T0, R_C, Src::Reg(R_H), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PQ, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));

    let l_p1 = a.label();
    let l_p1_done = a.label();
    a.bind(l_p1);
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Ge, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), l_p1_done, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_A, R_PK, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.ldg_e(MemSize::B32, R_B, R_PQ, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
        a.ffma(R_DOT, R_A, Src::Reg(R_B), Src::Reg(R_DOT), Ctrl::stall(6).with_wait(0b11));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PK, 1024, 1);
    add_u64_imm(&mut a, R_PQ, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_p1, Ctrl::stall(5));
    a.bind(l_p1_done);

    emit_warp_sum_f32(&mut a, R_DOT, R_T0, 0);
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T1, R_DOT, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, R_V0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_V1, RZ, 16, Ctrl::stall(5).with_wr(0));
    a.fadd(R_DOT, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T0, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(1));
    a.fadd(R_T1, R_V1, Src::Reg(R_V1 + 1), Ctrl::stall(1));
    a.fadd(R_T2, R_V1 + 2, Src::Reg(R_V1 + 3), Ctrl::stall(6));
    a.fadd(R_DOT, R_DOT, Src::Reg(R_T0), Ctrl::stall(1));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_DOT, R_DOT, Src::Reg(R_T1), Ctrl::stall(6));

    // s = dot * inv_sqrt_h ; mag = sqrt(max(|s|, 1e-6)) ; signed_mag = sign(s) * mag
    a.fmul(R_DOT, R_DOT, Src::Cbuf(0, P0 + 36), Ctrl::stall(6));
    a.lop3(R_T0, R_DOT, Src::Imm(0x7FFF_FFFFu32), RZ, 0xC0, Ctrl::stall(1)); // |s|
    a.mov(R_T1, Src::Imm(1e-6f32.to_bits()), Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_T1), true, Ctrl::stall(6));
    a.mufu_sqrt(R_A, R_T0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_B, R_A, Src::Imm(0x8000_0000u32), RZ, 0x3C, Ctrl::stall(6).with_wait(1 << 0)); // -mag
    a.fsetp(0, FloatCmp::OrdGt, R_DOT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.fsetp(1, FloatCmp::OrdLt, R_DOT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_T2, Src::Reg(RZ), Ctrl::stall(6));
    a.fsel(R_T2, R_A, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6));
    a.fsel(R_T2, R_B, Src::Reg(R_T2), Pred::p(1), Ctrl::stall(6));
    emit_sigmoid_f32(&mut a, R_G, R_T2, R_T0, R_T1, 0);

    // Pass 2: gated[c, d] = val[d] * g
    a.imad(R_T0, R_C, Src::Reg(R_H), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_PV, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PG, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));

    let l_p2 = a.label();
    a.bind(l_p2);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_A, R_PV, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
        a.fmul(R_A, R_A, Src::Reg(R_G), Ctrl::stall(6).with_wait(1 << 0));
        a.stg_e(MemSize::B32, R_PG, R_A, 0, Ctrl::stall(5).with_rd(3));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_imm(&mut a, R_PV, 1024, 1);
    add_u64_imm(&mut a, R_PG, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_ple_gate_f32_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Qwen4Exp PLE 4-tap dilation-3 depthwise Conv1D + in-place 9-frame history shift + SiLU + residual add:
/// `sum = h[0]*w0 + h[3]*w1 + h[6]*w2 + cur*w3`, `R[c] += gated[c] + silu(sum)`,
/// and shifts `hist[0..8] <- hist[1..9]`, `hist[8] <- cur` (`hist` laid out `[9, D]` row-major).
/// Params at `c[0][0x160]` (44 bytes): `[p_norm: u64, p_hist: u64, p_w: u64, p_gated: u64, p_r: u64, D: u32]`.
/// Launch: `grid = ((D + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 40`.
pub fn emit_ple_conv_dilated3_silu_add_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_W: u8 = 0;    // 0..3 (LDG.128)
    const R_PN: u8 = 4;   // 4..5
    const R_PH: u8 = 6;   // 6..7 (rolling cursor through hist frames)
    const R_PHN: u8 = 8;  // 8..9 (next frame cursor)
    const R_PW: u8 = 10;  // 10..11
    const R_PG: u8 = 12;  // 12..13
    const R_PR: u8 = 14;  // 14..15
    const R_TID: u8 = 16;
    const R_BX: u8 = 17;
    const R_C: u8 = 18;
    const R_D: u8 = 19;
    const R_STRIDE: u8 = 20;
    const R_CUR: u8 = 21;
    const R_H0: u8 = 22;
    const R_H3: u8 = 23;
    const R_H6: u8 = 24;
    const R_Y: u8 = 25;
    const R_GV: u8 = 26;
    const R_RV: u8 = 27;
    const R_T0: u8 = 28;
    const R_T1: u8 = 29;
    const R_4: u8 = 30;
    const R_16: u8 = 31;
    const R_F: u8 = 32; // max R32 <= 37 under regs=40

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_D, Src::Cbuf(0, P0 + 40), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_C, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Ge, false, R_C, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.shf_l(R_STRIDE, R_D, Src::Imm(2), RZ, Ctrl::stall(1));
    a.imad_wide(R_PN, R_C, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PH, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_C, Src::Reg(R_16), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PG, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    a.imad_wide(R_PR, R_C, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(6));

    // Read cur, weights, gated, R, and taps h[0], h[3], h[6] before shifting history!
    a.ldg_e(MemSize::B32, R_CUR, R_PN, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_W, R_PW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_GV, R_PG, 0, Ctrl::stall(1).with_wr(2));
    a.ldg_e(MemSize::B32, R_RV, R_PR, 0, Ctrl::stall(1).with_wr(2));
    a.ldg_e(MemSize::B32, R_H0, R_PH, 0, Ctrl::stall(5).with_wr(0).with_rd(3));

    a.imad(R_T0, R_STRIDE, Src::Imm(3), Src::Reg(RZ), false, Ctrl::stall(6)); // 3 * stride
    add_u64_reg(&mut a, R_PHN, R_PH, R_T0, 0);
    a.ldg_e(MemSize::B32, R_H3, R_PHN, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_reg(&mut a, R_PHN, R_PHN, R_T0, 0);
    a.ldg_e(MemSize::B32, R_H6, R_PHN, 0, Ctrl::stall(5).with_wr(0).with_rd(3));

    // Compute 4-tap conv + SiLU + R += gated + act
    a.fmul(R_Y, R_H0, Src::Reg(R_W), Ctrl::stall(6).with_wait((1 << 0) | (1 << 1)));
    a.ffma(R_Y, R_H3, Src::Reg(R_W + 1), Src::Reg(R_Y), Ctrl::stall(6));
    a.ffma(R_Y, R_H6, Src::Reg(R_W + 2), Src::Reg(R_Y), Ctrl::stall(6));
    a.ffma(R_Y, R_CUR, Src::Reg(R_W + 3), Src::Reg(R_Y), Ctrl::stall(6));
    emit_sigmoid_f32(&mut a, R_T0, R_Y, R_T0, R_T1, 0);
    a.fmul(R_Y, R_Y, Src::Reg(R_T0), Ctrl::stall(6));
    a.fadd(R_Y, R_GV, Src::Reg(R_Y), Ctrl::stall(6).with_wait(1 << 2));
    a.fadd(R_RV, R_RV, Src::Reg(R_Y), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PR, R_RV, 0, Ctrl::stall(5));

    // Shift 9-frame history left by 1 in-place: for f = 0..8 { hist[f] = hist[f+1] }; hist[8] = cur
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    add_u64_reg(&mut a, R_PHN, R_PH, R_STRIDE, 0);
    a.mov(R_F, Src::Reg(RZ), Ctrl::stall(6));
    let l_sh = a.label();
    let l_sh_done = a.label();
    a.bind(l_sh);
    a.isetp(0, IntCmp::Ge, false, R_F, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_sh_done, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_T0, R_PHN, 0, Ctrl::stall(5).with_wr(0).with_rd(3));
    a.stg_e(MemSize::B32, R_PH, R_T0, 0, Ctrl::stall(5).with_wait(1 << 0).with_rd(3));
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    a.mov(R_PH, Src::Reg(R_PHN), Ctrl::stall(1));
    a.mov(R_PH + 1, Src::Reg(R_PHN + 1), Ctrl::stall(6));
    add_u64_reg(&mut a, R_PHN, R_PHN, R_STRIDE, 0);
    a.iadd3(R_F, R_F, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_sh, Ctrl::stall(5));
    a.bind(l_sh_done);
    a.stg_e(MemSize::B32, R_PH, R_CUR, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35moe_ple_conv_dilated3_silu_add_f32_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` Zero-Host TP=`2|3|4` FP32 AllReduce Sum (without residual add).
///
/// Used by `qwen4exp` Hyper-Connections (`gr_write`) where the summed block output is scaled
/// per stream via `hc_combine` rather than added directly to a single residual buffer.
/// Computes canonical pairwise sum `(s0 + s1) + (s2 + s3)` for `tp == 4` (0 ULP identical on all ranks).
///
/// Params at `c[0][0x160]` (44 bytes): `[p_out: u64, s0: u64, s1: u64, s2: u64, s3: u64, n_vec4: u32]`.
/// Launch: `grid = ((n_vec4 + 255) / 256, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`.
pub fn emit_gpu_ar_f32_sum_sm70(tp: u8) -> GeneratedKernel {
    assert!(matches!(tp, 2 | 3 | 4), "tp must be 2, 3, or 4");
    let mut a = Sm70Asm::new();
    const R_A: u8 = 0;   // 0..3 (4-aligned LDG/STG.128)
    const R_B: u8 = 4;   // 4..7
    const R_C: u8 = 8;   // 8..11
    const R_PO: u8 = 12; // 12..13
    const R_P0: u8 = 14; // 14..15
    const R_P1: u8 = 16; // 16..17
    const R_P2: u8 = 18; // 18..19
    const R_P3: u8 = 20; // 20..21
    const R_TID: u8 = 22;
    const R_IDX: u8 = 23;
    const R_16: u8 = 24;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_IDX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_IDX, R_IDX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, P0 + 40), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_done = a.label();
    a.bra(Pred::not_p(0), l_done, Ctrl::stall(5));

    a.imad_wide(R_PO, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_P0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_P1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    if tp >= 3 {
        a.imad_wide(R_P2, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    }
    if tp == 4 {
        a.imad_wide(R_P3, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(6));

    a.ldg_e(MemSize::B128, R_A, R_P0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_B, R_P1, 0, Ctrl::stall(1).with_wr(0));
    if tp == 4 {
        a.ldg_e(MemSize::B128, R_C, R_P3, 0, Ctrl::stall(5).with_wr(1));
    } else if tp == 3 {
        a.ldg_e(MemSize::B128, R_C, R_P2, 0, Ctrl::stall(5).with_wr(1));
    } else {
        a.nop(Ctrl::stall(5));
    }

    // A = s0 + s1
    for j in 0..4u8 {
        let w = if j == 0 { 1 << 0 } else { 0 };
        a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
    }
    if tp == 4 {
        a.ldg_e(MemSize::B128, R_B, R_P2, 0, Ctrl::stall(5).with_wr(2));
        for j in 0..4u8 {
            let w = if j == 0 { (1 << 1) | (1 << 2) } else { 0 };
            a.fadd(R_B + j, R_B + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
        for j in 0..4u8 {
            a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
    } else if tp == 3 {
        for j in 0..4u8 {
            let w = if j == 0 { 1 << 1 } else { 0 };
            a.fadd(R_A + j, R_A + j, Src::Reg(R_C + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
        }
    }
    a.stg_e(MemSize::B128, R_PO, R_A, 0, Ctrl::stall(5));

    a.bind(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("qwen35moe_gpu_ar_f32_sum{tp}_sm70"),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Collect ALL Volta `sm_70` Qwen3.5-MoE / Qwen4Exp kernels for static `--audit-sass` verification.
pub fn all_sm70_qwen35moe_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_gemv_f32_f32_sm70(),
        emit_moe_router_topk_softmax_sm70(),
        emit_moe_expert_gate_up_swiglu_q8g32_sm70(),
        emit_moe_expert_gate_up_swiglu_q4g32_sm70(),
        emit_moe_expert_gate_up_swiglu_q5g32_sm70(),
        emit_moe_expert_gate_up_swiglu_q6g16_sm70(),
        emit_moe_expert_gate_up_swiglu_iq4g32_sm70(),
        emit_moe_expert_gate_up_swiglu_bf16_sm70(),
        emit_moe_expert_down_weighted_q8g32_sm70(),
        emit_moe_expert_down_weighted_q4g32_sm70(),
        emit_moe_expert_down_weighted_q5g32_sm70(),
        emit_moe_expert_down_weighted_q6g16_sm70(),
        emit_moe_expert_down_weighted_iq4g32_sm70(),
        emit_moe_expert_down_weighted_bf16_sm70(),
        emit_moe_shared_expert_gate_add_sm70(),
        emit_rmsnorm_gated_sigmoid_d128_f32_sm70(),
        emit_rmsnorm_per_stream_f32_sm70(),
        emit_hc_silu_scale_f32_sm70(),
        emit_hc_mix_mean_sigmoid_f32_sm70(),
        emit_hc_combine_f32_sm70(),
        emit_ple_gate_f32_sm70(),
        emit_ple_conv_dilated3_silu_add_f32_sm70(),
        emit_gpu_ar_f32_sum_sm70(2),
        emit_gpu_ar_f32_sum_sm70(3),
        emit_gpu_ar_f32_sum_sm70(4),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_qwen35moe_sm70_kernels_pass_static_sass_audit() {
        let ks = all_sm70_qwen35moe_kernels();
        assert_eq!(ks.len(), 25);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(
                rep.ok(),
                "SASS audit FAILED for {}: {:?}",
                k.name,
                rep.violations
            );
        }
    }
}
