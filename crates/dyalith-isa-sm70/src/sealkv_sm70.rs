//! Volta (`GV100` / `sm_70`) SASS Kernels for `SealKV int4_bms` Asymmetric INT4 KV Cache.
//!
//! ## Scientific Lineage
//! - **`SealKV int4_bms`** (2025–2026) — per-32-element block-min-scale asymmetric INT4 KV layout:
//!   `20 B` per group (`min_f16: u16`, `scale_f16: u16`, `16 B` packed unsigned nibbles `q[0..32]`).
//!   Matches `dyalith-kv/src/sealkv.rs` byte-for-byte.
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` `SHFL.BFLY` / `SHFL.DOWN`, `HADD2.F32`, top-2 reserved GPR rule, and WAR barriers.
//! - **V. M. Glushkov** (1962) & **A. P. Ershov** (1958) — static audit invariants. See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.
//!
//! ## Emitted Kernels (both registered in `audit_sass.rs`, 0 violations)
//! 1. [`emit_sealkv_append_int4_bms_sm70`] — online GPU quantization of K/V tokens to `int4_bms`.
//! 2. [`emit_sealkv_attn_decode_d256_sm70`] — `d=256` decode attention directly over compressed
//!    `int4_bms` KV cache without materializing FP32 K/V in HBM2.

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_LANEID,
    SR_TID_X,
};

const P0: u16 = 0x160;
const SEALKV_HEAD_BYTES_D256: u32 = 160; // 8 groups * 20 B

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

fn emit_warp_min_or_max_f32(a: &mut Sm70Asm, val: u8, tmp: u8, is_max: bool, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fmnmx(val, val, Src::Reg(tmp), is_max, Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

/// Online Volta `sm_70` `SealKV int4_bms` quantization kernel (1 warp per 32-element group).
///
/// Zero SMEM, zero `BAR.SYNC`: uses warp butterfly min/max, FP16-rounded effective `(min, scale)`
/// matching the CPU reference, and `SHFL.DOWN(q, 16)` to pack 2 nibbles per byte in registers.
///
/// Params at `c[0][0x160]` (20 B): `[p_in: u64, p_out: u64, n_groups: u32]`.
/// Launch: `grid = (n_groups, 1, 1)`, `block = (32, 1, 1)`, `smem = 0`, `regs = 32`, `barriers = 0`.
pub fn emit_sealkv_append_int4_bms_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const R_LANE: u8 = 0;
    const R_GRP: u8 = 1;
    const R_NG: u8 = 2;
    const R_IDX: u8 = 3;
    const R_PTR: u8 = 4;  // 4..5 (even 64-bit)
    const R_VAL: u8 = 6;
    const R_MIN: u8 = 7;
    const R_MAX: u8 = 8;
    const R_SC: u8 = 9;
    const R_INV: u8 = 10;
    const R_MIN_H: u8 = 11;
    const R_SC_H: u8 = 12;
    const R_HDR: u8 = 13;
    const R_Q: u8 = 14;
    const R_QHI: u8 = 15;
    const R_T0: u8 = 16;
    const R_4: u8 = 17;
    const R_20: u8 = 18;
    const R_ZERO: u8 = 19;
    const R_15F: u8 = 20;
    const R_INV15: u8 = 21;
    const R_HALF: u8 = 22; // peak GPR = R22 <= 29 under regs=32

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_GRP, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 16), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_20, Src::Imm(20), Ctrl::stall(1));
    a.mov(R_ZERO, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_15F, Src::Imm((15.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_INV15, Src::Imm((1.0f32 / 15.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_HALF, Src::Imm((0.5f32).to_bits()), Ctrl::stall(6).with_wait(0b11));

    a.isetp(0, IntCmp::Lt, false, R_GRP, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::not_p(0), l_exit, Ctrl::stall(5));

    // Load val = p_in[grp * 32 + lane].
    a.lea(R_IDX, R_GRP, Src::Reg(R_LANE), 5, None, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_MIN, Src::Reg(R_VAL), Ctrl::stall(1));
    a.mov(R_MAX, Src::Reg(R_VAL), Ctrl::stall(6));

    emit_warp_min_or_max_f32(&mut a, R_MIN, R_T0, false, 0);
    emit_warp_min_or_max_f32(&mut a, R_MAX, R_T0, true, 0);

    // scale = max(max - min, 0) / 15.0; round both min & scale to IEEE FP16.
    a.fsub(R_SC, R_MAX, R_MIN, Ctrl::stall(6));
    a.fmnmx(R_SC, R_SC, Src::Reg(R_ZERO), true, Ctrl::stall(6));
    a.fmul(R_SC, R_SC, Src::Reg(R_INV15), Ctrl::stall(6));
    a.f2f_f16_f32(R_MIN_H, Src::Reg(R_MIN), Ctrl::stall(1).with_wr(1));
    a.f2f_f16_f32(R_SC_H, Src::Reg(R_SC), Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    // Reconstruct effective FP16-rounded min/scale so quantization matches CPU bit-for-bit.
    a.hadd2_f32_from_f16(R_MIN, R_MIN_H, false, Ctrl::stall(1));
    a.hadd2_f32_from_f16(R_SC, R_SC_H, false, Ctrl::stall(6));
    a.prmt(R_HDR, R_MIN_H, Src::Imm(0x5410), R_SC_H, Ctrl::stall(6));

    // Base output pointer p_out + grp * 20 (wait RD bar 4 before reusing R_PTR).
    a.imad_wide(R_PTR, R_GRP, Src::Reg(R_20), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(6).with_wait(1 << 4));
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.stg_e(MemSize::B32, R_PTR, R_HDR, 0, Ctrl::stall(5));
    });

    // inv = (scale_eff > 0) ? rcp(scale_eff) : 0
    a.fsetp(2, FloatCmp::OrdGt, R_SC, Src::Reg(R_ZERO), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_INV, Src::Reg(R_ZERO), Ctrl::stall(6));
    a.guarded(Pred::p(2), |a| {
        a.mufu_rcp(R_INV, R_SC, Ctrl::stall(5).with_wr(2));
    });

    // q = clamp(round((val - min_eff) * inv), 0, 15) (non-negative argument => +0.5 then trunc).
    a.fsub(R_T0, R_VAL, R_MIN, Ctrl::stall(6).with_wait(1 << 2));
    a.fmul(R_T0, R_T0, Src::Reg(R_INV), Ctrl::stall(6));
    a.fadd(R_T0, R_T0, Src::Reg(R_HALF), Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_ZERO), true, Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_15F), false, Ctrl::stall(6));
    a.f2i_s32_f32_trunc(R_Q, Src::Reg(R_T0), Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Pack low nibble (lane 0..15) and high nibble (lane 16..31) via SHFL.DOWN(16).
    a.shfl_down(R_QHI, R_Q, 16, Ctrl::stall(5).with_wr(0));
    a.shf_l(R_QHI, R_QHI, Src::Imm(4), RZ, Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_Q, R_Q, Src::Reg(R_QHI), RZ, 0xFC, Ctrl::stall(6)); // q_lo | (q_hi << 4)

    a.isetp(3, IntCmp::Lt, false, R_LANE, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        add_u64_reg(a, R_PTR, R_PTR, R_LANE, 0);
        a.stg_e(MemSize::B8, R_PTR, R_Q, 4, Ctrl::stall(5));
    });

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sealkv_append_int4_bms_sm70".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Helper: dequantize lane `l`'s element inside `int4_bms` group `g` (`base + g * 20`).
#[allow(clippy::too_many_arguments)]
fn emit_dequant_group_elem(
    a: &mut Sm70Asm,
    dst: u8,
    ptr64: u8,
    grp_off: i32,
    r_j: u8,
    r_shift: u8,
    r_hdr: u8,
    r_nib: u8,
    r_min: u8,
    r_sc: u8,
    r_16f: u8,
    r_m16f: u8,
    r_addr: u8,
    rd_bar: u8,
) {
    a.ldg_e(MemSize::B32, r_hdr, ptr64, grp_off, Ctrl::stall(1).with_wr(0).with_rd(rd_bar));
    a.nop(Ctrl::stall(1).with_wait(1 << rd_bar));
    add_u64_reg(a, r_addr, ptr64, r_j, 0);
    a.ldg_e(MemSize::B8, r_nib, r_addr, grp_off + 4, Ctrl::stall(5).with_wr(1).with_rd(rd_bar));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.hadd2_f32_from_f16(r_min, r_hdr, false, Ctrl::stall(1));
    a.hadd2_f32_from_f16(r_sc, r_hdr, true, Ctrl::stall(6));
    a.shf_r_u32(r_nib, RZ, Src::Reg(r_shift), r_nib, Ctrl::stall(6).with_wait(1 << 1));
    a.lop3(r_nib, r_nib, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(6));
    // Zero-I2F nibble -> FP32 via `16.0f + nib - 16.0f`.
    a.shf_l(dst, r_nib, Src::Imm(19), RZ, Ctrl::stall(6));
    a.lop3(dst, dst, Src::Imm(0x0078_0000), r_16f, 0xEA, Ctrl::stall(6));
    a.fadd(dst, dst, Src::Reg(r_m16f), Ctrl::stall(6));
    a.ffma(dst, dst, Src::Reg(r_sc), Src::Reg(r_min), Ctrl::stall(6));
}

/// Volta `sm_70` `d=256` GQA decode attention directly over compressed `SealKV int4_bms` KV cache.
///
/// Dequantizes K and V straight into registers inside the online softmax loop without writing FP32
/// K/V back to HBM2. Each warp serves one query head; lane `l ∈ 0..31` owns elements `g * 32 + l`
/// across all `8` groups (`8 × 20 B = 160 B` per KV head).
///
/// Params at `c[0][0x160]` (44 B):
/// `[p_q: u64, p_k_bms: u64, p_v_bms: u64, p_o: u64, seq_len: u32, n_kv: u32, gqa_ratio: u32, scale: f32]`.
/// Launch: `grid = (n_q_heads, 1, 1)`, `block = (32, 1, 1)`, `smem = 0`, `regs = 64`, `barriers = 0`.
pub fn emit_sealkv_attn_decode_d256_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const R_Q: u8 = 0;      // 0..7 (scaled Q[g*32 + lane])
    const R_ACC: u8 = 8;    // 8..15 (online softmax output accumulators)
    const R_PK: u8 = 16;    // 16..17 (even 64-bit)
    const R_PV: u8 = 18;    // 18..19 (even 64-bit)
    const R_PO: u8 = 20;    // 20..21 (even 64-bit)
    const R_TMP64: u8 = 22; // 22..23 (even 64-bit, reused for p_q load + nibble addr)
    const R_M: u8 = 24;
    const R_L: u8 = 25;
    const R_T: u8 = 26;
    const R_SEQ: u8 = 27;
    const R_KVS: u8 = 28;   // per-token K/V byte stride = n_kv * 160
    const R_LANE: u8 = 29;
    const R_H: u8 = 30;
    const R_KVH: u8 = 31;
    const R_S: u8 = 32;
    const R_J: u8 = 33;     // lane & 15
    const R_SHIFT: u8 = 34; // (lane >> 4) * 4 (0 or 4)
    const R_HDR: u8 = 35;
    const R_MIN: u8 = 36;
    const R_SC: u8 = 37;
    const R_NIB: u8 = 38;
    const R_VAL: u8 = 39;
    const R_16F: u8 = 40;
    const R_M16F: u8 = 41;
    const R_T0: u8 = 42;
    const R_T1: u8 = 43;
    const R_T2: u8 = 44;
    const R_160: u8 = 45; // peak GPR = R45 <= 61 under regs=64

    a.shfl_war();
    a.s2r(R_LANE, SR_LANEID, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_SEQ, Src::Cbuf(0, P0 + 32), Ctrl::stall(1));
    a.mov(R_KVS, Src::Cbuf(0, P0 + 36), Ctrl::stall(1)); // n_kv
    a.mov(R_T0, Src::Cbuf(0, P0 + 40), Ctrl::stall(1));  // gqa_ratio
    a.mov(R_16F, Src::Imm(0x4180_0000u32), Ctrl::stall(1));
    a.mov(R_M16F, Src::Imm((-16.0f32).to_bits()), Ctrl::stall(1));
    a.mov(R_160, Src::Imm(SEALKV_HEAD_BYTES_D256), Ctrl::stall(6).with_wait(0b11));

    // j = lane & 15, shift = (lane >> 4) * 4
    a.lop3(R_J, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_SHIFT, RZ, Src::Imm(4), R_LANE, Ctrl::stall(6));
    a.shf_l(R_SHIFT, R_SHIFT, Src::Imm(2), RZ, Ctrl::stall(6));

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

    // Q & O byte offset: (h * 256 + lane) * 4
    a.lea(R_T0, R_H, Src::Reg(R_LANE), 8, None, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_TMP64, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));

    // Handle seq_len == 0 cleanly without division by zero.
    let l_zero = a.label();
    a.isetp(0, IntCmp::Eq, false, R_SEQ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_zero, Ctrl::stall(5));

    // Load Q[g * 32 + lane] for g = 0..8 and premultiply by `scale * LOG2_E`.
    for g in 0..8u8 {
        a.ldg_e(MemSize::B32, R_Q + g, R_TMP64, (g as i32) * 128, Ctrl::stall(1).with_wr(0).with_rd(4));
    }
    a.mov(R_T0, Src::Cbuf(0, P0 + 44), Ctrl::stall(6)); // scale
    a.fmul(R_T0, R_T0, Src::Imm(std::f32::consts::LOG2_E.to_bits()), Ctrl::stall(6).with_wait((1 << 0) | (1 << 4)));
    for g in 0..8u8 {
        a.fmul(R_Q + g, R_Q + g, Src::Reg(R_T0), Ctrl::stall(if g == 7 { 6 } else { 1 }));
    }

    // Initial K/V pointers at t = 0: kvh * 160; per-token stride = n_kv * 160.
    a.imad_wide(R_PK, R_KVH, Src::Reg(R_160), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PV, R_KVH, Src::Reg(R_160), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));
    a.imad(R_KVS, R_KVS, Src::Reg(R_160), Src::Reg(RZ), false, Ctrl::stall(6));

    // Online softmax state init.
    for g in 0..8u8 {
        a.mov(R_ACC + g, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.mov(R_M, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));
    a.mov(R_L, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T, Src::Reg(RZ), Ctrl::stall(6));

    let l_tok = a.label();
    let l_tok_done = a.label();
    a.bind(l_tok);
    a.isetp(0, IntCmp::Ge, false, R_T, Src::Reg(R_SEQ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_tok_done, Ctrl::stall(5));

    // Score s = dot(Q, dequant(K_t)) directly in registers.
    a.mov(R_S, Src::Reg(RZ), Ctrl::stall(6));
    for g in 0..8u8 {
        emit_dequant_group_elem(
            &mut a, R_VAL, R_PK, (g as i32) * 20, R_J, R_SHIFT,
            R_HDR, R_NIB, R_MIN, R_SC, R_16F, R_M16F, R_TMP64, 4,
        );
        a.ffma(R_S, R_Q + g, Src::Reg(R_VAL), Src::Reg(R_S), Ctrl::stall(6));
    }
    emit_warp_sum_f32(&mut a, R_S, R_T0, 2);

    // Online softmax update.
    a.fmnmx(R_T0, R_M, Src::Reg(R_S), true, Ctrl::stall(6)); // m_new
    a.fsub(R_T1, R_M, R_T0, Ctrl::stall(1));                 // m - m_new
    a.fsub(R_T2, R_S, R_T0, Ctrl::stall(6));                 // s - m_new
    a.mufu_ex2(R_T1, R_T1, Ctrl::stall(1).with_wr(2));       // alpha
    a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(2));       // p
    a.mov(R_M, Src::Reg(R_T0), Ctrl::stall(1));
    a.ffma(R_L, R_L, Src::Reg(R_T1), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 2));

    for g in 0..8u8 {
        a.fmul(R_ACC + g, R_ACC + g, Src::Reg(R_T1), Ctrl::stall(if g == 7 { 6 } else { 1 }));
    }

    // Accumulate ACC[g] += p * dequant(V_t[g]) directly from compressed int4_bms.
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    for g in 0..8u8 {
        emit_dequant_group_elem(
            &mut a, R_VAL, R_PV, (g as i32) * 20, R_J, R_SHIFT,
            R_HDR, R_NIB, R_MIN, R_SC, R_16F, R_M16F, R_TMP64, 5,
        );
        a.ffma(R_ACC + g, R_T2, Src::Reg(R_VAL), Src::Reg(R_ACC + g), Ctrl::stall(6));
    }

    // Wait for RD barriers 4 & 5 before advancing K/V pointers (prevents Volta LDG WAR hazard).
    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
    add_u64_reg(&mut a, R_PK, R_PK, R_KVS, 0);
    add_u64_reg(&mut a, R_PV, R_PV, R_KVS, 0);
    a.iadd3(R_T, R_T, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_tok, Ctrl::stall(5));

    a.bind(l_tok_done);
    a.mufu_rcp(R_L, R_L, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    for g in 0..8u8 {
        a.fmul(R_ACC + g, R_ACC + g, Src::Reg(R_L), Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PO, R_ACC + g, (g as i32) * 128, Ctrl::stall(1));
    }
    let l_exit = a.label();
    a.bra(Pred::TRUE, l_exit, Ctrl::stall(5));

    a.bind(l_zero);
    for g in 0..8u8 {
        a.stg_e(MemSize::B32, R_PO, RZ, (g as i32) * 128, Ctrl::stall(1));
    }

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sealkv_attn_decode_d256_sm70".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Collect all Volta `sm_70` `SealKV int4_bms` kernels for static `--audit-sass` verification.
pub fn all_sm70_sealkv_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_sealkv_append_int4_bms_sm70(),
        emit_sealkv_attn_decode_d256_sm70(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_sealkv_sm70_kernels_pass_static_audit() {
        for k in all_sm70_sealkv_kernels() {
            let rep = audit_kernel(&k);
            assert!(rep.ok(), "{} failed audit_sass: {:?}", k.name, rep.violations);
            assert!(rep.reg_headroom >= 0);
        }
    }
}
