//! Pure-Rust NVIDIA Volta (`GV100` / `sm_70`) SASS kernels for modular **Dense GQA**
//! (`Qwen3`, `Qwen2.5`, `Llama-3`, `Mistral`) and ungated **Qwen3-MoE** attention.
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! ## Hardware Invariants
//! Every emitted kernel obeys GV100 `sm_70` hardware rules and is registered in
//! [`crate::audit_sass`] (`--audit-sass` verifies 0 violations):
//! - Never emits illegal Volta `FADD form=4/5 (0x821/0xA21)`.
//! - Obeys the top-2 reserved GPR rule (`max_gpr_used <= declared_regs - 3`).
//! - Uses explicit `.with_rd(bar)` WAR barriers before modifying `LDG`/`STS` address registers.
//!
//! ## Kernel Catalog
//! - `emit_dense_gqa_head_norm_rope_sm70(head_dim)` for `head_dim in {64, 128, 256}`:
//!   optional per-head RMSNorm (for `Qwen3` / `Qwen3-MoE`) + RoPE (`NeoX` half-split or
//!   `Llama/Mistral` interleaved pairs, partial or full `rot_dim <= head_dim`).
//! - `emit_dense_gqa_attention_decode_sm70(head_dim)` for `head_dim in {64, 128, 256}`:
//!   register-resident causal GQA FlashDecoding (online base-2 softmax, zero SMEM).

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_LANEID, SR_TID_X,
};

const P0: u16 = 0x160;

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
pub fn emit_dense_gqa_head_norm_rope_sm70(head_dim: u32) -> GeneratedKernel {
    assert!(
        matches!(head_dim, 64 | 128 | 256),
        "head_dim must be 64, 128, or 256"
    );
    let n_warps = head_dim / 32; // 2, 4, or 8
    let hd_shift = head_dim.trailing_zeros(); // 6, 7, or 8

    let mut a = Sm70Asm::new();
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

    a.shfl_war();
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

    GeneratedKernel {
        name: format!("dense_gqa_head_norm_rope_d{head_dim}_sm70"),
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
pub fn emit_dense_gqa_attention_decode_sm70(head_dim: u32) -> GeneratedKernel {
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

    let mut a = Sm70Asm::new();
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

    a.shfl_war();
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

    GeneratedKernel {
        name: format!("dense_gqa_attention_decode_d{head_dim}_f32_sm70"),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Collect ALL Volta `sm_70` Dense GQA kernels for static `--audit-sass` verification.
pub fn all_sm70_dense_gqa_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_dense_gqa_head_norm_rope_sm70(64),
        emit_dense_gqa_head_norm_rope_sm70(128),
        emit_dense_gqa_head_norm_rope_sm70(256),
        emit_dense_gqa_attention_decode_sm70(64),
        emit_dense_gqa_attention_decode_sm70(128),
        emit_dense_gqa_attention_decode_sm70(256),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_dense_gqa_sm70_kernels_pass_static_sass_audit() {
        let ks = all_sm70_dense_gqa_kernels();
        assert_eq!(ks.len(), 6);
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
