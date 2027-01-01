//! PR #23: Pure-Rust Volta (`GV100` / `sm_70`) Exact Associative MXFP4 MoE SASS Kernels!
//!
//! Eliminates 100% of CPU-vs-GPU and batch-size (`M=1` vs `M=4` vs `M=16`) numerical drift in
//! `DeepSeek-V4.1-Flash` Native MXFP4 MoE with ZERO CUDA, ZERO external crates, ZERO `MUFU`:
//!
//! 1. `emit_hmma884_fasi_higham_probe_sm70`: Direct `sm_70` SASS silicon proof of Fasi–Higham–Mikaitis–Pranesh
//!    (`PeerJ CS 7:e330`: RZ, 0 guard bits, 2 carry bits, exact integer chains `<= 2^24` across `S` `F2I` chunks).
//! 2. `emit_act_split_planes12_sm70(is_bf16)`: Zero-atomic GPU exact `P = 2` 12-bit FP16 digit plane splitter
//!    (`d_hi, d_lo ∈ [-2048, +2048]`, `q_exp = max_msb - 22`, deterministic sparse tail for `e < q_exp`).
//! 3. `emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70` & `emit_mxfp4_exact_hmma_8x32x64_down_sm70`:
//!    Exact integer `HMMA.884` dense MoE (`8` tokens × `2` planes packed into `BM = 16` rows as `(row0, row0+2)` so
//!    the SAME thread holds BOTH `sum_hi` & `sum_lo` with zero shuffles; `{120, 121}` scaled in-register to `[-24, +24]`,
//!    `F2I.TRUNC.NTZ` chunk drain every `K_acc = 320/256` -> exact `i64` `dense_sum` via `STG.E.128`).
//! 4. `emit_exact_moe_epilogue_sm70(is_down)`: Exact `320`-bit (`2^-160..2^+159`) rare-`e8m0` (`0.105%`) + sparse-`x`
//!    fixup + exact IEEE-754 RNE `f32 -> bf16` + `256 KiB` `f64`-RN `BF16` `SiLU` LUT (`LDG.E.CONSTANT`, 0 `MUFU`).
//! 5. `emit_moe_reduce_binned32_sm70`: Exact `320`-bit (`8 × 40`-bit radix-`2^40`) Ahrens–Demmel–Nguyen GPU reduction
//!    writing 16-byte-aligned `BinnedAcc32` (`2 × STG.E.128` coalesced to coherent sysmem `ar_out_va`).

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_TID_X,
};

#[inline]
fn emit_add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn emit_add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

/// Zero-HMUL2 pure-register unpack of 1 `u32` word (`8` MXFP4 nibbles) into `E2M1 * 2^-14` (`15` insns).
fn emit_unpack_mxfp4_u32_raw_f16x2(
    a: &mut Sm70Asm,
    w_reg: u8,
    wf: [u8; 4],
    t: [u8; 4],
    c_em: u8, // 0x0E00_0E00
    c_sg: u8, // 0x8000_8000
) {
    a.shf_l(t[0], w_reg, Src::Imm(9), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[1], w_reg, Src::Imm(5), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[2], w_reg, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(t[3], RZ, Src::Imm(3), w_reg, Ctrl::stall(4));

    a.lop3(wf[0], t[0], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(wf[1], t[1], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(wf[2], t[2], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(wf[3], t[3], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1));

    a.shf_l(t[0], w_reg, Src::Imm(12), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[1], w_reg, Src::Imm(8), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[2], w_reg, Src::Imm(4), RZ, Ctrl::stall(4));

    a.lop3(wf[0], t[0], Src::Reg(c_sg), wf[0], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[1], t[1], Src::Reg(c_sg), wf[1], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[2], t[2], Src::Reg(c_sg), wf[2], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[3], w_reg, Src::Reg(c_sg), wf[3], 0xEA, Ctrl::stall(6));
}

/// Exact IEEE-754 RNE `f32 -> bf16` (`u16` in low 16 bits of `dst`, matches `exact_moe::f32_to_bf16_rne` bit-for-bit!).
/// Uses `t0` as scratch (must be distinct from `src` and `dst`).
fn emit_f32_to_bf16_rne(a: &mut Sm70Asm, dst: u8, src: u8, t0: u8) {
    a.shf_r_u32(t0, RZ, Src::Imm(16), src, Ctrl::stall(6));
    a.lop3(t0, t0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(t0, t0, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(dst, src, Src::Reg(t0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(dst, RZ, Src::Imm(16), dst, Ctrl::stall(6));
}

/// Exact integer decode of one E2M1 nibble (`0..15` in `nib`) into signed `2 * E2M1(nib) ∈ [-12, +12]` (`i32`).
/// Mapping of magnitude `m = nib & 7`:
///   `0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12`.
/// Pure branchless ALU (10 instructions, zero LUT, zero SMEM):
///   `m <= 4`: `val = m`; `m == 5`: `6`; `m == 6`: `8`; `m == 7`: `12`.
///   Notice: for `m >= 4`, `val = (2 | (m & 1)) << (m >> 1)`? Check:
///   - `m = 4 (100)`: `(2 | 0) << 2`? No: `4 = 2 << 1`, `6 = 3 << 1`, `8 = 2 << 2`, `12 = 3 << 2`!
///   - Look at `m = [e1 e0 m0]`:
///     - `e = m >> 1` (`0..3`), `f = m & 1` (`0..1`):
///     - `e == 0`: `val = f` (`0, 1`)
///     - `e >= 1`: `val = (2 | f) << (e - 1)` -> `e=1: 2, 3`; `e=2: 4, 6`; `e=3: 8, 12`!!
///   CHECK ALL 8: `0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12`! 100% EXACT IN 7 OPS!
fn emit_decode_e2m1_x2_s32(a: &mut Sm70Asm, dst: u8, nib: u8, t0: u8, t1: u8, p0: u8) {
    // e = (nib & 6) >> 1; f = nib & 1
    a.lop3(t0, nib, Src::Imm(6), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(t1, nib, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(t0, RZ, Src::Imm(1), t0, Ctrl::stall(6)); // e ∈ 0..3
    a.isetp(p0, IntCmp::Eq, false, t0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // p0 = (e == 0)
    a.iadd3(t0, t0, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1)); // e - 1
    a.lop3(dst, t1, Src::Imm(2), RZ, 0xFC, Ctrl::stall(6)); // 2 | f
    a.shf_l(dst, dst, Src::Reg(t0), RZ, Ctrl::stall(6)); // (2 | f) << (e - 1)
    a.sel(dst, t1, Src::Reg(dst), Pred::p(p0), Ctrl::stall(6)); // if e == 0 -> f
    // Apply sign bit (nib & 8)
    a.lop3(t0, nib, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(p0, IntCmp::Ne, false, t0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(t1, dst, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6)); // ~dst (A=0xF0 -> ~A=0x0F)
    a.iadd3(t1, t1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -dst
    a.sel(dst, t1, Src::Reg(dst), Pred::p(p0), Ctrl::stall(6));
}

/// Emit `dst = -src` (32-bit two's complement negate) using `LOP3(~A)` + `IADD3(+1)`.
#[inline]
fn emit_neg_s32(a: &mut Sm70Asm, dst: u8, src: u8) {
    a.lop3(dst, src, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(dst, dst, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
}

/// Add exact signed 64-bit integer `(val_hi : val_lo) * 2^exp` into 10-word (`320`-bit) signed two's-complement
/// fixed-point accumulator `acc[0..10]` (where bit `0` = `2^-160`, bit `319` = `-2^+159`).
///
/// Branchless across all 10 words (`rel = exp + 160`, skipped cleanly if `rel < 0` or `rel >= 256`).
/// Uses 6 scratch regs `s0..s5` and predicates `P0..P2`.
#[allow(clippy::too_many_arguments)]
fn emit_add_i64_pow2_to_320(
    a: &mut Sm70Asm,
    acc_base: u8, // 10 consecutive regs: acc_base .. acc_base + 9
    val_lo: u8,
    val_hi: u8,
    exp: u8,
    s: [u8; 6], // [rel/widx, boff/val_s, w0, w1, w2, add_i]
) {
    // rel = exp + 160; fast path `0 <= rel < 256`; cold path `-64 < rel < 0` truncates toward 0 like ExactDyadicSum!
    a.iadd3(s[0], exp, Src::Imm(160), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Ge, true, s[0], Src::Imm(256), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_skip = a.label();
    a.bra(Pred::p(2), lbl_skip, Ctrl::stall(5));
    a.isetp(2, IntCmp::Lt, true, s[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_neg_rel = a.label();
    let lbl_do_add = a.label();
    a.bra(Pred::p(2), lbl_neg_rel, Ctrl::stall(5));

    // boff = rel & 31 -> s[5]; widx = rel >> 5 -> s[0]; val_s = val_hi >> 31 (arith) -> s[1]
    a.lop3(s[5], s[0], Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(s[0], RZ, Src::Imm(5), s[0], Ctrl::stall(1));
    a.shf_r_s32(s[1], RZ, Src::Imm(31), val_hi, Ctrl::stall(6));

    // Shift 96-bit `(val_s : val_hi : val_lo)` left by `boff ∈ 0..31` -> `(w2, w1, w0)` in `s[4], s[3], s[2]`
    a.shf_l(s[2], val_lo, Src::Reg(s[5]), RZ, Ctrl::stall(1));
    a.shf_l_hi(s[3], val_lo, Src::Reg(s[5]), val_hi, Ctrl::stall(1));
    a.shf_l_hi(s[4], val_hi, Src::Reg(s[5]), s[1], Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_do_add, Ctrl::stall(5));

    // Cold path `-64 < rel < 0`: `drop = -rel ∈ 1..63`; `abs(val) >> drop`, reapply sign, `widx = 0`!
    a.bind(lbl_neg_rel);
    emit_neg_s32(a, s[5], s[0]); // drop = -rel
    a.isetp(2, IntCmp::Ge, false, s[5], Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), lbl_skip, Ctrl::stall(5));
    a.mov(s[2], Src::Reg(val_lo), Ctrl::stall(1));
    a.mov(s[3], Src::Reg(val_hi), Ctrl::stall(1));
    a.shf_r_s32(s[1], RZ, Src::Imm(31), val_hi, Ctrl::stall(6)); // sign mask (0 or -1)
    a.isetp(2, IntCmp::Ne, false, s[1], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.lop3(s[2], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[3], s[3], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(s[2], s[2], Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(s[3], s[3], Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    });
    a.isetp(0, IntCmp::Lt, false, s[5], Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_r_u32_lo(s[4], s[2], Src::Reg(s[5]), s[3], Ctrl::stall(1));
    a.shf_r_u32(s[0], RZ, Src::Reg(s[5]), s[3], Ctrl::stall(6));
    a.iadd3(s[5], s[5], Src::Imm((-32i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(s[5], RZ, Src::Reg(s[5]), Pred::p(0), Ctrl::stall(6));
    a.shf_r_u32(s[2], RZ, Src::Reg(s[5]), s[3], Ctrl::stall(6));
    a.sel(s[2], s[4], Src::Reg(s[2]), Pred::p(0), Ctrl::stall(1));
    a.sel(s[3], s[0], Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    a.guarded(Pred::p(2), |a| {
        a.lop3(s[2], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[3], s[3], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(s[2], s[2], Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(s[3], s[3], Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    });
    a.shf_r_s32(s[1], RZ, Src::Imm(31), s[3], Ctrl::stall(1));
    a.mov(s[4], Src::Reg(s[1]), Ctrl::stall(1));
    a.mov(s[0], Src::Reg(RZ), Ctrl::stall(6));

    a.bind(lbl_do_add);

    // Unrolled 10-word carry chain (`P0` carries between words `0..9`; `P1..P4` overlapped for 3x fewer stalls!)
    for i in 0u8..10u8 {
        let ai = acc_base + i;
        // Select `add_i` into `s[5]`:
        //   if i < widx => 0
        //   if i == widx => w0 (s[2])
        //   if i == widx + 1 => w1 (s[3])
        //   if i == widx + 2 => w2 (s[4])
        //   if i >= widx + 3 => val_s (s[1])
        match i {
            0 => {
                a.isetp(4, IntCmp::Eq, false, s[0], Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));
                a.sel(s[5], s[2], Src::Reg(RZ), Pred::p(4), Ctrl::stall(4));
            }
            1 => {
                a.isetp(3, IntCmp::Eq, false, s[0], Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.isetp(4, IntCmp::Eq, false, s[0], Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(6));
                a.sel(s[5], s[3], Src::Reg(RZ), Pred::p(3), Ctrl::stall(4));
                a.sel(s[5], s[2], Src::Reg(s[5]), Pred::p(4), Ctrl::stall(4));
            }
            2 => {
                a.isetp(2, IntCmp::Eq, false, s[0], Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.isetp(3, IntCmp::Eq, false, s[0], Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.isetp(4, IntCmp::Eq, false, s[0], Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(6));
                a.sel(s[5], s[4], Src::Reg(RZ), Pred::p(2), Ctrl::stall(4));
                a.sel(s[5], s[3], Src::Reg(s[5]), Pred::p(3), Ctrl::stall(4));
                a.sel(s[5], s[2], Src::Reg(s[5]), Pred::p(4), Ctrl::stall(4));
            }
            _ => {
                a.isetp(1, IntCmp::Le, false, s[0], Src::Imm((i - 3) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.isetp(2, IntCmp::Eq, false, s[0], Src::Imm((i - 2) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.isetp(3, IntCmp::Eq, false, s[0], Src::Imm((i - 1) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.isetp(4, IntCmp::Eq, false, s[0], Src::Imm(i as u32), Pred::TRUE, PredOp::And, Ctrl::stall(6));
                a.sel(s[5], s[1], Src::Reg(RZ), Pred::p(1), Ctrl::stall(4));
                a.sel(s[5], s[4], Src::Reg(s[5]), Pred::p(2), Ctrl::stall(4));
                a.sel(s[5], s[3], Src::Reg(s[5]), Pred::p(3), Ctrl::stall(4));
                a.sel(s[5], s[2], Src::Reg(s[5]), Pred::p(4), Ctrl::stall(4));
            }
        }

        if i == 0 {
            a.iadd3(ai, ai, Src::Reg(s[5]), Src::Reg(RZ), Some(0), Ctrl::stall(4));
        } else if i < 9 {
            a.iadd3_x_carry(ai, ai, Src::Reg(s[5]), Src::Reg(RZ), Pred::p(0), Some(0), Ctrl::stall(4));
        } else {
            a.iadd3_x(ai, ai, Src::Reg(s[5]), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
        }
    }

    a.bind(lbl_skip);
}

/// Add one finite IEEE-754 `f32` register `x_f32` into 10-word (`320`-bit) signed accumulator `acc[0..10]`!
/// Exact for EVERY finite normal & subnormal `f32` (matches `ExactDyadicSum::add_f32` bit-for-bit!).
fn emit_add_f32_to_320(
    a: &mut Sm70Asm,
    acc_base: u8,
    x_f32: u8,
    v_lo: u8,
    v_hi: u8,
    v_exp: u8,
    s: [u8; 6],
) {
    // exp_raw = (x >> 23) & 0xFF -> s[0]; frac = x & 0x007F_FFFF -> v_lo
    a.shf_r_u32(s[0], RZ, Src::Imm(23), x_f32, Ctrl::stall(1));
    a.lop3(v_lo, x_f32, Src::Imm(0x007F_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[0], s[0], Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    // Skip NaN/Inf (`exp_raw == 255`) or ±0 (`exp_raw == 0 && frac == 0`)
    a.isetp(2, IntCmp::Eq, false, s[0], Src::Imm(0xFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(s[1], x_f32, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, s[1], Src::Reg(RZ), Pred::p(2), PredOp::Or, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::p(2), lbl_done, Ctrl::stall(5));

    // Subnormal (`exp_raw == 0`): mant = frac, exp = -149
    // Normal    (`exp_raw >  0`): mant = frac | 0x0080_0000, exp = exp_raw - 150
    a.isetp(1, IntCmp::Eq, false, s[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(s[1], v_lo, Src::Imm(0x0080_0000), RZ, 0xFC, Ctrl::stall(1));
    a.iadd3(s[2], s[0], Src::Imm((-150i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(v_lo, v_lo, Src::Reg(s[1]), Pred::p(1), Ctrl::stall(1));
    a.mov(s[3], Src::Imm((-149i32) as u32), Ctrl::stall(6));
    a.sel(v_exp, s[3], Src::Reg(s[2]), Pred::p(1), Ctrl::stall(1));

    // Apply sign bit (`x_f32 < 0` as signed i32!)
    a.isetp(1, IntCmp::Lt, true, x_f32, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(a, s[1], v_lo);
    a.sel(v_lo, s[1], Src::Reg(v_lo), Pred::p(1), Ctrl::stall(6));
    a.shf_r_s32(v_hi, RZ, Src::Imm(31), v_lo, Ctrl::stall(6));

    emit_add_i64_pow2_to_320(a, acc_base, v_lo, v_hi, v_exp, s);

    a.bind(lbl_done);
}

/// Negate 10-word (`320`-bit) signed two's-complement `acc[0..10]` in-place if negative (`acc[9] < 0`),
/// writing `sign_bit_out = 0x8000_0000` (if negative) or `0` (if non-negative)!
fn emit_abs_320(a: &mut Sm70Asm, acc_base: u8, sign_bit_out: u8, t0: u8) {
    a.isetp(2, IntCmp::Lt, true, acc_base + 9, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(t0, Src::Imm(0x8000_0000), Ctrl::stall(6));
    a.sel(sign_bit_out, t0, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
    let lbl_pos = a.label();
    a.bra(Pred::not_p(2), lbl_pos, Ctrl::stall(5));
    for i in 0u8..10u8 {
        a.lop3(acc_base + i, acc_base + i, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(5));
    a.iadd3(acc_base, acc_base, Src::Imm(1), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    for i in 1u8..9u8 {
        a.iadd3_x_carry(acc_base + i, acc_base + i, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Some(0), Ctrl::stall(6));
    }
    a.iadd3_x(acc_base + 9, acc_base + 9, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    a.bind(lbl_pos);
}

/// Convert 10-word (`320`-bit) signed two's-complement `acc[0..10]` (quantum `2^-160`) to **100% IEEE-754 RNE `f32`**!
/// Clobbers `acc[0..10]` (negates in-place if negative). Matches `ExactDyadicSum::to_f32_rne` BIT-FOR-BIT across
/// EVERY normal, subnormal, tie-to-even, zero, and overflow!
/// Uses 8 scratch regs `s[0..8]` and predicates `P0..P3`.
fn emit_320_to_f32_rne(a: &mut Sm70Asm, dst_f32: u8, acc_base: u8, s: [u8; 8]) {
    // s[0]=sign_bit, s[1]=top_idx, s[2]=top_w, s[3]=mid_w, s[4]=sticky, s[5]=flo/lshift/q, s[6]=exp/norm_hi, s[7]=tmp
    emit_abs_320(a, acc_base, s[0], s[7]);

    // Descending scan `i = 9..=0` -> find `top_idx, top_w, mid_w, sticky`!
    a.mov(s[1], Src::Imm(0xFFFF_FFFF), Ctrl::stall(1));
    a.mov(s[2], Src::Reg(RZ), Ctrl::stall(1));
    a.mov(s[3], Src::Reg(RZ), Ctrl::stall(1));
    a.mov(s[4], Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(3, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3 = found = false

    for i in (0u8..10u8).rev() {
        let ai = acc_base + i;
        // P0 = !found && (ai != 0) -> is_top
        a.isetp(0, IntCmp::Ne, false, ai, Src::Reg(RZ), Pred::not_p(3), PredOp::And, Ctrl::stall(13));
        // P1 = found && (top_idx == i + 1) -> is_mid
        a.isetp(1, IntCmp::Eq, false, s[1], Src::Imm((i + 1) as u32), Pred::p(3), PredOp::And, Ctrl::stall(13));
        // P2 = found && (top_idx > i + 1) -> is_low
        a.isetp(2, IntCmp::Gt, false, s[1], Src::Imm((i + 1) as u32), Pred::p(3), PredOp::And, Ctrl::stall(13));

        a.guarded(Pred::p(0), |a| {
            a.mov(s[1], Src::Imm(i as u32), Ctrl::stall(1));
            a.mov(s[2], Src::Reg(ai), Ctrl::stall(1));
        });
        a.guarded(Pred::p(1), |a| {
            a.mov(s[3], Src::Reg(ai), Ctrl::stall(1));
        });
        a.guarded(Pred::p(2), |a| {
            a.lop3(s[4], s[4], Src::Reg(ai), RZ, 0xFC, Ctrl::stall(1));
        });
        // found |= P0
        a.isetp(3, IntCmp::Ne, false, ai, Src::Reg(RZ), Pred::p(3), PredOp::Or, Ctrl::stall(13));
    }

    let lbl_done = a.label();
    let lbl_sub = a.label();

    // If `!found` -> exact +0.0f32!
    a.mov(dst_f32, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::not_p(3), lbl_done, Ctrl::stall(5));

    // flo = FLO.U32(top_w) (XU variable latency -> wr=0 + wait!)
    a.flo_u32(s[5], Src::Reg(s[2]), Ctrl::stall(5).with_wr(0));
    a.shf_l(s[6], s[1], Src::Imm(5), RZ, Ctrl::stall(6));
    a.iadd3(s[6], s[6], Src::Reg(s[5]), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // msb_bit
    a.iadd3(s[6], s[6], Src::Imm((-160i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6)); // exp_unbiased

    // Check overflow (`exp_unbiased > 127`) -> sign_bit | 0x7F80_0000
    a.isetp(0, IntCmp::Gt, true, s[6], Src::Imm(127), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(dst_f32, s[0], Src::Imm(0x7F80_0000), RZ, 0xFC, Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Check subnormal (`exp_unbiased < -126`)
    a.isetp(0, IntCmp::Lt, true, s[6], Src::Imm((-126i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub, Ctrl::stall(5));

    // --- Normal path (`-126 <= exp_unbiased <= 127`) ---
    // lshift = 31 - flo = (~flo) + 32 = (31 ^ flo) since flo ∈ 0..31!
    a.lop3(s[5], s[5], Src::Imm(31), RZ, 0x3C, Ctrl::stall(6));
    // norm_hi = ((top_w << 32) | mid_w) << lshift >> 32 -> s[1]; norm_lo = mid_w << lshift -> s[7]
    a.shf_l_hi(s[1], s[3], Src::Reg(s[5]), s[2], Ctrl::stall(1));
    a.shf_l(s[7], s[3], Src::Reg(s[5]), RZ, Ctrl::stall(6));
    // rem = (norm_hi & 0x7F) | norm_lo | sticky -> s[4]
    a.lop3(s[2], s[1], Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[4], s[4], Src::Reg(s[7]), s[2], 0xFE, Ctrl::stall(6)); // A | B | C (LUT 0xFE!)
    // round_bit = (norm_hi >> 7) & 1 -> s[2]; sig24 = norm_hi >> 8 -> s[1]; lsb = sig24 & 1 -> s[3]
    a.shf_r_u32(s[2], RZ, Src::Imm(7), s[1], Ctrl::stall(1));
    a.shf_r_u32(s[1], RZ, Src::Imm(8), s[1], Ctrl::stall(6));
    a.lop3(s[2], s[2], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(s[3], s[1], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    // round_up = (round_bit != 0) && ((rem != 0) || (lsb != 0))
    a.lop3(s[4], s[4], Src::Reg(s[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, s[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, s[4], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.iadd3(s[1], s[1], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    // Check mantissa carry-out (`sig24 == 0x0100_0000`) -> shift right 1, exp += 1!
    a.isetp(0, IntCmp::Ge, false, s[1], Src::Imm(0x0100_0000), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.shf_r_u32(s[1], RZ, Src::Imm(1), s[1], Ctrl::stall(1));
        a.iadd3(s[6], s[6], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.isetp(0, IntCmp::Gt, true, s[6], Src::Imm(127), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(dst_f32, s[0], Src::Imm(0x7F80_0000), RZ, 0xFC, Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Pack IEEE-754 normal f32: sign_bit | ((exp_unbiased + 127) << 23) | (sig24 & 0x007F_FFFF)
    a.iadd3(s[6], s[6], Src::Imm(127), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(s[6], s[6], Src::Imm(23), RZ, Ctrl::stall(1));
    a.lop3(s[1], s[1], Src::Imm(0x007F_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(dst_f32, s[0], Src::Reg(s[6]), s[1], 0xFE, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    // --- Subnormal path (`exp_unbiased < -126`) ---
    a.bind(lbl_sub);
    // If `exp_unbiased < -150` -> underflow to `sign_bit` (±0.0)!
    a.isetp(0, IntCmp::Lt, true, s[6], Src::Imm((-150i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(dst_f32, Src::Reg(s[0]), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Exact subnormal in units of 2^-149 = bit 11 of `acc[0..1]`:
    //   q = ((acc[1] << 32) | acc[0]) >> 11; round_bit = (acc[0] >> 10) & 1; rem = acc[0] & 0x3FF
    a.shf_r_u32_lo(s[1], acc_base, Src::Imm(11), acc_base + 1, Ctrl::stall(1));
    a.shf_r_u32(s[2], RZ, Src::Imm(10), acc_base, Ctrl::stall(1));
    a.lop3(s[4], acc_base, Src::Imm(0x3FF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[2], s[2], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(s[3], s[1], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[4], s[4], Src::Reg(s[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, s[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, s[4], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.iadd3(s[1], s[1], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.lop3(dst_f32, s[0], Src::Reg(s[1]), RZ, 0xFC, Ctrl::stall(6));

    a.bind(lbl_done);
}

/// Fast exact IEEE-754 RNE conversion of signed 64-bit `(val_hi : val_lo) * 2^exp` -> `f32`!
/// Used on the `>85%` ultra-fast path when a row has ZERO rare `e8m0` blocks AND ZERO sparse `x` elements!
/// Matches `exact_moe::i128_pow2_to_f32_rne` BIT-FOR-BIT!
fn emit_i64_pow2_to_f32_rne(
    a: &mut Sm70Asm,
    dst_f32: u8,
    val_lo: u8,
    val_hi: u8,
    exp: u8,
    s: [u8; 8],
) {
    // s[0]=sign_bit, s[1]=mag_lo, s[2]=mag_hi, s[3]=flo/lshift, s[4]=exp_u, s[5]=norm_hi, s[6]=norm_lo/rem, s[7]=tmp
    a.mov(s[1], Src::Reg(val_lo), Ctrl::stall(1));
    a.mov(s[2], Src::Reg(val_hi), Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, true, s[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(s[7], Src::Imm(0x8000_0000), Ctrl::stall(6));
    a.sel(s[0], s[7], Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
    a.guarded(Pred::p(0), |a| {
        a.lop3(s[1], s[1], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[2], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(s[1], s[1], Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(s[2], s[2], Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    });

    let lbl_done = a.label();
    let lbl_sub = a.label();

    // Check zero (`mag_lo | mag_hi == 0`) -> +0.0f32
    a.lop3(s[7], s[1], Src::Reg(s[2]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, s[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(dst_f32, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Normalize top word into `(top=s[2], bot=s[1])`:
    // If `mag_hi != 0`: `top = mag_hi, bot = mag_lo, base_bit = 32`
    // Else:             `top = mag_lo, bot = 0,      base_bit = 0`
    a.isetp(0, IntCmp::Ne, false, s[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(s[4], Src::Imm(32), Ctrl::stall(6));
    a.sel(s[4], s[4], Src::Reg(RZ), Pred::p(0), Ctrl::stall(1)); // base_bit
    a.sel(s[2], s[2], Src::Reg(s[1]), Pred::p(0), Ctrl::stall(1)); // top
    a.sel(s[1], s[1], Src::Reg(RZ), Pred::p(0), Ctrl::stall(6)); // bot

    a.flo_u32(s[3], Src::Reg(s[2]), Ctrl::stall(5).with_wr(0));
    a.iadd3(s[4], s[4], Src::Reg(exp), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(s[4], s[4], Src::Reg(s[3]), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // exp_unbiased

    // Check overflow (`exp_unbiased > 127`)
    a.isetp(0, IntCmp::Gt, true, s[4], Src::Imm(127), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(dst_f32, s[0], Src::Imm(0x7F80_0000), RZ, 0xFC, Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Check subnormal (`exp_unbiased < -126`)
    a.isetp(0, IntCmp::Lt, true, s[4], Src::Imm((-126i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub, Ctrl::stall(5));

    // Normal: align leading 1 to bit 31 (`lshift = 31 ^ flo`)
    a.lop3(s[3], s[3], Src::Imm(31), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l_hi(s[5], s[1], Src::Reg(s[3]), s[2], Ctrl::stall(1)); // norm_hi
    a.shf_l(s[6], s[1], Src::Reg(s[3]), RZ, Ctrl::stall(6)); // norm_lo
    a.lop3(s[7], s[5], Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[6], s[6], Src::Reg(s[7]), RZ, 0xFC, Ctrl::stall(6)); // rem
    a.shf_r_u32(s[7], RZ, Src::Imm(7), s[5], Ctrl::stall(1)); // round_bit
    a.shf_r_u32(s[5], RZ, Src::Imm(8), s[5], Ctrl::stall(6)); // sig24
    a.lop3(s[7], s[7], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(s[3], s[5], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // lsb
    a.lop3(s[6], s[6], Src::Reg(s[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, s[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, s[6], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.iadd3(s[5], s[5], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.isetp(0, IntCmp::Ge, false, s[5], Src::Imm(0x0100_0000), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.shf_r_u32(s[5], RZ, Src::Imm(1), s[5], Ctrl::stall(1));
        a.iadd3(s[4], s[4], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.isetp(0, IntCmp::Gt, true, s[4], Src::Imm(127), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(dst_f32, s[0], Src::Imm(0x7F80_0000), RZ, 0xFC, Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.iadd3(s[4], s[4], Src::Imm(127), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(s[4], s[4], Src::Imm(23), RZ, Ctrl::stall(1));
    a.lop3(s[5], s[5], Src::Imm(0x007F_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(dst_f32, s[0], Src::Reg(s[4]), s[5], 0xFE, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    // Subnormal (`exp_unbiased < -126`):
    // Shift normalized `(norm_hi : norm_lo)` (where bit 31 of `norm_hi` = `2^exp_unbiased`) right by `rsh = -126 - exp_unbiased + 8`!
    // Check: for `exp_unbiased = -127`, bit 31 is `2^-127`, we want units of `2^-149` -> shift right by `22` (`9` bits below `norm_hi[31]` -> `rsh = 9` -> `sig = norm_hi >> 9`, round_bit = bit `8`, sticky = bits `7:0 | norm_lo`)!
    // In general: `rsh = (-118) - exp_unbiased` ∈ `9..32` for `exp_unbiased ∈ -150..-127`!
    // Check `exp_unbiased = -150`: `rsh = 32` -> `sig = 0`, round_bit = bit `31` (= `1`), sticky = `(norm_hi & 0x7FFF_FFFF) | norm_lo`!
    a.bind(lbl_sub);
    a.isetp(0, IntCmp::Lt, true, s[4], Src::Imm((-150i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(dst_f32, Src::Reg(s[0]), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.lop3(s[3], s[3], Src::Imm(31), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l_hi(s[5], s[1], Src::Reg(s[3]), s[2], Ctrl::stall(1)); // norm_hi (bit 31 == 1)
    a.shf_l(s[6], s[1], Src::Reg(s[3]), RZ, Ctrl::stall(6)); // norm_lo
    // rsh = -118 - exp_unbiased = (~exp_unbiased) - 117 (`9..32`)
    a.lop3(s[3], s[4], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(s[3], s[3], Src::Imm((-117i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6)); // rsh ∈ 9..32
    // sig = norm_hi >> rsh (SHF.R.U32 clamps shift=32 -> 0!)
    a.shf_r_u32(s[1], RZ, Src::Reg(s[3]), s[5], Ctrl::stall(1)); // sig
    // round_bit = (norm_hi >> (rsh - 1)) & 1
    a.iadd3(s[2], s[3], Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6)); // rsh - 1 ∈ 8..31
    a.shf_r_u32(s[7], RZ, Src::Reg(s[2]), s[5], Ctrl::stall(6));
    a.lop3(s[7], s[7], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    // lower_bits of norm_hi below round_bit: shift `norm_hi` left by `33 - rsh` (`1..24`)!
    // Wait: `33 - rsh = 32 - (rsh - 1)` -> `SHF.L(norm_hi, 32 - (rsh - 1))` clears `sig` and `round_bit`!
    a.lop3(s[4], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(s[4], s[4], Src::Imm(33), Src::Reg(RZ), None, Ctrl::stall(6)); // 32 - (rsh - 1) ∈ 1..24
    a.shf_l(s[2], s[5], Src::Reg(s[4]), RZ, Ctrl::stall(6)); // bits below round_bit!
    a.lop3(s[6], s[6], Src::Reg(s[2]), RZ, 0xFC, Ctrl::stall(6)); // rem
    a.lop3(s[3], s[1], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // lsb
    a.lop3(s[6], s[6], Src::Reg(s[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, s[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, s[6], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.iadd3(s[1], s[1], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.lop3(dst_f32, s[0], Src::Reg(s[1]), RZ, 0xFC, Ctrl::stall(6));

    a.bind(lbl_done);
}

// ============================================================================
// 1. Fasi–Higham–Mikaitis–Pranesh `HMMA.884` Numerical Silicon Probe (`sm_70`)
// ============================================================================

/// Pure-Rust Volta `sm_70` SASS port of Fasi–Higham–Mikaitis–Pranesh (`PeerJ CS 7:e330`)!
///
/// Proves on real `PG500-216` & `V100S` silicon under R580:
/// - Single-tile (`K_iters=1, S_chunks=1`): 0 guard bits + RZ truncation (`2^24 + 1 -> 2^24`), 2 carry bits,
///   exact FP16 subnormal multiply, exact integer sums `<= 2^24`.
/// - Multi-chunk (`K_iters=80, S_chunks=16`, `K = 5120`): `320 * 24 * 2048 = 15,728,640 <= 2^24` per chunk ->
///   `F2I.TRUNC.NTZ` + `IADD3` gives 0-error exact `i32` over full `K = 5120`!
///
/// - `block = 32` (1 warp), `grid = (1, 1, 1)`, `smem = 0`, `regs = 48`
/// - Param buffer (`c[0][0x160..0x194]`, 52 bytes):
///     `0x160`: A_ptr (`[16, K_total]` FP16 row-major)
///     `0x168`: B_ptr (`[16, K_total]` FP16 row-major, computes `A @ B^T`)
///     `0x170`: C_init (`[16, 16]` FP32 row-major, loaded into chunk 0)
///     `0x178`: D_f32 (`[16, 16]` FP32 row-major, raw `HMMA.884` FP32 output of last chunk)
///     `0x180`: D_i32 (`[16, 16]` i32 row-major, `S_chunks`-accumulated `F2I.TRUNC.NTZ` sum)
///     `0x188`: K_iters (`u32`: `K=4` steps per chunk)
///     `0x18C`: S_chunks (`u32`: number of chunks)
///     `0x190`: K_total (`u32` = `K_iters * 4 * S_chunks`)
pub fn emit_hmma884_fasi_higham_probe_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_A: u16 = 0x160;
    const P_B: u16 = 0x168;
    const P_C: u16 = 0x170;
    const P_DF: u16 = 0x178;
    const P_DI: u16 = 0x180;
    const P_KITERS: u16 = 0x188;
    const P_SCHUNKS: u16 = 0x18C;
    const P_KTOT: u16 = 0x190;

    // R0..R7: HMMA FP32 accumulators; R8..R15: exact i32 chunk accumulators
    // R16..R17: A frag (2 regs = 4 FP16); R18..R19: B frag (2 regs = 4 FP16)
    const R_A: u8 = 16;
    const R_B: u8 = 18;
    const R_GA: u8 = 20; // 20..21
    const R_GB: u8 = 22; // 22..23
    const R_P0: u8 = 24; // 24..25
    const R_P2: u8 = 26; // 26..27
    const R_LANE: u8 = 28;
    const R_ROW0: u8 = 29;
    const R_COL0: u8 = 30;
    const R_S: u8 = 31;
    const R_KI: u8 = 32;
    const R_T0: u8 = 33;
    const R_T1: u8 = 34;
    const R_T2: u8 = 35;
    const R_T3: u8 = 36;

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(5).with_wr(0));
    for r in (8u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.lop3(R_LANE, R_LANE, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));

    // Exact Volta HMMA.884 RowCol A/B row mapping for 1 warp (`16×16×4`):
    //   a_row = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1)
    //   b_row = (lane & 3) | ((lane & 16) >> 2) | (lane & 8)
    a.lop3(R_T0, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T2, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T3, R_LANE, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T2, R_T0, Src::Reg(R_T1), R_T2, 0xFE, Ctrl::stall(1)); // a_row
    a.lop3(R_T3, R_T0, Src::Reg(R_T1), R_T3, 0xFE, Ctrl::stall(6)); // b_row

    // GA = A + a_row * (K_total * 2); GB = B + b_row * (K_total * 2)
    a.mov(R_T0, Src::Cbuf(0, P_KTOT), Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_T0), Src::Cbuf(0, P_A), false, Ctrl::stall(1));
    a.imad_wide(R_GB, R_T3, Src::Reg(R_T0), Src::Cbuf(0, P_B), false, Ctrl::stall(6));

    // Output (row0, row0+2, col0)
    a.lop3(R_T0, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T2, R_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_ROW0, R_T0, Src::Reg(R_T1), R_T2, 0xFE, Ctrl::stall(1));
    a.lop3(R_COL0, R_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));

    // Load C_init[row0, col0..+1/+4..+5] & C_init[row0+2, col0..+1/+4..+5] -> R0..R7
    a.shf_l(R_T0, R_ROW0, Src::Imm(4), RZ, Ctrl::stall(6)); // row0 * 16
    a.iadd3(R_T0, R_T0, Src::Reg(R_COL0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_C), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, 0, R_P0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B64, 4, R_P0, 16, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B64, 2, R_P0, 128, Ctrl::stall(1).with_wr(0)); // +2 rows = +32 f32 = +128 B
    a.ldg_e(MemSize::B64, 6, R_P0, 144, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    a.mov(R_S, Src::Cbuf(0, P_SCHUNKS), Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P2 = is_first_chunk = true

    let lbl_s = a.label();
    a.bind(lbl_s);

    // Zero R0..R7 on chunks s >= 1 (keep C_init on chunk 0!)
    a.guarded(Pred::not_p(2), |a| {
        for r in (0u8..8u8).step_by(2) {
            a.cs2r_zero64(r, Ctrl::stall(1));
        }
    });
    a.isetp(2, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P2 = false

    a.mov(R_KI, Src::Cbuf(0, P_KITERS), Ctrl::stall(6));
    let lbl_k = a.label();
    a.bind(lbl_k);

    a.ldg_e(MemSize::B64, R_A, R_GA, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B64, R_B, R_GB, 0, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GA, 8, 1);
    emit_add_u64_imm(&mut a, R_GB, 8, 1);

    for step in 0u8..4u8 {
        let d = step * 2;
        let is_last = step == 3;
        let mut c = Ctrl::stall(if is_last { 12 } else { 4 });
        if is_last {
            c = c.with_wr(4);
        }
        a.hmma_884(step, d, R_A, R_B, d, HmmaLayout::RowCol, c);
    }

    a.iadd3(R_KI, R_KI, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.isetp(0, IntCmp::Gt, true, R_KI, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_k, Ctrl::stall(5));

    // Chunk drain: `F2I.TRUNC.NTZ` into exact `i32` accumulators R8..R15!
    for r in 0u8..8u8 {
        a.f2i_s32_f32_trunc(R_T2, Src::Reg(r), Ctrl::stall(5).with_wr(5));
        a.iadd3(8 + r, 8 + r, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 5));
    }

    a.iadd3(R_S, R_S, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_S, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_s, Ctrl::stall(5));

    // Write D_f32 (R0..R7) and D_i32 (R8..R15) using disjoint address pairs R_P0 / R_P2!
    a.imad_wide(R_P0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_DF), false, Ctrl::stall(1));
    a.imad_wide(R_P2, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_DI), false, Ctrl::stall(6));
    a.stg_e(MemSize::B64, R_P0, 0, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P0, 4, 16, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P0, 2, 128, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P0, 6, 144, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P2, 8, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P2, 12, 16, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P2, 10, 128, Ctrl::stall(1));
    a.stg_e(MemSize::B64, R_P2, 14, 144, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_hmma884_fasi_higham_probe_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

// ============================================================================
// 2. GPU Exact `P = 2` 12-Bit FP16 Bit-Plane Splitter (`FP16` or `BF16` input!)
// ============================================================================

/// Zero-atomic GPU exact activation bit-plane splitter (`X[M, K]` -> `X_planes[M, 2, K]` FP16 + `q_exp[M]` + `sparse`).
///
/// - `block = 256` (`8` warps), `grid = (M, 1, 1)`, `smem = 1,088 B`, `regs = 48`
/// - `K` must be a multiple of `256` (`5120` = `20 × 256`, `2304` = `9 × 256`!)
/// - Guarantees for EVERY `k ∈ 0..K`:
///     `x[k] == (f16(hi[k]) * 4096 + f16(lo[k])) * 2^q_exp` (if dense, `hi, lo ∈ [-2048, +2048]`)
///     OR `hi[k] = lo[k] = 0` and `(k, mant, exp)` appended to `sparse_out[m]` (exact, zero atomics, deterministic order!).
/// - Param buffer (`c[0][0x160..0x194]`, 52 bytes):
///     `0x160`: X_ptr (`[M, K]` u16 — FP16 if `!is_bf16`, BF16 if `is_bf16`)
///     `0x168`: X_planes_ptr (`[M, 2, K]` FP16: row `2*m + 0` = hi, row `2*m + 1` = lo)
///     `0x170`: q_exp_ptr (`[M]` i32)
///     `0x178`: sparse_cnt_ptr (`[M]` u32)
///     `0x180`: sparse_out_ptr (`[M, max_sp]` `SparseActElem` = 8 B each)
///     `0x188`: K (`u32`, multiple of 256)
///     `0x18C`: max_sp (`u32`, e.g. `K`)
pub fn emit_act_split_planes12_sm70(is_bf16: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_PL: u16 = 0x168;
    const P_QEXP: u16 = 0x170;
    const P_SCNT: u16 = 0x178;
    const P_SOUT: u16 = 0x180;
    const P_K: u16 = 0x188;
    const P_MAXSP: u16 = 0x18C;

    // SMEM layout (`2,112 B` — zero-divergence Hillis–Steele ping-pong scan!):
    //   0..32     : warp_max / warp_sum (`8 × u32`)
    //   32..1056  : scan_a[256] (`256 × u32`)
    //   1056..2080: scan_b[256] (`256 × u32`)
    const SM_WARP: i32 = 0;
    const SM_SCAN: i32 = 32;
    const SM_SCAN2: i32 = 1056;
    const SM_WARP_MIN: i32 = 2080;

    const R_TID: u8 = 0;
    const R_M: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_K: u8 = 4;
    const R_BASE: u8 = 5;
    const R_MAX: u8 = 6;
    const R_QEXP: u8 = 7;
    const R_SPCNT: u8 = 8;
    const R_PX: u8 = 10; // 10..11
    const R_PHI: u8 = 12; // 12..13
    const R_PLO: u8 = 14; // 14..15
    const R_PSOUT: u8 = 16; // 16..17
    const R_PTMP: u8 = 18; // 18..19
    const R_BITS: u8 = 20;
    const R_MAG: u8 = 21;
    const R_SIGN: u8 = 22;
    const R_MANT: u8 = 23;
    const R_EELEM: u8 = 24;
    const R_HI16: u8 = 25;
    const R_LO16: u8 = 26;
    const R_SP_PAIR: u8 = 28; // 28..29 (2-aligned for STG.E.64)
    const R_T0: u8 = 30;
    const R_T1: u8 = 31;
    const R_T2: u8 = 32;
    const R_T3: u8 = 33;
    const R_T4: u8 = 34;
    const R_FLAG: u8 = 35;
    const R_SCAN: u8 = 36;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P_K), Ctrl::stall(1));
    a.mov(R_MAX, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SPCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // Row base pointers:
    //   X_row   = X + (m * K + tid) * 2
    //   PL_hi   = PL + ((2*m) * K + tid) * 2
    //   PL_lo   = PL + ((2*m + 1) * K + tid) * 2
    a.imad(R_T0, R_M, Src::Reg(R_K), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(6));

    a.shf_l(R_T2, R_M, Src::Imm(1), RZ, Ctrl::stall(6)); // 2*m
    a.imad(R_T3, R_T2, Src::Reg(R_K), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_PHI, R_T3, Src::Reg(R_T1), Src::Cbuf(0, P_PL), false, Ctrl::stall(6));
    a.shf_l(R_T4, R_K, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2 bytes
    emit_add_u64_reg(&mut a, R_PLO, R_PHI, R_T4, 1);

    // Sparse out row base = sparse_out + m * max_sp * 8
    a.mov(R_T2, Src::Cbuf(0, P_MAXSP), Ctrl::stall(6));
    a.imad(R_T2, R_M, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(6));
    a.mov(R_T3, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PSOUT, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_SOUT), false, Ctrl::stall(6));

    // --- Pass 1: Exact `max_u16` across all finite elements in row `m` ---
    a.mov(R_PTMP, Src::Reg(R_PX), Ctrl::stall(1));
    a.mov(R_PTMP + 1, Src::Reg(R_PX + 1), Ctrl::stall(1));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let max_finite_u16: u32 = if is_bf16 { 0x7F7F } else { 0x7BFF };

    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.ldg_e(MemSize::B16, R_BITS, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_MAG, R_BITS, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    emit_add_u64_imm(&mut a, R_PTMP, 512, 1); // +256 * 2 bytes
    // Ignore Inf/NaN (`mag <= max_finite_u16`)
    a.isetp(0, IntCmp::Le, false, R_MAG, Src::Imm(max_finite_u16), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Gt, false, R_MAG, Src::Reg(R_MAX), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.sel(R_MAX, R_MAG, Src::Reg(R_MAX), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_BASE, R_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_BASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_p1, Ctrl::stall(5));

    // Warp reduce max
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_MAX, delta, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Gt, false, R_T0, Src::Reg(R_MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MAX, R_T0, Src::Reg(R_MAX), Pred::p(0), Ctrl::stall(6));
    }
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_MAX, SM_WARP, Ctrl::stall(5));
    });
    a.bar_sync(Ctrl::stall(5));

    // ALL 256 threads uniformly reduce 8 warps -> compute exact `q_exp` (ZERO divergent branches -> Volta ITS 100% converged!)
    a.mov(R_MAX, Src::Reg(RZ), Ctrl::stall(1));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Gt, false, R_T0, Src::Reg(R_MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MAX, R_T0, Src::Reg(R_MAX), Pred::p(1), Ctrl::stall(6));
    }
    a.isetp(2, IntCmp::Eq, false, R_MAX, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    if !is_bf16 {
        // FP16: exp_raw = max >> 10; if 0 -> flo(max) - 24 else exp_raw - 15; q_exp = max_msb - 22
        a.shf_r_u32(R_T0, RZ, Src::Imm(10), R_MAX, Ctrl::stall(6));
        a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.flo_u32(R_T1, Src::Reg(R_MAX), Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Imm((-37i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1)); // -15 - 22 = -37
        a.iadd3(R_T1, R_T1, Src::Imm((-46i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // -24 - 22 = -46
        a.sel(R_QEXP, R_T1, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
    } else {
        // BF16: exp_raw = max >> 7; if 0 -> flo(max) - 133 else exp_raw - 127; q_exp = max_msb - 22
        a.shf_r_u32(R_T0, RZ, Src::Imm(7), R_MAX, Ctrl::stall(6));
        a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.flo_u32(R_T1, Src::Reg(R_MAX), Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Imm((-149i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1)); // -127 - 22 = -149
        a.iadd3(R_T1, R_T1, Src::Imm((-155i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // -133 - 22 = -155
        a.sel(R_QEXP, R_T1, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
    }
    a.sel(R_QEXP, RZ, Src::Reg(R_QEXP), Pred::p(2), Ctrl::stall(6)); // if max == 0 -> q_exp = 0

    // Thread 0 stores `q_exp_out[m]` (predicated, ZERO branch divergence!)
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_QEXP), false, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.stg_e(MemSize::B32, R_PTMP, R_QEXP, 0, Ctrl::stall(5));
    });
    a.bar_sync(Ctrl::stall(5));

    // --- Pass 2: Split every `x[m, base + tid]` into exact `(d_hi_f16, d_lo_f16)` + deterministic sparse list! ---
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_p2 = a.label();
    a.bind(lbl_p2);

    a.ldg_e(MemSize::B16, R_BITS, R_PX, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_MAG, R_BITS, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_r_u32(R_SIGN, RZ, Src::Imm(15), R_BITS, Ctrl::stall(6));
    emit_add_u64_imm(&mut a, R_PX, 512, 1);

    // P4 = finite non-zero (`mag != 0 && mag <= max_finite_u16`)
    a.isetp(4, IntCmp::Ne, false, R_MAG, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(4, IntCmp::Le, false, R_MAG, Src::Imm(max_finite_u16), Pred::p(4), PredOp::And, Ctrl::stall(13));

    if !is_bf16 {
        a.shf_r_u32(R_T0, RZ, Src::Imm(10), R_MAG, Ctrl::stall(1)); // exp_raw
        a.lop3(R_T1, R_MAG, Src::Imm(0x3FF), RZ, 0xC0, Ctrl::stall(6)); // frac
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(R_T2, R_T1, Src::Imm(0x400), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(R_T3, R_T0, Src::Imm((-25i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_MANT, R_T1, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(1));
        a.mov(R_T4, Src::Imm((-24i32) as u32), Ctrl::stall(6));
        a.sel(R_EELEM, R_T4, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    } else {
        a.shf_r_u32(R_T0, RZ, Src::Imm(7), R_MAG, Ctrl::stall(1)); // exp_raw
        a.lop3(R_T1, R_MAG, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6)); // frac
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(R_T2, R_T1, Src::Imm(0x80), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(R_T3, R_T0, Src::Imm((-134i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_MANT, R_T1, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(1));
        a.mov(R_T4, Src::Imm((-133i32) as u32), Ctrl::stall(6));
        a.sel(R_EELEM, R_T4, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    }

    // Strip trailing zeros from `R_MANT` (`tz = FLO(mant & -mant)`) -> matches CPU `ActPlanes12` 100% bit-for-bit
    // and reduces `scx` to 0 on almost every FP16/BF16 row!
    emit_neg_s32(&mut a, R_T0, R_MANT);
    a.lop3(R_T0, R_MANT, Src::Reg(R_T0), RZ, 0xC0, Ctrl::stall(6)); // mant & -mant
    a.flo_u32(R_T0, Src::Reg(R_T0), Ctrl::stall(5).with_wr(0));
    a.lop3(R_T0, R_T0, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0)); // tz ∈ 0..10 (clamped if !P4)
    a.shf_r_u32(R_MANT, RZ, Src::Reg(R_T0), R_MANT, Ctrl::stall(1));
    a.iadd3(R_EELEM, R_EELEM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    // shift = e_elem - q_exp = e_elem + (~q_exp + 1)
    emit_neg_s32(&mut a, R_T0, R_QEXP);
    a.iadd3(R_T0, R_EELEM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // shift (signed i32)

    // P5 = dense (`P4 && shift >= 0`), P6 = sparse (`P4 && shift < 0`)
    a.isetp(5, IntCmp::Ge, true, R_T0, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Lt, true, R_T0, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    // Compute balanced 12-bit FP16 digits for dense elements (0 for non-dense!)
    a.shf_l(R_T1, R_MANT, Src::Reg(R_T0), RZ, Ctrl::stall(6)); // mag_int = mant << shift
    a.isetp(0, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(&mut a, R_T2, R_T1);
    a.sel(R_T1, R_T2, Src::Reg(R_T1), Pred::p(0), Ctrl::stall(6)); // v_int (signed i32)
    // d_hi = (v_int + 2048) >> 12 (arithmetic!); d_lo = v_int - (d_hi << 12)
    a.iadd3(R_T2, R_T1, Src::Imm(2048), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_s32(R_T2, RZ, Src::Imm(12), R_T2, Ctrl::stall(6)); // d_hi ∈ [-2048, +2048]
    a.shf_l(R_T3, R_T2, Src::Imm(12), RZ, Ctrl::stall(6));
    emit_neg_s32(&mut a, R_T3, R_T3);
    a.iadd3(R_T3, R_T1, Src::Reg(R_T3), Src::Reg(RZ), None, Ctrl::stall(6)); // d_lo ∈ [-2048, +2047]
    // Exact integer -> f32 -> f16 (both XU variable latency -> tag wr + wait!)
    a.i2f_s32(R_T2, Src::Reg(R_T2), Ctrl::stall(1).with_wr(1));
    a.i2f_s32(R_T3, Src::Reg(R_T3), Ctrl::stall(5).with_wr(2));
    a.f2f_f16_f32(R_HI16, Src::Reg(R_T2), Ctrl::stall(1).with_wr(3).with_wait(1 << 1));
    a.f2f_f16_f32(R_LO16, Src::Reg(R_T3), Ctrl::stall(5).with_wr(4).with_wait(1 << 2));
    a.sel(R_HI16, R_HI16, Src::Reg(RZ), Pred::p(5), Ctrl::stall(1).with_wait(1 << 3));
    a.sel(R_LO16, R_LO16, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6).with_wait(1 << 4));

    a.stg_e(MemSize::B16, R_PHI, R_HI16, 0, Ctrl::stall(1).with_rd(0));
    a.stg_e(MemSize::B16, R_PLO, R_LO16, 0, Ctrl::stall(5).with_rd(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_add_u64_imm(&mut a, R_PHI, 512, 1);
    emit_add_u64_imm(&mut a, R_PLO, 512, 1);

    // Zero-atomic, ZERO-DIVERGENCE deterministic sparse compaction (skipped uniformly when block_sum == 0!)
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
    a.sel(R_FLAG, R_T1, Src::Reg(RZ), Pred::p(6), Ctrl::stall(6)); // flag ∈ {0, 1} (preserved!)
    a.mov(R_T0, Src::Reg(R_FLAG), Ctrl::stall(1));
    a.shf_l(R_T2, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // tid * 4 (preserved!)
    a.sts(MemSize::B32, R_T2, R_FLAG, SM_SCAN, Ctrl::stall(5).with_rd(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    // Warp sum of `flag` (100% warp-converged!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T1, R_T0, delta, Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    }
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T3, R_WID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T3, R_T0, SM_WARP, Ctrl::stall(5).with_rd(1));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.bar_sync(Ctrl::stall(5));

    // All 256 threads uniformly sum the 8 warp counts into `R_T0` (`block_sum`)!
    a.mov(R_T0, Src::Reg(RZ), Ctrl::stall(1));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T1, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    }
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_no_sp = a.label();
    a.bra(Pred::p(0), lbl_no_sp, Ctrl::stall(5)); // 100% CTA-uniform branch!

    // Slow path (`block_sum > 0`): 5-step Hillis–Steele intra-warp scan + warp prefix sum (ZERO divergent branches!)
    a.mov(R_SCAN, Src::Reg(R_FLAG), Ctrl::stall(6));
    for step in 0u32..5u32 {
        let d = 1u32 << step;
        let src_sm = if (step & 1) == 0 { SM_SCAN } else { SM_SCAN2 };
        let dst_sm = if (step & 1) == 0 { SM_SCAN2 } else { SM_SCAN };
        a.isetp(0, IntCmp::Ge, false, R_LANE, Src::Imm(d), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.iadd3(R_T3, R_T2, Src::Imm((-(d as i32 * 4)) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_T3, R_T3, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6));
        a.lds(MemSize::B32, R_T1, R_T3, src_sm, Ctrl::stall(5).with_wr(0));
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        a.guarded(Pred::p(0), |a| {
            a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
        });
        a.sts(MemSize::B32, R_T2, R_SCAN, dst_sm, Ctrl::stall(5).with_rd(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        a.bar_sync(Ctrl::stall(5));
    }
    // Convert inclusive intra-warp scan -> exclusive intra-warp scan (`R_SCAN -= R_FLAG`), then add `warp_offset`!
    emit_neg_s32(&mut a, R_T1, R_FLAG);
    a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T1, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Gt, false, R_WID, Src::Imm(w as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.guarded(Pred::p(0), |a| {
            a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
        });
    }

    // Predicated sparse store (`P1 = P6 && (slot < max_sp)`) — ZERO divergent branches!!
    a.iadd3(R_T1, R_SCAN, Src::Reg(R_SPCNT), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_T1, Src::Cbuf(0, P_MAXSP), Pred::p(6), PredOp::And, Ctrl::stall(13));
    a.isetp(2, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(&mut a, R_T3, R_MANT);
    a.sel(R_T3, R_T3, Src::Reg(R_MANT), Pred::p(2), Ctrl::stall(6));
    a.iadd3(R_T4, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6)); // k
    a.shf_l(R_T3, R_T3, Src::Imm(16), RZ, Ctrl::stall(1));
    a.lop3(R_SP_PAIR, R_T4, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_SP_PAIR, R_SP_PAIR, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(1));
    a.lop3(R_SP_PAIR + 1, R_EELEM, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));

    a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6)); // slot * 8 bytes
    emit_add_u64_reg(&mut a, R_PTMP, R_PSOUT, R_T1, 2);
    a.guarded(Pred::p(1), |a| {
        a.stg_e(MemSize::B64, R_PTMP, R_SP_PAIR, 0, Ctrl::stall(5).with_rd(1));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.iadd3(R_SPCNT, R_SPCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    a.bind(lbl_no_sp);
    a.bar_sync(Ctrl::stall(5));
    a.iadd3(R_BASE, R_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_BASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_p2, Ctrl::stall(5));

    // Thread 0 stores final `sparse_cnt_out[m]`!
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_M, Src::Reg(R_T1), Src::Cbuf(0, P_SCNT), false, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.stg_e(MemSize::B32, R_PTMP, R_SPCNT, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if is_bf16 {
            "sass_act_split_planes12_bf16_sm70".to_string()
        } else {
            "sass_act_split_planes12_f16_sm70".to_string()
        },
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 2_112,
        block_x: 256,
    }
}

// ============================================================================
// 3. Exact `HMMA.884` `8×32×64` Dense Integer MoE (`SwiGLU` W1+W3 & `Down` W2)
// ============================================================================

/// Exact `HMMA.884` Bit-Plane `W1 + W3` Grouped Indirect MoE (`g ∈ 1..=8`, `P = 2`, 80 regs, 6,144 B SMEM!).
///
/// Packs `g <= 8` tokens into `BM = 16` `HMMA` rows via `(row_hi(t), row_hi(t)+2)` so the EXACT SAME thread
/// holds both `sum_hi` & `sum_lo` with ZERO shuffles! Drains exact integer FP32 accumulators via `F2I.TRUNC.NTZ`
/// every `chunk_tiles` `BK = 64` tiles (`5` for `K=5120 -> K_acc=320`) and writes exact `i64` dense sums
/// (`(sum_hi << 12) + sum_lo`) to `G_i64[dst_slot, N]` and `U_i64[dst_slot, N]` via `STG.E.128`!
///
/// - `block = 64` (`2` warps), `grid = (N / 32, n_groups, 1)`, `smem = 6,144 B`, `regs = 80`
/// - Param buffer (`c[0][0x160..0x1B0]`, 80 bytes):
///     `0x160`: X_planes (`[M, 2, K]` FP16)
///     `0x168`: W1_base, `0x170`: S1_base, `0x178`: W3_base, `0x180`: S3_base
///     `0x188`: G_i64_out (`[slots, N]` i64), `0x190`: U_i64_out (`[slots, N]` i64)
///     `0x198`: desc_ptr (`[n_groups]` × 256 B: `slot_id, g_cnt<=8, tok[0..8]@8, dst[0..8]@72`)
///     `0x1A0`: N (u32), `0x1A4`: K (u32), `0x1A8`: w_stride (u32), `0x1AC`: s_stride (u32), `0x1B0`: chunk_tiles (u32 = 5)
pub fn emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_XP: u16 = 0x160;
    const P_W1: u16 = 0x168;
    const P_S1: u16 = 0x170;
    const P_W3: u16 = 0x178;
    const P_S3: u16 = 0x180;
    const P_GOUT: u16 = 0x188;
    const P_UOUT: u16 = 0x190;
    const P_DESC: u16 = 0x198;
    const P_N: u16 = 0x1A0;
    const P_K: u16 = 0x1A4;
    const P_WSTRIDE: u16 = 0x1A8;
    const P_SSTRIDE: u16 = 0x1AC;
    const P_CHUNKT: u16 = 0x1B0;

    // Exact 80-reg map (R0..R77 + 2 PC = 80 regs exact!):
    //   H_g: R0..R7, I_g: R8..R15, H_u: R16..R23, I_u: R24..R31
    //   A_frag: R32..R35 (4-aligned, ALSO reused as unpack [T0..T3] when dead!)
    //   B_frag: R36..R39 (4-aligned)
    //   LDG_A0: R40..R43, LDG_A1: R44..R47, LDG_B: R48..R51, WF: R52..R55
    //   GA: 56..57, GW1: 58..59, GS1: 60..61, GW3: 62..63, GS3: 64..65
    const R_A_FRAG: u8 = 32;
    const R_B_FRAG: u8 = 36;
    const R_LDG_A0: u8 = 40;
    const R_LDG_A1: u8 = 44;
    const R_LDG_B: u8 = 48;
    const R_WF: u8 = 52;
    const R_GA: u8 = 56;
    const R_GW1: u8 = 58;
    const R_GS1: u8 = 60;
    const R_GW3: u8 = 62;
    const R_GS3: u8 = 64;
    const R_S_U8: u8 = 66;
    const R_KTILES: u8 = 67;
    const R_CREM: u8 = 68;
    const R_STS_A: u8 = 69;
    const R_STS_B: u8 = 70;
    const R_LDS_A: u8 = 71;
    const R_LDS_B: u8 = 72;
    const R_C_EM: u8 = 73;
    const R_C_SG: u8 = 74;
    const R_T0: u8 = 75;
    const R_T1: u8 = 76;
    const R_T2: u8 = 77;

    // SMEM (`6,144 B` — NO scale buffer needed!!):
    //   0..2048    : A_k0[16,32] + A_k1[16,32] FP16
    //   2048..6144 : B_k0[32,32] + B_k1[32,32] FP16 (exact integers in [-24, +24]!)
    const BASE_B: u32 = 2048;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // desc_ptr -> R_GA temporarily
    a.mov(R_A_FRAG, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_A_FRAG), Src::Cbuf(0, P_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_B_FRAG, R_GA, 0, Ctrl::stall(1).with_wr(0)); // slot_id
    a.ldg_e(MemSize::B32, R_B_FRAG + 1, R_GA, 4, Ctrl::stall(5).with_wr(0)); // g_cnt (1..8)

    // a_row = tid >> 2 (0..15); t = ((a_row >> 1) & 6) | (a_row & 1) (0..7); plane = (a_row >> 1) & 1 (0..1)
    a.shf_r_u32(R_STS_A, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row
    a.lop3(R_STS_B, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_r_u32(R_A_FRAG, RZ, Src::Imm(1), R_STS_A, Ctrl::stall(6)); // a_row >> 1
    a.lop3(R_A_FRAG + 1, R_A_FRAG, Src::Imm(6), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 2, R_STS_A, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 3, R_A_FRAG, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // plane ∈ {0, 1}
    a.lop3(R_A_FRAG, R_A_FRAG + 1, Src::Reg(R_A_FRAG + 2), RZ, 0xFC, Ctrl::stall(6)); // t ∈ 0..7

    a.isetp(4, IntCmp::Lt, false, R_A_FRAG, Src::Reg(R_B_FRAG + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0)); // P4: t < g_cnt
    // Load tok_idx[t] from [desc + 8 + t*4] -> R_S_U8 (SB1)
    a.shf_l(R_A_FRAG + 1, R_A_FRAG, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW1, R_GA, R_A_FRAG + 1, 1);
    a.mov(R_S_U8, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_S_U8, R_GW1, 8, Ctrl::stall(5).with_wr(1));
    });

    a.mov(R_A_FRAG + 1, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_A_FRAG + 1, Ctrl::stall(1)); // K / 64
    a.mov(R_CREM, Src::Cbuf(0, P_CHUNKT), Ctrl::stall(6));

    // Global A pointer = X_planes + (tok_idx * 2 + plane) * (K * 2) + (tid&3)*16
    a.shf_l(R_A_FRAG + 2, R_A_FRAG + 1, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.lea(R_S_U8, R_S_U8, Src::Reg(R_A_FRAG + 3), 1, None, Ctrl::stall(6).with_wait(1 << 1)); // tok*2 + plane
    a.imad_wide(R_GA, R_S_U8, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, P_XP), false, Ctrl::stall(6));
    a.shf_l(R_STS_B, R_STS_B, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B, 1);

    // STS_A = a_row*64 + ((tid&3)*16 ^ swiz(a_row))
    emit_swiz(&mut a, R_A_FRAG, R_STS_A, R_A_FRAG + 2);
    a.lop3(R_A_FRAG, R_STS_B, Src::Reg(R_A_FRAG), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_A_FRAG), 6, None, Ctrl::stall(6));

    // Expert W1, S1, W3, S3 base pointers (slot_id in R_B_FRAG)
    a.mov(R_A_FRAG, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(1));
    a.mov(R_A_FRAG + 2, Src::Cbuf(0, P_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_GW1, R_B_FRAG, Src::Reg(R_A_FRAG), Src::Cbuf(0, P_W1), false, Ctrl::stall(1));
    a.imad_wide(R_GW3, R_B_FRAG, Src::Reg(R_A_FRAG), Src::Cbuf(0, P_W3), false, Ctrl::stall(1));
    a.imad_wide(R_GS1, R_B_FRAG, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, P_S1), false, Ctrl::stall(1));
    a.imad_wide(R_GS3, R_B_FRAG, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, P_S3), false, Ctrl::stall(6));

    // b_row = tid >> 1 (0..31), b_k32 = tid & 1 (0..1)
    a.shf_r_u32(R_B_FRAG, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_B_FRAG + 1, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_A_FRAG, R_T1, Src::Reg(R_B_FRAG), 5, None, Ctrl::stall(6)); // bx*32 + b_row

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(1), R_A_FRAG + 1, Ctrl::stall(6)); // K/2
    a.imad(R_LDS_A, R_A_FRAG, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_LDS_A, R_B_FRAG + 1, Src::Reg(R_LDS_A), 4, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW1, R_GW1, R_LDS_A, 1);
    emit_add_u64_reg(&mut a, R_GW3, R_GW3, R_LDS_A, 1);

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(5), R_A_FRAG + 1, Ctrl::stall(6)); // K/32
    a.imad(R_LDS_A, R_A_FRAG, Src::Reg(R_LDS_A), Src::Reg(R_B_FRAG + 1), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS1, R_GS1, R_LDS_A, 1);
    emit_add_u64_reg(&mut a, R_GS3, R_GS3, R_LDS_A, 1);

    // STS_B = BASE_B + b_k32 * 2048 + b_row * 64 + swiz(b_row)
    emit_swiz(&mut a, R_A_FRAG, R_B_FRAG, R_STS_B);
    a.lea(R_STS_B, R_B_FRAG, Src::Reg(R_A_FRAG), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B, R_B_FRAG + 1, Src::Reg(R_STS_B), 11, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases (`lane = tid & 31`, `wn = tid >> 5`)
    a.lop3(R_B_FRAG, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_B_FRAG + 1, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wn

    a.lop3(R_A_FRAG, R_B_FRAG, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 1, R_B_FRAG, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_B_FRAG, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(2), R_A_FRAG + 1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_A_FRAG, R_A_FRAG, Src::Reg(R_A_FRAG + 1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_A_FRAG + 1, R_A_FRAG, R_LDS_A);
    a.lea(R_LDS_A, R_A_FRAG, Src::Reg(R_A_FRAG + 1), 6, None, Ctrl::stall(6));

    a.lop3(R_A_FRAG, R_B_FRAG, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 1, R_B_FRAG, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_B_FRAG, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(2), R_A_FRAG + 1, Ctrl::stall(6));
    a.lop3(R_A_FRAG, R_A_FRAG, Src::Reg(R_A_FRAG + 1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_A_FRAG, R_B_FRAG + 1, Src::Reg(R_A_FRAG), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_A_FRAG + 1, R_A_FRAG, R_LDS_B);
    a.lea(R_LDS_B, R_A_FRAG, Src::Reg(R_A_FRAG + 1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Helper: unpack 32 MXFP4 weights in R_LDG_B[0..4] + R_S_U8 into exact integers [-24, +24] (0 if rare!) -> 4× STS.128!
    // Uses dead `R_A_FRAG[0..4]` as `[T0..T3]` and `R_T0..R_T2` as scale/addr scratch!
    let emit_unpack_4_exact_sts_b = |a: &mut Sm70Asm| {
        // Dense check: `(s & 0xFE) == 0x78` (P2 = dense {120,121}); `(s & 1) != 0` (P3 = ×2 for 121!)
        a.lop3(R_T0, R_S_U8, Src::Imm(0xFE), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_S_U8, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(2, IntCmp::Eq, false, R_T0, Src::Imm(0x78), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Ne, false, R_T1, Src::Reg(RZ), Pred::p(2), PredOp::And, Ctrl::stall(13)); // P3 = (s == 121)
        a.mov(R_T2, Src::Imm(0x7800_7800), Ctrl::stall(6)); // 32768.0 in FP16x2 -> exact 2*E2M1 ∈ [-12, +12]!
        a.sel(R_T1, R_T2, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6)); // R_T1 = 32768.0 (dense) or 0.0 (rare!)

        for c in 0u8..4u8 {
            if c > 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 4));
            }
            emit_unpack_mxfp4_u32_raw_f16x2(
                a,
                R_LDG_B + c,
                [R_A_FRAG, R_A_FRAG + 1, R_A_FRAG + 2, R_A_FRAG + 3],
                [R_WF, R_WF + 1, R_WF + 2, R_WF + 3],
                R_C_EM,
                R_C_SG,
            );
            // Scale by 32768.0 (or 0.0 if rare) -> exact integer [-12, +12], then ×2 if s == 121 -> [-24, +24]!
            a.hmul2(R_A_FRAG, R_A_FRAG, R_T1, Ctrl::stall(1).reuse_b());
            a.hmul2(R_A_FRAG + 1, R_A_FRAG + 1, R_T1, Ctrl::stall(1).reuse_b());
            a.hmul2(R_A_FRAG + 2, R_A_FRAG + 2, R_T1, Ctrl::stall(1).reuse_b());
            a.hmul2(R_A_FRAG + 3, R_A_FRAG + 3, R_T1, Ctrl::stall(6));
            a.guarded(Pred::p(3), |a| {
                a.hadd2(R_A_FRAG, R_A_FRAG, R_A_FRAG, Ctrl::stall(1));
                a.hadd2(R_A_FRAG + 1, R_A_FRAG + 1, R_A_FRAG + 1, Ctrl::stall(1));
                a.hadd2(R_A_FRAG + 2, R_A_FRAG + 2, R_A_FRAG + 2, Ctrl::stall(1));
                a.hadd2(R_A_FRAG + 3, R_A_FRAG + 3, R_A_FRAG + 3, Ctrl::stall(6));
            });
            a.prmt(R_WF, R_A_FRAG, Src::Imm(0x5410), R_A_FRAG + 1, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_WF + 1, R_A_FRAG + 2, Src::Imm(0x5410), R_A_FRAG + 3, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_WF + 2, R_A_FRAG, Src::Imm(0x7632), R_A_FRAG + 1, Ctrl::stall(1));
            a.prmt(R_WF + 3, R_A_FRAG + 2, Src::Imm(0x7632), R_A_FRAG + 3, Ctrl::stall(6));
            let addr_r = if c == 0 {
                R_STS_B
            } else {
                a.lop3(R_T0, R_STS_B, Src::Imm((c as u32) * 16), RZ, 0x3C, Ctrl::stall(6));
                R_T0
            };
            a.sts(MemSize::B128, addr_r, R_WF, 0, Ctrl::stall(5).with_rd(4));
        }
    };

    // Helper: execute 2× K=32 exact integer HMMA blocks directly into `acc_base` (0 for W1, 16 for W3) — ZERO FFMA!
    let emit_hmma_k64_exact = |a: &mut Sm70Asm, acc_base: u8| {
        for k32 in 0u8..2u8 {
            let a_off = (k32 as i32) * 1024;
            let b_off = (k32 as i32) * 2048;
            for k8 in 0u8..4u8 {
                let xor_b = (k8 as u32) * 16;
                let wait_prev = if k8 > 0 || k32 > 0 { 1 << 4 } else { 0 };
                let (ba, bb) = if xor_b == 0 {
                    (R_LDS_A, R_LDS_B)
                } else {
                    a.lop3(R_T0, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
                    a.lop3(R_T1, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
                    (R_T0, R_T1)
                };
                a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
                a.lds(MemSize::B128, R_B_FRAG, bb, b_off, Ctrl::stall(5).with_wr(5));

                for k4 in 0u8..2u8 {
                    let ar = R_A_FRAG + k4 * 2;
                    let br = R_B_FRAG + k4 * 2;
                    let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
                    for step in 0u8..4u8 {
                        let d = acc_base + step * 2;
                        let is_last = k4 == 1 && step == 3;
                        let reuse = if step < 3 { 0b11 } else { 0 };
                        let mut c = Ctrl::stall(if is_last { 12 } else { 4 }).with_reuse(reuse);
                        if step == 0 && wait_first != 0 {
                            c = c.with_wait(wait_first);
                        }
                        if is_last {
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                    }
                }
            }
        }
    };

    // --- Prologue: Load first K=64 tile (A0/A1 + W1 + S1) ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW1, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS1, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW1, 32, 1);
    emit_add_u64_imm(&mut a, R_GS1, 2, 1);
    emit_unpack_4_exact_sts_b(&mut a);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 loop ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_CREM, R_CREM, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    // P6 = drain this tile (`R_CREM == 0 || R_KTILES == 0`)!
    a.isetp(6, IntCmp::Eq, false, R_CREM, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_KTILES, Src::Reg(RZ), Pred::p(6), PredOp::Or, Ctrl::stall(13));

    // Prefetch W3 + S3 while running W1 exact HMMA!
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW3, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS3, 0, Ctrl::stall(1).with_wr(2));
    emit_hmma_k64_exact(&mut a, 0); // W1 -> H_g (R0..R7)
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Drain W1 `H_g -> I_g` on chunk boundary (`P6`)!
    let lbl_skip_dg = a.label();
    a.bra(Pred::not_p(6), lbl_skip_dg, Ctrl::stall(5));
    for r in 0u8..8u8 {
        a.f2i_s32_f32_trunc(R_T0, Src::Reg(r), Ctrl::stall(5).with_wr(5));
        a.iadd3(8 + r, 8 + r, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 5));
    }
    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.bind(lbl_skip_dg);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2)));
    emit_add_u64_imm(&mut a, R_GW3, 32, 1);
    emit_add_u64_imm(&mut a, R_GS3, 2, 1);
    emit_unpack_4_exact_sts_b(&mut a);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Prefetch NEXT A + W1 + S1 while running W3 exact HMMA!
    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS1, 0, Ctrl::stall(1).with_wr(2));
    });

    emit_hmma_k64_exact(&mut a, 16); // W3 -> H_u (R16..R23)
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Drain W3 `H_u -> I_u` on chunk boundary (`P6`) and reload `R_CREM`!
    let lbl_skip_du = a.label();
    a.bra(Pred::not_p(6), lbl_skip_du, Ctrl::stall(5));
    for r in 0u8..8u8 {
        a.f2i_s32_f32_trunc(R_T0, Src::Reg(16 + r), Ctrl::stall(5).with_wr(5));
        a.iadd3(24 + r, 24 + r, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 5));
    }
    for r in (16u8..24u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_CREM, Src::Cbuf(0, P_CHUNKT), Ctrl::stall(6));
    a.bind(lbl_skip_du);

    // Uniform exit on final tile (`!P0`) — avoids nested `guarded` around `emit_unpack_4_exact_sts_b`!
    let lbl_kloop_end = a.label();
    a.bra(Pred::not_p(0), lbl_kloop_end, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW1, 32, 1);
    emit_add_u64_imm(&mut a, R_GS1, 2, 1);
    emit_unpack_4_exact_sts_b(&mut a);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));
    a.bind(lbl_kloop_end);

    // --- Epilogue: Combine `(I_hi << 12) + I_lo -> i64` and `STG.E.128` to G_i64 & U_i64! ---
    // Live: I_g in R8..R15, I_u in R24..R31! Everything else is FREE!
    const E_TID: u8 = 0;
    const E_BX: u8 = 1;
    const E_BY: u8 = 2;
    const E_LANE: u8 = 3;
    const E_WN: u8 = 4;
    const E_TOK: u8 = 5;
    const E_COL0: u8 = 6;
    const E_GCNT: u8 = 7;
    const E_DPTR: u8 = 16; // 16..17
    const E_PG: u8 = 18; // 18..19 (G_i64 ptr)
    const E_PU: u8 = 20; // 20..21 (U_i64 ptr)
    const E_DST: u8 = 22;
    const E_EIGHT: u8 = 23;
    const E_ST4: u8 = 32; // 32..35 (4-aligned for STG.E.128: two i64s!)
    const E_T0: u8 = 36;
    const E_T1: u8 = 37;
    const E_T2: u8 = 38;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(E_EIGHT, Src::Imm(8), Ctrl::stall(1));

    a.mov(E_T0, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T0), Src::Cbuf(0, P_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    // row0 = ((lane & 4) << 1) | ((lane & 16) >> 2) | (lane & 1) -> t = ((row0 >> 1) & 6) | (row0 & 1)!
    // Check directly: `t = (lane & 1) | ((lane & 16) >> 3) | (lane & 4)`!
    // Verify for all 4 quad pairs:
    //   row0 = 0,1 -> t = 0,1; row0 = 4,5 -> t = 2,3; row0 = 8,9 -> t = 4,5; row0 = 12,13 -> t = 6,7!
    a.lop3(E_T0, E_LANE, Src::Imm(5), RZ, 0xC0, Ctrl::stall(1)); // (lane & 4) | (lane & 1)
    a.lop3(E_T1, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T1, RZ, Src::Imm(3), E_T1, Ctrl::stall(6)); // (lane & 16) >> 3 = bit 1!
    a.lop3(E_TOK, E_T0, Src::Reg(E_T1), RZ, 0xFC, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_TOK, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_done = a.label();
    a.bra(Pred::not_p(5), lbl_done, Ctrl::stall(5));

    a.shf_l(E_T0, E_TOK, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PG, E_DPTR, E_T0, 1);
    a.ldg_e(MemSize::B32, E_DST, E_PG, 72, Ctrl::stall(5).with_wr(0));
    a.imad(E_T0, E_DST, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(E_PG, E_T0, Src::Reg(E_EIGHT), Src::Cbuf(0, P_GOUT), false, Ctrl::stall(1));
    a.imad_wide(E_PU, E_T0, Src::Reg(E_EIGHT), Src::Cbuf(0, P_UOUT), false, Ctrl::stall(6));

    // Combine exact `(hi << 12) + lo -> i64` for pairs `(0,1)` at +0 and `(4,5)` at +32 for BOTH G and U!
    let emit_combine_pair_stg128 = |a: &mut Sm70Asm, ptr: u8, h0: u8, l0: u8, h1: u8, l1: u8, off: i32| {
        // Element 0 -> E_ST4[0..1]
        a.shf_l(E_T0, h0, Src::Imm(12), RZ, Ctrl::stall(1));
        a.shf_r_s32(E_T1, RZ, Src::Imm(20), h0, Ctrl::stall(1));
        a.shf_r_s32(E_T2, RZ, Src::Imm(31), l0, Ctrl::stall(6));
        a.iadd3(E_ST4, E_T0, Src::Reg(l0), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(E_ST4 + 1, E_T1, Src::Reg(E_T2), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
        // Element 1 -> E_ST4[2..3]
        a.shf_l(E_T0, h1, Src::Imm(12), RZ, Ctrl::stall(1));
        a.shf_r_s32(E_T1, RZ, Src::Imm(20), h1, Ctrl::stall(1));
        a.shf_r_s32(E_T2, RZ, Src::Imm(31), l1, Ctrl::stall(6));
        a.iadd3(E_ST4 + 2, E_T0, Src::Reg(l1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(E_ST4 + 3, E_T1, Src::Reg(E_T2), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
        a.stg_e(MemSize::B128, ptr, E_ST4, off, Ctrl::stall(5).with_rd(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
    };

    emit_combine_pair_stg128(&mut a, E_PG, 8, 10, 9, 11, 0);
    emit_combine_pair_stg128(&mut a, E_PG, 12, 14, 13, 15, 32);
    emit_combine_pair_stg128(&mut a, E_PU, 24, 26, 25, 27, 0);
    emit_combine_pair_stg128(&mut a, E_PU, 28, 30, 29, 31, 32);

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_exact_hmma_8x32x64_swiglu_sm70".to_string(),
        code: a.finish(),
        regs: 80,
        barriers: 1,
        smem_bytes: 6_144,
        block_x: 64,
    }
}

/// Exact `HMMA.884` Bit-Plane `W2` (Down) Grouped Indirect MoE (`g ∈ 1..=8`, `P = 2`, 64 regs, double-buffered 12,288 B SMEM!).
///
/// - `block = 64` (`2` warps), `grid = (N / 32, n_groups, 1)`, `smem = 12,288 B`, `regs = 64`
/// - Param buffer (`c[0][0x160..0x1A0]`, 64 bytes):
///     `0x160`: H_planes (`[slots, 2, K]` FP16)
///     `0x168`: W2_base, `0x170`: S2_base
///     `0x178`: D_i64_out (`[slots, N]` i64)
///     `0x180`: desc_ptr (`[n_groups]` × 256 B: `slot_id, g_cnt<=8, dst[0..8]@72`)
///     `0x188`: N (u32), `0x18C`: K (u32), `0x190`: w_stride (u32), `0x194`: s_stride (u32), `0x198`: chunk_tiles (u32 = 4)
pub fn emit_mxfp4_exact_hmma_8x32x64_down_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_HP: u16 = 0x160;
    const P_W2: u16 = 0x168;
    const P_S2: u16 = 0x170;
    const P_DOUT: u16 = 0x178;
    const P_DESC: u16 = 0x180;
    const P_N: u16 = 0x188;
    const P_K: u16 = 0x18C;
    const P_WSTRIDE: u16 = 0x190;
    const P_SSTRIDE: u16 = 0x194;
    const P_CHUNKT: u16 = 0x198;

    // 64-reg map (R0..R61 + 2 PC = 64 regs -> 16 CTAs/SM = 32 warps/SM!!):
    //   H_acc: R0..R7, I_acc: R8..R15
    //   A_frag: R16..R19 (reused as unpack [T0..T3]), B_frag: R20..R23
    //   LDG_A0: R24..R27, LDG_A1: R28..R31, LDG_B: R32..R35, WF: R36..R39
    //   GA: 40..41, GW: 42..43, GS: 44..45
    const R_A_FRAG: u8 = 16;
    const R_B_FRAG: u8 = 20;
    const R_LDG_A0: u8 = 24;
    const R_LDG_A1: u8 = 28;
    const R_LDG_B: u8 = 32;
    const R_WF: u8 = 36;
    const R_GA: u8 = 40;
    const R_GW: u8 = 42;
    const R_GS: u8 = 44;
    const R_S_U8: u8 = 46;
    const R_KTILES: u8 = 47;
    const R_CREM: u8 = 48;
    const R_STS_A: u8 = 49;
    const R_STS_B: u8 = 50;
    const R_LDS_A: u8 = 51;
    const R_LDS_B: u8 = 52;
    const R_C_EM: u8 = 53;
    const R_C_SG: u8 = 54;
    const R_T0: u8 = 55;
    const R_T1: u8 = 56;
    const R_T2: u8 = 57;

    // Double-buffered SMEM (`12,288 B`, power-of-two aligned!):
    //   B: 2 × 4096 B (`0..8192`), BASE_B = 0, STAGE_B = 4096
    //   A: 2 × 2048 B (`8192..12288`), BASE_A = 8192, STAGE_A = 2048
    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_A_FRAG, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_A_FRAG), Src::Cbuf(0, P_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_B_FRAG, R_GA, 0, Ctrl::stall(1).with_wr(0)); // slot_id
    a.ldg_e(MemSize::B32, R_B_FRAG + 1, R_GA, 4, Ctrl::stall(5).with_wr(0)); // g_cnt

    // a_row = tid >> 2; t = ((a_row >> 1) & 6) | (a_row & 1); plane = (a_row >> 1) & 1
    a.shf_r_u32(R_STS_A, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_STS_B, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG, RZ, Src::Imm(1), R_STS_A, Ctrl::stall(6));
    a.lop3(R_A_FRAG + 1, R_A_FRAG, Src::Imm(6), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 2, R_STS_A, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 3, R_A_FRAG, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // plane
    a.lop3(R_A_FRAG, R_A_FRAG + 1, Src::Reg(R_A_FRAG + 2), RZ, 0xFC, Ctrl::stall(6)); // t

    a.isetp(4, IntCmp::Lt, false, R_A_FRAG, Src::Reg(R_B_FRAG + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    // Load dst_slot[t] from [desc + 72 + t*4] -> R_S_U8 (SB1)
    a.shf_l(R_A_FRAG + 1, R_A_FRAG, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GA, R_A_FRAG + 1, 1);
    a.mov(R_S_U8, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_S_U8, R_GW, 72, Ctrl::stall(5).with_wr(1));
    });

    a.mov(R_A_FRAG + 1, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_A_FRAG + 1, Ctrl::stall(1));
    a.mov(R_CREM, Src::Cbuf(0, P_CHUNKT), Ctrl::stall(6));

    // GA = H_planes + (dst_slot[t] * 2 + plane) * (K * 2) + (tid&3)*16
    a.shf_l(R_A_FRAG + 2, R_A_FRAG + 1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lea(R_S_U8, R_S_U8, Src::Reg(R_A_FRAG + 3), 1, None, Ctrl::stall(6).with_wait(1 << 1));
    a.imad_wide(R_GA, R_S_U8, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, P_HP), false, Ctrl::stall(6));
    a.shf_l(R_STS_B, R_STS_B, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B, 1);

    emit_swiz(&mut a, R_A_FRAG, R_STS_A, R_A_FRAG + 2);
    a.lop3(R_A_FRAG, R_STS_B, Src::Reg(R_A_FRAG), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_A_FRAG), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // W2 & S2 base pointers
    a.mov(R_A_FRAG, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(1));
    a.mov(R_A_FRAG + 2, Src::Cbuf(0, P_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_GW, R_B_FRAG, Src::Reg(R_A_FRAG), Src::Cbuf(0, P_W2), false, Ctrl::stall(1));
    a.imad_wide(R_GS, R_B_FRAG, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, P_S2), false, Ctrl::stall(6));

    a.shf_r_u32(R_B_FRAG, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_B_FRAG + 1, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_A_FRAG, R_T1, Src::Reg(R_B_FRAG), 5, None, Ctrl::stall(6));

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(1), R_A_FRAG + 1, Ctrl::stall(6));
    a.imad(R_LDS_A, R_A_FRAG, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_LDS_A, R_B_FRAG + 1, Src::Reg(R_LDS_A), 4, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GW, R_LDS_A, 1);

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(5), R_A_FRAG + 1, Ctrl::stall(6));
    a.imad(R_LDS_A, R_A_FRAG, Src::Reg(R_LDS_A), Src::Reg(R_B_FRAG + 1), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_LDS_A, 1);

    emit_swiz(&mut a, R_A_FRAG, R_B_FRAG, R_STS_B);
    a.lea(R_STS_B, R_B_FRAG, Src::Reg(R_A_FRAG), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B, R_B_FRAG + 1, Src::Reg(R_STS_B), 11, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases
    a.lop3(R_B_FRAG, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_B_FRAG + 1, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));

    a.lop3(R_A_FRAG, R_B_FRAG, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 1, R_B_FRAG, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_B_FRAG, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(2), R_A_FRAG + 1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_A_FRAG, R_A_FRAG, Src::Reg(R_A_FRAG + 1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_A_FRAG + 1, R_A_FRAG, R_LDS_A);
    a.lea(R_LDS_A, R_A_FRAG, Src::Reg(R_A_FRAG + 1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_A_FRAG, R_B_FRAG, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 1, R_B_FRAG, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_B_FRAG, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(2), R_A_FRAG + 1, Ctrl::stall(6));
    a.lop3(R_A_FRAG, R_A_FRAG, Src::Reg(R_A_FRAG + 1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_A_FRAG, R_B_FRAG + 1, Src::Reg(R_A_FRAG), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_A_FRAG + 1, R_A_FRAG, R_LDS_B);
    a.lea(R_LDS_B, R_A_FRAG, Src::Reg(R_A_FRAG + 1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    let emit_unpack_4_exact_sts_b = |a: &mut Sm70Asm| {
        a.lop3(R_T0, R_S_U8, Src::Imm(0xFE), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_S_U8, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(2, IntCmp::Eq, false, R_T0, Src::Imm(0x78), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Ne, false, R_T1, Src::Reg(RZ), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.mov(R_T2, Src::Imm(0x7800_7800), Ctrl::stall(6));
        a.sel(R_T1, R_T2, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        for c in 0u8..4u8 {
            if c > 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 4));
            }
            emit_unpack_mxfp4_u32_raw_f16x2(
                a,
                R_LDG_B + c,
                [R_A_FRAG, R_A_FRAG + 1, R_A_FRAG + 2, R_A_FRAG + 3],
                [R_WF, R_WF + 1, R_WF + 2, R_WF + 3],
                R_C_EM,
                R_C_SG,
            );
            a.hmul2(R_A_FRAG, R_A_FRAG, R_T1, Ctrl::stall(1).reuse_b());
            a.hmul2(R_A_FRAG + 1, R_A_FRAG + 1, R_T1, Ctrl::stall(1).reuse_b());
            a.hmul2(R_A_FRAG + 2, R_A_FRAG + 2, R_T1, Ctrl::stall(1).reuse_b());
            a.hmul2(R_A_FRAG + 3, R_A_FRAG + 3, R_T1, Ctrl::stall(6));
            a.guarded(Pred::p(3), |a| {
                a.hadd2(R_A_FRAG, R_A_FRAG, R_A_FRAG, Ctrl::stall(1));
                a.hadd2(R_A_FRAG + 1, R_A_FRAG + 1, R_A_FRAG + 1, Ctrl::stall(1));
                a.hadd2(R_A_FRAG + 2, R_A_FRAG + 2, R_A_FRAG + 2, Ctrl::stall(1));
                a.hadd2(R_A_FRAG + 3, R_A_FRAG + 3, R_A_FRAG + 3, Ctrl::stall(6));
            });
            a.prmt(R_WF, R_A_FRAG, Src::Imm(0x5410), R_A_FRAG + 1, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_WF + 1, R_A_FRAG + 2, Src::Imm(0x5410), R_A_FRAG + 3, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_WF + 2, R_A_FRAG, Src::Imm(0x7632), R_A_FRAG + 1, Ctrl::stall(1));
            a.prmt(R_WF + 3, R_A_FRAG + 2, Src::Imm(0x7632), R_A_FRAG + 3, Ctrl::stall(6));
            let addr_r = if c == 0 {
                R_STS_B
            } else {
                a.lop3(R_T0, R_STS_B, Src::Imm((c as u32) * 16), RZ, 0x3C, Ctrl::stall(6));
                R_T0
            };
            a.sts(MemSize::B128, addr_r, R_WF, 0, Ctrl::stall(5).with_rd(4));
        }
    };

    // --- Prologue ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW, 32, 1);
    emit_add_u64_imm(&mut a, R_GS, 2, 1);
    emit_unpack_4_exact_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 double-buffered loop ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_CREM, R_CREM, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_CREM, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_KTILES, Src::Reg(RZ), Pred::p(6), PredOp::Or, Ctrl::stall(13));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k32 in 0u8..2u8 {
        let a_off = (k32 as i32) * 1024;
        let b_off = (k32 as i32) * 2048;
        for k8 in 0u8..4u8 {
            let xor_b = (k8 as u32) * 16;
            let wait_prev = if k8 > 0 || k32 > 0 { 1 << 4 } else { 0 };
            let (ba, bb) = if xor_b == 0 {
                (R_LDS_A, R_LDS_B)
            } else {
                a.lop3(R_T0, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
                a.lop3(R_T1, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
                (R_T0, R_T1)
            };
            a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
            a.lds(MemSize::B128, R_B_FRAG, bb, b_off, Ctrl::stall(5).with_wr(5));

            for k4 in 0u8..2u8 {
                let ar = R_A_FRAG + k4 * 2;
                let br = R_B_FRAG + k4 * 2;
                let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
                for step in 0u8..4u8 {
                    let d = step * 2;
                    let is_last = k4 == 1 && step == 3;
                    let reuse = if step < 3 { 0b11 } else { 0 };
                    let mut c = Ctrl::stall(if is_last { 12 } else { 4 }).with_reuse(reuse);
                    if step == 0 && wait_first != 0 {
                        c = c.with_wait(wait_first);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                }
            }
        }
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Drain `H_acc -> I_acc` on chunk boundary (`P6`)!
    let lbl_skip_d = a.label();
    a.bra(Pred::not_p(6), lbl_skip_d, Ctrl::stall(5));
    for r in 0u8..8u8 {
        a.f2i_s32_f32_trunc(R_T0, Src::Reg(r), Ctrl::stall(5).with_wr(5));
        a.iadd3(8 + r, 8 + r, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 5));
    }
    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_CREM, Src::Cbuf(0, P_CHUNKT), Ctrl::stall(6));
    a.bind(lbl_skip_d);

    // Uniform exit on final tile (`!P0`) — avoids nested `guarded` around `emit_unpack_4_exact_sts_b`!
    let lbl_kloop_end = a.label();
    a.bra(Pred::not_p(0), lbl_kloop_end, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW, 32, 1);
    emit_add_u64_imm(&mut a, R_GS, 2, 1);
    emit_unpack_4_exact_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));
    a.bind(lbl_kloop_end);

    // --- Epilogue: Combine `(I_hi << 12) + I_lo -> i64` and `STG.E.128` to D_i64! ---
    const E_TID: u8 = 0;
    const E_BX: u8 = 1;
    const E_BY: u8 = 2;
    const E_LANE: u8 = 3;
    const E_WN: u8 = 4;
    const E_TOK: u8 = 5;
    const E_COL0: u8 = 6;
    const E_GCNT: u8 = 7;
    const E_DPTR: u8 = 16; // 16..17
    const E_PD: u8 = 18; // 18..19
    const E_DST: u8 = 20;
    const E_EIGHT: u8 = 21;
    const E_ST4: u8 = 24; // 24..27 (4-aligned)
    const E_T0: u8 = 28;
    const E_T1: u8 = 29;
    const E_T2: u8 = 30;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(E_EIGHT, Src::Imm(8), Ctrl::stall(1));

    a.mov(E_T0, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T0), Src::Cbuf(0, P_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.lop3(E_T0, E_LANE, Src::Imm(5), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T1, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T1, RZ, Src::Imm(3), E_T1, Ctrl::stall(6));
    a.lop3(E_TOK, E_T0, Src::Reg(E_T1), RZ, 0xFC, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_TOK, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_done = a.label();
    a.bra(Pred::not_p(5), lbl_done, Ctrl::stall(5));

    a.shf_l(E_T0, E_TOK, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PD, E_DPTR, E_T0, 1);
    a.ldg_e(MemSize::B32, E_DST, E_PD, 72, Ctrl::stall(5).with_wr(0));
    a.imad(E_T0, E_DST, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(E_PD, E_T0, Src::Reg(E_EIGHT), Src::Cbuf(0, P_DOUT), false, Ctrl::stall(6));

    let emit_combine_pair_stg128 = |a: &mut Sm70Asm, h0: u8, l0: u8, h1: u8, l1: u8, off: i32| {
        a.shf_l(E_T0, h0, Src::Imm(12), RZ, Ctrl::stall(1));
        a.shf_r_s32(E_T1, RZ, Src::Imm(20), h0, Ctrl::stall(1));
        a.shf_r_s32(E_T2, RZ, Src::Imm(31), l0, Ctrl::stall(6));
        a.iadd3(E_ST4, E_T0, Src::Reg(l0), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(E_ST4 + 1, E_T1, Src::Reg(E_T2), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));

        a.shf_l(E_T0, h1, Src::Imm(12), RZ, Ctrl::stall(1));
        a.shf_r_s32(E_T1, RZ, Src::Imm(20), h1, Ctrl::stall(1));
        a.shf_r_s32(E_T2, RZ, Src::Imm(31), l1, Ctrl::stall(6));
        a.iadd3(E_ST4 + 2, E_T0, Src::Reg(l1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(E_ST4 + 3, E_T1, Src::Reg(E_T2), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
        a.stg_e(MemSize::B128, E_PD, E_ST4, off, Ctrl::stall(5).with_rd(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
    };

    emit_combine_pair_stg128(&mut a, 8, 10, 9, 11, 0);
    emit_combine_pair_stg128(&mut a, 12, 14, 13, 15, 32);

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_exact_hmma_8x32x64_down_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 12_288,
        block_x: 64,
    }
}

// ============================================================================
// 4. Exact MoE Epilogue (Rare `e8m0` + Sparse `x` + 256 KiB BF16 `SiLU` LUT!)
// ============================================================================

/// Warp-wide bitwise OR across all 32 lanes via 5-step `SHFL.BFLY` (requires 100% converged warp!).
#[inline]
fn emit_warp_or_u32(a: &mut Sm70Asm, val: u8, t0: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(t0, val, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
        a.lop3(val, val, Src::Reg(t0), RZ, 0xFC, Ctrl::stall(12).with_wait((1 << 0) | (1 << 2)));
    }
}

/// Warp-wide exact 64-bit signed integer sum across all 32 lanes via 5-step `SHFL.BFLY` (100% converged warp!).
#[inline]
fn emit_warp_sum_i64(a: &mut Sm70Asm, lo: u8, hi: u8, t0: u8, t1: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(t0, lo, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
        a.shfl_bfly(t1, hi, delta, Ctrl::stall(5).with_wr(1).with_rd(3));
        a.iadd3(lo, lo, Src::Reg(t0), Src::Reg(RZ), Some(1), Ctrl::stall(6).with_wait(0b1111));
        a.iadd3_x(hi, hi, Src::Reg(t1), Src::Reg(RZ), Pred::p(1), Ctrl::stall(12));
    }
}

/// Helper inside `emit_exact_moe_epilogue_sm70` (`1 warp = 1 row`, 100% warp-uniform control flow — ZERO ITS divergence!):
/// Finishes ONE dot product (`dense_i64` + sparse `x` + rare `e8m0`) -> identical `dst_f32` in all 32 lanes!
/// Uses `0` bytes SMEM, `0` barriers; broadcasts rare/tiny elements purely in registers via `SHFL.BFLY` OR!
#[allow(clippy::too_many_arguments)]
fn emit_exact_finish_dot_in_epilogue(
    a: &mut Sm70Asm,
    dst_f32: u8,
    is_bf16_x: bool,
    acc_base: u8, // R0..R9 (10 regs)
    dense_lo: u8,
    dense_hi: u8,
    w_ptr: u8, // 2-aligned (preserved)
    s_ptr: u8, // 2-aligned (preserved)
    x_ptr: u8, // 2-aligned (preserved)
    sp_ptr: u8, // 2-aligned (preserved)
    sp_cnt: u8,
    q_exp: u8,
    k_reg: u8,
    lane: u8, // tid & 31 (preserved)
    // Scratch registers (all disjoint from above, `ptmp` 2-aligned, `sp_pair` 2-aligned):
    ptmp: u8, // 2 regs
    sp_pair: u8, // 2 regs
    sc: [u8; 10], // 10 scratch regs
    ex: [u8; 7], // [acc64_lo, acc64_hi, sp_min_e/chunk_mask, my_rare_mask, tiny_mask, sp_base/e_w, chunk]
) {
    // 1. Coalesced warp scan of `S[row, 0..K/32]` (32 lanes load 32 adjacent scale bytes/iter -> 3-5 iters total!).
    //    Records per-lane rare bitmask in `ex[3]` (`my_rare_mask`) so Step (C) never re-scans `S`!
    a.shf_r_u32(sc[8], RZ, Src::Imm(5), k_reg, Ctrl::stall(6)); // n_blks = K / 32 (160 or 72)
    a.iadd3(sc[9], sc[8], Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(sc[9], RZ, Src::Imm(5), sc[9], Ctrl::stall(1)); // n_chunks = (n_blks + 31) / 32 (5 or 3)
    a.mov(ex[3], Src::Reg(RZ), Ctrl::stall(1)); // my_rare_mask = 0
    a.mov(ex[6], Src::Reg(RZ), Ctrl::stall(6)); // chunk = 0

    let lbl_scan = a.label();
    a.bind(lbl_scan);
    a.lea(sc[0], ex[6], Src::Reg(lane), 5, None, Ctrl::stall(6)); // blk = chunk * 32 + lane
    a.isetp(0, IntCmp::Lt, false, sc[0], Src::Reg(sc[8]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(sc[1], sc[0], Src::Reg(RZ), Pred::p(0), Ctrl::stall(6)); // clamp OOB lanes to 0
    emit_add_u64_reg(a, ptmp, s_ptr, sc[1], 1);
    a.ldg_e_const(MemSize::B8, sc[2], ptmp, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(sc[2], sc[2], Src::Imm(0xFE), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Ne, false, sc[2], Src::Imm(0x78), Pred::p(0), PredOp::And, Ctrl::stall(13)); // P0 = in-bounds & rare
    a.mov(sc[3], Src::Imm(1), Ctrl::stall(6));
    a.shf_l(sc[3], sc[3], Src::Reg(ex[6]), RZ, Ctrl::stall(6)); // 1 << chunk
    a.lop3(sc[4], ex[3], Src::Reg(sc[3]), RZ, 0xFC, Ctrl::stall(6));
    a.sel(ex[3], sc[4], Src::Reg(ex[3]), Pred::p(0), Ctrl::stall(1));
    a.iadd3(ex[6], ex[6], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, ex[6], Src::Reg(sc[9]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_scan, Ctrl::stall(5)); // 100% warp-uniform!

    // Warp-OR `my_rare_mask` -> `sc[0]` (`any_rare`, identical in all 32 lanes!)
    a.mov(sc[0], Src::Reg(ex[3]), Ctrl::stall(6));
    emit_warp_or_u32(a, sc[0], sc[1]);

    // Check ultra-fast path: `any_rare == 0 && sp_cnt == 0` (100% warp-uniform!)
    a.lop3(sc[2], sc[0], Src::Reg(sp_cnt), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(4, IntCmp::Eq, false, sc[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_slow = a.label();
    let lbl_end = a.label();
    a.bra(Pred::not_p(4), lbl_slow, Ctrl::stall(5));

    // --- ULTRA-FAST PATH (`>85%` of rows!): exact `dense_i64 * 2^(q_exp - 8) -> f32` RNE (all 32 lanes identical!) ---
    a.iadd3(sc[9], q_exp, Src::Imm((-8i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_i64_pow2_to_f32_rne(
        a,
        dst_f32,
        dense_lo,
        dense_hi,
        sc[9],
        [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]],
    );
    a.bra(Pred::TRUE, lbl_end, Ctrl::stall(5));

    // --- EXACT FULL 320-BIT PATH (rare `e8m0` blocks and/or sparse `x` elements!) ---
    a.bind(lbl_slow);
    // Save `has_rare = (sc[0] != 0)` into `P6` (preserved across Step A & B!)
    a.isetp(6, IntCmp::Ne, false, sc[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    for r in (acc_base..acc_base + 10).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // (A) Add `dense_i64 * 2^(q_exp - 8)` into `acc[0..10]` (100% warp-uniform!)
    a.iadd3(sc[9], q_exp, Src::Imm((-8i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(
        a,
        acc_base,
        dense_lo,
        dense_hi,
        sc[9],
        [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]],
    );

    // (B) 32-lane parallel sparse `x` loop (ONLY dense `{120, 121}` weight blocks; ZERO lane-divergent branches!)
    a.isetp(0, IntCmp::Eq, false, sp_cnt, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_sp = a.label();
    a.bra(Pred::p(0), lbl_after_sp, Ctrl::stall(5)); // 100% warp-uniform!

    a.mov(ex[0], Src::Reg(RZ), Ctrl::stall(1)); // lane sp_lo
    a.mov(ex[1], Src::Reg(RZ), Ctrl::stall(1)); // lane sp_hi
    a.iadd3(ex[2], q_exp, Src::Imm((-31i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1)); // sp_min_e (31-bit exact window!)
    a.mov(ex[5], Src::Reg(RZ), Ctrl::stall(6)); // sp_base = 0, 32, 64, ...

    let lbl_sp = a.label();
    a.bind(lbl_sp);
    a.iadd3(sc[0], ex[5], Src::Reg(lane), Src::Reg(RZ), None, Ctrl::stall(6)); // idx = sp_base + lane
    a.isetp(5, IntCmp::Lt, false, sc[0], Src::Reg(sp_cnt), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P5 = active
    a.sel(sc[0], sc[0], Src::Reg(RZ), Pred::p(5), Ctrl::stall(6)); // clamp OOB lanes to 0
    a.shf_l(sc[0], sc[0], Src::Imm(3), RZ, Ctrl::stall(6));
    emit_add_u64_reg(a, ptmp, sp_ptr, sc[0], 1);
    a.ldg_e(MemSize::B64, sp_pair, ptmp, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(sc[6], sp_pair, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0)); // kk
    a.shf_r_s32(sc[7], RZ, Src::Imm(16), sp_pair, Ctrl::stall(1)); // mant_s32
    a.shf_l(sc[9], sp_pair + 1, Src::Imm(16), RZ, Ctrl::stall(6));
    a.shf_r_s32(sc[9], RZ, Src::Imm(16), sc[9], Ctrl::stall(1)); // exp_s32

    // Check `s = S[row, kk >> 5]` is dense (`(s & 0xFE) == 0x78`) — predicated into `P5`!
    a.shf_r_u32(sc[0], RZ, Src::Imm(5), sc[6], Ctrl::stall(6));
    emit_add_u64_reg(a, ptmp, s_ptr, sc[0], 1);
    a.ldg_e_const(MemSize::B8, sc[0], ptmp, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(sc[1], sc[0], Src::Imm(0xFE), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(5, IntCmp::Eq, false, sc[1], Src::Imm(0x78), Pred::p(5), PredOp::And, Ctrl::stall(13));

    // Load `W[row, kk >> 1]`, decode `w_i ∈ [-24, +24]`
    a.lop3(sc[5], sc[0], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // sh = s & 1
    a.shf_r_u32(sc[0], RZ, Src::Imm(1), sc[6], Ctrl::stall(6));
    emit_add_u64_reg(a, ptmp, w_ptr, sc[0], 1);
    a.ldg_e_const(MemSize::B8, sc[0], ptmp, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(sc[1], sc[6], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.shf_l(sc[1], sc[1], Src::Imm(2), RZ, Ctrl::stall(6));
    a.shf_r_u32(sc[0], RZ, Src::Reg(sc[1]), sc[0], Ctrl::stall(6));
    a.lop3(sc[0], sc[0], Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(6));
    emit_decode_e2m1_x2_s32(a, sc[1], sc[0], sc[2], sc[3], 0);
    a.shf_l(sc[1], sc[1], Src::Reg(sc[5]), RZ, Ctrl::stall(6)); // w_i ∈ [-24, +24]
    a.imad(sc[6], sc[1], Src::Reg(sc[7]), Src::Reg(RZ), true, Ctrl::stall(6)); // prod (|prod| <= 49,128)
    a.shf_r_s32(sc[7], RZ, Src::Imm(31), sc[6], Ctrl::stall(1)); // prod_hi

    // Partition active dense sparse elems into batchable (`P4: unsigned d_sh < 31`) vs ultra-tiny (`P3: d_sh >= 31`)!
    emit_neg_s32(a, sc[0], ex[2]);
    a.iadd3(sc[0], sc[9], Src::Reg(sc[0]), Src::Reg(RZ), None, Ctrl::stall(6)); // d_sh
    a.isetp(4, IntCmp::Lt, false, sc[0], Src::Imm(31), Pred::p(5), PredOp::And, Ctrl::stall(13));
    a.isetp(3, IntCmp::Ge, false, sc[0], Src::Imm(31), Pred::p(5), PredOp::And, Ctrl::stall(13));
    // Also skip ultra-tiny if `prod == 0`!
    a.isetp(3, IntCmp::Ne, false, sc[6], Src::Reg(RZ), Pred::p(3), PredOp::And, Ctrl::stall(13));

    // Save lane's ultra-tiny `(prod, exp_s32 - 8)` in `sp_pair[0..1]` BEFORE shifting!
    a.mov(sp_pair, Src::Reg(sc[6]), Ctrl::stall(1));
    a.iadd3(sp_pair + 1, sc[9], Src::Imm((-8i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1));

    // Predicated exact `i64` accumulate for batchable lanes (`P4`) — ZERO branches!
    a.sel(sc[0], sc[0], Src::Reg(RZ), Pred::p(4), Ctrl::stall(6)); // safe shift ∈ 0..19
    a.shf_l(sc[1], sc[6], Src::Reg(sc[0]), RZ, Ctrl::stall(1));
    a.shf_l_hi(sc[2], sc[6], Src::Reg(sc[0]), sc[7], Ctrl::stall(6));
    a.sel(sc[1], sc[1], Src::Reg(RZ), Pred::p(4), Ctrl::stall(1));
    a.sel(sc[2], sc[2], Src::Reg(RZ), Pred::p(4), Ctrl::stall(6));
    a.iadd3(ex[0], ex[0], Src::Reg(sc[1]), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(ex[1], ex[1], Src::Reg(sc[2]), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    // Warp-ballot `tiny_mask` via `SHFL.BFLY` OR — skipped uniformly in 99.9% of iterations!
    a.mov(sc[0], Src::Imm(1), Ctrl::stall(6));
    a.shf_l(sc[0], sc[0], Src::Reg(lane), RZ, Ctrl::stall(6));
    a.sel(ex[4], sc[0], Src::Reg(RZ), Pred::p(3), Ctrl::stall(6));
    emit_warp_or_u32(a, ex[4], sc[0]);
    a.isetp(0, IntCmp::Eq, false, ex[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_sp_no_tiny = a.label();
    a.bra(Pred::p(0), lbl_sp_no_tiny, Ctrl::stall(5)); // 100% warp-uniform!

    let lbl_sp_tiny = a.label();
    a.bind(lbl_sp_tiny);
    a.flo_u32(sc[8], Src::Reg(ex[4]), Ctrl::stall(5).with_wr(0));
    a.mov(sc[0], Src::Imm(1), Ctrl::stall(6).with_wait(1 << 0));
    a.shf_l(sc[0], sc[0], Src::Reg(sc[8]), RZ, Ctrl::stall(6));
    a.lop3(ex[4], ex[4], Src::Reg(sc[0]), RZ, 0x3C, Ctrl::stall(1)); // clear bit b
    a.isetp(0, IntCmp::Eq, false, lane, Src::Reg(sc[8]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(sc[6], sp_pair, Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
    a.sel(sc[9], sp_pair + 1, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    emit_warp_or_u32(a, sc[6], sc[0]);
    emit_warp_or_u32(a, sc[9], sc[0]);
    a.shf_r_s32(sc[7], RZ, Src::Imm(31), sc[6], Ctrl::stall(6));
    emit_add_i64_pow2_to_320(a, acc_base, sc[6], sc[7], sc[9], [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]]);
    a.isetp(0, IntCmp::Ne, false, ex[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sp_tiny, Ctrl::stall(5));

    a.bind(lbl_sp_no_tiny);
    a.iadd3(ex[5], ex[5], Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, ex[5], Src::Reg(sp_cnt), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sp, Ctrl::stall(5)); // 100% warp-uniform!

    // Warp-reduce batched sparse `(ex[1]:ex[0])` across all 32 lanes -> ONE `add_320` call!
    emit_warp_sum_i64(a, ex[0], ex[1], sc[0], sc[1]);
    a.lop3(sc[0], ex[0], Src::Reg(ex[1]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, sc[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_after_sp, Ctrl::stall(5));
    a.iadd3(sc[9], ex[2], Src::Imm((-8i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(a, acc_base, ex[0], ex[1], sc[9], [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]]);

    a.bind(lbl_after_sp);

    // (C) 32-lane parallel rare `e8m0 ∉ {120, 121}` weight blocks!
    //     Reuses `ex[3]` (`my_rare_mask`) from Step 1 -> ZERO `S` rescan; all 32 lanes execute the 32 elements of
    //     each rare block in parallel (100% coalesced `W`/`X`, 1 `SHFL.BFLY` i64 sum, 1 `add_320` per rare block!)
    let lbl_after_rare = a.label();
    a.bra(Pred::not_p(6), lbl_after_rare, Ctrl::stall(5)); // 100% warp-uniform!

    a.mov(ex[6], Src::Reg(RZ), Ctrl::stall(6)); // chunk = 0 .. n_chunks
    let lbl_c = a.label();
    a.bind(lbl_c);
    a.shf_r_u32(sc[0], RZ, Src::Reg(ex[6]), ex[3], Ctrl::stall(6));
    a.lop3(sc[0], sc[0], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(ex[2], sc[0], Src::Reg(lane), RZ, Ctrl::stall(6)); // ((my_rare_mask >> chunk) & 1) << lane
    emit_warp_or_u32(a, ex[2], sc[0]); // chunk_mask (identical in all 32 lanes!)
    a.isetp(0, IntCmp::Eq, false, ex[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_c_next = a.label();
    a.bra(Pred::p(0), lbl_c_next, Ctrl::stall(5)); // 100% warp-uniform!

    // Iterate over every rare block bit `b` set in `chunk_mask` (`ex[2]`)!
    let lbl_rblk = a.label();
    a.bind(lbl_rblk);
    a.flo_u32(sc[8], Src::Reg(ex[2]), Ctrl::stall(5).with_wr(0)); // b ∈ 0..31 (warp-uniform!)
    a.mov(sc[0], Src::Imm(1), Ctrl::stall(6).with_wait(1 << 0));
    a.shf_l(sc[0], sc[0], Src::Reg(sc[8]), RZ, Ctrl::stall(6));
    a.lop3(ex[2], ex[2], Src::Reg(sc[0]), RZ, 0x3C, Ctrl::stall(1)); // clear bit b
    a.lea(sc[8], ex[6], Src::Reg(sc[8]), 5, None, Ctrl::stall(6)); // blk = chunk * 32 + b (warp-uniform!)

    // Broadcast load `s = S[row, blk]` -> `e_w = s - 128` in `ex[5]`
    emit_add_u64_reg(a, ptmp, s_ptr, sc[8], 1);
    a.ldg_e_const(MemSize::B8, sc[0], ptmp, 0, Ctrl::stall(5).with_wr(0));
    a.iadd3(ex[5], sc[0], Src::Imm((-128i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 0));

    // Coalesced 32-lane load of `W[row, kk >> 1]` and `X[kk]` (`kk = blk * 32 + lane`)!
    a.lea(sc[6], sc[8], Src::Reg(lane), 5, None, Ctrl::stall(6)); // kk
    a.shf_r_u32(sc[0], RZ, Src::Imm(1), sc[6], Ctrl::stall(6));
    emit_add_u64_reg(a, ptmp, w_ptr, sc[0], 1);
    a.ldg_e_const(MemSize::B8, sc[0], ptmp, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(sc[1], sc[6], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.shf_l(sc[1], sc[1], Src::Imm(2), RZ, Ctrl::stall(6));
    a.shf_r_u32(sc[0], RZ, Src::Reg(sc[1]), sc[0], Ctrl::stall(6));
    a.lop3(sc[0], sc[0], Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(6));
    emit_decode_e2m1_x2_s32(a, sc[7], sc[0], sc[1], sc[2], 0);

    a.shf_l(sc[1], sc[6], Src::Imm(1), RZ, Ctrl::stall(6));
    emit_add_u64_reg(a, ptmp, x_ptr, sc[1], 1);
    a.ldg_e(MemSize::B16, sc[3], ptmp, 0, Ctrl::stall(5).with_wr(1));

    // Decode `x_raw[kk]` (`sc[3]`) -> `P5 = valid && w_i != 0`, `sc[4] = signed x_mant`, `sc[9] = x_exp`
    a.lop3(sc[1], sc[3], Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 1)); // mag
    a.shf_r_u32(sc[2], RZ, Src::Imm(15), sc[3], Ctrl::stall(6)); // sign
    let max_fin: u32 = if is_bf16_x { 0x7F7F } else { 0x7BFF };
    a.isetp(5, IntCmp::Ne, false, sc[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Ne, false, sc[1], Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Le, false, sc[1], Src::Imm(max_fin), Pred::p(5), PredOp::And, Ctrl::stall(13));

    if !is_bf16_x {
        a.shf_r_u32(sc[3], RZ, Src::Imm(10), sc[1], Ctrl::stall(1));
        a.lop3(sc[4], sc[1], Src::Imm(0x3FF), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, sc[3], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(sc[5], sc[4], Src::Imm(0x400), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(sc[9], sc[3], Src::Imm((-25i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(sc[4], sc[4], Src::Reg(sc[5]), Pred::p(0), Ctrl::stall(1));
        a.mov(sc[5], Src::Imm((-24i32) as u32), Ctrl::stall(6));
        a.sel(sc[9], sc[5], Src::Reg(sc[9]), Pred::p(0), Ctrl::stall(6));
    } else {
        a.shf_r_u32(sc[3], RZ, Src::Imm(7), sc[1], Ctrl::stall(1));
        a.lop3(sc[4], sc[1], Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, sc[3], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(sc[5], sc[4], Src::Imm(0x80), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(sc[9], sc[3], Src::Imm((-134i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(sc[4], sc[4], Src::Reg(sc[5]), Pred::p(0), Ctrl::stall(1));
        a.mov(sc[5], Src::Imm((-133i32) as u32), Ctrl::stall(6));
        a.sel(sc[9], sc[5], Src::Reg(sc[9]), Pred::p(0), Ctrl::stall(6));
    }
    a.isetp(0, IntCmp::Ne, false, sc[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(a, sc[5], sc[4]);
    a.sel(sc[4], sc[5], Src::Reg(sc[4]), Pred::p(0), Ctrl::stall(6)); // signed x_mant

    // Partition into dense (`P4: shift >= 0`) vs rare-on-sparse (`P3: shift < 0`)!
    emit_neg_s32(a, sc[0], q_exp);
    a.iadd3(sc[0], sc[9], Src::Reg(sc[0]), Src::Reg(RZ), None, Ctrl::stall(6)); // shift
    a.isetp(4, IntCmp::Ge, true, sc[0], Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13));
    a.isetp(3, IntCmp::Lt, true, sc[0], Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13));

    // Save rare-on-sparse `(w_i * x_mant, x_exp + e_w)` in `sp_pair[0..1]` & lane bit in `ex[4]` BEFORE clobbering `sc[9]`!
    a.imad(sp_pair, sc[7], Src::Reg(sc[4]), Src::Reg(RZ), true, Ctrl::stall(1));
    a.iadd3(sp_pair + 1, sc[9], Src::Reg(ex[5]), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(sc[1], Src::Imm(1), Ctrl::stall(6));
    a.shf_l(sc[1], sc[1], Src::Reg(lane), RZ, Ctrl::stall(6));
    a.sel(ex[4], sc[1], Src::Reg(RZ), Pred::p(3), Ctrl::stall(1));

    // Dense lane (`P4`): exact `w_i * (x_mant << shift)` -> 64-bit warp sum across 32 lanes -> ONE `add_320`!
    a.sel(sc[0], sc[0], Src::Reg(RZ), Pred::p(4), Ctrl::stall(6)); // safe shift ∈ 0..22
    a.shf_l(sc[1], sc[4], Src::Reg(sc[0]), RZ, Ctrl::stall(6));
    a.imad(ex[0], sc[7], Src::Reg(sc[1]), Src::Reg(RZ), true, Ctrl::stall(6));
    a.sel(ex[0], ex[0], Src::Reg(RZ), Pred::p(4), Ctrl::stall(6));
    a.shf_r_s32(ex[1], RZ, Src::Imm(31), ex[0], Ctrl::stall(6));
    emit_warp_sum_i64(a, ex[0], ex[1], sc[0], sc[1]);

    a.lop3(sc[0], ex[0], Src::Reg(ex[1]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, sc[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_rblk_dense_done = a.label();
    a.bra(Pred::p(0), lbl_rblk_dense_done, Ctrl::stall(5));
    a.iadd3(sc[9], ex[5], Src::Reg(q_exp), Src::Reg(RZ), None, Ctrl::stall(6)); // e_w + q_exp
    emit_add_i64_pow2_to_320(a, acc_base, ex[0], ex[1], sc[9], [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]]);
    a.bind(lbl_rblk_dense_done);

    // Flush any rare-on-sparse lanes (`ex[4]`) via register broadcast!
    emit_warp_or_u32(a, ex[4], sc[0]);
    a.isetp(0, IntCmp::Eq, false, ex[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_rblk_no_tiny = a.label();
    a.bra(Pred::p(0), lbl_rblk_no_tiny, Ctrl::stall(5));

    let lbl_rblk_tiny = a.label();
    a.bind(lbl_rblk_tiny);
    a.flo_u32(sc[8], Src::Reg(ex[4]), Ctrl::stall(5).with_wr(0));
    a.mov(sc[0], Src::Imm(1), Ctrl::stall(6).with_wait(1 << 0));
    a.shf_l(sc[0], sc[0], Src::Reg(sc[8]), RZ, Ctrl::stall(6));
    a.lop3(ex[4], ex[4], Src::Reg(sc[0]), RZ, 0x3C, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, lane, Src::Reg(sc[8]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(sc[6], sp_pair, Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
    a.sel(sc[9], sp_pair + 1, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    emit_warp_or_u32(a, sc[6], sc[0]);
    emit_warp_or_u32(a, sc[9], sc[0]);
    a.shf_r_s32(sc[7], RZ, Src::Imm(31), sc[6], Ctrl::stall(6));
    emit_add_i64_pow2_to_320(a, acc_base, sc[6], sc[7], sc[9], [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5]]);
    a.isetp(0, IntCmp::Ne, false, ex[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_rblk_tiny, Ctrl::stall(5));

    a.bind(lbl_rblk_no_tiny);
    a.isetp(0, IntCmp::Ne, false, ex[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_rblk, Ctrl::stall(5));

    a.bind(lbl_c_next);
    a.iadd3(ex[6], ex[6], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(sc[0], RZ, Src::Imm(5), k_reg, Ctrl::stall(6));
    a.iadd3(sc[0], sc[0], Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(sc[0], RZ, Src::Imm(5), sc[0], Ctrl::stall(6)); // n_chunks
    a.isetp(0, IntCmp::Lt, false, ex[6], Src::Reg(sc[0]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_c, Ctrl::stall(5));

    a.bind(lbl_after_rare);
    emit_320_to_f32_rne(
        a,
        dst_f32,
        acc_base,
        [sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]],
    );

    a.bind(lbl_end);
}

/// Exact MoE Epilogue for SwiGLU (`is_down = false`) or Down (`is_down = true`) — **1 Warp (`32` lanes) = 1 Row**!
///
/// - `block = 256` (`8` warps = `8` rows/CTA), `grid = (N / 8, n_active_slots, 1)`, `smem = 0`, `regs = 64`
/// - `slot_table` (`[n_active_slots]` × `16 B`): `{ expert_slot: u32, src_row: u32, dst_slot: u32, rw: f32 }`
/// - Param buffer (`c[0][0x160..0x1E0]`):
///   - SwiGLU (`is_down = false`, 128 B):
///       `0x160`: G_i64, `0x168`: U_i64, `0x170`: W1_base, `0x178`: S1_base, `0x180`: W3_base, `0x188`: S3_base,
///       `0x190`: X_raw_f16, `0x198`: q_exp_buf, `0x1A0`: sp_cnt_buf, `0x1A8`: sp_buf,
///       `0x1B0`: H_bf16_out, `0x1B8`: silu_lut_va, `0x1C0`: slot_table,
///       `0x1C8`: N, `0x1CC`: K, `0x1D0`: w_stride, `0x1D4`: s_stride, `0x1D8`: max_sp, `0x1DC`: limit (10.0), `0x1E0`: nlimit (-10.0)
///   - Down (`is_down = true`, 104 B):
///       `0x160`: D_i64, `0x168`: W2_base, `0x170`: S2_base, `0x178`: H_raw_bf16,
///       `0x180`: q_exp_buf, `0x188`: sp_cnt_buf, `0x190`: sp_buf,
///       `0x198`: Y_f32_out, `0x1A0`: slot_table,
///       `0x1A8`: N, `0x1AC`: K, `0x1B0`: w_stride, `0x1B4`: s_stride, `0x1B8`: max_sp
pub fn emit_exact_moe_epilogue_sm70(is_down: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Register map (`53` regs -> 64 regs exact = 100% occupancy!):
    //   R0..R9  : 320-bit exact accumulator
    //   R10..R11: W_ptr (current row)
    //   R12..R13: S_ptr (current row)
    //   R14..R15: X_ptr (src_row)
    //   R16..R17: SP_ptr (src_row)
    //   R18..R19: PTMP
    //   R20..R21: SP_PAIR (LDG.E.64 / tiny broadcast)
    //   R22..R23: DENSE_I64 (LDG.E.64)
    //   R24..R27: slot entry `{exp_slot, src_row, dst_slot, rw}` (4-aligned LDG.E.128!)
    const R_ACC: u8 = 0;
    const R_WPTR: u8 = 10;
    const R_SPTR: u8 = 12;
    const R_XPTR: u8 = 14;
    const R_SPPTR: u8 = 16;
    const R_PTMP: u8 = 18;
    const R_SPPAIR: u8 = 20;
    const R_DENSE: u8 = 22;
    const R_ENTRY: u8 = 24; // 24=exp_slot, 25=src_row, 26=dst_slot, 27=rw
    const R_ROW: u8 = 28;
    const R_QEXP: u8 = 29;
    const R_SPCNT: u8 = 30;
    const R_N: u8 = 31;
    const R_K: u8 = 32;
    const R_GF32: u8 = 33;
    const R_UF32: u8 = 34;
    const R_LANE: u8 = 35;
    const R_SC: [u8; 10] = [36, 37, 38, 39, 40, 41, 42, 43, 44, 45];
    const R_EX: [u8; 7] = [46, 47, 48, 49, 50, 51, 52];

    a.shfl_war();
    a.s2r(R_SC[0], SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SC[1], SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_SC[2], SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    let (p_slot_tbl, p_n, p_k, p_wstr, p_sstr, p_maxsp, p_xraw, p_qexp, p_scnt, p_spbuf) = if !is_down {
        (0x1C0u16, 0x1C8u16, 0x1CCu16, 0x1D0u16, 0x1D4u16, 0x1D8u16, 0x190u16, 0x198u16, 0x1A0u16, 0x1A8u16)
    } else {
        (0x1A0u16, 0x1A8u16, 0x1ACu16, 0x1B0u16, 0x1B4u16, 0x1B8u16, 0x178u16, 0x180u16, 0x188u16, 0x190u16)
    };

    a.mov(R_N, Src::Cbuf(0, p_n), Ctrl::stall(1));
    a.mov(R_K, Src::Cbuf(0, p_k), Ctrl::stall(1));
    a.lop3(R_LANE, R_SC[0], Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_SC[0], RZ, Src::Imm(5), R_SC[0], Ctrl::stall(6)); // wid = tid >> 5 (0..7)
    a.lea(R_ROW, R_SC[1], Src::Reg(R_SC[0]), 3, None, Ctrl::stall(6)); // row = bx * 8 + wid

    // Load 16-byte slot_table[by] -> R_ENTRY[0..4]
    a.mov(R_SC[3], Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[2], Src::Reg(R_SC[3]), Src::Cbuf(0, p_slot_tbl), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_ENTRY, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Load q_exp[src_row] & sp_cnt[src_row]
    a.mov(R_SC[3], Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_ENTRY + 1, Src::Reg(R_SC[3]), Src::Cbuf(0, p_qexp), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_QEXP, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.imad_wide(R_WPTR, R_ENTRY + 1, Src::Reg(R_SC[3]), Src::Cbuf(0, p_scnt), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_SPCNT, R_WPTR, 0, Ctrl::stall(5).with_wr(1));

    // X_ptr = X_raw + src_row * (K * 2); SP_ptr = sp_buf + src_row * (max_sp * 8)
    a.shf_l(R_SC[0], R_K, Src::Imm(1), RZ, Ctrl::stall(1));
    a.mov(R_SC[1], Src::Cbuf(0, p_maxsp), Ctrl::stall(6));
    a.shf_l(R_SC[1], R_SC[1], Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_ENTRY + 1, Src::Reg(R_SC[0]), Src::Cbuf(0, p_xraw), false, Ctrl::stall(1));
    a.imad_wide(R_SPPTR, R_ENTRY + 1, Src::Reg(R_SC[1]), Src::Cbuf(0, p_spbuf), false, Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait(0b11));

    // Helper: compute W_ptr & S_ptr for `(exp_slot, row)` given constant param offsets `(p_w, p_s)`
    let emit_ws_ptrs = |a: &mut Sm70Asm, p_w: u16, p_s: u16| {
        a.mov(R_SC[0], Src::Cbuf(0, p_wstr), Ctrl::stall(1));
        a.mov(R_SC[1], Src::Cbuf(0, p_sstr), Ctrl::stall(6));
        a.imad_wide(R_WPTR, R_ENTRY, Src::Reg(R_SC[0]), Src::Cbuf(0, p_w), false, Ctrl::stall(1));
        a.imad_wide(R_SPTR, R_ENTRY, Src::Reg(R_SC[1]), Src::Cbuf(0, p_s), false, Ctrl::stall(6));
        a.shf_r_u32(R_SC[0], RZ, Src::Imm(1), R_K, Ctrl::stall(1)); // K/2
        a.shf_r_u32(R_SC[1], RZ, Src::Imm(5), R_K, Ctrl::stall(6)); // K/32
        a.imad(R_SC[0], R_ROW, Src::Reg(R_SC[0]), Src::Reg(RZ), false, Ctrl::stall(1));
        a.imad(R_SC[1], R_ROW, Src::Reg(R_SC[1]), Src::Reg(RZ), false, Ctrl::stall(6));
        emit_add_u64_reg(a, R_WPTR, R_WPTR, R_SC[0], 1);
        emit_add_u64_reg(a, R_SPTR, R_SPTR, R_SC[1], 1);
    };

    if !is_down {
        // --- SwiGLU: Finish W1 -> g_f32, finish W3 -> u_f32, apply BF16 clamp + 256 KiB SiLU LUT -> H_bf16! ---
        // (1) Gate (W1)
        a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
        a.mov(R_SC[1], Src::Imm(8), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B64, R_DENSE, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        emit_ws_ptrs(&mut a, 0x170, 0x178);
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        emit_exact_finish_dot_in_epilogue(
            &mut a, R_GF32, false, R_ACC, R_DENSE, R_DENSE + 1,
            R_WPTR, R_SPTR, R_XPTR, R_SPPTR, R_SPCNT, R_QEXP, R_K, R_LANE,
            R_PTMP, R_SPPAIR, R_SC, R_EX,
        );

        // (2) Up (W3)
        a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
        a.mov(R_SC[1], Src::Imm(8), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B64, R_DENSE, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        emit_ws_ptrs(&mut a, 0x180, 0x188);
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        emit_exact_finish_dot_in_epilogue(
            &mut a, R_UF32, false, R_ACC, R_DENSE, R_DENSE + 1,
            R_WPTR, R_SPTR, R_XPTR, R_SPPTR, R_SPCNT, R_QEXP, R_K, R_LANE,
            R_PTMP, R_SPPAIR, R_SC, R_EX,
        );

        // (3) Bit-exact `exact_swiglu_bf16` (lane 0 writes `H_bf16_out[dst_slot, row]` via predicated STG.E.16!)
        emit_f32_to_bf16_rne(&mut a, R_SC[0], R_GF32, R_SC[2]);
        a.shf_l(R_GF32, R_SC[0], Src::Imm(16), RZ, Ctrl::stall(6));
        a.fmnmx(R_GF32, R_GF32, Src::Cbuf(0, 0x1DC), false, Ctrl::stall(6)); // min(g, limit)
        emit_f32_to_bf16_rne(&mut a, R_SC[0], R_GF32, R_SC[2]); // g_idx ∈ 0..65535

        emit_f32_to_bf16_rne(&mut a, R_SC[1], R_UF32, R_SC[2]);
        a.shf_l(R_UF32, R_SC[1], Src::Imm(16), RZ, Ctrl::stall(6));
        a.fmnmx(R_UF32, R_UF32, Src::Cbuf(0, 0x1DC), false, Ctrl::stall(6)); // min(u, limit)
        a.fmnmx(R_UF32, R_UF32, Src::Cbuf(0, 0x1E0), true, Ctrl::stall(6)); // max(u, -limit)

        a.mov(R_SC[2], Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[2]), Src::Cbuf(0, 0x1B8), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_SC[3], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        a.fmul(R_SC[3], R_SC[3], Src::Reg(R_UF32), Ctrl::stall(6).with_wait(1 << 0));
        emit_f32_to_bf16_rne(&mut a, R_SC[4], R_SC[3], R_SC[2]);

        a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
        a.mov(R_SC[1], Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_WPTR, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, 0x1B0), false, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.stg_e(MemSize::B16, R_WPTR, R_SC[4], 0, Ctrl::stall(5));
        });
    } else {
        // --- Down: Finish W2 -> d_f32 -> f32_to_bf16_rne -> bf16_to_f32 -> FMUL(rw) -> lane 0 writes Y_f32_out! ---
        a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
        a.mov(R_SC[1], Src::Imm(8), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B64, R_DENSE, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        emit_ws_ptrs(&mut a, 0x168, 0x170);
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        emit_exact_finish_dot_in_epilogue(
            &mut a, R_GF32, true, R_ACC, R_DENSE, R_DENSE + 1,
            R_WPTR, R_SPTR, R_XPTR, R_SPPTR, R_SPCNT, R_QEXP, R_K, R_LANE,
            R_PTMP, R_SPPAIR, R_SC, R_EX,
        );

        emit_f32_to_bf16_rne(&mut a, R_SC[0], R_GF32, R_SC[2]);
        a.shf_l(R_GF32, R_SC[0], Src::Imm(16), RZ, Ctrl::stall(6));
        a.fmul(R_GF32, R_GF32, Src::Reg(R_ENTRY + 3), Ctrl::stall(6));

        a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
        a.mov(R_SC[1], Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_WPTR, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, 0x198), false, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.stg_e(MemSize::B32, R_WPTR, R_GF32, 0, Ctrl::stall(5));
        });
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if is_down {
            "sass_exact_moe_epilogue_down_sm70".to_string()
        } else {
            "sass_exact_moe_epilogue_swiglu_sm70".to_string()
        },
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 5. Exact 320-Bit Ahrens–Demmel–Nguyen GPU MoE Reduction -> `BinnedAcc32`!
// ============================================================================

/// Exact order-independent GPU MoE reduction (`sub_f32[m, col] + sum_{j=0..k_loc[m]} y_tmp[m*top_k + j, col]`)
/// into 16-byte-aligned 32-byte `BinnedAcc32` (`2 × STG.E.128` directly into coherent sysmem `ar_out_va`)!
///
/// Matches `ExactDyadicSum::to_binned32()` BIT-FOR-BIT across ALL 4 GPUs + CPU!
/// - `block = 256`, `grid = (HIDDEN_DIM / 256, M, 1)`, `smem = 0`, `regs = 64`
/// - Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///     `0x160`: sub_f32 (`[M, D]` f32 — shared expert output)
///     `0x168`: y_tmp (`[M * top_k, D]` f32 — routed expert outputs)
///     `0x170`: k_loc_ptr (`[M]` u32 — number of local GPU routed experts per token)
///     `0x178`: out_binned32 (`[M, D]` `BinnedAcc32` = 32 B each)
///     `0x180`: D (`u32` = 5120)
///     `0x184`: top_k (`u32` = 6)
pub fn emit_moe_reduce_binned32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SUB: u16 = 0x160;
    const P_YTMP: u16 = 0x168;
    const P_KLOC: u16 = 0x170;
    const P_OUT: u16 = 0x178;
    const P_D: u16 = 0x180;
    const P_TOPK: u16 = 0x184;

    // Register map (R0..R55 -> 64 regs!):
    //   R0..R9  : 320-bit signed accumulator
    //   R10..R11: ptr_tmp (2-aligned)
    //   R12..R13: ptr_ytmp (2-aligned)
    //   R14..R15: ptr_out (2-aligned)
    //   R16..R23: ST4_A (16..19, 4-aligned: hi_lo, hi_hi, mid_lo, mid_hi), ST4_B (20..23, 4-aligned: lo_lo, lo_hi, base_bin, 0)
    const R_ACC: u8 = 0;
    const R_PTMP: u8 = 10;
    const R_PY: u8 = 12;
    const R_POUT: u8 = 14;
    const R_STA: u8 = 16; // 16..19 (4-aligned!)
    const R_STB: u8 = 20; // 20..23 (4-aligned!)
    const R_COL: u8 = 24;
    const R_M: u8 = 25;
    const R_D: u8 = 26;
    const R_KLOC: u8 = 27;
    const R_J: u8 = 28;
    const R_VAL: u8 = 29;
    const R_VLO: u8 = 30;
    const R_VHI: u8 = 31;
    const R_VEXP: u8 = 32;
    const R_SIGN: u8 = 33;
    const R_BLO: u8 = 34;
    const R_BHI: u8 = 35;
    const R_S: [u8; 6] = [36, 37, 38, 39, 40, 41];

    a.shfl_war();
    a.s2r(R_S[0], SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_S[1], SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    for r in (R_ACC..R_ACC + 10).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_D, Src::Cbuf(0, P_D), Ctrl::stall(1));
    a.lea(R_COL, R_S[1], Src::Reg(R_S[0]), 8, None, Ctrl::stall(6).with_wait(0b111));

    // Load `sub_f32[m, col]` and `k_loc[m]`
    a.imad(R_S[0], R_M, Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6)); // m*D + col
    a.mov(R_S[1], Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_S[0], Src::Reg(R_S[1]), Src::Cbuf(0, P_SUB), false, Ctrl::stall(1));
    a.imad_wide(R_PY, R_M, Src::Reg(R_S[1]), Src::Cbuf(0, P_KLOC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_VAL, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_KLOC, R_PY, 0, Ctrl::stall(5).with_wr(1));

    // Precompute `ptr_out = out_binned32 + (m*D + col) * 32`
    a.mov(R_S[2], Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(R_POUT, R_S[0], Src::Reg(R_S[2]), Src::Cbuf(0, P_OUT), false, Ctrl::stall(6));

    // Add `sub_f32[m, col]` into 320-bit `acc[0..10]`
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_add_f32_to_320(&mut a, R_ACC, R_VAL, R_VLO, R_VHI, R_VEXP, R_S);

    // Loop `j = 0..k_loc[m]`, adding `y_tmp[(m*top_k + j)*D + col]` into `acc[0..10]`!
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.isetp(0, IntCmp::Eq, false, R_KLOC, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_y = a.label();
    a.bra(Pred::p(0), lbl_after_y, Ctrl::stall(5));

    a.imad(R_S[0], R_M, Src::Cbuf(0, P_TOPK), Src::Reg(RZ), false, Ctrl::stall(6)); // m * top_k
    a.imad(R_S[0], R_S[0], Src::Reg(R_D), Src::Reg(R_COL), false, Ctrl::stall(6)); // (m*top_k)*D + col
    a.mov(R_S[1], Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PY, R_S[0], Src::Reg(R_S[1]), Src::Cbuf(0, P_YTMP), false, Ctrl::stall(6));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_y = a.label();
    a.bind(lbl_y);
    a.ldg_e(MemSize::B32, R_VAL, R_PY, 0, Ctrl::stall(5).with_wr(0));
    a.shf_l(R_S[0], R_D, Src::Imm(2), RZ, Ctrl::stall(6).with_wait(1 << 0)); // D * 4 bytes
    emit_add_u64_reg(&mut a, R_PY, R_PY, R_S[0], 1);
    emit_add_f32_to_320(&mut a, R_ACC, R_VAL, R_VLO, R_VHI, R_VEXP, R_S);
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_KLOC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_y, Ctrl::stall(5));

    a.bind(lbl_after_y);

    // --- Extract exact `BinnedAcc32 { hi, mid, lo, base_bin, 0 }` from 320-bit `acc[0..10]`! ---
    emit_abs_320(&mut a, R_ACC, R_SIGN, R_S[0]);

    // Initialize output regs to 0 (`R_STA[0..4] = hi, mid`; `R_STB[0..4] = lo, base_bin, 0`)
    for r in (R_STA..R_STB + 4).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.isetp(3, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3 = found = false

    // Descending scan of the 8 exact radix-`2^40` bins (`b = 7` down to `0`) directly from `acc[0..10]`!
    for b in (0u8..8u8).rev() {
        // Extract unsigned 40-bit limb `(R_BLO, R_BHI)` for bin `b`:
        let base_w = ((b as usize) * 40) / 32;
        let bit_off = ((b as usize) * 40) % 32;
        let w0 = R_ACC + base_w as u8;
        let w1 = R_ACC + (base_w + 1) as u8;
        if bit_off == 0 {
            a.mov(R_BLO, Src::Reg(w0), Ctrl::stall(1));
            a.lop3(R_BHI, w1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
        } else {
            a.shf_r_u32_lo(R_BLO, w0, Src::Imm(bit_off as u32), w1, Ctrl::stall(1));
            a.shf_r_u32(R_BHI, RZ, Src::Imm(bit_off as u32), w1, Ctrl::stall(6));
            a.lop3(R_BHI, R_BHI, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
        }

        // `nz = (R_BLO | R_BHI) != 0`
        a.lop3(R_S[0], R_BLO, Src::Reg(R_BHI), RZ, 0xFC, Ctrl::stall(6));
        a.isetp(0, IntCmp::Ne, false, R_S[0], Src::Reg(RZ), Pred::not_p(3), PredOp::And, Ctrl::stall(13)); // P0 = is_top
        a.isetp(1, IntCmp::Eq, false, R_STB + 2, Src::Imm((b + 1) as u32), Pred::p(3), PredOp::And, Ctrl::stall(13)); // P1 = is_mid
        a.isetp(2, IntCmp::Eq, false, R_STB + 2, Src::Imm((b + 2) as u32), Pred::p(3), PredOp::And, Ctrl::stall(13)); // P2 = is_lo

        a.guarded(Pred::p(0), |a| {
            a.mov(R_STA, Src::Reg(R_BLO), Ctrl::stall(1));
            a.mov(R_STA + 1, Src::Reg(R_BHI), Ctrl::stall(1));
            a.mov(R_STB + 2, Src::Imm(b as u32), Ctrl::stall(1));
        });
        a.guarded(Pred::p(1), |a| {
            a.mov(R_STA + 2, Src::Reg(R_BLO), Ctrl::stall(1));
            a.mov(R_STA + 3, Src::Reg(R_BHI), Ctrl::stall(1));
        });
        a.guarded(Pred::p(2), |a| {
            a.mov(R_STB, Src::Reg(R_BLO), Ctrl::stall(1));
            a.mov(R_STB + 1, Src::Reg(R_BHI), Ctrl::stall(1));
        });
        a.isetp(3, IntCmp::Ne, false, R_S[0], Src::Reg(RZ), Pred::p(3), PredOp::Or, Ctrl::stall(13));
    }

    // Apply sign (`R_SIGN != 0`) to `hi`, `mid`, `lo` (64-bit two's-complement negate each!)
    a.isetp(0, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_store = a.label();
    a.bra(Pred::not_p(0), lbl_store, Ctrl::stall(5));
    for base_r in [R_STA, R_STA + 2, R_STB] {
        a.lop3(base_r, base_r, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(base_r + 1, base_r + 1, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(base_r, base_r, Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(base_r + 1, base_r + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    }

    a.bind(lbl_store);
    a.stg_e(MemSize::B128, R_POUT, R_STA, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B128, R_POUT, R_STB, 16, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_moe_reduce_binned32_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 6. PR #24 Ultra-Fast `P = 4` (48-bit) + `2-bit {base, base+1, base+2}` (`q = 0.25`)
//    + Fused Dyadic `rw` -> `BinnedAcc16` (`16 B`) `sm_70` SASS Kernels!
// ============================================================================

/// Combine 4 exact `i32` plane accumulators `(p0, p1, p2, p3)` (`p0` = LSB, `p3` = MSB, each `|p_i| < 2^29`)
/// into exact signed 96-bit `(v0: u32, v1: u32, v2: i32) = ((p3 << 36) + (p2 << 24) + (p1 << 12) + p0)`.
/// Uses 6 scratch regs `t[0..6]`; `v0, v1, v2` may alias `p0..p3` ONLY if disjoint from `t` (we keep them disjoint).
fn emit_p4_combine_i96(
    a: &mut Sm70Asm,
    p0: u8,
    p1: u8,
    p2: u8,
    p3: u8,
    v0: u8,
    v1: u8,
    v2: u8,
    t: [u8; 6], // [l0, l1, h0, h1, tmp0, tmp1]
) {
    let (l0, l1, h0, h1, t0, t1) = (t[0], t[1], t[2], t[3], t[4], t[5]);
    // lo64 = (p1 << 12) + p0
    a.shf_l(t0, p1, Src::Imm(12), RZ, Ctrl::stall(1));
    a.shf_r_s32(t1, RZ, Src::Imm(20), p1, Ctrl::stall(1));
    a.shf_r_s32(v2, RZ, Src::Imm(31), p0, Ctrl::stall(6));
    a.iadd3(l0, t0, Src::Reg(p0), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(l1, t1, Src::Reg(v2), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));

    // hi64 = (p3 << 12) + p2
    a.shf_l(t0, p3, Src::Imm(12), RZ, Ctrl::stall(1));
    a.shf_r_s32(t1, RZ, Src::Imm(20), p3, Ctrl::stall(1));
    a.shf_r_s32(v2, RZ, Src::Imm(31), p2, Ctrl::stall(6));
    a.iadd3(h0, t0, Src::Reg(p2), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(h1, t1, Src::Reg(v2), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    // (hi64 << 24) as signed 96-bit: a0 = h0 << 24, a1 = (h1 << 24) | (h0 >> 8), a2 = h1 >> 8 (arith)
    a.shf_l(t0, h0, Src::Imm(24), RZ, Ctrl::stall(1)); // a0
    a.shf_l_hi(t1, h0, Src::Imm(24), h1, Ctrl::stall(1)); // a1
    a.shf_r_s32(h1, RZ, Src::Imm(8), h1, Ctrl::stall(1)); // a2
    a.shf_r_s32(h0, RZ, Src::Imm(31), l1, Ctrl::stall(6)); // l2 = sign_ext(l1)

    // 96-bit add `(a0, a1, a2) + (l0, l1, l2)` -> `(v0, v1, v2)`
    a.iadd3(v0, t0, Src::Reg(l0), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x_carry(v1, t1, Src::Reg(l1), Src::Reg(RZ), Pred::p(1), Some(2), Ctrl::stall(6));
    a.iadd3_x(v2, h1, Src::Reg(h0), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
}

/// Exact IEEE-754 RNE conversion of signed 96-bit `(v0, v1, v2) * 2^exp` -> `f32`!
/// Reduces 96-bit -> 64-bit `(top, bot)` + exact sticky bit in `norm_lo`, matching `i128_pow2_to_f32_rne` BIT-FOR-BIT!
fn emit_i96_pow2_to_f32_rne(
    a: &mut Sm70Asm,
    dst_f32: u8,
    v0: u8,
    v1: u8,
    v2: u8,
    exp: u8,
    s: [u8; 9], // s[0..9] scratch (disjoint from v0, v1, v2, exp)
) {
    // Copy `(v0, v1, v2)` into `(s[1], s[2], s[8])` and take 96-bit abs + sign in `s[0]`
    a.mov(s[1], Src::Reg(v0), Ctrl::stall(1));
    a.mov(s[2], Src::Reg(v1), Ctrl::stall(1));
    a.mov(s[8], Src::Reg(v2), Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, true, s[8], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(s[7], Src::Imm(0x8000_0000), Ctrl::stall(6));
    a.sel(s[0], s[7], Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
    a.guarded(Pred::p(0), |a| {
        a.lop3(s[1], s[1], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[2], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[8], s[8], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(s[1], s[1], Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x_carry(s[2], s[2], Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Some(2), Ctrl::stall(6));
        a.iadd3_x(s[8], s[8], Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
    });

    let lbl_done = a.label();
    let lbl_sub = a.label();

    // Check zero (`s[1] | s[2] | s[8] == 0`) -> +0.0f32
    a.lop3(s[7], s[1], Src::Reg(s[2]), s[8], 0xFE, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, s[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(dst_f32, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Reduce `(s[1]=m0, s[2]=m1, s[8]=m2)` to `(top=s[2], bot=s[1], base_bit=s[4], sticky=s[8])`:
    //   Case A (`m2 != 0`): top=m2, bot=m1, base_bit=64, sticky=(m0 != 0)
    //   Case B (`m2 == 0 && m1 != 0`): top=m1, bot=m0, base_bit=32, sticky=0
    //   Case C (`m2 == 0 && m1 == 0`): top=m0, bot=0,  base_bit=0,  sticky=0
    a.isetp(0, IntCmp::Ne, false, s[8], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P0 = m2 != 0
    a.isetp(1, IntCmp::Ne, false, s[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P1 = m1 != 0
    a.isetp(2, IntCmp::Ne, false, s[1], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13)); // P2 = m2!=0 && m0!=0

    // First select Case B vs Case C into `(s[5]=top_bc, s[6]=bot_bc, s[4]=base_bc)`
    a.sel(s[5], s[2], Src::Reg(s[1]), Pred::p(1), Ctrl::stall(1));
    a.sel(s[6], s[1], Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    a.mov(s[7], Src::Imm(32), Ctrl::stall(6));
    a.sel(s[4], s[7], Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    // Now select Case A vs BC into `(s[2]=top, s[1]=bot, s[4]=base_bit, s[8]=sticky)`
    a.mov(s[7], Src::Imm(64), Ctrl::stall(6));
    a.sel(s[1], s[2], Src::Reg(s[6]), Pred::p(0), Ctrl::stall(1)); // bot = m1 if m2!=0 else bot_bc
    a.sel(s[2], s[8], Src::Reg(s[5]), Pred::p(0), Ctrl::stall(1)); // top = m2 if m2!=0 else top_bc
    a.sel(s[4], s[7], Src::Reg(s[4]), Pred::p(0), Ctrl::stall(6)); // base_bit
    a.mov(s[7], Src::Imm(1), Ctrl::stall(6));
    a.sel(s[8], s[7], Src::Reg(RZ), Pred::p(2), Ctrl::stall(6)); // sticky ∈ {0, 1}

    a.flo_u32(s[3], Src::Reg(s[2]), Ctrl::stall(5).with_wr(0));
    a.iadd3(s[4], s[4], Src::Reg(exp), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(s[4], s[4], Src::Reg(s[3]), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // exp_unbiased

    // Check overflow (`exp_unbiased > 127`)
    a.isetp(0, IntCmp::Gt, true, s[4], Src::Imm(127), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(dst_f32, s[0], Src::Imm(0x7F80_0000), RZ, 0xFC, Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // Check subnormal (`exp_unbiased < -126`)
    a.isetp(0, IntCmp::Lt, true, s[4], Src::Imm((-126i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub, Ctrl::stall(5));

    // Normal: align leading 1 to bit 31 (`lshift = 31 ^ flo`), OR `sticky` into `norm_lo`!
    a.lop3(s[3], s[3], Src::Imm(31), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l_hi(s[5], s[1], Src::Reg(s[3]), s[2], Ctrl::stall(1)); // norm_hi
    a.shf_l(s[6], s[1], Src::Reg(s[3]), RZ, Ctrl::stall(6)); // norm_lo
    a.lop3(s[6], s[6], Src::Reg(s[8]), RZ, 0xFC, Ctrl::stall(6)); // norm_lo | sticky
    a.lop3(s[7], s[5], Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[6], s[6], Src::Reg(s[7]), RZ, 0xFC, Ctrl::stall(6)); // rem
    a.shf_r_u32(s[7], RZ, Src::Imm(7), s[5], Ctrl::stall(1)); // round_bit
    a.shf_r_u32(s[5], RZ, Src::Imm(8), s[5], Ctrl::stall(6)); // sig24
    a.lop3(s[7], s[7], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(s[3], s[5], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // lsb
    a.lop3(s[6], s[6], Src::Reg(s[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, s[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, s[6], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.iadd3(s[5], s[5], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.isetp(0, IntCmp::Ge, false, s[5], Src::Imm(0x0100_0000), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.shf_r_u32(s[5], RZ, Src::Imm(1), s[5], Ctrl::stall(1));
        a.iadd3(s[4], s[4], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.isetp(0, IntCmp::Gt, true, s[4], Src::Imm(127), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(dst_f32, s[0], Src::Imm(0x7F80_0000), RZ, 0xFC, Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.iadd3(s[4], s[4], Src::Imm(127), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(s[4], s[4], Src::Imm(23), RZ, Ctrl::stall(1));
    a.lop3(s[5], s[5], Src::Imm(0x007F_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(dst_f32, s[0], Src::Reg(s[4]), s[5], 0xFE, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    // Subnormal (`exp_unbiased < -126`)
    a.bind(lbl_sub);
    a.isetp(0, IntCmp::Lt, true, s[4], Src::Imm((-150i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(dst_f32, Src::Reg(s[0]), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.lop3(s[3], s[3], Src::Imm(31), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l_hi(s[5], s[1], Src::Reg(s[3]), s[2], Ctrl::stall(1));
    a.shf_l(s[6], s[1], Src::Reg(s[3]), RZ, Ctrl::stall(6));
    a.lop3(s[6], s[6], Src::Reg(s[8]), RZ, 0xFC, Ctrl::stall(6)); // norm_lo | sticky
    a.lop3(s[3], s[4], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(s[3], s[3], Src::Imm((-117i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6)); // rsh ∈ 9..32
    a.shf_r_u32(s[1], RZ, Src::Reg(s[3]), s[5], Ctrl::stall(1)); // sig
    a.iadd3(s[2], s[3], Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6)); // rsh - 1
    a.shf_r_u32(s[7], RZ, Src::Reg(s[2]), s[5], Ctrl::stall(6));
    a.lop3(s[7], s[7], Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(s[4], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(s[4], s[4], Src::Imm(33), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(s[2], s[5], Src::Reg(s[4]), RZ, Ctrl::stall(6));
    a.lop3(s[6], s[6], Src::Reg(s[2]), RZ, 0xFC, Ctrl::stall(6));
    a.lop3(s[3], s[1], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(s[6], s[6], Src::Reg(s[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, s[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, s[6], Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.iadd3(s[1], s[1], Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.lop3(dst_f32, s[0], Src::Reg(s[1]), RZ, 0xFC, Ctrl::stall(6));

    a.bind(lbl_done);
}

/// Add exact signed 96-bit `(v0, v1, v2) * 2^exp_v * (m_rw * 2^e_rw)` (`m_rw: u32 < 2^24`, `rw_sign ∈ {0,1}`)
/// directly into 320-bit `acc[0..10]`! Reuses our silicon-verified `emit_add_i64_pow2_to_320` with ZERO overflow!
#[allow(clippy::too_many_arguments)]
fn emit_add_i96_times_rw_to_320(
    a: &mut Sm70Asm,
    acc_base: u8,
    v0: u8,
    v1: u8,
    v2: u8,
    exp_v: u8,
    m_rw: u8,
    e_rw: u8,
    rw_sign: u8,
    pair_tmp: u8, // 2-aligned even scratch pair (`t0, t1`)
    s: [u8; 9],   // 9 scratch regs disjoint from above
) {
    // 1. Copy & take abs(v0, v1, v2) into (s[0], s[1], s[2]) + total sign in `s[3]` (`0` or `1`)
    a.mov(s[0], Src::Reg(v0), Ctrl::stall(1));
    a.mov(s[1], Src::Reg(v1), Ctrl::stall(1));
    a.mov(s[2], Src::Reg(v2), Ctrl::stall(6));
    a.shf_r_u32(s[3], RZ, Src::Imm(31), s[2], Ctrl::stall(6)); // v_sign ∈ {0, 1}
    a.isetp(0, IntCmp::Ne, false, s[3], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.lop3(s[0], s[0], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[1], s[1], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[2], s[2], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(s[0], s[0], Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x_carry(s[1], s[1], Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Some(2), Ctrl::stall(6));
        a.iadd3_x(s[2], s[2], Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
    });
    a.lop3(s[3], s[3], Src::Reg(rw_sign), RZ, 0x3C, Ctrl::stall(6)); // tot_neg = v_sign ^ rw_sign

    // Skip if `(s[0] | s[1] | s[2]) == 0`
    a.lop3(s[4], s[0], Src::Reg(s[1]), s[2], 0xFE, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, s[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // 2. Multiply unsigned `(s[0], s[1], s[2]) * m_rw` -> unsigned 96-bit `(p0=s[6], p1=s[7], p2=s[8])`!
    a.imad_wide(pair_tmp, s[0], Src::Reg(m_rw), Src::Reg(RZ), false, Ctrl::stall(6));
    a.mov(s[6], Src::Reg(pair_tmp), Ctrl::stall(1)); // p0
    a.mov(s[4], Src::Reg(pair_tmp + 1), Ctrl::stall(6)); // c1
    a.imad_wide(pair_tmp, s[1], Src::Reg(m_rw), Src::Reg(RZ), false, Ctrl::stall(6));
    a.iadd3(s[7], pair_tmp, Src::Reg(s[4]), Src::Reg(RZ), Some(1), Ctrl::stall(6)); // p1
    a.iadd3_x(s[5], pair_tmp + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6)); // c2
    a.imad(s[8], s[2], Src::Reg(m_rw), Src::Reg(s[5]), false, Ctrl::stall(6)); // p2 (< 2^26)

    // 3. Split unsigned 96-bit `(s[6], s[7], s[8])` into two signed-safe `i64`s (`< 2^63`):
    //    Part Lo: `(s[6], s[7] & 0x7FFF_FFFF)` at `exp_tot = exp_v + e_rw`
    //    Part Hi: `(SHF.R.U32_LO(s[7], 31, s[8]), s[8] >> 31)` at `exp_tot + 63`
    //    Note: Save `hi_0, hi_1` into `pair_tmp[0..1]` BEFORE `emit_add_i64_pow2_to_320` clobbers `s[0..6]`!
    //    Wait: `s[6..9]` is preserved if we pass `s[0..6]` to `emit_add_i64_pow2_to_320`, EXCEPT we need `tot_neg` & `exp_tot`!
    //    Keep `lo0, lo1` in `s[6], s[7]`; save `hi0` in `pair_tmp`, `neg_and_exp`: `s[8]` = `hi0`, wait `p2 < 2^26` so `hi1 == 0` ALWAYS!!
    //    Check: `|v| < 2^66`, `m_rw < 2^24` -> `|v * m_rw| < 2^90` -> `(prod >> 63) < 2^27 < 2^31` -> **`hi` IS A SINGLE POSITIVE `i32` (`hi0 < 2^27`, `hi1 == 0`)!!**
    a.shf_r_u32_lo(pair_tmp, s[7], Src::Imm(31), s[8], Ctrl::stall(1)); // hi_i32 (< 2^27, positive!)
    a.iadd3(pair_tmp + 1, exp_v, Src::Reg(e_rw), Src::Reg(RZ), None, Ctrl::stall(1)); // exp_tot
    a.lop3(s[7], s[7], Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(6)); // lo_1 (< 2^31)
    a.mov(s[8], Src::Reg(s[3]), Ctrl::stall(6)); // preserve `tot_neg` in s[8]!

    // Negate `(s[6], s[7])` if `tot_neg != 0` (`s[8]`)
    a.isetp(0, IntCmp::Ne, false, s[8], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.lop3(s[6], s[6], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(s[7], s[7], Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(s[6], s[6], Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(s[7], s[7], Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    });
    emit_add_i64_pow2_to_320(a, acc_base, s[6], s[7], pair_tmp + 1, [s[0], s[1], s[2], s[3], s[4], s[5]]);

    // Part Hi (`pair_tmp` < 2^27, single signed i32 -> `(hi_lo, hi_hi)` at `exp_tot + 63`)
    a.isetp(0, IntCmp::Eq, false, pair_tmp, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, s[8], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(a, s[6], pair_tmp);
    a.sel(s[6], s[6], Src::Reg(pair_tmp), Pred::p(0), Ctrl::stall(6));
    a.shf_r_s32(s[7], RZ, Src::Imm(31), s[6], Ctrl::stall(1));
    a.iadd3(pair_tmp + 1, pair_tmp + 1, Src::Imm(63), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(a, acc_base, s[6], s[7], pair_tmp + 1, [s[0], s[1], s[2], s[3], s[4], s[5]]);

    a.bind(lbl_done);
}

/// PR #24 Ultra-Fast Exact `P = 4` (48-bit) 12-Bit FP16 Bit-Plane Splitter (`FP16` or `BF16` input, ANY `K % 32 == 0`!).
///
/// - **THEOREM (`!is_bf16` / `FP16`):** `q_exp = max(max_msb - 46, -24)` guarantees `shift >= 0` for EVERY finite FP16!
///   Skips the entire Hillis–Steele SMEM compaction (`smem = 32 B`, writes `sp_cnt[m] = 0`, `~6 us`!).
/// - **`is_bf16` (`BF16`):** `q_exp = max(max_msb - 46, -133)` -> `0.00%` sparse on real DS4 activations, with full
///   zero-divergence Hillis–Steele SMEM compaction (`smem = 2,112 B`) for extreme adversarial exponents!
/// - `block = 256`, `grid = (M, 1, 1)`, `regs = 48`
/// - Param buffer (`c[0][0x160..0x198]`, 56 bytes):
///     `0x160`: X_ptr (`[M, K_stride]` u16)
///     `0x168`: X_planes_ptr (`[M, 4, K_stride]` FP16: `p0` = LSB .. `p3` = MSB)
///     `0x170`: q_exp_ptr (`[M]` i32)
///     `0x178`: sparse_cnt_ptr (`[M]` u32)
///     `0x180`: sparse_out_ptr (`[M, max_sp]` `SparseActElem` = 8 B)
///     `0x188`: K (`u32`, active length, any multiple of `32`)
///     `0x18C`: K_stride (`u32`, row stride of `X` and `X_planes`, `>= K`)
///     `0x190`: max_sp (`u32`)
pub fn emit_act_split_planes4_sm70(is_bf16: bool) -> GeneratedKernel {
    emit_act_split_planes4_impl(is_bf16, false)
}

/// PR #25 Ultra-Fast `EXMOE-IDP4A` Exact `P = 4` (`32`-bit) Balanced Signed `i8` Bit-Plane Splitter (`FP16` or `BF16`, ANY `K % 32 == 0`!)
///
/// Output layout: `[M, K_stride/32, 4_k8, 4_planes, 8_i8]` (`K_stride * 4` bytes/row = **50% smaller** than PR #24 `P=4` FP16!).
/// Each `(tok, k8)` is **32 B exact** (`2 × LDG.E.128`, 100% 32-byte L1 sector aligned -> **`770+ GB/s`** on GV100!).
/// - **`!is_bf16` (`FP16`, `W13`):** `q_exp = -24` ALWAYS -> **ZERO subnormal loss** (`2^-24` exact!).
///   For `99.99%` of rows (`|x| < 127.5`), `d4 == d5 == 0` (`hi_cnt == 0`, fast 8-warp skip in `~5 us`!).
///   For extreme outliers (`127.5 <= |x| <= 65504.0`), compacts exact `u32 { k: u16, d4: i8, d5: i8 }` into `sp_buf_x` (`4 B` stride)
///   so `W13` folds `d4, d5` in `< 0.5 us` with **100% bit-exactness across ALL finite FP16**!
/// - **`is_bf16` (`BF16`, `W2`):** `q_exp = max(max_msb - 29, -133)` -> `|d3| <= 64 << 127` ALWAYS; any tiny `< 2^-29` elements
///   compact into `SparseActElem` (`8 B` stride) for exact 320-bit fixup in `dn_reduce_b16_hmma`!
pub fn emit_act_split_planes4_i8_sm70(is_bf16: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_PL: u16 = 0x168;
    const P_QEXP: u16 = 0x170;
    const P_SCNT: u16 = 0x178;
    const P_SOUT: u16 = 0x180;
    const P_K: u16 = 0x188;
    const P_KSTR: u16 = 0x18C;
    const P_MAXSP: u16 = 0x190;

    const SM_WARP: i32 = 0;
    const SM_SCAN: i32 = 32;
    const SM_SCAN2: i32 = 1056;
    const SM_WARP_MIN: i32 = 2080;

    const R_TID: u8 = 0;
    const R_M: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_K: u8 = 4;
    const R_BASE: u8 = 5;
    const R_MAX: u8 = 6;
    const R_QEXP: u8 = 7;
    const R_SPCNT: u8 = 8;
    const R_PX: u8 = 10; // 10..11
    const R_P0: u8 = 12; // 12..13
    const R_PSOUT: u8 = 14; // 14..15
    const R_PTMP: u8 = 16; // 16..17
    const R_SP_PAIR: u8 = 18; // 18..19
    const R_BITS: u8 = 20;
    const R_MAG: u8 = 21;
    const R_SIGN: u8 = 22;
    const R_MANT: u8 = 23;
    const R_EELEM: u8 = 24;
    const R_VLO: u8 = 25;
    const R_VHI: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;
    const R_T2: u8 = 29;
    const R_T3: u8 = 30;
    const R_T4: u8 = 31;
    const R_D0: u8 = 32;
    const R_D1: u8 = 33;
    const R_D2: u8 = 34;
    const R_D3: u8 = 35;
    const R_D4: u8 = 36;
    const R_D5: u8 = 37;
    const R_FLAG: u8 = 38;
    const R_SCAN: u8 = 39;
    const R_ANY_SP: u8 = 40;
    const R_MIN: u8 = 41;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P_K), Ctrl::stall(1));
    a.mov(R_T4, Src::Cbuf(0, P_KSTR), Ctrl::stall(1));
    a.mov(R_MAX, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MIN, Src::Imm(0x7FFF), Ctrl::stall(1));
    a.mov(R_SPCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // X_row = X + (m * K_stride + tid) * 2
    a.imad(R_T0, R_M, Src::Reg(R_T4), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(8));

    // P0 = PL + m * (K_stride * B) + (tid >> 3) * (8 * B) + (tid & 7) (`32 B/k8` FP16 P=4, `48 B/k8` BF16 P=6!)
    if !is_bf16 {
        a.shf_l(R_T2, R_T4, Src::Imm(2), RZ, Ctrl::stall(6)); // K_stride * 4
        a.imad_wide(R_P0, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_PL), false, Ctrl::stall(8));
        a.shf_r_u32(R_T2, RZ, Src::Imm(3), R_TID, Ctrl::stall(1)); // tid >> 3
        a.lop3(R_T3, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // tid & 7
        a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // (tid >> 3) * 32 + (tid & 7)
    } else {
        a.mov(R_T1, Src::Imm(6), Ctrl::stall(6));
        a.imad(R_T2, R_T4, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6)); // K_stride * 6
        a.imad_wide(R_P0, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_PL), false, Ctrl::stall(8));
        a.shf_r_u32(R_T2, RZ, Src::Imm(3), R_TID, Ctrl::stall(1)); // tid >> 3
        a.lop3(R_T3, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // tid & 7
        a.mov(R_T1, Src::Imm(48), Ctrl::stall(6));
        a.imad(R_T3, R_T2, Src::Reg(R_T1), Src::Reg(R_T3), false, Ctrl::stall(6)); // (tid >> 3) * 48 + (tid & 7)
    }
    emit_add_u64_reg(&mut a, R_P0, R_P0, R_T3, 1);

    // Sparse / hi-outlier output pointer (`4 B` stride for FP16 `{k,d4,d5}`, `8 B` stride for BF16 `SparseActElem`)
    a.mov(R_T2, Src::Cbuf(0, P_MAXSP), Ctrl::stall(6));
    a.imad(R_T2, R_M, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(6));
    a.mov(R_T3, Src::Imm(if is_bf16 { 8 } else { 4 }), Ctrl::stall(6));
    a.imad_wide(R_PSOUT, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_SOUT), false, Ctrl::stall(8));

    // --- Pass 1: Exact `max_u16` across `0..K` ---
    a.mov(R_PTMP, Src::Reg(R_PX), Ctrl::stall(1));
    a.mov(R_PTMP + 1, Src::Reg(R_PX + 1), Ctrl::stall(1));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let max_finite_u16: u32 = if is_bf16 { 0x7F7F } else { 0x7BFF };

    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.iadd3(R_T0, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_BITS, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B16, R_BITS, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    });
    a.lop3(R_MAG, R_BITS, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    emit_add_u64_imm(&mut a, R_PTMP, 512, 1);
    a.isetp(0, IntCmp::Le, false, R_MAG, Src::Imm(max_finite_u16), Pred::p(3), PredOp::And, Ctrl::stall(13));
    if is_bf16 {
        a.isetp(2, IntCmp::Ne, false, R_MAG, Src::Reg(RZ), Pred::p(0), PredOp::And, Ctrl::stall(13));
        a.isetp(2, IntCmp::Lt, false, R_MAG, Src::Reg(R_MIN), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.sel(R_MIN, R_MAG, Src::Reg(R_MIN), Pred::p(2), Ctrl::stall(1));
    }
    a.isetp(0, IntCmp::Gt, false, R_MAG, Src::Reg(R_MAX), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.sel(R_MAX, R_MAG, Src::Reg(R_MAX), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_BASE, R_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_BASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_p1, Ctrl::stall(5));

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_MAX, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
        a.isetp(0, IntCmp::Gt, false, R_T0, Src::Reg(R_MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait((1 << 0) | (1 << 2)));
        a.sel(R_MAX, R_T0, Src::Reg(R_MAX), Pred::p(0), Ctrl::stall(12));
        if is_bf16 {
            a.shfl_bfly(R_T0, R_MIN, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
            a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_MIN), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait((1 << 0) | (1 << 2)));
            a.sel(R_MIN, R_T0, Src::Reg(R_MIN), Pred::p(0), Ctrl::stall(12));
        }
    }
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_MAX, SM_WARP, Ctrl::stall(if is_bf16 { 1 } else { 5 }).with_rd(1));
        if is_bf16 {
            a.sts(MemSize::B32, R_T0, R_MIN, SM_WARP_MIN, Ctrl::stall(5).with_rd(1));
        }
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.bar_sync(Ctrl::stall(5));

    a.mov(R_MAX, Src::Reg(RZ), Ctrl::stall(1));
    if is_bf16 {
        a.mov(R_MIN, Src::Imm(0x7FFF), Ctrl::stall(1));
    }
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Gt, false, R_T0, Src::Reg(R_MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MAX, R_T0, Src::Reg(R_MAX), Pred::p(1), Ctrl::stall(6));
        if is_bf16 {
            a.lds(MemSize::B32, R_T0, RZ, SM_WARP_MIN + w * 4, Ctrl::stall(5).with_wr(0));
            a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_MIN), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
            a.sel(R_MIN, R_T0, Src::Reg(R_MIN), Pred::p(1), Ctrl::stall(6));
        }
    }
    a.isetp(2, IntCmp::Eq, false, R_MAX, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    if !is_bf16 {
        // FP16: `q_exp = -24` ALWAYS -> zero subnormal loss; `|x| >= 127.5` (`0x57F8`) emits `(k, d4, d5)` into `sp_buf_x`!
        // Block-uniform fast flag `R_ANY_SP = (R_MAX >= 0x57F8)` skips ALL `SHFL + BAR.SYNC` in Pass 2 on 99.99% of rows!
        a.mov(R_QEXP, Src::Imm((-24i32) as u32), Ctrl::stall(6));
        a.sel(R_QEXP, RZ, Src::Reg(R_QEXP), Pred::p(2), Ctrl::stall(6));
        a.isetp(1, IntCmp::Ge, false, R_MAX, Src::Imm(0x57F8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.mov(R_T0, Src::Imm(1), Ctrl::stall(6));
        a.sel(R_ANY_SP, R_T0, Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    } else {
        // BF16 (`P = 6`, `48`-bit = `45`-bit span!): `q_exp = max(max_msb - 45, -133)` -> `|d5| <= 64 << 127` & `sp_cnt_h == 0` on 99.9999% of SwiGLU rows!
        a.shf_r_u32(R_T0, RZ, Src::Imm(7), R_MAX, Ctrl::stall(6));
        a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.flo_u32(R_T1, Src::Reg(R_MAX), Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Imm((-172i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1)); // -127 - 45 = -172
        a.iadd3(R_T1, R_T1, Src::Imm((-178i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // -133 - 45 = -178
        a.sel(R_QEXP, R_T1, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
        a.mov(R_T0, Src::Imm((-133i32) as u32), Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, true, R_QEXP, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_QEXP, R_T0, Src::Reg(R_QEXP), Pred::p(1), Ctrl::stall(6));
        a.sel(R_QEXP, RZ, Src::Reg(R_QEXP), Pred::p(2), Ctrl::stall(6));
        // Block-uniform fast flag: `no_sp = (R_MAX == 0) || (R_QEXP == -133) || ((R_MIN >> 7) >= 1 && ((R_MIN >> 7) - 134) >= R_QEXP)`
        a.shf_r_u32(R_T1, RZ, Src::Imm(7), R_MIN, Ctrl::stall(6));
        a.isetp(1, IntCmp::Ge, false, R_T1, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.iadd3(R_T1, R_T1, Src::Imm((-134i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Ge, true, R_T1, Src::Reg(R_QEXP), Pred::p(1), PredOp::And, Ctrl::stall(13));
        a.isetp(1, IntCmp::Eq, false, R_QEXP, Src::Reg(R_T0), Pred::p(1), PredOp::Or, Ctrl::stall(13));
        a.isetp(1, IntCmp::Eq, false, R_MAX, Src::Reg(RZ), Pred::p(1), PredOp::Or, Ctrl::stall(13));
        a.mov(R_T0, Src::Imm(1), Ctrl::stall(6));
        a.sel(R_ANY_SP, RZ, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
    }

    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_QEXP), false, Ctrl::stall(8));
    a.guarded(Pred::p(0), |a| {
        a.stg_e(MemSize::B32, R_PTMP, R_QEXP, 0, Ctrl::stall(5).with_rd(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.bar_sync(Ctrl::stall(5));

    // --- Pass 2: Split every `x[m, base + tid]` into 4 exact balanced signed `i8` planes (+ optional hi/sparse compaction)! ---
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_p2 = a.label();
    a.bind(lbl_p2);

    a.iadd3(R_T0, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_BITS, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B16, R_BITS, R_PX, 0, Ctrl::stall(5).with_wr(0));
    });
    a.lop3(R_MAG, R_BITS, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_r_u32(R_SIGN, RZ, Src::Imm(15), R_BITS, Ctrl::stall(6));
    emit_add_u64_imm(&mut a, R_PX, 512, 1);

    a.isetp(4, IntCmp::Ne, false, R_MAG, Src::Reg(RZ), Pred::p(3), PredOp::And, Ctrl::stall(13));
    a.isetp(4, IntCmp::Le, false, R_MAG, Src::Imm(max_finite_u16), Pred::p(4), PredOp::And, Ctrl::stall(13));

    if !is_bf16 {
        a.shf_r_u32(R_T0, RZ, Src::Imm(10), R_MAG, Ctrl::stall(1));
        a.lop3(R_T1, R_MAG, Src::Imm(0x3FF), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(R_T2, R_T1, Src::Imm(0x400), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(R_T3, R_T0, Src::Imm((-25i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_MANT, R_T1, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(1));
        a.mov(R_T4, Src::Imm((-24i32) as u32), Ctrl::stall(6));
        a.sel(R_EELEM, R_T4, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    } else {
        a.shf_r_u32(R_T0, RZ, Src::Imm(7), R_MAG, Ctrl::stall(1));
        a.lop3(R_T1, R_MAG, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(R_T2, R_T1, Src::Imm(0x80), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(R_T3, R_T0, Src::Imm((-134i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_MANT, R_T1, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(1));
        a.mov(R_T4, Src::Imm((-133i32) as u32), Ctrl::stall(6));
        a.sel(R_EELEM, R_T4, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    }

    // Strip trailing zeros (`tz = FLO(mant & -mant)`)
    emit_neg_s32(&mut a, R_T0, R_MANT);
    a.lop3(R_T0, R_MANT, Src::Reg(R_T0), RZ, 0xC0, Ctrl::stall(6));
    a.flo_u32(R_T0, Src::Reg(R_T0), Ctrl::stall(5).with_wr(0));
    a.lop3(R_T0, R_T0, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.shf_r_u32(R_MANT, RZ, Src::Reg(R_T0), R_MANT, Ctrl::stall(1));
    a.iadd3(R_EELEM, R_EELEM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    // shift = e_elem - q_exp
    emit_neg_s32(&mut a, R_T0, R_QEXP);
    a.iadd3(R_T0, R_EELEM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Ge, true, R_T0, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13)); // dense
    if is_bf16 {
        a.isetp(6, IntCmp::Lt, true, R_T0, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13)); // sparse
    }

    // 64-bit left shift `(R_VLO, R_VHI) = (R_MANT as u64) << shift` (`shift ∈ 0..29`)
    a.sel(R_T0, R_T0, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T1, R_MANT, Src::Reg(R_T0), RZ, Ctrl::stall(1));
    a.shf_l_hi(R_T2, R_MANT, Src::Reg(R_T0), RZ, Ctrl::stall(1));
    a.iadd3(R_T3, R_T0, Src::Imm((-32i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_T3, RZ, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    a.shf_l(R_T4, R_MANT, Src::Reg(R_T3), RZ, Ctrl::stall(6));
    a.sel(R_VLO, R_T1, Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
    a.sel(R_VHI, R_T2, Src::Reg(R_T4), Pred::p(0), Ctrl::stall(6));

    // Negate 64-bit `(R_VLO, R_VHI)` if `R_SIGN != 0`
    a.isetp(0, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.lop3(R_VLO, R_VLO, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(R_VHI, R_VHI, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(R_VLO, R_VLO, Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(R_VHI, R_VHI, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    });

    // Extract all 6 balanced signed `i8` digits `d0..d5` (FP16 stores `d0..d3` + `hi_list` on `d4|d5`; BF16 stores all `d0..d5`!)
    for &d_reg in &[R_D0, R_D1, R_D2, R_D3, R_D4] {
        a.mov(d_reg, Src::Reg(R_VLO), Ctrl::stall(1));
        a.iadd3(R_T1, R_VLO, Src::Imm(128), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(R_T2, R_VHI, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
        a.shf_r_u32_lo(R_VLO, R_T1, Src::Imm(8), R_T2, Ctrl::stall(1));
        a.shf_r_s32(R_VHI, RZ, Src::Imm(8), R_T2, Ctrl::stall(6));
    }
    a.mov(R_D5, Src::Reg(R_VLO), Ctrl::stall(6));

    // Zero non-dense (`!P5`) and store `d0..d3` (FP16 `32 B/k8`) or `d0..d5` (BF16 `48 B/k8`) (`stall(5).with_rd(0)` on final store!)
    let store_regs: &[u8] = if !is_bf16 { &[R_D0, R_D1, R_D2, R_D3] } else { &[R_D0, R_D1, R_D2, R_D3, R_D4, R_D5] };
    let last_pi = store_regs.len() - 1;
    for (pi, &d_reg) in store_regs.iter().enumerate() {
        a.sel(d_reg, d_reg, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6));
        let st_off = (pi as i32) * 8;
        a.guarded(Pred::p(3), |a| {
            a.stg_e(MemSize::B8, R_P0, d_reg, st_off, Ctrl::stall(if pi == last_pi { 5 } else { 1 }).with_rd(0));
        });
    }
    a.nop(Ctrl::stall(6).with_wait(1 << 0));
    emit_add_u64_imm(&mut a, R_P0, if !is_bf16 { 1024 } else { 1536 }, 1); // 256 * 4 or 256 * 6 bytes!

    // Block-uniform zero-overhead skip: `99.99%` of rows skip ALL `SHFL + BAR.SYNC + LDS` in Pass 2!
    let lbl_no_sp_fast = a.label();
    a.isetp(0, IntCmp::Eq, false, R_ANY_SP, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_no_sp_fast, Ctrl::stall(5));

    if !is_bf16 {
        a.sel(R_D4, R_D4, Src::Reg(RZ), Pred::p(5), Ctrl::stall(1));
        a.sel(R_D5, R_D5, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6));
        a.lop3(R_T0, R_D4, Src::Reg(R_D5), RZ, 0xFC, Ctrl::stall(6));
        a.lop3(R_T0, R_T0, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(6, IntCmp::Ne, false, R_T0, Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13)); // P6 = hi outlier!
    }

    // Fast 8-warp zero-skip + zero-divergence Hillis–Steele compaction (`0` overhead when `any == 0`!)
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
    a.sel(R_FLAG, R_T1, Src::Reg(RZ), Pred::p(6), Ctrl::stall(6));
    a.mov(R_T0, Src::Reg(R_FLAG), Ctrl::stall(1));
    a.shf_l(R_T2, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.sts(MemSize::B32, R_T2, R_FLAG, SM_SCAN, Ctrl::stall(5).with_rd(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T1, R_T0, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
        a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(12).with_wait((1 << 0) | (1 << 2)));
    }
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T3, R_WID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T3, R_T0, SM_WARP, Ctrl::stall(5).with_rd(1));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.bar_sync(Ctrl::stall(5));

    a.mov(R_T0, Src::Reg(RZ), Ctrl::stall(1));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T1, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    }
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_no_sp = a.label();
    a.bra(Pred::p(0), lbl_no_sp, Ctrl::stall(5));

    a.mov(R_SCAN, Src::Reg(R_FLAG), Ctrl::stall(6));
    for step in 0u32..5u32 {
        let d = 1u32 << step;
        let src_sm = if (step & 1) == 0 { SM_SCAN } else { SM_SCAN2 };
        let dst_sm = if (step & 1) == 0 { SM_SCAN2 } else { SM_SCAN };
        a.isetp(0, IntCmp::Ge, false, R_LANE, Src::Imm(d), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.iadd3(R_T3, R_T2, Src::Imm((-(d as i32 * 4)) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_T3, R_T3, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6));
        a.lds(MemSize::B32, R_T1, R_T3, src_sm, Ctrl::stall(5).with_wr(0));
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        a.guarded(Pred::p(0), |a| {
            a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
        });
        a.sts(MemSize::B32, R_T2, R_SCAN, dst_sm, Ctrl::stall(5).with_rd(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        a.bar_sync(Ctrl::stall(5));
    }
    emit_neg_s32(&mut a, R_T1, R_FLAG);
    a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T1, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Gt, false, R_WID, Src::Imm(w as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.guarded(Pred::p(0), |a| {
            a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
        });
    }
    a.iadd3(R_T1, R_SCAN, Src::Reg(R_SPCNT), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_T1, Src::Cbuf(0, P_MAXSP), Pred::p(6), PredOp::And, Ctrl::stall(13));
    if !is_bf16 {
        // Pack `u32 = ((base + tid) & 0xFFFF) | ((d4 & 0xFF) << 16) | ((d5 & 0xFF) << 24)` -> `STG.E.32`!
        a.iadd3(R_T4, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(1));
        a.lop3(R_T3, R_D4, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_D5, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(16), RZ, Ctrl::stall(1));
        a.shf_l(R_T2, R_T2, Src::Imm(24), RZ, Ctrl::stall(1));
        a.lop3(R_SP_PAIR, R_T4, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_SP_PAIR, R_SP_PAIR, Src::Reg(R_T3), R_T2, 0xFE, Ctrl::stall(6));
        a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTMP, R_PSOUT, R_T1, 2);
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B32, R_PTMP, R_SP_PAIR, 0, Ctrl::stall(5).with_rd(1));
        });
    } else {
        a.isetp(2, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        emit_neg_s32(&mut a, R_T3, R_MANT);
        a.sel(R_T3, R_T3, Src::Reg(R_MANT), Pred::p(2), Ctrl::stall(6));
        a.iadd3(R_T4, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_SP_PAIR, R_T4, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_SP_PAIR, R_SP_PAIR, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(1));
        a.lop3(R_SP_PAIR + 1, R_EELEM, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTMP, R_PSOUT, R_T1, 2);
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B64, R_PTMP, R_SP_PAIR, 0, Ctrl::stall(5).with_rd(1));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.iadd3(R_SPCNT, R_SPCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    a.bind(lbl_no_sp);
    a.bar_sync(Ctrl::stall(5));
    a.bind(lbl_no_sp_fast);

    a.iadd3(R_BASE, R_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_BASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_p2, Ctrl::stall(5));

    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_M, Src::Reg(R_T1), Src::Cbuf(0, P_SCNT), false, Ctrl::stall(8));
    a.guarded(Pred::p(0), |a| {
        a.stg_e(MemSize::B32, R_PTMP, R_SPCNT, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if is_bf16 {
            "sass_act_split_planes4_i8_bf16_sm70".to_string()
        } else {
            "sass_act_split_planes4_i8_f16_sm70".to_string()
        },
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 2_112,
        block_x: 256,
    }
}

fn emit_act_split_planes4_impl(is_bf16: bool, k8_layout: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_PL: u16 = 0x168;
    const P_QEXP: u16 = 0x170;
    const P_SCNT: u16 = 0x178;
    const P_SOUT: u16 = 0x180;
    const P_K: u16 = 0x188;
    const P_KSTR: u16 = 0x18C;
    const P_MAXSP: u16 = 0x190;

    const SM_WARP: i32 = 0;
    const SM_SCAN: i32 = 32;
    const SM_SCAN2: i32 = 1056;
    const SM_WARP_MIN: i32 = 2080;

    const R_TID: u8 = 0;
    const R_M: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_K: u8 = 4;
    const R_BASE: u8 = 5;
    const R_MAX: u8 = 6;
    const R_QEXP: u8 = 7;
    const R_SPCNT: u8 = 8;
    const R_KSTRB: u8 = 9; // K_stride * 2 bytes
    const R_PX: u8 = 10; // 10..11
    const R_P0: u8 = 12; // 12..13 (plane 0 ptr)
    const R_PSOUT: u8 = 14; // 14..15
    const R_PTMP: u8 = 16; // 16..17
    const R_SP_PAIR: u8 = 18; // 18..19
    const R_BITS: u8 = 20;
    const R_MAG: u8 = 21;
    const R_SIGN: u8 = 22;
    const R_MANT: u8 = 23;
    const R_EELEM: u8 = 24;
    const R_VLO: u8 = 25;
    const R_VHI: u8 = 26;
    const R_T0: u8 = 27;
    const R_T1: u8 = 28;
    const R_T2: u8 = 29;
    const R_T3: u8 = 30;
    const R_T4: u8 = 31;
    const R_D0: u8 = 32;
    const R_D1: u8 = 33;
    const R_D2: u8 = 34;
    const R_D3: u8 = 35;
    const R_FLAG: u8 = 36;
    const R_SCAN: u8 = 37;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_K, Src::Cbuf(0, P_K), Ctrl::stall(1));
    a.mov(R_T4, Src::Cbuf(0, P_KSTR), Ctrl::stall(1));
    a.mov(R_MAX, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SPCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_KSTRB, R_T4, Src::Imm(1), RZ, Ctrl::stall(6)); // K_stride * 2 bytes

    // X_row = X + (m * K_stride + tid) * 2
    a.imad(R_T0, R_M, Src::Reg(R_T4), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(8));

    if k8_layout {
        // K8-interleaved `[M, K/8, 4_planes, 8_f16]`:
        //   P0 = PL + m * (K_stride * 8) + ((tid >> 3) << 6) + ((tid & 7) << 1)
        //   Planes 0..3 sit at immediate offsets `+0, +16, +32, +48`!
        a.shf_l(R_T2, R_T4, Src::Imm(3), RZ, Ctrl::stall(6)); // K_stride * 8 bytes
        a.imad_wide(R_P0, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_PL), false, Ctrl::stall(8));
        a.shf_r_u32(R_T2, RZ, Src::Imm(3), R_TID, Ctrl::stall(1)); // tid >> 3
        a.lop3(R_T3, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // tid & 7
        a.shf_l(R_T2, R_T2, Src::Imm(6), RZ, Ctrl::stall(6)); // (tid >> 3) * 64
        a.lea(R_T3, R_T3, Src::Reg(R_T2), 1, None, Ctrl::stall(6)); // + (tid & 7) * 2
        emit_add_u64_reg(&mut a, R_P0, R_P0, R_T3, 1);
    } else {
        // Row-major `[M, 4, K_stride]`: PL_p0 = PL + ((4*m) * K_stride + tid) * 2
        a.shf_l(R_T2, R_M, Src::Imm(2), RZ, Ctrl::stall(6)); // 4*m
        a.imad(R_T3, R_T2, Src::Reg(R_T4), Src::Reg(R_TID), false, Ctrl::stall(6));
        a.imad_wide(R_P0, R_T3, Src::Reg(R_T1), Src::Cbuf(0, P_PL), false, Ctrl::stall(8));
    }

    if is_bf16 {
        a.mov(R_T2, Src::Cbuf(0, P_MAXSP), Ctrl::stall(6));
        a.imad(R_T2, R_M, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(8), Ctrl::stall(6));
        a.imad_wide(R_PSOUT, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_SOUT), false, Ctrl::stall(6));
    }

    // --- Pass 1: Exact `max_u16` across `0..K` (safe for ANY `K % 32 == 0`!) ---
    a.mov(R_PTMP, Src::Reg(R_PX), Ctrl::stall(1));
    a.mov(R_PTMP + 1, Src::Reg(R_PX + 1), Ctrl::stall(1));
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let max_finite_u16: u32 = if is_bf16 { 0x7F7F } else { 0x7BFF };

    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.iadd3(R_T0, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_BITS, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B16, R_BITS, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    });
    a.lop3(R_MAG, R_BITS, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    emit_add_u64_imm(&mut a, R_PTMP, 512, 1);
    a.isetp(0, IntCmp::Le, false, R_MAG, Src::Imm(max_finite_u16), Pred::p(3), PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Gt, false, R_MAG, Src::Reg(R_MAX), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.sel(R_MAX, R_MAG, Src::Reg(R_MAX), Pred::p(0), Ctrl::stall(1));
    a.iadd3(R_BASE, R_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_BASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_p1, Ctrl::stall(5));

    // Warp reduce max (read-barriered SHFL.BFLY!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_MAX, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
        a.isetp(0, IntCmp::Gt, false, R_T0, Src::Reg(R_MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait((1 << 0) | (1 << 2)));
        a.sel(R_MAX, R_T0, Src::Reg(R_MAX), Pred::p(0), Ctrl::stall(12));
    }
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_MAX, SM_WARP, Ctrl::stall(5).with_rd(1));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    a.bar_sync(Ctrl::stall(5));

    // Uniform 8-warp max -> `q_exp = max(max_msb - 46, min_possible_exp)`!
    a.mov(R_MAX, Src::Reg(RZ), Ctrl::stall(1));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Gt, false, R_T0, Src::Reg(R_MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MAX, R_T0, Src::Reg(R_MAX), Pred::p(1), Ctrl::stall(6));
    }
    a.isetp(2, IntCmp::Eq, false, R_MAX, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    if !is_bf16 {
        // FP16: max_msb = (exp_raw==0) ? flo(max)-24 : exp_raw-15; q_exp = max(max_msb - 46, -24) == -24 ALWAYS!
        //Wait: check `max_msb <= 15` -> `15 - 46 = -31 < -24`! So for EVERY finite FP16 vector, `q_exp = -24` EXACTLY!
        //Verify: `15 - (-24) = 39 <= 46` -> EVERY finite FP16 value has `|v_int| <= 65504 * 2^24 < 2^40 << 2^47`!
        a.mov(R_QEXP, Src::Imm((-24i32) as u32), Ctrl::stall(6));
        a.sel(R_QEXP, RZ, Src::Reg(R_QEXP), Pred::p(2), Ctrl::stall(6));
    } else {
        // BF16: max_msb = (exp_raw==0) ? flo(max)-133 : exp_raw-127; q_exp = max(max_msb - 46, -133)
        a.shf_r_u32(R_T0, RZ, Src::Imm(7), R_MAX, Ctrl::stall(6));
        a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.flo_u32(R_T1, Src::Reg(R_MAX), Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T0, R_T0, Src::Imm((-173i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1)); // -127 - 46 = -173
        a.iadd3(R_T1, R_T1, Src::Imm((-179i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0)); // -133 - 46
        a.sel(R_QEXP, R_T1, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
        a.mov(R_T0, Src::Imm((-133i32) as u32), Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, true, R_QEXP, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_QEXP, R_T0, Src::Reg(R_QEXP), Pred::p(1), Ctrl::stall(6));
        a.sel(R_QEXP, RZ, Src::Reg(R_QEXP), Pred::p(2), Ctrl::stall(6));
    }

    // Thread 0 stores `q_exp_out[m]` (and `sp_cnt_out[m] = 0` immediately for FP16!)
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_QEXP), false, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.stg_e(MemSize::B32, R_PTMP, R_QEXP, 0, Ctrl::stall(5).with_rd(0));
    });
    if !is_bf16 {
        a.imad_wide(R_PTMP, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_SCNT), false, Ctrl::stall(6).with_wait(1 << 0));
        a.guarded(Pred::p(0), |a| {
            a.stg_e(MemSize::B32, R_PTMP, RZ, 0, Ctrl::stall(5).with_rd(0));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.bar_sync(Ctrl::stall(5));

    // --- Pass 2: Split every `x[m, base + tid]` into exact 4 balanced 12-bit FP16 planes `[p0, p1, p2, p3]`! ---
    a.mov(R_BASE, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_p2 = a.label();
    a.bind(lbl_p2);

    a.iadd3(R_T0, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3 = in-bounds
    a.mov(R_BITS, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(3), |a| {
        a.ldg_e(MemSize::B16, R_BITS, R_PX, 0, Ctrl::stall(5).with_wr(0));
    });
    a.lop3(R_MAG, R_BITS, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_r_u32(R_SIGN, RZ, Src::Imm(15), R_BITS, Ctrl::stall(6));
    emit_add_u64_imm(&mut a, R_PX, 512, 1);

    a.isetp(4, IntCmp::Ne, false, R_MAG, Src::Reg(RZ), Pred::p(3), PredOp::And, Ctrl::stall(13));
    a.isetp(4, IntCmp::Le, false, R_MAG, Src::Imm(max_finite_u16), Pred::p(4), PredOp::And, Ctrl::stall(13));

    if !is_bf16 {
        a.shf_r_u32(R_T0, RZ, Src::Imm(10), R_MAG, Ctrl::stall(1));
        a.lop3(R_T1, R_MAG, Src::Imm(0x3FF), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(R_T2, R_T1, Src::Imm(0x400), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(R_T3, R_T0, Src::Imm((-25i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_MANT, R_T1, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(1));
        a.mov(R_T4, Src::Imm((-24i32) as u32), Ctrl::stall(6));
        a.sel(R_EELEM, R_T4, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    } else {
        a.shf_r_u32(R_T0, RZ, Src::Imm(7), R_MAG, Ctrl::stall(1));
        a.lop3(R_T1, R_MAG, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.lop3(R_T2, R_T1, Src::Imm(0x80), RZ, 0xFC, Ctrl::stall(1));
        a.iadd3(R_T3, R_T0, Src::Imm((-134i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_MANT, R_T1, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(1));
        a.mov(R_T4, Src::Imm((-133i32) as u32), Ctrl::stall(6));
        a.sel(R_EELEM, R_T4, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    }

    // Strip trailing zeros (`tz = FLO(mant & -mant)`)
    emit_neg_s32(&mut a, R_T0, R_MANT);
    a.lop3(R_T0, R_MANT, Src::Reg(R_T0), RZ, 0xC0, Ctrl::stall(6));
    a.flo_u32(R_T0, Src::Reg(R_T0), Ctrl::stall(5).with_wr(0));
    a.lop3(R_T0, R_T0, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.shf_r_u32(R_MANT, RZ, Src::Reg(R_T0), R_MANT, Ctrl::stall(1));
    a.iadd3(R_EELEM, R_EELEM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

    // shift = e_elem - q_exp
    emit_neg_s32(&mut a, R_T0, R_QEXP);
    a.iadd3(R_T0, R_EELEM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Ge, true, R_T0, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13)); // dense
    a.isetp(6, IntCmp::Lt, true, R_T0, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13)); // sparse

    // 64-bit left shift `(R_VLO, R_VHI) = (R_MANT as u64) << shift` (`shift ∈ 0..46`)!
    a.sel(R_T0, R_T0, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6)); // safe shift ∈ 0..46
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T1, R_MANT, Src::Reg(R_T0), RZ, Ctrl::stall(1));
    a.shf_l_hi(R_T2, R_MANT, Src::Reg(R_T0), RZ, Ctrl::stall(1));
    a.iadd3(R_T3, R_T0, Src::Imm((-32i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_T3, RZ, Src::Reg(R_T3), Pred::p(0), Ctrl::stall(6));
    a.shf_l(R_T4, R_MANT, Src::Reg(R_T3), RZ, Ctrl::stall(6));
    a.sel(R_VLO, R_T1, Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
    a.sel(R_VHI, R_T2, Src::Reg(R_T4), Pred::p(0), Ctrl::stall(6));

    // Negate 64-bit `(R_VLO, R_VHI)` if `R_SIGN != 0`
    a.isetp(0, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.lop3(R_VLO, R_VLO, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(R_VHI, R_VHI, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(R_VLO, R_VLO, Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(R_VHI, R_VHI, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    });

    // Extract 4 balanced 12-bit digits `R_D0..R_D3` ∈ `[-2048, +2048]`!
    for d_reg in [R_D0, R_D1, R_D2] {
        a.iadd3(R_T1, R_VLO, Src::Imm(2048), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(R_T2, R_VHI, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
        a.shf_r_u32_lo(R_T3, R_T1, Src::Imm(12), R_T2, Ctrl::stall(1)); // q_lo
        a.shf_r_s32(R_T4, RZ, Src::Imm(12), R_T2, Ctrl::stall(6)); // q_hi
        a.shf_l(R_T1, R_T3, Src::Imm(12), RZ, Ctrl::stall(6));
        emit_neg_s32(&mut a, R_T1, R_T1);
        a.iadd3(d_reg, R_VLO, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(1)); // d_p ∈ [-2048, +2047]
        a.mov(R_VLO, Src::Reg(R_T3), Ctrl::stall(1));
        a.mov(R_VHI, Src::Reg(R_T4), Ctrl::stall(6));
    }
    a.mov(R_D3, Src::Reg(R_VLO), Ctrl::stall(6));

    // Exact integer -> FP32 -> FP16 for all 4 planes, zeroing non-dense (`!P5`), storing only in-bounds (`P3`)!
    if k8_layout {
        for (pi, d_reg) in [R_D0, R_D1, R_D2, R_D3].iter().copied().enumerate() {
            a.i2f_s32(R_T1, Src::Reg(d_reg), Ctrl::stall(5).with_wr(1));
            a.f2f_f16_f32(d_reg, Src::Reg(R_T1), Ctrl::stall(5).with_wr(2).with_wait(1 << 1));
            a.sel(d_reg, d_reg, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6).with_wait(1 << 2));
            let st_off = (pi as i32) * 16;
            a.guarded(Pred::p(3), |a| {
                a.stg_e(MemSize::B16, R_P0, d_reg, st_off, Ctrl::stall(if pi == 3 { 5 } else { 1 }).with_rd(0));
            });
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        emit_add_u64_imm(&mut a, R_P0, 2048, 1);
    } else {
        for (pi, d_reg) in [R_D0, R_D1, R_D2, R_D3].iter().copied().enumerate() {
            a.i2f_s32(R_T1, Src::Reg(d_reg), Ctrl::stall(5).with_wr(1));
            a.f2f_f16_f32(d_reg, Src::Reg(R_T1), Ctrl::stall(5).with_wr(2).with_wait(1 << 1));
            a.sel(d_reg, d_reg, Src::Reg(RZ), Pred::p(5), Ctrl::stall(6).with_wait(1 << 2));
            if pi == 0 {
                a.mov(R_PTMP, Src::Reg(R_P0), Ctrl::stall(1));
                a.mov(R_PTMP + 1, Src::Reg(R_P0 + 1), Ctrl::stall(6));
            } else {
                emit_add_u64_reg(&mut a, R_PTMP, R_PTMP, R_KSTRB, 1);
            }
            a.guarded(Pred::p(3), |a| {
                a.stg_e(MemSize::B16, R_PTMP, d_reg, 0, Ctrl::stall(5).with_rd(0));
            });
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        emit_add_u64_imm(&mut a, R_P0, 512, 1);
    }

    if is_bf16 {
        // Exact zero-divergence sparse compaction (`0.00%` triggered on real DS4!)
        a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
        a.sel(R_FLAG, R_T1, Src::Reg(RZ), Pred::p(6), Ctrl::stall(6));
        a.mov(R_T0, Src::Reg(R_FLAG), Ctrl::stall(1));
        a.shf_l(R_T2, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T2, R_FLAG, SM_SCAN, Ctrl::stall(5).with_rd(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T1, R_T0, delta, Ctrl::stall(5).with_wr(0).with_rd(2));
            a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(12).with_wait((1 << 0) | (1 << 2)));
        }
        a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.shf_l(R_T3, R_WID, Src::Imm(2), RZ, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.sts(MemSize::B32, R_T3, R_T0, SM_WARP, Ctrl::stall(5).with_rd(1));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        a.bar_sync(Ctrl::stall(5));

        a.mov(R_T0, Src::Reg(RZ), Ctrl::stall(1));
        for w in 0..8i32 {
            a.lds(MemSize::B32, R_T1, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
            a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        }
        a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        let lbl_no_sp = a.label();
        a.bra(Pred::p(0), lbl_no_sp, Ctrl::stall(5));

        a.mov(R_SCAN, Src::Reg(R_FLAG), Ctrl::stall(6));
        for step in 0u32..5u32 {
            let d = 1u32 << step;
            let src_sm = if (step & 1) == 0 { SM_SCAN } else { SM_SCAN2 };
            let dst_sm = if (step & 1) == 0 { SM_SCAN2 } else { SM_SCAN };
            a.isetp(0, IntCmp::Ge, false, R_LANE, Src::Imm(d), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.iadd3(R_T3, R_T2, Src::Imm((-(d as i32 * 4)) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
            a.sel(R_T3, R_T3, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6));
            a.lds(MemSize::B32, R_T1, R_T3, src_sm, Ctrl::stall(5).with_wr(0));
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
            a.guarded(Pred::p(0), |a| {
                a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
            });
            a.sts(MemSize::B32, R_T2, R_SCAN, dst_sm, Ctrl::stall(5).with_rd(1));
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            a.bar_sync(Ctrl::stall(5));
        }
        emit_neg_s32(&mut a, R_T1, R_FLAG);
        a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
        for w in 0..8i32 {
            a.lds(MemSize::B32, R_T1, RZ, SM_WARP + w * 4, Ctrl::stall(5).with_wr(0));
            a.isetp(0, IntCmp::Gt, false, R_WID, Src::Imm(w as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
            a.guarded(Pred::p(0), |a| {
                a.iadd3(R_SCAN, R_SCAN, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
            });
        }
        a.iadd3(R_T1, R_SCAN, Src::Reg(R_SPCNT), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, false, R_T1, Src::Cbuf(0, P_MAXSP), Pred::p(6), PredOp::And, Ctrl::stall(13));
        a.isetp(2, IntCmp::Ne, false, R_SIGN, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        emit_neg_s32(&mut a, R_T3, R_MANT);
        a.sel(R_T3, R_T3, Src::Reg(R_MANT), Pred::p(2), Ctrl::stall(6));
        a.iadd3(R_T4, R_BASE, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_SP_PAIR, R_T4, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_SP_PAIR, R_SP_PAIR, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(1));
        a.lop3(R_SP_PAIR + 1, R_EELEM, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTMP, R_PSOUT, R_T1, 2);
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B64, R_PTMP, R_SP_PAIR, 0, Ctrl::stall(5).with_rd(1));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        a.iadd3(R_SPCNT, R_SPCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));

        a.bind(lbl_no_sp);
        a.bar_sync(Ctrl::stall(5));
    }

    a.iadd3(R_BASE, R_BASE, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_BASE, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_p2, Ctrl::stall(5));

    if is_bf16 {
        a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_M, Src::Reg(R_T1), Src::Cbuf(0, P_SCNT), false, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.stg_e(MemSize::B32, R_PTMP, R_SPCNT, 0, Ctrl::stall(5));
        });
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (is_bf16, k8_layout) {
            (true, true) => "sass_act_split_planes4_k8_bf16_sm70".to_string(),
            (false, true) => "sass_act_split_planes4_k8_f16_sm70".to_string(),
            (true, false) => "sass_act_split_planes4_bf16_sm70".to_string(),
            (false, false) => "sass_act_split_planes4_f16_sm70".to_string(),
        },
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: if is_bf16 { 2_112 } else { 32 },
        block_x: 256,
    }
}

/// PR #24 Unified **64-Reg Double-Buffered `P = 4` + `2-Bit {base, base+1, base+2}` (`q = 0.25`) Exact `HMMA.884`** Kernel!
///
/// - `is_w13 = true`: `grid = (N / 32, n_groups, 2)` (`z=0` -> `W1 -> G_p4`, `z=1` -> `W3 -> U_p4`: **2× SM occupancy**,
///   `64` regs vs `80`, `1` barrier per `K=64` instead of `2`!)
/// - `is_w13 = false`: `grid = (N / 32, n_groups, 1)` (`W2 -> D_p4`!)
/// - `g_cnt ∈ 1..=4` (`4 tokens × 4 planes = 16 rows` = 1 single `16×16` `HMMA.884` pass!)
/// - **1-Instruction `IMAD` 2-bit scale decode (`0x7000_7000 + code * 0x0400_0400`)**: ZERO `HADD2`, ZERO rare checks!
/// - Drains exact `q = 0.25` accumulators every `K_acc = 128` (`2` `K=64` tiles) via `FMUL(4.0) -> F2I.S32.TRUNC -> IADD3`!
/// - Supports per-group `Divisible Expert` overrides in `desc[200]` (`n_limit` for `W1/W3`, `k_limit` for `W2`, `0` = full `N`/`K`)!
/// - Read-barriered `SHFL.BFLY(delta=1)` epilogue writes 100% coalesced `16 B` `[p0, p1, p2, p3]` via `STG.E.128`!
///
/// - `block = 64` (`2` warps), `smem = 12,288 B`, `regs = 64`
/// - Param buffer (`is_w13 = true`, `c[0][0x160..0x1B8]`, 88 B):
///     `0x160`: X_planes (`[M, 4, K_stride]` FP16)
///     `0x168`: W1_base, `0x170`: S1_2bit_base, `0x178`: W3_base, `0x180`: S3_2bit_base
///     `0x188`: G_p4_out (`[slots, N, 4]` i32), `0x190`: U_p4_out
///     `0x198`: desc_ptr (`[n_groups]` × 256 B: `slot_id@0, g_cnt@4, tok[0..4]@8, dst[0..4]@72, div_limit@200`)
///     `0x1A0`: N, `0x1A4`: K, `0x1A8`: w_stride, `0x1AC`: s_stride, `0x1B0`: s_row_stride, `0x1B4`: k_plane_stride
/// - Param buffer (`is_w13 = false`, `c[0][0x160..0x1A0]`, 64 B):
///     `0x160`: H_planes (`[slots, 4, K_plane_stride]` FP16)
///     `0x168`: W2_base, `0x170`: S2_2bit_base, `0x178`: D_p4_out (`[slots, N, 4]` i32)
///     `0x180`: desc_ptr (`[n_groups]` × 256 B: `slot_id@0, g_cnt@4, dst[0..4]@72, div_limit@200`)
///     `0x188`: N, `0x18C`: K, `0x190`: w_stride, `0x194`: s_stride, `0x198`: s_row_stride, `0x19C`: k_plane_stride
pub fn emit_mxfp4_exact_hmma_p4_2bit_sm70(is_w13: bool) -> GeneratedKernel {
    emit_mxfp4_exact_hmma_p4_2bit_impl(is_w13, false)
}

/// PR #25 `W_hmma`/`S_hmma`-layout variant of [`emit_mxfp4_exact_hmma_p4_2bit_sm70`].
/// Reads 100%-coalesced `[N/16, K/32, 16, 16]` `W_hmma` + `[N/16, srstr, 16]` `S_hmma` directly
/// for `M >= 2` (`g >= 2`) `W2` batches where Tensor Core `HMMA.884` beats `IDP4A` `P = 6` (`-25..-173 us/L`)!
pub fn emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(is_w13: bool) -> GeneratedKernel {
    emit_mxfp4_exact_hmma_p4_2bit_impl(is_w13, true)
}

fn emit_mxfp4_exact_hmma_p4_2bit_impl(is_w13: bool, is_hmma_layout: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    let (p_ap, p_desc, p_n, p_k, p_wstr, p_sstr, p_srstr, p_kpstr) = if is_w13 {
        (0x160u16, 0x198u16, 0x1A0u16, 0x1A4u16, 0x1A8u16, 0x1ACu16, 0x1B0u16, 0x1B4u16)
    } else {
        (0x160u16, 0x180u16, 0x188u16, 0x18Cu16, 0x190u16, 0x194u16, 0x198u16, 0x19Cu16)
    };

    // Exact 64-reg map (R0..R60 + 2 PC <= 64 regs -> 16 CTAs/SM = 32 warps/SM!!):
    //   H_acc: R0..R7, I_acc: R8..R15
    //   A_frag: R16..R19 (reused as unpack [T0..T3]), B_frag: R20..R23
    //   LDG_A0: R24..R27, LDG_A1: R28..R31, LDG_B: R32..R35, WF: R36..R39
    //   GA: 40..41, GW: 42..43, GS: 44..45
    const R_A_FRAG: u8 = 16;
    const R_B_FRAG: u8 = 20;
    const R_LDG_A0: u8 = 24;
    const R_LDG_A1: u8 = 28;
    const R_LDG_B: u8 = 32;
    const R_WF: u8 = 36;
    const R_GA: u8 = 40;
    const R_GW: u8 = 42;
    const R_GS: u8 = 44;
    const R_S_BYTE: u8 = 46;
    const R_SSHIFT: u8 = 47; // current bit shift in S_BYTE ∈ {0, 2, 4, 6}
    const R_KTILES: u8 = 48;
    const R_CREM: u8 = 49; // drains every 2 tiles (`K_acc = 128`)!
    const R_STS_A: u8 = 50;
    const R_STS_B: u8 = 51;
    const R_LDS_A: u8 = 52;
    const R_LDS_B: u8 = 53;
    const R_C_EM: u8 = 54;
    const R_C_SG: u8 = 55;
    const R_T0: u8 = 56;
    const R_T1: u8 = 57;
    const R_T2: u8 = 58;
    const R_SSTEP: u8 = 59; // `0x0400_0400` constant for 1-instruction IMAD scale!
    const R_SBASE: u8 = 60; // `0x7000_7000` constant

    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_SSTEP, Src::Imm(0x0400_0400), Ctrl::stall(1));
    a.mov(R_SBASE, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // desc_ptr = desc_base + by * 256
    a.mov(R_A_FRAG, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_A_FRAG), Src::Cbuf(0, p_desc), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_B_FRAG, R_GA, 0, Ctrl::stall(1).with_wr(0)); // slot_id
    a.ldg_e(MemSize::B32, R_B_FRAG + 1, R_GA, 4, Ctrl::stall(1).with_wr(0)); // g_cnt (1..4)
    a.ldg_e(MemSize::B32, R_B_FRAG + 2, R_GA, 200, Ctrl::stall(5).with_wr(0)); // div_limit (0 = full!)
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Early exit for Pillar 3B fixed-grid empty slots (`g_cnt == 0`) or Divisible `W1/W3` CTAs beyond `div_limit`!
    let lbl_early_exit = a.label();
    a.isetp(0, IntCmp::Eq, false, R_B_FRAG + 1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_early_exit, Ctrl::stall(5));
    if is_w13 {
        a.isetp(0, IntCmp::Ne, false, R_B_FRAG + 2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.shf_l(R_A_FRAG, R_T1, Src::Imm(5), RZ, Ctrl::stall(6)); // bx * 32
        a.isetp(0, IntCmp::Ge, false, R_A_FRAG, Src::Reg(R_B_FRAG + 2), Pred::p(0), PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_early_exit, Ctrl::stall(5));
    }

    // `P = 4` A-tile row mapping (`g_cnt <= 4`):
    //   a_row = tid >> 2 (0..15); t = a_row >> 2 (0..3); plane = a_row & 3 (0..3)!
    a.shf_r_u32(R_STS_A, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row
    a.lop3(R_STS_B, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_r_u32(R_A_FRAG, RZ, Src::Imm(2), R_STS_A, Ctrl::stall(1)); // t ∈ 0..3
    a.lop3(R_A_FRAG + 3, R_STS_A, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // plane ∈ 0..3

    a.isetp(4, IntCmp::Lt, false, R_A_FRAG, Src::Reg(R_B_FRAG + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_A_FRAG + 1, R_A_FRAG, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GA, R_A_FRAG + 1, 1);
    a.mov(R_S_BYTE, Src::Reg(RZ), Ctrl::stall(1));
    let idx_off = if is_w13 { 8i32 } else { 72i32 }; // tok[t] for W1/W3, dst[t] for W2!
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_S_BYTE, R_GW, idx_off, Ctrl::stall(5).with_wr(1));
    });

    // Effective `K_eff` = `(div_limit != 0 && !is_w13) ? div_limit : K`
    a.mov(R_A_FRAG + 1, Src::Cbuf(0, p_k), Ctrl::stall(6));
    if !is_w13 {
        a.isetp(0, IntCmp::Ne, false, R_B_FRAG + 2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_A_FRAG + 1, R_B_FRAG + 2, Src::Reg(R_A_FRAG + 1), Pred::p(0), Ctrl::stall(6));
    }
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_A_FRAG + 1, Ctrl::stall(1)); // K_eff / 64
    a.mov(R_CREM, Src::Imm(2), Ctrl::stall(6)); // `K_acc = 128` = 2 × K=64 tiles!

    // GA = A_planes + (idx * 4 + plane) * (k_plane_stride * 2) + (tid&3) * 16
    a.mov(R_A_FRAG + 2, Src::Cbuf(0, p_kpstr), Ctrl::stall(6));
    a.shf_l(R_A_FRAG + 2, R_A_FRAG + 2, Src::Imm(1), RZ, Ctrl::stall(6)); // k_plane_stride * 2 bytes
    a.lea(R_S_BYTE, R_S_BYTE, Src::Reg(R_A_FRAG + 3), 2, None, Ctrl::stall(6).with_wait(1 << 1)); // idx * 4 + plane
    a.imad_wide(R_GA, R_S_BYTE, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, p_ap), false, Ctrl::stall(6));
    a.shf_l(R_STS_B, R_STS_B, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B, 1);

    emit_swiz(&mut a, R_A_FRAG, R_STS_A, R_A_FRAG + 2);
    a.lop3(R_A_FRAG, R_STS_B, Src::Reg(R_A_FRAG), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_A_FRAG), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // Weight & 2-bit scale base pointers (`z = 0 -> W1/S1`, `z = 1 -> W3/S3` if `is_w13`!)
    a.mov(R_A_FRAG, Src::Cbuf(0, p_wstr), Ctrl::stall(1));
    a.mov(R_A_FRAG + 2, Src::Cbuf(0, p_sstr), Ctrl::stall(6));
    if is_w13 {
        a.s2r(R_T2, SR_CTAID_Z, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Ne, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0)); // P0 = z == 1 (W3)
        a.imad_wide(R_GW, R_B_FRAG, Src::Reg(R_A_FRAG), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
        a.imad_wide(R_GS, R_B_FRAG, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, 0x170), false, Ctrl::stall(1));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(R_GW, R_B_FRAG, Src::Reg(R_A_FRAG), Src::Cbuf(0, 0x178), false, Ctrl::stall(1));
            a.imad_wide(R_GS, R_B_FRAG, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, 0x180), false, Ctrl::stall(6));
        });
    } else {
        a.imad_wide(R_GW, R_B_FRAG, Src::Reg(R_A_FRAG), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
        a.imad_wide(R_GS, R_B_FRAG, Src::Reg(R_A_FRAG + 2), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
    }

    // b_row = tid >> 1 (0..31), b_k32 = tid & 1 (0..1)
    a.shf_r_u32(R_B_FRAG, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_B_FRAG + 1, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_A_FRAG, R_T1, Src::Reg(R_B_FRAG), 5, None, Ctrl::stall(6)); // row = bx*32 + b_row

    // W & S_2bit initial pointers (row-major `[N, K/2]` or coalesced `W_hmma` `[N/16, K/32, 16, 16]`)
    if is_hmma_layout {
        // nt = row >> 4, r = row & 15; W_hmma off = nt * (K * 8) + (b_k32 << 8) + (r << 4)
        a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(4), R_A_FRAG, Ctrl::stall(1)); // nt
        a.lop3(R_A_FRAG + 2, R_A_FRAG, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // r
        a.mov(R_LDS_B, Src::Cbuf(0, p_k), Ctrl::stall(6));
        a.shf_l(R_LDS_A, R_LDS_B, Src::Imm(3), RZ, Ctrl::stall(6)); // K * 8
        a.imad(R_LDS_A, R_A_FRAG + 1, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
        a.lea(R_LDS_A, R_B_FRAG + 1, Src::Reg(R_LDS_A), 8, None, Ctrl::stall(6)); // + b_k32 * 256
        a.lea(R_LDS_A, R_A_FRAG + 2, Src::Reg(R_LDS_A), 4, None, Ctrl::stall(6)); // + r * 16
        emit_add_u64_reg(&mut a, R_GW, R_GW, R_LDS_A, 1);

        // S_hmma off = nt * (srstr << 4) + r; initial shift `R_SSHIFT = b_k32 << 1` (`0` or `2`)!
        a.mov(R_LDS_B, Src::Cbuf(0, p_srstr), Ctrl::stall(6));
        a.shf_l(R_LDS_B, R_LDS_B, Src::Imm(4), RZ, Ctrl::stall(6)); // srstr * 16
        a.imad(R_LDS_A, R_A_FRAG + 1, Src::Reg(R_LDS_B), Src::Reg(R_A_FRAG + 2), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_GS, R_GS, R_LDS_A, 1);
        a.shf_l(R_SSHIFT, R_B_FRAG + 1, Src::Imm(1), RZ, Ctrl::stall(1)); // 0 (b_k32=0) or 2 (b_k32=1)
    } else {
        // W row stride = global K / 2 (even when Divisible K_eff < K, rows in W2 use global K stride!)
        a.mov(R_LDS_B, Src::Cbuf(0, p_k), Ctrl::stall(6));
        a.shf_r_u32(R_LDS_A, RZ, Src::Imm(1), R_LDS_B, Ctrl::stall(6)); // K / 2
        a.imad(R_LDS_A, R_A_FRAG, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
        a.lea(R_LDS_A, R_B_FRAG + 1, Src::Reg(R_LDS_A), 4, None, Ctrl::stall(6)); // + b_k32 * 16
        emit_add_u64_reg(&mut a, R_GW, R_GW, R_LDS_A, 1);

        // S_2bit row pointer = GS + row * s_row_stride; initial shift `R_SSHIFT = b_k32 << 1` (`0` or `2`)!
        a.imad(R_LDS_A, R_A_FRAG, Src::Cbuf(0, p_srstr), Src::Reg(RZ), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_GS, R_GS, R_LDS_A, 1);
        a.shf_l(R_SSHIFT, R_B_FRAG + 1, Src::Imm(1), RZ, Ctrl::stall(1)); // 0 (b_k32=0) or 2 (b_k32=1)
    }

    emit_swiz(&mut a, R_A_FRAG, R_B_FRAG, R_STS_B);
    a.lea(R_STS_B, R_B_FRAG, Src::Reg(R_A_FRAG), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B, R_B_FRAG + 1, Src::Reg(R_STS_B), 11, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases
    a.lop3(R_B_FRAG, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_B_FRAG + 1, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));

    a.lop3(R_A_FRAG, R_B_FRAG, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 1, R_B_FRAG, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_B_FRAG, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(2), R_A_FRAG + 1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_A_FRAG, R_A_FRAG, Src::Reg(R_A_FRAG + 1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_A_FRAG + 1, R_A_FRAG, R_LDS_A);
    a.lea(R_LDS_A, R_A_FRAG, Src::Reg(R_A_FRAG + 1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_A_FRAG, R_B_FRAG, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_A_FRAG + 1, R_B_FRAG, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_B_FRAG, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_A_FRAG + 1, RZ, Src::Imm(2), R_A_FRAG + 1, Ctrl::stall(6));
    a.lop3(R_A_FRAG, R_A_FRAG, Src::Reg(R_A_FRAG + 1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_A_FRAG, R_B_FRAG + 1, Src::Reg(R_A_FRAG), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_A_FRAG + 1, R_A_FRAG, R_LDS_B);
    a.lea(R_LDS_B, R_A_FRAG, Src::Reg(R_A_FRAG + 1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // Ultra-fast 1-instruction `IMAD` 2-bit scale decode (`q = 0.25`: 0 -> 8192, 1 -> 16384, 2 -> 32768)!
    // ZERO `HADD2`, ZERO rare checks (`rare` nibbles already `0` in `W_dense`!)!
    let emit_unpack_4_2bit_sts_b = |a: &mut Sm70Asm| {
        a.shf_r_u32(R_T0, RZ, Src::Reg(R_SSHIFT), R_S_BYTE, Ctrl::stall(6));
        a.lop3(R_T0, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // code ∈ {0, 1, 2}
        a.imad(R_T1, R_T0, Src::Reg(R_SSTEP), Src::Reg(R_SBASE), false, Ctrl::stall(6)); // scale_f16x2!

        for c in 0u8..4u8 {
            if c > 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 4));
            }
            emit_unpack_mxfp4_u32_raw_f16x2(
                a,
                R_LDG_B + c,
                [R_A_FRAG, R_A_FRAG + 1, R_A_FRAG + 2, R_A_FRAG + 3],
                [R_WF, R_WF + 1, R_WF + 2, R_WF + 3],
                R_C_EM,
                R_C_SG,
            );
            a.hmul2(R_A_FRAG, R_A_FRAG, R_T1, Ctrl::stall(1));
            a.hmul2(R_A_FRAG + 1, R_A_FRAG + 1, R_T1, Ctrl::stall(1));
            a.hmul2(R_A_FRAG + 2, R_A_FRAG + 2, R_T1, Ctrl::stall(1));
            a.hmul2(R_A_FRAG + 3, R_A_FRAG + 3, R_T1, Ctrl::stall(6));
            a.prmt(R_WF, R_A_FRAG, Src::Imm(0x5410), R_A_FRAG + 1, Ctrl::stall(1));
            a.prmt(R_WF + 1, R_A_FRAG + 2, Src::Imm(0x5410), R_A_FRAG + 3, Ctrl::stall(1));
            a.prmt(R_WF + 2, R_A_FRAG, Src::Imm(0x7632), R_A_FRAG + 1, Ctrl::stall(1));
            a.prmt(R_WF + 3, R_A_FRAG + 2, Src::Imm(0x7632), R_A_FRAG + 3, Ctrl::stall(6));
            let addr_r = if c == 0 {
                R_STS_B
            } else {
                a.lop3(R_T0, R_STS_B, Src::Imm((c as u32) * 16), RZ, 0x3C, Ctrl::stall(6));
                R_T0
            };
            a.sts(MemSize::B128, addr_r, R_WF, 0, Ctrl::stall(5).with_rd(4));
        }
    };

    // --- Prologue: Load first K=64 tile (A0/A1 + W + S_2bit byte 0) ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_BYTE, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    let gw_step: u32 = if is_hmma_layout { 512 } else { 32 };
    let gs_step: i32 = if is_hmma_layout { 16 } else { 1 };

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW, gw_step, 1);
    emit_unpack_4_2bit_sts_b(&mut a);
    // Advance S_2bit shift `^= 4` (`0->4`, `2->6` — still same byte for tile 1!)
    a.lop3(R_SSHIFT, R_SSHIFT, Src::Imm(4), RZ, 0x3C, Ctrl::stall(1));

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 double-buffered loop ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_CREM, R_CREM, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_CREM, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_KTILES, Src::Reg(RZ), Pred::p(6), PredOp::Or, Ctrl::stall(13));
    // P2 = need fresh S_2bit byte (when `R_SSHIFT < 4`, i.e., even tile `2, 4, 6, ...`!)
    a.isetp(2, IntCmp::Lt, false, R_SSHIFT, Src::Imm(4), Pred::p(0), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B8, R_S_BYTE, R_GS, gs_step, Ctrl::stall(1).with_wr(2));
    });

    for k32 in 0u8..2u8 {
        let a_off = (k32 as i32) * 1024;
        let b_off = (k32 as i32) * 2048;
        for k8 in 0u8..4u8 {
            let xor_b = (k8 as u32) * 16;
            let wait_prev = if k8 > 0 || k32 > 0 { 1 << 4 } else { 0 };
            let (ba, bb) = if xor_b == 0 {
                (R_LDS_A, R_LDS_B)
            } else {
                a.lop3(R_T0, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
                a.lop3(R_T1, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
                (R_T0, R_T1)
            };
            a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
            a.lds(MemSize::B128, R_B_FRAG, bb, b_off, Ctrl::stall(5).with_wr(5));

            for k4 in 0u8..2u8 {
                let ar = R_A_FRAG + k4 * 2;
                let br = R_B_FRAG + k4 * 2;
                let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
                for step in 0u8..4u8 {
                    let d = step * 2;
                    let is_last = k4 == 1 && step == 3;
                    let reuse = if step < 3 { 0b11 } else { 0 };
                    let mut c = Ctrl::stall(if is_last { 12 } else { 4 }).with_reuse(reuse);
                    if step == 0 && wait_first != 0 {
                        c = c.with_wait(wait_first);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                }
            }
        }
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Drain exact `q = 0.25` chunk (`K_acc = 128`): `FMUL(h, 4.0) -> F2I.S32.TRUNC -> IADD3`!
    let lbl_skip_dr = a.label();
    a.bra(Pred::not_p(6), lbl_skip_dr, Ctrl::stall(5));
    for r in 0u8..8u8 {
        a.fmul(R_T0, r, Src::Imm(0x4080_0000), Ctrl::stall(6)); // × 4.0 (exact exponent +2!)
        a.f2i_s32_f32_trunc(R_T0, Src::Reg(R_T0), Ctrl::stall(5).with_wr(5));
        a.iadd3(8 + r, 8 + r, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 5));
    }
    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_CREM, Src::Imm(2), Ctrl::stall(1));
    a.bind(lbl_skip_dr);

    let lbl_kloop_end = a.label();
    a.bra(Pred::not_p(0), lbl_kloop_end, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 2) | (1 << 4)));
    // Advance `R_GS += gs_step` AFTER `wait(1 << 2)` so `LDG.E.8 [R_GS + gs_step]` never suffers a WAR race!
    a.guarded(Pred::p(2), |a| {
        emit_add_u64_imm(a, R_GS, gs_step as u32, 1);
    });
    emit_add_u64_imm(&mut a, R_GW, gw_step, 1);
    emit_unpack_4_2bit_sts_b(&mut a);
    a.lop3(R_SSHIFT, R_SSHIFT, Src::Imm(4), RZ, 0x3C, Ctrl::stall(1));

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));
    a.bind(lbl_kloop_end);

    // --- Epilogue: 100% Warp-Converged `SHFL.BFLY(delta=1)` + Coalesced `STG.E.128` `[p0, p1, p2, p3]`! ---
    // Live: I_acc in R8..R15!
    const E_TID: u8 = 0;
    const E_BX: u8 = 1;
    const E_BY: u8 = 2;
    const E_LANE: u8 = 3;
    const E_WN: u8 = 4;
    const E_TOK: u8 = 5;
    const E_COL: u8 = 6;
    const E_GCNT: u8 = 7;
    const E_DPTR: u8 = 16; // 16..17
    const E_POUT: u8 = 18; // 18..19
    const E_DST: u8 = 20;
    const E_SIXTEEN: u8 = 21;
    const E_ST4: u8 = 24; // 24..27 (4-aligned!)
    const E_S0: u8 = 28;
    const E_S1: u8 = 29;
    const E_R0: u8 = 30;
    const E_R1: u8 = 31;
    const E_T0: u8 = 32;
    const E_T1: u8 = 33;
    const E_BZ: u8 = 34;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    if is_w13 {
        a.s2r(E_BZ, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));
    }
    a.mov(E_SIXTEEN, Src::Imm(16), Ctrl::stall(1));

    a.mov(E_T0, Src::Imm(256), Ctrl::stall(6).with_wait(if is_w13 { 0b1111 } else { 0b111 }));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T0), Src::Cbuf(0, p_desc), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));

    // `tok = ((lane & 4) >> 1) | ((lane & 16) >> 4)` ∈ 0..3!
    a.lop3(E_T0, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T1, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T0, RZ, Src::Imm(1), E_T0, Ctrl::stall(1));
    a.shf_r_u32(E_T1, RZ, Src::Imm(4), E_T1, Ctrl::stall(6));
    a.lop3(E_TOK, E_T0, Src::Reg(E_T1), RZ, 0xFC, Ctrl::stall(6));

    // `col = bx*32 + wn*16 + (lane & 10) + (lane & 1)`!
    a.lop3(E_COL, E_LANE, Src::Imm(11), RZ, 0xC0, Ctrl::stall(6)); // (lane & 10) | (lane & 1) == lane & 11!
    a.lea(E_COL, E_WN, Src::Reg(E_COL), 4, None, Ctrl::stall(6));
    a.lea(E_COL, E_BX, Src::Reg(E_COL), 5, None, Ctrl::stall(6));

    // P1 = even lane (`(lane & 1) == 0`); ALL 32 lanes execute SHFL.BFLY(delta=1) BEFORE any branch!
    a.lop3(E_T0, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(1, IntCmp::Eq, false, E_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Lt, false, E_TOK, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));

    // Load `dst_slot[tok]` (guarded on P5, 0 if !P5; use carry_p=2 so P1 = even-lane is PRESERVED!)
    a.shf_l(E_T0, E_TOK, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_POUT, E_DPTR, E_T0, 2);
    a.mov(E_DST, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B32, E_DST, E_POUT, 72, Ctrl::stall(5).with_wr(1));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    // Compute `E_POUT = out_base + (dst_slot * N + col) * 16`!
    a.imad(E_T0, E_DST, Src::Cbuf(0, p_n), Src::Reg(E_COL), false, Ctrl::stall(6));
    if is_w13 {
        a.isetp(0, IntCmp::Ne, false, E_BZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.imad_wide(E_POUT, E_T0, Src::Reg(E_SIXTEEN), Src::Cbuf(0, 0x188), false, Ctrl::stall(1));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(E_POUT, E_T0, Src::Reg(E_SIXTEEN), Src::Cbuf(0, 0x190), false, Ctrl::stall(6));
        });
    } else {
        a.imad_wide(E_POUT, E_T0, Src::Reg(E_SIXTEEN), Src::Cbuf(0, 0x178), false, Ctrl::stall(6));
    }

    // Helper: 100% converged `SHFL.BFLY(delta=1)` plane exchange + predicated `STG.E.128`!
    let emit_p4_swap_stg128 = |a: &mut Sm70Asm, r_a0: u8, r_a1: u8, r_a2: u8, r_a3: u8, byte_off: i32| {
        a.sel(E_S0, r_a1, Src::Reg(r_a0), Pred::p(1), Ctrl::stall(1));
        a.sel(E_S1, r_a3, Src::Reg(r_a2), Pred::p(1), Ctrl::stall(6));
        a.shfl_bfly(E_R0, E_S0, 1, Ctrl::stall(5).with_wr(0).with_rd(2));
        a.shfl_bfly(E_R1, E_S1, 1, Ctrl::stall(5).with_wr(1).with_rd(3));
        a.nop(Ctrl::stall(12).with_wait(0b1111));
        a.sel(E_ST4, r_a0, Src::Reg(E_R0), Pred::p(1), Ctrl::stall(1));     // p0
        a.sel(E_ST4 + 1, E_R0, Src::Reg(r_a1), Pred::p(1), Ctrl::stall(1)); // p1
        a.sel(E_ST4 + 2, r_a2, Src::Reg(E_R1), Pred::p(1), Ctrl::stall(1)); // p2
        a.sel(E_ST4 + 3, E_R1, Src::Reg(r_a3), Pred::p(1), Ctrl::stall(6)); // p3
        a.guarded(Pred::p(5), |a| {
            a.stg_e(MemSize::B128, E_POUT, E_ST4, byte_off, Ctrl::stall(5).with_rd(4));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
    };

    emit_p4_swap_stg128(&mut a, 8, 9, 10, 11, 0);   // col
    emit_p4_swap_stg128(&mut a, 12, 13, 14, 15, 64); // col + 4 (4 × 16 B = +64 B!)

    a.bind(lbl_early_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (is_w13, is_hmma_layout) {
            (true, false) => "sass_mxfp4_exact_hmma_p4_2bit_w13_sm70".to_string(),
            (false, false) => "sass_mxfp4_exact_hmma_p4_2bit_w2_sm70".to_string(),
            (true, true) => "sass_mxfp4_exact_hmma_p4_2bit_w13_hmma_sm70".to_string(),
            (false, true) => "sass_mxfp4_exact_hmma_p4_2bit_w2_hmma_sm70".to_string(),
        },
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 12_288,
        block_x: 64,
    }
}

/// PR #24 Blazing `1-Thread = 1-Row` `P = 4` `SwiGLU` Epilogue (`0` W/S reads on `99.32%` of rows -> `~6 us`!).
///
/// Uses `SlotRareMeta64[exp_slot]` (`64 B` per slot: `[w1_ro, w1_rb, w3_ro, w3_rb, w2_ro, w2_rb, base_packed, _pad]`).
/// Because `P = 4` (`48`-bit) guarantees `sp_cnt_x == 0` for EVERY finite `FP16` input, `80.4%` of warps execute ZERO
/// weight/scale reads and ZERO 320-bit math; the `0.68%` rare rows read ONLY their contiguous `24 B` `RareBlock24`!
///
/// - `block = 256`, `grid = ((N + 255) / 256, n_active, 1)`, `smem = 0`, `regs = 64`
/// - Param buffer (`c[0][0x160..0x1B0]`, 80 bytes):
///     `0x160`: G_p4 (`[slots, N, 4]` i32)
///     `0x168`: U_p4 (`[slots, N, 4]` i32)
///     `0x170`: X_raw_f16 (`[M, K]` u16)
///     `0x178`: q_exp_x (`[M]` i32)
///     `0x180`: H_bf16_out (`[slots, N]` u16)
///     `0x188`: silu_lut_va (`256 KiB` f32)
///     `0x190`: slot_table (`[n_active]` × 16 B: `exp_slot, src_row, dst_slot, n_limit`)
///     `0x198`: slot_meta (`[cap]` × 64 B `SlotRareMeta64`)
///     `0x1A0`: N (u32), `0x1A4`: K (u32), `0x1A8`: limit (10.0), `0x1AC`: nlimit (-10.0)
pub fn emit_exact_moe_p4_swiglu_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_GP4: u16 = 0x160;
    const P_UP4: u16 = 0x168;
    const P_XRAW: u16 = 0x170;
    const P_QEXP: u16 = 0x178;
    const P_HOUT: u16 = 0x180;
    const P_SILU: u16 = 0x188;
    const P_STBL: u16 = 0x190;
    const P_SMETA: u16 = 0x198;
    const P_N: u16 = 0x1A0;
    const P_K: u16 = 0x1A4;
    const P_LIM: u16 = 0x1A8;
    const P_NLIM: u16 = 0x1AC;

    // 64-reg map (R0..R59 -> 64 regs = 100% occupancy!):
    //   R0..R9  : 320-bit exact accumulator (only touched on 0.68% rare rows!)
    //   R10..R11: PTMP (2-aligned)
    //   R12..R13: XPTR (2-aligned)
    //   R14..R15: RBPTR (2-aligned, RareBlock24 ptr)
    //   R16..R19: ENTRY (`[exp_slot, src_row, dst_slot, n_limit]`, 4-aligned LDG.E.128)
    //   R20..R23: P4 (`[p0, p1, p2, p3]`, 4-aligned LDG.E.128)
    //   R24..R27: R_META4 (4-aligned LDG.E.128: `[ro_va_lo, ro_va_hi, rb_va_lo, rb_va_hi]`)
    const R_ACC: u8 = 0;
    const R_PTMP: u8 = 10;
    const R_XPTR: u8 = 12;
    const R_RBPTR: u8 = 14;
    const R_ENTRY: u8 = 16;
    const R_P4: u8 = 20;
    const R_META4: u8 = 24;
    const R_ROW: u8 = 28;
    const R_QEXP: u8 = 29;
    const R_BASEP: u8 = 30; // base_e8m0_packed
    const R_GF32: u8 = 31;
    const R_UF32: u8 = 32;
    const R_V0: u8 = 33;
    const R_V1: u8 = 34;
    const R_V2: u8 = 35;
    const R_EXP: u8 = 36;
    const R_R0: u8 = 37;
    const R_R1: u8 = 38;
    const R_EW: u8 = 39;
    const R_KBLK: u8 = 40;
    const R_J: u8 = 41;
    const R_SC: [u8; 10] = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51];
    const R_MBASE: u8 = 52; // 52..53 (2-aligned: &slot_meta[exp_slot])
    const R_N: u8 = 54;
    const R_SUB: u8 = 55;
    const R_PAIR: u8 = 56; // 56..57 (2-aligned for LDG.E.32/64)
    const R_MAT: u8 = 58; // 0 = W1 (-> R_GF32), 1 = W3 (-> R_UF32) — keeps code < 8 KiB L0 I-cache!
    const R_TMPF: u8 = 59;

    a.shfl_war();
    a.s2r(R_SC[0], SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SC[1], SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_SC[2], SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_N, Src::Cbuf(0, P_N), Ctrl::stall(1));
    a.lea(R_ROW, R_SC[1], Src::Reg(R_SC[0]), 6, None, Ctrl::stall(6).with_wait(0b111));

    // Load 16-byte `slot_table[by]` -> `R_ENTRY[0..4]`
    a.mov(R_SC[3], Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[2], Src::Reg(R_SC[3]), Src::Cbuf(0, P_STBL), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_ENTRY, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Guard Pillar 3B empty slot (`exp_slot == u32::MAX`) and `row < N`; if `eff_n <= row < N` (Divisible tail),
    // store exact `0u16` to `H_bf16_out[dst_slot, row]` and exit so downstream `act_split` never sees stale BF16 values!
    let lbl_exit = a.label();
    a.isetp(0, IntCmp::Eq, false, R_ENTRY, Src::Imm(0xFFFF_FFFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));
    a.isetp(0, IntCmp::Ne, false, R_ENTRY + 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_SC[0], R_ENTRY + 3, Src::Reg(R_N), Pred::p(0), Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_SC[0]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_in_div = a.label();
    a.bra(Pred::not_p(0), lbl_in_div, Ctrl::stall(5));
    a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_SC[1], Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_HOUT), false, Ctrl::stall(6));
    a.stg_e(MemSize::B16, R_PTMP, RZ, 0, Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_exit, Ctrl::stall(5));
    a.bind(lbl_in_div);

    // Load `q_exp_x[src_row]` & `slot_meta[exp_slot].base_packed` (`+48`)
    a.mov(R_SC[0], Src::Imm(4), Ctrl::stall(1));
    a.mov(R_SC[1], Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_ENTRY + 1, Src::Reg(R_SC[0]), Src::Cbuf(0, P_QEXP), false, Ctrl::stall(1));
    a.imad_wide(R_MBASE, R_ENTRY, Src::Reg(R_SC[1]), Src::Cbuf(0, P_SMETA), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_QEXP, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_BASEP, R_MBASE, 48, Ctrl::stall(5).with_wr(1));

    // Precompute `X_ptr = X_raw + src_row * (K * 2)`
    a.mov(R_SC[0], Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_l(R_SC[0], R_SC[0], Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_ENTRY + 1, Src::Reg(R_SC[0]), Src::Cbuf(0, P_XRAW), false, Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait(0b11));

    // Loop `R_MAT = 0` (`W1 -> R_GF32`), `R_MAT = 1` (`W3 -> R_UF32`) so total kernel fits in `< 8 KiB` L0 I-cache!
    a.mov(R_MAT, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_mat_loop = a.label();
    a.bind(lbl_mat_loop);

    // 1. Load `[p0, p1, p2, p3]` & `[ro_va, rb_va]` in parallel (select W1 vs W3 via `P0 = (R_MAT != 0)`)!
    a.isetp(0, IntCmp::Ne, false, R_MAT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_SC[1], Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_GP4), false, Ctrl::stall(1));
    a.guarded(Pred::p(0), |a| {
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_UP4), false, Ctrl::stall(6));
    });
    a.ldg_e(MemSize::B128, R_P4, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.guarded(Pred::not_p(0), |a| {
        a.ldg_e(MemSize::B128, R_META4, R_MBASE, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e(MemSize::B128, R_META4, R_MBASE, 16, Ctrl::stall(5).with_wr(1));
    });
    a.nop(Ctrl::stall(1).with_wait(0b11));

    // 2. Combine `[p0..p3]` -> exact signed 96-bit `(R_V0, R_V1, R_V2)` and compute `R_EXP = q_exp + base_e8m0 - 128`!
    emit_p4_combine_i96(&mut a, R_P4, R_P4 + 1, R_P4 + 2, R_P4 + 3, R_V0, R_V1, R_V2, [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5]]);
    a.shf_l(R_SC[1], R_MAT, Src::Imm(3), RZ, Ctrl::stall(6)); // 0 (W1) or 8 (W3)
    a.shf_r_u32(R_SC[0], RZ, Src::Reg(R_SC[1]), R_BASEP, Ctrl::stall(6));
    a.lop3(R_SC[0], R_SC[0], Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_EXP, R_QEXP, Src::Imm((-128i32) as u32), Src::Reg(R_SC[0]), None, Ctrl::stall(6));

    // 3. Check `ro0 == ro1` (`row_rare_off[row]` vs `[row + 1]`) — `99.32%` of rows have ZERO rare blocks!
    a.shf_l(R_SC[0], R_ROW, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTMP, R_META4, R_SC[0], 1);
    a.ldg_e_const(MemSize::B32, R_PAIR, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_PAIR + 1, R_PTMP, 4, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_PAIR, Src::Reg(R_PAIR + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_rare = a.label();
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_rare, Ctrl::stall(5));

    // FAST PATH (`99.32%` of rows!): exact `i96 * 2^exp -> f32` RNE (`0` W/S reads, `0` 320-bit acc!)
    emit_i96_pow2_to_f32_rne(
        &mut a, R_TMPF, R_V0, R_V1, R_V2, R_EXP,
        [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5], R_SC[6], R_SC[7], R_SC[8]],
    );
    a.bra(Pred::TRUE, lbl_done, Ctrl::stall(5));

    // RARE PATH (`0.68%` of rows!): exact 320-bit dense `i96` + contiguous `RareBlock24[ro0..ro1]`!
    a.bind(lbl_rare);
    for r in (R_ACC..R_ACC + 10).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_R0, Src::Reg(R_PAIR), Ctrl::stall(1));
    a.mov(R_R1, Src::Reg(R_PAIR + 1), Ctrl::stall(1));
    a.mov(R_SC[9], Src::Imm(1), Ctrl::stall(6)); // m_rw = 1
    emit_add_i96_times_rw_to_320(
        &mut a, R_ACC, R_V0, R_V1, R_V2, R_EXP, R_SC[9], RZ, RZ, R_PAIR,
        [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5], R_SC[6], R_SC[7], R_SC[8]],
    );

    a.mov(R_SC[0], Src::Imm(24), Ctrl::stall(6));
    a.imad_wide(R_RBPTR, R_R0, Src::Reg(R_SC[0]), Src::Reg(R_META4 + 2), false, Ctrl::stall(6));
    let lbl_rb = a.label();
    a.bind(lbl_rb);
    // Load RareBlock24 header + all 16 weight bytes in 1 single parallel batch (`4 × LDG.E.32` into dead `R_P4[0..4]`)!
    a.ldg_e(MemSize::B64, R_PAIR, R_RBPTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_P4, R_RBPTR, 8, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_P4 + 1, R_RBPTR, 12, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_P4 + 2, R_RBPTR, 16, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_P4 + 3, R_RBPTR, 20, Ctrl::stall(5).with_wr(1));
    a.shf_r_u32(R_KBLK, RZ, Src::Imm(16), R_PAIR, Ctrl::stall(6).with_wait(0b11));
    a.lop3(R_EW, R_PAIR + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_EW, R_EW, Src::Imm((-128i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));

    // Loop `R_J = 0..8` (`4` elements/iter via 1 coalesced L2-coherent `LDG.E.64` into 2-aligned `R_SC[8..9]`!)
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_j = a.label();
    a.bind(lbl_j);
    a.lea(R_SC[0], R_KBLK, Src::Reg(RZ), 6, None, Ctrl::stall(6)); // kblk * 64 B
    a.lea(R_SC[0], R_J, Src::Reg(R_SC[0]), 3, None, Ctrl::stall(6)); // + j * 8 B
    emit_add_u64_reg(&mut a, R_PTMP, R_XPTR, R_SC[0], 1);
    a.ldg_e(MemSize::B64, R_SC[8], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    a.mov(R_SUB, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_sub = a.label();
    a.bind(lbl_sub);
    let lbl_sub_skip = a.label();
    a.shf_l(R_SC[2], R_SUB, Src::Imm(2), RZ, Ctrl::stall(1)); // 0, 4, 8, 12
    a.lop3(R_SC[3], R_SUB, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_SC[4], R_SUB, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_SC[0], RZ, Src::Reg(R_SC[2]), R_P4, Ctrl::stall(1));
    a.shf_l(R_SC[3], R_SC[3], Src::Imm(4), RZ, Ctrl::stall(1)); // 0 or 16
    a.isetp(0, IntCmp::Ne, false, R_SC[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_SC[1], R_SC[9], Src::Reg(R_SC[8]), Pred::p(0), Ctrl::stall(6));
    a.shf_r_u32(R_SC[1], RZ, Src::Reg(R_SC[3]), R_SC[1], Ctrl::stall(6));
    a.lop3(R_SC[0], R_SC[0], Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_SC[1], R_SC[1], Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));

    emit_decode_e2m1_x2_s32(&mut a, R_SC[2], R_SC[0], R_SC[3], R_SC[4], 0);
    a.lop3(R_SC[3], R_SC[1], Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_SC[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Eq, false, R_SC[3], Src::Reg(RZ), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    a.isetp(0, IntCmp::Gt, false, R_SC[3], Src::Imm(0x7BFF), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub_skip, Ctrl::stall(5));

    a.shf_r_u32(R_SC[4], RZ, Src::Imm(10), R_SC[3], Ctrl::stall(1));
    a.lop3(R_SC[5], R_SC[3], Src::Imm(0x3FF), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_SC[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(R_SC[6], R_SC[5], Src::Imm(0x400), RZ, 0xFC, Ctrl::stall(1));
    a.iadd3(R_SC[7], R_SC[4], Src::Imm((-25i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SC[5], R_SC[5], Src::Reg(R_SC[6]), Pred::p(0), Ctrl::stall(1));
    a.mov(R_SC[6], Src::Imm((-24i32) as u32), Ctrl::stall(6));
    a.sel(R_SC[7], R_SC[6], Src::Reg(R_SC[7]), Pred::p(0), Ctrl::stall(6));
    a.shf_r_u32(R_SC[4], RZ, Src::Imm(15), R_SC[1], Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_SC[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(&mut a, R_SC[6], R_SC[5]);
    a.sel(R_SC[5], R_SC[6], Src::Reg(R_SC[5]), Pred::p(0), Ctrl::stall(6));

    a.imad(R_PAIR, R_SC[2], Src::Reg(R_SC[5]), Src::Reg(RZ), true, Ctrl::stall(6));
    a.shf_r_s32(R_PAIR + 1, RZ, Src::Imm(31), R_PAIR, Ctrl::stall(1));
    a.iadd3(R_SC[7], R_SC[7], Src::Reg(R_EW), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(&mut a, R_ACC, R_PAIR, R_PAIR + 1, R_SC[7], [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5]]);
    a.bind(lbl_sub_skip);

    a.iadd3(R_SUB, R_SUB, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_SUB, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub, Ctrl::stall(5));

    a.shf_r_u32_lo(R_P4, R_P4, Src::Imm(16), R_P4 + 1, Ctrl::stall(1));
    a.shf_r_u32_lo(R_P4 + 1, R_P4 + 1, Src::Imm(16), R_P4 + 2, Ctrl::stall(1));
    a.shf_r_u32_lo(R_P4 + 2, R_P4 + 2, Src::Imm(16), R_P4 + 3, Ctrl::stall(1));
    a.shf_r_u32(R_P4 + 3, RZ, Src::Imm(16), R_P4 + 3, Ctrl::stall(6));
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_j, Ctrl::stall(5));

    emit_add_u64_imm(&mut a, R_RBPTR, 24, 1);
    a.iadd3(R_R0, R_R0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_R0, Src::Reg(R_R1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_rb, Ctrl::stall(5));

    emit_320_to_f32_rne(&mut a, R_TMPF, R_ACC, [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5], R_SC[6], R_SC[7]]);
    a.bind(lbl_done);

    // Save `R_TMPF` into `R_GF32` (mat=0) or `R_UF32` (mat=1)
    a.isetp(0, IntCmp::Eq, false, R_MAT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_GF32, R_TMPF, Src::Reg(R_GF32), Pred::p(0), Ctrl::stall(1));
    a.sel(R_UF32, R_UF32, Src::Reg(R_TMPF), Pred::p(0), Ctrl::stall(6));
    a.iadd3(R_MAT, R_MAT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_MAT, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_mat_loop, Ctrl::stall(5));

    // Bit-exact `exact_swiglu_bf16` via 256 KiB BF16 SiLU LUT -> `STG.E.16` to `H_bf16_out[dst_slot, row]`!
    emit_f32_to_bf16_rne(&mut a, R_SC[0], R_GF32, R_SC[2]);
    a.shf_l(R_GF32, R_SC[0], Src::Imm(16), RZ, Ctrl::stall(6));
    a.fmnmx(R_GF32, R_GF32, Src::Cbuf(0, P_LIM), false, Ctrl::stall(6));
    emit_f32_to_bf16_rne(&mut a, R_SC[0], R_GF32, R_SC[2]);

    emit_f32_to_bf16_rne(&mut a, R_SC[1], R_UF32, R_SC[2]);
    a.shf_l(R_UF32, R_SC[1], Src::Imm(16), RZ, Ctrl::stall(6));
    a.fmnmx(R_UF32, R_UF32, Src::Cbuf(0, P_LIM), false, Ctrl::stall(6));
    a.fmnmx(R_UF32, R_UF32, Src::Cbuf(0, P_NLIM), true, Ctrl::stall(6));

    a.mov(R_SC[2], Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[2]), Src::Cbuf(0, P_SILU), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_SC[3], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_SC[3], R_SC[3], Src::Reg(R_UF32), Ctrl::stall(6).with_wait(1 << 0));
    emit_f32_to_bf16_rne(&mut a, R_SC[4], R_SC[3], R_SC[2]);

    a.imad(R_SC[0], R_ENTRY + 2, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_SC[1], Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_HOUT), false, Ctrl::stall(6));
    a.stg_e(MemSize::B16, R_PTMP, R_SC[4], 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_exact_moe_p4_swiglu_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 64,
    }
}

/// PR #24 **FUSED** `W2` `P = 4` Exact Epilogue × Direct Dyadic `rw` + `sub_f32` -> `1 × STG.E.128` (`BinnedAcc16`, `16 B`)!
///
/// Replaces BOTH `exact_moe_epi_dn` (`321–429 us`) AND `moe_reduce_binned32` (`8–11 us`) with ONE single `~15 us`
/// kernel writing `16 B` `BinnedAcc16` straight into coherent `ar_out_va` (`2.0×` less PCIe D2H, ZERO `moe_y_tmp`,
/// 100% bit-exact associative across `EP=4`, `TP=4` `4×576`, AND `Divisible Expert` `192/384/576` splits!)!
///
/// - `block = 256`, `grid = (N / 256, M, 1)`, `smem = 0`, `regs = 64`
/// - Param buffer (`c[0][0x160..0x1DC]`, 124 bytes):
///     `0x160`: sub_f32 (`[M, N]` f32, or `0` to skip shared term)
///     `0x168`: D_p4 (`[M * top_k, N, 4]` i32)
///     `0x170`: W2_base (`2-bit` dense weights, ONLY read if `sp_cnt_h > 0`)
///     `0x178`: S2_base (`2-bit` scales, ONLY read if `sp_cnt_h > 0`)
///     `0x180`: H_raw_bf16 (`[M * top_k, K_stride]` u16, ONLY read on `0.56%` rare rows)
///     `0x188`: q_exp_h (`[M * top_k]` i32)
///     `0x190`: sp_cnt_h (`[M * top_k]` u32)
///     `0x198`: sp_buf_h (`[M * top_k, max_sp]` `SparseActElem` = 8 B)
///     `0x1A0`: tok_entries (`[M * top_k]` × 16 B: `exp_slot, dst_slot, rw_bits, k_div_limit`)
///     `0x1A8`: k_loc_ptr (`[M]` u32)
///     `0x1B0`: slot_meta (`[cap]` × 64 B `SlotRareMeta64`)
///     `0x1B8`: out_binned16 (`[M, N]` `BinnedAcc16` = 16 B each -> `ar_out_va`)
///     `0x1C0`: N (`5120`), `0x1C4`: K (`2304`/`576`), `0x1C8`: top_k (`6`), `0x1CC`: w_stride,
///     `0x1D0`: s_stride, `0x1D4`: s_row_stride, `0x1D8`: max_sp
pub fn emit_exact_moe_p4_dn_reduce_binned16_sm70() -> GeneratedKernel {
    emit_exact_moe_p4_dn_reduce_binned16_impl(false, false)
}

/// PR #25 `W_hmma`/`S_hmma`-aware variant of [`emit_exact_moe_p4_dn_reduce_binned16_sm70`].
/// Fast path (`sp_cnt_h == 0`, 100% of real DS4 tokens) is identical; adversarial `sp_cnt_h > 0`
/// path reads sparse `W2`/`S2` directly from `W_hmma` / `S_hmma` layout with 0 extra VRAM!
pub fn emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70() -> GeneratedKernel {
    emit_exact_moe_p4_dn_reduce_binned16_impl(true, false)
}

/// PR #27 Pillar 5 Zero-Unpack Medium-Prefill `W_hmma` F32-Add Epilogue (`out_f32_scatter = true`):
/// Reads `sub_f32[global_tok[m], col]`, adds exact 320-bit `sum_{j=0..k_loc[m]} rw_j * (W2_hmma * h_j)`
/// (with exact rare-block + sparse-act fixups!), rounds ONCE with exact IEEE-754 RNE `f32`, and writes
/// directly to `out_f32[global_tok[m], col]` (`STG.E.32`). Extra param at `0x1E0`: `global_tok_ptr (u64)`.
pub fn emit_exact_moe_p4_dn_reduce_f32_add_hmma_sm70() -> GeneratedKernel {
    emit_exact_moe_p4_dn_reduce_binned16_impl(true, true)
}

fn emit_exact_moe_p4_dn_reduce_binned16_impl(is_hmma_layout: bool, out_f32_scatter: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SUB: u16 = 0x160;
    const P_DP4: u16 = 0x168;
    const P_W2: u16 = 0x170;
    const P_S2: u16 = 0x178;
    const P_HRAW: u16 = 0x180;
    const P_QH: u16 = 0x188;
    const P_SCH: u16 = 0x190;
    const P_SPH: u16 = 0x198;
    const P_TENT: u16 = 0x1A0;
    const P_KLOC: u16 = 0x1A8;
    const P_SMETA: u16 = 0x1B0;
    const P_OUT: u16 = 0x1B8;
    const P_N: u16 = 0x1C0;
    const P_K: u16 = 0x1C4;
    const P_TOPK: u16 = 0x1C8;
    const P_WSTR: u16 = 0x1CC;
    const P_SSTR: u16 = 0x1D0;
    const P_SRSTR: u16 = 0x1D4;
    const P_MAXSP: u16 = 0x1D8;
    const P_GTOK: u16 = 0x1E0;

    // Exact 64-reg map (R0..R60 -> 64 regs exact!):
    //   R0..R9  : 320-bit exact accumulator
    //   R10..R11: PTMP (2-aligned)
    //   R12..R13: AUX_PTR (2-aligned: H_raw / RBPTR / W2_row)
    //   R14..R15: PAIR (2-aligned: LDG.E.64 / imad_wide)
    //   R16..R19: ENTRY (`[exp_slot, dst_slot, rw_bits, k_limit]`, 4-aligned LDG.E.128)
    //   R20..R23: P4 (`[p0, p1, p2, p3]`, 4-aligned LDG.E.128; reused as ST4 BinnedAcc16!)
    //   R24..R27: META4 (`[w2_ro_va, w2_rb_va]`, 4-aligned LDG.E.128)
    const R_ACC: u8 = 0;
    const R_PTMP: u8 = 10;
    const R_APTR: u8 = 12;
    const R_PAIR: u8 = 14;
    const R_ENTRY: u8 = 16;
    const R_P4: u8 = 20;
    const R_META4: u8 = 24;
    const R_COL: u8 = 28;
    const R_M: u8 = 29;
    const R_N: u8 = 30;
    const R_KLOC: u8 = 31;
    const R_J: u8 = 32;
    const R_MRW: u8 = 33;
    const R_ERW: u8 = 34;
    const R_SRW: u8 = 35;
    const R_QEXP: u8 = 36;
    const R_SPCNT: u8 = 37;
    const R_W2B: u8 = 38; // w2 base_e8m0
    const R_V0: u8 = 39;
    const R_V1: u8 = 40;
    const R_V2: u8 = 41;
    const R_EXP: u8 = 42;
    const R_R0: u8 = 43;
    const R_R1: u8 = 44;
    const R_EW: u8 = 45;
    const R_KBLK: u8 = 46;
    const R_JJ: u8 = 47;
    const R_BPTR: u8 = 48; // 48..49 (2-aligned: H_ptr or S2_ptr during rare/sparse!)
    const R_SC: [u8; 10] = [50, 51, 52, 53, 54, 55, 56, 57, 58, 59];
    const R_SUB: u8 = 60; // 2-iter loop for rare sub-nibbles -> keeps entire kernel < 12 KiB L0 I-cache!

    a.shfl_war();
    a.s2r(R_SC[0], SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_SC[1], SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    for r in (R_ACC..R_ACC + 10).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_N, Src::Cbuf(0, P_N), Ctrl::stall(1));
    a.lea(R_COL, R_SC[1], Src::Reg(R_SC[0]), 8, None, Ctrl::stall(6).with_wait(0b111));

    // Load `k_loc[m]` (using disjoint `R_APTR` so `R_PTMP` has ZERO WAR hazard with `sub_f32` load!)
    // and optional `sub_f32[m, col]` (if `sub_f32_va != 0`)
    a.mov(R_SC[1], Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_APTR, R_M, Src::Reg(R_SC[1]), Src::Cbuf(0, P_KLOC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_KLOC, R_APTR, 0, Ctrl::stall(1).with_wr(0));

    // Check `sub_f32 != 0`
    a.mov(R_SC[2], Src::Cbuf(0, P_SUB), Ctrl::stall(1));
    a.mov(R_SC[3], Src::Cbuf(0, P_SUB + 4), Ctrl::stall(6));
    a.lop3(R_SC[2], R_SC[2], Src::Reg(R_SC[3]), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_SC[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_sub = a.label();
    a.bra(Pred::p(0), lbl_after_sub, Ctrl::stall(5));

    if out_f32_scatter {
        a.imad_wide(R_PTMP, R_M, Src::Reg(R_SC[1]), Src::Cbuf(0, P_GTOK), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_SC[7], R_PTMP, 0, Ctrl::stall(5).with_wr(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        a.imad(R_SC[0], R_SC[7], Src::Reg(R_N), Src::Reg(R_COL), false, Ctrl::stall(6));
    } else {
        a.imad(R_SC[0], R_M, Src::Reg(R_N), Src::Reg(R_COL), false, Ctrl::stall(6));
    }
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_SUB), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_SC[9], R_PTMP, 0, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_f32_to_320(
        &mut a, R_ACC, R_SC[9], R_V0, R_V1, R_EXP,
        [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5]],
    );
    a.bind(lbl_after_sub);

    // Loop `j = 0..k_loc[m]` over local GPU routed experts!
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_KLOC, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_experts = a.label();
    a.bra(Pred::p(0), lbl_after_experts, Ctrl::stall(5));

    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_exp_loop = a.label();
    a.bind(lbl_exp_loop);

    // Load `tok_entries[m * top_k + j]` -> `R_ENTRY[0..4] = [exp_slot, dst_slot, rw_bits, k_limit]`
    a.imad(R_SC[0], R_M, Src::Cbuf(0, P_TOPK), Src::Reg(R_J), false, Ctrl::stall(6));
    a.mov(R_SC[1], Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_TENT), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_ENTRY, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Decode exact `rw = m_rw * 2^e_rw` (`rw_bits` in `R_ENTRY + 2`); skip expert if `rw == 0` or NaN/Inf!
    a.lop3(R_SC[0], R_ENTRY + 2, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(1)); // rw_mag
    a.shf_r_u32(R_SRW, RZ, Src::Imm(31), R_ENTRY + 2, Ctrl::stall(6)); // rw_sign
    a.isetp(0, IntCmp::Eq, false, R_SC[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ge, false, R_SC[0], Src::Imm(0x7F80_0000), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    let lbl_next_exp = a.label();
    a.bra(Pred::p(0), lbl_next_exp, Ctrl::stall(5));

    a.shf_r_u32(R_SC[1], RZ, Src::Imm(23), R_SC[0], Ctrl::stall(1)); // exp_raw
    a.lop3(R_SC[2], R_SC[0], Src::Imm(0x007F_FFFF), RZ, 0xC0, Ctrl::stall(6)); // frac
    a.isetp(0, IntCmp::Eq, false, R_SC[1], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(R_SC[3], R_SC[2], Src::Imm(0x0080_0000), RZ, 0xFC, Ctrl::stall(1));
    a.iadd3(R_SC[4], R_SC[1], Src::Imm((-150i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_MRW, R_SC[2], Src::Reg(R_SC[3]), Pred::p(0), Ctrl::stall(1));
    a.mov(R_SC[5], Src::Imm((-149i32) as u32), Ctrl::stall(6));
    a.sel(R_ERW, R_SC[5], Src::Reg(R_SC[4]), Pred::p(0), Ctrl::stall(6));
    // Strip trailing zeros from `R_MRW` (`tz = FLO(m_rw & -m_rw)`) so `R_ERW` is canonical!
    emit_neg_s32(&mut a, R_SC[0], R_MRW);
    a.lop3(R_SC[0], R_MRW, Src::Reg(R_SC[0]), RZ, 0xC0, Ctrl::stall(6));
    a.flo_u32(R_SC[0], Src::Reg(R_SC[0]), Ctrl::stall(5).with_wr(0));
    a.shf_r_u32(R_MRW, RZ, Src::Reg(R_SC[0]), R_MRW, Ctrl::stall(1).with_wait(1 << 0));
    a.iadd3(R_ERW, R_ERW, Src::Reg(R_SC[0]), Src::Reg(RZ), None, Ctrl::stall(6));

    // Load `D_p4[dst_slot, col]`, `q_exp_h[dst_slot]`, `sp_cnt_h[dst_slot]`, and `slot_meta[exp_slot]` W2 fields!
    a.imad(R_SC[0], R_ENTRY + 1, Src::Reg(R_N), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.mov(R_SC[1], Src::Imm(16), Ctrl::stall(1));
    a.mov(R_SC[2], Src::Imm(4), Ctrl::stall(1));
    a.mov(R_SC[3], Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_DP4), false, Ctrl::stall(1));
    a.imad_wide(R_APTR, R_ENTRY + 1, Src::Reg(R_SC[2]), Src::Cbuf(0, P_QH), false, Ctrl::stall(1));
    a.imad_wide(R_BPTR, R_ENTRY + 1, Src::Reg(R_SC[2]), Src::Cbuf(0, P_SCH), false, Ctrl::stall(1));
    a.imad_wide(R_PAIR, R_ENTRY, Src::Reg(R_SC[3]), Src::Cbuf(0, P_SMETA), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_P4, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_QEXP, R_APTR, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e(MemSize::B32, R_SPCNT, R_BPTR, 0, Ctrl::stall(1).with_wr(2));
    a.ldg_e(MemSize::B128, R_META4, R_PAIR, 32, Ctrl::stall(1).with_wr(3)); // [w2_ro_va, w2_rb_va]
    a.ldg_e(MemSize::B32, R_W2B, R_PAIR, 48, Ctrl::stall(5).with_wr(4)); // base_packed
    a.nop(Ctrl::stall(1).with_wait(0b11111));

    // Combine `[p0..p3]` -> exact signed 96-bit `(R_V0, R_V1, R_V2)` & add `dense * rw` into 320-bit `R_ACC`!
    emit_p4_combine_i96(
        &mut a, R_P4, R_P4 + 1, R_P4 + 2, R_P4 + 3, R_V0, R_V1, R_V2,
        [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5]],
    );
    a.shf_r_u32(R_W2B, RZ, Src::Imm(16), R_W2B, Ctrl::stall(6));
    a.lop3(R_W2B, R_W2B, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6)); // w2_base_e8m0
    a.iadd3(R_EXP, R_QEXP, Src::Imm((-128i32) as u32), Src::Reg(R_W2B), None, Ctrl::stall(6));
    emit_add_i96_times_rw_to_320(
        &mut a, R_ACC, R_V0, R_V1, R_V2, R_EXP, R_MRW, R_ERW, R_SRW, R_PAIR,
        [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5], R_SC[6], R_SC[7], R_SC[8]],
    );

    // (B) Rare W2 blocks on this row (`0.56%` of rows -> 99.44% skip immediately!)
    // Use two 4-byte-aligned `LDG.E.32` loads (never `LDG.E.64` on odd `col * 4`!).
    a.shf_l(R_SC[0], R_COL, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTMP, R_META4, R_SC[0], 1);
    a.ldg_e_const(MemSize::B32, R_PAIR, R_PTMP, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_PAIR + 1, R_PTMP, 4, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_PAIR, Src::Reg(R_PAIR + 1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_rare = a.label();
    a.bra(Pred::p(0), lbl_after_rare, Ctrl::stall(5));

    a.mov(R_R0, Src::Reg(R_PAIR), Ctrl::stall(1));
    a.mov(R_R1, Src::Reg(R_PAIR + 1), Ctrl::stall(1));
    // Compute `R_BPTR = H_raw + dst_slot * (K * 2)` & `R_APTR = w2_rb_va + R_R0 * 24`
    a.mov(R_SC[0], Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_l(R_SC[0], R_SC[0], Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_BPTR, R_ENTRY + 1, Src::Reg(R_SC[0]), Src::Cbuf(0, P_HRAW), false, Ctrl::stall(1));
    a.mov(R_SC[1], Src::Imm(24), Ctrl::stall(6));
    a.imad_wide(R_APTR, R_R0, Src::Reg(R_SC[1]), Src::Reg(R_META4 + 2), false, Ctrl::stall(6));

    // Effective Divisible k_limit in blocks (`k_blk_lim = (k_limit != 0 ? k_limit : K) >> 5`)
    a.isetp(0, IntCmp::Ne, false, R_ENTRY + 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_SC[0], Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.sel(R_SC[0], R_ENTRY + 3, Src::Reg(R_SC[0]), Pred::p(0), Ctrl::stall(6));
    a.shf_r_u32(R_V2, RZ, Src::Imm(5), R_SC[0], Ctrl::stall(6)); // k_blk_lim

    let lbl_rb = a.label();
    a.bind(lbl_rb);
    a.ldg_e_const(MemSize::B64, R_PAIR, R_APTR, 0, Ctrl::stall(5).with_wr(0));
    a.shf_r_u32(R_KBLK, RZ, Src::Imm(16), R_PAIR, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Ge, false, R_KBLK, Src::Reg(R_V2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_rb_next = a.label();
    a.bra(Pred::p(0), lbl_rb_next, Ctrl::stall(5)); // Skip rare block beyond Divisible k_limit!

    // Load all 16 immutable rare weight bytes via read-only `LDG.E.CONSTANT` in 1 batch (`4 × LDG.E.32` -> `R_P4[0..4]`)!
    a.ldg_e_const(MemSize::B32, R_P4, R_APTR, 8, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_P4 + 1, R_APTR, 12, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_P4 + 2, R_APTR, 16, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_P4 + 3, R_APTR, 20, Ctrl::stall(5).with_wr(1));
    a.lop3(R_EW, R_PAIR + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_EW, R_EW, Src::Imm((-128i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
    a.mov(R_JJ, Src::Reg(RZ), Ctrl::stall(6));

    // Loop `R_JJ = 0..8` (`4` elements/iter via 1 coalesced L2-coherent `LDG.E.64` into 2-aligned `R_SC[8..9]`!)
    let lbl_j = a.label();
    a.bind(lbl_j);
    a.lea(R_SC[0], R_KBLK, Src::Reg(RZ), 6, None, Ctrl::stall(6)); // kblk * 64 B
    a.lea(R_SC[0], R_JJ, Src::Reg(R_SC[0]), 3, None, Ctrl::stall(6)); // + jj * 8 B
    emit_add_u64_reg(&mut a, R_PTMP, R_BPTR, R_SC[0], 1);
    a.ldg_e(MemSize::B64, R_SC[8], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    a.mov(R_SUB, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_sub = a.label();
    a.bind(lbl_sub);
    let lbl_sub_skip = a.label();
    a.shf_l(R_SC[2], R_SUB, Src::Imm(2), RZ, Ctrl::stall(1)); // 0, 4, 8, 12
    a.lop3(R_SC[3], R_SUB, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_SC[4], R_SUB, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_SC[0], RZ, Src::Reg(R_SC[2]), R_P4, Ctrl::stall(1));
    a.shf_l(R_SC[3], R_SC[3], Src::Imm(4), RZ, Ctrl::stall(1)); // 0 or 16
    a.isetp(0, IntCmp::Ne, false, R_SC[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_SC[1], R_SC[9], Src::Reg(R_SC[8]), Pred::p(0), Ctrl::stall(6));
    a.shf_r_u32(R_SC[1], RZ, Src::Reg(R_SC[3]), R_SC[1], Ctrl::stall(6));
    a.lop3(R_SC[0], R_SC[0], Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_SC[1], R_SC[1], Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));

    emit_decode_e2m1_x2_s32(&mut a, R_SC[2], R_SC[0], R_SC[3], R_SC[4], 0);
    a.lop3(R_SC[3], R_SC[1], Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_SC[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Eq, false, R_SC[3], Src::Reg(RZ), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    a.isetp(0, IntCmp::Gt, false, R_SC[3], Src::Imm(0x7F7F), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub_skip, Ctrl::stall(5));

    a.shf_r_u32(R_SC[4], RZ, Src::Imm(7), R_SC[3], Ctrl::stall(1));
    a.lop3(R_SC[5], R_SC[3], Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_SC[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.lop3(R_SC[6], R_SC[5], Src::Imm(0x80), RZ, 0xFC, Ctrl::stall(1));
    a.iadd3(R_SC[7], R_SC[4], Src::Imm((-134i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_SC[5], R_SC[5], Src::Reg(R_SC[6]), Pred::p(0), Ctrl::stall(1));
    a.mov(R_SC[6], Src::Imm((-133i32) as u32), Ctrl::stall(6));
    a.sel(R_SC[7], R_SC[6], Src::Reg(R_SC[7]), Pred::p(0), Ctrl::stall(6));
    a.shf_r_u32(R_SC[4], RZ, Src::Imm(15), R_SC[1], Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_SC[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(&mut a, R_SC[6], R_SC[5]);
    a.sel(R_SC[5], R_SC[6], Src::Reg(R_SC[5]), Pred::p(0), Ctrl::stall(6));

    a.imad(R_SC[0], R_SC[2], Src::Reg(R_SC[5]), Src::Reg(RZ), true, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_SRW, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(&mut a, R_SC[1], R_SC[0]);
    a.sel(R_SC[0], R_SC[1], Src::Reg(R_SC[0]), Pred::p(0), Ctrl::stall(6));
    a.imad_wide(R_PAIR, R_SC[0], Src::Reg(R_MRW), Src::Reg(RZ), true, Ctrl::stall(6));
    a.iadd3(R_SC[7], R_SC[7], Src::Reg(R_EW), Src::Reg(R_ERW), None, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(&mut a, R_ACC, R_PAIR, R_PAIR + 1, R_SC[7], [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5]]);
    a.bind(lbl_sub_skip);

    a.iadd3(R_SUB, R_SUB, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_SUB, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sub, Ctrl::stall(5));

    a.shf_r_u32_lo(R_P4, R_P4, Src::Imm(16), R_P4 + 1, Ctrl::stall(1));
    a.shf_r_u32_lo(R_P4 + 1, R_P4 + 1, Src::Imm(16), R_P4 + 2, Ctrl::stall(1));
    a.shf_r_u32_lo(R_P4 + 2, R_P4 + 2, Src::Imm(16), R_P4 + 3, Ctrl::stall(1));
    a.shf_r_u32(R_P4 + 3, RZ, Src::Imm(16), R_P4 + 3, Ctrl::stall(6));
    a.iadd3(R_JJ, R_JJ, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_JJ, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_j, Ctrl::stall(5));

    a.bind(lbl_rb_next);
    emit_add_u64_imm(&mut a, R_APTR, 24, 1);
    a.iadd3(R_R0, R_R0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_R0, Src::Reg(R_R1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_rb, Ctrl::stall(5));
    a.bind(lbl_after_rare);

    // (C) Sparse `H_bf16` tail (`0.00%` triggered on real DS4 with `P = 4`! Kept 100% exact for adversarial outliers!)
    a.isetp(0, IntCmp::Eq, false, R_SPCNT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_next_exp, Ctrl::stall(5));

    // Setup W2_row (`R_APTR`), S2_row (`R_BPTR`), and `sp_buf[dst_slot]` (`R_META4[0..1]`)
    a.mov(R_SC[0], Src::Cbuf(0, P_WSTR), Ctrl::stall(1));
    a.mov(R_SC[1], Src::Cbuf(0, P_SSTR), Ctrl::stall(1));
    a.mov(R_SC[2], Src::Cbuf(0, P_MAXSP), Ctrl::stall(6));
    a.imad_wide(R_APTR, R_ENTRY, Src::Reg(R_SC[0]), Src::Cbuf(0, P_W2), false, Ctrl::stall(1));
    a.imad_wide(R_BPTR, R_ENTRY, Src::Reg(R_SC[1]), Src::Cbuf(0, P_S2), false, Ctrl::stall(1));
    a.shf_l(R_SC[2], R_SC[2], Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad_wide(R_META4, R_ENTRY + 1, Src::Reg(R_SC[2]), Src::Cbuf(0, P_SPH), false, Ctrl::stall(6));

    if is_hmma_layout {
        // W_hmma tile base = (col >> 4) * (K * 8) + (col & 15) * 16;
        // S_hmma tile base = (col >> 4) * (s_row_stride * 16) + (col & 15)
        a.shf_r_u32(R_SC[3], RZ, Src::Imm(4), R_COL, Ctrl::stall(1)); // nt = col >> 4
        a.lop3(R_SC[4], R_COL, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // r = col & 15
        a.mov(R_SC[0], Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_l(R_SC[0], R_SC[0], Src::Imm(3), RZ, Ctrl::stall(6)); // K * 8
        a.imad(R_SC[0], R_SC[3], Src::Reg(R_SC[0]), Src::Reg(RZ), false, Ctrl::stall(6));
        a.lea(R_SC[0], R_SC[4], Src::Reg(R_SC[0]), 4, None, Ctrl::stall(6)); // + r * 16
        a.mov(R_SC[1], Src::Cbuf(0, P_SRSTR), Ctrl::stall(6));
        a.shf_l(R_SC[1], R_SC[1], Src::Imm(4), RZ, Ctrl::stall(6)); // srstr * 16
        a.imad(R_SC[1], R_SC[3], Src::Reg(R_SC[1]), Src::Reg(R_SC[4]), false, Ctrl::stall(6)); // + r
        emit_add_u64_reg(&mut a, R_APTR, R_APTR, R_SC[0], 1);
        emit_add_u64_reg(&mut a, R_BPTR, R_BPTR, R_SC[1], 1);
    } else {
        a.mov(R_SC[0], Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_r_u32(R_SC[0], RZ, Src::Imm(1), R_SC[0], Ctrl::stall(6)); // K / 2
        a.imad(R_SC[0], R_COL, Src::Reg(R_SC[0]), Src::Reg(RZ), false, Ctrl::stall(1));
        a.imad(R_SC[1], R_COL, Src::Cbuf(0, P_SRSTR), Src::Reg(RZ), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_APTR, R_APTR, R_SC[0], 1);
        emit_add_u64_reg(&mut a, R_BPTR, R_BPTR, R_SC[1], 1);
    }

    a.iadd3(R_EW, R_W2B, Src::Imm((-128i32) as u32), Src::Reg(RZ), None, Ctrl::stall(1)); // base_e8m0 - 128
    a.mov(R_JJ, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_sp = a.label();
    a.bind(lbl_sp);
    a.shf_l(R_SC[0], R_JJ, Src::Imm(3), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTMP, R_META4, R_SC[0], 1);
    a.ldg_e(MemSize::B64, R_PAIR, R_PTMP, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_SC[6], R_PAIR, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0)); // kk
    a.shf_r_s32(R_SC[7], RZ, Src::Imm(16), R_PAIR, Ctrl::stall(1)); // mant_s32
    a.shf_l(R_SC[8], R_PAIR + 1, Src::Imm(16), RZ, Ctrl::stall(6));
    a.shf_r_s32(R_SC[8], RZ, Src::Imm(16), R_SC[8], Ctrl::stall(1)); // exp_s32

    // Read `W2_dense[col, kk >> 1]` (already 0 on rare blocks!) & `S2_2bit[col, kk >> 7]`
    // Wait for `wr(0)` BEFORE reusing `R_PTMP` (Volta `LDG.E.CONSTANT` does NOT fence `rd_bar` across cache-miss replay!).
    if is_hmma_layout {
        // Natural linear nibble order in W_hmma: w_off_in_tile = ((kk >> 5) << 8) + ((kk & 31) >> 1)
        a.shf_r_u32(R_SC[0], RZ, Src::Imm(5), R_SC[6], Ctrl::stall(1)); // kk >> 5
        a.lop3(R_SC[1], R_SC[6], Src::Imm(31), RZ, 0xC0, Ctrl::stall(6)); // kk & 31
        a.shf_r_u32(R_SC[1], RZ, Src::Imm(1), R_SC[1], Ctrl::stall(6)); // (kk & 31) >> 1
        a.lea(R_SC[0], R_SC[0], Src::Reg(R_SC[1]), 8, None, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTMP, R_APTR, R_SC[0], 1);
        a.ldg_e_const(MemSize::B8, R_SC[9], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        // s_off_in_tile = (kk >> 7) << 4
        a.shf_r_u32(R_SC[0], RZ, Src::Imm(7), R_SC[6], Ctrl::stall(6).with_wait(1 << 0));
        a.shf_l(R_SC[0], R_SC[0], Src::Imm(4), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTMP, R_BPTR, R_SC[0], 1);
        a.ldg_e_const(MemSize::B8, R_SC[5], R_PTMP, 0, Ctrl::stall(5).with_wr(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
    } else {
        a.shf_r_u32(R_SC[0], RZ, Src::Imm(1), R_SC[6], Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTMP, R_APTR, R_SC[0], 1);
        a.ldg_e_const(MemSize::B8, R_SC[9], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        a.shf_r_u32(R_SC[0], RZ, Src::Imm(7), R_SC[6], Ctrl::stall(6).with_wait(1 << 0)); // (kk >> 5) >> 2
        emit_add_u64_reg(&mut a, R_PTMP, R_BPTR, R_SC[0], 1);
        a.ldg_e_const(MemSize::B8, R_SC[5], R_PTMP, 0, Ctrl::stall(5).with_wr(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
    }

    a.lop3(R_SC[1], R_SC[6], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SC[1], R_SC[1], Src::Imm(2), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_SC[9], RZ, Src::Reg(R_SC[1]), R_SC[9], Ctrl::stall(6));
    a.lop3(R_SC[9], R_SC[9], Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(6));
    emit_decode_e2m1_x2_s32(&mut a, R_SC[2], R_SC[9], R_SC[3], R_SC[4], 0);
    a.isetp(0, IntCmp::Eq, false, R_SC[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_sp_next = a.label();
    a.bra(Pred::p(0), lbl_sp_next, Ctrl::stall(5));

    // Scale `w_i <<= code` (`code = (s_byte >> (((kk >> 5) & 3) * 2)) & 3`)
    a.shf_r_u32(R_SC[0], RZ, Src::Imm(5), R_SC[6], Ctrl::stall(6));
    a.lop3(R_SC[0], R_SC[0], Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SC[0], R_SC[0], Src::Imm(1), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_SC[5], RZ, Src::Reg(R_SC[0]), R_SC[5], Ctrl::stall(6));
    a.lop3(R_SC[5], R_SC[5], Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_SC[2], R_SC[2], Src::Reg(R_SC[5]), RZ, Ctrl::stall(6)); // w_i ∈ [-48, +48]

    // Exact `prod = (w_i * sp_mant) * m_rw` (signed 32×32 -> signed 64-bit!)
    a.imad(R_SC[0], R_SC[2], Src::Reg(R_SC[7]), Src::Reg(RZ), true, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_SRW, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    emit_neg_s32(&mut a, R_SC[1], R_SC[0]);
    a.sel(R_SC[0], R_SC[1], Src::Reg(R_SC[0]), Pred::p(0), Ctrl::stall(6));
    a.imad_wide(R_PAIR, R_SC[0], Src::Reg(R_MRW), Src::Reg(RZ), true, Ctrl::stall(6));
    a.iadd3(R_SC[8], R_SC[8], Src::Reg(R_EW), Src::Reg(R_ERW), None, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(&mut a, R_ACC, R_PAIR, R_PAIR + 1, R_SC[8], [R_SC[0], R_SC[1], R_SC[2], R_SC[3], R_SC[4], R_SC[5]]);

    a.bind(lbl_sp_next);
    a.iadd3(R_JJ, R_JJ, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_JJ, Src::Reg(R_SPCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sp, Ctrl::stall(5));

    a.bind(lbl_next_exp);
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_KLOC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exp_loop, Ctrl::stall(5));

    a.bind(lbl_after_experts);

    if out_f32_scatter {
        // Exact IEEE-754 RNE `f32` from 320-bit `R_ACC` -> `STG.E.32` to `out_f32[global_tok[m], col]`!
        emit_320_to_f32_rne(
            &mut a,
            R_P4,
            R_ACC,
            [R_V0, R_V1, R_V2, R_EXP, R_R0, R_R1, R_EW, R_KBLK],
        );
        a.mov(R_SC[1], Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_M, Src::Reg(R_SC[1]), Src::Cbuf(0, P_GTOK), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_SC[2], R_PTMP, 0, Ctrl::stall(5).with_wr(0));
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        a.imad(R_SC[0], R_SC[2], Src::Reg(R_N), Src::Reg(R_COL), false, Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_OUT), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTMP, R_P4, 0, Ctrl::stall(5));
    } else {
        // --- Pack exact 320-bit `R_ACC` -> 16-byte `BinnedAcc16` -> `1 × STG.E.128` straight to `ar_out_va`! ---
        // Reuse R_V0=sign, R_V1=top_lo, R_V2=top_hi, R_EXP=mid_lo, R_R0=mid_hi, R_R1=lo_lo, R_EW=lo_hi, R_KBLK=base_bin
        // R_SC[6]=blo, R_SC[7]=bhi; final 16 B packed in `R_P4[0..4]` (4-aligned!)
        emit_abs_320(&mut a, R_ACC, R_V0, R_SC[0]);
        a.mov(R_V1, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_V2, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_EXP, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_R0, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_R1, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_EW, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_KBLK, Src::Reg(RZ), Ctrl::stall(1));
        a.isetp(3, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3 = found

        for b in (0u8..8u8).rev() {
            let base_w = ((b as usize) * 40) / 32;
            let bit_off = ((b as usize) * 40) % 32;
            let w0 = R_ACC + base_w as u8;
            let w1 = R_ACC + (base_w + 1) as u8;
            if bit_off == 0 {
                a.mov(R_SC[6], Src::Reg(w0), Ctrl::stall(1));
                a.lop3(R_SC[7], w1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
            } else {
                a.shf_r_u32_lo(R_SC[6], w0, Src::Imm(bit_off as u32), w1, Ctrl::stall(1));
                a.shf_r_u32(R_SC[7], RZ, Src::Imm(bit_off as u32), w1, Ctrl::stall(6));
                a.lop3(R_SC[7], R_SC[7], Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
            }
            a.lop3(R_SC[0], R_SC[6], Src::Reg(R_SC[7]), RZ, 0xFC, Ctrl::stall(6));
            a.isetp(0, IntCmp::Ne, false, R_SC[0], Src::Reg(RZ), Pred::not_p(3), PredOp::And, Ctrl::stall(13));
            a.isetp(1, IntCmp::Eq, false, R_KBLK, Src::Imm((b + 1) as u32), Pred::p(3), PredOp::And, Ctrl::stall(13));
            a.isetp(2, IntCmp::Eq, false, R_KBLK, Src::Imm((b + 2) as u32), Pred::p(3), PredOp::And, Ctrl::stall(13));
            a.guarded(Pred::p(0), |a| {
                a.mov(R_V1, Src::Reg(R_SC[6]), Ctrl::stall(1));
                a.mov(R_V2, Src::Reg(R_SC[7]), Ctrl::stall(1));
                a.mov(R_KBLK, Src::Imm(b as u32), Ctrl::stall(1));
            });
            a.guarded(Pred::p(1), |a| {
                a.mov(R_EXP, Src::Reg(R_SC[6]), Ctrl::stall(1));
                a.mov(R_R0, Src::Reg(R_SC[7]), Ctrl::stall(1));
            });
            a.guarded(Pred::p(2), |a| {
                a.mov(R_R1, Src::Reg(R_SC[6]), Ctrl::stall(1));
                a.mov(R_EW, Src::Reg(R_SC[7]), Ctrl::stall(1));
            });
            a.isetp(3, IntCmp::Ne, false, R_SC[0], Src::Reg(RZ), Pred::p(3), PredOp::Or, Ctrl::stall(13));
        }

        // Pack into `R_P4[0..4]` (`BinnedAcc16`, 16 bytes; canonical `[0, 0, 0, 0]` if `!P3`!):
        //   w0 = top_lo
        //   w1 = (top_hi & 0xFF) | (mid_lo << 8)
        //   w2 = (SHF.R.U32_LO(mid_lo, 24, mid_hi) & 0xFFFF) | (lo_lo << 16)
        //   w3 = SHF.R.U32_LO(lo_lo, 16, lo_hi) | (base_bin << 24) | (sign << 27) | (1 << 28)
        a.mov(R_P4, Src::Reg(R_V1), Ctrl::stall(1));
        a.shf_l(R_SC[0], R_EXP, Src::Imm(8), RZ, Ctrl::stall(6));
        a.lop3(R_P4 + 1, R_V2, Src::Reg(R_SC[0]), RZ, 0xFC, Ctrl::stall(1));
        a.shf_r_u32_lo(R_SC[1], R_EXP, Src::Imm(24), R_R0, Ctrl::stall(1));
        a.shf_l(R_SC[2], R_R1, Src::Imm(16), RZ, Ctrl::stall(6));
        a.lop3(R_SC[1], R_SC[1], Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_P4 + 2, R_SC[1], Src::Reg(R_SC[2]), RZ, 0xFC, Ctrl::stall(1));
        a.shf_r_u32_lo(R_SC[3], R_R1, Src::Imm(16), R_EW, Ctrl::stall(6));
        a.shf_l(R_SC[4], R_KBLK, Src::Imm(24), RZ, Ctrl::stall(6));
        // `R_V0` from `emit_abs_320` holds `0x8000_0000` (bit 31) if negative -> `>> 4` puts `neg` in bit 27!
        a.shf_r_u32(R_SC[5], RZ, Src::Imm(4), R_V0, Ctrl::stall(6));
        a.lop3(R_P4 + 3, R_SC[3], Src::Reg(R_SC[4]), R_SC[5], 0xFE, Ctrl::stall(6));
        a.lop3(R_P4 + 3, R_P4 + 3, Src::Imm(1u32 << 28), RZ, 0xFC, Ctrl::stall(6));
        // Zero w3 (and w0..w2) if `!P3` (exact zero!)
        for r in R_P4..R_P4 + 4 {
            a.sel(r, r, Src::Reg(RZ), Pred::p(3), Ctrl::stall(1));
        }

        a.imad(R_SC[0], R_M, Src::Reg(R_N), Src::Reg(R_COL), false, Ctrl::stall(6));
        a.mov(R_SC[1], Src::Imm(16), Ctrl::stall(6));
        a.imad_wide(R_PTMP, R_SC[0], Src::Reg(R_SC[1]), Src::Cbuf(0, P_OUT), false, Ctrl::stall(6));
        a.stg_e(MemSize::B128, R_PTMP, R_P4, 0, Ctrl::stall(5));
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (is_hmma_layout, out_f32_scatter) {
            (true, true) => "sass_exact_moe_p4_dn_reduce_f32_add_hmma_sm70".to_string(),
            (true, false) => "sass_exact_moe_p4_dn_reduce_binned16_hmma_sm70".to_string(),
            (false, _) => "sass_exact_moe_p4_dn_reduce_binned16_sm70".to_string(),
        },
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// 7. PR #25 Zero-SMEM `EXMOE-IDP4A` (`IDP.4A.S8.S8` + `PRMT` LUT) Kernels!
// ============================================================================

/// PR #25 **Zero-SMEM, Zero-`BAR.SYNC`, Zero-`HMMA`, Zero-`F2I` Drain `EXMOE-IDP4A` (`P = 4` `32`-bit)** (`g_max ∈ {1, 2, 4}`)!
///
/// Breaks Volta GV100's `442 GB/s` `HMMA.884` wall cleanly to **`~770 GB/s` (PG500) / `~880+ GB/s` (V100S)**:
/// - **ZERO duplicate `W` loads (`512 B` of unique `W` per plain `LDG.E.128` -> `990 GB/s` HBM2 ceiling, zero constant-cache replay!)**:
///   1 warp (`block_x = 32`) maps `r = lane & 15` (`16` rows) and `kh = lane >> 4` (`2` consecutive `k32` blocks)
///   directly onto natural linear `W_hmma[N/16, K/32, 16, 16]` (`100%` coalesced 16-sector loads!).
/// - **Exact `P = 4` (`32 B/k8` = `2 × LDG.E.128` aligned L1 sector!) + `15`-insn `PRMT` LUT + `8 * g` `IDP.4A.S8.S8`**:
///   - `W13` (`FP16`): `q_exp = -24` ALWAYS (0 subnormal loss!) + optional `hi_list` (`{k, d4, d5}` for `|x| >= 127.5`) folded in
///     epilogue in `< 0.5 us` (0 overhead on 99.99% of rows, 100% bit-exact across ALL finite FP16 `±2^-24..±65504.0`!).
///   - `W2` (`BF16`): `q_exp = max(max_msb - 29, -133)` (`|d3| <= 64 << 127` ALWAYS!) + sparse tail in `dn_reduce_b16_hmma`!
/// - **`g_max = 1`: `D = 4` (`K = 256`/iter, `64` regs = `32` warps/SM, `< 10 KiB` L0 I-cache!)**
/// - **`g_max = 2`: `D = 2` (`K = 128`/iter, `64` regs = `32` warps/SM, `< 7 KiB` L0 I-cache!)**
/// - **`g_max = 4`: `D = 2` (`K = 128`/iter, `80` regs = `24` warps/SM, `< 10 KiB` L0 I-cache!)**
///
/// - `block = 32` (`1` warp = `16` rows), `smem = 0`, `barriers = 0`
/// - `grid = (N / 16, n_groups, 2)` (`is_w13 = true`) or `(N / 16, n_groups, 1)` (`is_w13 = false`)
/// - Param buffer:
///   - `is_w13 = true` (`108 B`): `0x160..0x1B8` (same as PR #24) + `0x1B8: hi_cnt_va (u64)`, `0x1C0: hi_buf_va (u64)`, `0x1C8: max_hi (u32)`
///   - `is_w13 = false` (`64 B`): `0x160..0x1A0` (same as PR #24)
pub fn emit_exmoe_idp4a_sm70(is_w13: bool, g_max: usize) -> GeneratedKernel {
    assert!(g_max == 1 || g_max == 2 || g_max == 4, "g_max must be 1, 2, or 4");
    let mut a = Sm70Asm::new();

    let (p_ap, p_desc, p_n, p_k, p_wstr, p_sstr, p_srstr, p_kpstr) = if is_w13 {
        (0x160u16, 0x198u16, 0x1A0u16, 0x1A4u16, 0x1A8u16, 0x1ACu16, 0x1B0u16, 0x1B4u16)
    } else {
        (0x160u16, 0x180u16, 0x188u16, 0x18Cu16, 0x190u16, 0x194u16, 0x198u16, 0x19Cu16)
    };
    const P_HICNT: u16 = 0x1B8;
    const P_HIBUF: u16 = 0x1C0;
    const P_MAXHI: u16 = 0x1C8;

    let g = g_max as u8;
    let d_stages: u8 = if g_max == 1 { 4 } else { 2 };
    let n_planes: u8 = if is_w13 { 4 } else { 6 };

    // Exact register map:
    //   - `is_w13` (`P = 4`, `32 B/k8`): double-buffered `X0[0..8]` + `X1[0..8]` on ALL `g1/g2/g4`!
    //     * `g1`: ACC(0..3), W(4..19), X0(20..27), X1(28..35), ptrs(36..41), scalars(42..61) -> 62 regs (64 bucket!)
    //     * `g2`: ACC(0..7), W(8..15), X0(16..23), X1(24..31), ptrs(32..39), scalars(40..59) -> 60 regs (64 bucket!)
    //     * `g4`: ACC(0..15), W(16..23), X0(24..31), X1(32..39), ptrs(40..51), scalars(52..71) -> 72 regs (80 bucket!)
    //   - `!is_w13` (`W2`, `P = 6`, `48 B/k8` -> `45`-bit range, `sp_cnt_h == 0` -> `dn` 41.8 us!):
    //     * `g1`: ACC(0..5), kh2/cur_lo(6..7), W(8..23), X(24..35), ptrs(36..41), scalars(42..60) -> 61 regs (64 bucket!)
    //     * `g2`: ACC(0..11), W(12..19), X(20..31), ptrs(32..39), scalars(40..60) -> 61 regs (64 bucket!)
    //     * `g4`: ACC(0..23), W(24..31), X(32..43), ptrs(44..55), scalars(56..76) -> 77 regs (80 bucket!)
    let (r_w0, r_x, r_x1, r_gw, r_gs, r_ga0, r_kh2, r_cur_lo, sb) = if is_w13 {
        let w0: u8 = if g_max == 1 { 4 } else if g_max == 2 { 8 } else { 16 };
        let x0: u8 = w0 + 4 * d_stages;
        let x1: u8 = x0 + 8;
        let gw: u8 = x1 + 8;
        let gs: u8 = gw + 2;
        let ga0: u8 = gs + 2;
        let s0: u8 = ga0 + 2 * g;
        (w0, x0, x1, gw, gs, ga0, s0, s0 + 1, s0 + 2)
    } else if g_max == 1 {
        (8u8, 24u8, 24u8, 36u8, 38u8, 40u8, 6u8, 7u8, 42u8)
    } else if g_max == 2 {
        (12u8, 20u8, 20u8, 32u8, 34u8, 36u8, 40u8, 41u8, 42u8)
    } else {
        (24u8, 32u8, 32u8, 44u8, 46u8, 48u8, 56u8, 57u8, 58u8)
    };

    let r_cur_hi: u8 = sb;
    let r_s0: u8 = sb + 1;
    let r_s1: u8 = sb + 2;
    let r_lp_lo: u8 = sb + 3;
    let r_lp_hi: u8 = sb + 4;
    let r_ln_lo: u8 = sb + 5;
    let r_ln_hi: u8 = sb + 6;
    let r_c80: u8 = sb + 7;
    let r_ktiles: u8 = sb + 8;
    // `is_w13` never runs the tail loop, so reclaim `r_rem_pack` slot to fit `W13 g1` double-buffered X cleanly in `<= 61`!
    let r_rem_pack: u8 = if is_w13 { 0 } else { sb + 9 };
    let so: u8 = if is_w13 { sb + 9 } else { sb + 10 };
    let r_mag: u8 = so;
    let r_whi: u8 = so + 1;
    let r_mhi: u8 = so + 2;
    let r_mp0: u8 = so + 3;
    let r_mn0: u8 = so + 4;
    let r_sm0: u8 = so + 5;
    let r_mp1: u8 = so + 6;
    let r_mn1: u8 = so + 7;
    let r_sm1: u8 = so + 8;
    debug_assert!(r_sm1 <= if g_max == 4 { 77 } else { 61 }, "r_sm1={} exceeded bucket!", r_sm1);

    a.shfl_war();
    a.s2r(r_mag, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(r_whi, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(r_mhi, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(r_c80, Src::Imm(0x8080_8080), Ctrl::stall(1));
    for r in (0u8..(n_planes * g)).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // desc_ptr = desc_base + by * 256 -> temporarily in `r_ga0`
    a.mov(r_sm0, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(r_ga0, r_mhi, Src::Reg(r_sm0), Src::Cbuf(0, p_desc), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, r_w0, r_ga0, 0, Ctrl::stall(1).with_wr(0));       // slot_id
    a.ldg_e(MemSize::B32, r_w0 + 1, r_ga0, 4, Ctrl::stall(1).with_wr(0));   // g_cnt
    a.ldg_e(MemSize::B32, r_w0 + 2, r_ga0, 200, Ctrl::stall(5).with_wr(0)); // div_limit
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    let lbl_early_exit = a.label();
    a.isetp(0, IntCmp::Eq, false, r_w0 + 1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_early_exit, Ctrl::stall(5));
    if is_w13 {
        a.isetp(0, IntCmp::Ne, false, r_w0 + 2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.shf_l(r_sm0, r_whi, Src::Imm(4), RZ, Ctrl::stall(6)); // bx * 16
        a.isetp(0, IntCmp::Ge, false, r_sm0, Src::Reg(r_w0 + 2), Pred::p(0), PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_early_exit, Ctrl::stall(5));
    }

    // Effective `K_eff` -> `r_ktiles` (K/256 for D=4, K/128 for D=2), plus `r_rem_pack` for `!is_w13` tail!
    a.mov(r_sm0, Src::Cbuf(0, p_k), Ctrl::stall(6));
    if !is_w13 {
        a.isetp(0, IntCmp::Ne, false, r_w0 + 2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(r_sm0, r_w0 + 2, Src::Reg(r_sm0), Pred::p(0), Ctrl::stall(6));
    }
    if d_stages == 4 {
        a.shf_r_u32(r_ktiles, RZ, Src::Imm(8), r_sm0, Ctrl::stall(1)); // K_eff / 256
        if !is_w13 {
            a.shf_r_u32(r_rem_pack, RZ, Src::Imm(5), r_sm0, Ctrl::stall(6)); // K_eff / 32
            a.lop3(r_rem_pack, r_rem_pack, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
        }
    } else {
        a.shf_r_u32(r_ktiles, RZ, Src::Imm(7), r_sm0, Ctrl::stall(1)); // K_eff / 128
        if !is_w13 {
            a.shf_r_u32(r_rem_pack, RZ, Src::Imm(5), r_sm0, Ctrl::stall(6)); // K_eff / 32
            a.lop3(r_rem_pack, r_rem_pack, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        }
    }

    // `r = lane & 15` (`r_mp0`), `kh = lane >> 4` (`r_mn0`), `r_kh2 = kh * 2` (`0` or `2`)
    a.lop3(r_mp0, r_mag, Src::Imm(15), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_mn0, RZ, Src::Imm(4), r_mag, Ctrl::stall(6));
    a.shf_l(r_kh2, r_mn0, Src::Imm(1), RZ, Ctrl::stall(6));

    // Compute `W_hmma` & `S_hmma` base pointers (`r_gw`, `r_gs`) for `slot_id` (`r_w0`) & `nt = bx` (`r_whi`)
    a.mov(r_mp1, Src::Cbuf(0, p_wstr), Ctrl::stall(1));
    a.mov(r_mn1, Src::Cbuf(0, p_sstr), Ctrl::stall(6));
    if is_w13 {
        a.s2r(r_sm1, SR_CTAID_Z, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Ne, false, r_sm1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.imad_wide(r_gw, r_w0, Src::Reg(r_mp1), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
        a.imad_wide(r_gs, r_w0, Src::Reg(r_mn1), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(r_gw, r_w0, Src::Reg(r_mp1), Src::Cbuf(0, 0x178), false, Ctrl::stall(1));
            a.imad_wide(r_gs, r_w0, Src::Reg(r_mn1), Src::Cbuf(0, 0x180), false, Ctrl::stall(6));
        });
        a.nop(Ctrl::stall(6));
    } else {
        a.imad_wide(r_gw, r_w0, Src::Reg(r_mp1), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
        a.imad_wide(r_gs, r_w0, Src::Reg(r_mn1), Src::Cbuf(0, 0x170), false, Ctrl::stall(8));
    }

    // W_hmma offset = bx * (K * 8) + kh * 256 + r * 16
    a.mov(r_sm0, Src::Cbuf(0, p_k), Ctrl::stall(6));
    a.shf_l(r_sm0, r_sm0, Src::Imm(3), RZ, Ctrl::stall(6)); // K * 8
    a.imad(r_sm0, r_whi, Src::Reg(r_sm0), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(r_sm0, r_mn0, Src::Reg(r_sm0), 8, None, Ctrl::stall(6)); // + kh * 256
    a.lea(r_sm0, r_mp0, Src::Reg(r_sm0), 4, None, Ctrl::stall(6)); // + r * 16
    emit_add_u64_reg(&mut a, r_gw, r_gw, r_sm0, 1);

    // S_hmma offset = bx * (s_row_stride * 16) + r
    a.mov(r_sm1, Src::Cbuf(0, p_srstr), Ctrl::stall(6));
    a.shf_l(r_sm1, r_sm1, Src::Imm(4), RZ, Ctrl::stall(6));
    a.imad(r_sm1, r_whi, Src::Reg(r_sm1), Src::Reg(r_mp0), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, r_gs, r_gs, r_sm1, 1);

    // Setup per-token `GA_t = X_i8 + idx[t] * (k_plane_stride * n_planes) + kh * (32 * n_planes)`!
    // For `g4` partial (`g_cnt < 4`), clamp `idx[t >= g_cnt] = idx[0]` -> ZERO branches/predication in inner loop!
    let idx_off = if is_w13 { 8i32 } else { 72i32 };
    for t in 0u8..g {
        let st = if t + 1 == g { 5 } else { 1 };
        if g_max == 4 && t >= 1 {
            a.isetp(3 + t, IntCmp::Gt, false, r_w0 + 1, Src::Imm(t as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.mov(r_x + t, Src::Reg(RZ), Ctrl::stall(1));
            a.guarded(Pred::p(3 + t), |a| {
                a.ldg_e(MemSize::B32, r_x + t, r_ga0, idx_off + (t as i32) * 4, Ctrl::stall(st).with_wr(0));
            });
        } else {
            a.ldg_e(MemSize::B32, r_x + t, r_ga0, idx_off + (t as i32) * 4, Ctrl::stall(st).with_wr(0));
        }
    }
    a.mov(r_sm0, Src::Cbuf(0, p_kpstr), Ctrl::stall(6));
    if is_w13 {
        a.shf_l(r_sm0, r_sm0, Src::Imm(2), RZ, Ctrl::stall(1)); // k_plane_stride * 4
        a.shf_l(r_mn1, r_mn0, Src::Imm(7), RZ, Ctrl::stall(6).with_wait(1 << 0)); // kh * 128
    } else {
        a.mov(r_sm1, Src::Imm(6), Ctrl::stall(1));
        a.mov(r_mp1, Src::Imm(192), Ctrl::stall(6));
        a.imad(r_sm0, r_sm0, Src::Reg(r_sm1), Src::Reg(RZ), false, Ctrl::stall(1)); // k_plane_stride * 6
        a.imad(r_mn1, r_mn0, Src::Reg(r_mp1), Src::Reg(RZ), false, Ctrl::stall(6).with_wait(1 << 0)); // kh * 192
    }
    if g_max == 4 {
        for t in 1u8..g {
            a.sel(r_x + t, r_x + t, Src::Reg(r_x), Pred::p(3 + t), Ctrl::stall(6));
        }
    }
    for t in 0u8..g {
        let ga_t = r_ga0 + t * 2;
        a.imad_wide(ga_t, r_x + t, Src::Reg(r_sm0), Src::Cbuf(0, p_ap), false, Ctrl::stall(8));
        emit_add_u64_reg(&mut a, ga_t, ga_t, r_mn1, 1);
    }

    // Helper 1: Build `lut_pos_lo/hi` & `lut_neg_lo/hi` from `(s_reg >> (kh2 + (is_hi ? 4 : 0))) & 3`!
    let emit_build_lut = |a: &mut Sm70Asm, s_reg: u8, is_hi: bool, wait_mask: u8| {
        if is_hi {
            a.iadd3(r_sm0, r_kh2, Src::Imm(4), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(wait_mask));
            a.shf_r_u32(r_mag, RZ, Src::Reg(r_sm0), s_reg, Ctrl::stall(6));
        } else {
            a.shf_r_u32(r_mag, RZ, Src::Reg(r_kh2), s_reg, Ctrl::stall(6).with_wait(wait_mask));
        }
        a.lop3(r_mag, r_mag, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.mov(r_lp_lo, Src::Imm(0x0302_0100), Ctrl::stall(1));
        a.mov(r_lp_hi, Src::Imm(0x0C08_0604), Ctrl::stall(6));
        a.shf_l(r_lp_lo, r_lp_lo, Src::Reg(r_mag), RZ, Ctrl::stall(1));
        a.shf_l(r_lp_hi, r_lp_hi, Src::Reg(r_mag), RZ, Ctrl::stall(6));
        a.lop3(r_ln_lo, r_lp_lo, Src::Imm(0xFFFF_FF00), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(r_ln_hi, r_lp_hi, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
        a.iadd3(r_ln_lo, r_ln_lo, Src::Imm(0x0101_0100), Src::Reg(RZ), None, Ctrl::stall(1));
        a.iadd3(r_ln_hi, r_ln_hi, Src::Imm(0x0101_0101), Src::Reg(RZ), None, Ctrl::stall(6));
    };

    // Helper 2A: Exact 15-insn `PRMT` LUT unpack `w_reg` -> `(r_cur_lo, r_cur_hi)` (ZERO `-0.0` carry bug!)
    let emit_unpack_only = |a: &mut Sm70Asm, w_reg: u8| {
        a.lop3(r_mag, w_reg, Src::Imm(0x7777_7777), RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32(r_whi, RZ, Src::Imm(16), w_reg, Ctrl::stall(5));
        a.shf_r_u32(r_mhi, RZ, Src::Imm(16), r_mag, Ctrl::stall(1));
        a.prmt(r_mp0, r_lp_lo, Src::Reg(r_mag), r_lp_hi, Ctrl::stall(1).reuse_b());
        a.prmt(r_mn0, r_ln_lo, Src::Reg(r_mag), r_ln_hi, Ctrl::stall(1));
        a.prmt(r_sm0, r_c80, Src::Reg(w_reg), r_c80, Ctrl::stall(3));
        a.prmt(r_mp1, r_lp_lo, Src::Reg(r_mhi), r_lp_hi, Ctrl::stall(1).reuse_b());
        a.prmt(r_mn1, r_ln_lo, Src::Reg(r_mhi), r_ln_hi, Ctrl::stall(1));
        a.prmt(r_sm1, r_c80, Src::Reg(r_whi), r_c80, Ctrl::stall(1));
        a.shf_l(r_mag, r_sm0, Src::Imm(1), RZ, Ctrl::stall(1));
        a.lop3(r_mp0, r_mn0, Src::Reg(r_sm0), r_mp0, 0xE2, Ctrl::stall(4));
        a.shf_l(r_mhi, r_sm1, Src::Imm(1), RZ, Ctrl::stall(1));
        a.lop3(r_mp1, r_mn1, Src::Reg(r_sm1), r_mp1, 0xE2, Ctrl::stall(1));
        a.lop3(r_cur_lo, r_mp0, Src::Reg(r_mag), r_c80, 0xD0, Ctrl::stall(5).reuse_c());
        a.lop3(r_cur_hi, r_mp1, Src::Reg(r_mhi), r_c80, 0xD0, Ctrl::stall(2));
    };

    // Helper 2B: Exact silicon-proven `750–890 GB/s` `IDP4A` kernels:
    //   - `W13` (`P = 4`, `32 B/k8`): `r_x / r_x1` ping-pong (2-chunk cross-`kb` prefetch on `g1` kills cold-L1 L2-miss stall!)
    //   - `W2`  (`P = 6`, `48 B/k8`): `3 × LDG.E.128` + `12 × IDP4A` (`45`-bit range -> `sp_cnt_h == 0` -> `dn` 41.8 us!)
    let emit_idp4a_tok = |a: &mut Sm70Asm, ab: u8, rx: u8, wait_sb: u8| {
        for p in 0u8..n_planes {
            let mut c = Ctrl::stall(1).with_reuse(if p + 1 < n_planes { 0b01 } else { 0 });
            if p == 0 { c = c.with_wait(1 << wait_sb); }
            a.idp4a_s8_s8(ab + p, r_cur_lo, rx + p * 2, ab + p, c);
        }
        for p in 0u8..n_planes {
            let c = Ctrl::stall(1).with_reuse(if p + 1 < n_planes { 0b01 } else { 0 });
            a.idp4a_s8_s8(ab + p, r_cur_hi, rx + p * 2 + 1, ab + p, c);
        }
    };
    let emit_unpack_and_idp4a_u32 = |a: &mut Sm70Asm, w_reg: u8, x_off: i32, preloaded_t0: bool| {
        if is_w13 {
            a.ldg_e(MemSize::B128, r_x, r_ga0, x_off, Ctrl::stall(1).with_wr(4));
            a.ldg_e(MemSize::B128, r_x + 4, r_ga0, x_off + 16, Ctrl::stall(1).with_wr(4));
            if g >= 2 {
                a.ldg_e(MemSize::B128, r_x1, r_ga0 + 2, x_off, Ctrl::stall(1).with_wr(5));
                a.ldg_e(MemSize::B128, r_x1 + 4, r_ga0 + 2, x_off + 16, Ctrl::stall(1).with_wr(5));
            }
            emit_unpack_only(a, w_reg);
            emit_idp4a_tok(a, 0, r_x, 4);
            if g == 4 {
                a.ldg_e(MemSize::B128, r_x, r_ga0 + 4, x_off, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 4, r_ga0 + 4, x_off + 16, Ctrl::stall(1).with_wr(4));
            }
            if g >= 2 {
                emit_idp4a_tok(a, 4, r_x1, 5);
            }
            if g == 4 {
                a.ldg_e(MemSize::B128, r_x1, r_ga0 + 6, x_off, Ctrl::stall(1).with_wr(5));
                a.ldg_e(MemSize::B128, r_x1 + 4, r_ga0 + 6, x_off + 16, Ctrl::stall(1).with_wr(5));
                emit_idp4a_tok(a, 8, r_x, 4);
                emit_idp4a_tok(a, 12, r_x1, 5);
            }
        } else {
            if !preloaded_t0 {
                a.ldg_e(MemSize::B128, r_x, r_ga0, x_off, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 4, r_ga0, x_off + 16, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 8, r_ga0, x_off + 32, Ctrl::stall(1).with_wr(4));
            }
            emit_unpack_only(a, w_reg);
            emit_idp4a_tok(a, 0, r_x, 4);
            for t in 1u8..g {
                let ga_t = r_ga0 + t * 2;
                let ab = t * 6;
                a.ldg_e(MemSize::B128, r_x, ga_t, x_off, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 4, ga_t, x_off + 16, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 8, ga_t, x_off + 32, Ctrl::stall(5).with_wr(4));
                emit_idp4a_tok(a, ab, r_x, 4);
            }
        }
    };

    // --- Main Software-Pipelined Loop (`LDG.E.CONSTANT` on static `W_hmma/S_hmma` keeps `X` HOT in L1!) ---
    let lbl_tail = a.label();
    a.isetp(0, IntCmp::Eq, false, r_ktiles, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_tail, Ctrl::stall(5));

    if d_stages == 4 {
        // Prologue: fire `W0+S0`, `W1`, `W2+S1` (plus 2-chunk `X0`/`X1` lookahead on `W13 g1`!)
        a.ldg_e_const(MemSize::B128, r_w0, r_gw, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B8, r_s0, r_gs, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, r_w0 + 4, r_gw, 512, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, r_w0 + 8, r_gw, 1024, Ctrl::stall(1).with_wr(2));
        a.ldg_e_const(MemSize::B8, r_s1, r_gs, 16, Ctrl::stall(5).with_wr(2));
        if is_w13 {
            a.ldg_e_const(MemSize::B128, r_x, r_ga0, 0, Ctrl::stall(1).with_wr(4));
            a.ldg_e_const(MemSize::B128, r_x + 4, r_ga0, 16, Ctrl::stall(1).with_wr(4));
            a.ldg_e_const(MemSize::B128, r_x1, r_ga0, 32, Ctrl::stall(1).with_wr(5));
            a.ldg_e_const(MemSize::B128, r_x1 + 4, r_ga0, 48, Ctrl::stall(5).with_wr(5));
        }

        let lbl_k256 = a.label();
        a.bind(lbl_k256);
        a.iadd3(r_ktiles, r_ktiles, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
        a.ldg_e_const(MemSize::B128, r_w0 + 12, r_gw, 1536, Ctrl::stall(5).with_wr(3));
        a.isetp(3, IntCmp::Gt, true, r_ktiles, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

        if is_w13 {
            // `W13 g1` 2-chunk cross-`kb` ping-pong (`r_x0/r_x1`):
            // `idx = 0..13` (87.5% of chunks) use `LDG.E.CONSTANT` (uniform 16-way broadcast!) with ZERO modification
            // to `r_ga0` while any `LDG.E.CONSTANT` is in flight; boundary `idx = 14/15` use plain `LDG.E` (0 WAR!).
            let emit_w13_g1_chunk = |a: &mut Sm70Asm, idx: usize, w_reg: u8| {
                let cur_rx = if (idx & 1) == 0 { r_x } else { r_x1 };
                let cur_sb = if (idx & 1) == 0 { 4u8 } else { 5u8 };
                emit_unpack_only(a, w_reg);
                emit_idp4a_tok(a, 0, cur_rx, cur_sb);
                if idx < 14 {
                    let n_idx = idx + 2;
                    let n_off = ((n_idx / 4) as i32) * 256 + ((n_idx % 4) as i32) * 32;
                    a.ldg_e_const(MemSize::B128, cur_rx, r_ga0, n_off, Ctrl::stall(1).with_wr(cur_sb));
                    a.ldg_e_const(MemSize::B128, cur_rx + 4, r_ga0, n_off + 16, Ctrl::stall(1).with_wr(cur_sb));
                } else if idx == 14 {
                    a.guarded(Pred::p(3), |a| {
                        a.ldg_e(MemSize::B128, r_x, r_ga0, 1024, Ctrl::stall(1).with_wr(4));
                        a.ldg_e(MemSize::B128, r_x + 4, r_ga0, 1040, Ctrl::stall(1).with_wr(4));
                    });
                } else {
                    emit_add_u64_imm(a, r_ga0, 1024, 1);
                    a.guarded(Pred::p(3), |a| {
                        a.ldg_e(MemSize::B128, r_x1, r_ga0, 32, Ctrl::stall(1).with_wr(5));
                        a.ldg_e(MemSize::B128, r_x1 + 4, r_ga0, 48, Ctrl::stall(1).with_wr(5));
                    });
                }
            };
            emit_build_lut(&mut a, r_s0, false, 1 << 0);
            for c in 0..4usize { emit_w13_g1_chunk(&mut a, c, r_w0 + c as u8); }

            emit_build_lut(&mut a, r_s0, true, 1 << 1);
            for c in 0..4usize { emit_w13_g1_chunk(&mut a, 4 + c, r_w0 + 4 + c as u8); }

            emit_build_lut(&mut a, r_s1, false, 1 << 2);
            for c in 0..4usize { emit_w13_g1_chunk(&mut a, 8 + c, r_w0 + 8 + c as u8); }

            emit_build_lut(&mut a, r_s1, true, 1 << 3);
            emit_add_u64_imm(&mut a, r_gw, 2048, 1);
            emit_add_u64_imm(&mut a, r_gs, 32, 1);
            a.guarded(Pred::p(3), |a| {
                a.ldg_e_const(MemSize::B128, r_w0, r_gw, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B8, r_s0, r_gs, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B128, r_w0 + 4, r_gw, 512, Ctrl::stall(1).with_wr(1));
                a.ldg_e_const(MemSize::B128, r_w0 + 8, r_gw, 1024, Ctrl::stall(1).with_wr(2));
                a.ldg_e_const(MemSize::B8, r_s1, r_gs, 16, Ctrl::stall(5).with_wr(2));
            });
            for c in 0..4usize { emit_w13_g1_chunk(&mut a, 12 + c, r_w0 + 12 + c as u8); }
        } else {
            // `W2 g1` (`P = 6`, `48 B/k8` = `384 B/k64`): hoist `c=0` `3 × LDG_X` before `emit_build_lut` to hide L2 latency!
            let preload_x0 = |a: &mut Sm70Asm, off: i32| {
                a.ldg_e(MemSize::B128, r_x, r_ga0, off, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 4, r_ga0, off + 16, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 8, r_ga0, off + 32, Ctrl::stall(1).with_wr(4));
            };
            preload_x0(&mut a, 0);
            emit_build_lut(&mut a, r_s0, false, 1 << 0);
            for c in 0u8..4u8 {
                emit_unpack_and_idp4a_u32(&mut a, r_w0 + c, (c as i32) * 48, c == 0);
            }

            preload_x0(&mut a, 384);
            emit_build_lut(&mut a, r_s0, true, 1 << 1);
            for c in 0u8..4u8 {
                emit_unpack_and_idp4a_u32(&mut a, r_w0 + 4 + c, 384 + (c as i32) * 48, c == 0);
            }

            preload_x0(&mut a, 768);
            emit_build_lut(&mut a, r_s1, false, 1 << 2);
            for c in 0u8..4u8 {
                emit_unpack_and_idp4a_u32(&mut a, r_w0 + 8 + c, 768 + (c as i32) * 48, c == 0);
            }

            preload_x0(&mut a, 1152);
            emit_build_lut(&mut a, r_s1, true, 1 << 3);
            emit_add_u64_imm(&mut a, r_gw, 2048, 1);
            emit_add_u64_imm(&mut a, r_gs, 32, 1);
            a.guarded(Pred::p(3), |a| {
                a.ldg_e_const(MemSize::B128, r_w0, r_gw, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B8, r_s0, r_gs, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B128, r_w0 + 4, r_gw, 512, Ctrl::stall(1).with_wr(1));
                a.ldg_e_const(MemSize::B128, r_w0 + 8, r_gw, 1024, Ctrl::stall(1).with_wr(2));
                a.ldg_e_const(MemSize::B8, r_s1, r_gs, 16, Ctrl::stall(5).with_wr(2));
            });
            for c in 0u8..4u8 {
                emit_unpack_and_idp4a_u32(&mut a, r_w0 + 12 + c, 1152 + (c as i32) * 48, c == 0);
            }
            emit_add_u64_imm(&mut a, r_ga0, 1536, 1);
        }
        a.bra(Pred::p(3), lbl_k256, Ctrl::stall(5));
    } else {
        // `D = 2` (`K = 128`/iter): fully unrolled for `W13 g2/g4` (`P=4`) & `W2 g2` (`P=6`); compact `c=0..4` loop for `W2 g4` (`P=6`, < 8 KiB!)
        let k8_bytes: i32 = if is_w13 { 32 } else { 48 };
        let k64_bytes: i32 = if is_w13 { 256 } else { 384 };
        let k128_bytes: u32 = if is_w13 { 512 } else { 768 };

        a.ldg_e_const(MemSize::B128, r_w0, r_gw, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B8, r_s0, r_gs, 0, Ctrl::stall(5).with_wr(0));

        let lbl_k128 = a.label();
        a.bind(lbl_k128);
        a.iadd3(r_ktiles, r_ktiles, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(1));
        a.ldg_e_const(MemSize::B128, r_w0 + 4, r_gw, 512, Ctrl::stall(5).with_wr(1));
        a.isetp(3, IntCmp::Gt, true, r_ktiles, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

        // kb = 0 (`W0`, `S0` lo)
        emit_build_lut(&mut a, r_s0, false, 1 << 0);
        if !is_w13 && g_max == 4 {
            a.mov(r_s1, Src::Imm(4), Ctrl::stall(6));
            let lbl_c0 = a.label();
            a.bind(lbl_c0);
            emit_unpack_and_idp4a_u32(&mut a, r_w0, 0, false);
            for t in 0u8..g {
                emit_add_u64_imm(&mut a, r_ga0 + t * 2, 48, 1);
            }
            a.mov(r_w0, Src::Reg(r_w0 + 1), Ctrl::stall(1));
            a.mov(r_w0 + 1, Src::Reg(r_w0 + 2), Ctrl::stall(1));
            a.mov(r_w0 + 2, Src::Reg(r_w0 + 3), Ctrl::stall(1));
            a.iadd3(r_s1, r_s1, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(0, IntCmp::Gt, true, r_s1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.bra(Pred::p(0), lbl_c0, Ctrl::stall(5));
            for t in 0u8..g {
                emit_add_u64_imm(&mut a, r_ga0 + t * 2, 192, 1);
            }
        } else {
            for c in 0u8..4u8 {
                emit_unpack_and_idp4a_u32(&mut a, r_w0 + c, (c as i32) * k8_bytes, false);
            }
        }

        // kb = 1 (`W1`, `S0` hi)
        emit_build_lut(&mut a, r_s0, true, 1 << 1);
        emit_add_u64_imm(&mut a, r_gw, 1024, 1);
        emit_add_u64_imm(&mut a, r_gs, 16, 1);
        a.guarded(Pred::p(3), |a| {
            a.ldg_e_const(MemSize::B128, r_w0, r_gw, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e_const(MemSize::B8, r_s0, r_gs, 0, Ctrl::stall(5).with_wr(0));
        });
        if !is_w13 && g_max == 4 {
            a.mov(r_s1, Src::Imm(4), Ctrl::stall(6));
            let lbl_c1 = a.label();
            a.bind(lbl_c1);
            emit_unpack_and_idp4a_u32(&mut a, r_w0 + 4, 0, false);
            for t in 0u8..g {
                emit_add_u64_imm(&mut a, r_ga0 + t * 2, 48, 1);
            }
            a.mov(r_w0 + 4, Src::Reg(r_w0 + 5), Ctrl::stall(1));
            a.mov(r_w0 + 5, Src::Reg(r_w0 + 6), Ctrl::stall(1));
            a.mov(r_w0 + 6, Src::Reg(r_w0 + 7), Ctrl::stall(1));
            a.iadd3(r_s1, r_s1, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(0, IntCmp::Gt, true, r_s1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.bra(Pred::p(0), lbl_c1, Ctrl::stall(5));
            for t in 0u8..g {
                emit_add_u64_imm(&mut a, r_ga0 + t * 2, 192, 1);
            }
        } else {
            for c in 0u8..4u8 {
                emit_unpack_and_idp4a_u32(&mut a, r_w0 + 4 + c, k64_bytes + (c as i32) * k8_bytes, false);
            }
            for t in 0u8..g {
                emit_add_u64_imm(&mut a, r_ga0 + t * 2, k128_bytes, 1);
            }
        }
        a.bra(Pred::p(3), lbl_k128, Ctrl::stall(5));
    }

    // --- Compact Tail Loop (`!is_w13` only: handles ALL `K_eff % 32 == 0` including `576` & Divisible `k_limit`!) ---
    a.bind(lbl_tail);
    if !is_w13 {
        let lbl_epi = a.label();
        a.isetp(0, IntCmp::Eq, false, r_rem_pack, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_epi, Ctrl::stall(5));

        // Unpack `r_rem_pack` (`rem_k32 ∈ 1..7`) into `r_rem_pack = remk64` & `r_s1` = `(t_half << 1) | odd32`!
        a.lop3(r_s1, r_rem_pack, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // bit 0 = odd32, bit 1 = t_half (starts 0!)
        a.shf_r_u32(r_rem_pack, RZ, Src::Imm(1), r_rem_pack, Ctrl::stall(6)); // remk64

        let lbl_tloop = a.label();
        a.bind(lbl_tloop);

        // `P1 = is_odd32 (remk64 == 0)`, `P2 = lane_active ((remk64 != 0) || (kh == 0))`
        a.isetp(1, IntCmp::Eq, false, r_rem_pack, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(2, IntCmp::Eq, false, r_kh2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(2, IntCmp::Ne, false, r_rem_pack, Src::Reg(RZ), Pred::p(2), PredOp::Or, Ctrl::stall(13));

        for r in (r_w0..r_w0 + 4).step_by(2) {
            a.cs2r_zero64(r, Ctrl::stall(1));
        }
        a.guarded(Pred::p(2), |a| {
            a.ldg_e_const(MemSize::B128, r_w0, r_gw, 0, Ctrl::stall(5).with_wr(0));
        });
        // `P0 = (t_half == 0)` (bit 1 of `r_s1` == 0)
        a.lop3(r_mag, r_s1, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, r_mag, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.ldg_e_const(MemSize::B8, r_s0, r_gs, 0, Ctrl::stall(5).with_wr(0));
        });
        // CRITICAL: `stall(5)` on `ldg_e(r_s0)` guarantees Volta `SB0` visibility before `wait(1 << 0)`!
        a.iadd3(r_sm1, r_kh2, Src::Imm(4), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        a.sel(r_sm0, r_kh2, Src::Reg(r_sm1), Pred::p(0), Ctrl::stall(6));
        a.shf_r_u32(r_mag, RZ, Src::Reg(r_sm0), r_s0, Ctrl::stall(6));
        a.lop3(r_mag, r_mag, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.mov(r_lp_lo, Src::Imm(0x0302_0100), Ctrl::stall(1));
        a.mov(r_lp_hi, Src::Imm(0x0C08_0604), Ctrl::stall(6));
        a.shf_l(r_lp_lo, r_lp_lo, Src::Reg(r_mag), RZ, Ctrl::stall(1));
        a.shf_l(r_lp_hi, r_lp_hi, Src::Reg(r_mag), RZ, Ctrl::stall(6));
        a.lop3(r_ln_lo, r_lp_lo, Src::Imm(0xFFFF_FF00), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(r_ln_hi, r_lp_hi, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
        a.iadd3(r_ln_lo, r_ln_lo, Src::Imm(0x0101_0100), Src::Reg(RZ), None, Ctrl::stall(1));
        a.iadd3(r_ln_hi, r_ln_hi, Src::Imm(0x0101_0101), Src::Reg(RZ), None, Ctrl::stall(6));

        a.guarded(Pred::not_p(0), |a| {
            emit_add_u64_imm(a, r_gs, 16, 3);
        });
        a.lop3(r_s1, r_s1, Src::Imm(2), RZ, 0x3C, Ctrl::stall(1)); // flip t_half (bit 1)

        // Compact `c = 0..4` loop (reuses dead `r_ktiles` = 4!)
        a.mov(r_ktiles, Src::Imm(4), Ctrl::stall(6));
        let lbl_tc = a.label();
        a.bind(lbl_tc);
        emit_unpack_only(&mut a, r_w0);
        a.nop(Ctrl::stall(6));

        for t in 0u8..g {
            let ga_t = r_ga0 + t * 2;
            let ab = t * 6;
            a.guarded(Pred::p(2), |a| {
                a.ldg_e(MemSize::B128, r_x, ga_t, 0, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 4, ga_t, 16, Ctrl::stall(1).with_wr(4));
                a.ldg_e(MemSize::B128, r_x + 8, ga_t, 32, Ctrl::stall(5).with_wr(4));
            });
            a.nop(Ctrl::stall(1).with_wait(1 << 4));
            a.guarded(Pred::p(2), |a| {
                for p in 0u8..6u8 {
                    let c = Ctrl::stall(1).with_reuse(if p < 5 { 0b01 } else { 0 });
                    a.idp4a_s8_s8(ab + p, r_cur_lo, r_x + p * 2, ab + p, c);
                }
                for p in 0u8..6u8 {
                    let c = Ctrl::stall(1).with_reuse(if p < 5 { 0b01 } else { 0 });
                    a.idp4a_s8_s8(ab + p, r_cur_hi, r_x + p * 2 + 1, ab + p, c);
                }
            });
            emit_add_u64_imm(&mut a, ga_t, 48, 3);
        }
        a.mov(r_w0, Src::Reg(r_w0 + 1), Ctrl::stall(1));
        a.mov(r_w0 + 1, Src::Reg(r_w0 + 2), Ctrl::stall(1));
        a.mov(r_w0 + 2, Src::Reg(r_w0 + 3), Ctrl::stall(1));
        a.iadd3(r_ktiles, r_ktiles, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Gt, true, r_ktiles, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_tc, Ctrl::stall(5));

        emit_add_u64_imm(&mut a, r_gw, 512, 3);
        for t in 0u8..g {
            emit_add_u64_imm(&mut a, r_ga0 + t * 2, 192, 3);
        }
        a.guarded(Pred::not_p(1), |a| {
            a.iadd3(r_rem_pack, r_rem_pack, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
        });
        a.guarded(Pred::p(1), |a| {
            a.lop3(r_s1, r_s1, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6)); // clear bit 0 (odd32 = 0)
        });
        a.lop3(r_mag, r_s1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(r_mag, r_rem_pack, Src::Reg(r_mag), RZ, 0xFC, Ctrl::stall(6));
        a.isetp(0, IntCmp::Ne, false, r_mag, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_tloop, Ctrl::stall(5));
        a.bind(lbl_epi);
    }

    // --- Epilogue: 100% Converged `SHFL.BFLY(16)` + optional `is_w13` `hi_list` (`|x| >= 127.5`) + Exact Radix-`2^8 -> 2^12` + `STG.E.128`! ---
    // Live: `ACC` in `R0 .. R(n_planes * g - 1)` (`<= R15` on `W13` & `W2 g1/g2`, `<= R23` on `W2 g4`)!
    let eb: u8 = if !is_w13 && g_max == 4 { 24 } else { 16 };
    let e_tid: u8 = eb;
    let e_bx: u8 = eb + 1;
    let e_by: u8 = eb + 2;
    let e_bz: u8 = eb + 3;
    let e_st4: u8 = eb + 4;  // 4-aligned STG.E.128 (`20..23` or `28..31`!)
    let e_dptr: u8 = eb + 8; // 2-aligned
    let e_pout: u8 = eb + 10;
    let e_wptr: u8 = eb + 12;
    let e_sptr: u8 = eb + 14;
    let e_hptr: u8 = eb + 16;
    let e_ptmp: u8 = eb + 18;
    let e_r: u8 = eb + 20;
    let e_kh: u8 = eb + 21;
    let e_gcnt: u8 = eb + 22;
    let e_dst: u8 = eb + 23;
    let e_16: u8 = eb + 24;
    let e_a4: u8 = eb + 25;
    let e_a5: u8 = eb + 26;
    let e_hcnt: u8 = eb + 27;
    let e_j: u8 = eb + 28;
    let e_ent: u8 = eb + 29;
    let e_kk: u8 = eb + 30;
    let e_d4: u8 = eb + 31;
    let e_d5: u8 = eb + 32;
    let e_t0: u8 = eb + 33;
    let e_t1: u8 = eb + 34;
    let e_t2: u8 = eb + 35;
    let e_t3: u8 = eb + 36;
    let e_t4: u8 = eb + 37;
    let e_row: u8 = eb + 38;
    let e_slot: u8 = eb + 39;
    let e_t: u8 = eb + 40;

    a.s2r(e_tid, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(e_bx, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(e_by, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    if is_w13 {
        a.s2r(e_bz, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));
    }
    a.mov(e_16, Src::Imm(16), Ctrl::stall(1));
    a.mov(e_t0, Src::Imm(256), Ctrl::stall(6).with_wait(if is_w13 { 0b1111 } else { 0b111 }));
    a.imad_wide(e_dptr, e_by, Src::Reg(e_t0), Src::Cbuf(0, p_desc), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, e_gcnt, e_dptr, 4, Ctrl::stall(5).with_wr(0));

    a.lop3(e_r, e_tid, Src::Imm(15), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(e_kh, RZ, Src::Imm(4), e_tid, Ctrl::stall(6));
    a.lea(e_row, e_bx, Src::Reg(e_r), 4, None, Ctrl::stall(6)); // row = bx * 16 + r
    a.isetp(1, IntCmp::Eq, false, e_kh, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0)); // P1 = (kh == 0)

    // 100% warp-converged `SHFL.BFLY(16)` merge of `kh = 0` and `kh = 1` across ALL `t = 0..g` & `p = 0..n_planes`
    // BEFORE ANY divergent branch (`hi_list` or `kh == 1` exit) — mandatory under Volta ITS!
    for t in 0u8..g {
        let b = t * n_planes;
        for p in 0u8..n_planes {
            a.shfl_bfly(e_t0, b + p, 16, Ctrl::stall(5).with_wr(0).with_rd(2));
            a.iadd3(b + p, b + p, Src::Reg(e_t0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait((1 << 0) | (1 << 2)));
        }
    }
    // Lanes `16..31` (`kh == 1`) have ZERO remaining work — exit immediately so `lanes 0..15` stay uniform!
    a.bra(Pred::not_p(1), lbl_early_exit, Ctrl::stall(5));

    // Compact runtime `e_t = 0..g` epilogue loop (1 copy of `hi_list` + repack -> keeps ALL 6 kernels < 12 KiB L0 I-cache!)
    a.mov(e_t, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_epi_t = a.label();
    a.bind(lbl_epi_t);
    // Uniform early exit once `e_t >= g_cnt` (all remaining `t` are inactive for this group!)
    a.isetp(5, IntCmp::Gt, false, e_gcnt, Src::Reg(e_t), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(5), lbl_early_exit, Ctrl::stall(5));

    if is_w13 {
        a.mov(e_a4, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(e_a5, Src::Reg(RZ), Ctrl::stall(1));
    }
    a.shf_l(e_t0, e_t, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, e_ptmp, e_dptr, e_t0, 2);
    a.ldg_e(MemSize::B32, e_dst, e_ptmp, 72, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    if is_w13 {
        // Optional exact `hi_list` (`|x| >= 127.5`) fixup: skipped in 1 branch on 99.99% of tokens!
        let lbl_no_hi = a.label();
        a.mov(e_t0, Src::Cbuf(0, P_HICNT), Ctrl::stall(1));
        a.mov(e_t1, Src::Cbuf(0, P_HICNT + 4), Ctrl::stall(6));
        a.lop3(e_t0, e_t0, Src::Reg(e_t1), RZ, 0xFC, Ctrl::stall(6));
        a.isetp(0, IntCmp::Ne, false, e_t0, Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13));
        a.bra(Pred::not_p(0), lbl_no_hi, Ctrl::stall(5));

        // Load `tok_idx` from `e_dptr[8 + e_t * 4]` -> `hi_cnt = hi_cnt_va[tok_idx]`
        a.shf_l(e_t0, e_t, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, e_ptmp, e_dptr, e_t0, 2);
        a.ldg_e(MemSize::B32, e_t2, e_ptmp, 8, Ctrl::stall(5).with_wr(0));
        a.mov(e_t0, Src::Imm(4), Ctrl::stall(6).with_wait(1 << 0));
        a.imad_wide(e_ptmp, e_t2, Src::Reg(e_t0), Src::Cbuf(0, P_HICNT), false, Ctrl::stall(8));
        a.ldg_e(MemSize::B32, e_hcnt, e_ptmp, 0, Ctrl::stall(5).with_wr(0));
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        a.isetp(0, IntCmp::Eq, false, e_hcnt, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_no_hi, Ctrl::stall(5));

        // Rare extreme outlier (`|x| >= 127.5`): setup `W_tile_base`, `S_tile_base`, and `hi_buf[tok_idx]`!
        a.ldg_e(MemSize::B32, e_slot, e_dptr, 0, Ctrl::stall(5).with_wr(0));
        a.imad(e_t1, e_t2, Src::Cbuf(0, P_MAXHI), Src::Reg(RZ), false, Ctrl::stall(6));
        a.imad_wide(e_hptr, e_t1, Src::Reg(e_t0), Src::Cbuf(0, P_HIBUF), false, Ctrl::stall(8));

        a.mov(e_t0, Src::Cbuf(0, p_wstr), Ctrl::stall(1));
        a.mov(e_t1, Src::Cbuf(0, p_sstr), Ctrl::stall(6).with_wait(1 << 0));
        a.isetp(0, IntCmp::Ne, false, e_bz, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.imad_wide(e_wptr, e_slot, Src::Reg(e_t0), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
        a.imad_wide(e_sptr, e_slot, Src::Reg(e_t1), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(e_wptr, e_slot, Src::Reg(e_t0), Src::Cbuf(0, 0x178), false, Ctrl::stall(1));
            a.imad_wide(e_sptr, e_slot, Src::Reg(e_t1), Src::Cbuf(0, 0x180), false, Ctrl::stall(6));
        });
        a.mov(e_t0, Src::Cbuf(0, p_k), Ctrl::stall(6));
        a.shf_l(e_t0, e_t0, Src::Imm(3), RZ, Ctrl::stall(6)); // K * 8
        a.imad(e_t0, e_bx, Src::Reg(e_t0), Src::Reg(RZ), false, Ctrl::stall(6));
        a.lea(e_t0, e_r, Src::Reg(e_t0), 4, None, Ctrl::stall(6)); // + r * 16
        emit_add_u64_reg(&mut a, e_wptr, e_wptr, e_t0, 2);

        a.mov(e_t1, Src::Cbuf(0, p_srstr), Ctrl::stall(6));
        a.shf_l(e_t1, e_t1, Src::Imm(4), RZ, Ctrl::stall(6));
        a.imad(e_t1, e_bx, Src::Reg(e_t1), Src::Reg(e_r), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, e_sptr, e_sptr, e_t1, 2);

        a.mov(e_j, Src::Reg(RZ), Ctrl::stall(6));
        let lbl_hi_loop = a.label();
        a.bind(lbl_hi_loop);
        a.ldg_e(MemSize::B32, e_ent, e_hptr, 0, Ctrl::stall(5).with_wr(0));
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        emit_add_u64_imm(&mut a, e_hptr, 4, 2);
        a.lop3(e_kk, e_ent, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1));
        a.shf_l(e_d4, e_ent, Src::Imm(8), RZ, Ctrl::stall(1));
        a.shf_r_s32(e_d5, RZ, Src::Imm(24), e_ent, Ctrl::stall(6));
        a.shf_r_s32(e_d4, RZ, Src::Imm(24), e_d4, Ctrl::stall(6));

        // Load W_hmma byte (`((kk >> 5) << 8) + ((kk & 31) >> 1)`) & S_hmma byte (`(kk >> 7) << 4`)
        a.shf_r_u32(e_t0, RZ, Src::Imm(5), e_kk, Ctrl::stall(1));
        a.lop3(e_t1, e_kk, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(e_t1, RZ, Src::Imm(1), e_t1, Ctrl::stall(6));
        a.lea(e_t0, e_t0, Src::Reg(e_t1), 8, None, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, e_ptmp, e_wptr, e_t0, 2);
        a.ldg_e_const(MemSize::B8, e_t3, e_ptmp, 0, Ctrl::stall(5).with_wr(0));
        a.shf_r_u32(e_t0, RZ, Src::Imm(7), e_kk, Ctrl::stall(6).with_wait(1 << 0));
        a.shf_l(e_t0, e_t0, Src::Imm(4), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, e_ptmp, e_sptr, e_t0, 2);
        a.ldg_e_const(MemSize::B8, e_t4, e_ptmp, 0, Ctrl::stall(5).with_wr(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 1));

        a.lop3(e_t0, e_kk, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(e_t0, e_t0, Src::Imm(2), RZ, Ctrl::stall(6));
        a.shf_r_u32(e_t3, RZ, Src::Reg(e_t0), e_t3, Ctrl::stall(6));
        a.lop3(e_t3, e_t3, Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(6));
        emit_decode_e2m1_x2_s32(&mut a, e_t2, e_t3, e_t0, e_t1, 0);

        a.shf_r_u32(e_t0, RZ, Src::Imm(5), e_kk, Ctrl::stall(6));
        a.lop3(e_t0, e_t0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(e_t0, e_t0, Src::Imm(1), RZ, Ctrl::stall(6));
        a.shf_r_u32(e_t4, RZ, Src::Reg(e_t0), e_t4, Ctrl::stall(6));
        a.lop3(e_t4, e_t4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(e_t2, e_t2, Src::Reg(e_t4), RZ, Ctrl::stall(6)); // w_i ∈ [-48, +48]

        a.imad(e_a4, e_t2, Src::Reg(e_d4), Src::Reg(e_a4), true, Ctrl::stall(1));
        a.imad(e_a5, e_t2, Src::Reg(e_d5), Src::Reg(e_a5), true, Ctrl::stall(1));
        a.iadd3(e_j, e_j, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Lt, false, e_j, Src::Reg(e_hcnt), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_hi_loop, Ctrl::stall(5));
        a.bind(lbl_no_hi);
    }

    // Exact radix-`2^8 -> 2^12` repack `(R0..R3, a4, a5) -> [p0, p1, p2, p3]`!
    // (`a4, a5` = `e_a4, e_a5` on `W13` `hi_list`, or `R4, R5` directly on `W2` `P = 6`!)
    let (r_a4, r_a5) = if is_w13 { (e_a4, e_a5) } else { (4u8, 5u8) };
    a.lop3(e_t0, 1, Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_s32(e_t1, RZ, Src::Imm(4), 1, Ctrl::stall(1));
    a.lop3(e_t2, 2, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(e_t0, e_t0, Src::Imm(8), RZ, Ctrl::stall(1));
    a.shf_l(e_t2, e_t2, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(e_st4, 0, Src::Reg(e_t0), Src::Reg(RZ), None, Ctrl::stall(1));            // p0
    a.iadd3(e_st4 + 1, e_t1, Src::Reg(e_t2), Src::Reg(RZ), None, Ctrl::stall(1));     // p1
    a.shf_r_s32(e_t0, RZ, Src::Imm(8), 2, Ctrl::stall(6));
    a.lop3(e_t1, r_a4, Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_s32(e_t2, RZ, Src::Imm(4), r_a4, Ctrl::stall(6));
    a.shf_l(e_t1, e_t1, Src::Imm(8), RZ, Ctrl::stall(1));
    a.shf_l(e_st4 + 3, r_a5, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(e_st4 + 2, e_t0, Src::Reg(3), Src::Reg(e_t1), None, Ctrl::stall(1));      // p2
    a.iadd3(e_st4 + 3, e_t2, Src::Reg(e_st4 + 3), Src::Reg(RZ), None, Ctrl::stall(6)); // p3

    a.imad(e_t0, e_dst, Src::Cbuf(0, p_n), Src::Reg(e_row), false, Ctrl::stall(6));
    if is_w13 {
        a.isetp(0, IntCmp::Ne, false, e_bz, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.imad_wide(e_pout, e_t0, Src::Reg(e_16), Src::Cbuf(0, 0x188), false, Ctrl::stall(1));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(e_pout, e_t0, Src::Reg(e_16), Src::Cbuf(0, 0x190), false, Ctrl::stall(6));
        });
        a.nop(Ctrl::stall(6));
    } else {
        a.imad_wide(e_pout, e_t0, Src::Reg(e_16), Src::Cbuf(0, 0x178), false, Ctrl::stall(8));
    }
    a.stg_e(MemSize::B128, e_pout, e_st4, 0, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    if g >= 2 {
        for r in 0u8..(n_planes * (g - 1)) {
            a.mov(r, Src::Reg(r + n_planes), Ctrl::stall(1));
        }
        a.iadd3(e_t, e_t, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Lt, false, e_t, Src::Imm(g as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_epi_t, Ctrl::stall(5));
    }

    a.bind(lbl_early_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!(
            "sass_exmoe_idp4a_{}_g{g_max}_sm70",
            if is_w13 { "w13" } else { "w2" }
        ),
        code: a.finish(),
        regs: if g_max == 4 { 80 } else { 64 },
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// PR #25 Single-Pass Lossless Prefill Helper: reconstruct `W_hmma + S_hmma` -> row-major `(w_raw, s_u8_out)`!
///
/// Replaces `copy_f32_vec4` + `unpack_s2bit_to_u8` with 1 single coalesced kernel (`~1.6 us` per matrix!).
/// - `block = 256` (`r = tid & 15`, `kb_in_cta = tid >> 4`), `grid = ((nb + 15) / 16, n_rows / 16, 1)`
/// - `smem = 0`, `regs = 32`
/// - Param buffer (`c[0][0x160..0x194]`, 52 bytes):
///     `0x160`: w_hmma (`[n_rows/16, nb, 16, 16]` u8)
///     `0x168`: s_hmma (`[n_rows/16, srstr, 16]` u8)
///     `0x170`: w_out (`[n_rows, nb * 16]` u8)
///     `0x178`: s_out (`[n_rows, nb]` u8)
///     `0x180`: slot_meta_va (`&SlotRareMeta64[slot]`)
///     `0x188`: nb (`K / 32`), `0x18C`: srstr (`s_row_stride`), `0x190`: msh (`0` W1, `8` W3, `16` W2)
pub fn emit_unpack_hmma16_to_rowmajor_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_W: u16 = 0x160;
    const P_S: u16 = 0x168;
    const P_WOUT: u16 = 0x170;
    const P_SOUT: u16 = 0x178;
    const P_META: u16 = 0x180;
    const P_NB: u16 = 0x188;
    const P_SRSTR: u16 = 0x18C;
    const P_MSH: u16 = 0x190;

    const R_W4: u8 = 0;    // 0..3 (4-aligned LDG/STG.128!)
    const R_PW: u8 = 4;    // 4..5
    const R_PS: u8 = 6;    // 6..7
    const R_PWO: u8 = 8;   // 8..9
    const R_PSO: u8 = 10;  // 10..11
    const R_PM: u8 = 12;   // 12..13
    const R_TID: u8 = 14;
    const R_BX: u8 = 15;
    const R_NT: u8 = 16;
    const R_R: u8 = 17;
    const R_KB: u8 = 18;
    const R_BASE: u8 = 19;
    const R_SB: u8 = 20;
    const R_C16: u8 = 21;
    const R_C1: u8 = 22;
    const R_T0: u8 = 23;
    const R_T1: u8 = 24;
    const R_T2: u8 = 25;
    const R_T3: u8 = 26;
    const R_T4: u8 = 27;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_NT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_C16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_C1, Src::Imm(1), Ctrl::stall(1));

    a.lop3(R_R, R_TID, Src::Imm(15), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T0, RZ, Src::Imm(4), R_TID, Ctrl::stall(6));
    a.lea(R_KB, R_BX, Src::Reg(R_T0), 4, None, Ctrl::stall(6)); // bx * 16 + (tid >> 4)
    a.isetp(0, IntCmp::Ge, false, R_KB, Src::Cbuf(0, P_NB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    // Load `base_packed`
    a.mov(R_PM, Src::Cbuf(0, P_META), Ctrl::stall(1));
    a.mov(R_PM + 1, Src::Cbuf(0, P_META + 4), Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_BASE, R_PM, 48, Ctrl::stall(1).with_wr(0));

    // W_hmma addr = W + (((nt * nb + kb) * 16) + r) * 16
    a.imad(R_T0, R_NT, Src::Cbuf(0, P_NB), Src::Reg(R_KB), false, Ctrl::stall(6));
    a.lea(R_T0, R_T0, Src::Reg(R_R), 4, None, Ctrl::stall(6));
    a.imad_wide(R_PW, R_T0, Src::Reg(R_C16), Src::Cbuf(0, P_W), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B128, R_W4, R_PW, 0, Ctrl::stall(1).with_wr(1));

    // S_hmma addr = S + (nt * srstr + (kb >> 2)) * 16 + r
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_KB, Ctrl::stall(6));
    a.imad(R_T1, R_NT, Src::Cbuf(0, P_SRSTR), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.lea(R_T1, R_T1, Src::Reg(R_R), 4, None, Ctrl::stall(6));
    a.imad_wide(R_PS, R_T1, Src::Reg(R_C1), Src::Cbuf(0, P_S), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B8, R_SB, R_PS, 0, Ctrl::stall(1).with_wr(2));

    // Row-major linear block = (nt * 16 + r) * nb + kb
    a.lea(R_T0, R_NT, Src::Reg(R_R), 4, None, Ctrl::stall(6)); // row = nt*16 + r
    a.imad(R_T0, R_T0, Src::Cbuf(0, P_NB), Src::Reg(R_KB), false, Ctrl::stall(6));
    a.imad_wide(R_PWO, R_T0, Src::Reg(R_C16), Src::Cbuf(0, P_WOUT), false, Ctrl::stall(1));
    a.imad_wide(R_PSO, R_T0, Src::Reg(R_C1), Src::Cbuf(0, P_SOUT), false, Ctrl::stall(8));

    // Natural linear nibble order -> direct coalesced `STG.E.128`!
    a.stg_e(MemSize::B128, R_PWO, R_W4, 0, Ctrl::stall(1).with_wait(1 << 1));

    a.shf_r_u32(R_BASE, RZ, Src::Cbuf(0, P_MSH), R_BASE, Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_BASE, R_BASE, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T0, R_KB, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_SB, RZ, Src::Reg(R_T0), R_SB, Ctrl::stall(6).with_wait(1 << 2));
    a.lop3(R_SB, R_SB, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_SB, R_BASE, Src::Reg(R_SB), Src::Reg(RZ), None, Ctrl::stall(6));
    a.stg_e(MemSize::B8, R_PSO, R_SB, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_unpack_hmma16_to_rowmajor_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// PR #24 Lossless Prefill Helper 1: unpack `2-bit {base, base+1, base+2}` scales -> raw `u8` e8m0 scales (`~1.5 us`!).
///
/// - `block = 256`, `grid = ((nb + 255) / 256, n_rows, 1)`, `smem = 0`, `regs = 32`
/// - Param buffer (`c[0][0x160..0x184]`, 36 bytes):
///     `0x160`: s2_va (`[n_rows, s_row_stride]` u8)
///     `0x168`: s_u8_out (`[n_rows, nb]` u8)
///     `0x170`: slot_meta_va (`&SlotRareMeta64[slot]`, `base_packed` at `+48`)
///     `0x178`: nb (`K / 32`), `0x17C`: s_row_stride, `0x180`: mat_shift (`0` W1, `8` W3, `16` W2)
pub fn emit_unpack_s2bit_to_u8_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_S2: u16 = 0x160;
    const P_OUT: u16 = 0x168;
    const P_META: u16 = 0x170;
    const P_NB: u16 = 0x178;
    const P_SRSTR: u16 = 0x17C;
    const P_MSH: u16 = 0x180;

    const R_PTMP: u8 = 0; // 0..1
    const R_POUT: u8 = 2; // 2..3
    const R_BLK: u8 = 4;
    const R_ROW: u8 = 5;
    const R_BASE: u8 = 6;
    const R_T0: u8 = 7;
    const R_T1: u8 = 8;
    const R_T2: u8 = 9;
    const R_ONE: u8 = 10;
    const R_PS2: u8 = 12; // 12..13 (disjoint from R_POUT -> zero WAR hazard!)

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_ONE, Src::Imm(1), Ctrl::stall(1));
    a.lea(R_BLK, R_T1, Src::Reg(R_T0), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Ge, false, R_BLK, Src::Cbuf(0, P_NB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    // Load `base_packed` from `[slot_meta_va + 48]`
    a.mov(R_PTMP, Src::Cbuf(0, P_META), Ctrl::stall(1));
    a.mov(R_PTMP + 1, Src::Cbuf(0, P_META + 4), Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_BASE, R_PTMP, 48, Ctrl::stall(1).with_wr(0));

    // Load `s2_va[row * s_row_stride + (blk >> 2)]` using disjoint `R_PS2`
    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_BLK, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Cbuf(0, P_SRSTR), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.imad_wide(R_PS2, R_T0, Src::Reg(R_ONE), Src::Cbuf(0, P_S2), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B8, R_T1, R_PS2, 0, Ctrl::stall(5).with_wr(1));

    // Precompute output address `s_u8_out + row * nb + blk` while loads are in flight!
    a.imad(R_T2, R_ROW, Src::Cbuf(0, P_NB), Src::Reg(R_BLK), false, Ctrl::stall(6));
    a.imad_wide(R_POUT, R_T2, Src::Reg(R_ONE), Src::Cbuf(0, P_OUT), false, Ctrl::stall(8));

    a.shf_r_u32(R_BASE, RZ, Src::Cbuf(0, P_MSH), R_BASE, Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_BASE, R_BASE, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(R_T0, R_BLK, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Reg(R_T0), R_T1, Ctrl::stall(6).with_wait(1 << 1));
    a.lop3(R_T1, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_T1, R_BASE, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.stg_e(MemSize::B8, R_POUT, R_T1, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_unpack_s2bit_to_u8_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// PR #24 Lossless Prefill Helper 2: patch `RareBlock24[0..n_rare]` verbatim back into `(w_raw, s_u8_out)` (`~1.5 us`!).
///
/// - `block = 256`, `grid = (1, 1, 1)`, `smem = 0`, `regs = 32`
/// - Param buffer (`c[0][0x160..0x184]`, 36 bytes):
///     `0x160`: w_raw (`[n_rows, nb * 16]` u8, 16-byte aligned)
///     `0x168`: s_u8_out (`[n_rows, nb]` u8)
///     `0x170`: slot_meta_va (`&SlotRareMeta64[slot]`)
///     `0x178`: n_rows (`u32`), `0x17C`: nb (`K / 32`), `0x180`: meta_off (`0` W1, `16` W3, `32` W2)
pub fn emit_patch_rare_blocks_mxfp4_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_WRAW: u16 = 0x160;
    const P_SOUT: u16 = 0x168;
    const P_META: u16 = 0x170;
    const P_NR: u16 = 0x178;
    const P_NB: u16 = 0x17C;
    const P_MOFF: u16 = 0x180;

    const R_META4: u8 = 0; // 0..3: [ro_va, rb_va] (4-aligned!)
    const R_W4: u8 = 4;    // 4..7: w16[0..4] (4-aligned for STG.E.128!)
    const R_PTMP: u8 = 8;  // 8..9
    const R_PRB: u8 = 10;  // 10..11
    const R_IDX: u8 = 12;
    const R_NRARE: u8 = 13;
    const R_H0: u8 = 14;
    const R_H1: u8 = 15;
    const R_ROW: u8 = 16;
    const R_KBLK: u8 = 17;
    const R_E8M0: u8 = 18;
    const R_LIN: u8 = 19;
    const R_C24: u8 = 20;
    const R_C16: u8 = 21;
    const R_C1: u8 = 22;
    const R_T0: u8 = 23;
    const R_PTMP_W: u8 = 24; // 24..25: disjoint from R_PTMP (8..9) so STG.E.8 & STG.E.128 NEVER race!

    a.shfl_war();
    a.s2r(R_IDX, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.mov(R_C24, Src::Imm(24), Ctrl::stall(1));
    a.mov(R_C16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_C1, Src::Imm(1), Ctrl::stall(1));

    // Load `[ro_va, rb_va]` from `slot_meta_va + meta_off`
    a.mov(R_T0, Src::Cbuf(0, P_MOFF), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_T0, Src::Reg(R_C1), Src::Cbuf(0, P_META), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B128, R_META4, R_PTMP, 0, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    // Load `n_rare = ro_va[n_rows]`
    a.mov(R_T0, Src::Cbuf(0, P_NR), Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTMP, R_META4, R_T0, 1);
    a.ldg_e_const(MemSize::B32, R_NRARE, R_PTMP, 0, Ctrl::stall(5).with_wr(2));
    a.nop(Ctrl::stall(1).with_wait((1 << 0) | (1 << 2)));

    a.isetp(0, IntCmp::Ge, false, R_IDX, Src::Reg(R_NRARE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.imad_wide(R_PRB, R_IDX, Src::Reg(R_C24), Src::Reg(R_META4 + 2), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B32, R_H0, R_PRB, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_H1, R_PRB, 4, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_W4, R_PRB, 8, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_W4 + 1, R_PRB, 12, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_W4 + 2, R_PRB, 16, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_W4 + 3, R_PRB, 20, Ctrl::stall(5).with_wr(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    a.lop3(R_ROW, R_H0, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_KBLK, RZ, Src::Imm(16), R_H0, Ctrl::stall(1));
    a.lop3(R_E8M0, R_H1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.imad(R_LIN, R_ROW, Src::Cbuf(0, P_NB), Src::Reg(R_KBLK), false, Ctrl::stall(6));

    // Disjoint `R_PTMP` (P_SOUT) and `R_PTMP_W` (P_WRAW) + `stall(8)` after `imad_wide`!
    a.imad_wide(R_PTMP, R_LIN, Src::Reg(R_C1), Src::Cbuf(0, P_SOUT), false, Ctrl::stall(1));
    a.imad_wide(R_PTMP_W, R_LIN, Src::Reg(R_C16), Src::Cbuf(0, P_WRAW), false, Ctrl::stall(8));
    a.stg_e(MemSize::B8, R_PTMP, R_E8M0, 0, Ctrl::stall(5).with_rd(2));
    a.stg_e(MemSize::B128, R_PTMP_W, R_W4, 0, Ctrl::stall(5).with_wait(1 << 1).with_rd(3));
    a.nop(Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));

    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_NRARE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_patch_rare_blocks_mxfp4_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// PR #36 Pillar 2 — Stage 1 Intra-Socket GPU-Resident `BinnedAcc16` + CPU-as-5th-Rank Reduction!
/// Reduces up to 4 NUMA-local `BinnedAcc16` participants `(gpu0, gpu1, cpu0 [masked], cpu1 [masked])`
/// into `(dst_pre: BinnedAcc16, dst_fb: u8)` using **100% lossless exact signed radix-`2^40` math**
/// (bit-for-bit identical to CPU `exact_sum_binned16_range_to_pre`!).
/// Whenever `dst_fb[idx] == 0` (`>99.99%` of elements), `dst_pre[idx]` holds the exact 120-bit sum
/// with ZERO bits dropped, cutting cross-UPI Stage 2 traffic to 1 single stream per socket!
///
/// Param buffer (`c[0][0x160..0x1A4]`, 68 bytes):
///   `0x160: gpu0_va (u64)`, `0x168: gpu1_va (u64)`, `0x170: cpu0_va (u64)`, `0x178: cpu1_va (u64)`,
///   `0x180: mask0_va (u64, *const u32 cpu0_tok_mask; 0 = skip)`,
///   `0x188: mask1_va (u64, *const u32 cpu1_tok_mask; 0 = skip)`,
///   `0x190: dst_pre_va (u64)`, `0x198: dst_fb_va (u64, [M, D] u8)`, `0x1A0: hidden_dim (u32)`.
/// Launch: `block = 256`, `grid = ((D + 255) / 256, M, 1)`, `regs = 48`, `smem = 0`.
pub fn emit_gpu_ar_binned16_stage1_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_G0: u16 = 0x160;
    const P_G1: u16 = 0x168;
    const P_C0: u16 = 0x170;
    const P_C1: u16 = 0x178;
    const P_M0: u16 = 0x180;
    const P_M1: u16 = 0x188;
    const P_DPRE: u16 = 0x190;
    const P_DFB: u16 = 0x198;
    const P_D: u16 = 0x1A0;

    const R_V: u8 = 0;      // R0..R3   (4-aligned LDG.E.128 / STG.E.128)
    const R_STOP: u8 = 4;   // R4..R5   (i64 s_top)
    const R_SMID: u8 = 6;   // R6..R7   (i64 s_mid)
    const R_SLO: u8 = 8;    // R8..R9   (i64 s_lo)
    const R_T: u8 = 10;     // R10..R11 (i64 top / u_top)
    const R_M: u8 = 12;     // R12..R13 (i64 mid / u_mid)
    const R_L: u8 = 14;     // R14..R15 (i64 lo  / u_lo)
    const R_PTR: u8 = 16;   // R16..R17 (even 64-bit addr)
    const R_TID: u8 = 18;
    const R_BX: u8 = 19;
    const R_TOK: u8 = 20;
    const R_COL: u8 = 21;
    const R_IDX: u8 = 22;
    const R_16: u8 = 23;
    const R_BIN: u8 = 24;   // base_bin (0xFFFF_FFFF = unset)
    const R_FB: u8 = 25;    // 0 = exact fast path, 1 = fallback
    const R_NEG: u8 = 26;
    const R_HC0: u8 = 27;   // (mask0 >> tok) & 1
    const R_HC1: u8 = 28;   // (mask1 >> tok) & 1
    const R_S0: u8 = 29;
    const R_S1: u8 = 30;
    const R_S2: u8 = 31;
    const R_S3: u8 = 32;
    const R_S4: u8 = 33;
    const R_S5: u8 = 34;    // peak GPR = R34 <= 45 (regs=48, Volta top-2 reserved!)

    // Helper: 64-bit negate `(lo, hi)` in-place using P0 carry
    let emit_neg64 = |a: &mut Sm70Asm, lo: u8, hi: u8| {
        a.lop3(lo, lo, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(hi, hi, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(lo, lo, Src::Imm(1), Src::Reg(RZ), Some(0), Ctrl::stall(6));
        a.iadd3_x(hi, hi, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b011));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Cbuf(0, P_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    // idx = tok * D + col
    a.imad(R_IDX, R_TOK, Src::Cbuf(0, P_D), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 2));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(1));
    a.cs2r_zero64(R_STOP, Ctrl::stall(1));
    a.cs2r_zero64(R_SMID, Ctrl::stall(1));
    a.cs2r_zero64(R_SLO, Ctrl::stall(1));
    a.mov(R_BIN, Src::Imm(0xFFFF_FFFF), Ctrl::stall(1));
    a.mov(R_FB, Src::Reg(RZ), Ctrl::stall(1));

    // Load dynamic CPU active-token masks (`mask0_va`, `mask1_va`) if non-zero!
    for &(pm, dst_hc) in &[(P_M0, R_HC0), (P_M1, R_HC1)] {
        a.mov(dst_hc, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_PTR, Src::Cbuf(0, pm), Ctrl::stall(1));
        a.mov(R_PTR + 1, Src::Cbuf(0, pm + 4), Ctrl::stall(6));
        a.lop3(R_S0, R_PTR, Src::Reg(R_PTR + 1), RZ, 0xFC, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        let lbl_skip_m = a.label();
        a.bra(Pred::p(0), lbl_skip_m, Ctrl::stall(5));
        a.ldg_e(MemSize::B32, R_S1, R_PTR, 0, Ctrl::stall(5).with_wr(0));
        a.shf_r_u32(R_S1, RZ, Src::Reg(R_TOK), R_S1, Ctrl::stall(6).with_wait(1 << 0));
        a.lop3(dst_hc, R_S1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.bind(lbl_skip_m);
    }

    // Accumulate 4 participants: `g0`, `g1`, `c0` (if `R_HC0 != 0`), `c1` (if `R_HC1 != 0`)
    for (k, &p_src) in [P_G0, P_G1, P_C0, P_C1].iter().enumerate() {
        let lbl_next = a.label();
        if k > 0 {
            a.isetp(0, IntCmp::Ne, false, R_FB, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.bra(Pred::p(0), lbl_next, Ctrl::stall(5));
        }
        if k == 2 {
            a.isetp(0, IntCmp::Eq, false, R_HC0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.bra(Pred::p(0), lbl_next, Ctrl::stall(5));
        } else if k == 3 {
            a.isetp(0, IntCmp::Eq, false, R_HC1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.bra(Pred::p(0), lbl_next, Ctrl::stall(5));
        }
        // Skip if source pointer itself is 0 (null participant)
        a.mov(R_S0, Src::Cbuf(0, p_src), Ctrl::stall(1));
        a.mov(R_S1, Src::Cbuf(0, p_src + 4), Ctrl::stall(6));
        a.lop3(R_S0, R_S0, Src::Reg(R_S1), RZ, 0xFC, Ctrl::stall(6));
        a.isetp(0, IntCmp::Eq, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::p(0), lbl_next, Ctrl::stall(5));

        a.imad_wide(R_PTR, R_IDX, Src::Reg(R_16), Src::Cbuf(0, p_src), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B128, R_V, R_PTR, 0, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Eq, false, R_V + 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.bra(Pred::p(0), lbl_next, Ctrl::stall(5));

        // b = (w3 >> 24) & 7
        a.shf_r_u32(R_S0, RZ, Src::Imm(24), R_V + 3, Ctrl::stall(6));
        a.lop3(R_S0, R_S0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
        // If R_BIN == 0xFFFF_FFFF -> R_BIN = b; else if R_BIN != b -> R_FB = 1, skip!
        a.isetp(0, IntCmp::Eq, false, R_BIN, Src::Imm(0xFFFF_FFFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_BIN, R_S0, Src::Reg(R_BIN), Pred::p(0), Ctrl::stall(6));
        a.isetp(1, IntCmp::Ne, false, R_BIN, Src::Reg(R_S0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(1), |a| {
            a.mov(R_FB, Src::Imm(1), Ctrl::stall(1));
        });
        a.bra(Pred::p(1), lbl_next, Ctrl::stall(5));

        // Unpack (top, mid, lo) 40-bit unsigned limbs into R_T, R_M, R_L
        a.mov(R_T, Src::Reg(R_V), Ctrl::stall(1));
        a.lop3(R_T + 1, R_V + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_lo(R_M, R_V + 1, Src::Imm(8), R_V + 2, Ctrl::stall(1));
        a.shf_r_u32(R_M + 1, RZ, Src::Imm(8), R_V + 2, Ctrl::stall(1));
        a.shf_r_u32_lo(R_L, R_V + 2, Src::Imm(16), R_V + 3, Ctrl::stall(1));
        a.shf_r_u32(R_L + 1, RZ, Src::Imm(16), R_V + 3, Ctrl::stall(6));
        a.lop3(R_M + 1, R_M + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_L + 1, R_L + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_S1, R_V + 3, Src::Imm(1u32 << 27), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(1, IntCmp::Ne, false, R_S1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        let lbl_pos = a.label();
        a.bra(Pred::not_p(1), lbl_pos, Ctrl::stall(5));
        emit_neg64(&mut a, R_T, R_T + 1);
        emit_neg64(&mut a, R_M, R_M + 1);
        emit_neg64(&mut a, R_L, R_L + 1);
        a.bind(lbl_pos);

        // 64-bit signed adds: s_top += top, s_mid += mid, s_lo += lo
        a.iadd3(R_STOP, R_STOP, Src::Reg(R_T), Src::Reg(RZ), Some(0), Ctrl::stall(6));
        a.iadd3_x(R_STOP + 1, R_STOP + 1, Src::Reg(R_T + 1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
        a.iadd3(R_SMID, R_SMID, Src::Reg(R_M), Src::Reg(RZ), Some(0), Ctrl::stall(6));
        a.iadd3_x(R_SMID + 1, R_SMID + 1, Src::Reg(R_M + 1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
        a.iadd3(R_SLO, R_SLO, Src::Reg(R_L), Src::Reg(RZ), Some(0), Ctrl::stall(6));
        a.iadd3_x(R_SLO + 1, R_SLO + 1, Src::Reg(R_L + 1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

        a.bind(lbl_next);
    }

    // Finalize: if `fb != 0 || base_bin == 0xFFFF_FFFF` -> write ZERO + `fb`!
    let lbl_zero_out = a.label();
    let lbl_store = a.label();
    a.isetp(0, IntCmp::Ne, false, R_FB, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, false, R_BIN, Src::Imm(0xFFFF_FFFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_zero_out, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_zero_out, Ctrl::stall(5));

    // Exact signed radix-2^40 carry propagation:
    //   lo_rem = (s_lo_lo, s_lo_hi & 0xFF); c_lo = (s_lo_hi as i32) >> 8
    a.mov(R_L, Src::Reg(R_SLO), Ctrl::stall(1));
    a.lop3(R_L + 1, R_SLO + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_s32(R_S0, RZ, Src::Imm(8), R_SLO + 1, Ctrl::stall(6));
    a.shf_r_s32(R_S1, RZ, Src::Imm(31), R_S0, Ctrl::stall(6));
    // sm = s_mid + c_lo -> R_SMID
    a.iadd3(R_SMID, R_SMID, Src::Reg(R_S0), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_SMID + 1, R_SMID + 1, Src::Reg(R_S1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    // mid_rem = (sm_lo, sm_hi & 0xFF); c_mid = (sm_hi as i32) >> 8
    a.mov(R_M, Src::Reg(R_SMID), Ctrl::stall(1));
    a.lop3(R_M + 1, R_SMID + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_s32(R_S0, RZ, Src::Imm(8), R_SMID + 1, Ctrl::stall(6));
    a.shf_r_s32(R_S1, RZ, Src::Imm(31), R_S0, Ctrl::stall(6));
    // st = s_top + c_mid -> R_T
    a.iadd3(R_T, R_STOP, Src::Reg(R_S0), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_T + 1, R_STOP + 1, Src::Reg(R_S1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    // neg = (st_hi < 0)
    a.isetp(2, IntCmp::Lt, true, R_T + 1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_S2, Src::Imm(1), Ctrl::stall(6));
    a.sel(R_NEG, R_S2, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
    let lbl_nonneg = a.label();
    a.bra(Pred::not_p(2), lbl_nonneg, Ctrl::stall(5));

    // Negative sign-magnitude conversion (exact match to exact_moe.rs:2597-2603):
    //   b0 = (lo_rem != 0) ? 1 : 0; u_lo = (-lo_rem) & (2^40 - 1)
    a.lop3(R_S0, R_L, Src::Reg(R_L + 1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S3, R_S2, Src::Reg(RZ), Pred::p(1), Ctrl::stall(1)); // b0
    emit_neg64(&mut a, R_L, R_L + 1);
    a.lop3(R_L + 1, R_L + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
    // m0 = mid_rem + b0; b1 = (m0 != 0) ? 1 : 0; u_mid = (-m0) & (2^40 - 1)
    a.iadd3(R_M, R_M, Src::Reg(R_S3), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_M + 1, R_M + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    a.lop3(R_S0, R_M, Src::Reg(R_M + 1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S3, R_S2, Src::Reg(RZ), Pred::p(1), Ctrl::stall(1)); // b1
    emit_neg64(&mut a, R_M, R_M + 1);
    a.lop3(R_M + 1, R_M + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(1));
    // u_top = -(st + b1)
    a.iadd3(R_T, R_T, Src::Reg(R_S3), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_T + 1, R_T + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    emit_neg64(&mut a, R_T, R_T + 1);

    a.bind(lbl_nonneg);

    // Overflow check: u_top >= 2^40 <=> u_top_hi >= 0x100 -> fb = 1, dst_pre = ZERO!
    a.isetp(0, IntCmp::Ge, false, R_T + 1, Src::Imm(0x100), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.mov(R_FB, Src::Imm(1), Ctrl::stall(1));
    });
    a.bra(Pred::p(0), lbl_zero_out, Ctrl::stall(5));

    // Exact zero check: (u_top | u_mid | u_lo) == 0 -> dst_pre = ZERO, fb = 0!
    a.lop3(R_S0, R_T, Src::Reg(R_T + 1), R_M, 0xFE, Ctrl::stall(6));
    a.lop3(R_S1, R_M + 1, Src::Reg(R_L), R_L + 1, 0xFE, Ctrl::stall(6));
    a.lop3(R_S0, R_S0, Src::Reg(R_S1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_zero_out, Ctrl::stall(5));

    // Pack (u_top, u_mid, u_lo, base_bin, neg) into R_V[0..4] (BinnedAcc16, 16 B)
    a.mov(R_V, Src::Reg(R_T), Ctrl::stall(1));
    a.shf_l(R_S0, R_M, Src::Imm(8), RZ, Ctrl::stall(6));
    a.lop3(R_V + 1, R_T + 1, Src::Reg(R_S0), RZ, 0xFC, Ctrl::stall(1));
    a.shf_r_u32_lo(R_S1, R_M, Src::Imm(24), R_M + 1, Ctrl::stall(1));
    a.shf_l(R_S2, R_L, Src::Imm(16), RZ, Ctrl::stall(6));
    a.lop3(R_S1, R_S1, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_V + 2, R_S1, Src::Reg(R_S2), RZ, 0xFC, Ctrl::stall(1));
    a.shf_r_u32_lo(R_S3, R_L, Src::Imm(16), R_L + 1, Ctrl::stall(1));
    a.shf_l(R_S4, R_BIN, Src::Imm(24), RZ, Ctrl::stall(1));
    a.shf_l(R_S5, R_NEG, Src::Imm(27), RZ, Ctrl::stall(6));
    a.lop3(R_V + 3, R_S3, Src::Reg(R_S4), R_S5, 0xFE, Ctrl::stall(6));
    a.lop3(R_V + 3, R_V + 3, Src::Imm(1u32 << 28), RZ, 0xFC, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_store, Ctrl::stall(5));

    a.bind(lbl_zero_out);
    a.cs2r_zero64(R_V, Ctrl::stall(1));
    a.cs2r_zero64(R_V + 2, Ctrl::stall(6));

    a.bind(lbl_store);
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_16), Src::Cbuf(0, P_DPRE), false, Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PTR, R_V, 0, Ctrl::stall(5).with_rd(2));
    a.mov(R_S0, Src::Imm(1), Ctrl::stall(6).with_wait(1 << 2));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_DFB), false, Ctrl::stall(6));
    a.stg_e(MemSize::B8, R_PTR, R_FB, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gpu_ar_binned16_stage1_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// PR #36 Pillar 2 — Stage 2 Cross-Socket Exact 320-bit `BinnedAcc16` Reduction + Automatic Fallback!
/// - Fast path (`fb0[idx] | fb1[idx] == 0`, `>99.99%`): sums `(pre0[idx], pre1[idx])` in full 320-bit
///   `ExactDyadicSum` arithmetic (`emit_add_i64_pow2_to_320` + `emit_320_to_f32_rne` + optional RNE BF16).
/// - Fallback path (`fb0[idx] | fb1[idx] != 0`, `<0.01%` mixed-bin / carry / catastrophic cancellation):
///   reads all active raw streams `[g0, g1, g2, g3, c0, c1, c2, c3]` from `raw_desc_va` (respecting
///   per-CPU token masks!) into the exact same 320-bit accumulator -> **100.000% `0 ULP` BIT-EXACT**!
///
/// Param buffer (`c[0][0x160..0x194]`, 52 bytes):
///   `0x160: pre0_va (u64)`, `0x168: pre1_va (u64)`, `0x170: fb0_va (u64)`, `0x178: fb1_va (u64)`,
///   `0x180: dst_va (u64)`, `0x188: raw_desc_va (u64, 96 B: [u64; 8] raw_ptrs + [u64; 4] cpu_mask_vas)`,
///   `0x190: hidden_dim (u32)`.
/// Launch: `block = 256`, `grid = ((D + 255) / 256, M, 1)`, `regs = 64`, `smem = 0`.
pub fn emit_gpu_ar_binned16_stage2_sm70(out_bf16: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_PRE0: u16 = 0x160;
    const P_PRE1: u16 = 0x168;
    const P_FB0: u16 = 0x170;
    const P_FB1: u16 = 0x178;
    const P_DST: u16 = 0x180;
    const P_RAW: u16 = 0x188;
    const P_D: u16 = 0x190;

    const R_V: u8 = 0;      // R0..R3   (4-aligned LDG.E.128)
    const R_ACC: u8 = 4;    // R4..R13  (10-word 320-bit exact accumulator, even-aligned!)
    const R_PTR: u8 = 14;   // R14..R15 (even 64-bit addr)
    const R_BASE: u8 = 16;  // R16..R17 (even 64-bit participant base ptr)
    const R_MVA: u8 = 18;   // R18..R19 (even 64-bit mask ptr)
    const R_S: [u8; 8] = [20, 21, 22, 23, 24, 25, 26, 27];
    const R_TOK: u8 = 28;
    const R_COL: u8 = 29;
    const R_IDX: u8 = 30;
    const R_FB: u8 = 31;
    const R_K: u8 = 32;
    const R_KEND: u8 = 33;
    const R_LIMB: u8 = 34;
    const R_BIN: u8 = 35;
    const R_NEG: u8 = 36;
    const R_VLO: u8 = 37;
    const R_VHI: u8 = 38;
    const R_EXP: u8 = 39;
    const R_OUT: u8 = 40;
    const R_16: u8 = 41;
    const R_40: u8 = 42;    // peak GPR = R42 <= 61 (regs=64, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_S[0], SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_S[1], SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.lea(R_COL, R_S[1], Src::Reg(R_S[0]), 8, None, Ctrl::stall(6).with_wait(0b011));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Cbuf(0, P_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.imad(R_IDX, R_TOK, Src::Cbuf(0, P_D), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 2));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_40, Src::Imm(40), Ctrl::stall(1));
    // Zero 320-bit R_ACC[0..10]
    for i in (0u8..10u8).step_by(2) {
        a.cs2r_zero64(R_ACC + i, Ctrl::stall(1));
    }

    // Load fb = fb0[idx] | fb1[idx] (wait on rd_bar 2 before overwriting R_PTR!)
    a.mov(R_S[0], Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[0]), Src::Cbuf(0, P_FB0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B8, R_S[1], R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[0]), Src::Cbuf(0, P_FB1), false, Ctrl::stall(6).with_wait(1 << 2));
    a.ldg_e(MemSize::B8, R_S[2], R_PTR, 0, Ctrl::stall(5).with_wr(1));
    a.lop3(R_FB, R_S[1], Src::Reg(R_S[2]), RZ, 0xFC, Ctrl::stall(6).with_wait(0b11));

    // Setup unified participant loop: fast path k in 0..2; fallback path k in 0..8
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(0, IntCmp::Ne, false, R_FB, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(1));
    a.mov(R_S[1], Src::Imm(2), Ctrl::stall(6));
    a.sel(R_KEND, R_S[0], Src::Reg(R_S[1]), Pred::p(0), Ctrl::stall(6));

    let lbl_k_loop = a.label();
    let lbl_k_next = a.label();
    let lbl_k_done = a.label();
    a.bind(lbl_k_loop);
    a.isetp(0, IntCmp::Ge, false, R_K, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_k_done, Ctrl::stall(5));

    // Resolve participant base VA into R_BASE[0..2]
    let lbl_fb_ptr = a.label();
    let lbl_have_base = a.label();
    a.isetp(0, IntCmp::Ne, false, R_FB, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fb_ptr, Ctrl::stall(5));

    // Fast path (k == 0 -> pre0, k == 1 -> pre1)
    a.isetp(1, IntCmp::Eq, false, R_K, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_S[0], Src::Cbuf(0, P_PRE0), Ctrl::stall(1));
    a.mov(R_S[1], Src::Cbuf(0, P_PRE0 + 4), Ctrl::stall(1));
    a.mov(R_S[2], Src::Cbuf(0, P_PRE1), Ctrl::stall(1));
    a.mov(R_S[3], Src::Cbuf(0, P_PRE1 + 4), Ctrl::stall(6));
    a.sel(R_BASE, R_S[0], Src::Reg(R_S[2]), Pred::p(1), Ctrl::stall(1));
    a.sel(R_BASE + 1, R_S[1], Src::Reg(R_S[3]), Pred::p(1), Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_have_base, Ctrl::stall(5));

    // Fallback path: read raw_desc_va[k * 8] + if k >= 4 check cpu_mask_vas[k - 4]!
    a.bind(lbl_fb_ptr);
    a.isetp(1, IntCmp::Ge, false, R_K, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_load_raw_ptr = a.label();
    a.bra(Pred::not_p(1), lbl_load_raw_ptr, Ctrl::stall(5));
    // k >= 4: check mask_va = *(u64*)(raw_desc_va + 64 + (k - 4) * 8) = *(u64*)(raw_desc_va + 32 + k * 8)
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_K, Src::Reg(R_S[0]), Src::Cbuf(0, P_RAW), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_MVA, R_PTR, 32, Ctrl::stall(5).with_wr(0));
    a.lop3(R_S[1], R_MVA, Src::Reg(R_MVA + 1), RZ, 0xFC, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_S[1], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_k_next, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_S[2], R_MVA, 0, Ctrl::stall(5).with_wr(0));
    a.shf_r_u32(R_S[2], RZ, Src::Reg(R_TOK), R_S[2], Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_S[2], R_S[2], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_k_next, Ctrl::stall(5));

    a.bind(lbl_load_raw_ptr);
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_K, Src::Reg(R_S[0]), Src::Cbuf(0, P_RAW), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_BASE, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    a.bind(lbl_have_base);
    a.lop3(R_S[0], R_BASE, Src::Reg(R_BASE + 1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_k_next, Ctrl::stall(5));

    // ptr = R_BASE + idx * 16; load BinnedAcc16 into R_V[0..4]
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_16), Src::Reg(R_BASE), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_V, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Eq, false, R_V + 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), lbl_k_next, Ctrl::stall(5));

    // Extract base_bin = (w3 >> 24) & 7, neg = (w3 >> 27) & 1
    a.shf_r_u32(R_BIN, RZ, Src::Imm(24), R_V + 3, Ctrl::stall(1));
    a.shf_r_u32(R_NEG, RZ, Src::Imm(27), R_V + 3, Ctrl::stall(6));
    a.lop3(R_BIN, R_BIN, Src::Imm(7), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_NEG, R_NEG, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));

    // Accumulate 3 radix-2^40 limbs (`limb = 0..3`: top, mid, lo) via ONE shared `emit_add_i64_pow2_to_320`!
    a.mov(R_LIMB, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_limb_loop = a.label();
    let lbl_limb_next = a.label();
    a.bind(lbl_limb_loop);
    // Stop if `limb >= 3` or `limb > base_bin`
    a.isetp(0, IntCmp::Ge, false, R_LIMB, Src::Imm(3), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Gt, false, R_LIMB, Src::Reg(R_BIN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_k_next, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_k_next, Ctrl::stall(5));

    // Select limb (0 -> top, 1 -> mid, 2 -> lo) into (R_VLO, R_VHI)
    let lbl_l1 = a.label();
    let lbl_l2 = a.label();
    let lbl_l_ready = a.label();
    a.isetp(0, IntCmp::Eq, false, R_LIMB, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, false, R_LIMB, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_l1, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_l2, Ctrl::stall(5));

    // limb == 0: top
    a.mov(R_VLO, Src::Reg(R_V), Ctrl::stall(1));
    a.lop3(R_VHI, R_V + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_l_ready, Ctrl::stall(5));

    // limb == 1: mid
    a.bind(lbl_l1);
    a.shf_r_u32_lo(R_VLO, R_V + 1, Src::Imm(8), R_V + 2, Ctrl::stall(1));
    a.shf_r_u32(R_VHI, RZ, Src::Imm(8), R_V + 2, Ctrl::stall(6));
    a.lop3(R_VHI, R_VHI, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_l_ready, Ctrl::stall(5));

    // limb == 2: lo
    a.bind(lbl_l2);
    a.shf_r_u32_lo(R_VLO, R_V + 2, Src::Imm(16), R_V + 3, Ctrl::stall(1));
    a.shf_r_u32(R_VHI, RZ, Src::Imm(16), R_V + 3, Ctrl::stall(6));
    a.lop3(R_VHI, R_VHI, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));

    a.bind(lbl_l_ready);
    // Skip zero limb
    a.lop3(R_S[0], R_VLO, Src::Reg(R_VHI), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_limb_next, Ctrl::stall(5));

    // Apply sign if R_NEG != 0
    a.isetp(0, IntCmp::Ne, false, R_NEG, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_l_pos = a.label();
    a.bra(Pred::not_p(0), lbl_l_pos, Ctrl::stall(5));
    a.lop3(R_VLO, R_VLO, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
    a.lop3(R_VHI, R_VHI, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_VLO, R_VLO, Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(R_VHI, R_VHI, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    a.bind(lbl_l_pos);

    // exp = (base_bin - limb) * 40 - 160
    emit_neg_s32(&mut a, R_S[0], R_LIMB);
    a.iadd3(R_S[0], R_BIN, Src::Reg(R_S[0]), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_EXP, R_S[0], Src::Reg(R_40), Src::Imm((-160i32) as u32), true, Ctrl::stall(6));

    emit_add_i64_pow2_to_320(
        &mut a,
        R_ACC,
        R_VLO,
        R_VHI,
        R_EXP,
        [R_S[0], R_S[1], R_S[2], R_S[3], R_S[4], R_S[5]],
    );

    a.bind(lbl_limb_next);
    a.iadd3(R_LIMB, R_LIMB, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_limb_loop, Ctrl::stall(5));

    a.bind(lbl_k_next);
    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_k_loop, Ctrl::stall(5));

    a.bind(lbl_k_done);
    emit_320_to_f32_rne(&mut a, R_OUT, R_ACC, R_S);

    if out_bf16 {
        emit_f32_to_bf16_rne(&mut a, R_OUT, R_OUT, R_S[0]);
        a.mov(R_S[1], Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[1]), Src::Cbuf(0, P_DST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B16, R_PTR, R_OUT, 0, Ctrl::stall(5));
    } else {
        a.mov(R_S[1], Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[1]), Src::Cbuf(0, P_DST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_OUT, 0, Ctrl::stall(5));
    }

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if out_bf16 {
            "sass_gpu_ar_binned16_stage2_bf16_sm70".to_string()
        } else {
            "sass_gpu_ar_binned16_stage2_f32_sm70".to_string()
        },
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// ============================================================================
// PR #44 Pillar 1: Audited `sm_70` SASS Kernels for Early Reduction + `Bfp64I32`
// ============================================================================

/// Helper: 64-bit left shift `(lo, hi) << sh` (`sh ∈ 0..=62`) in-place using scratch `[s0, s1, s2]`.
fn emit_shl_u64(a: &mut Sm70Asm, lo: u8, hi: u8, sh: u8, s0: u8, s1: u8, s2: u8) {
    a.isetp(0, IntCmp::Lt, false, sh, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l_hi(s0, lo, Src::Reg(sh), hi, Ctrl::stall(1));
    a.shf_l(s1, lo, Src::Reg(sh), RZ, Ctrl::stall(6));
    a.iadd3(s2, sh, Src::Imm((-32i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(s2, RZ, Src::Reg(s2), Pred::p(0), Ctrl::stall(6));
    a.shf_l(s2, lo, Src::Reg(s2), RZ, Ctrl::stall(6));
    a.sel(hi, s0, Src::Reg(s2), Pred::p(0), Ctrl::stall(1));
    a.sel(lo, s1, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
}

/// Helper: 64-bit arithmetic right shift `(lo, hi) >> sh` (`sh ∈ 0..=62`) in-place using scratch `[s0, s1, s2]`.
fn emit_asr_i64(a: &mut Sm70Asm, lo: u8, hi: u8, sh: u8, s0: u8, s1: u8, s2: u8) {
    a.isetp(0, IntCmp::Lt, false, sh, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_r_u32_lo(s0, lo, Src::Reg(sh), hi, Ctrl::stall(1));
    a.shf_r_s32(s1, RZ, Src::Reg(sh), hi, Ctrl::stall(6));
    a.iadd3(s2, sh, Src::Imm((-32i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(s2, RZ, Src::Reg(s2), Pred::p(0), Ctrl::stall(6));
    a.shf_r_s32(s2, RZ, Src::Reg(s2), hi, Ctrl::stall(6));
    a.sel(lo, s0, Src::Reg(s2), Pred::p(0), Ctrl::stall(1));
    a.shf_r_s32(s2, RZ, Src::Imm(31), hi, Ctrl::stall(6));
    a.sel(hi, s1, Src::Reg(s2), Pred::p(0), Ctrl::stall(6));
}

/// PR #44 Pillar 1: Encode `BinnedAcc16[M * D]` into coalesced SoA `Bfp64I32` (`4 B/elem` words + `2 B/64` exps).
/// Grid: `(D / 64, M, 1)`, Block: `64` (2 warps = 1 `BFP64_BLOCK_LEN = 64` block per CTA, `16 B` SMEM, `1` barrier).
/// Matches `dyalith_exact_moe::compact_i64_ar::encode_binned16_slice_to_bfp64_soa` bit-for-bit!
pub fn emit_bfp64_encode_from_binned16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_SRC: u16 = 0x160;
    const P_WORDS: u16 = 0x168;
    const P_EXPS: u16 = 0x170;
    const P_D: u16 = 0x178;

    const R_V: u8 = 0;      // R0..R3 (4-aligned LDG.E.128)
    const R_PTR: u8 = 4;    // R4..R5 (even 64-bit addr)
    const R_U0: u8 = 6;
    const R_U1: u8 = 7;
    const R_U2: u8 = 8;
    const R_U3: u8 = 9;
    const R_TID: u8 = 10;
    const R_BX: u8 = 11;
    const R_TOK: u8 = 12;
    const R_COL: u8 = 13;
    const R_IDX: u8 = 14;
    const R_BLK: u8 = 15;
    const R_BIN: u8 = 16;
    const R_NEG: u8 = 17;
    const R_LOE: u8 = 18;
    const R_MSE: u8 = 19;
    const R_MAXE: u8 = 20;
    const R_SH: u8 = 21;
    const R_Q: u8 = 22;
    const R_ST: u8 = 23;
    const R_OUT: u8 = 24;
    const R_EOUT: u8 = 25;
    const R_S0: u8 = 26;
    const R_S1: u8 = 27;
    const R_S2: u8 = 28;
    const R_S3: u8 = 29;
    const R_S4: u8 = 30;
    const R_S5: u8 = 31;
    const R_S6: u8 = 32;    // peak GPR = R32 <= 45 (regs=48, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // CTA-uniform bounds check (`bx * 64 < D`) so all 64 threads always reach `bar_sync` cleanly!
    a.shf_l(R_S0, R_BX, Src::Imm(6), RZ, Ctrl::stall(6).with_wait(1 << 1));
    a.isetp(0, IntCmp::Lt, false, R_S0, Src::Cbuf(0, P_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.lea(R_COL, R_BX, Src::Reg(R_TID), 6, None, Ctrl::stall(6).with_wait(1 << 0));
    a.imad(R_IDX, R_TOK, Src::Cbuf(0, P_D), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 2));
    a.shf_r_u32(R_BLK, RZ, Src::Imm(6), R_IDX, Ctrl::stall(1));

    // Load 16-byte `BinnedAcc16`
    a.mov(R_S0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_SRC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_V, R_PTR, 0, Ctrl::stall(5).with_wr(0));

    // Default zero sentinel `R_MSE = -100_000`
    a.mov(R_MSE, Src::Imm((-100_000i32) as u32), Ctrl::stall(1));
    a.mov(R_U0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_U1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_U2, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_U3, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_NEG, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_LOE, Src::Reg(RZ), Ctrl::stall(1));

    // Wait for LDG.E.128 (`R_V[0..4]`) — 100% branchless before SHFL.BFLY!
    // Under Volta sm_70 Independent Thread Scheduling (ITS), a divergent BRA splits the warp into
    // separate hardware active-mask subgroups that `BAR.SYNC` does NOT re-merge before `SHFL.BFLY`.
    // Zero-element lanes (`w3 == 0` -> `[0,0,0,0]`) safely evaluate through pure ALU + predicated `SEL`.
    // 10-instruction 120-bit unpack: `(top << 80) | (mid << 40) | lo` -> `(R_U3, R_U2, R_U1, R_U0)`
    a.shf_r_u32_lo(R_U0, R_V + 2, Src::Imm(16), R_V + 3, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_r_u32(R_S0, RZ, Src::Imm(16), R_V + 3, Ctrl::stall(1));
    a.lop3(R_S1, R_V + 1, Src::Imm(0xFFFF_FF00), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_S0, R_S0, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_U1, R_S0, Src::Reg(R_S1), RZ, 0xFC, Ctrl::stall(1));
    a.lop3(R_S2, R_V + 2, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_S3, R_V, Src::Imm(16), RZ, Ctrl::stall(6));
    a.lop3(R_U2, R_S2, Src::Reg(R_S3), RZ, 0xFC, Ctrl::stall(1));
    a.shf_r_u32_lo(R_S4, R_V, Src::Imm(16), R_V + 1, Ctrl::stall(6));
    a.lop3(R_U3, R_S4, Src::Imm(0x00FF_FFFF), RZ, 0xC0, Ctrl::stall(1));

    // base_bin = (w3 >> 24) & 7; neg = (w3 >> 27) & 1; lo_e = base_bin * 40 - 240
    a.shf_r_u32(R_BIN, RZ, Src::Imm(24), R_V + 3, Ctrl::stall(1));
    a.shf_r_u32(R_NEG, RZ, Src::Imm(27), R_V + 3, Ctrl::stall(6));
    a.lop3(R_BIN, R_BIN, Src::Imm(7), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_NEG, R_NEG, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.mov(R_S0, Src::Imm(40), Ctrl::stall(6));
    a.imad(R_LOE, R_BIN, Src::Reg(R_S0), Src::Imm((-240i32) as u32), true, Ctrl::stall(6));

    // P1 = (w3 != 0) && ((u0 | u1 | u2 | u3) != 0) — 100% branchless!
    a.lop3(R_S0, R_U0, Src::Reg(R_U1), R_U2, 0xFE, Ctrl::stall(6));
    a.lop3(R_S0, R_S0, Src::Reg(R_U3), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_V + 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Ne, false, R_S0, Src::Reg(RZ), Pred::p(1), PredOp::And, Ctrl::stall(13));

    // Select highest nonzero word into `R_S0` and its bit offset `{0, 32, 64, 96}` into `R_S1`
    a.mov(R_S0, Src::Reg(R_U0), Ctrl::stall(1));
    a.mov(R_S1, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(0, IntCmp::Ne, false, R_U1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S0, R_U1, Src::Reg(R_S0), Pred::p(0), Ctrl::stall(1));
    a.guarded(Pred::p(0), |a| { a.mov(R_S1, Src::Imm(32), Ctrl::stall(1)); });
    a.isetp(0, IntCmp::Ne, false, R_U2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S0, R_U2, Src::Reg(R_S0), Pred::p(0), Ctrl::stall(1));
    a.guarded(Pred::p(0), |a| { a.mov(R_S1, Src::Imm(64), Ctrl::stall(1)); });
    a.isetp(0, IntCmp::Ne, false, R_U3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S0, R_U3, Src::Reg(R_S0), Pred::p(0), Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| { a.mov(R_S1, Src::Imm(96), Ctrl::stall(6)); });

    a.flo_u32(R_S2, Src::Reg(R_S0), Ctrl::stall(5).with_wr(0));
    a.iadd3(R_S3, R_LOE, Src::Reg(R_S1), Src::Reg(R_S2), None, Ctrl::stall(6).with_wait(1 << 0));
    a.sel(R_MSE, R_S3, Src::Reg(R_MSE), Pred::p(1), Ctrl::stall(6));

    // 64-thread CTA-wide max reduction of `R_MSE` -> `R_MAXE` (100% warp-converged, 5x SHFL.BFLY + 2-warp SMEM exchange)
    a.mov(R_MAXE, Src::Reg(R_MSE), Ctrl::stall(6));
    for mask in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_S0, R_MAXE, mask, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Gt, true, R_S0, Src::Reg(R_MAXE), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MAXE, R_S0, Src::Reg(R_MAXE), Pred::p(0), Ctrl::stall(6));
    }
    // Lane 0 of warp 0 writes SMEM[0], lane 0 of warp 1 writes SMEM[4]
    a.lop3(R_S0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_S1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_l(R_S1, R_S1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_S1, R_MAXE, 0, Ctrl::stall(5));
    });
    a.bar_sync(Ctrl::stall(5));
    a.lds(MemSize::B32, R_S0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_S1, RZ, 4, Ctrl::stall(5).with_wr(1));
    a.isetp(0, IntCmp::Gt, true, R_S0, Src::Reg(R_S1), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(0b11));
    a.sel(R_MAXE, R_S0, Src::Reg(R_S1), Pred::p(0), Ctrl::stall(6));

    // Classify block: ZERO (`max_exp <= -90000`), ESCAPE (`|max_exp| > 30000`), or NORMAL
    let lbl_store = a.label();
    a.mov(R_OUT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_EOUT, Src::Imm(0x8000), Ctrl::stall(1)); // BFP64_EXP_ZERO
    a.isetp(0, IntCmp::Le, true, R_MAXE, Src::Imm((-90_000i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));

    a.mov(R_EOUT, Src::Imm(0x7FFF), Ctrl::stall(1)); // BFP64_EXP_ESCAPE
    a.isetp(0, IntCmp::Gt, true, R_MAXE, Src::Imm(30_000), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Lt, true, R_MAXE, Src::Imm((-30_000i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_store, Ctrl::stall(5));

    // Normal block: `R_EOUT = R_MAXE & 0xFFFF`; skip lane if `R_MSE <= -90000`
    a.lop3(R_EOUT, R_MAXE, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1));
    a.isetp(0, IntCmp::Le, true, R_MSE, Src::Imm((-90_000i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));

    // shift = (max_exp - 29) - lo_e
    a.iadd3(R_S0, R_MAXE, Src::Imm((-29i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_neg_s32(&mut a, R_S1, R_LOE);
    a.iadd3(R_SH, R_S0, Src::Reg(R_S1), Src::Reg(RZ), None, Ctrl::stall(6));

    let lbl_sh_pos = a.label();
    let lbl_pack = a.label();
    a.isetp(0, IntCmp::Gt, true, R_SH, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sh_pos, Ctrl::stall(5));

    // shift <= 0: lsh = -shift ∈ 0..29 -> q30 = u0 << lsh, sticky = 0
    emit_neg_s32(&mut a, R_S0, R_SH);
    a.shf_l(R_Q, R_U0, Src::Reg(R_S0), RZ, Ctrl::stall(6));
    a.mov(R_ST, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::TRUE, lbl_pack, Ctrl::stall(5));

    // shift > 0
    a.bind(lbl_sh_pos);
    a.isetp(0, IntCmp::Ge, true, R_SH, Src::Imm(120), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_sh_mid = a.label();
    a.bra(Pred::not_p(0), lbl_sh_mid, Ctrl::stall(5));
    a.mov(R_Q, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ST, Src::Imm(1), Ctrl::stall(1)); // nonzero lane shifted >= 120 -> sticky = 1!
    a.bra(Pred::TRUE, lbl_pack, Ctrl::stall(5));

    // 1 <= shift < 120: w_idx = shift >> 5 ∈ {0,1,2,3}, bit = shift & 31
    a.bind(lbl_sh_mid);
    a.shf_r_u32(R_S0, RZ, Src::Imm(5), R_SH, Ctrl::stall(1));     // w_idx
    a.lop3(R_S1, R_SH, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));   // bit

    // Default w_idx == 0: lo_w = u0 (R_S2), hi_w = u1 (R_S3), low_or = 0 (R_S4)
    a.mov(R_S2, Src::Reg(R_U0), Ctrl::stall(1));
    a.mov(R_S3, Src::Reg(R_U1), Ctrl::stall(1));
    a.mov(R_S4, Src::Reg(RZ), Ctrl::stall(1));

    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S2, R_U1, Src::Reg(R_S2), Pred::p(0), Ctrl::stall(1));
    a.sel(R_S3, R_U2, Src::Reg(R_S3), Pred::p(0), Ctrl::stall(1));
    a.sel(R_S4, R_U0, Src::Reg(R_S4), Pred::p(0), Ctrl::stall(1));

    a.lop3(R_S5, R_U0, Src::Reg(R_U1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S2, R_U2, Src::Reg(R_S2), Pred::p(0), Ctrl::stall(1));
    a.sel(R_S3, R_U3, Src::Reg(R_S3), Pred::p(0), Ctrl::stall(1));
    a.sel(R_S4, R_S5, Src::Reg(R_S4), Pred::p(0), Ctrl::stall(1));

    a.lop3(R_S6, R_S5, Src::Reg(R_U2), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Imm(3), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S2, R_U3, Src::Reg(R_S2), Pred::p(0), Ctrl::stall(1));
    a.sel(R_S3, RZ, Src::Reg(R_S3), Pred::p(0), Ctrl::stall(1));
    a.sel(R_S4, R_S6, Src::Reg(R_S4), Pred::p(0), Ctrl::stall(6));

    // q = shf_r_u32_lo(lo_w, bit, hi_w)
    a.shf_r_u32_lo(R_Q, R_S2, Src::Reg(R_S1), R_S3, Ctrl::stall(1));
    // rem_bits = (bit == 0) ? 0 : (lo_w << (32 - bit))
    emit_neg_s32(&mut a, R_S5, R_S1);
    a.iadd3(R_S5, R_S5, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(R_S6, R_S2, Src::Reg(R_S5), RZ, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_S6, RZ, Src::Reg(R_S6), Pred::p(0), Ctrl::stall(6));
    a.lop3(R_S4, R_S4, Src::Reg(R_S6), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_S4, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_S5, Src::Imm(1), Ctrl::stall(6));
    a.sel(R_ST, R_S5, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    // Pack `word = (neg << 31) | (q30 << 1) | sticky` (0 if `q30 == 0 && sticky == 0`)
    a.bind(lbl_pack);
    a.lop3(R_S0, R_Q, Src::Reg(R_ST), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_S1, R_NEG, Src::Imm(31), RZ, Ctrl::stall(1));
    a.shf_l(R_S2, R_Q, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_S1, R_S1, Src::Reg(R_S2), R_ST, 0xFE, Ctrl::stall(6));
    a.sel(R_OUT, RZ, Src::Reg(R_S1), Pred::p(0), Ctrl::stall(6));

    // Store word (`STG.E.32`) and (for tid == 0) block exponent (`STG.E.16`)
    a.bind(lbl_store);
    a.mov(R_S0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_WORDS), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_OUT, 0, Ctrl::stall(5).with_rd(2));

    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));
    a.mov(R_S0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_BLK, Src::Reg(R_S0), Src::Cbuf(0, P_EXPS), false, Ctrl::stall(6).with_wait(1 << 2));
    a.stg_e(MemSize::B16, R_PTR, R_EOUT, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_bfp64_encode_from_binned16_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 16,
        block_x: 64,
    }
}

/// PR #44 Pillar 1 Stage-1 **Early Reduction** (`4 B/elem` GPU0 + GPU1 -> `4 B/elem` Node Partial + `1 B` `fb` flag):
/// Runs IMMEDIATELY after intra-socket GPU MoE completes — ZERO wait for CPU cold MoE!
/// Grid: `(D / 64, M, 1)`, Block: `64`, `0` SMEM, `0` BAR.
/// Matches `dyalith_exact_moe::compact_i64_ar::bfp64_early_reduce_pair_soa` bit-for-bit!
pub fn emit_gpu_ar_bfp64_early_stage1_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_W0: u16 = 0x160;
    const P_E0: u16 = 0x168;
    const P_W1: u16 = 0x170;
    const P_E1: u16 = 0x178;
    const P_OW: u16 = 0x180;
    const P_OE: u16 = 0x188;
    const P_OFB: u16 = 0x190;
    const P_D: u16 = 0x198;

    const R_PTR: u8 = 0;    // R0..R1 (even 64-bit addr)
    const R_TID: u8 = 2;
    const R_BX: u8 = 3;
    const R_TOK: u8 = 4;
    const R_COL: u8 = 5;
    const R_IDX: u8 = 6;
    const R_BLK: u8 = 7;
    const R_EB0: u8 = 8;
    const R_EB1: u8 = 9;
    const R_WA: u8 = 10;
    const R_WB: u8 = 11;
    const R_EOUT: u8 = 12;
    const R_OUTW: u8 = 13;
    const R_OUTFB: u8 = 14;
    const R_SH0: u8 = 15;
    const R_SH1: u8 = 16;
    const R_MAXS: u8 = 17;
    const R_SL0: u8 = 18;   // R18..R19 (i64 sum_lo)
    const R_SH_V: u8 = 20;  // R20..R21 (i64 sum_hi)
    const R_TLO: u8 = 22;   // R22..R23 (i64 tmp_lo)
    const R_THI: u8 = 24;   // R24..R25 (i64 tmp_hi)
    const R_S0: u8 = 26;
    const R_S1: u8 = 27;
    const R_S2: u8 = 28;
    const R_S3: u8 = 29;
    const R_S4: u8 = 30;
    const R_S5: u8 = 31;    // peak GPR = R31 <= 45 (regs=48, Volta top-2 reserved!)

    // Helper: decode `Bfp64I32` word `w` into signed 64-bit interval `(tlo, thi)` using `s0, s1`
    let emit_decode_iv = |a: &mut Sm70Asm, w: u8, tlo: u8, thi: u8, s0: u8, s1: u8| {
        // q = (w >> 1) & 0x3FFF_FFFF, st = w & 1, neg = w >> 31
        a.shf_r_u32(s0, RZ, Src::Imm(1), w, Ctrl::stall(1));
        a.lop3(s1, w, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(s0, s0, Src::Imm(0x3FFF_FFFF), RZ, 0xC0, Ctrl::stall(6));
        // pos: lo = q, hi = q + st
        a.mov(tlo, Src::Reg(s0), Ctrl::stall(1));
        a.mov(tlo + 1, Src::Reg(RZ), Ctrl::stall(1));
        a.iadd3(thi, s0, Src::Reg(s1), Src::Reg(RZ), None, Ctrl::stall(1));
        a.mov(thi + 1, Src::Reg(RZ), Ctrl::stall(6));
        // if neg (w < 0 signed): swap & negate -> lo = -(q + st), hi = -q
        a.isetp(0, IntCmp::Lt, true, w, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            // s0 = -(q + st), s1 = -q (both fit in i32 since q <= 2^30 - 1 -> sign extend via ASR 31!)
            a.mov(s0, Src::Reg(tlo), Ctrl::stall(1));
            a.mov(s1, Src::Reg(thi), Ctrl::stall(6));
            emit_neg_s32(a, tlo, s1);
            emit_neg_s32(a, thi, s0);
            a.shf_r_s32(tlo + 1, RZ, Src::Imm(31), tlo, Ctrl::stall(1));
            a.shf_r_s32(thi + 1, RZ, Src::Imm(31), thi, Ctrl::stall(6));
        });
    };

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lea(R_COL, R_BX, Src::Reg(R_TID), 6, None, Ctrl::stall(6).with_wait(0b011));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Cbuf(0, P_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.imad(R_IDX, R_TOK, Src::Cbuf(0, P_D), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 2));
    a.shf_r_u32(R_BLK, RZ, Src::Imm(6), R_IDX, Ctrl::stall(6));

    // Load block exponents `eb0`, `eb1` (`u16` -> sign-extended `i32`!)
    a.mov(R_S0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_BLK, Src::Reg(R_S0), Src::Cbuf(0, P_E0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B16, R_EB0, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));
    a.imad_wide(R_PTR, R_BLK, Src::Reg(R_S0), Src::Cbuf(0, P_E1), false, Ctrl::stall(6).with_wait(1 << 2));
    a.ldg_e(MemSize::B16, R_EB1, R_PTR, 0, Ctrl::stall(5).with_wr(1));
    a.shf_l(R_EB0, R_EB0, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 0));
    a.shf_l(R_EB1, R_EB1, Src::Imm(16), RZ, Ctrl::stall(6).with_wait(1 << 1));
    a.shf_r_s32(R_EB0, RZ, Src::Imm(16), R_EB0, Ctrl::stall(1));
    a.shf_r_s32(R_EB1, RZ, Src::Imm(16), R_EB1, Ctrl::stall(6));

    let lbl_store = a.label();
    // 1. Escape check: eb0 == 0x7FFF || eb1 == 0x7FFF
    a.mov(R_OUTW, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_OUTFB, Src::Imm(1), Ctrl::stall(1));
    a.mov(R_EOUT, Src::Imm(0x7FFF), Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, true, R_EB0, Src::Imm(0x7FFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, true, R_EB1, Src::Imm(0x7FFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_store, Ctrl::stall(5));

    // 2. Both zero: eb0 == -32768 && eb1 == -32768
    a.isetp(0, IntCmp::Eq, true, R_EB0, Src::Imm((-32768i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, true, R_EB1, Src::Imm((-32768i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(2, IntCmp::Eq, true, R_EB0, Src::Imm((-32768i32) as u32), Pred::p(1), PredOp::And, Ctrl::stall(13));
    let lbl_not_both_z = a.label();
    a.bra(Pred::not_p(2), lbl_not_both_z, Ctrl::stall(5));
    a.mov(R_OUTFB, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_EOUT, Src::Imm(0x8000), Ctrl::stall(1));
    a.bra(Pred::TRUE, lbl_store, Ctrl::stall(5));

    a.bind(lbl_not_both_z);
    // Load lane words `w0`, `w1`
    a.mov(R_S0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_W0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_WA, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_W1), false, Ctrl::stall(6).with_wait(1 << 2));
    a.ldg_e(MemSize::B32, R_WB, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    // 3. One-sided zero fast copies (`eb0 == ZERO` -> pass w1/eb1; `eb1 == ZERO` -> pass w0/eb0)
    let lbl_not_e0z = a.label();
    a.bra(Pred::not_p(0), lbl_not_e0z, Ctrl::stall(5));
    a.mov(R_OUTW, Src::Reg(R_WB), Ctrl::stall(1).with_wait(1 << 1));
    a.mov(R_OUTFB, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_EOUT, R_EB1, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_store, Ctrl::stall(5));

    a.bind(lbl_not_e0z);
    let lbl_both_active = a.label();
    a.bra(Pred::not_p(1), lbl_both_active, Ctrl::stall(5));
    a.mov(R_OUTW, Src::Reg(R_WA), Ctrl::stall(1).with_wait(1 << 0));
    a.mov(R_OUTFB, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_EOUT, R_EB0, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_store, Ctrl::stall(5));

    // 4. Both active: e_out = max(eb0, eb1) + 1; if > 30000 -> escape block
    a.bind(lbl_both_active);
    a.isetp(0, IntCmp::Gt, true, R_EB0, Src::Reg(R_EB1), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(0b11));
    a.sel(R_S0, R_EB0, Src::Reg(R_EB1), Pred::p(0), Ctrl::stall(6));
    a.iadd3(R_S0, R_S0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // e_out_i32
    a.isetp(0, IntCmp::Gt, true, R_S0, Src::Imm(30_000), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5)); // keeps R_EOUT=0x7FFF, R_OUTFB=1, R_OUTW=0!

    a.lop3(R_EOUT, R_S0, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(1));
    // If both lane words are 0 -> exact zero lane!
    a.lop3(R_S1, R_WA, Src::Reg(R_WB), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_nz_lane = a.label();
    a.bra(Pred::not_p(0), lbl_nz_lane, Ctrl::stall(5));
    a.mov(R_OUTW, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_OUTFB, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::TRUE, lbl_store, Ctrl::stall(5));

    // Check spread = |eb0 - eb1| <= 30 (strictly fits in i64: 2^30 << 30 = 2^60); else lane fallback (`R_OUTFB = 1`, `R_OUTW = 0`)
    a.bind(lbl_nz_lane);
    emit_neg_s32(&mut a, R_S2, R_EB1);
    a.iadd3(R_S2, R_EB0, Src::Reg(R_S2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, true, R_S2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| { emit_neg_s32(a, R_S2, R_S2); });
    a.isetp(0, IntCmp::Gt, true, R_S2, Src::Imm(30), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5)); // R_OUTW=0, R_OUTFB=1, R_EOUT=e_out!

    // sh0 = (wa == 0) ? 0 : (e_out - eb0); sh1 = (wb == 0) ? 0 : (e_out - eb1)
    emit_neg_s32(&mut a, R_S2, R_EB0);
    a.iadd3(R_SH0, R_S0, Src::Reg(R_S2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_WA, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_SH0, RZ, Src::Reg(R_SH0), Pred::p(0), Ctrl::stall(1));

    emit_neg_s32(&mut a, R_S2, R_EB1);
    a.iadd3(R_SH1, R_S0, Src::Reg(R_S2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_WB, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_SH1, RZ, Src::Reg(R_SH1), Pred::p(0), Ctrl::stall(6));

    // max_s = max(sh0, sh1)
    a.isetp(0, IntCmp::Gt, false, R_SH0, Src::Reg(R_SH1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_MAXS, R_SH0, Src::Reg(R_SH1), Pred::p(0), Ctrl::stall(6));

    // Decode `wa` -> (R_SL0, R_SH_V), shift left by (max_s - sh0)
    emit_decode_iv(&mut a, R_WA, R_SL0, R_SH_V, R_S0, R_S1);
    emit_neg_s32(&mut a, R_S2, R_SH0);
    a.iadd3(R_S2, R_MAXS, Src::Reg(R_S2), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_shl_u64(&mut a, R_SL0, R_SL0 + 1, R_S2, R_S3, R_S4, R_S5);
    emit_shl_u64(&mut a, R_SH_V, R_SH_V + 1, R_S2, R_S3, R_S4, R_S5);

    // Decode `wb` -> (R_TLO, R_THI), shift left by (max_s - sh1), add into (R_SL0, R_SH_V)
    emit_decode_iv(&mut a, R_WB, R_TLO, R_THI, R_S0, R_S1);
    emit_neg_s32(&mut a, R_S2, R_SH1);
    a.iadd3(R_S2, R_MAXS, Src::Reg(R_S2), Src::Reg(RZ), None, Ctrl::stall(6));
    emit_shl_u64(&mut a, R_TLO, R_TLO + 1, R_S2, R_S3, R_S4, R_S5);
    emit_shl_u64(&mut a, R_THI, R_THI + 1, R_S2, R_S3, R_S4, R_S5);

    a.iadd3(R_SL0, R_SL0, Src::Reg(R_TLO), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_SL0 + 1, R_SL0 + 1, Src::Reg(R_TLO + 1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    a.iadd3(R_SH_V, R_SH_V, Src::Reg(R_THI), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_SH_V + 1, R_SH_V + 1, Src::Reg(R_THI + 1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    // add_ceil = (1i64 << max_s) - 1 -> (R_TLO, R_TLO+1)
    a.mov(R_TLO, Src::Imm(1), Ctrl::stall(1));
    a.mov(R_TLO + 1, Src::Reg(RZ), Ctrl::stall(6));
    emit_shl_u64(&mut a, R_TLO, R_TLO + 1, R_MAXS, R_S3, R_S4, R_S5);
    a.iadd3(R_TLO, R_TLO, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_TLO + 1, R_TLO + 1, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    // sum_hi += add_ceil
    a.iadd3(R_SH_V, R_SH_V, Src::Reg(R_TLO), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_SH_V + 1, R_SH_V + 1, Src::Reg(R_TLO + 1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    // q_lo = sum_lo >> max_s, q_hi = (sum_hi + add_ceil) >> max_s
    emit_asr_i64(&mut a, R_SL0, R_SL0 + 1, R_MAXS, R_S3, R_S4, R_S5);
    emit_asr_i64(&mut a, R_SH_V, R_SH_V + 1, R_MAXS, R_S3, R_S4, R_S5);

    // diff = q_hi - q_lo -> (R_TLO, R_TLO+1)
    a.lop3(R_S0, R_SL0, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
    a.lop3(R_S1, R_SL0 + 1, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_S0, R_S0, Src::Imm(1), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_S1, R_S1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    a.iadd3(R_TLO, R_SH_V, Src::Reg(R_S0), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_TLO + 1, R_SH_V + 1, Src::Reg(R_S1), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    // Require `diff_hi == 0 && diff_lo <= 1`; else lane fallback (`R_OUTFB = 1`, `R_OUTW = 0`)
    a.isetp(0, IntCmp::Ne, false, R_TLO + 1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Gt, false, R_TLO, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_store, Ctrl::stall(5));

    // Exact width 0 or 1!
    // If `q_lo == 0 && q_hi == 0` -> exact 0!
    a.lop3(R_S0, R_SL0, Src::Reg(R_SL0 + 1), R_SH_V, 0xFE, Ctrl::stall(6));
    a.lop3(R_S0, R_S0, Src::Reg(R_SH_V + 1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_nz_q = a.label();
    a.bra(Pred::not_p(0), lbl_nz_q, Ctrl::stall(5));
    a.mov(R_OUTW, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_OUTFB, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::TRUE, lbl_store, Ctrl::stall(5));

    a.bind(lbl_nz_q);
    // sticky = diff_lo (0 or 1)
    // If `q_lo >= 0` (`R_SL0+1 >= 0`): neg = 0, mag = q_lo
    // Else (`q_lo < 0`, so `q_hi <= 0`): neg = 1, mag = -q_hi
    a.isetp(0, IntCmp::Lt, true, R_SL0 + 1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_S2, Src::Reg(R_SL0), Ctrl::stall(1));     // mag_lo
    a.mov(R_S3, Src::Reg(R_SL0 + 1), Ctrl::stall(1)); // mag_hi
    a.mov(R_S4, Src::Reg(RZ), Ctrl::stall(1));        // neg = 0
    a.guarded(Pred::p(0), |a| {
        a.lop3(R_S2, R_SH_V, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
        a.lop3(R_S3, R_SH_V + 1, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
        a.iadd3(R_S2, R_S2, Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
        a.iadd3_x(R_S3, R_S3, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
        a.mov(R_S4, Src::Imm(1), Ctrl::stall(1));
    });
    // Check `mag_hi == 0 && mag_lo < (1 << 30)`; else fallback!
    a.isetp(0, IntCmp::Ne, false, R_S3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Ge, false, R_S2, Src::Imm(1u32 << 30), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_store, Ctrl::stall(5));

    // Pack `out_w = (neg << 31) | (mag_lo << 1) | diff_lo`, `out_fb = 0`!
    a.shf_l(R_S4, R_S4, Src::Imm(31), RZ, Ctrl::stall(1));
    a.shf_l(R_S2, R_S2, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_OUTW, R_S4, Src::Reg(R_S2), R_TLO, 0xFE, Ctrl::stall(1));
    a.mov(R_OUTFB, Src::Reg(RZ), Ctrl::stall(6));

    // Store `out_w`, `out_fb`, and (for tid == 0) `out_e`!
    a.bind(lbl_store);
    a.mov(R_S0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_OW), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_OUTW, 0, Ctrl::stall(5).with_rd(2));
    a.mov(R_S0, Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S0), Src::Cbuf(0, P_OFB), false, Ctrl::stall(6).with_wait(1 << 2));
    a.stg_e(MemSize::B8, R_PTR, R_OUTFB, 0, Ctrl::stall(5).with_rd(2));

    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));
    a.mov(R_S0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_BLK, Src::Reg(R_S0), Src::Cbuf(0, P_OE), false, Ctrl::stall(6).with_wait(1 << 2));
    a.stg_e(MemSize::B16, R_PTR, R_EOUT, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gpu_ar_bfp64_early_stage1_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 64,
    }
}

/// PR #44 Pillar 1 Stage-2 **Zero-Host `Bfp64I32` Finalize** (`4 B` narrow streams + sparse `16 B` `BinnedAcc16` fallback):
/// Reads up to 6 `Bfp64I32` streams (`[node0_gpu, node1_gpu, cpu0, cpu1, cpu2, cpu3]`) via pre-populated 128-byte
/// `bfp_desc_va` (`cpu` streams gated by dynamic `cpu_mask_va` so inactive ranks incur 0 PCIe reads!), certifies exact
/// `0 ULP` via 320-bit interval endpoints `(f_lo, f_hi)`, and falls back to exact 8-participant `BinnedAcc16` ONLY on
/// escaped lanes (`~10^-5`). Grid: `(D / 64, M, 1)`, Block: `64`, `0` SMEM, `0` BAR.
pub fn emit_gpu_ar_bfp64_finalize_sm70(out_bf16: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_BFP_DESC: u16 = 0x160;
    const P_FB0: u16 = 0x168;
    const P_FB1: u16 = 0x170;
    const P_DST: u16 = 0x178;
    const P_RAW: u16 = 0x180;
    const P_D: u16 = 0x188;

    const R_V: u8 = 0;      // R0..R3 (4-aligned LDG.E.128 for fallback)
    const R_ACC: u8 = 4;    // R4..R13 (10-word 320-bit exact accumulator, even-aligned!)
    const R_PTR: u8 = 14;   // R14..R15 (even 64-bit addr)
    const R_BASE: u8 = 16;  // R16..R17 (even 64-bit stream base ptr)
    const R_MVA: u8 = 18;   // R18..R19 (even 64-bit mask/exp ptr)
    const R_S: [u8; 8] = [20, 21, 22, 23, 24, 25, 26, 27];
    const R_TOK: u8 = 28;
    const R_COL: u8 = 29;
    const R_IDX: u8 = 30;
    const R_BLK: u8 = 31;
    const R_K: u8 = 32;
    const R_PASS: u8 = 33;
    const R_ANYST: u8 = 34;
    const R_FLO: u8 = 35;
    const R_FHI: u8 = 36;
    const R_OUT: u8 = 37;
    const R_VLO: u8 = 38;
    const R_VHI: u8 = 39;
    const R_EXP: u8 = 40;
    const R_LIMB: u8 = 41;
    const R_BIN: u8 = 42;
    const R_NEG: u8 = 43;
    const R_16: u8 = 44;
    const R_40: u8 = 45;    // peak GPR = R45 <= 61 (regs=64, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_S[0], SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_S[1], SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_TOK, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.lea(R_COL, R_S[1], Src::Reg(R_S[0]), 6, None, Ctrl::stall(6).with_wait(0b011));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Cbuf(0, P_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.imad(R_IDX, R_TOK, Src::Cbuf(0, P_D), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 2));
    a.shf_r_u32(R_BLK, RZ, Src::Imm(6), R_IDX, Ctrl::stall(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_40, Src::Imm(40), Ctrl::stall(1));

    let lbl_fallback = a.label();
    let lbl_store = a.label();

    // Check Stage-1 Early Reduction fallback flags `fb0[idx] | fb1[idx]`
    a.mov(R_S[0], Src::Imm(1), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[0]), Src::Cbuf(0, P_FB0), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B8, R_S[1], R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[0]), Src::Cbuf(0, P_FB1), false, Ctrl::stall(6).with_wait(1 << 2));
    a.ldg_e(MemSize::B8, R_S[2], R_PTR, 0, Ctrl::stall(5).with_wr(1));
    a.lop3(R_S[1], R_S[1], Src::Reg(R_S[2]), RZ, 0xFC, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Ne, false, R_S[1], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fallback, Ctrl::stall(5));

    // Fast path: 1 pass (`pass=0`, `lo_sum`) if `any_sticky == 0`, else 2 passes (`lo_sum` & `hi_sum`)
    // certifying `f_lo == f_hi` (or `bf16(f_lo) == bf16(f_hi)`)!
    a.mov(R_PASS, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ANYST, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_FLO, Src::Reg(RZ), Ctrl::stall(1));

    let lbl_pass_loop = a.label();
    a.bind(lbl_pass_loop);
    for i in (0u8..10u8).step_by(2) {
        a.cs2r_zero64(R_ACC + i, Ctrl::stall(1));
    }
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_bfp_k = a.label();
    let lbl_bfp_k_next = a.label();
    let lbl_bfp_k_done = a.label();
    a.bind(lbl_bfp_k);
    a.isetp(0, IntCmp::Ge, false, R_K, Src::Imm(6), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_bfp_k_done, Ctrl::stall(5));

    // For `k >= 2` (CPU streams `0..4`), check `cpu_mask_va = *(u64*)(bfp_desc + 96 + (k - 2) * 8) = bfp_desc + 80 + k * 8`
    a.isetp(1, IntCmp::Ge, false, R_K, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_load_bfp_ptrs = a.label();
    a.bra(Pred::not_p(1), lbl_load_bfp_ptrs, Ctrl::stall(5));
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_K, Src::Reg(R_S[0]), Src::Cbuf(0, P_BFP_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_MVA, R_PTR, 80, Ctrl::stall(5).with_wr(0));
    a.lop3(R_S[1], R_MVA, Src::Reg(R_MVA + 1), RZ, 0xFC, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_S[1], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_bfp_k_next, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_S[2], R_MVA, 0, Ctrl::stall(5).with_wr(0));
    a.shf_r_u32(R_S[2], RZ, Src::Reg(R_TOK), R_S[2], Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_S[2], R_S[2], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_bfp_k_next, Ctrl::stall(5));

    a.bind(lbl_load_bfp_ptrs);
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_K, Src::Reg(R_S[0]), Src::Cbuf(0, P_BFP_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_BASE, R_PTR, 0, Ctrl::stall(1).with_wr(0));  // words_va[k]
    a.ldg_e(MemSize::B64, R_MVA, R_PTR, 48, Ctrl::stall(5).with_wr(1));  // exps_va[k]
    a.lop3(R_S[0], R_BASE, Src::Reg(R_BASE + 1), RZ, 0xFC, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Eq, false, R_S[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_bfp_k_next, Ctrl::stall(5));

    // Load block exponent `ek = sign_extend_i16(exps_va[k][blk])`
    a.mov(R_S[0], Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_BLK, Src::Reg(R_S[0]), Src::Reg(R_MVA), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B16, R_EXP, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.shf_l(R_EXP, R_EXP, Src::Imm(16), RZ, Ctrl::stall(6).with_wait(1 << 0));
    a.shf_r_s32(R_EXP, RZ, Src::Imm(16), R_EXP, Ctrl::stall(6));

    // Check ESCAPE (`0x7FFF`) -> fallback; ZERO (`-32768`) -> skip; out of `[-131, 124]` -> fallback!
    a.isetp(0, IntCmp::Eq, true, R_EXP, Src::Imm(0x7FFF), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fallback, Ctrl::stall(5));
    a.isetp(0, IntCmp::Eq, true, R_EXP, Src::Imm((-32768i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_bfp_k_next, Ctrl::stall(5));
    a.isetp(0, IntCmp::Lt, true, R_EXP, Src::Imm((-131i32) as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Gt, true, R_EXP, Src::Imm(124), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fallback, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_fallback, Ctrl::stall(5));

    // Load 4-byte word `wk = words_va[k][idx]`
    a.mov(R_S[0], Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[0]), Src::Reg(R_BASE), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_S[7], R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Eq, false, R_S[7], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), lbl_bfp_k_next, Ctrl::stall(5));

    // Unpack `q = (w >> 1) & 0x3FFF_FFFF`, `st = w & 1`, `neg_bit = w >> 31`
    a.shf_r_u32(R_VLO, RZ, Src::Imm(1), R_S[7], Ctrl::stall(6));
    a.lop3(R_S[6], R_S[7], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // st
    a.lop3(R_VLO, R_VLO, Src::Imm(0x3FFF_FFFF), RZ, 0xC0, Ctrl::stall(6)); // q
    a.lop3(R_ANYST, R_ANYST, Src::Reg(R_S[6]), RZ, 0xFC, Ctrl::stall(6));
    a.shf_r_u32(R_S[4], RZ, Src::Imm(31), R_S[7], Ctrl::stall(6)); // neg_bit ∈ {0, 1}
    a.isetp(0, IntCmp::Ne, false, R_S[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // neg

    // Select magnitude: add `st` iff `(neg_bit ^ R_PASS) != 0` (plain LOP3 XOR 0x3C, zero PredOp::Xor!)
    a.lop3(R_S[4], R_S[4], Src::Reg(R_PASS), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_S[5], R_VLO, Src::Reg(R_S[6]), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Ne, false, R_S[4], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_VLO, R_S[5], Src::Reg(R_VLO), Pred::p(2), Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| { emit_neg_s32(a, R_VLO, R_VLO); });
    a.shf_r_s32(R_VHI, RZ, Src::Imm(31), R_VLO, Ctrl::stall(6));
    a.iadd3(R_EXP, R_EXP, Src::Imm((-29i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));

    emit_add_i64_pow2_to_320(
        &mut a,
        R_ACC,
        R_VLO,
        R_VHI,
        R_EXP,
        [R_S[0], R_S[1], R_S[2], R_S[3], R_S[4], R_S[5]],
    );

    a.bind(lbl_bfp_k_next);
    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_bfp_k, Ctrl::stall(5));

    a.bind(lbl_bfp_k_done);
    emit_320_to_f32_rne(&mut a, R_OUT, R_ACC, R_S);

    a.isetp(0, IntCmp::Eq, false, R_PASS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_check_hi = a.label();
    a.bra(Pred::not_p(0), lbl_check_hi, Ctrl::stall(5));

    // Pass 0 finished: if `R_ANYST == 0` -> degenerate point interval -> 100% certified, jump to `lbl_store`!
    a.mov(R_FLO, Src::Reg(R_OUT), Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_ANYST, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));
    a.mov(R_PASS, Src::Imm(1), Ctrl::stall(1));
    a.bra(Pred::TRUE, lbl_pass_loop, Ctrl::stall(5));

    // Pass 1 finished: certify `f_lo == f_hi` (or `bf16(f_lo) == bf16(f_hi)`)!
    a.bind(lbl_check_hi);
    a.mov(R_FHI, Src::Reg(R_OUT), Ctrl::stall(6));
    if out_bf16 {
        emit_f32_to_bf16_rne(&mut a, R_S[0], R_FLO, R_S[2]);
        emit_f32_to_bf16_rne(&mut a, R_S[1], R_FHI, R_S[2]);
        a.isetp(0, IntCmp::Eq, false, R_S[0], Src::Reg(R_S[1]), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    } else {
        a.isetp(0, IntCmp::Eq, false, R_FLO, Src::Reg(R_FHI), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    }
    a.mov(R_OUT, Src::Reg(R_FLO), Ctrl::stall(6));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));

    // Sparse exact 8-participant `BinnedAcc16` 320-bit fallback (`~10^-5` lanes -> 100% `0 ULP` proof!)
    a.bind(lbl_fallback);
    for i in (0u8..10u8).step_by(2) {
        a.cs2r_zero64(R_ACC + i, Ctrl::stall(1));
    }
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_fb_k = a.label();
    let lbl_fb_k_next = a.label();
    let lbl_fb_k_done = a.label();
    a.bind(lbl_fb_k);
    a.isetp(0, IntCmp::Ge, false, R_K, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fb_k_done, Ctrl::stall(5));

    a.isetp(1, IntCmp::Ge, false, R_K, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_fb_load_ptr = a.label();
    a.bra(Pred::not_p(1), lbl_fb_load_ptr, Ctrl::stall(5));
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_K, Src::Reg(R_S[0]), Src::Cbuf(0, P_RAW), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_MVA, R_PTR, 32, Ctrl::stall(5).with_wr(0));
    a.lop3(R_S[1], R_MVA, Src::Reg(R_MVA + 1), RZ, 0xFC, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_S[1], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fb_k_next, Ctrl::stall(5));
    a.ldg_e(MemSize::B32, R_S[2], R_MVA, 0, Ctrl::stall(5).with_wr(0));
    a.shf_r_u32(R_S[2], RZ, Src::Reg(R_TOK), R_S[2], Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_S[2], R_S[2], Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S[2], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fb_k_next, Ctrl::stall(5));

    a.bind(lbl_fb_load_ptr);
    a.mov(R_S[0], Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_K, Src::Reg(R_S[0]), Src::Cbuf(0, P_RAW), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_BASE, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_S[0], R_BASE, Src::Reg(R_BASE + 1), RZ, 0xFC, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_S[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fb_k_next, Ctrl::stall(5));

    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_16), Src::Reg(R_BASE), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_V, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Eq, false, R_V + 3, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), lbl_fb_k_next, Ctrl::stall(5));

    a.shf_r_u32(R_BIN, RZ, Src::Imm(24), R_V + 3, Ctrl::stall(1));
    a.shf_r_u32(R_NEG, RZ, Src::Imm(27), R_V + 3, Ctrl::stall(6));
    a.lop3(R_BIN, R_BIN, Src::Imm(7), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_NEG, R_NEG, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.mov(R_LIMB, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_limb_loop = a.label();
    let lbl_limb_next = a.label();
    a.bind(lbl_limb_loop);
    a.isetp(0, IntCmp::Ge, false, R_LIMB, Src::Imm(3), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Gt, false, R_LIMB, Src::Reg(R_BIN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_fb_k_next, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_fb_k_next, Ctrl::stall(5));

    let lbl_l1 = a.label();
    let lbl_l2 = a.label();
    let lbl_l_ready = a.label();
    a.isetp(0, IntCmp::Eq, false, R_LIMB, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, false, R_LIMB, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_l1, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_l2, Ctrl::stall(5));

    a.mov(R_VLO, Src::Reg(R_V), Ctrl::stall(1));
    a.lop3(R_VHI, R_V + 1, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_l_ready, Ctrl::stall(5));

    a.bind(lbl_l1);
    a.shf_r_u32_lo(R_VLO, R_V + 1, Src::Imm(8), R_V + 2, Ctrl::stall(1));
    a.shf_r_u32(R_VHI, RZ, Src::Imm(8), R_V + 2, Ctrl::stall(6));
    a.lop3(R_VHI, R_VHI, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_l_ready, Ctrl::stall(5));

    a.bind(lbl_l2);
    a.shf_r_u32_lo(R_VLO, R_V + 2, Src::Imm(16), R_V + 3, Ctrl::stall(1));
    a.shf_r_u32(R_VHI, RZ, Src::Imm(16), R_V + 3, Ctrl::stall(6));
    a.lop3(R_VHI, R_VHI, Src::Imm(0xFF), RZ, 0xC0, Ctrl::stall(6));

    a.bind(lbl_l_ready);
    a.lop3(R_S[0], R_VLO, Src::Reg(R_VHI), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_S[0], Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_limb_next, Ctrl::stall(5));

    a.isetp(0, IntCmp::Ne, false, R_NEG, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_l_pos = a.label();
    a.bra(Pred::not_p(0), lbl_l_pos, Ctrl::stall(5));
    a.lop3(R_VLO, R_VLO, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
    a.lop3(R_VHI, R_VHI, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_VLO, R_VLO, Src::Imm(1), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(R_VHI, R_VHI, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    a.bind(lbl_l_pos);

    emit_neg_s32(&mut a, R_S[0], R_LIMB);
    a.iadd3(R_S[0], R_BIN, Src::Reg(R_S[0]), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_EXP, R_S[0], Src::Reg(R_40), Src::Imm((-160i32) as u32), true, Ctrl::stall(6));
    emit_add_i64_pow2_to_320(
        &mut a,
        R_ACC,
        R_VLO,
        R_VHI,
        R_EXP,
        [R_S[0], R_S[1], R_S[2], R_S[3], R_S[4], R_S[5]],
    );

    a.bind(lbl_limb_next);
    a.iadd3(R_LIMB, R_LIMB, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_limb_loop, Ctrl::stall(5));

    a.bind(lbl_fb_k_next);
    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_fb_k, Ctrl::stall(5));

    a.bind(lbl_fb_k_done);
    emit_320_to_f32_rne(&mut a, R_OUT, R_ACC, R_S);

    a.bind(lbl_store);
    if out_bf16 {
        emit_f32_to_bf16_rne(&mut a, R_OUT, R_OUT, R_S[0]);
        a.mov(R_S[1], Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[1]), Src::Cbuf(0, P_DST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B16, R_PTR, R_OUT, 0, Ctrl::stall(5));
    } else {
        a.mov(R_S[1], Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_IDX, Src::Reg(R_S[1]), Src::Cbuf(0, P_DST), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR, R_OUT, 0, Ctrl::stall(5));
    }

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if out_bf16 {
            "sass_gpu_ar_bfp64_finalize_bf16_sm70".to_string()
        } else {
            "sass_gpu_ar_bfp64_finalize_f32_sm70".to_string()
        },
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_all_pr23_exact_moe_kernels() {
        let ks = [
            emit_hmma884_fasi_higham_probe_sm70(),
            emit_act_split_planes12_sm70(false),
            emit_act_split_planes12_sm70(true),
            emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70(),
            emit_mxfp4_exact_hmma_8x32x64_down_sm70(),
            emit_exact_moe_epilogue_sm70(false),
            emit_exact_moe_epilogue_sm70(true),
            emit_moe_reduce_binned32_sm70(),
            emit_act_split_planes4_sm70(false),
            emit_act_split_planes4_sm70(true),
            emit_act_split_planes4_i8_sm70(false),
            emit_act_split_planes4_i8_sm70(true),
            emit_mxfp4_exact_hmma_p4_2bit_sm70(true),
            emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(true),
            emit_mxfp4_exact_hmma_p4_2bit_sm70(false),
            emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(false),
            emit_exact_moe_p4_swiglu_sm70(),
            emit_exact_moe_p4_dn_reduce_binned16_sm70(),
            emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70(),
            emit_exact_moe_p4_dn_reduce_f32_add_hmma_sm70(),
            emit_exmoe_idp4a_sm70(true, 1),
            emit_exmoe_idp4a_sm70(false, 1),
            emit_exmoe_idp4a_sm70(true, 2),
            emit_exmoe_idp4a_sm70(false, 2),
            emit_exmoe_idp4a_sm70(true, 4),
            emit_exmoe_idp4a_sm70(false, 4),
            emit_unpack_hmma16_to_rowmajor_sm70(),
            emit_unpack_s2bit_to_u8_sm70(),
            emit_patch_rare_blocks_mxfp4_sm70(),
            emit_gpu_ar_binned16_stage1_sm70(),
            emit_gpu_ar_binned16_stage2_sm70(true),
            emit_gpu_ar_binned16_stage2_sm70(false),
            emit_bfp64_encode_from_binned16_sm70(),
            emit_gpu_ar_bfp64_early_stage1_sm70(),
            emit_gpu_ar_bfp64_finalize_sm70(true),
            emit_gpu_ar_bfp64_finalize_sm70(false),
        ];
        for k in &ks {
            assert!(!k.code.is_empty(), "{} empty", k.name);
            assert_eq!(k.code.len() % 16, 0, "{} misaligned", k.name);
            assert!(k.regs <= 96, "{} regs={} > 96", k.name, k.regs);
            assert!(k.smem_bytes <= 12_800, "{} smem={} > 12800", k.name, k.smem_bytes);
        }
        // Verify PR #25 EXMOE-IDP4A zero-SMEM kernels fit inside Volta's 12 KiB L0 I-cache!
        for k in [
            emit_exmoe_idp4a_sm70(true, 1),
            emit_exmoe_idp4a_sm70(false, 1),
            emit_exmoe_idp4a_sm70(true, 2),
            emit_exmoe_idp4a_sm70(false, 2),
            emit_exmoe_idp4a_sm70(true, 4),
            emit_exmoe_idp4a_sm70(false, 4),
        ] {
            assert_eq!(k.smem_bytes, 0);
            assert_eq!(k.barriers, 0);
            assert_eq!(k.block_x, 32);
            assert!(
                k.code.len() <= 12_288,
                "{} code={} B > 12 KiB L0 I-cache!",
                k.name,
                k.code.len()
            );
        }
    }
}
