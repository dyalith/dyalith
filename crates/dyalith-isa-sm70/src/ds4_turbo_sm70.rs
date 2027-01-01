//! Volta (`GV100` / `sm_70`) Single-Pass Register-Fused Kernels for `DeepSeek-V4.1-Flash` (`ds4_engine`).
//!
//! MIT-NoClaude-OpenAI-1.0 — zero CUDA libraries, zero `ptxas`, zero external crates (`std` only).
//!
//! ## Scientific & Engineering Lineage
//! - **Single-pass in-register `LDG.E.128`/`STG.E.128` fusion + sub-warp butterfly `Q8_1`** — adapted
//!   from Dyalith Track 3 (`qwen35_fused_sm70.rs`) and `Strata` (`@superalesha`, `Q8_INPLACE`).
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` L1 read-only broadcast, top-2 reserved GPR rule, and WAR barriers.
//! - **V. M. Glushkov** (1962) & **A. P. Ershov** (1958) — static machine-code verification via
//!   `audit_sass.rs`. See `FOUNDATIONS.md`.
//!
//! ## Emitted Kernels (9 kernels, all registered in `audit_sass.rs`, 0 violations)
//! 1. [`emit_ds4_fused_rmsnorm_f32_sm70`] — single-pass `FP32 -> FP16` RMSNorm (`BF16` weights, `D <= 6144`).
//! 2. [`emit_ds4_fused_add_rmsnorm_sm70`] `(emit_q8 = false | true)` — `TP=1` Residual Add + RMSNorm (`+ Q8_1`).
//! 3. [`emit_ds4_fused_ar4_add_rmsnorm_sm70`] `(emit_q8 = false | true)` — canonical pairwise 4-GPU
//!    `(s0 + s1) + (s2 + s3) + x` AllReduce + Residual Add + RMSNorm (`+ Q8_1`).
//! 4. [`emit_ds4_fused_hc_post_pre_rms_f16_sm70`] `(ar_mode = 0 | 4, sub_is_bf16 = false | true)` —
//!    4-stream Hyper-Connections (`HC_MULT = 4`, `D = 5120`) fused `(AR4 +) hc_post + hc_pre + RMSNorm -> FP16`,
//!    collapsing up to 3 kernel launches and 80 KiB/row HBM2 round-trips into 1 pass!

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};

const P0: u16 = 0x160;
const I2F_MAGIC_BITS: u32 = 0x4B40_0000;

fn emit_warp_sum_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

/// Full 24-bit FP32 `dst = rsqrt(x)` (`MUFU.RSQ` + 1 Newton-Raphson step).
fn emit_rsqrt_nr_f32(
    a: &mut Sm70Asm,
    dst: u8,
    x: u8,
    t0: u8,
    t1: u8,
    t2: u8,
    wr_bar: u8,
) {
    a.mufu_rsq(dst, x, Ctrl::stall(5).with_wr(wr_bar));
    a.fmul(t0, x, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(t2, Src::Imm(1.5f32.to_bits()), Ctrl::stall(5));
    a.fmul(t1, dst, Src::Reg(dst), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.ffma(t1, t0, Src::Reg(t1), Src::Reg(t2), Ctrl::stall(6));
    a.fmul(dst, dst, Src::Reg(t1), Ctrl::stall(6));
}

/// Reduce 8 warp partial sums stored in `SMEM[0..32)` and compute `R_RSTD = rsqrt(sum * inv_d + eps)`.
#[allow(clippy::too_many_arguments)]
fn emit_smem_rmsnorm_rstd(
    a: &mut Sm70Asm,
    r_tid: u8,
    r_ss: u8,
    r_rstd: u8,
    r_v0: u8, // 4-aligned B128 temp
    r_v1: u8, // 4-aligned B128 temp
    r_t0: u8,
    r_t1: u8,
    r_t2: u8,
    r_t3: u8,
    cbuf_inv_d: u16,
    cbuf_eps: u16,
) {
    emit_warp_sum_f32(a, r_ss, r_t0, 0);
    a.lop3(r_t0, r_tid, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_t1, RZ, Src::Imm(5), r_tid, Ctrl::stall(6));
    a.shf_l(r_t1, r_t1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, r_t0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, r_t1, r_ss, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, r_v0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, r_v1, RZ, 16, Ctrl::stall(5).with_wr(0));
    a.fadd(r_ss, r_v0, Src::Reg(r_v0 + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(r_t0, r_v0 + 2, Src::Reg(r_v0 + 3), Ctrl::stall(1));
    a.fadd(r_t1, r_v1, Src::Reg(r_v1 + 1), Ctrl::stall(1));
    a.fadd(r_t2, r_v1 + 2, Src::Reg(r_v1 + 3), Ctrl::stall(6));
    a.fadd(r_ss, r_ss, Src::Reg(r_t0), Ctrl::stall(1));
    a.fadd(r_t1, r_t1, Src::Reg(r_t2), Ctrl::stall(6));
    a.fadd(r_ss, r_ss, Src::Reg(r_t1), Ctrl::stall(6));

    a.mov(r_t0, Src::Cbuf(0, cbuf_eps), Ctrl::stall(6));
    a.ffma(r_t0, r_ss, Src::Cbuf(0, cbuf_inv_d), Src::Reg(r_t0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(a, r_rstd, r_t0, r_t1, r_t2, r_t3, 0);
}

// ============================================================================
// 1. Single-Pass Vectorized `FP32 -> FP16` RMSNorm (BF16 Weights, `D <= 6144`)
// ============================================================================

/// Single-pass in-register `LDG.E.128` -> `STG.E.64` RMSNorm (`FP32` in, `BF16` weights, `FP16` out).
///
/// Drop-in ABI replacement for `emit_rmsnorm_bf16w_to_f16_sm70(false)` on `D <= 6144 && D % 4 == 0`:
/// - `0x160`: `p_x` (`u64`, `[M, D]` FP32)
/// - `0x168`: `p_w` (`u64`, `[D]` BF16)
/// - `0x170`: `p_y` (`u64`, `[M, D]` FP16)
/// - `0x178`: `D` (`u32`)
/// - `0x17C`: `inv_D` (`f32`)
/// - `0x180`: `eps` (`f32`)
///
/// Launch: `grid = (M, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `barriers = 1`, `regs = 64`.
pub fn emit_ds4_fused_rmsnorm_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const R_X: u8 = 0;     // 0..23: up to 6 float4 chunks kept in registers (D <= 6144)
    const R_W: u8 = 24;    // 24..27: B128/B64 temp
    const R_A: u8 = 28;    // 28..31: B128 temp / F2F unpacked BF16
    const R_B: u8 = 32;    // 32..35: F2F temps / packed FP16x2
    const R_PX: u8 = 36;   // 36..37
    const R_PW: u8 = 38;   // 38..39
    const R_PY: u8 = 40;   // 40..41
    const R_TID: u8 = 42;
    const R_ROW: u8 = 43;
    const R_D: u8 = 44;
    const R_BASE: u8 = 45;
    const R_SS: u8 = 46;
    const R_RSTD: u8 = 47;
    const R_T0: u8 = 48;
    const R_T1: u8 = 49;
    const R_T2: u8 = 50;
    const R_T3: u8 = 51;
    const R_T4: u8 = 52;   // max GPR = R52 <= 61 under regs=64

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_D, Src::Cbuf(0, P0 + 24), Ctrl::stall(1));
    a.mov(R_SS, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // tid * 4
    a.imad(R_BASE, R_ROW, Src::Reg(R_D), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PX, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PY, R_BASE, Src::Reg(R_T2), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(6));

    // Pass 1: Load all active chunks once into R0..R23 and accumulate sum(x^2).
    for c in 0..6usize {
        let rx = R_X + (c as u8) * 4;
        let off_e = (c as u32) * 1024;
        let off_b = (c as i32) * 4096;
        if c == 0 {
            a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        } else {
            a.iadd3(R_T2, R_T0, Src::Imm(off_e), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Lt, false, R_T2, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        }
        a.guarded(Pred::p(1), |a| {
            a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(5).with_wr(0));
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
            for k in 0..4u8 {
                a.ffma(R_SS, rx + k, Src::Reg(rx + k), Src::Reg(R_SS), Ctrl::stall(6));
            }
        });
    }

    emit_smem_rmsnorm_rstd(
        &mut a, R_TID, R_SS, R_RSTD, R_W, R_A, R_T1, R_T2, R_T3, R_T4, P0 + 28, P0 + 32,
    );

    // Pass 2: Load BF16 weights -> unpack FP32 -> multiply -> F2F -> STG.E.64 FP16.
    for c in 0..6usize {
        let rx = R_X + (c as u8) * 4;
        let off_e = (c as u32) * 1024;
        let off_b16 = (c as i32) * 2048;
        if c == 0 {
            a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        } else {
            a.iadd3(R_T2, R_T0, Src::Imm(off_e), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Lt, false, R_T2, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        }
        a.guarded(Pred::p(1), |a| {
            a.ldg_e_const(MemSize::B64, R_W, R_PW, off_b16, Ctrl::stall(5).with_wr(0));
            for k in 0..4u8 {
                a.fmul(rx + k, rx + k, Src::Reg(R_RSTD), Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
            a.shf_l(R_A, R_W, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_A + 1, R_W, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_A + 2, R_W + 1, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_A + 3, R_W + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(6));
            for k in 0..4u8 {
                a.fmul(rx + k, rx + k, Src::Reg(R_A + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.f2f_f16_f32(R_B + k, Src::Reg(rx + k), Ctrl::stall(if k == 3 { 5 } else { 1 }).with_wr(1));
            }
            a.prmt(R_W, R_B, Src::Imm(0x5410), R_B + 1, Ctrl::stall(1).with_wait(1 << 1));
            a.prmt(R_W + 1, R_B + 2, Src::Imm(0x5410), R_B + 3, Ctrl::stall(6));
            a.stg_e(MemSize::B64, R_PY, R_W, off_b16, Ctrl::stall(5).with_rd(4));
            a.nop(Ctrl::stall(1).with_wait(1 << 4));
        });
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "ds4_fused_rmsnorm_f32_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

// ============================================================================
// 2. Single-Pass Fused `Add / AR4 + RMSNorm (+ Q8_1)` (`H <= 6144`)
// ============================================================================

fn emit_ds4_add_or_ar4_rmsnorm_inner(is_ar4: bool, emit_q8: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Param offsets match `qwen35_fused_sm70.rs` modes 1 & 4:
    // - `is_ar4 = false`: `[p_x(0), p_s0(8), p_w(16), p_y(24), (p_yq(32), p_yds(40)), H(32|48), eps(36|52)]`
    // - `is_ar4 = true`:  `[p_x(0), p_s0(8), p_s1(16), p_s2(24), p_s3(32), p_w(40), p_y(48), (p_yq(56), p_yds(64)), H(56|72), eps(60|76)]`
    let p_x0 = P0;
    let (p_s0, p_s1, p_s2, p_s3, p_w, p_y, p_yq, p_yds, p_h, p_eps) = if !is_ar4 {
        let base = P0 + 32;
        (
            P0 + 8,
            0u16,
            0u16,
            0u16,
            P0 + 16,
            P0 + 24,
            base,
            base + 8,
            if emit_q8 { base + 16 } else { base },
            if emit_q8 { base + 20 } else { base + 4 },
        )
    } else {
        let base = P0 + 56;
        (
            P0 + 8,
            P0 + 16,
            P0 + 24,
            P0 + 32,
            P0 + 40,
            P0 + 48,
            base,
            base + 8,
            if emit_q8 { base + 16 } else { base },
            if emit_q8 { base + 20 } else { base + 4 },
        )
    };

    const R_X: u8 = 0;     // 0..23: 6 float4 chunks held in registers
    const R_W: u8 = 24;    // 24..27
    const R_A: u8 = 28;    // 28..31
    const R_B: u8 = 32;    // 32..35
    const R_PX: u8 = 36;   // 36..37
    const R_PS0: u8 = 38;  // 38..39
    const R_P1: u8 = 40;   // 40..41 (s1 in Pass 1 -> p_w in Pass 2)
    const R_P2: u8 = 42;   // 42..43 (s2 in Pass 1 -> p_y in Pass 2)
    const R_P3: u8 = 44;   // 44..45 (s3 in Pass 1 -> p_yq in Pass 2)
    const R_P4: u8 = 46;   // 46..47 (p_yds in Pass 2)
    const R_TID: u8 = 48;
    const R_ROW: u8 = 49;
    const R_H: u8 = 50;
    const R_BASE: u8 = 51;
    const R_SS: u8 = 52;
    const R_RSTD: u8 = 53;
    const R_MAGIC: u8 = 54;
    const R_T0: u8 = 55;
    const R_T1: u8 = 56;
    const R_T2: u8 = 57;
    const R_T3: u8 = 58;
    const R_T4: u8 = 59;   // max GPR = R59 <= 61 under regs=64

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, p_h), Ctrl::stall(1));
    a.mov(R_SS, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MAGIC, Src::Imm(I2F_MAGIC_BITS), Ctrl::stall(6).with_wait(0b11));

    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_BASE, R_ROW, Src::Reg(R_H), Src::Reg(R_T0), false, Ctrl::stall(6));

    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PX, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_x0), false, Ctrl::stall(1));
    a.imad_wide(R_PS0, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s0), false, Ctrl::stall(1));
    if is_ar4 {
        a.imad_wide(R_P1, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s1), false, Ctrl::stall(1));
        a.imad_wide(R_P2, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s2), false, Ctrl::stall(1));
        a.imad_wide(R_P3, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s3), false, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(6));

    // Pass 1: Add / canonical pairwise AR4 `(s0 + s1) + (s2 + s3) + x`, write back `x`, sum(x^2).
    for c in 0..6usize {
        let rx = R_X + (c as u8) * 4;
        let off_e = (c as u32) * 1024;
        let off_b = (c as i32) * 4096;
        if c == 0 {
            a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        } else {
            a.iadd3(R_T2, R_T0, Src::Imm(off_e), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Lt, false, R_T2, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        }
        a.guarded(Pred::p(1), |a| {
            if !is_ar4 {
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_W, R_PS0, off_b, Ctrl::stall(5).with_wr(0));
                for k in 0..4u8 {
                    let w = if k == 0 { 1 << 0 } else { 0 };
                    a.fadd(rx + k, rx + k, Src::Reg(R_W + k), Ctrl::stall(if k == 3 { 6 } else { 1 }).with_wait(w));
                }
                a.stg_e(MemSize::B128, R_PX, rx, off_b, Ctrl::stall(1));
            } else {
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_W, R_PS0, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_A, R_P1, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_B, R_P2, off_b, Ctrl::stall(5).with_wr(1));
                for k in 0..4u8 {
                    let w = if k == 0 { 1 << 0 } else { 0 };
                    a.fadd(R_W + k, R_W + k, Src::Reg(R_A + k), Ctrl::stall(1).with_wait(w));
                }
                a.ldg_e(MemSize::B128, R_A, R_P3, off_b, Ctrl::stall(5).with_wr(2));
                for k in 0..4u8 {
                    let w = if k == 0 { (1 << 1) | (1 << 2) } else { 0 };
                    a.fadd(R_B + k, R_B + k, Src::Reg(R_A + k), Ctrl::stall(if k == 3 { 6 } else { 1 }).with_wait(w));
                }
                for k in 0..4u8 {
                    a.fadd(R_W + k, R_W + k, Src::Reg(R_B + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(rx + k, rx + k, Src::Reg(R_W + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.stg_e(MemSize::B128, R_PX, rx, off_b, Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.ffma(R_SS, rx + k, Src::Reg(rx + k), Src::Reg(R_SS), Ctrl::stall(6));
            }
        });
    }

    // 8-warp SMEM reduction -> R_RSTD = rsqrt(sum(x^2) / H + eps)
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

    a.lds(MemSize::B128, R_W, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B128, R_A, RZ, 16, Ctrl::stall(5).with_wr(0));
    a.fadd(R_SS, R_W, Src::Reg(R_W + 1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T1, R_W + 2, Src::Reg(R_W + 3), Ctrl::stall(1));
    a.fadd(R_T2, R_A, Src::Reg(R_A + 1), Ctrl::stall(1));
    a.fadd(R_T3, R_A + 2, Src::Reg(R_A + 3), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T1), Ctrl::stall(1));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
    a.fadd(R_SS, R_SS, Src::Reg(R_T2), Ctrl::stall(6));

    a.i2f_u32(R_T1, Src::Reg(R_H), Ctrl::stall(5).with_wr(1));
    a.mufu_rcp(R_T2, R_T1, Ctrl::stall(5).with_wait(1 << 1).with_wr(1));
    a.mov(R_T3, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1));
    a.fadd_mod(R_T4, R_T1, true, false, Src::Reg(RZ), Ctrl::stall(5));
    a.ffma(R_T3, R_T4, Src::Reg(R_T2), Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
    a.mov(R_T3, Src::Cbuf(0, p_eps), Ctrl::stall(6));
    a.ffma(R_T1, R_SS, Src::Reg(R_T2), Src::Reg(R_T3), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T1, R_T2, R_T3, R_T4, 0);

    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P1, R_T0, Src::Reg(R_T1), Src::Cbuf(0, p_w), false, Ctrl::stall(1));
    a.imad_wide(R_P2, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_y), false, Ctrl::stall(1));
    if emit_q8 {
        a.mov(R_T2, Src::Imm(1), Ctrl::stall(6));
        a.imad_wide(R_P3, R_BASE, Src::Reg(R_T2), Src::Cbuf(0, p_yq), false, Ctrl::stall(1));
        a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_H, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_TID, Ctrl::stall(6));
        a.imad(R_T2, R_ROW, Src::Reg(R_T2), Src::Reg(R_T3), false, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(8), Ctrl::stall(6));
        a.imad_wide(R_P4, R_T2, Src::Reg(R_T3), Src::Cbuf(0, p_yds), false, Ctrl::stall(1));
        a.lop3(R_T2, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(4, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6));
    } else {
        a.nop(Ctrl::stall(6));
    }

    // Pass 2: Normalize in registers -> STG.E.128 p_y (+ optional sub-warp Q8_1).
    for c in 0..6usize {
        let rx = R_X + (c as u8) * 4;
        let off_e = (c as u32) * 1024;
        let off_b = (c as i32) * 4096;
        if c == 0 {
            a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        } else {
            a.iadd3(R_T2, R_T0, Src::Imm(off_e), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Lt, false, R_T2, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        }
        a.guarded(Pred::p(1), |a| {
            a.ldg_e_const(MemSize::B128, R_W, R_P1, off_b, Ctrl::stall(5).with_wr(0));
            for k in 0..4u8 {
                a.fmul(rx + k, rx + k, Src::Reg(R_RSTD), Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                let w = if k == 0 { 1 << 0 } else { 0 };
                a.fmul(rx + k, rx + k, Src::Reg(R_W + k), Ctrl::stall(if k == 3 { 6 } else { 1 }).with_wait(w));
            }
            a.stg_e(MemSize::B128, R_P2, rx, off_b, Ctrl::stall(1));
        });
        if emit_q8 {
            a.mov(R_T1, Src::Reg(RZ), Ctrl::stall(1));
            a.mov(R_T2, Src::Reg(RZ), Ctrl::stall(1));
            a.guarded(Pred::p(1), |a| {
                for k in 0..4u8 {
                    a.lop3(R_A + k, rx + k, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.fmnmx(R_T1, R_A, Src::Reg(R_A + 1), true, Ctrl::stall(1));
                a.fmnmx(R_T3, R_A + 2, Src::Reg(R_A + 3), true, Ctrl::stall(1));
                a.fadd(R_T2, rx, Src::Reg(rx + 1), Ctrl::stall(1));
                a.fadd(R_T4, rx + 2, Src::Reg(rx + 3), Ctrl::stall(6));
                a.fmnmx(R_T1, R_T1, Src::Reg(R_T3), true, Ctrl::stall(1));
                a.fadd(R_T2, R_T2, Src::Reg(R_T4), Ctrl::stall(6));
            });
            for delta in [4u8, 2, 1] {
                a.shfl_bfly(R_T3, R_T1, delta, Ctrl::stall(1).with_wr(0));
                a.shfl_bfly(R_T4, R_T2, delta, Ctrl::stall(5).with_wr(0));
                a.fmnmx(R_T1, R_T1, Src::Reg(R_T3), true, Ctrl::stall(1).with_wait(1 << 0));
                a.fadd(R_T2, R_T2, Src::Reg(R_T4), Ctrl::stall(6));
            }
            a.guarded(Pred::p(1), |a| {
                a.fmul(R_B, R_T1, Src::Imm((1.0f32 / 127.0f32).to_bits()), Ctrl::stall(1));
                a.fmul(R_B + 1, R_T2, Src::Imm((-0.25f32).to_bits()), Ctrl::stall(1));
                a.fsetp(3, FloatCmp::OrdGt, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.mufu_rcp(R_T3, R_T1, Ctrl::stall(5).with_wr(1));
                a.mov(R_T2, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1));
                a.fadd_mod(R_T4, R_T1, true, false, Src::Reg(RZ), Ctrl::stall(6));
                a.ffma(R_T2, R_T4, Src::Reg(R_T3), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
                a.fmul(R_T3, R_T3, Src::Reg(R_T2), Ctrl::stall(6));
                a.fmul(R_T3, R_T3, Src::Imm(127.0f32.to_bits()), Ctrl::stall(6));
                a.fsel(R_T3, R_T3, Src::Reg(RZ), Pred::p(3), Ctrl::stall(6));
                for k in 0..4u8 {
                    a.fmul(R_A + k, rx + k, Src::Reg(R_T3), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fmnmx(R_A + k, R_A + k, Src::Imm((-127.0f32).to_bits()), true, Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fmnmx(R_A + k, R_A + k, Src::Imm(127.0f32.to_bits()), false, Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(R_A + k, R_A + k, Src::Reg(R_MAGIC), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.prmt(R_T1, R_A, Src::Imm(0x0040), R_A + 1, Ctrl::stall(1));
                a.prmt(R_T2, R_A + 2, Src::Imm(0x0040), R_A + 3, Ctrl::stall(6));
                a.prmt(R_T1, R_T1, Src::Imm(0x5410), R_T2, Ctrl::stall(6));
                a.stg_e(MemSize::B32, R_P3, R_T1, (c as i32) * 1024, Ctrl::stall(5).with_rd(4));
            });
            if c == 0 {
                a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::p(4), PredOp::And, Ctrl::stall(13));
            } else {
                a.iadd3(R_T3, R_T0, Src::Imm(off_e), Src::Reg(RZ), None, Ctrl::stall(6));
                a.isetp(3, IntCmp::Lt, false, R_T3, Src::Reg(R_H), Pred::p(4), PredOp::And, Ctrl::stall(13));
            }
            a.guarded(Pred::p(3), |a| {
                a.stg_e(MemSize::B64, R_P4, R_B, (c as i32) * 256, Ctrl::stall(5).with_rd(5));
            });
            a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match (is_ar4, emit_q8) {
        (false, false) => "ds4_fused_add_rmsnorm_sm70",
        (false, true) => "ds4_fused_add_rmsnorm_q8_sm70",
        (true, false) => "ds4_fused_ar4_add_rmsnorm_sm70",
        (true, true) => "ds4_fused_ar4_add_rmsnorm_q8_sm70",
    };
    GeneratedKernel {
        name: name.to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// `TP=1` single-pass fused Residual Add + RMSNorm (`+ optional Q8_1`).
pub fn emit_ds4_fused_add_rmsnorm_sm70(emit_q8: bool) -> GeneratedKernel {
    emit_ds4_add_or_ar4_rmsnorm_inner(false, emit_q8)
}

/// 4-GPU Zero-Host BAR1 canonical pairwise AllReduce + Residual Add + RMSNorm (`+ optional Q8_1`).
pub fn emit_ds4_fused_ar4_add_rmsnorm_sm70(emit_q8: bool) -> GeneratedKernel {
    emit_ds4_add_or_ar4_rmsnorm_inner(true, emit_q8)
}

// ============================================================================
// 3. DS4 Hyper-Connections (`HC_MULT = 4`, `D = 5120`) Single-Pass Fused Kernels
// ============================================================================

/// Fused DeepSeek-V4.1-Flash `(AR4 +) hc_post + hc_pre + RMSNorm(BF16 w -> FP16)` (`D = 5120`).
///
/// Collapses `gpu_ar_f32_reduce4` / `p2p_bf16_reduce4` + `hc_post[_bf16]` + `hc_pre_rms_f16_fast`
/// into **ONE** single-pass register kernel (`3 -> 1` launches on `ar_mode = 4`, `2 -> 1` on `ar_mode = 0`).
///
/// Params:
/// - `ar_mode = 0` (76 B): `[p_sub(0), p_res(8), p_post(16), p_comb(24), p_pre(32), p_out(40), p_w(48), p_y(56), D(64), inv_D(68), eps(72)]`
/// - `ar_mode = 4` (100 B): `[p_s0(0), p_s1(8), p_s2(16), p_s3(24), p_res(32), p_post(40), p_comb(48), p_pre(56), p_out(64), p_w(72), p_y(80), D(88), inv_D(92), eps(96)]`
///
/// Launch: `grid = (M, 1, 1)`, `block = (256, 1, 1)`, `smem = 32 B`, `barriers = 1`, `regs = 96`.
pub fn emit_ds4_fused_hc_post_pre_rms_f16_sm70(ar_mode: u8, sub_is_bf16: bool) -> GeneratedKernel {
    assert!(matches!(ar_mode, 0 | 4), "ar_mode must be 0 or 4");
    let is_ar4 = ar_mode == 4;
    let (p_s0, p_s1, p_s2, p_s3, p_res, p_post, p_comb, p_pre, p_out, p_w, p_y, p_d, p_inv_d, p_eps) =
        if is_ar4 {
            (
                P0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0 + 48, P0 + 56, P0 + 64,
                P0 + 72, P0 + 80, P0 + 88, P0 + 92, P0 + 96,
            )
        } else {
            (
                P0, 0, 0, 0, P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40,
                P0 + 48, P0 + 56, P0 + 64, P0 + 68, P0 + 72,
            )
        };

    let mut a = Sm70Asm::new();

    // Register map (max GPR = R92 <= 93 under regs=96!)
    const R_ACC: u8 = 0;    // 0..19: 5 float4 chunks of collapsed `hc_pre` kept in registers
    const R_POST: u8 = 20;  // 20..23: LDG.E.128 post[m, 0..4]
    const R_PRE: u8 = 24;   // 24..27: LDG.E.128 pre[m, 0..4]
    const R_C0: u8 = 28;    // 28..31: comb[m, 0, 0..4]
    const R_C1: u8 = 32;    // 32..35: comb[m, 1, 0..4]
    const R_C2: u8 = 36;    // 36..39: comb[m, 2, 0..4]
    const R_C3: u8 = 40;    // 40..43: comb[m, 3, 0..4]
    const R_RES: u8 = 44;   // 44..59: 4x B128 Res[0..4] (Pass 1) / BF16 W + packed F16 out (Pass 2)
    const R_SUB: u8 = 60;   // 60..63: sub[0..4] FP32 (Pass 1) / unpacked W FP32 (Pass 2)
    const R_A: u8 = 64;     // 64..67: AR temp / Out[0,2] STG.128 (Pass 1) / F2F temp (Pass 2)
    const R_B: u8 = 68;     // 68..71: AR temp / Out[1,3] STG.128 (Pass 1)
    const R_PS0: u8 = 72;   // 72..73: p_s0 (Pass 1) / p_w (Pass 2)
    const R_PS1: u8 = 74;   // 74..75: p_s1 (Pass 1) / p_y (Pass 2)
    const R_PS2: u8 = 76;   // 76..77: p_s2
    const R_PS3: u8 = 78;   // 78..79: p_s3
    const R_PR0: u8 = 80;   // 80..81: Res[m, 0, tid*4]
    const R_PO0: u8 = 82;   // 82..83: Out[m, 0, tid*4]
    const R_TID: u8 = 84;
    const R_ROW: u8 = 85;
    const R_D: u8 = 86;
    const R_SUMSQ: u8 = 87;
    const R_RSTD: u8 = 88;
    const R_T0: u8 = 89;
    const R_T1: u8 = 90;
    const R_T2: u8 = 91;
    const R_T3: u8 = 92;    // max GPR = R92 <= 93 (regs=96!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_D, Src::Cbuf(0, p_d), Ctrl::stall(1)); // 5120
    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // Load post[m, 0..4], pre[m, 0..4], comb[m, 0..4, 0..4] (all constant per row!)
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_PS0, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, p_post), false, Ctrl::stall(1));
    a.imad_wide(R_PS1, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, p_pre), false, Ctrl::stall(1));
    a.imad_wide(R_PS2, R_ROW, Src::Reg(R_T1), Src::Cbuf(0, p_comb), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_POST, R_PS0, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_PRE, R_PS1, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_C0, R_PS2, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_C1, R_PS2, 16, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_C2, R_PS2, 32, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_C3, R_PS2, 48, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Base element indices
    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // tid * 4
    a.imad(R_T1, R_ROW, Src::Reg(R_D), Src::Reg(R_T0), false, Ctrl::stall(6)); // row * D + tid * 4
    a.mov(R_T2, Src::Imm(if sub_is_bf16 { 2 } else { 4 }), Ctrl::stall(6));
    a.imad_wide(R_PS0, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_s0), false, Ctrl::stall(1));
    if is_ar4 {
        a.imad_wide(R_PS1, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_s1), false, Ctrl::stall(1));
        a.imad_wide(R_PS2, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_s2), false, Ctrl::stall(1));
        a.imad_wide(R_PS3, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_s3), false, Ctrl::stall(1));
    }
    a.shf_l(R_T3, R_ROW, Src::Imm(2), RZ, Ctrl::stall(6)); // row * 4
    a.imad(R_T3, R_T3, Src::Reg(R_D), Src::Reg(R_T0), false, Ctrl::stall(6)); // row * 4 * D + tid * 4
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PR0, R_T3, Src::Reg(R_T2), Src::Cbuf(0, p_res), false, Ctrl::stall(1));
    a.imad_wide(R_PO0, R_T3, Src::Reg(R_T2), Src::Cbuf(0, p_out), false, Ctrl::stall(6));

    // Wait for post/pre/comb constants before Pass 1 math.
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Pass 1: 5 unrolled float4 chunks covering D = 5120 exactly (256 * 4 * 5 = 5120).
    let stream_stride_b = 5120i32 * 4; // 20480 B per HC stream
    for c in 0..5usize {
        let off_sub = (c as i32) * (if sub_is_bf16 { 2048 } else { 4096 });
        let off_f32 = (c as i32) * 4096;
        let acc_c = R_ACC + (c as u8) * 4;

        // 1a. Load `sub` (or canonical pairwise AR4 `(s0+s1)+(s2+s3)`) into `R_SUB[0..3]` FP32.
        if !is_ar4 {
            if sub_is_bf16 {
                a.ldg_e(MemSize::B64, R_B, R_PS0, off_sub, Ctrl::stall(5).with_wr(1));
                a.nop(Ctrl::stall(1).with_wait(1 << 1));
                a.shf_l(R_SUB, R_B, Src::Imm(16), RZ, Ctrl::stall(1));
                a.lop3(R_SUB + 1, R_B, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
                a.shf_l(R_SUB + 2, R_B + 1, Src::Imm(16), RZ, Ctrl::stall(1));
                a.lop3(R_SUB + 3, R_B + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(6));
            } else {
                a.ldg_e(MemSize::B128, R_SUB, R_PS0, off_sub, Ctrl::stall(5).with_wr(1));
                a.nop(Ctrl::stall(1).with_wait(1 << 1));
            }
        } else if sub_is_bf16 {
            // Canonical pairwise `(s0 + s1) + (s2 + s3)` in FP32 from 4 BF16 B64 peer partials!
            a.ldg_e(MemSize::B64, R_SUB, R_PS0, off_sub, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B64, R_A, R_PS1, off_sub, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B64, R_B, R_PS3, off_sub, Ctrl::stall(5).with_wr(2));
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            // Unpack s0 -> R_RES[0..3], s1 -> R_RES[4..7]
            a.shf_l(R_RES, R_SUB, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 1, R_SUB, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_RES + 2, R_SUB + 1, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 3, R_SUB + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_RES + 4, R_A, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 5, R_A, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_RES + 6, R_A + 1, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 7, R_A + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(6));
            for j in 0..4u8 {
                a.fadd(R_RES + j, R_RES + j, Src::Reg(R_RES + 4 + j), Ctrl::stall(1));
            }
            // Reuse R_A safely for s2 now that s1 is unpacked into R_RES[4..7].
            a.ldg_e(MemSize::B64, R_A, R_PS2, off_sub, Ctrl::stall(5).with_wr(3));
            a.nop(Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
            // Unpack s2 -> R_RES[4..7], s3 -> R_RES[8..11]
            a.shf_l(R_RES + 4, R_A, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 5, R_A, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_RES + 6, R_A + 1, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 7, R_A + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_RES + 8, R_B, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 9, R_B, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
            a.shf_l(R_RES + 10, R_B + 1, Src::Imm(16), RZ, Ctrl::stall(1));
            a.lop3(R_RES + 11, R_B + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(6));
            for j in 0..4u8 {
                a.fadd(R_RES + 4 + j, R_RES + 4 + j, Src::Reg(R_RES + 8 + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
            for j in 0..4u8 {
                a.fadd(R_SUB + j, R_RES + j, Src::Reg(R_RES + 4 + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
        } else {
            // Canonical pairwise `(s0 + s1) + (s2 + s3)` in FP32 from 4 FP32 B128 peer partials!
            a.ldg_e(MemSize::B128, R_SUB, R_PS0, off_sub, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B128, R_A, R_PS1, off_sub, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B128, R_B, R_PS3, off_sub, Ctrl::stall(5).with_wr(2));
            for j in 0..4u8 {
                let w = if j == 0 { 1 << 1 } else { 0 };
                a.fadd(R_SUB + j, R_SUB + j, Src::Reg(R_A + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
            }
            // Reuse R_A safely for s2 after `fadd` above consumed s1.
            a.ldg_e(MemSize::B128, R_A, R_PS2, off_sub, Ctrl::stall(5).with_wr(3));
            for j in 0..4u8 {
                let w = if j == 0 { (1 << 2) | (1 << 3) } else { 0 };
                a.fadd(R_A + j, R_A + j, Src::Reg(R_B + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
            }
            for j in 0..4u8 {
                a.fadd(R_SUB + j, R_SUB + j, Src::Reg(R_A + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
            }
        }

        // 1b. Load all 4 HC residual streams `Res[m, 0..4, chunk c]` into `R_RES[0..15]`.
        for k in 0..4usize {
            let st = if k == 3 { 5 } else { 1 };
            a.ldg_e(MemSize::B128, R_RES + (k as u8) * 4, R_PR0, off_f32 + (k as i32) * stream_stride_b, Ctrl::stall(st).with_wr(1));
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 1));

        // 1c. Compute `Out[m, k, chunk c] = post[k]*sub + sum_r comb[r,k]*Res[r]`, store `STG.E.128`,
        //     and accumulate `acc[chunk c] += pre[k] * Out[m, k, chunk c]` in registers!
        for k in 0..4usize {
            let out_r = if (k & 1) == 0 { R_A } else { R_B };
            let stg_bar = if (k & 1) == 0 { 4 } else { 5 };
            if k >= 2 {
                a.nop(Ctrl::stall(1).with_wait(1 << stg_bar));
            }
            for j in 0..4u8 {
                a.fmul(out_r + j, R_SUB + j, Src::Reg(R_POST + (k as u8)), Ctrl::stall(1));
            }
            for r in 0..4usize {
                let c_reg = match r {
                    0 => R_C0 + (k as u8),
                    1 => R_C1 + (k as u8),
                    2 => R_C2 + (k as u8),
                    _ => R_C3 + (k as u8),
                };
                for j in 0..4u8 {
                    let st = if r == 3 && j == 3 { 6 } else { 1 };
                    a.ffma(out_r + j, R_RES + (r as u8) * 4 + j, Src::Reg(c_reg), Src::Reg(out_r + j), Ctrl::stall(st));
                }
            }
            a.stg_e(MemSize::B128, R_PO0, out_r, off_f32 + (k as i32) * stream_stride_b, Ctrl::stall(1).with_rd(stg_bar));
            if k == 0 {
                for j in 0..4u8 {
                    a.fmul(acc_c + j, out_r + j, Src::Reg(R_PRE), Ctrl::stall(if j == 3 { 6 } else { 1 }));
                }
            } else {
                for j in 0..4u8 {
                    a.ffma(acc_c + j, out_r + j, Src::Reg(R_PRE + (k as u8)), Src::Reg(acc_c + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
                }
            }
        }
        a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
        for j in 0..4u8 {
            a.ffma(R_SUMSQ, acc_c + j, Src::Reg(acc_c + j), Src::Reg(R_SUMSQ), Ctrl::stall(6));
        }
    }

    emit_smem_rmsnorm_rstd(
        &mut a, R_TID, R_SUMSQ, R_RSTD, R_RES, R_RES + 4, R_T0, R_T1, R_T2, R_T3, p_inv_d, p_eps,
    );

    // Pass 2: ZERO SMEM reads — fire all 5 BF16 weight B64 loads at once, normalize -> STG.E.64 FP16.
    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_T1, R_ROW, Src::Reg(R_D), Src::Reg(R_T0), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PS0, R_T0, Src::Reg(R_T2), Src::Cbuf(0, p_w), false, Ctrl::stall(1));
    a.imad_wide(R_PS1, R_T1, Src::Reg(R_T2), Src::Cbuf(0, p_y), false, Ctrl::stall(6));

    for s in 0u8..5u8 {
        a.ldg_e_const(MemSize::B64, R_RES + s * 2, R_PS0, (s as i32) * 2048, Ctrl::stall(if s == 4 { 5 } else { 1 }).with_wr(1));
    }
    for s in 0u8..5u8 {
        let xd = R_ACC + s * 4;
        let wpair = R_RES + s * 2;
        let out_p = if (s & 1) == 0 { R_RES + 10 } else { R_RES + 12 }; // 54..55 / 56..57 (even-aligned)
        let wait_prev_stg = if s >= 2 { 1u8 << 3 } else { 0 };
        let wait_w = if s == 0 { 1u8 << 1 } else { 0 };

        a.shf_l(R_SUB, wpair, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(wait_w));
        a.lop3(R_SUB + 1, wpair, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
        a.shf_l(R_SUB + 2, wpair + 1, Src::Imm(16), RZ, Ctrl::stall(1));
        a.lop3(R_SUB + 3, wpair + 1, Src::Imm(0xFFFF_0000u32), RZ, 0xC0, Ctrl::stall(1));
        for j in 0..4u8 {
            a.fmul(xd + j, xd + j, Src::Reg(R_RSTD), Ctrl::stall(if j == 3 { 4 } else { 1 }));
        }
        for j in 0..4u8 {
            a.fmul(xd + j, xd + j, Src::Reg(R_SUB + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
        }
        for j in 0..4u8 {
            a.f2f_f16_f32(R_A + j, Src::Reg(xd + j), Ctrl::stall(if j == 3 { 5 } else { 1 }).with_wr(2));
        }
        a.prmt(out_p, R_A, Src::Imm(0x5410), R_A + 1, Ctrl::stall(1).with_wait((1 << 2) | wait_prev_stg));
        a.prmt(out_p + 1, R_A + 2, Src::Imm(0x5410), R_A + 3, Ctrl::stall(6));
        a.stg_e(MemSize::B64, R_PS1, out_p, (s as i32) * 2048, Ctrl::stall(if s == 4 { 5 } else { 1 }).with_rd(3));
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match (ar_mode, sub_is_bf16) {
        (0, false) => "ds4_fused_hc_post_f32_pre_rms_f16_sm70",
        (0, true) => "ds4_fused_hc_post_bf16_pre_rms_f16_sm70",
        (4, false) => "ds4_fused_ar4_f32_hc_post_pre_rms_f16_sm70",
        (4, true) => "ds4_fused_ar4_bf16_hc_post_pre_rms_f16_sm70",
        _ => unreachable!(),
    };
    GeneratedKernel {
        name: name.to_string(),
        code: a.finish(),
        regs: 96,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Collect all 9 emitted `ds4_turbo_sm70` Volta kernels for static SASS auditing.
pub fn all_sm70_ds4_turbo_kernels() -> Vec<GeneratedKernel> {
    vec![
        emit_ds4_fused_rmsnorm_f32_sm70(),
        emit_ds4_fused_add_rmsnorm_sm70(false),
        emit_ds4_fused_add_rmsnorm_sm70(true),
        emit_ds4_fused_ar4_add_rmsnorm_sm70(false),
        emit_ds4_fused_ar4_add_rmsnorm_sm70(true),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(0, false),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(0, true),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(4, false),
        emit_ds4_fused_hc_post_pre_rms_f16_sm70(4, true),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_9_ds4_turbo_sm70_kernels_pass_static_audit() {
        let ks = all_sm70_ds4_turbo_kernels();
        assert_eq!(ks.len(), 9);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(
                rep.ok(),
                "audit failed for {}: {:?}",
                k.name,
                rep.violations
            );
            assert!(rep.reg_headroom >= 0, "{} negative headroom", k.name);
        }
    }
}
