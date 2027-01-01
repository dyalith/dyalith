//! Volta `sm_70` **Task 2B Fused Qwen3.5 Kernels** (Zero CUDA, Zero External Crates).
//!
//! 1. `emit_turbo_fused_add_rmsnorm_sm70(mode: u8, emit_q8: bool)` (`10` kernels):
//!    - Single-pass in-register `LDG.E.128` / `STG.E.128` (`block=256`, `grid=(rows,1,1)`, `H <= 6144`).
//!    - `mode = 0`: Standalone RMSNorm + optional copy `p_x_in -> p_x_out` (eliminates Layer-0 embedding DMA!).
//!    - `mode = 1`: `TP=1` Fused `Residual Add + RMSNorm` (`x = x + delta`, store `x`, write `y`).
//!    - `mode = 2|3|4`: `TP=2/3/4` Fused `GPU-AR Canonical Pairwise Reduce + Residual Add + RMSNorm`!
//!    - `emit_q8 = true`: ALSO quantizes `y` straight out of registers via 3-step sub-warp butterfly
//!      (`8` threads × `4` f32 = `32` elements/group -> coalesced `STG.E.32` `y_q` + `STG.E.64` `(d, -0.25*sum)`)
//!      with **ZERO extra kernel launches**!
//!    - Supports `rows = M` (`grid = (M, 1, 1)`) out of the box for BOTH decode and batched prefill!
//!
//! 2. `emit_rmsnorm_gated_d128_q8_sm70()` (`1` kernel):
//!    - Fuses `out[h, d] = RMSNorm(in[h, d], w[d], eps) * SiLU(z[h, d])` WITH register-direct
//!      `Q8_1` output (`out_q` + `out_ds`), eliminating 48 `quantize_q8_1` launches on 27B / 24 on 9B!
//!
//! 3. `emit_fused_gqa_norm_rope_kv_sm70()` (`1` kernel):
//!    - Fuses `Q-norm+RoPE` + `K-norm+RoPE` + `KV-append(K, V)` into ONE single launch
//!      (`grid = (nh_loc + nkv_loc, 1, 1)`, `block = (256, 1, 1)`), eliminating 2 launches & 2 WFIs
//!      per Full-GQA layer!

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

/// Full-precision FP32 `dst = 1 / (1 + exp(-x))` (may alias `dst == x`).
fn emit_sigmoid_f32(a: &mut Sm70Asm, dst: u8, x: u8, t0: u8, t1: u8, wr_bar: u8) {
    a.fmul(t0, x, Src::Imm((-std::f32::consts::LOG2_E).to_bits()), Ctrl::stall(6));
    a.mufu_ex2(t0, t0, Ctrl::stall(5).with_wr(wr_bar));
    a.mov(t1, Src::Imm(1.0f32.to_bits()), Ctrl::stall(6));
    a.fadd(t0, t0, Src::Reg(t1), Ctrl::stall(6).with_wait(1 << wr_bar));
    a.mufu_rcp(dst, t0, Ctrl::stall(5).with_wr(wr_bar));
    a.nop(Ctrl::stall(1).with_wait(1 << wr_bar));
}

// ============================================================================
// 1. Single-Burst `block=1024` Fused `Add / GPU-AR + RMSNorm (+ Q8_1)` (`H <= 8192`)
// ============================================================================

/// Single-burst in-register `LDG.E.128`/`STG.E.128` fused `Add / GPU-AR + RMSNorm (+ Q8_1)`:
/// - `block = (1024, 1, 1)` (32 warps × 4 floats = `4096` floats/chunk!):
///   - `H <= 4096` (`Qwen3.5-9B`): **1 SINGLE chunk** — `x`, `s0..s3`, and `w` ALL issued in ONE
///     parallel PCIe/HBM2 burst (`1` RTT instead of `10`!) and Chunk 1 is skipped by uniform branch!
///   - `4096 < H <= 8192` (`Qwen3.8-27B` `H=5120`): **2 chunks**, `x0,x1,w0,w1` prefetched up front!
/// - `mode = 0`: `[p_x_in(0), p_w(8), p_x_out(16), p_y(24), (p_yq(32), p_yds(40)), H(32|48), eps(36|52)]`
/// - `mode = 1`: `[p_x(0), p_delta(8), p_w(16), p_y(24), (p_yq(32), p_yds(40)), H(32|48), eps(36|52)]`
/// - `mode = 2`: `[p_x(0), p_s0(8), p_s1(16), p_w(24), p_y(32), (p_yq(40), p_yds(48)), H(40|56), eps(44|60)]`
/// - `mode = 3`: `[p_x(0), p_s0(8), p_s1(16), p_s2(24), p_w(32), p_y(40), (p_yq(48), p_yds(56)), H(48|64), eps(52|68)]`
/// - `mode = 4`: `[p_x(0), p_s0(8), p_s1(16), p_s2(24), p_s3(32), p_w(40), p_y(48), (p_yq(56), p_yds(64)), H(56|72), eps(60|76)]`
///
/// Launch: `grid = (rows, 1, 1)`, `block = (1024, 1, 1)`, `smem = 128 B`, `barriers = 1`, `regs = 56`.
/// Requires `H <= 8192` and `H % 4 == 0` (and `H % 32 == 0` when `emit_q8 == true`).
pub fn emit_turbo_fused_add_rmsnorm_sm70(mode: u8, emit_q8: bool) -> GeneratedKernel {
    assert!(mode <= 4, "mode must be 0..=4");
    let mut a = Sm70Asm::new();

    // Parameter offsets (100% ABI-compatible!)
    let p_x0 = P0;
    let (p_s0, p_s1, p_s2, p_s3, p_w, p_x_out, p_y, p_yq, p_yds, p_h, p_eps) = match mode {
        0 => {
            let base = P0 + 32;
            (0, 0, 0, 0, P0 + 8, P0 + 16, P0 + 24, base, base + 8, if emit_q8 { base + 16 } else { base }, if emit_q8 { base + 20 } else { base + 4 })
        }
        1 => {
            let base = P0 + 32;
            (P0 + 8, 0, 0, 0, P0 + 16, P0, P0 + 24, base, base + 8, if emit_q8 { base + 16 } else { base }, if emit_q8 { base + 20 } else { base + 4 })
        }
        2 => {
            let base = P0 + 40;
            (P0 + 8, P0 + 16, 0, 0, P0 + 24, P0, P0 + 32, base, base + 8, if emit_q8 { base + 16 } else { base }, if emit_q8 { base + 20 } else { base + 4 })
        }
        3 => {
            let base = P0 + 48;
            (P0 + 8, P0 + 16, P0 + 24, 0, P0 + 32, P0, P0 + 40, base, base + 8, if emit_q8 { base + 16 } else { base }, if emit_q8 { base + 20 } else { base + 4 })
        }
        4 => {
            let base = P0 + 56;
            (P0 + 8, P0 + 16, P0 + 24, P0 + 32, P0 + 40, P0, P0 + 48, base, base + 8, if emit_q8 { base + 16 } else { base }, if emit_q8 { base + 20 } else { base + 4 })
        }
        _ => unreachable!(),
    };

    // Register map (max GPR = R53 <= 53 under regs=56, block=1024 -> 57,344 <= 65,536 regs/SM!)
    const R_X0: u8 = 0;      // 0..3: chunk 0 x (0..4096)
    const R_X1: u8 = 4;      // 4..7: chunk 1 x (4096..8192)
    const R_W0: u8 = 8;      // 8..11: chunk 0 w (prefetched in Pass 1!)
    const R_W1: u8 = 12;     // 12..15: chunk 1 w (prefetched in Pass 1!)
    const R_S0: u8 = 16;     // 16..19: peer s0 / SMEM red / Pass-2 Q8 temp
    const R_S1: u8 = 20;     // 20..23: peer s1 / SMEM red / Pass-2 Q8 (d, -0.25*sum) c=0
    const R_S2: u8 = 24;     // 24..27: peer s2 / SMEM red / Pass-2 Q8 (d, -0.25*sum) c=1
    const R_S3: u8 = 28;     // 28..31: peer s3 / SMEM red / Pass-2 Q8 packed i8
    const R_PX: u8 = 32;     // 32..33: p_x / p_x_in
    const R_P0: u8 = 34;     // 34..35: p_x_out (m0) or p_s0 (m1..4) -> p_y in Pass 2
    const R_P1: u8 = 36;     // 36..37: p_s1 -> p_yq in Pass 2
    const R_P2: u8 = 38;     // 38..39: p_s2 -> p_yds in Pass 2
    const R_P3: u8 = 40;     // 40..41: p_s3 (m4) / p_w temp!
    const R_TID: u8 = 42;
    const R_ROW: u8 = 43;
    const R_H: u8 = 44;
    const R_BASE: u8 = 45;   // row * H + tid * 4
    const R_SS: u8 = 46;
    const R_RSTD: u8 = 47;
    const R_T0: u8 = 48;     // tid * 4 (preserved throughout kernel!)
    const R_T1: u8 = 49;
    const R_T2: u8 = 50;
    const R_T3: u8 = 51;
    const R_T4: u8 = 52;
    const R_MAGIC: u8 = 53;  // 12582912.0f (max GPR = R53 <= 53 under regs=56!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_H, Src::Cbuf(0, p_h), Ctrl::stall(1));
    a.mov(R_SS, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MAGIC, Src::Imm(I2F_MAGIC_BITS), Ctrl::stall(6).with_wait(0b11));

    // R_T0 = tid * 4, R_BASE = row * H + tid * 4
    a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad(R_BASE, R_ROW, Src::Reg(R_H), Src::Reg(R_T0), false, Ctrl::stall(6));

    // Predicates:
    //   P1 = (tid * 4 < H)           (chunk 0 active)
    //   P5 = (H > 4096)              (CTA-uniform: has chunk 1?)
    //   P6 = (tid * 4 + 4096 < H)    (chunk 1 active)
    a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, false, R_H, Src::Imm(4096), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T2, R_T0, Src::Imm(4096), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(6, IntCmp::Lt, false, R_T2, Src::Reg(R_H), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    // Prefetch `w0` (and `w1` if active) RIGHT NOW using `R_P3` (free before `p_s3`!)
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P3, R_T0, Src::Reg(R_T1), Src::Cbuf(0, p_w), false, Ctrl::stall(6));
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_P3, 0, Ctrl::stall(1).with_wr(3).with_rd(4));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B128, R_W1, R_P3, 16384, Ctrl::stall(1).with_wr(3).with_rd(4));
    });

    // Compute Pass-1 data pointers (`p_x`, `p_x_out`/`p_s0..p_s3`)
    a.imad_wide(R_PX, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_x0), false, Ctrl::stall(1));
    if mode == 0 {
        a.imad_wide(R_P0, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_x_out), false, Ctrl::stall(1));
        a.mov(R_T2, Src::Cbuf(0, p_x_out), Ctrl::stall(1));
        a.mov(R_T3, Src::Cbuf(0, p_x_out + 4), Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
        a.isetp(2, IntCmp::Ne, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6)); // P2 = write_x_out
    } else {
        a.imad_wide(R_P0, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s0), false, Ctrl::stall(1));
        if mode >= 2 {
            a.imad_wide(R_P1, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s1), false, Ctrl::stall(1));
        }
        if mode >= 3 {
            a.imad_wide(R_P2, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s2), false, Ctrl::stall(1));
        }
        if mode == 4 {
            // Wait RD bar 4 from `w` loads before overwriting R_P3 with p_s3!
            a.imad_wide(R_P3, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_s3), false, Ctrl::stall(1).with_wait(1 << 4));
        }
        a.nop(Ctrl::stall(6));
    }

    // Helper for 1 chunk's Pass-1 parallel burst: issues ALL `x` + `s0..s3` in ONE single burst!
    let emit_pass1_chunk = |a: &mut Sm70Asm, pred_idx: u8, rx: u8, off_b: i32| {
        a.guarded(Pred::p(pred_idx), |a| {
            if mode == 0 {
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(5).with_wr(0));
                a.nop(Ctrl::stall(1).with_wait(1 << 0));
            } else if mode == 1 {
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S0, R_P0, off_b, Ctrl::stall(5).with_wr(0));
                for k in 0..4u8 {
                    let w = if k == 0 { 1 << 0 } else { 0 };
                    a.fadd(rx + k, rx + k, Src::Reg(R_S0 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }).with_wait(w));
                }
                a.stg_e(MemSize::B128, R_PX, rx, off_b, Ctrl::stall(1));
            } else if mode == 2 {
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S0, R_P0, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S1, R_P1, off_b, Ctrl::stall(5).with_wr(0));
                for k in 0..4u8 {
                    let w = if k == 0 { 1 << 0 } else { 0 };
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S1 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }).with_wait(w));
                }
                for k in 0..4u8 {
                    a.fadd(rx + k, rx + k, Src::Reg(R_S0 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.stg_e(MemSize::B128, R_PX, rx, off_b, Ctrl::stall(1));
            } else if mode == 3 {
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S0, R_P0, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S1, R_P1, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S2, R_P2, off_b, Ctrl::stall(5).with_wr(0));
                for k in 0..4u8 {
                    let w = if k == 0 { 1 << 0 } else { 0 };
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S1 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }).with_wait(w));
                }
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S2 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(rx + k, rx + k, Src::Reg(R_S0 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.stg_e(MemSize::B128, R_PX, rx, off_b, Ctrl::stall(1));
            } else {
                // mode == 4: ALL 5 B128 loads (`x, s0, s1, s2, s3`) in ONE single parallel PCIe+HBM2 burst!
                // Canonical pairwise tree `(s0 + s1) + (s2 + s3) + x` (0-ULP identical across ranks!).
                a.ldg_e(MemSize::B128, rx, R_PX, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S0, R_P0, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S1, R_P1, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S2, R_P2, off_b, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B128, R_S3, R_P3, off_b, Ctrl::stall(5).with_wr(0));
                for k in 0..4u8 {
                    let w = if k == 0 { 1 << 0 } else { 0 };
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S1 + k), Ctrl::stall(1).with_wait(w));
                }
                for k in 0..4u8 {
                    a.fadd(R_S2 + k, R_S2 + k, Src::Reg(R_S3 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_S2 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(rx + k, rx + k, Src::Reg(R_S0 + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.stg_e(MemSize::B128, R_PX, rx, off_b, Ctrl::stall(1));
            }
            for k in 0..4u8 {
                a.ffma(R_SS, rx + k, Src::Reg(rx + k), Src::Reg(R_SS), Ctrl::stall(6));
            }
        });
        if mode == 0 {
            let cmp_reg = if off_b == 0 { R_T0 } else { R_T2 };
            if off_b != 0 {
                a.iadd3(R_T2, R_T0, Src::Imm(4096), Src::Reg(RZ), None, Ctrl::stall(6));
            }
            a.isetp(3, IntCmp::Lt, false, cmp_reg, Src::Reg(R_H), Pred::p(2), PredOp::And, Ctrl::stall(13));
            a.guarded(Pred::p(3), |a| {
                a.stg_e(MemSize::B128, R_P0, rx, off_b, Ctrl::stall(1));
            });
        }
    };

    // Pass 1 Chunk 0 (0..4096) — ALWAYS runs
    emit_pass1_chunk(&mut a, 1, R_X0, 0);

    // Pass 1 Chunk 1 (4096..8192) — CTA-uniformly SKIPPED when H <= 4096!
    let l_p1_done = a.label();
    a.bra(Pred::not_p(5), l_p1_done, Ctrl::stall(5));
    emit_pass1_chunk(&mut a, 6, R_X1, 16384);
    a.bind(l_p1_done);

    // 32-warp single-barrier SMEM reduction (smem[0..128]) -> R_RSTD = rsqrt(sum(x^2) / H + eps)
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

    // Sum all 32 warp partials via 2 batches of 4 x LDS.128 (ONLY 1 bar_sync total!)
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

    // mean = sum / H + eps -> rsqrt
    a.i2f_u32(R_T1, Src::Reg(R_H), Ctrl::stall(5).with_wr(1));
    a.mufu_rcp(R_T2, R_T1, Ctrl::stall(5).with_wait(1 << 1).with_wr(1));
    a.mov(R_T3, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1));
    a.fadd_mod(R_T4, R_T1, true, false, Src::Reg(RZ), Ctrl::stall(6));
    a.ffma(R_T3, R_T4, Src::Reg(R_T2), Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6)); // 1 / H
    a.mov(R_T3, Src::Cbuf(0, p_eps), Ctrl::stall(6));
    a.ffma(R_T1, R_SS, Src::Reg(R_T2), Src::Reg(R_T3), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T1, R_T2, R_T3, R_T4, 0);

    // Compute Pass-2 pointers (`R_P0 = p_y`, `R_P1 = p_yq`, `R_P2 = p_yds`) — `w0/w1` ALREADY IN REGISTERS!
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P0, R_BASE, Src::Reg(R_T1), Src::Cbuf(0, p_y), false, Ctrl::stall(1));
    if emit_q8 {
        a.mov(R_T2, Src::Imm(1), Ctrl::stall(6));
        a.imad_wide(R_P1, R_BASE, Src::Reg(R_T2), Src::Cbuf(0, p_yq), false, Ctrl::stall(1));
        a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_H, Ctrl::stall(1));     // H / 32
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_TID, Ctrl::stall(6));   // tid >> 3 (0..127)
        a.imad(R_T2, R_ROW, Src::Reg(R_T2), Src::Reg(R_T3), false, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(8), Ctrl::stall(6));
        a.imad_wide(R_P2, R_T2, Src::Reg(R_T3), Src::Cbuf(0, p_yds), false, Ctrl::stall(1));
        a.lop3(R_T2, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
        a.isetp(4, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(6)); // P4 = (tid & 7) == 0
    } else {
        a.nop(Ctrl::stall(6));
    }
    // Wait once for prefetched `w0`/`w1` (issued way back at kernel start -> 0 cycles!)
    a.nop(Ctrl::stall(1).with_wait(1 << 3));

    // Helper for Pass-2 chunk (`0` or `1`) using distinct DS/Q destination regs -> ZERO STG WAR stalls!
    let emit_pass2_chunk = |a: &mut Sm70Asm, pred_idx: u8, rx: u8, rw: u8, rds: u8, rq_out: u8, off_y: i32, off_q: i32, off_ds: i32, off_e: u32| {
        a.guarded(Pred::p(pred_idx), |a| {
            for k in 0..4u8 {
                a.fmul(rx + k, rx + k, Src::Reg(R_RSTD), Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            for k in 0..4u8 {
                a.fmul(rx + k, rx + k, Src::Reg(rw + k), Ctrl::stall(if k == 3 { 6 } else { 1 }));
            }
            a.stg_e(MemSize::B128, R_P0, rx, off_y, Ctrl::stall(1));
        });

        if emit_q8 {
            a.mov(R_T1, Src::Reg(RZ), Ctrl::stall(1)); // amax
            a.mov(R_T2, Src::Reg(RZ), Ctrl::stall(1)); // sum
            a.guarded(Pred::p(pred_idx), |a| {
                for k in 0..4u8 {
                    a.lop3(R_S0 + k, rx + k, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.fmnmx(R_T1, R_S0, Src::Reg(R_S0 + 1), true, Ctrl::stall(1));
                a.fmnmx(R_T3, R_S0 + 2, Src::Reg(R_S0 + 3), true, Ctrl::stall(1));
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
            a.guarded(Pred::p(pred_idx), |a| {
                a.fmul(rds, R_T1, Src::Imm((1.0f32 / 127.0f32).to_bits()), Ctrl::stall(1));
                a.fmul(rds + 1, R_T2, Src::Imm((-0.25f32).to_bits()), Ctrl::stall(1));
                a.fsetp(3, FloatCmp::OrdGt, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
                a.mufu_rcp(R_T3, R_T1, Ctrl::stall(5).with_wr(1));
                a.mov(R_T2, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1));
                a.fadd_mod(R_T4, R_T1, true, false, Src::Reg(RZ), Ctrl::stall(6));
                a.ffma(R_T2, R_T4, Src::Reg(R_T3), Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
                a.fmul(R_T3, R_T3, Src::Reg(R_T2), Ctrl::stall(6));
                a.fmul(R_T3, R_T3, Src::Imm(127.0f32.to_bits()), Ctrl::stall(6));
                a.fsel(R_T3, R_T3, Src::Reg(RZ), Pred::p(3), Ctrl::stall(6));

                for k in 0..4u8 {
                    a.fmul(R_S0 + k, rx + k, Src::Reg(R_T3), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fmnmx(R_S0 + k, R_S0 + k, Src::Imm((-127.0f32).to_bits()), true, Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fmnmx(R_S0 + k, R_S0 + k, Src::Imm(127.0f32.to_bits()), false, Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                for k in 0..4u8 {
                    a.fadd(R_S0 + k, R_S0 + k, Src::Reg(R_MAGIC), Ctrl::stall(if k == 3 { 6 } else { 1 }));
                }
                a.prmt(R_T1, R_S0, Src::Imm(0x0040), R_S0 + 1, Ctrl::stall(1));
                a.prmt(R_T2, R_S0 + 2, Src::Imm(0x0040), R_S0 + 3, Ctrl::stall(6));
                a.prmt(rq_out, R_T1, Src::Imm(0x5410), R_T2, Ctrl::stall(6));
                a.stg_e(MemSize::B32, R_P1, rq_out, off_q, Ctrl::stall(1));
            });
            if off_e == 0 {
                a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_H), Pred::p(4), PredOp::And, Ctrl::stall(13));
            } else {
                a.iadd3(R_T3, R_T0, Src::Imm(off_e), Src::Reg(RZ), None, Ctrl::stall(6));
                a.isetp(3, IntCmp::Lt, false, R_T3, Src::Reg(R_H), Pred::p(4), PredOp::And, Ctrl::stall(13));
            }
            a.guarded(Pred::p(3), |a| {
                a.stg_e(MemSize::B64, R_P2, rds, off_ds, Ctrl::stall(1));
            });
        }
    };

    // Pass 2 Chunk 0 (0..4096): rds = R_S1 (20..21), rq_out = R_S3 (28)
    emit_pass2_chunk(&mut a, 1, R_X0, R_W0, R_S1, R_S3, 0, 0, 0, 0);

    // Pass 2 Chunk 1 (4096..8192) — CTA-uniformly SKIPPED when H <= 4096!
    let l_p2_done = a.label();
    a.bra(Pred::not_p(5), l_p2_done, Ctrl::stall(5));
    // Distinct rds = R_S2 (24..25), rq_out = R_S3 + 1 (29) -> ZERO WAR overlap with Chunk 0!
    emit_pass2_chunk(&mut a, 6, R_X1, R_W1, R_S2, R_S3 + 1, 16384, 4096, 1024, 4096);
    a.bind(l_p2_done);

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match (mode, emit_q8) {
        (0, false) => "qwen35_fused_rmsnorm_m0_sm70",
        (0, true) => "qwen35_fused_rmsnorm_m0_q8_sm70",
        (1, false) => "qwen35_fused_add_rmsnorm_m1_sm70",
        (1, true) => "qwen35_fused_add_rmsnorm_m1_q8_sm70",
        (2, false) => "qwen35_fused_ar2_rmsnorm_sm70",
        (2, true) => "qwen35_fused_ar2_rmsnorm_q8_sm70",
        (3, false) => "qwen35_fused_ar3_rmsnorm_sm70",
        (3, true) => "qwen35_fused_ar3_rmsnorm_q8_sm70",
        (4, false) => "qwen35_fused_ar4_rmsnorm_sm70",
        (4, true) => "qwen35_fused_ar4_rmsnorm_q8_sm70",
        _ => unreachable!(),
    };
    GeneratedKernel {
        name: name.into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 128,
        block_x: 1024,
    }
}

// ============================================================================
// 2. Fused Per-Head Gated RMSNorm (`d = 128`) + Direct `Q8_1` Output!
// ============================================================================

/// Fused per-head gated RMSNorm (`d = 128`) WITH direct register-to-`Q8_1` output:
/// `out[h, d] = RMSNorm(in[h, d], w[d], eps) * SiLU(z[h, d])`, plus `out_q[h, d]: i8` and
/// `out_ds[h*4 + warp]: (d, -0.25*sum)` — **eliminates 100% of `quantize_q8_1` launches before `w_ssm_out`!**
/// Launch: `grid = (h_v_local, 1, 1)`, `block = (128, 1, 1)`, `smem = 32 B`, `regs = 40`, `bar = 1`.
/// Params 52B: `[p_in(0), p_w(8), p_z(16), p_out(24), p_out_q(32), p_out_ds(40), eps(48)]`.
pub fn emit_rmsnorm_gated_d128_q8_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V: u8 = 0;      // 0..3 (LDS.128)
    const R_DS: u8 = 4;     // 4..5 (B64: d, -0.25*sum)
    const R_PIN: u8 = 6;    // 6..7
    const R_PW: u8 = 8;     // 8..9
    const R_PZ: u8 = 10;    // 10..11
    const R_PO: u8 = 12;    // 12..13
    const R_PQ: u8 = 14;    // 14..15
    const R_PDS: u8 = 16;   // 16..17
    const R_TID: u8 = 18;
    const R_H: u8 = 19;
    const R_IDX: u8 = 20;   // h * 128 + d
    const R_X: u8 = 21;
    const R_W: u8 = 22;
    const R_Z: u8 = 23;
    const R_SS: u8 = 24;
    const R_RSTD: u8 = 25;
    const R_AMAX: u8 = 26;
    const R_SUM: u8 = 27;
    const R_INVD: u8 = 28;
    const R_Q: u8 = 29;
    const R_T0: u8 = 30;
    const R_T1: u8 = 31;
    const R_T2: u8 = 32;
    const R_T3: u8 = 33;
    const R_4: u8 = 34;     // max GPR = R34 <= 37 under regs=40!

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_H, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(6).with_wait(0b11));

    a.lea(R_IDX, R_H, Src::Reg(R_TID), 7, None, Ctrl::stall(6)); // h * 128 + d
    a.imad_wide(R_PIN, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PZ, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_IDX, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(6));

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
    a.mov(R_T0, Src::Cbuf(0, P0 + 48), Ctrl::stall(1)); // eps
    a.mov(R_T1, Src::Imm((1.0f32 / 128.0f32).to_bits()), Ctrl::stall(6));
    a.ffma(R_T0, R_SS, Src::Reg(R_T1), Src::Reg(R_T0), Ctrl::stall(6));
    emit_rsqrt_nr_f32(&mut a, R_RSTD, R_T0, R_T1, R_T2, R_T3, 0);

    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    emit_sigmoid_f32(&mut a, R_T0, R_Z, R_T0, R_T1, 0);
    a.fmul(R_Z, R_Z, Src::Reg(R_T0), Ctrl::stall(6));

    a.fmul(R_X, R_X, Src::Reg(R_RSTD), Ctrl::stall(6));
    a.fmul(R_X, R_X, Src::Reg(R_W), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_X, R_X, Src::Reg(R_Z), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PO, R_X, 0, Ctrl::stall(1));

    // Direct register-to-Q8_1 (4 warps × 32 lanes = 4 exact 32-element Q8_1 groups!)
    a.lop3(R_AMAX, R_X, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(1));
    a.mov(R_SUM, Src::Reg(R_X), Ctrl::stall(6));
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_AMAX, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_T1, R_SUM, delta, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_AMAX, R_AMAX, Src::Reg(R_T0), true, Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_SUM, R_SUM, Src::Reg(R_T1), Ctrl::stall(6));
    }
    a.fmul(R_DS, R_AMAX, Src::Imm((1.0f32 / 127.0f32).to_bits()), Ctrl::stall(1));
    a.fmul(R_DS + 1, R_SUM, Src::Imm((-0.25f32).to_bits()), Ctrl::stall(1));
    a.fsetp(1, FloatCmp::OrdGt, R_AMAX, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mufu_rcp(R_INVD, R_AMAX, Ctrl::stall(5).with_wr(1));
    a.mov(R_T0, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1));
    a.fadd_mod(R_T1, R_AMAX, true, false, Src::Reg(RZ), Ctrl::stall(6));
    a.ffma(R_T0, R_T1, Src::Reg(R_INVD), Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_INVD, R_INVD, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmul(R_INVD, R_INVD, Src::Imm(127.0f32.to_bits()), Ctrl::stall(6));
    a.fsel(R_INVD, R_INVD, Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    a.fmul(R_Q, R_X, Src::Reg(R_INVD), Ctrl::stall(6));
    a.fmnmx(R_Q, R_Q, Src::Imm((-127.0f32).to_bits()), true, Ctrl::stall(6));
    a.fmnmx(R_Q, R_Q, Src::Imm(127.0f32.to_bits()), false, Ctrl::stall(6));
    a.mov(R_T0, Src::Imm(I2F_MAGIC_BITS), Ctrl::stall(6));
    a.fadd(R_Q, R_Q, Src::Reg(R_T0), Ctrl::stall(6));

    a.mov(R_T0, Src::Imm(1), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_IDX, Ctrl::stall(6)); // group = idx >> 5
    a.imad_wide(R_PQ, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(1));
    a.imad_wide(R_PDS, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P0 + 40), false, Ctrl::stall(6));
    a.stg_e(MemSize::B8, R_PQ, R_Q, 0, Ctrl::stall(1));
    a.guarded(Pred::p(0), |a| {
        // P0 = ((tid & 31) == 0) still valid from above!
        a.stg_e(MemSize::B64, R_PDS, R_DS, 0, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "qwen35_rmsnorm_gated_d128_q8_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 32,
        block_x: 128,
    }
}

// ============================================================================
// 3. Fused GQA `Q-norm+RoPE + K-norm+RoPE + KV-Append` (`3 launches -> 1 launch`)
// ============================================================================

/// Fused Full-GQA pre-attention kernel (`d = 256`, `rot_dim = 64`):
/// - CTAs `0..nh_loc`: Q-RMSNorm + partial NeoX RoPE on `p_q_raw[h*512 + d]` -> `p_q_out[h*256 + d]`.
/// - CTAs `nh_loc..nh_loc+nkv_loc`: K-RMSNorm + partial NeoX RoPE on `p_k_tmp[kvh*256 + d]` -> `p_k_dst[kvh*256 + d]`
///   AND copies `p_v_tmp[kvh*256 + d]` -> `p_v_dst[kvh*256 + d]`!
/// Launch: `grid = (nh_loc + nkv_loc, 1, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`, `bar = 1`, `regs = 40`.
/// Params 88B:
///   `+0x00: p_q_raw`, `+0x08: p_k_tmp`, `+0x10: p_v_tmp`, `+0x18: p_q_w`, `+0x20: p_k_w`,
///   `+0x28: p_cos`, `+0x30: p_sin`, `+0x38: p_q_out`, `+0x40: p_k_dst`, `+0x48: p_v_dst`,
///   `+0x50: nh_loc (u32)`, `+0x54: eps (f32)`.
pub fn emit_fused_gqa_norm_rope_kv_sm70() -> GeneratedKernel {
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
    const R_H: u8 = 24;
    const R_X: u8 = 25;
    const R_W: u8 = 26;
    const R_V: u8 = 27;
    const R_SS: u8 = 28;
    const R_RSTD: u8 = 29;
    const R_XP: u8 = 30;
    const R_COS: u8 = 31;
    const R_SIN: u8 = 32;
    const R_T0: u8 = 33;
    const R_T1: u8 = 34;
    const R_T2: u8 = 35;
    const R_T3: u8 = 36;
    const R_4: u8 = 37;     // max GPR = R37 <= 37 under regs=40!

    a.shfl_war();
    a.s2r(R_D, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P0 + 80), Ctrl::stall(6).with_wait(0b11)); // nh_loc

    // CTA-uniform branch: P2 = (cta >= nh_loc) -> K+V CTA, else Q CTA!
    a.isetp(2, IntCmp::Ge, false, R_CTA, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_kv = a.label();
    let l_norm = a.label();
    a.bra(Pred::p(2), l_kv, Ctrl::stall(5));

    // Q CTA: h = cta, src = p_q_raw + (h * 512 + d) * 4, w = p_q_w, dst = p_q_out + (h * 256 + d) * 4
    a.mov(R_H, Src::Reg(R_CTA), Ctrl::stall(6));
    a.lea(R_T1, R_H, Src::Reg(R_D), 9, None, Ctrl::stall(6)); // h * 512 + d
    a.lea(R_T2, R_H, Src::Reg(R_D), 8, None, Ctrl::stall(6)); // h * 256 + d
    a.imad_wide(R_PS, R_T1, Src::Reg(R_4), Src::Cbuf(0, P0), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 24), false, Ctrl::stall(1));
    a.imad_wide(R_PD, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 56), false, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_norm, Ctrl::stall(5));

    // KV CTA: kvh = cta - nh_loc, src = p_k_tmp + (kvh * 256 + d) * 4, w = p_k_w, dst = p_k_dst + ...
    // AND copy p_v_tmp -> p_v_dst in parallel!
    a.bind(l_kv);
    a.lop3(R_T1, R_T0, Src::Imm(0xFFFF_FFFF), RZ, 0x3C, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -nh_loc
    a.iadd3(R_H, R_CTA, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6)); // kvh
    a.lea(R_T2, R_H, Src::Reg(R_D), 8, None, Ctrl::stall(6)); // kvh * 256 + d
    a.imad_wide(R_PS, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 8), false, Ctrl::stall(1));
    a.imad_wide(R_PW, R_D, Src::Reg(R_4), Src::Cbuf(0, P0 + 32), false, Ctrl::stall(1));
    a.imad_wide(R_PD, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 64), false, Ctrl::stall(1));
    a.imad_wide(R_PVS, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 16), false, Ctrl::stall(1));
    a.imad_wide(R_PVD, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 72), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_V, R_PVS, 0, Ctrl::stall(5).with_wr(2));
    a.stg_e(MemSize::B32, R_PVD, R_V, 0, Ctrl::stall(1).with_wait(1 << 2));

    // Shared d=256 RMSNorm + partial NeoX RoPE (rot_dim = 64)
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

    a.mov(R_T0, Src::Cbuf(0, P0 + 84), Ctrl::stall(1)); // eps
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
        name: "qwen35_fused_gqa_norm_rope_kv_sm70".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 256,
    }
}

/// Collect ALL 12 Volta `sm_70` Task 2B fused Qwen3.5 kernels for `--audit-sass`.
pub fn all_sm70_qwen35_fused_kernels() -> Vec<GeneratedKernel> {
    let mut ks = Vec::with_capacity(12);
    for mode in 0..=4u8 {
        for q8 in [false, true] {
            ks.push(emit_turbo_fused_add_rmsnorm_sm70(mode, q8));
        }
    }
    ks.push(emit_rmsnorm_gated_d128_q8_sm70());
    ks.push(emit_fused_gqa_norm_rope_kv_sm70());
    ks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_12_qwen35_fused_sm70_kernels_pass_static_audit() {
        let ks = all_sm70_qwen35_fused_kernels();
        assert_eq!(ks.len(), 12);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(rep.ok(), "audit failed for {}: {:?}", k.name, rep.violations);
        }
    }
}
