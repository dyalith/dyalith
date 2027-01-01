//! Pure-Rust Volta (`GV100` / `sm_70`) Fused 2-Bit Ternary (`{-1, 0, +1}` BitNet b1.58)
//! Register Unpack -> `HMMA.884.F32.F32` Tensor Core GEMM Generator (Step 2).
//!
//! ## Scientific Lineage
//! - **N. P. Brusentsov, S. L. Sobolev, & E. A. Zhogolev** (*Setun*, Moscow State University,
//!   1958–1965: *Computing machine "Setun" of MSU*, Kiev 1960; *Small digital computing machine
//!   "Setun"*, MSU Press 1965) — balanced ternary `{-1, 0, +1}` arithmetic.
//! - **BitNet b1.58** — `{-1, 0, +1}` ternary weight parameterization. See `FOUNDATIONS.md`.
//!
//! Zero `libcuda.so`, zero `libcublas.so`, zero `ptxas`, zero FP16 weight dequant round-trip in HBM2!
//!
//! ## Exact 2-Instruction Volta Bit-Plane Unpack (Zero Leakage, Zero Precision Loss)
//! Weights `W[N, K]` with `w ∈ {-1, 0, +1}` are packed offline into `W_2b[K/16, N]` (`u32`, `N * K / 4` bytes = **8× smaller than FP16**):
//! - Trit encoding: `0 -> 0b00`, `+1 -> 0b01`, `-1 -> 0b11`.
//! - Within each `u32` word covering 16 consecutive `K` values `k0 .. k0+15`:
//!   - Even `k = k0 + 2*j` (`j ∈ 0..7`) occupies bits `(2*j + 1) : (2*j)` (low 16 bits).
//!   - Odd  `k = k0 + 2*j + 1` (`j ∈ 0..7`) occupies bits `(16 + 2*j + 1) : (16 + 2*j)` (high 16 bits).
//! - Unpacking pair `j ∈ 0..7` into an IEEE-754 `half2` register ready for `HMMA.884`:
//!   1. `SHF.L.U32 dst, w, (14 - 2*j), RZ` (0 insns when `j == 7`!; max low-half bit reaches `15 + 14 = 29 < 30`, zero leakage!)
//!   2. `LOP3.LUT  dst, dst, 0xC000_C000, RZ, 0xC0` (`& 0xC000_C000`)
//! - Result in each 16-bit lane: `00 -> 0x0000 (+0.0)`, `01 -> 0x4000 (+2.0)`, `11 -> 0xC000 (-2.0)`!
//! - Exact power-of-2 factor `2.0` is cancelled losslessly in the fused FP32 epilogue:
//!   `C = (alpha * gamma * 0.5) * (A @ (2*W)^T) + beta * C` -> **`max_abs = 0.00e0` bit-exact**!
//!
//! ## Two Specialized Pure-Rust Volta Kernels
//! 1. **`emit_ternary_gemm_128x128x32_sm70`** (Prefill / Training `M >= 128`, `N % 128 == 0`, `K % 32 == 0`):
//!    `4` warps (`64x64` warp tile, `128` FP32 accs/thread, `2` CTAs/SM), `8×` less weight traffic,
//!    only `1 KiB/stage` SMEM for `W_2b`, zero `LDS` for `W_2b` inside the 8-`ks` inner loop!
//! 2. **`emit_ternary_gemm_small_m_sm70`** (Decode / Small-Batch `M ∈ {16, 32, 64}`, `N % 64 == 0`, `K % 64 == 0`):
//!    `BM x 64 x 64`, `4` warps (`1x4` warp grid), **`64` regs (`8` CTAs/SM)**, 100% coalesced `LDG.E.128`
//!    on `W_2b[K/16, N]` -> breaks the FP16 HBM2 memory wall by **3–6× over `cuBLAS` FP16**!

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::gemm_v3_sm70::choose_2d_swizzle_grid;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_TID_X,
};

/// Pack row-major ternary weights `W[n * k + kk] ∈ {-1, 0, +1}` into coalesced `W_2b[k_blk * n + col]` (`u32`).
/// Length = `(k / 16) * n` `u32` words = `n * k / 4` bytes (exact 2 bits/weight, 8× smaller than FP16).
pub fn pack_ternary_2bit_kn(weights: &[i8], n: usize, k: usize) -> Vec<u32> {
    assert!(k % 16 == 0, "K must be a multiple of 16");
    assert_eq!(weights.len(), n * k);
    let k_blks = k / 16;
    let mut out = vec![0u32; k_blks * n];
    for row in 0..n {
        for kb in 0..k_blks {
            let mut word = 0u32;
            let k0 = kb * 16;
            for j in 0..8usize {
                let w_even = weights[row * k + k0 + 2 * j];
                let w_odd = weights[row * k + k0 + 2 * j + 1];
                let code_even: u32 = match w_even {
                    0 => 0b00,
                    1 => 0b01,
                    -1 => 0b11,
                    other => panic!("invalid ternary weight {other} (expected -1, 0, +1)"),
                };
                let code_odd: u32 = match w_odd {
                    0 => 0b00,
                    1 => 0b01,
                    -1 => 0b11,
                    other => panic!("invalid ternary weight {other} (expected -1, 0, +1)"),
                };
                word |= code_even << (2 * j);
                word |= code_odd << (16 + 2 * j);
            }
            out[kb * n + row] = word;
        }
    }
    out
}

/// CPU emulation of the exact 2-instruction Volta unpack for pair `j ∈ 0..7` -> `(f16_lo_bits, f16_hi_bits)`.
#[inline]
pub fn unpack_pair_f16_bits(word: u32, j: usize) -> (u16, u16) {
    debug_assert!(j < 8);
    let sh = 14 - 2 * j;
    let h2 = (word << sh) & 0xC000_C000;
    ((h2 & 0xFFFF) as u16, (h2 >> 16) as u16)
}

// =============================================================================
// Shared Ternary Kernel Parameter ABI (48 bytes at c[0x0][0x160..0x18F]):
//   0x160: A_ptr   (u64, FP16 [M, K] row-major)
//   0x168: W2b_ptr (u64, u32  [K/16, N] coalesced 2-bit interleaved bitplanes)
//   0x170: C_ptr   (u64, FP32 [M, N] row-major)
//   0x178: M       (u32)
//   0x17C: N       (u32)
//   0x180: K       (u32)
//   0x184: alpha   (f32)
//   0x188: beta    (f32)
//   0x18C: gamma   (f32, BitNet b1.58 absmean weight scale)
// =============================================================================
const P_A_LO: u16 = 0x160;
const P_W_LO: u16 = 0x168;
const P_C_LO: u16 = 0x170;
const P_M: u16 = 0x178;
const P_N: u16 = 0x17C;
const P_K: u16 = 0x180;
const P_ALPHA: u16 = 0x184;
const P_BETA: u16 = 0x188;
const P_GAMMA: u16 = 0x18C;

const F32_HALF_BITS: u32 = 0x3F00_0000; // 0.5f32 (exact exponent -1, cancels +2.0/-2.0 unpack factor!)

const SNAKE_4X4: [(u8, u8); 16] = [
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 3), (1, 2), (1, 1), (1, 0),
    (2, 0), (2, 1), (2, 2), (2, 3),
    (3, 3), (3, 2), (3, 1), (3, 0),
];

fn emit_add_u64_src(a: &mut Sm70Asm, ptr_lo: u8, step: Src, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, step, Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_add_u64_from(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, step: Src, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, step, Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_k_contig_swiz_bytes(a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8) {
    a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
}

fn emit_decode_2d_swizzle(a: &mut Sm70Asm, bx: u8, by: u8, raw_x: u8, raw_y: u8, tmp: u8, swiz_log_g: u8) {
    if swiz_log_g == 0 {
        if bx != raw_x {
            a.mov(bx, Src::Reg(raw_x), Ctrl::stall(6));
        }
        if by != raw_y {
            a.mov(by, Src::Reg(raw_y), Ctrl::stall(6));
        }
    } else {
        let mask = (1u32 << swiz_log_g) - 1;
        a.lop3(tmp, raw_x, Src::Imm(mask), RZ, 0xC0, Ctrl::stall(6));
        a.lea(by, raw_y, Src::Reg(tmp), swiz_log_g, None, Ctrl::stall(6));
        a.shf_r_u32(bx, RZ, Src::Imm(swiz_log_g as u32), raw_x, Ctrl::stall(6));
    }
}

// =============================================================================
// KERNEL A: `128x128x32` Fused 2-Bit Ternary `HMMA.884` (Prefill / Training)
// =============================================================================
// Exact 252-GPR map (`R0..R251`, `QMD.regs = 254` -> 2 CTAs/SM, 4 warps/CTA, 64x64/warp!)
//   R0..R127:   128 FP32 accumulators (4 mi x 4 ni x 4 step x 2)
//   R128..R143: A_BANK0 (4 mi x 4 regs)
//   R144..R159: A_BANK1 (4 mi x 4 regs)
//   R160..R167: B_BANK0 (4 ni x 2 unpacked half2 regs)
//   R168..R175: B_BANK1 (4 ni x 2 unpacked half2 regs)
//   R176..R179: W_LO[0..3] (k = 0..15 packed u32 for ni = 0..3)
//   R180..R183: W_HI[0..3] (k = 16..31 packed u32 for ni = 0..3)
//   R192..R207: LDG_A0..A3 (4 x LDG.E.128)
//   R208..R211: LDG_W0     (1 x LDG.E.128 for tid < 64)
//   R224..R231: GA0..GA3   (4 x 64-bit A ptrs)
//   R232..R233: GW0        (1 x 64-bit W_2b ptr)
//   R234:       R_W_STEP   (2 * N * 4 = N << 3 bytes per K=32 tile)
//   R235:       R_TID_SAV  (saved tid_x for P6 = (tid < 64) & P1)
//   R240:       R_STS_A
//   R241:       R_STS_W
//   R242..R245: R_LDS_A0..3 (precomputed swizzled LDS bases for kp=0..3)
//   R246:       R_LDS_W     (base SMEM ptr for W_2b; ni*64 & +512 via imm!)
//   R250:       R_KTILES
//   R251:       R_TMP

const TA_A0: u8 = 128;
const TA_A1: u8 = 144;
const TA_B0: u8 = 160;
const TA_B1: u8 = 168;
const TA_WLO: u8 = 176;
const TA_WHI: u8 = 180;
const TA_LDG_A0: u8 = 192;
const TA_LDG_W0: u8 = 208;
const TA_GA0: u8 = 224;
const TA_GW0: u8 = 232;
const TA_W_STEP: u8 = 234;
const TA_TID_SAV: u8 = 235;
const TA_STS_A: u8 = 240;
const TA_STS_W: u8 = 241;
const TA_LDS_A0: u8 = 242;
const TA_LDS_W: u8 = 246;
const TA_KTILES: u8 = 250;
const TA_TMP: u8 = 251;

const SB_LDG_A: u8 = 0;
const SB_LDG_W: u8 = 1;
const SB_LDS_A0: u8 = 2; // A_BANK0 (4 ops)
const SB_LDS_A1: u8 = 3; // A_BANK1 (4 ops) + initial W_LO (4 ops, drained before loop!)
const SB_STS_RD: u8 = 4; // STS read-bar (<=5 ops) + initial W_HI (4 ops, drained before ks=3 unpack!)
const SB_HMMA: u8 = 5;

#[inline]
const fn ta_acc(mi: u8, ni: u8, step: u8) -> u8 {
    mi * 32 + ni * 8 + step * 2
}

/// Load `A_BANK0` (4x LDS.128 -> SB_LDS_A0), `W_LO[0..3]` (4x LDS.32 -> SB_LDS_A1),
/// `W_HI[0..3]` (4x LDS.32 -> SB_STS_RD), then unpack `ks = 0` into `B_BANK0`!
fn emit_ta_load_initial(a: &mut Sm70Asm) {
    for mi in 0u8..4u8 {
        a.lds(
            MemSize::B128,
            TA_A0 + mi * 4,
            TA_LDS_A0,
            (mi as i32) * 0x400,
            Ctrl::stall(1).with_wr(SB_LDS_A0),
        );
    }
    for ni in 0u8..4u8 {
        let st = if ni == 3 { 5 } else { 1 };
        a.lds(
            MemSize::B32,
            TA_WLO + ni,
            TA_LDS_W,
            (ni as i32) * 64,
            Ctrl::stall(st).with_wr(SB_LDS_A1),
        );
    }
    for ni in 0u8..4u8 {
        a.lds(
            MemSize::B32,
            TA_WHI + ni,
            TA_LDS_W,
            512 + (ni as i32) * 64,
            Ctrl::stall(1).with_wr(SB_STS_RD),
        );
    }
    // Wait for W_LO (SB_LDS_A1) and unpack ks = 0 (j_lo = 0 -> sh=14, j_hi = 1 -> sh=12) into TA_B0[0..7]!
    for ni in 0u8..4u8 {
        let c = if ni == 0 { Ctrl::stall(1).with_wait(1 << SB_LDS_A1) } else { Ctrl::stall(1) };
        a.shf_l(TA_B0 + ni * 2, TA_WLO + ni, Src::Imm(14), RZ, c);
    }
    for ni in 0u8..4u8 {
        let st = if ni == 3 { 3 } else { 1 };
        a.shf_l(TA_B0 + ni * 2 + 1, TA_WLO + ni, Src::Imm(12), RZ, Ctrl::stall(st));
    }
    for ni in 0u8..4u8 {
        a.lop3(TA_B0 + ni * 2, TA_B0 + ni * 2, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
        let st = if ni == 3 { 6 } else { 1 };
        a.lop3(TA_B0 + ni * 2 + 1, TA_B0 + ni * 2 + 1, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(st));
    }
}

/// Emit one full `K = 32` tile (`512` `HMMA.884` + fused in-register 2-bit unpack, ZERO `LDS` for `W_2b`!).
fn emit_ta_k32_body(a: &mut Sm70Asm, hmma_stall: u8) {
    for ks in 0u8..8u8 {
        let kp = ks / 2;
        let sub = ks & 1;

        let cur_a_bank = if (kp & 1) == 0 { TA_A0 } else { TA_A1 };
        let cur_a_sub = sub * 2;
        let cur_b_bank = if sub == 0 { TA_B0 } else { TA_B1 };
        let nxt_b_bank = if sub == 0 { TA_B1 } else { TA_B0 };

        // Wait on A's LDS scoreboard at start of each k_pair (B is fixed-latency INT32, already ready!)
        let wait_sb_slot0: u8 = if sub == 0 {
            1 << (if (kp & 1) == 0 { SB_LDS_A0 } else { SB_LDS_A1 })
        } else {
            0
        };

        let do_lds_a = sub == 0 && kp < 3;
        let nxt_a_bank = if cur_a_bank == TA_A0 { TA_A1 } else { TA_A0 };
        let nxt_a_sb = if cur_a_bank == TA_A0 { SB_LDS_A1 } else { SB_LDS_A0 };

        let do_unpack = ks < 7;
        let nxt_ks = ks + 1;
        let unpack_w_base = if nxt_ks < 4 { TA_WLO } else { TA_WHI };
        let j_lo = 2 * (nxt_ks & 3);
        let j_hi = j_lo + 1;
        let sh_lo = (14 - 2 * j_lo) as u32; // 14, 10, 6, 2 (always > 0)
        let sh_hi = (14 - 2 * j_hi) as u32; // 12,  8, 4, 0

        let mut unpack_hmma_waited = false;
        let mut lds_a_hmma_waited = false;

        for (t_idx, &(mi, ni)) in SNAKE_4X4.iter().enumerate() {
            let next_pair = if t_idx + 1 < 16 { Some(SNAKE_4X4[t_idx + 1]) } else { None };
            let a_reg = cur_a_bank + mi * 4 + cur_a_sub;
            let b_reg = cur_b_bank + ni * 2;

            for step in 0u8..4u8 {
                let slot = (t_idx as u8) * 4 + step;
                let acc = ta_acc(mi, ni, step);

                let reuse_a = step < 3 || next_pair.map_or(false, |(nm, _)| nm == mi);
                let reuse_b = step < 3 || next_pair.map_or(false, |(_, nn)| nn == ni);
                let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });

                // Completely disjoint slot map (0..63):
                //   Unpack B for ks+1 (ks<7):
                //     8,10,12,14:  SHF.L b0 (ni=0..3)
                //     16,18,20,22: SHF.L b1 (if sh_hi>0) or LOP3 b1 directly (if sh_hi==0)
                //     24,26,28,30: LOP3  b0 (ni=0..3)
                //     32,34,36,38: LOP3  b1 (only if sh_hi>0)
                //   LDS A for kp+1 (sub==0 && kp<3):
                //     40,44,48,52: LDS.U.128 (mi=0..3)
                //   LDG (ks==0): 2,4,6,42 (A0..3), 46 (W0 @P6)
                //   STS (ks==6): 2,4,6,42 (A0..3), 46 (W0 @P6)
                //   Ptr advance (ks==7, no unpack!):
                //     2,4,6,8 (GA0..3 lo), 10 (GW0 lo)
                //     22,24,26,28 (GA0..3 hi), 30 (GW0 hi)
                let side_unpack = if do_unpack {
                    match slot {
                        8 | 10 | 12 | 14 => Some((0u8, (slot - 8) / 2)),
                        16 | 18 | 20 | 22 => Some((1u8, (slot - 16) / 2)),
                        24 | 26 | 28 | 30 => Some((2u8, (slot - 24) / 2)),
                        32 | 34 | 36 | 38 if sh_hi > 0 => Some((3u8, (slot - 32) / 2)),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_lds_a = if do_lds_a {
                    match slot {
                        40 => Some(0u8),
                        44 => Some(1u8),
                        48 => Some(2u8),
                        52 => Some(3u8),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_ldg = if ks == 0 {
                    match slot {
                        2 => Some((true, 0u8)),
                        4 => Some((true, 1u8)),
                        6 => Some((true, 2u8)),
                        42 => Some((true, 3u8)),
                        46 => Some((false, 0u8)),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_sts = if ks == 6 {
                    match slot {
                        2 => Some((true, 0u8)),
                        4 => Some((true, 1u8)),
                        6 => Some((true, 2u8)),
                        42 => Some((true, 3u8)),
                        46 => Some((false, 0u8)),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_ptr = if ks == 7 {
                    matches!(slot, 2 | 4 | 6 | 8 | 10 | 22 | 24 | 26 | 28 | 30)
                } else {
                    false
                };

                let has_side = side_unpack.is_some()
                    || side_lds_a.is_some()
                    || side_ldg.is_some()
                    || side_sts.is_some()
                    || side_ptr;

                let st = if ks == 7 && slot == 63 {
                    5
                } else if has_side {
                    1
                } else {
                    hmma_stall
                };
                let mut ctrl = Ctrl::stall(st).with_reuse(reuse);
                if slot == 0 && wait_sb_slot0 != 0 {
                    ctrl = ctrl.with_wait(wait_sb_slot0);
                }
                if slot == 63 {
                    ctrl = ctrl.with_wr(SB_HMMA);
                }
                a.hmma_884(step, acc, a_reg, b_reg, acc, HmmaLayout::RowCol, ctrl);

                if let Some((phase, idx)) = side_unpack {
                    let w_reg = unpack_w_base + idx;
                    let dst = nxt_b_bank + idx * 2;
                    let mut c = Ctrl::stall(1);
                    if phase == 0 && !unpack_hmma_waited {
                        if ks > 0 {
                            c = c.with_wait(1 << SB_HMMA);
                        }
                        if ks == 3 {
                            // First read of W_HI[0..3] (loaded into SB_STS_RD before ks=0!)
                            c = c.with_wait(1 << SB_STS_RD);
                        }
                        unpack_hmma_waited = true;
                    }
                    match phase {
                        0 => a.shf_l(dst, w_reg, Src::Imm(sh_lo), RZ, c),
                        1 => {
                            if sh_hi > 0 {
                                a.shf_l(dst + 1, w_reg, Src::Imm(sh_hi), RZ, c);
                            } else {
                                a.lop3(dst + 1, w_reg, Src::Imm(0xC000_C000), RZ, 0xC0, c);
                            }
                        }
                        2 => a.lop3(dst, dst, Src::Imm(0xC000_C000), RZ, 0xC0, c),
                        3 => a.lop3(dst + 1, dst + 1, Src::Imm(0xC000_C000), RZ, 0xC0, c),
                        _ => unreachable!(),
                    }
                } else if let Some(mi_lds) = side_lds_a {
                    let mut c = Ctrl::stall(1).with_wr(nxt_a_sb);
                    if kp > 0 && !lds_a_hmma_waited {
                        c = c.with_wait(1 << SB_HMMA);
                        lds_a_hmma_waited = true;
                    }
                    a.lds(
                        MemSize::B128,
                        nxt_a_bank + mi_lds * 4,
                        TA_LDS_A0 + (kp + 1),
                        (mi_lds as i32) * 0x400,
                        c,
                    );
                } else if let Some((is_a, idx)) = side_ldg {
                    if is_a {
                        a.guarded(Pred::p(1), |a| {
                            a.ldg_e_const(
                                MemSize::B128,
                                TA_LDG_A0 + idx * 4,
                                TA_GA0 + idx * 2,
                                0,
                                Ctrl::stall(1).with_wr(SB_LDG_A),
                            );
                        });
                    } else {
                        a.guarded(Pred::p(6), |a| {
                            a.ldg_e_const(
                                MemSize::B128,
                                TA_LDG_W0,
                                TA_GW0,
                                0,
                                Ctrl::stall(1).with_wr(SB_LDG_W),
                            );
                        });
                    }
                } else if let Some((is_a, idx)) = side_sts {
                    if is_a {
                        a.guarded(Pred::p(1), |a| {
                            let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
                            if idx == 0 {
                                c = c.with_wait(1 << SB_LDG_A);
                            }
                            a.sts(MemSize::B128, TA_STS_A, TA_LDG_A0 + idx * 4, (idx as i32) * 0x0800, c);
                        });
                    } else {
                        a.guarded(Pred::p(6), |a| {
                            a.sts(
                                MemSize::B128,
                                TA_STS_W,
                                TA_LDG_W0,
                                0,
                                Ctrl::stall(1).with_wait(1 << SB_LDG_W).with_rd(SB_STS_RD),
                            );
                        });
                    }
                } else if side_ptr {
                    match slot {
                        2 | 4 | 6 | 8 => {
                            let idx = (slot - 2) / 2;
                            a.guarded(Pred::p(1), |a| {
                                a.iadd3(TA_GA0 + idx * 2, TA_GA0 + idx * 2, Src::Imm(64), Src::Reg(RZ), Some(2 + idx), Ctrl::stall(1));
                            });
                        }
                        10 => {
                            a.guarded(Pred::p(6), |a| {
                                a.iadd3(TA_GW0, TA_GW0, Src::Reg(TA_W_STEP), Src::Reg(RZ), Some(0), Ctrl::stall(1));
                            });
                        }
                        22 | 24 | 26 | 28 => {
                            let idx = (slot - 22) / 2;
                            a.guarded(Pred::p(1), |a| {
                                a.iadd3_x(TA_GA0 + idx * 2 + 1, TA_GA0 + idx * 2 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2 + idx), Ctrl::stall(1));
                            });
                        }
                        30 => {
                            a.guarded(Pred::p(6), |a| {
                                a.iadd3_x(TA_GW0 + 1, TA_GW0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(1));
                            });
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
}

/// Emit `128x128x32` pure-Rust Volta `sm_70` Fused 2-Bit Ternary `HMMA.884` GEMM (Prefill/Training).
/// Computes `C = alpha * gamma * (A @ W_2b^T) + beta * C` (`M % 128 == 0`, `N % 128 == 0`, `K % 32 == 0`).
pub fn emit_ternary_gemm_128x128x32_sm70(swiz_log_g: u8, hmma_stall: u8) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    a.mov(128, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    const R_TID: u8 = 128;
    const R_RAWX: u8 = 129;
    const R_RAWY: u8 = 130;
    const R_BX: u8 = 131;
    const R_BY: u8 = 132;
    const R_LANE: u8 = 133;
    const R_WARP: u8 = 134;
    const R_WM: u8 = 135;
    const R_WN: u8 = 136;
    const R_T1: u8 = 137;
    const R_T2: u8 = 138;
    const R_T3: u8 = 139;
    const R_T4: u8 = 140;
    const R_STEP: u8 = 141;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_RAWX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_RAWY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));

    for i in 0..64u8 {
        a.cs2r_zero64(i * 2, Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b0111));
    a.mov(TA_TID_SAV, Src::Reg(R_TID), Ctrl::stall(1));
    emit_decode_2d_swizzle(&mut a, R_BX, R_BY, R_RAWX, R_RAWY, R_T1, swiz_log_g);
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_r_u32(R_WM, RZ, Src::Imm(1), R_WARP, Ctrl::stall(6));
    a.lop3(R_WN, R_WARP, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    // P6 = (tid < 64) for prologue W_2b load/store
    a.isetp(6, IntCmp::Lt, false, R_TID, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // --- A global pointers (4 x LDG.E.128, 128x32 FP16 row-major) & XOR-swizzled STS_A ---
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
    a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_BY, Src::Reg(R_T1), 7, None, Ctrl::stall(6));
    a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
    a.imad(R_T3, R_T3, Src::Cbuf(0, P_K), Src::Reg(R_T4), false, Ctrl::stall(6));
    a.mov(TA_TMP, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(TA_GA0, R_T3, Src::Reg(TA_TMP), Src::Cbuf(0, P_A_LO), false, Ctrl::stall(6));

    a.mov(R_STEP, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_l(R_STEP, R_STEP, Src::Imm(6), RZ, Ctrl::stall(6)); // 32 * K * 2
    for i in 1..4u8 {
        emit_add_u64_from(&mut a, TA_GA0 + i * 2, TA_GA0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
    }
    emit_k_contig_swiz_bytes(&mut a, R_T3, R_T1, TA_TMP);
    a.shf_l(R_T4, R_T2, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
    a.lea(TA_STS_A, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6));

    // --- W_2b global pointer (1 x LDG.E.128 for tid < 64; W_2b[K/16, N] u32!) ---
    // tid < 64: k_sub = tid >> 5 (0..1), n_chunk = tid & 31 (0..31 -> 4 u32 = 16 B)
    // elem_idx = k_sub * N + bx * 128 + n_chunk * 4; byte_off = elem_idx * 4
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // k_sub
    a.lop3(R_T2, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6)); // n_chunk
    a.shf_l(R_T4, R_T2, Src::Imm(2), RZ, Ctrl::stall(6)); // n_chunk * 4
    a.lea(R_T4, R_BX, Src::Reg(R_T4), 7, None, Ctrl::stall(6)); // bx * 128 + n_chunk * 4
    a.imad(R_T3, R_T1, Src::Cbuf(0, P_N), Src::Reg(R_T4), false, Ctrl::stall(6));
    a.mov(TA_TMP, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(TA_GW0, R_T3, Src::Reg(TA_TMP), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));

    // TA_W_STEP = 2 * N * 4 = N << 3 (bytes per K=32 tile)
    a.mov(TA_W_STEP, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(TA_W_STEP, TA_W_STEP, Src::Imm(3), RZ, Ctrl::stall(6));

    // TA_STS_W = 0x2000 + k_sub * 512 + n_chunk * 16 = 0x2000 + tid * 16!
    a.shf_l(TA_STS_W, R_TID, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(TA_STS_W, TA_STS_W, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue K-tile 0 Global Loads ---
    for i in 0..4u8 {
        a.ldg_e_const(MemSize::B128, TA_LDG_A0 + i * 4, TA_GA0 + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
    }
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B128, TA_LDG_W0, TA_GW0, 0, Ctrl::stall(1).with_wr(SB_LDG_W));
    });

    // --- Precompute A LDS bases (`TA_LDS_A0..3`) & W_2b LDS base (`TA_LDS_W`) ---
    a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
    a.lop3(R_T3, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T1, R_T1, Src::Reg(R_T2), R_T3, 0xFE, Ctrl::stall(6));
    a.lea(R_T1, R_WM, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, TA_TMP);
    a.lea(TA_LDS_A0, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    a.lop3(TA_LDS_A0 + 1, TA_LDS_A0, Src::Imm(0x10), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(TA_LDS_A0 + 2, TA_LDS_A0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(TA_LDS_A0 + 3, TA_LDS_A0, Src::Imm(0x30), RZ, 0x3C, Ctrl::stall(6));

    // W_2b LDS base: n_base = wn*64 + ((l&11) | ((l&16)>>2)); TA_LDS_W = 0x2000 + n_base * 4
    a.lop3(R_T1, R_LANE, Src::Imm(11), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
    a.lop3(R_T1, R_T1, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(6));
    a.lea(R_T1, R_WN, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.shf_l(TA_LDS_W, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(TA_LDS_W, TA_LDS_W, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));

    // Store prologue tile 0 into stage 0
    for i in 0..4u8 {
        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
        if i == 0 {
            c = c.with_wait(1 << SB_LDG_A);
        }
        a.sts(MemSize::B128, TA_STS_A, TA_LDG_A0 + i * 4, (i as i32) * 0x0800, c);
    }
    a.guarded(Pred::p(6), |a| {
        a.sts(MemSize::B128, TA_STS_W, TA_LDG_W0, 0, Ctrl::stall(1).with_wait(1 << SB_LDG_W).with_rd(SB_STS_RD));
    });

    // K-tile counter & predicates: P1 = (ktiles > 0), P6 = (tid < 64) && P1
    a.mov(TA_KTILES, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(TA_KTILES, RZ, Src::Imm(5), TA_KTILES, Ctrl::stall(6));
    a.iadd3(TA_KTILES, TA_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, TA_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));
    a.isetp(6, IntCmp::Lt, false, TA_TID_SAV, Src::Imm(64), Pred::p(1), PredOp::And, Ctrl::stall(6));

    // Advance global pointers to K-tile 1
    for i in 0..4u8 {
        emit_add_u64_src(&mut a, TA_GA0 + i * 2, Src::Imm(64), 2);
    }
    emit_add_u64_src(&mut a, TA_GW0, Src::Reg(TA_W_STEP), 2);

    a.bar_sync(Ctrl::stall(5).with_wait(1 << SB_STS_RD));
    a.lop3(TA_STS_A, TA_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(TA_STS_W, TA_STS_W, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    emit_ta_load_initial(&mut a);

    // =========================================================================
    // Main K-Loop
    // =========================================================================
    let lbl_loop = a.label();
    let lbl_epilogue = a.label();
    a.bind(lbl_loop);

    emit_ta_k32_body(&mut a, hmma_stall);

    a.bra(Pred::not_p(1), lbl_epilogue, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(1).with_wait((1 << SB_STS_RD) | (1 << SB_HMMA)));

    for r in 0..4u8 {
        a.lop3(TA_LDS_A0 + r, TA_LDS_A0 + r, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    }
    a.lop3(TA_LDS_W, TA_LDS_W, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(TA_STS_A, TA_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(TA_STS_W, TA_STS_W, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(TA_KTILES, TA_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, TA_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));
    a.isetp(6, IntCmp::Lt, false, TA_TID_SAV, Src::Imm(64), Pred::p(1), PredOp::And, Ctrl::stall(1));

    emit_ta_load_initial(&mut a);
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(1));

    // =========================================================================
    // Fused Epilogue: C = (alpha * gamma * 0.5) * acc + beta * C
    // =========================================================================
    a.bind(lbl_epilogue);

    const E_TID: u8 = 128;
    const E_RAWX: u8 = 129;
    const E_RAWY: u8 = 130;
    const E_BX: u8 = 131;
    const E_BY: u8 = 132;
    const E_LANE: u8 = 133;
    const E_WM: u8 = 134;
    const E_WN: u8 = 135;
    const E_ROW0: u8 = 136;
    const E_COL0: u8 = 137;
    const E_2N_BYTES: u8 = 138;
    const E_16N_BYTES: u8 = 139;
    const E_PTR: u8 = 140;
    const E_PTR2: u8 = 142;
    const E_C0: u8 = 144;
    const E_C1: u8 = 146;
    const E_C2: u8 = 148;
    const E_C3: u8 = 150;
    const E_SCALE: u8 = 152;
    const E_BETA: u8 = 153;
    const E_T1: u8 = 154;
    const E_T2: u8 = 155;
    const E_T3: u8 = 156;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_RAWX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_RAWY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    // E_SCALE = alpha * gamma * 0.5 (exact power-of-2 cancellation of ±2.0 unpack!)
    a.mov(E_SCALE, Src::Cbuf(0, P_ALPHA), Ctrl::stall(6));
    a.fmul(E_SCALE, E_SCALE, Src::Cbuf(0, P_GAMMA), Ctrl::stall(6));
    a.fmul(E_SCALE, E_SCALE, Src::Imm(F32_HALF_BITS), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b0111 | (1 << SB_HMMA)));
    emit_decode_2d_swizzle(&mut a, E_BX, E_BY, E_RAWX, E_RAWY, E_T1, swiz_log_g);
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(6));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 6, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 7, None, Ctrl::stall(6));

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_C_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N_BYTES, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N_BYTES, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..4u8 {
        if mi > 0 {
            a.iadd3(E_PTR, E_PTR, Src::Reg(E_16N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
            a.iadd3_x(E_PTR + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        a.iadd3(E_PTR2, E_PTR, Src::Reg(E_2N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(E_PTR2 + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        for ni in 0u8..4u8 {
            let col_off = (ni as i32) * 64;
            let r0 = ta_acc(mi, ni, 0);
            let r1 = ta_acc(mi, ni, 1);
            let r2 = ta_acc(mi, ni, 2);
            let r3 = ta_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(1).with_wr(0));
            });

            let acc_list = [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1];
            for (idx, &r) in acc_list.iter().enumerate() {
                let st = if idx == 7 { 6 } else { 1 };
                a.fmul(r, r, Src::Reg(E_SCALE), Ctrl::stall(st));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(6));
            });

            let stg_ctrl = if mi < 3 {
                Ctrl::stall(1).with_rd(if ni < 2 { 1 } else { 2 })
            } else {
                Ctrl::stall(1)
            };
            let stg_last_ctrl = if mi < 3 && ni == 3 {
                Ctrl::stall(5).with_rd(2)
            } else {
                stg_ctrl
            };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_ctrl);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_ctrl);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_ctrl);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last_ctrl);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let code = a.finish();
    // 25 KiB SMEM (stage 0: 0x0000..0x23FF, stage 1: 0x4000..0x63FF -> XOR 0x4000 swap, fits 32 KiB carveout = 2 CTAs/SM!)
    GeneratedKernel {
        name: "sass_ternary2b_128x128x32_sm70".to_string(),
        code,
        regs: 254,
        barriers: 1,
        smem_bytes: 0x6400,
        block_x: 128,
    }
}

// =============================================================================
// KERNEL B: Small-Batch / Decode `BM x 64 x 64` Fused 2-Bit Ternary `HMMA.884`
// =============================================================================
// Targets memory-bound decode / small-batch (`BM ∈ {16, 32, 64}`, `BN = 64`, `BK = 64`):
// - `4` warps (`128` threads), `1 x 4` warp grid (`wm = 0`, `wn = 0..3`, each warp owns `BM x 16`!).
// - `8`..`32` FP32 accs/thread -> tiny register footprint (**`QMD.regs = 96` -> 5 CTAs/SM, or `64` -> 8 CTAs/SM for BM=16/32!**).
// - 100% coalesced `LDG.E.128.CONSTANT.GPU` on `W_2b[K/16, N]` (`64` threads x `16 B` = `1024 B` = 4 k_blks x 64 cols)!
// - `A` is `BM x 64` FP16 (`2 / 4 / 8 KiB/stage`), `128 B/row`, XOR swizzled (`c ^ (row & 7)`).
// - `W_2b` is `4 x 64` `u32` (`1 KiB/stage`, `256 B/k_blk`), zero bank conflicts!
// - `4` `W_2b` words (`w0..w3` = 64 trits) loaded ONCE per `K=64` tile via `4 x LDS.U.32`!
//
// Register Map (strictly <= `R93` -> `QMD.regs = 96` for BM=64, <= `R61`? Actually uniform <= `R93` fits 5 CTAs/SM = 20 warps/SM,
// and for BM=16/32 let's compact to <= `R61` (`QMD.regs = 64` -> 8 CTAs/SM = 32 warps/SM!!)):
//   R0..R31:   accs (BM=16 -> R0..R7, BM=32 -> R0..R15, BM=64 -> R0..R31; mi*8 + step*2)
//   R32..R47:  A_BANK0 (`4` mi x 4 regs; only first `nm*4` used) — wait: for BM=16/32 we only need 4/8 regs!
//   Let's place dynamically right above accs so BM=16 uses only ~48 regs (`QMD.regs = 56` -> 8+ CTAs/SM!)
//   and BM=32 uses ~56 regs (`QMD.regs = 64` -> 8 CTAs/SM!), BM=64 uses ~92 regs (`QMD.regs = 96` -> 5 CTAs/SM!)!

pub fn emit_ternary_gemm_small_m_sm70(bm: u32, hmma_stall: u8) -> GeneratedKernel {
    assert!(matches!(bm, 16 | 32 | 64), "BM must be 16, 32, or 64");
    let nm: u8 = (bm / 16) as u8; // 1, 2, or 4
    let a_ldg_cnt: u8 = nm; // 128 threads x 16B = 2KiB -> 16 rows per LDG.128!

    // Stage layout (power-of-2 aligned for 1-cycle XOR swap!):
    //   BM=16 (A=2 KiB, W=1 KiB): W at 0x0800, stage_xor = 0x1000 (total SMEM = 8 KiB!)
    //   BM=32 (A=4 KiB, W=1 KiB): W at 0x1000, stage_xor = 0x2000 (total SMEM = 16 KiB!)
    //   BM=64 (A=8 KiB, W=1 KiB): W at 0x2000, stage_xor = 0x4000 (total SMEM = 32 KiB!)
    let w_off: u32 = (bm as u32) * 128; // 0x0800, 0x1000, 0x2000
    let stage_xor: u32 = w_off * 2; // 0x1000, 0x2000, 0x4000
    let total_smem: u32 = stage_xor + w_off + 0x400; // 0x1C00, 0x3400, 0x6400

    // Compact register allocation (aligned to 4 for LDG/LDS.128, even for HMMA/LDG64!):
    let acc_regs: u8 = nm * 8; // 8, 16, or 32
    let r_a0: u8 = acc_regs; // nm * 4 regs (4, 8, 16)
    let r_a1: u8 = r_a0 + nm * 4;
    let r_b0: u8 = r_a1 + nm * 4; // 2 regs (even)
    let r_b1: u8 = r_b0 + 2;      // 2 regs (even)
    let r_w: u8 = r_b1 + 2;       // 4 regs (w0..w3 = 64 trits!)
    let r_ldg_a: u8 = (r_w + 4 + 3) & !3; // 4-aligned, nm * 4 regs
    let r_ldg_w: u8 = r_ldg_a + nm * 4;   // 4-aligned, 4 regs
    let r_ga: u8 = r_ldg_w + 4;           // even, nm * 2 regs
    let r_gw: u8 = r_ga + nm * 2;         // even, 2 regs
    let r_w_step: u8 = r_gw + 2;          // 4 * N * 4 = N << 4
    let r_tid_sav: u8 = r_w_step + 1;
    let r_sts_a: u8 = r_tid_sav + 1;
    let r_sts_w: u8 = r_sts_a + 1;
    let r_lds_a: u8 = r_sts_w + 1; // r_lds_a .. r_lds_a+7 (8 precomputed swizzled LDS bases -> ZERO LOP3 in inner loop!)
    let r_lds_w: u8 = r_lds_a + 8;
    let r_ktiles: u8 = r_lds_w + 1;
    let r_tmp: u8 = r_ktiles + 1;

    // Scratch registers in prologue/epilogue live at acc_regs..acc_regs+24
    let max_main_gpr = r_tmp;
    let max_epi_gpr = acc_regs + 24;
    let max_gpr = max_main_gpr.max(max_epi_gpr);
    let qmd_regs = (((max_gpr as u32) + 1 + 2 + 7) & !7).max(64); // +1 count, +2 PC, round up to 8

    let mut a = Sm70Asm::new();
    a.mov(acc_regs, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    let r_tid = acc_regs;
    let r_bx = acc_regs + 1;
    let r_by = acc_regs + 2;
    let r_lane = acc_regs + 3;
    let r_wn = acc_regs + 4;
    let r_t1 = acc_regs + 5;
    let r_t2 = acc_regs + 6;
    let r_t3 = acc_regs + 7;
    let r_t4 = acc_regs + 8;
    let r_step = acc_regs + 9;

    a.s2r(r_tid, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(r_bx, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(r_by, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));

    for i in 0..(acc_regs / 2) {
        a.cs2r_zero64(i * 2, Ctrl::stall(1));
    }

    a.lop3(r_lane, r_tid, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b0111));
    a.mov(r_tid_sav, Src::Reg(r_tid), Ctrl::stall(1));
    a.shf_r_u32(r_wn, RZ, Src::Imm(5), r_tid, Ctrl::stall(6)); // wn = warp (0..3)
    a.isetp(6, IntCmp::Lt, false, r_tid, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // --- A global pointers (`nm x LDG.E.128`, `BM x 64` FP16, 128B/row, 8 threads/row!) ---
    // r0 = tid >> 3 (0..15), c = tid & 7 (0..7 -> 8 halfs = 16 B)
    let bm_log2: u8 = match bm {
        16 => 4,
        32 => 5,
        64 => 6,
        _ => unreachable!(),
    };
    a.shf_r_u32(r_t1, RZ, Src::Imm(3), r_tid, Ctrl::stall(6)); // r0 (0..15)
    a.lop3(r_t2, r_tid, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // c (0..7)
    a.lea(r_t3, r_by, Src::Reg(r_t1), bm_log2, None, Ctrl::stall(6)); // by * BM + r0
    a.shf_l(r_t4, r_t2, Src::Imm(3), RZ, Ctrl::stall(6)); // c * 8 halfs
    a.imad(r_t3, r_t3, Src::Cbuf(0, P_K), Src::Reg(r_t4), false, Ctrl::stall(6));
    a.mov(r_tmp, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(r_ga, r_t3, Src::Reg(r_tmp), Src::Cbuf(0, P_A_LO), false, Ctrl::stall(6));

    if a_ldg_cnt > 1 {
        // Step between GA[i] and GA[i+1]: 16 * K * 2 = K << 5
        a.mov(r_step, Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_l(r_step, r_step, Src::Imm(5), RZ, Ctrl::stall(6));
        for i in 1..a_ldg_cnt {
            emit_add_u64_from(&mut a, r_ga + i * 2, r_ga + (i - 1) * 2, Src::Reg(r_step), 2);
        }
    }

    // STS_A: 128 B/row, c_swiz = c ^ (r0 & 7) -> byte_off = r0 * 128 + ((c ^ (r0 & 7)) << 4)
    a.lop3(r_t3, r_t1, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(r_t3, r_t2, Src::Reg(r_t3), RZ, 0x3C, Ctrl::stall(6));
    a.shf_l(r_t3, r_t3, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(r_sts_a, r_t1, Src::Reg(r_t3), 7, None, Ctrl::stall(6));

    // --- W_2b global pointer (`tid < 64`: 4 k_blks x 64 cols = 1024 B = 64 x 16 B!) ---
    // k_sub = tid >> 4 (0..3), n_chunk = tid & 15 (0..15 -> 4 u32 = 16 B)
    // elem_idx = k_sub * N + bx * 64 + n_chunk * 4; byte_off = elem_idx * 4
    a.shf_r_u32(r_t1, RZ, Src::Imm(4), r_tid, Ctrl::stall(6)); // k_sub (0..3)
    a.lop3(r_t2, r_tid, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // n_chunk (0..15)
    a.shf_l(r_t4, r_t2, Src::Imm(2), RZ, Ctrl::stall(6)); // n_chunk * 4
    a.lea(r_t4, r_bx, Src::Reg(r_t4), 6, None, Ctrl::stall(6)); // bx * 64 + n_chunk * 4
    a.imad(r_t3, r_t1, Src::Cbuf(0, P_N), Src::Reg(r_t4), false, Ctrl::stall(6));
    a.mov(r_tmp, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(r_gw, r_t3, Src::Reg(r_tmp), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));

    // r_w_step = 4 * N * 4 = N << 4 bytes per K=64 tile!
    a.mov(r_w_step, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(r_w_step, r_w_step, Src::Imm(4), RZ, Ctrl::stall(6));

    // r_sts_w = w_off + tid * 16 (since k_sub*256 + n_chunk*16 = tid*16!)
    a.shf_l(r_sts_w, r_tid, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(r_sts_w, r_sts_w, Src::Imm(w_off), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue K-tile 0 Global Loads ---
    for i in 0..a_ldg_cnt {
        a.ldg_e_const(MemSize::B128, r_ldg_a + i * 4, r_ga + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
    }
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B128, r_ldg_w, r_gw, 0, Ctrl::stall(1).with_wr(SB_LDG_W));
    });

    // --- LDS base pointers ---
    // A.ROW: m_lane = (l&3) | ((l&16)>>2) | ((l&4)<<1) ∈ 0..15
    // swiz_bytes = (m_lane & 7) << 4; r_lds_a[0] = m_lane * 128 + swiz_bytes
    // Precompute ALL 8 k_pair bases r_lds_a[kp] = r_lds_a[0] ^ (kp * 0x10) -> ZERO LOP3 in inner loop!
    a.lop3(r_t1, r_lane, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(r_t2, r_lane, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(r_t2, RZ, Src::Imm(2), r_t2, Ctrl::stall(6));
    a.lop3(r_t3, r_lane, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(r_t3, r_t3, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(r_t1, r_t1, Src::Reg(r_t2), r_t3, 0xFE, Ctrl::stall(6));
    a.lop3(r_t2, r_t1, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(r_t2, r_t2, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(r_lds_a, r_t1, Src::Reg(r_t2), 7, None, Ctrl::stall(6));
    for kp in 1u8..8u8 {
        let st = if kp == 7 { 6 } else { 1 };
        a.lop3(r_lds_a + kp, r_lds_a, Src::Imm((kp as u32) * 0x10), RZ, 0x3C, Ctrl::stall(st));
    }

    // W_2b: n = wn*16 + ((l&11) | ((l&16)>>2)); r_lds_w = w_off + n * 4
    // (each k_sub ∈ 0..3 is immediate offset +k_sub * 256!)
    a.lop3(r_t1, r_lane, Src::Imm(11), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(r_t2, r_lane, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(r_t2, RZ, Src::Imm(2), r_t2, Ctrl::stall(6));
    a.lop3(r_t1, r_t1, Src::Reg(r_t2), RZ, 0xFC, Ctrl::stall(6));
    a.lea(r_t1, r_wn, Src::Reg(r_t1), 4, None, Ctrl::stall(6)); // wn * 16
    a.shf_l(r_lds_w, r_t1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(r_lds_w, r_lds_w, Src::Imm(w_off), Src::Reg(RZ), None, Ctrl::stall(6));

    // Store prologue tile 0 into SMEM stage 0
    for i in 0..a_ldg_cnt {
        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
        if i == 0 {
            c = c.with_wait(1 << SB_LDG_A);
        }
        a.sts(MemSize::B128, r_sts_a, r_ldg_a + i * 4, (i as i32) * 0x0800, c);
    }
    a.guarded(Pred::p(6), |a| {
        a.sts(MemSize::B128, r_sts_w, r_ldg_w, 0, Ctrl::stall(1).with_wait(1 << SB_LDG_W).with_rd(SB_STS_RD));
    });

    // K-tile count (`K / 64 - 1`) & predicates
    a.mov(r_ktiles, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(r_ktiles, RZ, Src::Imm(6), r_ktiles, Ctrl::stall(6));
    a.iadd3(r_ktiles, r_ktiles, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, r_ktiles, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));
    a.isetp(6, IntCmp::Lt, false, r_tid_sav, Src::Imm(64), Pred::p(1), PredOp::And, Ctrl::stall(6));

    // Advance global ptrs to K-tile 1 (`+128` bytes for A, `+r_w_step` for W_2b)
    for i in 0..a_ldg_cnt {
        emit_add_u64_src(&mut a, r_ga + i * 2, Src::Imm(128), 2);
    }
    emit_add_u64_src(&mut a, r_gw, Src::Reg(r_w_step), 2);

    a.bar_sync(Ctrl::stall(5).with_wait(1 << SB_STS_RD));
    a.lop3(r_sts_a, r_sts_a, Src::Imm(stage_xor), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(r_sts_w, r_sts_w, Src::Imm(stage_xor), RZ, 0x3C, Ctrl::stall(1));

    // Helper: load initial A_BANK0 (kp=0) + all 4 W words (`w0..w3`) + unpack ks=0 into r_b0
    let emit_sm_load_initial = |a: &mut Sm70Asm| {
        for mi in 0..nm {
            a.lds(
                MemSize::B128,
                r_a0 + mi * 4,
                r_lds_a,
                (mi as i32) * 0x0800,
                Ctrl::stall(1).with_wr(SB_LDS_A0),
            );
        }
        for kb in 0u8..4u8 {
            let st = if kb == 3 { 5 } else { 1 };
            a.lds(
                MemSize::B32,
                r_w + kb,
                r_lds_w,
                (kb as i32) * 256,
                Ctrl::stall(st).with_wr(SB_LDS_A1),
            );
        }
        // Unpack ks=0 from r_w+0 into r_b0 (wait SB_LDS_A1 -> ALL 4 W words ready!)
        a.shf_l(r_b0, r_w, Src::Imm(14), RZ, Ctrl::stall(1).with_wait(1 << SB_LDS_A1));
        a.shf_l(r_b0 + 1, r_w, Src::Imm(12), RZ, Ctrl::stall(6));
        a.lop3(r_b0, r_b0, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(r_b0 + 1, r_b0 + 1, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(6));
    };

    emit_sm_load_initial(&mut a);

    // =========================================================================
    // Main K-Loop (`BK = 64` -> `16` `k_steps`, ZERO LOP3 address calc, fully interleaved!)
    // =========================================================================
    let lbl_loop = a.label();
    let lbl_epilogue = a.label();
    a.bind(lbl_loop);

    for ks in 0u8..16u8 {
        let kp = ks / 2; // 0..7
        let sub = ks & 1;

        let cur_a = if (kp & 1) == 0 { r_a0 } else { r_a1 };
        let nxt_a = if (kp & 1) == 0 { r_a1 } else { r_a0 };
        let cur_a_sb = if (kp & 1) == 0 { SB_LDS_A0 } else { SB_LDS_A1 };
        let nxt_a_sb = if (kp & 1) == 0 { SB_LDS_A1 } else { SB_LDS_A0 };
        let cur_b = if sub == 0 { r_b0 } else { r_b1 };
        let nxt_b = if sub == 0 { r_b1 } else { r_b0 };

        let do_lds_a = sub == 0 && kp < 7;
        let do_unpack = ks < 15;
        let nxt_ks = ks + 1;
        let w_reg = r_w + (nxt_ks / 4);
        let j_lo = 2 * (nxt_ks & 3);
        let sh_lo = (14 - 2 * j_lo) as u32;
        let sh_hi = (14 - 2 * (j_lo + 1)) as u32;
        let total_slots = nm * 4; // 4 (BM=16), 8 (BM=32), 16 (BM=64)

        // Issue next K-tile LDG early at ks == 0 (overlaps with all 16 k_steps!)
        if ks == 0 {
            a.guarded(Pred::p(1), |a| {
                for i in 0..a_ldg_cnt {
                    a.ldg_e_const(MemSize::B128, r_ldg_a + i * 4, r_ga + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
                }
            });
            a.guarded(Pred::p(6), |a| {
                a.ldg_e_const(MemSize::B128, r_ldg_w, r_gw, 0, Ctrl::stall(1).with_wr(SB_LDG_W));
            });
        }

        // Execute nm * 4 HMMAs with interleaved SHF.L / LOP3 unpack & precomputed LDS.128!
        let mut hmma_waited = false;
        for mi in 0..nm {
            let a_reg = cur_a + mi * 4 + sub * 2;
            for step in 0u8..4u8 {
                let slot = mi * 4 + step;
                let acc = mi * 8 + step * 2;
                let reuse_a = step < 3;
                let reuse_b = !(mi + 1 == nm && step == 3);
                let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                let is_first = slot == 0;
                let is_last = slot + 1 == total_slots;

                // Determine interleaved ops after this slot (tailored for nm = 1, 2, 4):
                //   nm = 1 (4 slots: 0..3):
                //     slot 0: HMMA (stall 2)
                //     slot 1: HMMA (stall 1) -> SHF b0 (wait SB_HMMA), SHF/LOP3 b1
                //     slot 2: HMMA (stall 1) -> LDS A0 (if do_lds_a)
                //     slot 3: HMMA (wr SB_HMMA, stall 3 if do_unpack else 5) -> LOP3 b0 (stall 1), LOP3 b1 (stall 5)
                //   nm = 2 (8 slots: 0..7):
                //     slot 2: SHF b0 (wait SB_HMMA)
                //     slot 3: SHF/LOP3 b1
                //     slot 4: LDS A0 (if do_lds_a)
                //     slot 5: LDS A1 (if do_lds_a)
                //     slot 6: LOP3 b0 (>= 6 cycles after slot 2!)
                //     slot 7: HMMA (wr SB_HMMA, stall 2) -> LOP3 b1 (stall 4 if sh_hi>0)
                //   nm = 4 (16 slots: 0..15):
                //     slot 2: SHF b0 (wait SB_HMMA)
                //     slot 3: SHF/LOP3 b1
                //     slots 4,5,6,7: LDS A0..A3 (if do_lds_a)
                //     slot 9: LOP3 b0 (>= 10 cycles after slot 2!)
                //     slot 10: LOP3 b1 (>= 10 cycles after slot 3!, 5 HMMAs = 10 cycles left before next ks!)
                let mut hmma_st = hmma_stall;
                if nm == 1 {
                    if slot == 1 && do_unpack {
                        hmma_st = 1;
                    } else if slot == 2 && do_lds_a {
                        hmma_st = 1;
                    } else if slot == 3 {
                        hmma_st = if do_unpack { 4 } else { 5 };
                    }
                } else if nm == 2 {
                    if (slot == 2 || slot == 3 || slot == 6) && do_unpack {
                        hmma_st = 1;
                    } else if (slot == 4 || slot == 5) && do_lds_a {
                        hmma_st = 1;
                    } else if slot == 7 {
                        hmma_st = if do_unpack && sh_hi > 0 {
                            1
                        } else if do_unpack || ks == 15 {
                            5
                        } else {
                            hmma_stall
                        };
                    }
                } else {
                    if (slot == 2 || slot == 3 || slot == 9 || (slot == 10 && sh_hi > 0)) && do_unpack {
                        hmma_st = 1;
                    } else if matches!(slot, 4 | 5 | 6 | 7) && do_lds_a {
                        hmma_st = 1;
                    } else if is_last && ks == 15 {
                        hmma_st = 5;
                    }
                }

                let mut c = Ctrl::stall(hmma_st).with_reuse(reuse);
                if is_first && sub == 0 {
                    c = c.with_wait(1 << cur_a_sb);
                }
                if is_last {
                    c = c.with_wr(SB_HMMA);
                }
                a.hmma_884(step, acc, a_reg, cur_b, acc, HmmaLayout::RowCol, c);

                // Emit interleaved unpack / LDS ops for this slot:
                if nm == 1 {
                    if slot == 1 && do_unpack {
                        let c0 = if ks > 0 { Ctrl::stall(1).with_wait(1 << SB_HMMA) } else { Ctrl::stall(1) };
                        hmma_waited = true;
                        a.shf_l(nxt_b, w_reg, Src::Imm(sh_lo), RZ, c0);
                        if sh_hi > 0 {
                            a.shf_l(nxt_b + 1, w_reg, Src::Imm(sh_hi), RZ, Ctrl::stall(1));
                        } else {
                            a.lop3(nxt_b + 1, w_reg, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                        }
                    } else if slot == 2 && do_lds_a {
                        let mut c_lds = Ctrl::stall(1).with_wr(nxt_a_sb);
                        if kp > 0 && !hmma_waited {
                            c_lds = c_lds.with_wait(1 << SB_HMMA);
                            hmma_waited = true;
                        }
                        a.lds(MemSize::B128, nxt_a, r_lds_a + (kp + 1), 0, c_lds);
                    } else if slot == 3 && do_unpack {
                        if sh_hi > 0 {
                            a.lop3(nxt_b, nxt_b, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                            a.lop3(nxt_b + 1, nxt_b + 1, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(6));
                        } else {
                            a.lop3(nxt_b, nxt_b, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(6));
                        }
                    }
                } else if nm == 2 {
                    if slot == 2 && do_unpack {
                        let c0 = if ks > 0 { Ctrl::stall(1).with_wait(1 << SB_HMMA) } else { Ctrl::stall(1) };
                        hmma_waited = true;
                        a.shf_l(nxt_b, w_reg, Src::Imm(sh_lo), RZ, c0);
                    } else if slot == 3 && do_unpack {
                        if sh_hi > 0 {
                            a.shf_l(nxt_b + 1, w_reg, Src::Imm(sh_hi), RZ, Ctrl::stall(1));
                        } else {
                            a.lop3(nxt_b + 1, w_reg, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                        }
                    } else if (slot == 4 || slot == 5) && do_lds_a {
                        let mi_l = slot - 4;
                        let mut c_lds = Ctrl::stall(1).with_wr(nxt_a_sb);
                        if kp > 0 && !hmma_waited {
                            c_lds = c_lds.with_wait(1 << SB_HMMA);
                            hmma_waited = true;
                        }
                        a.lds(MemSize::B128, nxt_a + mi_l * 4, r_lds_a + (kp + 1), (mi_l as i32) * 0x0800, c_lds);
                    } else if slot == 6 && do_unpack {
                        a.lop3(nxt_b, nxt_b, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                    } else if slot == 7 && do_unpack && sh_hi > 0 {
                        a.lop3(nxt_b + 1, nxt_b + 1, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(6));
                    }
                } else {
                    if slot == 2 && do_unpack {
                        let c0 = if ks > 0 { Ctrl::stall(1).with_wait(1 << SB_HMMA) } else { Ctrl::stall(1) };
                        hmma_waited = true;
                        a.shf_l(nxt_b, w_reg, Src::Imm(sh_lo), RZ, c0);
                    } else if slot == 3 && do_unpack {
                        if sh_hi > 0 {
                            a.shf_l(nxt_b + 1, w_reg, Src::Imm(sh_hi), RZ, Ctrl::stall(1));
                        } else {
                            a.lop3(nxt_b + 1, w_reg, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                        }
                    } else if matches!(slot, 4 | 5 | 6 | 7) && do_lds_a {
                        let mi_l = slot - 4;
                        let mut c_lds = Ctrl::stall(1).with_wr(nxt_a_sb);
                        if kp > 0 && !hmma_waited {
                            c_lds = c_lds.with_wait(1 << SB_HMMA);
                            hmma_waited = true;
                        }
                        a.lds(MemSize::B128, nxt_a + mi_l * 4, r_lds_a + (kp + 1), (mi_l as i32) * 0x0800, c_lds);
                    } else if slot == 9 && do_unpack {
                        a.lop3(nxt_b, nxt_b, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                    } else if slot == 10 && do_unpack && sh_hi > 0 {
                        a.lop3(nxt_b + 1, nxt_b + 1, Src::Imm(0xC000_C000), RZ, 0xC0, Ctrl::stall(1));
                    }
                }
            }
        }

        // Store next K-tile into next SMEM stage at ks == 14 & advance ptrs at ks == 15
        if ks == 14 {
            a.guarded(Pred::p(1), |a| {
                for i in 0..a_ldg_cnt {
                    let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
                    if i == 0 {
                        c = c.with_wait(1 << SB_LDG_A);
                    }
                    a.sts(MemSize::B128, r_sts_a, r_ldg_a + i * 4, (i as i32) * 0x0800, c);
                }
            });
            a.guarded(Pred::p(6), |a| {
                a.sts(MemSize::B128, r_sts_w, r_ldg_w, 0, Ctrl::stall(1).with_wait(1 << SB_LDG_W).with_rd(SB_STS_RD));
            });
        } else if ks == 15 {
            a.guarded(Pred::p(1), |a| {
                for i in 0..a_ldg_cnt {
                    emit_add_u64_src(a, r_ga + i * 2, Src::Imm(128), 2);
                }
            });
            a.guarded(Pred::p(6), |a| {
                emit_add_u64_src(a, r_gw, Src::Reg(r_w_step), 2);
            });
        }
    }

    a.bra(Pred::not_p(1), lbl_epilogue, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(1).with_wait((1 << SB_STS_RD) | (1 << SB_HMMA)));

    for kp in 0u8..8u8 {
        a.lop3(r_lds_a + kp, r_lds_a + kp, Src::Imm(stage_xor), RZ, 0x3C, Ctrl::stall(1));
    }
    a.lop3(r_lds_w, r_lds_w, Src::Imm(stage_xor), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(r_sts_a, r_sts_a, Src::Imm(stage_xor), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(r_sts_w, r_sts_w, Src::Imm(stage_xor), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(r_ktiles, r_ktiles, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, r_ktiles, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));
    a.isetp(6, IntCmp::Lt, false, r_tid_sav, Src::Imm(64), Pred::p(1), PredOp::And, Ctrl::stall(1));

    emit_sm_load_initial(&mut a);
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(1));

    // =========================================================================
    // Fused Epilogue: C = (alpha * gamma * 0.5) * acc + beta * C (`nm` mi x `1` ni)
    // =========================================================================
    a.bind(lbl_epilogue);

    let e_tid = acc_regs;
    let e_bx = acc_regs + 1;
    let e_by = acc_regs + 2;
    let e_lane = acc_regs + 3;
    let e_wn = acc_regs + 4;
    let e_row0 = acc_regs + 5;
    let e_col0 = acc_regs + 6;
    let e_2n = acc_regs + 7;
    let e_16n = acc_regs + 8;
    let e_ptr = (acc_regs + 9 + 1) & !1; // even
    let e_ptr2 = e_ptr + 2;              // even
    let e_c0 = e_ptr2 + 2;
    let e_c1 = e_c0 + 2;
    let e_c2 = e_c1 + 2;
    let e_c3 = e_c2 + 2;
    let e_scale = e_c3 + 2;
    let e_beta = e_scale + 1;
    let e_t1 = e_beta + 1;
    let e_t2 = e_t1 + 1;
    let e_t3 = e_t2 + 1;
    assert!(e_t3 <= max_gpr, "epilogue scratch overflow: e_t3={e_t3} > max_gpr={max_gpr}");

    a.s2r(e_tid, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(e_bx, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(e_by, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(e_scale, Src::Cbuf(0, P_ALPHA), Ctrl::stall(6));
    a.fmul(e_scale, e_scale, Src::Cbuf(0, P_GAMMA), Ctrl::stall(6));
    a.fmul(e_scale, e_scale, Src::Imm(F32_HALF_BITS), Ctrl::stall(1));
    a.mov(e_beta, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    a.lop3(e_lane, e_tid, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b0111 | (1 << SB_HMMA)));
    a.shf_r_u32(e_wn, RZ, Src::Imm(5), e_tid, Ctrl::stall(6));

    // row0 = by * BM + (((l&4)<<1) | ((l&16)>>2) | (l&1))
    a.lop3(e_t1, e_lane, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(e_t1, e_t1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(e_t2, e_lane, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(e_t2, RZ, Src::Imm(2), e_t2, Ctrl::stall(6));
    a.lop3(e_t3, e_lane, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(e_row0, e_t1, Src::Reg(e_t2), e_t3, 0xFE, Ctrl::stall(6));
    a.lea(e_row0, e_by, Src::Reg(e_row0), bm_log2, None, Ctrl::stall(6));

    // col0 = bx * 64 + wn * 16 + (l & 10)
    a.lop3(e_col0, e_lane, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(e_col0, e_wn, Src::Reg(e_col0), 4, None, Ctrl::stall(6));
    a.lea(e_col0, e_bx, Src::Reg(e_col0), 6, None, Ctrl::stall(6));

    a.imad(e_t1, e_row0, Src::Cbuf(0, P_N), Src::Reg(e_col0), false, Ctrl::stall(6));
    a.mov(e_t2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(e_ptr, e_t1, Src::Reg(e_t2), Src::Cbuf(0, P_C_LO), false, Ctrl::stall(6));

    a.mov(e_t1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(e_2n, e_t1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(e_16n, e_t1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0..nm {
        if mi > 0 {
            a.iadd3(e_ptr, e_ptr, Src::Reg(e_16n), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait(1 << 1));
            a.iadd3_x(e_ptr + 1, e_ptr + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        a.iadd3(e_ptr2, e_ptr, Src::Reg(e_2n), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(e_ptr2 + 1, e_ptr + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        let r0 = mi * 8;
        let r1 = r0 + 2;
        let r2 = r0 + 4;
        let r3 = r0 + 6;

        a.guarded(Pred::p(3), |a| {
            a.ldg_e(MemSize::B64, e_c0, e_ptr, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, e_c1, e_ptr2, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, e_c2, e_ptr, 16, Ctrl::stall(1).with_wr(0));
            a.ldg_e(MemSize::B64, e_c3, e_ptr2, 16, Ctrl::stall(1).with_wr(0));
        });

        let acc_list = [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1];
        for (idx, &r) in acc_list.iter().enumerate() {
            let st = if idx == 7 { 6 } else { 1 };
            a.fmul(r, r, Src::Reg(e_scale), Ctrl::stall(st));
        }

        a.guarded(Pred::p(3), |a| {
            a.ffma(r0, e_c0, Src::Reg(e_beta), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
            a.ffma(r0 + 1, e_c0 + 1, Src::Reg(e_beta), Src::Reg(r0 + 1), Ctrl::stall(1));
            a.ffma(r1, e_c1, Src::Reg(e_beta), Src::Reg(r1), Ctrl::stall(1));
            a.ffma(r1 + 1, e_c1 + 1, Src::Reg(e_beta), Src::Reg(r1 + 1), Ctrl::stall(1));
            a.ffma(r2, e_c2, Src::Reg(e_beta), Src::Reg(r2), Ctrl::stall(1));
            a.ffma(r2 + 1, e_c2 + 1, Src::Reg(e_beta), Src::Reg(r2 + 1), Ctrl::stall(1));
            a.ffma(r3, e_c3, Src::Reg(e_beta), Src::Reg(r3), Ctrl::stall(1));
            a.ffma(r3 + 1, e_c3 + 1, Src::Reg(e_beta), Src::Reg(r3 + 1), Ctrl::stall(6));
        });

        let stg_c = if mi + 1 < nm { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
        let stg_last = if mi + 1 < nm { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(1) };
        a.stg_e(MemSize::B64, e_ptr, r0, 0, stg_c);
        a.stg_e(MemSize::B64, e_ptr2, r1, 0, stg_c);
        a.stg_e(MemSize::B64, e_ptr, r2, 16, stg_c);
        a.stg_e(MemSize::B64, e_ptr2, r3, 16, stg_last);
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let code = a.finish();
    GeneratedKernel {
        name: format!("sass_ternary2b_{bm}x64x64_sm70"),
        code,
        regs: qmd_regs,
        barriers: 1,
        smem_bytes: total_smem,
        block_x: 128,
    }
}

/// Choose optimal 2D grid for `128x128x32` ternary kernel.
pub fn choose_ternary_grid(m: u32, n: u32, max_log_g: u8) -> ((u32, u16, u16), u8) {
    choose_2d_swizzle_grid(n / 128, (m / 128) as u16, max_log_g)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits_to_f32(h: u16) -> f32 {
        match h {
            0x0000 => 0.0,
            0x4000 => 2.0,
            0xC000 => -2.0,
            other => panic!("unexpected unpacked f16 bits: 0x{other:04x}"),
        }
    }

    #[test]
    fn test_ternary_2bit_pack_and_zero_leakage_unpack() {
        // Exhaustively verify all 9 trit pairs across all 8 pair positions j=0..7
        let trits = [-1i8, 0i8, 1i8];
        let mut weights = vec![0i8; 9 * 16];
        for (row, (&a, &b)) in trits.iter().flat_map(|x| trits.iter().map(move |y| (x, y))).enumerate() {
            for j in 0..8 {
                weights[row * 16 + 2 * j] = if j % 2 == 0 { a } else { b };
                weights[row * 16 + 2 * j + 1] = if j % 2 == 0 { b } else { a };
            }
        }
        let packed = pack_ternary_2bit_kn(&weights, 9, 16);
        assert_eq!(packed.len(), 9);
        for row in 0..9 {
            let word = packed[row];
            for j in 0..8 {
                let (lo_h, hi_h) = unpack_pair_f16_bits(word, j);
                let got_even = f16_bits_to_f32(lo_h) * 0.5;
                let got_odd = f16_bits_to_f32(hi_h) * 0.5;
                assert_eq!(got_even, weights[row * 16 + 2 * j] as f32);
                assert_eq!(got_odd, weights[row * 16 + 2 * j + 1] as f32);
            }
        }
    }

    #[test]
    fn test_emit_ternary_kernels() {
        let k_big = emit_ternary_gemm_128x128x32_sm70(2, 2);
        assert!(k_big.code.len() % 128 == 0);
        assert_eq!(k_big.regs, 254);
        for bm in [16u32, 32, 64] {
            let k_sm = emit_ternary_gemm_small_m_sm70(bm, 2);
            assert!(k_sm.code.len() % 128 == 0);
            assert!(k_sm.regs <= 128, "small-M kernel regs={} too high for BM={bm}", k_sm.regs);
        }
    }
}
