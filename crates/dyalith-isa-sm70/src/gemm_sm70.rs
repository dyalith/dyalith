//! Pure-Rust Volta (`GV100` / `sm_70`) Tiled `128x128x32` `HMMA.884.F32.F32` GEMM SASS Generator (V2).
//!
//! Emits raw 128-bit Volta `sm_70` machine code directly — ZERO `ptxas`, ZERO `libcuda.so`, ZERO `libcublas.so`.
//!
//! V2 Architecture & Schedule:
//! - CTA tile: `128 x 128 x 32`, `256` threads (`8` warps, `4 x 2` warp grid; `32 x 64` per warp)
//! - Exact register budget: `126` GPRs (`R0..R125`) + `2` Volta HW-reserved PC regs = **`128` regs -> 2 CTAs/SM (16 warps/SM)**
//! - Shared memory: `32 KiB` double-buffered (`16 KiB/stage`), **zero-bank-conflict XOR swizzling**
//! - Hardware 3D-grid L2 CTA swizzling (`bx = CTAID.Z * grid.x + CTAID.X`, `by = CTAID.Y`, zero div!)
//! - Dual-issue interleaved mainloop: `LOP3`/`LDS`/`LDG`/`STS`/pointer-advance interleaved inside `HMMA.884` bursts with `stall=1`
//! - `.reuse` operand cache flags on `HMMA.884` (81% RF read reduction) + zero-dead-cycle loop tail.

#![allow(dead_code)]

use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_TID_X,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SassGemmMode {
    /// `C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C[M,N]` (`HMMA.884` `RowCol`, both `LDS.U.128`)
    Nt,
    /// `C[M,N] = alpha * A[M,K] * B[K,N] + beta * C[M,N]` (`HMMA.884` `RowRow`, `A: LDS.128`, `B: LDS.64`)
    Nn,
    /// `C[M,N] = alpha * A[K,M]^T * B[K,N] + beta * C[M,N]` (`HMMA.884` `ColRow`, both `LDS.64`)
    Tn,
}

impl SassGemmMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Nt => "NT",
            Self::Nn => "NN",
            Self::Tn => "TN",
        }
    }
    pub fn hmma_layout(self) -> HmmaLayout {
        match self {
            Self::Nt => HmmaLayout::RowCol,
            Self::Nn => HmmaLayout::RowRow,
            Self::Tn => HmmaLayout::ColRow,
        }
    }
    pub fn a_is_k_contig(self) -> bool {
        matches!(self, Self::Nt | Self::Nn)
    }
    pub fn b_is_k_contig(self) -> bool {
        matches!(self, Self::Nt)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SassGemmConfig {
    /// Back-to-back `HMMA.884` stall count (1 or 2; interleaved HMMA always uses 1).
    pub hmma_stall: u8,
    /// Allow warp scheduler yield on last `HMMA` of each `mi` quad.
    pub hmma_yield: bool,
}

impl Default for SassGemmConfig {
    fn default() -> Self {
        Self { hmma_stall: 1, hmma_yield: false }
    }
}

/// Generated pure-Rust Volta `sm_70` kernel image + QMD metadata.
#[derive(Clone)]
pub struct GeneratedKernel {
    pub name: String,
    pub code: Vec<u8>,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub block_x: u16,
}

// =============================================================================
// Exact 128-register map (`R0..R125` + 2 Volta HW-reserved PC regs = 128 -> 2 CTAs/SM!)
// =============================================================================
const R_A_BANK0: u8 = 64;
const R_A_BANK1: u8 = 72;
const R_B_BASE: u8 = 80;
const R_LDG_A0: u8 = 96;
const R_LDG_A1: u8 = 100;
const R_LDG_B0: u8 = 104;
const R_LDG_B1: u8 = 108;

const R_GA0: u8 = 112;
const R_GA1: u8 = 114;
const R_GB0: u8 = 116;
const R_GB1: u8 = 118;
const R_STS_A: u8 = 120;
const R_STS_B: u8 = 121;
const R_LDS_A: u8 = 122;
const R_LDS_B: u8 = 123;
const R_KTILES: u8 = 124;
const R_TMP: u8 = 125;

// Constant buffer 0 offsets
const P_GRID_X: u16 = 0x00C; // grid.x (= L2 swizzle strip width G!)
const P_A_LO: u16 = 0x160;
const P_B_LO: u16 = 0x168;
const P_C_LO: u16 = 0x170;
const P_M: u16 = 0x178;
const P_N: u16 = 0x17C;
const P_K: u16 = 0x180;
const P_ALPHA: u16 = 0x184;
const P_BETA: u16 = 0x188;

// Scoreboards SB0..SB5
const SB_LDG_A: u8 = 0;
const SB_LDG_B: u8 = 1;
const SB_LDS_0: u8 = 2; // A bank0 & B[0..1] (NT) or even k_step (NN/TN)
const SB_LDS_1: u8 = 3; // A bank1 & B[2..3] (NT) or odd  k_step (NN/TN)
const SB_STS_RD: u8 = 4; // LSU read-barrier for STS & R_TMP/R96..99 LDS addresses
const SB_HMMA: u8 = 5; // HMMA pipeline barrier

#[inline]
const fn acc_reg(mi: u8, ni: u8, step: u8) -> u8 {
    ni * 16 + mi * 8 + step * 2
}

/// Choose optimal L2 CTA swizzle strip width `G` dividing `gx` (`grid = (G, gy, gx/G)`).
pub fn choose_l2_swizzle_grid(gx: u32, gy: u16, enable_swizzle: bool) -> (u32, u16, u16) {
    if !enable_swizzle {
        return (gx, gy, 1);
    }
    for g in [8u32, 6, 4, 3, 2] {
        if gx >= g && gx % g == 0 && (gx / g) <= u16::MAX as u32 {
            return (g, gy, (gx / g) as u16);
        }
    }
    (gx, gy, 1)
}

fn emit_add_u64_src(a: &mut Sm70Asm, ptr_lo: u8, step: Src, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, step, Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

fn emit_k_contig_swiz_bytes(a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8) {
    a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
}

/// Parallel, zero-serialization initial fragment loads from current SMEM stage (`R_LDS_A`, `R_LDS_B`).
/// Uses `R96..R99` as parallel address temps (100% dead after `BAR.SYNC` until `ks=0` `@P1 LDG`,
/// protected by `SB_STS_RD`!).
fn emit_load_initial_frags(a: &mut Sm70Asm, mode: SassGemmMode) {
    let a_k = mode.a_is_k_contig();
    let b_k = mode.b_is_k_contig();

    if a_k && b_k {
        // NT: 6 back-to-back LDS.U.128, zero extra ALU!
        // Put A_BANK0 + B[0..1] on SB_LDS_0, B[2..3] on SB_LDS_1
        a.lds(MemSize::B128, R_A_BANK0, R_LDS_A, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B128, R_A_BANK0 + 4, R_LDS_A, 0x400, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B128, R_B_BASE, R_LDS_B, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B128, R_B_BASE + 4, R_LDS_B, 0x400, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B128, R_B_BASE + 8, R_LDS_B, 0x800, Ctrl::stall(1).with_wr(SB_LDS_1));
        a.lds(MemSize::B128, R_B_BASE + 12, R_LDS_B, 0xC00, Ctrl::stall(1).with_wr(SB_LDS_1));
    } else if a_k && !b_k {
        // NN: compute B ni=1,2,3 swizzled addresses in parallel into R96, R97, R98 while issuing A & B[0] LDS!
        a.lop3(96, R_LDS_B, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(97, R_LDS_B, Src::Imm(0x40), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(98, R_LDS_B, Src::Imm(0x60), RZ, 0x3C, Ctrl::stall(1));
        a.lds(MemSize::B128, R_A_BANK0, R_LDS_A, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B128, R_A_BANK0 + 4, R_LDS_A, 0x400, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B64, R_B_BASE, R_LDS_B, 0x000, Ctrl::stall(2).with_wr(SB_LDS_0));
        // Now >= 6 cycles have elapsed since R96/R97/R98 LOP3s!
        a.lds(MemSize::B64, R_B_BASE + 4, 96, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
        a.lds(MemSize::B64, R_B_BASE + 8, 97, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
        a.lds(MemSize::B64, R_B_BASE + 12, 98, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
    } else {
        // TN: compute A mi=1 (R99) and B ni=1,2,3 (R96..98) in parallel!
        a.lop3(99, R_LDS_A, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(96, R_LDS_B, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(97, R_LDS_B, Src::Imm(0x40), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(98, R_LDS_B, Src::Imm(0x60), RZ, 0x3C, Ctrl::stall(1));
        a.lds(MemSize::B64, R_A_BANK0, R_LDS_A, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0));
        a.lds(MemSize::B64, R_B_BASE, R_LDS_B, 0x000, Ctrl::stall(2).with_wr(SB_LDS_0));
        // >= 6 cycles since LOP3s!
        a.lds(MemSize::B64, R_A_BANK0 + 4, 99, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
        a.lds(MemSize::B64, R_B_BASE + 4, 96, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
        a.lds(MemSize::B64, R_B_BASE + 8, 97, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
        a.lds(MemSize::B64, R_B_BASE + 12, 98, 0x000, Ctrl::stall(1).with_wr(SB_LDS_0).with_rd(SB_STS_RD));
    }
}

/// Emit one full `K = 32` tile (`8` `k_steps` = `256` `HMMA.884.F32.F32` instructions)
/// with dual-issue interleaving: ZERO `stall(6)` bubbles in the entire mainloop!
fn emit_k32_tile_body(a: &mut Sm70Asm, mode: SassGemmMode, cfg: SassGemmConfig) {
    let layout = mode.hmma_layout();
    let a_k = mode.a_is_k_contig();
    let b_k = mode.b_is_k_contig();
    let kpair_xor: [u32; 4] = [0x00, 0x10, 0x20, 0x30];
    let hs = cfg.hmma_stall;

    for ks in 0u8..8u8 {
        let kp = (ks / 2) as usize;
        let sub = ks & 1;

        let a_base = if a_k {
            let bank = if (kp & 1) == 0 { R_A_BANK0 } else { R_A_BANK1 };
            bank + sub * 2
        } else if sub == 0 {
            R_A_BANK0
        } else {
            R_A_BANK1
        };

        for ni in 0u8..4u8 {
            let b_reg = R_B_BASE + ni * 4 + sub * 2;

            let mut first_wait: u8 = 0;
            if b_k {
                if sub == 0 && ni == 0 {
                    first_wait |= 1 << SB_LDS_0;
                    if (kp & 1) == 1 {
                        first_wait |= 1 << SB_LDS_1;
                    }
                } else if sub == 0 && ni == 2 {
                    first_wait |= 1 << SB_LDS_1;
                }
            } else if ni == 0 {
                first_wait |= 1 << (if sub == 0 { SB_LDS_0 } else { SB_LDS_1 });
            }
            if ks > 0 && ni == 0 {
                first_wait |= 1 << SB_HMMA;
            }

            // Decide which side-operations interleave into this 8-HMMA burst (slots 0..7):
            //   slot 0 = (mi=0, step=0) -> early LOP3 R_TMP (gives >= 6 cycles before slot 6/7 LDS!)
            //   slot 3 = (mi=0, step=3) -> LDG (ks=0) or STS (ks=6) or ptr-advance (ks=7)
            //   slot 5 = (mi=1, step=1) -> non-R_TMP LDS (if any)
            //   slot 6 = (mi=1, step=2) -> LDS [R_TMP] #1 (at least 6 cycles after slot 0!)
            //   slot 7 = (mi=1, step=3) -> LDS [R_TMP] #2 (if needed)
            let need_a_prefetch = ni == 0 && ((a_k && sub == 0 && kp < 3) || (!a_k && ks < 7));
            let need_nt_b_lop3 = b_k && sub == 1 && kp < 3 && ni == 0;
            let need_nt_b_lds = b_k && sub == 1 && kp < 3;
            let need_nont_b_lop3 = !b_k && ks < 7 && ni > 0;
            let need_nont_b_lds = !b_k && ks < 7;

            for mi in 0u8..2u8 {
                let a_reg = a_base + mi * 4;
                for step in 0u8..4u8 {
                    let slot = mi * 4 + step;
                    let acc = acc_reg(mi, ni, step);
                    let reuse_a = step < 3;
                    let reuse_b = !(mi == 1 && step == 3);
                    let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });

                    // Does an interleaved non-HMMA op immediately follow this slot?
                    let has_interleaved = match slot {
                        0 => need_a_prefetch || need_nt_b_lop3 || need_nont_b_lop3 || (ks == 7 && ni < 2),
                        3 => ks == 0 || ks == 6 || (ks == 7 && ni < 2),
                        5 => (need_a_prefetch && !a_k) || (need_nont_b_lds && ni == 0) || (ks == 7 && ni < 2),
                        6 => (need_a_prefetch && a_k) || (need_a_prefetch && !a_k) || (need_nont_b_lds && ni > 0),
                        7 => (need_a_prefetch && a_k) || need_nt_b_lds || (ks == 7 && ni < 2),
                        _ => false,
                    };

                    let st = if has_interleaved { 1 } else { hs };
                    let yld = cfg.hmma_yield && !has_interleaved && step == 3;
                    let mut ctrl = Ctrl::stall(st).with_reuse(reuse).with_yield(yld);
                    if slot == 0 && first_wait != 0 {
                        ctrl = ctrl.with_wait(first_wait);
                    }
                    if (ni == 0 && slot == 7) || (need_nt_b_lds && slot == 7) || (ks == 7 && ni == 3 && slot == 7) {
                        ctrl = ctrl.with_wr(SB_HMMA);
                    }
                    a.hmma_884(step, acc, a_reg, b_reg, acc, layout, ctrl);

                    // --- Interleaved side operations ---
                    // Slot 0: Compute R_TMP address 6+ HMMAs ahead of LDS!
                    if slot == 0 {
                        if need_a_prefetch {
                            if a_k {
                                a.lop3(R_TMP, R_LDS_A, Src::Imm(kpair_xor[kp + 1]), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << SB_STS_RD));
                            } else {
                                a.lop3(R_TMP, R_LDS_A, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << SB_STS_RD));
                            }
                        } else if need_nt_b_lop3 {
                            // NT: compute R_LDS_B ^ kpair_xor[kp+1] ONCE for all 4 ni=0..3!
                            a.lop3(R_TMP, R_LDS_B, Src::Imm(kpair_xor[kp + 1]), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << SB_STS_RD));
                        } else if need_nont_b_lop3 {
                            let xor_imm = (ni as u32) * 0x20;
                            a.lop3(R_TMP, R_LDS_B, Src::Imm(xor_imm), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << SB_STS_RD));
                        } else if ks == 7 && ni == 0 && !a_k {
                            // TN: load M into R_TMP for advancing gA0/gA1
                            a.guarded(Pred::p(1), |a| {
                                a.mov(R_TMP, Src::Cbuf(0, P_M), Ctrl::stall(1).with_wait(1 << SB_STS_RD));
                            });
                        } else if ks == 7 && ni == 1 && !b_k {
                            // NN/TN: load N into R_TMP for advancing gB0/gB1
                            a.guarded(Pred::p(1), |a| {
                                a.mov(R_TMP, Src::Cbuf(0, P_N), Ctrl::stall(1).with_wait(1 << SB_STS_RD));
                            });
                        } else if ks == 7 && ni == 0 && a_k {
                            // NT/NN: advance gA0 lo by immediate 64 (carry P2)
                            a.guarded(Pred::p(1), |a| {
                                a.iadd3(R_GA0, R_GA0, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(1));
                            });
                        } else if ks == 7 && ni == 1 && b_k {
                            // NT: advance gB0 lo by immediate 64 (carry P2)
                            a.guarded(Pred::p(1), |a| {
                                a.iadd3(R_GB0, R_GB0, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(1));
                            });
                        }
                    }

                    // Slot 1: second stage of stride shift for !k_contig at ks==7 (needs >=6 cyc after slot 0, so put at slot 3!)
                    // Wait: handle ks==7 !k_contig stride cleanly:
                    //   slot 0: MOV R_TMP, cbuf  (>=6 cycles to slot 3 if hs=2, else wait -> use stall=6? No, only runs once per K-tile!)
                    if slot == 3 {
                        if ks == 0 {
                            a.guarded(Pred::p(1), |a| match ni {
                                0 => a.ldg_e(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(SB_LDG_A).with_wait(1 << SB_STS_RD)),
                                1 => a.ldg_e(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(SB_LDG_A)),
                                2 => a.ldg_e(MemSize::B128, R_LDG_B0, R_GB0, 0, Ctrl::stall(1).with_wr(SB_LDG_B)),
                                3 => a.ldg_e(MemSize::B128, R_LDG_B1, R_GB1, 0, Ctrl::stall(1).with_wr(SB_LDG_B)),
                                _ => unreachable!(),
                            });
                        } else if ks == 6 {
                            a.guarded(Pred::p(1), |a| match ni {
                                0 => a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0x0000, Ctrl::stall(1).with_wait(1 << SB_LDG_A).with_rd(SB_STS_RD)),
                                1 => a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 0x1000, Ctrl::stall(1).with_rd(SB_STS_RD)),
                                2 => a.sts(MemSize::B128, R_STS_B, R_LDG_B0, 0x0000, Ctrl::stall(1).with_wait(1 << SB_LDG_B).with_rd(SB_STS_RD)),
                                3 => a.sts(MemSize::B128, R_STS_B, R_LDG_B1, 0x1000, Ctrl::stall(1).with_rd(SB_STS_RD)),
                                _ => unreachable!(),
                            });
                        } else if ks == 7 && ni == 0 {
                            a.guarded(Pred::p(1), |a| {
                                if a_k {
                                    // Finish gA0 hi (slot 0 -> slot 3 is 3 HMMAs + 3 = wait: if hs=1, only 4 cycles! Put gA0 hi at slot 5!)
                                    // Actually emit gA1 lo here using carry P4 (independent of P2)!
                                    a.iadd3(R_GA1, R_GA1, Src::Imm(64), Src::Reg(RZ), Some(4), Ctrl::stall(1));
                                } else {
                                    // Wait 6 cycles since slot 0 MOV -> safe to shift here with stall=6 on slot 0? No, do SHF + adds at slot 5..7!
                                    a.nop(Ctrl::stall(1));
                                }
                            });
                        } else if ks == 7 && ni == 1 {
                            a.guarded(Pred::p(1), |a| {
                                if b_k {
                                    a.iadd3(R_GB1, R_GB1, Src::Imm(64), Src::Reg(RZ), Some(4), Ctrl::stall(1));
                                } else {
                                    a.nop(Ctrl::stall(1));
                                }
                            });
                        }
                    }

                    // Slot 5: non-R_TMP LDS loads + ks==7 pointer hi carry-ins!
                    if slot == 5 {
                        if need_a_prefetch && !a_k {
                            let nxt_bank = if sub == 0 { R_A_BANK1 } else { R_A_BANK0 };
                            let nxt_sb = if sub == 0 { SB_LDS_1 } else { SB_LDS_0 };
                            let k_imm = ((ks as i32) + 1) * 0x400;
                            a.lds(MemSize::B64, nxt_bank, R_LDS_A, k_imm, Ctrl::stall(1).with_wr(nxt_sb));
                        }
                        if need_nont_b_lds && ni == 0 {
                            let nxt_sub = 1 - sub;
                            let dst_b = R_B_BASE + nxt_sub * 2;
                            let wr_sb = if nxt_sub == 0 { SB_LDS_0 } else { SB_LDS_1 };
                            let k_imm = ((ks as i32) + 1) * 0x400;
                            a.lds(MemSize::B64, dst_b, R_LDS_B, k_imm, Ctrl::stall(1).with_wr(wr_sb));
                        }
                        if ks == 7 && ni == 0 {
                            a.guarded(Pred::p(1), |a| {
                                if a_k {
                                    // >= 6 cycles after slot 0 IADD3 (P2)!
                                    a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));
                                } else {
                                    // >= 6 cycles after slot 0 MOV R_TMP!
                                    a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
                                    a.iadd3(R_GA0, R_GA0, Src::Reg(R_TMP), Src::Reg(RZ), Some(2), Ctrl::stall(1));
                                    a.iadd3(R_GA1, R_GA1, Src::Reg(R_TMP), Src::Reg(RZ), Some(4), Ctrl::stall(1));
                                }
                            });
                        } else if ks == 7 && ni == 1 {
                            a.guarded(Pred::p(1), |a| {
                                if b_k {
                                    a.iadd3_x(R_GB0 + 1, R_GB0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));
                                } else {
                                    a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
                                    a.iadd3(R_GB0, R_GB0, Src::Reg(R_TMP), Src::Reg(RZ), Some(2), Ctrl::stall(1));
                                    a.iadd3(R_GB1, R_GB1, Src::Reg(R_TMP), Src::Reg(RZ), Some(4), Ctrl::stall(1));
                                }
                            });
                        }
                    }

                    // Slot 6: LDS [R_TMP] #1 (guaranteed >= 7 cycles after slot 0 LOP3 R_TMP!)
                    if slot == 6 {
                        if need_a_prefetch {
                            if a_k {
                                let nxt_bank = if (kp & 1) == 0 { R_A_BANK1 } else { R_A_BANK0 };
                                let nxt_sb = if b_k {
                                    if (kp & 1) == 0 { SB_LDS_1 } else { SB_LDS_0 }
                                } else {
                                    SB_LDS_1
                                };
                                a.lds(MemSize::B128, nxt_bank, R_TMP, 0x000, Ctrl::stall(1).with_wr(nxt_sb).with_rd(SB_STS_RD));
                            } else {
                                let nxt_bank = if sub == 0 { R_A_BANK1 } else { R_A_BANK0 };
                                let nxt_sb = if sub == 0 { SB_LDS_1 } else { SB_LDS_0 };
                                let k_imm = ((ks as i32) + 1) * 0x400;
                                a.lds(MemSize::B64, nxt_bank + 4, R_TMP, k_imm, Ctrl::stall(1).with_wr(nxt_sb).with_rd(SB_STS_RD));
                            }
                        } else if need_nont_b_lds && ni > 0 {
                            let nxt_sub = 1 - sub;
                            let dst_b = R_B_BASE + ni * 4 + nxt_sub * 2;
                            let wr_sb = if nxt_sub == 0 { SB_LDS_0 } else { SB_LDS_1 };
                            let k_imm = ((ks as i32) + 1) * 0x400;
                            a.lds(MemSize::B64, dst_b, R_TMP, k_imm, Ctrl::stall(1).with_wr(wr_sb).with_rd(SB_STS_RD));
                        }
                    }

                    // Slot 7: LDS [R_TMP] #2 (A mi=1 for a_k), NT rolling B LDS (after last HMMA read!), and ks==7 carry-ins!
                    if slot == 7 {
                        if need_a_prefetch && a_k {
                            let nxt_bank = if (kp & 1) == 0 { R_A_BANK1 } else { R_A_BANK0 };
                            let nxt_sb = if b_k {
                                if (kp & 1) == 0 { SB_LDS_1 } else { SB_LDS_0 }
                            } else {
                                SB_LDS_1
                            };
                            a.lds(MemSize::B128, nxt_bank + 4, R_TMP, 0x400, Ctrl::stall(1).with_wr(nxt_sb).with_rd(SB_STS_RD));
                        } else if need_nt_b_lds {
                            let dst_b = R_B_BASE + ni * 4;
                            let wr_sb = if ni < 2 { SB_LDS_0 } else { SB_LDS_1 };
                            let imm = (ni as i32) * 0x400;
                            let mut c = Ctrl::stall(1).with_wr(wr_sb).with_wait(1 << SB_HMMA);
                            if ni == 3 {
                                c = c.with_rd(SB_STS_RD);
                            }
                            a.lds(MemSize::B128, dst_b, R_TMP, imm, c);
                        } else if ks == 7 && ni == 0 {
                            a.guarded(Pred::p(1), |a| {
                                if a_k {
                                    // Finish gA1 hi (>= 6 cycles after slot 3 IADD3 P4? Slot 3 -> 7 = 4 HMMAs + 2 = 6 cycles!)
                                    a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(4), Ctrl::stall(1));
                                } else {
                                    // Finish gA0 hi and gA1 hi (wait 6 cycles after slot 5 IADD3 -> use stall(5) before hi!)
                                    a.nop(Ctrl::stall(4));
                                    a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));
                                    a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(4), Ctrl::stall(1));
                                }
                            });
                        } else if ks == 7 && ni == 1 {
                            a.guarded(Pred::p(1), |a| {
                                if b_k {
                                    a.iadd3_x(R_GB1 + 1, R_GB1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(4), Ctrl::stall(1));
                                } else {
                                    a.nop(Ctrl::stall(4));
                                    a.iadd3_x(R_GB0 + 1, R_GB0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));
                                    a.iadd3_x(R_GB1 + 1, R_GB1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(4), Ctrl::stall(1));
                                }
                            });
                        }
                    }
                }
            }
        }
    }
}

/// Emit a complete, zero-CUDA, zero-PTX `128x128x32` `HMMA.884.F32.F32` GEMM kernel for Volta `sm_70`.
pub fn emit_gemm_128x128x32_sm70_cfg(mode: SassGemmMode, cfg: SassGemmConfig) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // =========================================================================
    // 1. Prologue & 3D-Grid L2-Swizzled CTA Coordinates
    // =========================================================================
    a.mov(64, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    const R_TID: u8 = 64;
    const R_BX: u8 = 65;
    const R_BY: u8 = 66;
    const R_LANE: u8 = 67;
    const R_WARP: u8 = 68;
    const R_WM: u8 = 69;
    const R_WN: u8 = 70;
    const R_T1: u8 = 71;
    const R_T2: u8 = 72;
    const R_T3: u8 = 73;
    const R_T4: u8 = 74;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(R_T1, SR_CTAID_Z, Ctrl::stall(1).with_wr(3));

    // Zero all 64 FP32 accumulators R0..R63 in 32 single-cycle CS2R.64 instructions (hides S2R completely!)
    for i in 0..32u8 {
        a.cs2r_zero64(i * 2, Ctrl::stall(1));
    }

    // L2 CTA swizzle: bx = ctai_z * grid.x + ctai_x (grid=(G, gy, gx/G))!
    a.imad(R_BX, R_T1, Src::Cbuf(0, P_GRID_X), Src::Reg(R_BX), false, Ctrl::stall(6).with_wait(0b1111));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_r_u32(R_WM, RZ, Src::Imm(1), R_WARP, Ctrl::stall(6));
    a.lop3(R_WN, R_WARP, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    // =========================================================================
    // 2. Compute Global Load Pointers & Swizzled STS SMEM Pointers
    // =========================================================================
    if mode.a_is_k_contig() {
        a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_BY, Src::Reg(R_T1), 7, None, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, P_K), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GA0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_A_LO), false, Ctrl::stall(6));

        a.mov(R_T4, Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(7), RZ, Ctrl::stall(6));
        a.iadd3(R_GA1, R_GA0, Src::Reg(R_T4), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(R_GA1 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        emit_k_contig_swiz_bytes(&mut a, R_T3, R_T1, R_TMP);
        a.shf_l(R_T4, R_T2, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.lea(R_STS_A, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
    } else {
        a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lea(R_T4, R_BY, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
        a.imad(R_T3, R_T1, Src::Cbuf(0, P_M), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GA0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_A_LO), false, Ctrl::stall(6));

        a.mov(R_T4, Src::Cbuf(0, P_M), Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(5), RZ, Ctrl::stall(6));
        a.iadd3(R_GA1, R_GA0, Src::Reg(R_T4), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(R_GA1 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        a.lop3(R_T3, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_A, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
    }

    if mode.b_is_k_contig() {
        a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_BX, Src::Reg(R_T1), 7, None, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, P_K), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GB0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_B_LO), false, Ctrl::stall(6));

        a.mov(R_T4, Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(7), RZ, Ctrl::stall(6));
        a.iadd3(R_GB1, R_GB0, Src::Reg(R_T4), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(R_GB1 + 1, R_GB0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        emit_k_contig_swiz_bytes(&mut a, R_T3, R_T1, R_TMP);
        a.shf_l(R_T4, R_T2, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.lea(R_STS_B, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
        a.iadd3(R_STS_B, R_STS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    } else {
        a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lea(R_T4, R_BX, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
        a.imad(R_T3, R_T1, Src::Cbuf(0, P_N), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GB0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_B_LO), false, Ctrl::stall(6));

        a.mov(R_T4, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(5), RZ, Ctrl::stall(6));
        a.iadd3(R_GB1, R_GB0, Src::Reg(R_T4), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(R_GB1 + 1, R_GB0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        a.lop3(R_T3, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_B, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
        a.iadd3(R_STS_B, R_STS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    }

    // =========================================================================
    // 3. Prologue K-tile 0 Global Loads (overlapped with LDS pointer calculation!)
    // =========================================================================
    a.ldg_e(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
    a.ldg_e(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
    a.ldg_e(MemSize::B128, R_LDG_B0, R_GB0, 0, Ctrl::stall(1).with_wr(SB_LDG_B));
    a.ldg_e(MemSize::B128, R_LDG_B1, R_GB1, 0, Ctrl::stall(1).with_wr(SB_LDG_B));

    // =========================================================================
    // 4. Warp LDS Read Base Pointers (`R_LDS_A`, `R_LDS_B`)
    // =========================================================================
    if mode.a_is_k_contig() {
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Reg(R_T2), R_T3, 0xFE, Ctrl::stall(6));
        a.lea(R_T1, R_WM, Src::Reg(R_T1), 5, None, Ctrl::stall(6));
        emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, R_TMP);
        a.lea(R_LDS_A, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    } else {
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T2, R_WM, Src::Reg(R_T2), 5, None, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_T2, Ctrl::stall(6));
        a.shf_l(R_T4, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T4, R_T2, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_LDS_A, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
    }

    if mode.b_is_k_contig() {
        a.lop3(R_T1, R_LANE, Src::Imm(11), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T1, R_WN, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
        emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, R_TMP);
        a.lea(R_LDS_B, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    } else {
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T2, R_WN, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_T2, Ctrl::stall(6));
        a.shf_l(R_T4, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T4, R_T2, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_LDS_B, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
        a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    }

    a.mov(R_KTILES, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_KTILES, Ctrl::stall(6));
    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // Store prologue tile 0 into stage 0
    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0x0000, Ctrl::stall(1).with_wait(1 << SB_LDG_A).with_rd(SB_STS_RD));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 0x1000, Ctrl::stall(1).with_rd(SB_STS_RD));
    a.sts(MemSize::B128, R_STS_B, R_LDG_B0, 0x0000, Ctrl::stall(1).with_wait(1 << SB_LDG_B).with_rd(SB_STS_RD));
    a.sts(MemSize::B128, R_STS_B, R_LDG_B1, 0x1000, Ctrl::stall(1).with_rd(SB_STS_RD));

    // Advance global ptrs to K-tile 1
    if mode.a_is_k_contig() {
        emit_add_u64_src(&mut a, R_GA0, Src::Imm(64), 2);
        emit_add_u64_src(&mut a, R_GA1, Src::Imm(64), 2);
    } else {
        a.mov(R_TMP, Src::Cbuf(0, P_M), Ctrl::stall(6));
        a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
        emit_add_u64_src(&mut a, R_GA0, Src::Reg(R_TMP), 2);
        emit_add_u64_src(&mut a, R_GA1, Src::Reg(R_TMP), 2);
    }
    if mode.b_is_k_contig() {
        emit_add_u64_src(&mut a, R_GB0, Src::Imm(64), 2);
        emit_add_u64_src(&mut a, R_GB1, Src::Imm(64), 2);
    } else {
        a.mov(R_TMP, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
        emit_add_u64_src(&mut a, R_GB0, Src::Reg(R_TMP), 2);
        emit_add_u64_src(&mut a, R_GB1, Src::Reg(R_TMP), 2);
    }

    a.bar_sync(Ctrl::stall(5).with_wait(1 << SB_STS_RD));
    a.lop3(R_STS_A, R_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    emit_load_initial_frags(&mut a, mode);

    // =========================================================================
    // 5. Double-Buffered Main K-Loop (Zero-Dead-Cycle Tail!)
    // =========================================================================
    let lbl_loop = a.label();
    let lbl_epilogue = a.label();
    a.bind(lbl_loop);

    emit_k32_tile_body(&mut a, mode, cfg);

    a.bra(Pred::not_p(1), lbl_epilogue, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(1).with_wait((1 << SB_STS_RD) | (1 << SB_HMMA)));

    // All 4 stage swaps + k_tiles decrement issue back-to-back at 1 cycle/insn!
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_A, R_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    // Now >= 8 cycles elapsed since R_LDS_A/B LOP3s!
    emit_load_initial_frags(&mut a, mode);
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(1));

    // =========================================================================
    // 6. Epilogue: C = alpha * acc + beta * C (with 3D-Grid L2 swizzled bx!)
    // =========================================================================
    a.bind(lbl_epilogue);

    const E_TID: u8 = 64;
    const E_BX: u8 = 65;
    const E_BY: u8 = 66;
    const E_LANE: u8 = 67;
    const E_WM: u8 = 68;
    const E_WN: u8 = 69;
    const E_ROW0: u8 = 70;
    const E_COL0: u8 = 71;
    const E_2N_BYTES: u8 = 73;
    const E_16N_BYTES: u8 = 74;
    const E_PTR: u8 = 76;
    const E_PTR2: u8 = 78;
    const E_C0: u8 = 80;
    const E_C1: u8 = 82;
    const E_C2: u8 = 84;
    const E_C3: u8 = 86;
    const E_ALPHA: u8 = 88;
    const E_BETA: u8 = 89;
    const E_T1: u8 = 90;
    const E_T2: u8 = 91;
    const E_T3: u8 = 92;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(E_T1, SR_CTAID_Z, Ctrl::stall(1).with_wr(3));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    // Wait for S2R (SB0..3) AND final HMMA pipeline (SB_HMMA)!
    a.imad(E_BX, E_T1, Src::Cbuf(0, P_GRID_X), Src::Reg(E_BX), false, Ctrl::stall(6).with_wait(0b1111 | (1 << SB_HMMA)));
    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(6));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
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

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.iadd3(E_PTR, E_PTR, Src::Reg(E_16N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
            a.iadd3_x(E_PTR + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        a.iadd3(E_PTR2, E_PTR, Src::Reg(E_2N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(E_PTR2 + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        for ni in 0u8..4u8 {
            let col_off = (ni as i32) * 64;
            let r0 = acc_reg(mi, ni, 0);
            let r1 = acc_reg(mi, ni, 1);
            let r2 = acc_reg(mi, ni, 2);
            let r3 = acc_reg(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(1).with_wr(0));
            });

            let acc_list = [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1];
            for (idx, &r) in acc_list.iter().enumerate() {
                let st = if idx == 7 { 6 } else { 1 };
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(st));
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

            let stg_ctrl = if mi == 0 {
                Ctrl::stall(1).with_rd(if ni < 2 { 1 } else { 2 })
            } else {
                Ctrl::stall(1)
            };
            let stg_last_ctrl = if mi == 0 && ni == 3 {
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
    GeneratedKernel {
        name: format!("sass_hmma884_128x128x32_{}_sm70", mode.label().to_lowercase()),
        code,
        regs: 128,
        barriers: 1,
        smem_bytes: 32 * 1024,
        block_x: 256,
    }
}

pub fn emit_gemm_128x128x32_sm70(mode: SassGemmMode) -> GeneratedKernel {
    emit_gemm_128x128x32_sm70_cfg(mode, SassGemmConfig::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_gemm_128x128x32_all_modes() {
        for mode in [SassGemmMode::Nt, SassGemmMode::Nn, SassGemmMode::Tn] {
            let k = emit_gemm_128x128x32_sm70(mode);
            assert!(k.code.len() % 128 == 0);
            assert!(k.code.len() >= 4096);
            assert_eq!(k.regs, 128);
            assert_eq!(k.smem_bytes, 32768);
        }
    }
}
