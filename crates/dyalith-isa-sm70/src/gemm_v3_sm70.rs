//! Pure-Rust Volta (`GV100` / `sm_70`) `cuBLAS`-Class `64x64` Warp-Tile `HMMA.884.F32.F32` GEMM Generator (V3).
//!
//! Emits raw 128-bit Volta `sm_70` machine code directly — ZERO `ptxas`, ZERO `libcuda.so`, ZERO `libcublas.so`.
//!
//! Mirrors NVIDIA `libcublasLt` Volta winning architectures (`volta_fp16_s884gemm_fp16_{128x128,128x256}_ldg8`):
//! - **Tile128x128** (`128x128x32`): `4` warps (`128` threads, `2x2` warp grid), `64x64` per warp (`128` FP32 accs/thread),
//!   `252` GPRs (`QMD.regs = 254` -> **2 CTAs/SM**, `8` warps/SM), `32 KiB` double-buffered XOR-swizzled SMEM.
//! - **Tile128x256** (`128x256x32`): `8` warps (`256` threads, `2x4` warp grid), `64x64` per warp (`128` FP32 accs/thread),
//!   `250` GPRs (`QMD.regs = 252` -> **1 CTA/SM**, `8` warps/SM), `48 KiB` double-buffered XOR-swizzled SMEM,
//!   `85.3 FLOPs/byte` arithmetic intensity (`1.33x` lower HBM2 traffic & power!).
//! - **Zero `LOP3`s in the entire mainloop**: all 4 swizzled LDS base pointers precomputed for both `A` and `B`!
//! - **100% disjoint register double-buffering** for BOTH `A` (`R128..R159`) and `B` (`R160..R191`) -> **ZERO WAR hazards**!
//! - **Snake-order `4x4` outer product** (`512` `HMMA.884` per `BAR.SYNC`, maximum `.reuse` operand cache hit rate).
//! - **2D-grid L2 CTA swizzling** using proven 2D `CTAID.X`/`CTAID.Y` (`G = 2^swiz_log_g` dividing `gy`).

#![allow(dead_code)]

use crate::gemm_sm70::{GeneratedKernel, SassGemmMode};
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_TID_X,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Warp64Tile {
    /// `128x128x32`, 4 warps (128 threads), 32 KiB SMEM, 2 CTAs/SM.
    Tile128x128,
    /// `128x256x32`, 8 warps (256 threads), 48 KiB SMEM, 1 CTA/SM.
    Tile128x256,
}

impl Warp64Tile {
    pub fn bm(self) -> u32 {
        128
    }
    pub fn bn(self) -> u32 {
        match self {
            Self::Tile128x128 => 128,
            Self::Tile128x256 => 256,
        }
    }
    pub fn block_x(self) -> u16 {
        match self {
            Self::Tile128x128 => 128,
            Self::Tile128x256 => 256,
        }
    }
    pub fn smem_bytes(self) -> u32 {
        match self {
            Self::Tile128x128 => 32 * 1024,
            Self::Tile128x256 => 48 * 1024,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Tile128x128 => "128x128x32",
            Self::Tile128x256 => "128x256x32",
        }
    }
}

/// Choose largest power-of-2 2D L2 swizzle height `G = 1 << log_g` (up to `max_g`) dividing `gy`.
/// Returns `((gx * G, gy / G, 1), log_g)` so grid is strictly 2D (`gz = 1`).
pub fn choose_2d_swizzle_grid(gx: u32, gy: u16, max_log_g: u8) -> ((u32, u16, u16), u8) {
    let mut log_g = max_log_g.min(3);
    while log_g > 0 {
        let g = 1u16 << log_g;
        if gy >= g && gy % g == 0 {
            return ((gx * (g as u32), gy / g, 1), log_g);
        }
        log_g -= 1;
    }
    ((gx, gy, 1), 0)
}

// =============================================================================
// Exact 252-GPR Register Map (`R0..R251` + 2 Volta HW-reserved PC regs = 254)
// =============================================================================
// R0..R127: 128 FP32 accumulators (4 mi x 4 ni x 4 steps x 2 regs)
const R_A_BANK0: u8 = 128; // R128..R143 (4 mi x 4 regs)
const R_A_BANK1: u8 = 144; // R144..R159 (4 mi x 4 regs)
const R_B_BANK0: u8 = 160; // R160..R175 (4 ni x 4 regs)
const R_B_BANK1: u8 = 176; // R176..R191 (4 ni x 4 regs)

const R_LDG_A0: u8 = 192; // R192..R195
const R_LDG_A1: u8 = 196; // R196..R199
const R_LDG_A2: u8 = 200; // R200..R203 (Tile128x128 only)
const R_LDG_A3: u8 = 204; // R204..R207 (Tile128x128 only)
const R_LDG_B0: u8 = 208; // R208..R211
const R_LDG_B1: u8 = 212; // R212..R215
const R_LDG_B2: u8 = 216; // R216..R219
const R_LDG_B3: u8 = 220; // R220..R223

const R_GA0: u8 = 224; // R224..R225
const R_GA1: u8 = 226; // R226..R227
const R_GA2: u8 = 228; // R228..R229 (Tile128x128); R228 = R_STAGE_DELTA in Tile128x256!
const R_GA3: u8 = 230; // R230..R231 (Tile128x128)
const R_STAGE_DELTA: u8 = 228; // Tile128x256 only: toggles +0x6000 <-> -0x6000 via XOR 0xFFFF_C000!

const R_GB0: u8 = 232; // R232..R233
const R_GB1: u8 = 234; // R234..R235
const R_GB2: u8 = 236; // R236..R237
const R_GB3: u8 = 238; // R238..R239

const R_STS_A: u8 = 240;
const R_STS_B: u8 = 241;
const R_LDS_A0: u8 = 242; // R242..R245 (4 precomputed swizzled LDS bases!)
const R_LDS_B0: u8 = 246; // R246..R249 (4 precomputed swizzled LDS bases!)
const R_KTILES: u8 = 250;
const R_TMP: u8 = 251;

// Constant buffer 0 kernel param offsets (identical ABI to V1/V2!)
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
const SB_LDS_0: u8 = 2;
const SB_LDS_1: u8 = 3;
const SB_STS_RD: u8 = 4;
const SB_HMMA: u8 = 5;

#[inline]
const fn acc_reg(mi: u8, ni: u8, step: u8) -> u8 {
    mi * 32 + ni * 8 + step * 2
}

/// Snake-order 16-tile `(mi, ni)` sequence for `4x4` outer product (maximizes `.reuse` cache hit rate!).
const SNAKE_ORDER: [(u8, u8); 16] = [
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

/// Decode 2D L2-swizzled `(bx, by)` from `(raw_x, raw_y)` with `G = 1 << swiz_log_g`.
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

/// Load initial `ks = 0` fragments (`A_BANK0` & `B_BANK0`) using precomputed `R_LDS_A0..3` & `R_LDS_B0..3`.
/// ZERO `LOP3` instructions!
fn emit_load_initial_frags_64x64(a: &mut Sm70Asm, mode: SassGemmMode) {
    let a_k = mode.a_is_k_contig();
    let b_k = mode.b_is_k_contig();
    if a_k {
        for mi in 0u8..4u8 {
            a.lds(
                MemSize::B128,
                R_A_BANK0 + mi * 4,
                R_LDS_A0,
                (mi as i32) * 0x400,
                Ctrl::stall(1).with_wr(SB_LDS_0),
            );
        }
    } else {
        for mi in 0u8..4u8 {
            a.lds(
                MemSize::B64,
                R_A_BANK0 + mi * 4,
                R_LDS_A0 + mi,
                0,
                Ctrl::stall(1).with_wr(SB_LDS_0),
            );
        }
    }
    if b_k {
        for ni in 0u8..4u8 {
            let st = if ni == 3 { 5 } else { 1 };
            a.lds(
                MemSize::B128,
                R_B_BANK0 + ni * 4,
                R_LDS_B0,
                (ni as i32) * 0x400,
                Ctrl::stall(st).with_wr(SB_LDS_0),
            );
        }
    } else {
        for ni in 0u8..4u8 {
            let st = if ni == 3 { 5 } else { 1 };
            a.lds(
                MemSize::B64,
                R_B_BANK0 + ni * 4,
                R_LDS_B0 + ni,
                0,
                Ctrl::stall(st).with_wr(SB_LDS_0),
            );
        }
    }
}

/// Emit one full `K = 32` tile (`8` `k_steps` x `64` `HMMA.884` = `512` `HMMA.884` instructions!).
///
/// Key invariants:
/// - ZERO `LOP3`s in the entire 512-HMMA mainloop!
/// - 100% disjoint double-buffered `A` (`R_A_BANK0`/`1`) and `B` (`R_B_BANK0`/`1`) -> ZERO WAR hazards!
/// - Every `LDG`, `LDS`, `STS`, and pointer-advance is spread evenly across the 64-HMMA burst (`stall=1`).
fn emit_k32_tile_body_64x64(
    a: &mut Sm70Asm,
    tile: Warp64Tile,
    mode: SassGemmMode,
    hmma_stall: u8,
) {
    let layout = mode.hmma_layout();
    let a_k = mode.a_is_k_contig();
    let b_k = mode.b_is_k_contig();
    let a_ldg_cnt: u8 = match tile {
        Warp64Tile::Tile128x128 => 4,
        Warp64Tile::Tile128x256 => 2,
    };
    let a_sts_step: i32 = match tile {
        Warp64Tile::Tile128x128 => 0x0800, // 32 rows * 64B (or 8 rows * 256B)
        Warp64Tile::Tile128x256 => 0x1000, // 64 rows * 64B (or 16 rows * 256B)
    };
    let b_sts_step: i32 = match tile {
        Warp64Tile::Tile128x128 => 0x0800, // 32 rows * 64B (or 8 rows * 256B)
        Warp64Tile::Tile128x256 => 0x1000, // 64 rows * 64B (or 8 rows * 512B)
    };
    let b_nont_k_stride: i32 = match tile {
        Warp64Tile::Tile128x128 => 0x400, // 4 rows * 256B
        Warp64Tile::Tile128x256 => 0x800, // 4 rows * 512B
    };

    for ks in 0u8..8u8 {
        let kp = ks / 2;
        let sub = ks & 1;

        // Current register banks consumed by this ks's 64 HMMAs:
        let cur_a_bank = if a_k {
            if (kp & 1) == 0 { R_A_BANK0 } else { R_A_BANK1 }
        } else if sub == 0 {
            R_A_BANK0
        } else {
            R_A_BANK1
        };
        let cur_a_sub = if a_k { sub * 2 } else { 0 };

        let cur_b_bank = if b_k {
            if (kp & 1) == 0 { R_B_BANK0 } else { R_B_BANK1 }
        } else if sub == 0 {
            R_B_BANK0
        } else {
            R_B_BANK1
        };
        let cur_b_sub = if b_k { sub * 2 } else { 0 };

        // Scoreboard wait at slot 0 of this ks:
        let wait_sb_slot0: u8 = if a_k && b_k {
            // NT: even ks waits on current k_pair's LDS scoreboard
            if sub == 0 {
                1 << (if (kp & 1) == 0 { SB_LDS_0 } else { SB_LDS_1 })
            } else {
                0
            }
        } else {
            // NN / TN: every ks waits on SB_LDS_(ks & 1)
            1 << (if sub == 0 { SB_LDS_0 } else { SB_LDS_1 })
        };

        // Plan LDS prefetch ops to interleave into this ks (always into the INACTIVE bank!):
        let do_lds_a = if a_k { sub == 0 && kp < 3 } else { ks < 7 };
        let do_lds_b = if b_k { sub == 0 && kp < 3 } else { ks < 7 };
        let nxt_a_bank = if cur_a_bank == R_A_BANK0 { R_A_BANK1 } else { R_A_BANK0 };
        let nxt_b_bank = if cur_b_bank == R_B_BANK0 { R_B_BANK1 } else { R_B_BANK0 };
        let nxt_lds_sb: u8 = if a_k && b_k {
            if (kp & 1) == 0 { SB_LDS_1 } else { SB_LDS_0 }
        } else if sub == 0 {
            SB_LDS_1
        } else {
            SB_LDS_0
        };
        // Need SB_HMMA wait before the FIRST LDS of this ks whenever the target bank was read earlier in this K-tile!
        let need_hmma_wait_for_lds = if a_k && b_k {
            kp > 0 // kp=0 writes BANK1 (last read before BAR.SYNC); kp=1,2 overwrite BANK0/BANK1
        } else {
            ks > 0 // ks=0 writes BANK1 (last read before BAR.SYNC); ks=1..6 overwrite BANK0/BANK1
        };
        let mut lds_hmma_waited = false;

        // Build per-slot side-operation table across slots 0..63 so HMMA stall counts are exact!
        //   LDS A (4 ops): slots 8, 16, 24, 32
        //   LDS B (4 ops): slots 12, 20, 28, 36
        //   LDG (ks==0):   slots 4, 10, 14, 18 (A0..A{a_ldg_cnt-1}) and 22, 26, 30, 34 (B0..B3)
        //   STS (ks==6):   slots 4, 10, 14, 18 (A0..A{a_ldg_cnt-1}) and 22, 26, 30, 34 (B0..B3)
        //   Ptr advance (ks==7):
        //     - A pointers: slots 0..31
        //     - B pointers: slots 32..63
        // Note: check no slot collision between LDS and LDG/STS!
        //   LDS uses {8, 12, 16, 20, 24, 28, 32, 36}
        //   LDG/STS uses {4, 10, 14, 18, 22, 26, 30, 34} -> 100% DISJOINT!!

        for (t_idx, &(mi, ni)) in SNAKE_ORDER.iter().enumerate() {
            let next_pair = if t_idx + 1 < 16 { Some(SNAKE_ORDER[t_idx + 1]) } else { None };
            let a_reg = cur_a_bank + mi * 4 + cur_a_sub;
            let b_reg = cur_b_bank + ni * 4 + cur_b_sub;

            for step in 0u8..4u8 {
                let slot = (t_idx as u8) * 4 + step;
                let acc = acc_reg(mi, ni, step);

                // Optimal .reuse flags exploiting snake order!
                let reuse_a = step < 3 || next_pair.map_or(false, |(nm, _)| nm == mi);
                let reuse_b = step < 3 || next_pair.map_or(false, |(_, nn)| nn == ni);
                let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });

                // Determine if a side-op immediately follows this HMMA slot
                let side_lds_a = if do_lds_a {
                    match slot {
                        8 => Some(0u8),
                        16 => Some(1u8),
                        24 => Some(2u8),
                        32 => Some(3u8),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_lds_b = if do_lds_b {
                    match slot {
                        12 => Some(0u8),
                        20 => Some(1u8),
                        28 => Some(2u8),
                        36 => Some(3u8),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_ldg = if ks == 0 {
                    match slot {
                        4 => Some((true, 0u8)),
                        10 => Some((true, 1u8)),
                        14 if a_ldg_cnt >= 3 => Some((true, 2u8)),
                        18 if a_ldg_cnt >= 4 => Some((true, 3u8)),
                        22 => Some((false, 0u8)),
                        26 => Some((false, 1u8)),
                        30 => Some((false, 2u8)),
                        34 => Some((false, 3u8)),
                        _ => None,
                    }
                } else {
                    None
                };
                let side_sts = if ks == 6 {
                    match slot {
                        4 => Some((true, 0u8)),
                        10 => Some((true, 1u8)),
                        14 if a_ldg_cnt >= 3 => Some((true, 2u8)),
                        18 if a_ldg_cnt >= 4 => Some((true, 3u8)),
                        22 => Some((false, 0u8)),
                        26 => Some((false, 1u8)),
                        30 => Some((false, 2u8)),
                        34 => Some((false, 3u8)),
                        _ => None,
                    }
                } else {
                    None
                };
                // ks == 7 pointer advances:
                //   For A (a_k):
                //     slot 2,4,6,8: IADD3 lo (P2,P3,P4,P5)
                //     slot 18,20,22,24: IADD3.X hi (16 HMMAs >= 16 cycles after lo!)
                //   For A (!a_k):
                //     slot 0: MOV R_TMP, cbuf(P_M)
                //     slot 8: SHF.L R_TMP, R_TMP, 6
                //     slot 16,18,20,22: IADD3 lo (P2,P3,P4,P5)
                //     slot 32,34,36,38: IADD3.X hi
                //   For B (b_k):
                //     slot 40,42,44,46: IADD3 lo (P2,P3,P4,P5)
                //     slot 56,58,60,62: IADD3.X hi
                //   For B (!b_k):
                //     slot 24: MOV R_TMP, cbuf(P_N) (only if a_k; if !a_k, R_TMP done at slot 22 -> slot 26!)
                //     slot 34: SHF.L R_TMP, R_TMP, 6 (only if a_k; else slot 36 -> wait: let's keep A in 0..31 and B in 32..63!)
                //   Clean unified ks==7 schedule (ZERO overlap between A in 0..29 and B in 30..62!):
                //     A (!a_k): 0=MOV, 6=SHF, 12..15=IADD3 lo (4 slots), 22..25=IADD3.X hi (10 HMMAs >= 10 cyc!)
                //     A ( a_k): 12..15=IADD3 lo, 22..25=IADD3.X hi
                //     B (!b_k): 30=MOV, 36=SHF, 42..45=IADD3 lo, 52..55=IADD3.X hi (10 HMMAs >= 10 cyc!)
                //     B ( b_k): 42..45=IADD3 lo, 52..55=IADD3.X hi
                //   Check latency between EVERY dependent pair even with hmma_stall == 1:
                //     MOV(slot 0) -> SHF(slot 6): 6 HMMAs + 1 = 7 cycles >= 6!
                //     SHF(slot 6) -> IADD3(slot 12): 6 HMMAs + 1 = 7 cycles >= 6!
                //     IADD3(slot 12+i) -> IADD3.X(slot 22+i): 10 HMMAs + 4 = 14 cycles >= 6!
                //     IADD3.X(slot 25) finishes before B uses P2..P5 at slot 42 (17+ cycles later)!
                let has_ptr_op = if ks == 7 {
                    matches!(slot, 0 | 6) && !a_k
                        || matches!(slot, 12 | 13 | 22 | 23)
                        || (a_ldg_cnt >= 3 && matches!(slot, 14 | 24))
                        || (a_ldg_cnt >= 4 && matches!(slot, 15 | 25))
                        || matches!(slot, 30 | 36) && !b_k
                        || matches!(slot, 42 | 43 | 44 | 45 | 52 | 53 | 54 | 55)
                } else {
                    false
                };

                let has_side = side_lds_a.is_some()
                    || side_lds_b.is_some()
                    || side_ldg.is_some()
                    || side_sts.is_some()
                    || has_ptr_op;

                let st = if slot == 63 && ks == 7 {
                    5 // ensure SB_HMMA set-to-wait latency before BRA/BAR.SYNC/epilogue!
                } else if has_side {
                    1
                } else {
                    hmma_stall
                };
                let mut ctrl = Ctrl::stall(st).with_reuse(reuse);
                if slot == 0 && wait_sb_slot0 != 0 {
                    ctrl = ctrl.with_wait(wait_sb_slot0);
                }
                // Tag last HMMA of this ks with SB_HMMA:
                //   - For NT: on odd ks (1, 3, 5, 7) when bank finishes both sub-steps!
                //   - For NN/TN: on EVERY ks (0..7)!
                if slot == 63 && (!(a_k && b_k) || sub == 1) {
                    ctrl = ctrl.with_wr(SB_HMMA);
                }
                a.hmma_884(step, acc, a_reg, b_reg, acc, layout, ctrl);

                // --- Emit interleaved side-op (at most 1 per slot!) ---
                if let Some(mi_lds) = side_lds_a {
                    let mut c = Ctrl::stall(1).with_wr(nxt_lds_sb);
                    if need_hmma_wait_for_lds && !lds_hmma_waited {
                        c = c.with_wait(1 << SB_HMMA);
                        lds_hmma_waited = true;
                    }
                    if a_k {
                        a.lds(
                            MemSize::B128,
                            nxt_a_bank + mi_lds * 4,
                            R_LDS_A0 + (kp + 1),
                            (mi_lds as i32) * 0x400,
                            c,
                        );
                    } else {
                        a.lds(
                            MemSize::B64,
                            nxt_a_bank + mi_lds * 4,
                            R_LDS_A0 + mi_lds,
                            ((ks as i32) + 1) * 0x400,
                            c,
                        );
                    }
                } else if let Some(ni_lds) = side_lds_b {
                    let mut c = Ctrl::stall(1).with_wr(nxt_lds_sb);
                    if need_hmma_wait_for_lds && !lds_hmma_waited {
                        c = c.with_wait(1 << SB_HMMA);
                        lds_hmma_waited = true;
                    }
                    if b_k {
                        a.lds(
                            MemSize::B128,
                            nxt_b_bank + ni_lds * 4,
                            R_LDS_B0 + (kp + 1),
                            (ni_lds as i32) * 0x400,
                            c,
                        );
                    } else {
                        a.lds(
                            MemSize::B64,
                            nxt_b_bank + ni_lds * 4,
                            R_LDS_B0 + ni_lds,
                            ((ks as i32) + 1) * b_nont_k_stride,
                            c,
                        );
                    }
                } else if let Some((is_a, idx)) = side_ldg {
                    a.guarded(Pred::p(1), |a| {
                        if is_a {
                            a.ldg_e_const(
                                MemSize::B128,
                                R_LDG_A0 + idx * 4,
                                R_GA0 + idx * 2,
                                0,
                                Ctrl::stall(1).with_wr(SB_LDG_A),
                            );
                        } else {
                            a.ldg_e_const(
                                MemSize::B128,
                                R_LDG_B0 + idx * 4,
                                R_GB0 + idx * 2,
                                0,
                                Ctrl::stall(1).with_wr(SB_LDG_B),
                            );
                        }
                    });
                } else if let Some((is_a, idx)) = side_sts {
                    a.guarded(Pred::p(1), |a| {
                        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
                        if idx == 0 {
                            c = c.with_wait(1 << (if is_a { SB_LDG_A } else { SB_LDG_B }));
                        }
                        if is_a {
                            a.sts(MemSize::B128, R_STS_A, R_LDG_A0 + idx * 4, (idx as i32) * a_sts_step, c);
                        } else {
                            a.sts(MemSize::B128, R_STS_B, R_LDG_B0 + idx * 4, (idx as i32) * b_sts_step, c);
                        }
                    });
                } else if has_ptr_op {
                    a.guarded(Pred::p(1), |a| match slot {
                        0 => a.mov(R_TMP, Src::Cbuf(0, P_M), Ctrl::stall(1)),
                        6 => a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(1)),
                        12..=15 => {
                            let idx = slot - 12;
                            let step_src = if a_k { Src::Imm(64) } else { Src::Reg(R_TMP) };
                            a.iadd3(R_GA0 + idx * 2, R_GA0 + idx * 2, step_src, Src::Reg(RZ), Some(2 + idx), Ctrl::stall(1));
                        }
                        22..=25 => {
                            let idx = slot - 22;
                            a.iadd3_x(R_GA0 + idx * 2 + 1, R_GA0 + idx * 2 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2 + idx), Ctrl::stall(1));
                        }
                        30 => a.mov(R_TMP, Src::Cbuf(0, P_N), Ctrl::stall(1)),
                        36 => a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(1)),
                        42..=45 => {
                            let idx = slot - 42;
                            let step_src = if b_k { Src::Imm(64) } else { Src::Reg(R_TMP) };
                            a.iadd3(R_GB0 + idx * 2, R_GB0 + idx * 2, step_src, Src::Reg(RZ), Some(2 + idx), Ctrl::stall(1));
                        }
                        52..=55 => {
                            let idx = slot - 52;
                            a.iadd3_x(R_GB0 + idx * 2 + 1, R_GB0 + idx * 2 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2 + idx), Ctrl::stall(1));
                        }
                        _ => unreachable!(),
                    });
                }
            }
        }
    }
}

/// Emit a complete `cuBLAS`-class `64x64` warp-tile `HMMA.884.F32.F32` GEMM kernel for Volta `sm_70`.
pub fn emit_gemm_64x64warp_sm70(
    tile: Warp64Tile,
    mode: SassGemmMode,
    swiz_log_g: u8,
    hmma_stall: u8,
) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    let a_ldg_cnt: u8 = match tile {
        Warp64Tile::Tile128x128 => 4,
        Warp64Tile::Tile128x256 => 2,
    };
    let a_sts_step: i32 = match tile {
        Warp64Tile::Tile128x128 => 0x0800,
        Warp64Tile::Tile128x256 => 0x1000,
    };
    let b_sts_step: i32 = match tile {
        Warp64Tile::Tile128x128 => 0x0800,
        Warp64Tile::Tile128x256 => 0x1000,
    };
    let bn_log2: u8 = match tile {
        Warp64Tile::Tile128x128 => 7, // 128
        Warp64Tile::Tile128x256 => 8, // 256
    };

    // =========================================================================
    // 1. Prologue & 2D L2-Swizzled CTA Coordinates
    // =========================================================================
    a.mov(128, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    // Scratch registers during prologue: R128..R143 (A_BANK0, dead until after BAR.SYNC)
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

    // Zero all 128 FP32 accumulators R0..R127 in 64 single-cycle CS2R.64 instructions!
    for i in 0..64u8 {
        a.cs2r_zero64(i * 2, Ctrl::stall(1));
    }

    // Wait for S2R (SB0..2) and decode 2D L2-swizzled (bx, by)
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b0111));
    emit_decode_2d_swizzle(&mut a, R_BX, R_BY, R_RAWX, R_RAWY, R_T1, swiz_log_g);
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    match tile {
        Warp64Tile::Tile128x128 => {
            // 2x2 warp grid: wm = warp >> 1 (0..1), wn = warp & 1 (0..1)
            a.shf_r_u32(R_WM, RZ, Src::Imm(1), R_WARP, Ctrl::stall(6));
            a.lop3(R_WN, R_WARP, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        }
        Warp64Tile::Tile128x256 => {
            // 2x4 warp grid: wm = warp >> 2 (0..1), wn = warp & 3 (0..3)
            a.shf_r_u32(R_WM, RZ, Src::Imm(2), R_WARP, Ctrl::stall(6));
            a.lop3(R_WN, R_WARP, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        }
    }

    // =========================================================================
    // 2. Global Load Pointers (`GA0..`, `GB0..`) & Swizzled STS Pointers
    // =========================================================================
    // --- A tile (always 128 x 32 = 8 KiB) ---
    if mode.a_is_k_contig() {
        // r0 = tid >> 2 (0..31 for 128t, 0..63 for 256t), c = tid & 3 (0..3)
        a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_BY, Src::Reg(R_T1), 7, None, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, P_K), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GA0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_A_LO), false, Ctrl::stall(6));

        // Step between GA[i] and GA[i+1]: 32*K*2 (shl 6) for 128t, 64*K*2 (shl 7) for 256t
        let row_step_sh = if a_ldg_cnt == 4 { 6u32 } else { 7u32 };
        a.mov(R_STEP, Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(row_step_sh), RZ, Ctrl::stall(6));
        for i in 1..a_ldg_cnt {
            emit_add_u64_from(&mut a, R_GA0 + i * 2, R_GA0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }

        emit_k_contig_swiz_bytes(&mut a, R_T3, R_T1, R_TMP);
        a.shf_l(R_T4, R_T2, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.lea(R_STS_A, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
    } else {
        // TN: A is [K, M], 32x128 SMEM (256B/row). k0 = tid >> 4 (0..7 for 128t, 0..15 for 256t), c = tid & 15
        a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lea(R_T4, R_BY, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
        a.imad(R_T3, R_T1, Src::Cbuf(0, P_M), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GA0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_A_LO), false, Ctrl::stall(6));

        // Step: 8*M*2 (shl 4) for 128t, 16*M*2 (shl 5) for 256t
        let k_step_sh = if a_ldg_cnt == 4 { 4u32 } else { 5u32 };
        a.mov(R_STEP, Src::Cbuf(0, P_M), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(k_step_sh), RZ, Ctrl::stall(6));
        for i in 1..a_ldg_cnt {
            emit_add_u64_from(&mut a, R_GA0 + i * 2, R_GA0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }

        a.lop3(R_T3, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_A, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
    }

    // --- B tile (128x32 = 8 KiB for Tile128x128, 256x32 = 16 KiB for Tile128x256) ---
    if mode.b_is_k_contig() {
        // r0 = tid >> 2 (0..31 for 128t, 0..63 for 256t), c = tid & 3
        a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_BX, Src::Reg(R_T1), bn_log2, None, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, P_K), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GB0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_B_LO), false, Ctrl::stall(6));

        // Step: 32*K*2 (shl 6) for 128x128, 64*K*2 (shl 7) for 128x256
        let row_step_sh = match tile {
            Warp64Tile::Tile128x128 => 6u32,
            Warp64Tile::Tile128x256 => 7u32,
        };
        a.mov(R_STEP, Src::Cbuf(0, P_K), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(row_step_sh), RZ, Ctrl::stall(6));
        for i in 1..4u8 {
            emit_add_u64_from(&mut a, R_GB0 + i * 2, R_GB0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }

        emit_k_contig_swiz_bytes(&mut a, R_T3, R_T1, R_TMP);
        a.shf_l(R_T4, R_T2, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.lea(R_STS_B, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
        a.iadd3(R_STS_B, R_STS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    } else {
        // NN / TN: B is [K, N].
        //   Tile128x128 (128t): 32x128 (256B/row, 16 chunks/row): k0 = tid >> 4 (0..7), c = tid & 15, step = 8*N*2 (shl 4)
        //   Tile128x256 (256t): 32x256 (512B/row, 32 chunks/row): k0 = tid >> 5 (0..7), c = tid & 31, step = 8*N*2 (shl 4)
        let (k_sh, c_mask, row_bytes_log2) = match tile {
            Warp64Tile::Tile128x128 => (4u32, 15u32, 8u8),
            Warp64Tile::Tile128x256 => (5u32, 31u32, 9u8),
        };
        a.shf_r_u32(R_T1, RZ, Src::Imm(k_sh), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(c_mask), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lea(R_T4, R_BX, Src::Reg(R_T4), bn_log2, None, Ctrl::stall(6));
        a.imad(R_T3, R_T1, Src::Cbuf(0, P_N), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GB0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, P_B_LO), false, Ctrl::stall(6));

        // Step = 8 * N * 2 = N << 4 for BOTH 128x128 and 128x256!
        a.mov(R_STEP, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(4), RZ, Ctrl::stall(6));
        for i in 1..4u8 {
            emit_add_u64_from(&mut a, R_GB0 + i * 2, R_GB0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }

        // c_swiz = c ^ ((k0 & 3) << 1)
        a.lop3(R_T3, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_B, R_T1, Src::Reg(R_T3), row_bytes_log2, None, Ctrl::stall(6));
        a.iadd3(R_STS_B, R_STS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    }

    // =========================================================================
    // 3. Prologue K-tile 0 Global Loads (overlapped with LDS base precomputation!)
    // =========================================================================
    for i in 0..a_ldg_cnt {
        a.ldg_e_const(MemSize::B128, R_LDG_A0 + i * 4, R_GA0 + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
    }
    for i in 0..4u8 {
        a.ldg_e_const(MemSize::B128, R_LDG_B0 + i * 4, R_GB0 + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_B));
    }

    // =========================================================================
    // 4. Precompute ALL 4 Swizzled LDS Base Pointers for A (`R_LDS_A0..3`) & B (`R_LDS_B0..3`)
    // =========================================================================
    if mode.a_is_k_contig() {
        // A.ROW: m_base = wm*64 + ((l&3) | ((l&16)>>2) | ((l&4)<<1))
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Reg(R_T2), R_T3, 0xFE, Ctrl::stall(6));
        a.lea(R_T1, R_WM, Src::Reg(R_T1), 6, None, Ctrl::stall(6)); // wm * 64!
        emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, R_TMP);
        a.lea(R_LDS_A0, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        // Precompute kpair 1, 2, 3 XOR offsets {0x10, 0x20, 0x30}
        a.lop3(R_LDS_A0 + 1, R_LDS_A0, Src::Imm(0x10), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 2, R_LDS_A0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 3, R_LDS_A0, Src::Imm(0x30), RZ, 0x3C, Ctrl::stall(6));
    } else {
        // A.COL: k = l&3, m_base = wm*64 + (((l&4)<<1) | ((l&16)>>2)), 256B/row
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T2, R_WM, Src::Reg(R_T2), 6, None, Ctrl::stall(6)); // wm * 64!
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_T2, Ctrl::stall(6));
        a.shf_l(R_T4, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T4, R_T2, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_LDS_A0, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
        // Precompute mi = 1, 2, 3 XOR offsets {0x20, 0x40, 0x60}
        a.lop3(R_LDS_A0 + 1, R_LDS_A0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 2, R_LDS_A0, Src::Imm(0x40), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 3, R_LDS_A0, Src::Imm(0x60), RZ, 0x3C, Ctrl::stall(6));
    }

    if mode.b_is_k_contig() {
        // B.COL: n_base = wn*64 + ((l&11) | ((l&16)>>2))
        a.lop3(R_T1, R_LANE, Src::Imm(11), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T1, R_WN, Src::Reg(R_T1), 6, None, Ctrl::stall(6)); // wn * 64!
        emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, R_TMP);
        a.lea(R_LDS_B0, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        a.iadd3(R_LDS_B0, R_LDS_B0, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
        a.lop3(R_LDS_B0 + 1, R_LDS_B0, Src::Imm(0x10), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 2, R_LDS_B0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 3, R_LDS_B0, Src::Imm(0x30), RZ, 0x3C, Ctrl::stall(6));
    } else {
        // B.ROW: k = l&3, n_base = wn*64 + ((l&8) | ((l&16)>>2)), 256B/row (128x128) or 512B/row (128x256)
        let row_bytes_log2 = match tile {
            Warp64Tile::Tile128x128 => 8u8,
            Warp64Tile::Tile128x256 => 9u8,
        };
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T2, R_WN, Src::Reg(R_T2), 6, None, Ctrl::stall(6)); // wn * 64!
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_T2, Ctrl::stall(6));
        a.shf_l(R_T4, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T4, R_T2, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_LDS_B0, R_T1, Src::Reg(R_T3), row_bytes_log2, None, Ctrl::stall(6));
        a.iadd3(R_LDS_B0, R_LDS_B0, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
        a.lop3(R_LDS_B0 + 1, R_LDS_B0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 2, R_LDS_B0, Src::Imm(0x40), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 3, R_LDS_B0, Src::Imm(0x60), RZ, 0x3C, Ctrl::stall(6));
    }

    if tile == Warp64Tile::Tile128x256 {
        a.mov(R_STAGE_DELTA, Src::Imm(0x6000), Ctrl::stall(6));
    }

    a.mov(R_KTILES, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_KTILES, Ctrl::stall(6));
    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // Store prologue tile 0 into SMEM stage 0
    for i in 0..a_ldg_cnt {
        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
        if i == 0 {
            c = c.with_wait(1 << SB_LDG_A);
        }
        a.sts(MemSize::B128, R_STS_A, R_LDG_A0 + i * 4, (i as i32) * a_sts_step, c);
    }
    for i in 0..4u8 {
        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
        if i == 0 {
            c = c.with_wait(1 << SB_LDG_B);
        }
        a.sts(MemSize::B128, R_STS_B, R_LDG_B0 + i * 4, (i as i32) * b_sts_step, c);
    }

    // Advance global ptrs to K-tile 1
    if mode.a_is_k_contig() {
        for i in 0..a_ldg_cnt {
            emit_add_u64_src(&mut a, R_GA0 + i * 2, Src::Imm(64), 2);
        }
    } else {
        a.mov(R_TMP, Src::Cbuf(0, P_M), Ctrl::stall(6));
        a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
        for i in 0..a_ldg_cnt {
            emit_add_u64_src(&mut a, R_GA0 + i * 2, Src::Reg(R_TMP), 2);
        }
    }
    if mode.b_is_k_contig() {
        for i in 0..4u8 {
            emit_add_u64_src(&mut a, R_GB0 + i * 2, Src::Imm(64), 2);
        }
    } else {
        a.mov(R_TMP, Src::Cbuf(0, P_N), Ctrl::stall(6));
        a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
        for i in 0..4u8 {
            emit_add_u64_src(&mut a, R_GB0 + i * 2, Src::Reg(R_TMP), 2);
        }
    }

    a.bar_sync(Ctrl::stall(5).with_wait(1 << SB_STS_RD));
    // Point STS to stage 1 (stage 0 is now being read by LDS)
    match tile {
        Warp64Tile::Tile128x128 => {
            a.lop3(R_STS_A, R_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_STS_B, R_STS_B, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
        }
        Warp64Tile::Tile128x256 => {
            // R_STAGE_DELTA starts at +0x6000: move STS to stage 1 (+0x6000), LDS stays on stage 0!
            a.iadd3(R_STS_A, R_STS_A, Src::Reg(R_STAGE_DELTA), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_STS_B, R_STS_B, Src::Reg(R_STAGE_DELTA), Src::Reg(RZ), None, Ctrl::stall(1));
        }
    }
    emit_load_initial_frags_64x64(&mut a, mode);

    // =========================================================================
    // 5. Double-Buffered Main K-Loop (512 HMMAs/iter, ZERO LOP3s!)
    // =========================================================================
    let lbl_loop = a.label();
    let lbl_epilogue = a.label();
    a.bind(lbl_loop);

    emit_k32_tile_body_64x64(&mut a, tile, mode, hmma_stall);

    a.bra(Pred::not_p(1), lbl_epilogue, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(1).with_wait((1 << SB_STS_RD) | (1 << SB_HMMA)));

    // Swap SMEM stage for all 8 LDS bases + 2 STS pointers + decrement R_KTILES
    match tile {
        Warp64Tile::Tile128x128 => {
            for r in 0..4u8 {
                a.lop3(R_LDS_A0 + r, R_LDS_A0 + r, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
            }
            for r in 0..4u8 {
                a.lop3(R_LDS_B0 + r, R_LDS_B0 + r, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
            }
            a.lop3(R_STS_A, R_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_STS_B, R_STS_B, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
            a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        }
        Warp64Tile::Tile128x256 => {
            // LDS moves in direction R_STAGE_DELTA (+0x6000 on even swaps, -0x6000 on odd swaps)!
            for r in 0..4u8 {
                a.iadd3(R_LDS_A0 + r, R_LDS_A0 + r, Src::Reg(R_STAGE_DELTA), Src::Reg(RZ), None, Ctrl::stall(1));
            }
            for r in 0..4u8 {
                a.iadd3(R_LDS_B0 + r, R_LDS_B0 + r, Src::Reg(R_STAGE_DELTA), Src::Reg(RZ), None, Ctrl::stall(1));
            }
            // Flip R_STAGE_DELTA (+0x6000 <-> -0x6000 via XOR 0xFFFF_C000) so STS moves in opposite direction!
            a.lop3(R_STAGE_DELTA, R_STAGE_DELTA, Src::Imm(0xFFFF_C000u32), RZ, 0x3C, Ctrl::stall(1));
            a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
            a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));
            // >= 7 cycles elapsed since R_STAGE_DELTA flip AND since R_LDS_* updates!
            a.iadd3(R_STS_A, R_STS_A, Src::Reg(R_STAGE_DELTA), Src::Reg(RZ), None, Ctrl::stall(1));
            a.iadd3(R_STS_B, R_STS_B, Src::Reg(R_STAGE_DELTA), Src::Reg(RZ), None, Ctrl::stall(1));
        }
    }
    emit_load_initial_frags_64x64(&mut a, mode);
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(1));

    // =========================================================================
    // 6. Epilogue: C = alpha * acc + beta * C (R128..R160 scratch, R0..R127 accs!)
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
    const E_PTR: u8 = 140;  // 140..141
    const E_PTR2: u8 = 142; // 142..143
    const E_C0: u8 = 144;   // 144..145
    const E_C1: u8 = 146;   // 146..147
    const E_C2: u8 = 148;   // 148..149
    const E_C3: u8 = 150;   // 150..151
    const E_ALPHA: u8 = 152;
    const E_BETA: u8 = 153;
    const E_T1: u8 = 154;
    const E_T2: u8 = 155;
    const E_T3: u8 = 156;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_RAWX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_RAWY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    // Wait for S2R (SB0..2) AND final HMMA pipeline (SB_HMMA)!
    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b0111 | (1 << SB_HMMA)));
    emit_decode_2d_swizzle(&mut a, E_BX, E_BY, E_RAWX, E_RAWY, E_T1, swiz_log_g);
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    match tile {
        Warp64Tile::Tile128x128 => {
            a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(6));
            a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
        }
        Warp64Tile::Tile128x256 => {
            a.shf_r_u32(E_WM, RZ, Src::Imm(2), E_T1, Ctrl::stall(6));
            a.lop3(E_WN, E_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        }
    }

    // row0 = by*128 + wm*64 + (((l&4)<<1) | ((l&16)>>2) | (l&1))
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 6, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

    // col0 = bx*BN + wn*64 + (l & 10)
    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), bn_log2, None, Ctrl::stall(6));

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

            // Split rd_bar across SB1 (ni=0,1) and SB2 (ni=2,3), and stall=5 on ni==3 STEP3
            // to honor Volta's barrier-set-to-wait latency before IADD3 E_PTR waits on SB1|SB2!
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
    // Max GPR used = R251 (252 regs) + 2 Volta HW-reserved PC regs = 254 (rounds to 256 -> 2 CTAs/SM for 4-warp, 1 CTA/SM for 8-warp!)
    GeneratedKernel {
        name: format!("sass_v3_{}_{}_sm70", tile.label(), mode.label().to_lowercase()),
        code,
        regs: 254,
        barriers: 1,
        smem_bytes: tile.smem_bytes(),
        block_x: tile.block_x(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_v3_all_tiles_and_modes() {
        for tile in [Warp64Tile::Tile128x128, Warp64Tile::Tile128x256] {
            for mode in [SassGemmMode::Nt, SassGemmMode::Nn, SassGemmMode::Tn] {
                for swiz in [0u8, 2u8, 3u8] {
                    let k = emit_gemm_64x64warp_sm70(tile, mode, swiz, 1);
                    assert!(k.code.len() % 128 == 0);
                    assert!(k.code.len() >= 8192);
                    assert_eq!(k.regs, 254);
                    assert_eq!(k.smem_bytes, tile.smem_bytes());
                }
            }
        }
    }
}
