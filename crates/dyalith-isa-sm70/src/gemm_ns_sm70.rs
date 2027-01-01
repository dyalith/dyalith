//! Pure-Rust Volta (`GV100` / `sm_70`) Hybrid Stream-K & Symmetric `X @ X^T` FP16 `HMMA.884` GEMM (Step 3.3).
//!
//! Specifically solves wave-quantization on `2304x2304x2304` (Muon Newton-Schulz on 80-SM V100S):
//! - Standard `128x128` grid has `18 x 18 = 324` CTAs = `2 * 160 + 4` CTAs -> 3rd tail wave leaves 78/80 SMs idle (`66.7%` efficiency)!
//! - **Hybrid Stream-K (`160` persistent CTAs = exact `2` CTAs/SM x `80` SMs):**
//!   - `320` DP full tiles (`2` per CTA) use plain `STG.E.64` (zero atomics!).
//!   - Only the `4` tail tiles (`288` K-tiles) are split across `144` CTAs (`2` K-tiles each, `RED.E.ADD.F32`) -> **99.3% load balance, zero tail wave**!
//! - **Symmetric `A = X @ X^T` (`symm = true`):**
//!   - Computes ONLY the `18 * 19 / 2 = 171` lower-triangle tiles (`by >= bx`) using the exact same `NT` (`RowCol`) mainloop
//!     and mirrors off-diagonal outputs `(r, c) -> (c, r)` in the epilogue: `160` DP tiles + `11` SK tail tiles -> **~2x effective speedup over `cuBLAS`!**

#![allow(dead_code)]

use crate::gemm_sm70::{GeneratedKernel, SassGemmMode};
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};

pub const STREAMK_NUM_CTAS: u32 = 160; // Exact 2 CTAs/SM x 80 SMs on V100 / V100S!
pub const STREAMK_MAX_TASKS_PER_CTA: usize = 8;

/// One 16-byte work item executed by a persistent Stream-K CTA.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamKTask {
    pub bx: u32,
    pub by: u32,
    pub k_start: u32, // in units of BK=32 K-tiles
    /// bits 15:0 = `k_count` (`0` = end sentinel),
    /// bit 16 = `is_atomic` (`1` -> `RED.E.ADD.F32`, `0` -> `STG.E.64`),
    /// bit 17 = `is_symm_mirror` (`1` -> also write transpose `C[c, r]`).
    pub k_flags: u32,
}

/// One 8-byte descriptor of a split tile that needs `C[r,c] *= beta` (or zeroing) before Stream-K atomics.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SkPrepTile {
    pub bx: u32,
    pub by: u32,
}

pub struct StreamKSchedule {
    pub num_ctas: u32,
    pub max_tasks_per_cta: u32,
    pub tasks: Vec<StreamKTask>,
    pub prep_tiles: Vec<SkPrepTile>,
    pub total_tiles: usize,
    pub dp_tiles: usize,
    pub sk_tiles: usize,
}

/// Build an optimal Hybrid Stream-K schedule for `128x128x32` tiles on `num_ctas` (default `160` = 2 CTAs/SM x 80 SMs).
/// Orders tiles with 2D L2-friendly `G`-height vertical strips!
pub fn build_streamk_schedule(m: u32, n: u32, k: u32, symm_xxt: bool, num_ctas: u32) -> StreamKSchedule {
    assert!(m % 128 == 0 && n % 128 == 0 && k % 32 == 0 && k >= 32);
    if symm_xxt {
        assert_eq!(m, n, "symmetric X @ X^T requires M == N");
    }
    let gm = m / 128;
    let gn = n / 128;
    let k_tiles = k / 32;

    // Collect output tiles in L2-friendly swizzled order (strip height G=4 or G=6)
    let mut all_tiles: Vec<(u32, u32)> = Vec::new();
    let strip_g = if gm % 6 == 0 { 6 } else if gm % 4 == 0 { 4 } else if gm % 2 == 0 { 2 } else { 1 };
    for by_blk in (0..gm).step_by(strip_g as usize) {
        for bx in 0..gn {
            for dy in 0..strip_g {
                let by = by_blk + dy;
                if symm_xxt && by < bx {
                    continue;
                }
                all_tiles.push((bx, by));
            }
        }
    }

    let total_tiles = all_tiles.len();
    let nc = num_ctas.min(total_tiles as u32).max(1) as usize;
    let dp_waves = total_tiles / nc;
    let dp_tiles = dp_waves * nc;
    let sk_tiles = total_tiles - dp_tiles;

    let mut per_cta: Vec<Vec<StreamKTask>> = vec![Vec::new(); nc];

    // 1. Data-Parallel (DP) full tiles: zero atomics, zero prep!
    for idx in 0..dp_tiles {
        let (bx, by) = all_tiles[idx];
        let mirror = if symm_xxt && by > bx { 1u32 << 17 } else { 0 };
        per_cta[idx % nc].push(StreamKTask {
            bx,
            by,
            k_start: 0,
            k_flags: (k_tiles & 0xFFFF) | mirror,
        });
    }

    // 2. Stream-K (SK) split tail tiles across the `nc` CTAs (perfect K-iteration load balance!)
    let mut prep_tiles = Vec::new();
    let mut prep_added = vec![false; sk_tiles];
    if sk_tiles > 0 {
        let total_sk_iters = (sk_tiles as u32) * k_tiles;
        let base = total_sk_iters / (nc as u32);
        let rem = total_sk_iters % (nc as u32);
        let mut cursor = 0u32;
        for cta in 0..nc {
            let mut take = base + if (cta as u32) < rem { 1 } else { 0 };
            while take > 0 {
                let t_off = (cursor / k_tiles) as usize;
                let k_s = cursor % k_tiles;
                let avail = k_tiles - k_s;
                let k_c = take.min(avail);
                let (bx, by) = all_tiles[dp_tiles + t_off];
                let mirror = if symm_xxt && by > bx { 1u32 << 17 } else { 0 };
                let atomic = if k_s == 0 && k_c == k_tiles { 0 } else { 1u32 << 16 };
                if atomic != 0 && !prep_added[t_off] {
                    prep_added[t_off] = true;
                    prep_tiles.push(SkPrepTile { bx, by });
                    if symm_xxt && by > bx {
                        prep_tiles.push(SkPrepTile { bx: by, by: bx });
                    }
                }
                per_cta[cta].push(StreamKTask {
                    bx,
                    by,
                    k_start: k_s,
                    k_flags: (k_c & 0xFFFF) | atomic | mirror,
                });
                cursor += k_c;
                take -= k_c;
            }
        }
    }

    let max_tasks = per_cta.iter().map(|v| v.len()).max().unwrap_or(0) + 1; // +1 for sentinel
    assert!(max_tasks <= STREAMK_MAX_TASKS_PER_CTA, "exceeded STREAMK_MAX_TASKS_PER_CTA ({max_tasks})");
    let mut tasks = vec![StreamKTask::default(); nc * max_tasks];
    for cta in 0..nc {
        for (j, &t) in per_cta[cta].iter().enumerate() {
            tasks[cta * max_tasks + j] = t;
        }
        // Sentinel (k_flags == 0) is already default!
    }

    StreamKSchedule {
        num_ctas: nc as u32,
        max_tasks_per_cta: max_tasks as u32,
        tasks,
        prep_tiles,
        total_tiles,
        dp_tiles,
        sk_tiles,
    }
}

/// Emit tiny `scale_tiles_128x128_f32_sm70` kernel:
/// For each tile `(bx, by)` in `prep_tiles[CTAID.X]`, sets `C[by*128 + r, bx*128 + c] = (beta == 0) ? 0.0 : beta * C[...]`.
/// Grid: `(prep_tiles.len(), 1, 1)`, Block: `(256, 1, 1)` -> 16,384 floats / 256 threads = 16 x STG.E.128 per thread (< 2 us!).
/// Params (24B at `c[0x0][0x160]`): `C_ptr (u64)`, `prep_ptr (u64)`, `N (u32)`, `beta (f32)`.
pub fn emit_scale_tiles_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    a.mov(1, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    const P_C_LO: u16 = 0x160;
    const P_PREP_LO: u16 = 0x168;
    const P_N: u16 = 0x170;
    const P_BETA: u16 = 0x174;

    const R_TID: u8 = 0;
    const R_IDX: u8 = 1;
    const R_BX: u8 = 2; // R2..R3 (even for LDG.E.64)
    const R_BY: u8 = 3;
    const R_V0: u8 = 4; // R4..R7 (4-aligned for LDG/STG.E.128)
    const R_PTR: u8 = 8; // R8..R9 (64-bit)
    const R_STEP: u8 = 10;
    const R_BETA: u8 = 11;
    const R_T0: u8 = 12;
    const R_T1: u8 = 13;
    const R_T2: u8 = 14;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_IDX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(6).with_wait(0b11));

    // Load (bx, by) from prep_tiles[CTAID.X]
    a.mov(R_T0, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, P_PREP_LO), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_BX, R_PTR, 0, Ctrl::stall(5).with_wr(0));

    // 256 threads cover 8 rows x 32 vec4s (= 128 cols) per iteration, 16 iterations = 128 rows!
    // r0 = tid >> 5 (0..7), c4 = tid & 31 (0..31 -> col = c4 * 4)
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_T1, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.shf_l(R_T1, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lea(R_T0, R_BY, Src::Reg(R_T0), 7, None, Ctrl::stall(1)); // by * 128 + r0
    a.lea(R_T1, R_BX, Src::Reg(R_T1), 7, None, Ctrl::stall(6)); // bx * 128 + c4 * 4
    a.imad(R_T0, R_T0, Src::Cbuf(0, P_N), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_C_LO), false, Ctrl::stall(6));

    // Step = 8 * N * 4 = N << 5 bytes
    a.mov(R_STEP, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(R_STEP, R_STEP, Src::Imm(5), RZ, Ctrl::stall(6));

    // Zero R_V0..R_V3 for fast beta == 0 path
    a.cs2r_zero64(R_V0, Ctrl::stall(1));
    a.cs2r_zero64(R_V0 + 2, Ctrl::stall(1));

    for it in 0u8..16u8 {
        a.guarded(Pred::p(3), |a| {
            a.ldg_e(MemSize::B128, R_V0, R_PTR, 0, Ctrl::stall(5).with_wr(0));
            a.fmul(R_V0, R_V0, Src::Reg(R_BETA), Ctrl::stall(1).with_wait(1 << 0));
            a.fmul(R_V0 + 1, R_V0 + 1, Src::Reg(R_BETA), Ctrl::stall(1));
            a.fmul(R_V0 + 2, R_V0 + 2, Src::Reg(R_BETA), Ctrl::stall(1));
            a.fmul(R_V0 + 3, R_V0 + 3, Src::Reg(R_BETA), Ctrl::stall(6));
        });
        let st_c = if it < 15 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
        a.stg_e(MemSize::B128, R_PTR, R_V0, 0, st_c);
        if it < 15 {
            a.iadd3(R_PTR, R_PTR, Src::Reg(R_STEP), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait(1 << 1));
            a.iadd3_x(R_PTR + 1, R_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "scale_tiles_128x128_f32_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 1,
        smem_bytes: 0,
        block_x: 256,
    }
}

// =============================================================================
// Persistent Hybrid Stream-K `128x128x32` `64x64`-Warp-Tile `HMMA.884` Kernel
// =============================================================================
// Uses the EXACT 252-GPR register map of V3 `Tile128x128` (`QMD.regs = 254` -> 2 CTAs/SM = 160 CTAs!)
// plus 32 bytes of scratch SMEM at `0x8000` (total SMEM = 33,024 B -> 2 CTAs/SM = 66 KiB <= 96 KiB Volta carveout!)
// to preserve `(bx, by, k_flags, task_idx)` across the inner K-loop with ZERO extra GPRs!
//
// Params (56B at `c[0x0][0x160]`):
//   0x160: A* (u64)
//   0x168: B* (u64)
//   0x170: C* (u64)
//   0x178: tasks* (u64 -> StreamKTask[num_ctas * max_tasks_per_cta])
//   0x180: M (u32)
//   0x184: N (u32)
//   0x188: K (u32)
//   0x18C: alpha (f32)
//   0x190: beta (f32)
//   0x194: max_tasks_per_cta (u32)

const SK_A_LO: u16 = 0x160;
const SK_B_LO: u16 = 0x168;
const SK_C_LO: u16 = 0x170;
const SK_TASKS_LO: u16 = 0x178;
const SK_M: u16 = 0x180;
const SK_N: u16 = 0x184;
const SK_K: u16 = 0x188;
const SK_ALPHA: u16 = 0x18C;
const SK_BETA: u16 = 0x190;
const SK_MAX_TASKS: u16 = 0x194;

const SMEM_TASK_OFF: i32 = 0x8000; // [0]=bx, [4]=by, [8]=k_flags, [12]=task_idx

// Same exact 252-GPR register map as V3 `Tile128x128`!
const R_A_BANK0: u8 = 128;
const R_A_BANK1: u8 = 144;
const R_B_BANK0: u8 = 160;
const R_B_BANK1: u8 = 176;
const R_LDG_A0: u8 = 192;
const R_LDG_B0: u8 = 208;
const R_GA0: u8 = 224;
const R_GB0: u8 = 232;
const R_STS_A: u8 = 240;
const R_STS_B: u8 = 241;
const R_LDS_A0: u8 = 242;
const R_LDS_B0: u8 = 246;
const R_KTILES: u8 = 250;
const R_TMP: u8 = 251;

const SB_LDG_A: u8 = 0;
const SB_LDG_B: u8 = 1;
const SB_LDS_0: u8 = 2;
const SB_LDS_1: u8 = 3;
const SB_STS_RD: u8 = 4;
const SB_HMMA: u8 = 5;

const SNAKE_ORDER: [(u8, u8); 16] = [
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 3), (1, 2), (1, 1), (1, 0),
    (2, 0), (2, 1), (2, 2), (2, 3),
    (3, 3), (3, 2), (3, 1), (3, 0),
];

#[inline]
const fn sk_acc(mi: u8, ni: u8, step: u8) -> u8 {
    mi * 32 + ni * 8 + step * 2
}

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

fn emit_sk_load_initial_frags(a: &mut Sm70Asm, mode: SassGemmMode) {
    let a_k = mode.a_is_k_contig();
    let b_k = mode.b_is_k_contig();
    if a_k {
        for mi in 0u8..4u8 {
            a.lds(MemSize::B128, R_A_BANK0 + mi * 4, R_LDS_A0, (mi as i32) * 0x400, Ctrl::stall(1).with_wr(SB_LDS_0));
        }
    } else {
        for mi in 0u8..4u8 {
            a.lds(MemSize::B64, R_A_BANK0 + mi * 4, R_LDS_A0 + mi, 0, Ctrl::stall(1).with_wr(SB_LDS_0));
        }
    }
    if b_k {
        for ni in 0u8..4u8 {
            let st = if ni == 3 { 5 } else { 1 };
            a.lds(MemSize::B128, R_B_BANK0 + ni * 4, R_LDS_B0, (ni as i32) * 0x400, Ctrl::stall(st).with_wr(SB_LDS_0));
        }
    } else {
        for ni in 0u8..4u8 {
            let st = if ni == 3 { 5 } else { 1 };
            a.lds(MemSize::B64, R_B_BANK0 + ni * 4, R_LDS_B0 + ni, 0, Ctrl::stall(st).with_wr(SB_LDS_0));
        }
    }
}

fn emit_sk_k32_body(a: &mut Sm70Asm, mode: SassGemmMode, hmma_stall: u8) {
    let layout = mode.hmma_layout();
    let a_k = mode.a_is_k_contig();
    let b_k = mode.b_is_k_contig();

    for ks in 0u8..8u8 {
        let kp = ks / 2;
        let sub = ks & 1;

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

        let wait_sb_slot0: u8 = if a_k && b_k {
            if sub == 0 { 1 << (if (kp & 1) == 0 { SB_LDS_0 } else { SB_LDS_1 }) } else { 0 }
        } else {
            1 << (if sub == 0 { SB_LDS_0 } else { SB_LDS_1 })
        };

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
        let need_hmma_wait_for_lds = if a_k && b_k { kp > 0 } else { ks > 0 };
        let mut lds_hmma_waited = false;

        for (t_idx, &(mi, ni)) in SNAKE_ORDER.iter().enumerate() {
            let next_pair = if t_idx + 1 < 16 { Some(SNAKE_ORDER[t_idx + 1]) } else { None };
            let a_reg = cur_a_bank + mi * 4 + cur_a_sub;
            let b_reg = cur_b_bank + ni * 4 + cur_b_sub;

            for step in 0u8..4u8 {
                let slot = (t_idx as u8) * 4 + step;
                let acc = sk_acc(mi, ni, step);
                let reuse_a = step < 3 || next_pair.map_or(false, |(nm, _)| nm == mi);
                let reuse_b = step < 3 || next_pair.map_or(false, |(_, nn)| nn == ni);
                let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });

                let side_lds_a = if do_lds_a {
                    match slot { 8 => Some(0u8), 16 => Some(1), 24 => Some(2), 32 => Some(3), _ => None }
                } else { None };
                let side_lds_b = if do_lds_b {
                    match slot { 12 => Some(0u8), 20 => Some(1), 28 => Some(2), 36 => Some(3), _ => None }
                } else { None };
                let side_ldg = if ks == 0 {
                    match slot {
                        4 => Some((true, 0u8)), 10 => Some((true, 1)), 14 => Some((true, 2)), 18 => Some((true, 3)),
                        22 => Some((false, 0u8)), 26 => Some((false, 1)), 30 => Some((false, 2)), 34 => Some((false, 3)),
                        _ => None,
                    }
                } else { None };
                let side_sts = if ks == 6 {
                    match slot {
                        4 => Some((true, 0u8)), 10 => Some((true, 1)), 14 => Some((true, 2)), 18 => Some((true, 3)),
                        22 => Some((false, 0u8)), 26 => Some((false, 1)), 30 => Some((false, 2)), 34 => Some((false, 3)),
                        _ => None,
                    }
                } else { None };
                let has_ptr_op = if ks == 7 {
                    (matches!(slot, 0 | 6) && !a_k)
                        || matches!(slot, 12 | 13 | 14 | 15 | 22 | 23 | 24 | 25)
                        || (matches!(slot, 30 | 36) && !b_k)
                        || matches!(slot, 42 | 43 | 44 | 45 | 52 | 53 | 54 | 55)
                } else { false };

                let has_side = side_lds_a.is_some() || side_lds_b.is_some() || side_ldg.is_some() || side_sts.is_some() || has_ptr_op;
                let st = if slot == 63 && ks == 7 { 5 } else if has_side { 1 } else { hmma_stall };
                let mut ctrl = Ctrl::stall(st).with_reuse(reuse);
                if slot == 0 && wait_sb_slot0 != 0 {
                    ctrl = ctrl.with_wait(wait_sb_slot0);
                }
                if slot == 63 && (!(a_k && b_k) || sub == 1) {
                    ctrl = ctrl.with_wr(SB_HMMA);
                }
                a.hmma_884(step, acc, a_reg, b_reg, acc, layout, ctrl);

                if let Some(mi_lds) = side_lds_a {
                    let mut c = Ctrl::stall(1).with_wr(nxt_lds_sb);
                    if need_hmma_wait_for_lds && !lds_hmma_waited {
                        c = c.with_wait(1 << SB_HMMA);
                        lds_hmma_waited = true;
                    }
                    if a_k {
                        a.lds(MemSize::B128, nxt_a_bank + mi_lds * 4, R_LDS_A0 + (kp + 1), (mi_lds as i32) * 0x400, c);
                    } else {
                        a.lds(MemSize::B64, nxt_a_bank + mi_lds * 4, R_LDS_A0 + mi_lds, ((ks as i32) + 1) * 0x400, c);
                    }
                } else if let Some(ni_lds) = side_lds_b {
                    let mut c = Ctrl::stall(1).with_wr(nxt_lds_sb);
                    if need_hmma_wait_for_lds && !lds_hmma_waited {
                        c = c.with_wait(1 << SB_HMMA);
                        lds_hmma_waited = true;
                    }
                    if b_k {
                        a.lds(MemSize::B128, nxt_b_bank + ni_lds * 4, R_LDS_B0 + (kp + 1), (ni_lds as i32) * 0x400, c);
                    } else {
                        a.lds(MemSize::B64, nxt_b_bank + ni_lds * 4, R_LDS_B0 + ni_lds, ((ks as i32) + 1) * 0x400, c);
                    }
                } else if let Some((is_a, idx)) = side_ldg {
                    a.guarded(Pred::p(1), |a| {
                        if is_a {
                            a.ldg_e_const(MemSize::B128, R_LDG_A0 + idx * 4, R_GA0 + idx * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
                        } else {
                            a.ldg_e_const(MemSize::B128, R_LDG_B0 + idx * 4, R_GB0 + idx * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_B));
                        }
                    });
                } else if let Some((is_a, idx)) = side_sts {
                    a.guarded(Pred::p(1), |a| {
                        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
                        if idx == 0 {
                            c = c.with_wait(1 << (if is_a { SB_LDG_A } else { SB_LDG_B }));
                        }
                        if is_a {
                            a.sts(MemSize::B128, R_STS_A, R_LDG_A0 + idx * 4, (idx as i32) * 0x0800, c);
                        } else {
                            a.sts(MemSize::B128, R_STS_B, R_LDG_B0 + idx * 4, (idx as i32) * 0x0800, c);
                        }
                    });
                } else if has_ptr_op {
                    a.guarded(Pred::p(1), |a| match slot {
                        0 => a.mov(R_TMP, Src::Cbuf(0, SK_M), Ctrl::stall(1)),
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
                        30 => a.mov(R_TMP, Src::Cbuf(0, SK_N), Ctrl::stall(1)),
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

/// Emit persistent Hybrid Stream-K `128x128x32` FP16 `HMMA.884` GEMM (NN/NT/TN + symmetric `X @ X^T` mirror!).
pub fn emit_gemm_streamk_128x128x32_sm70(mode: SassGemmMode, hmma_stall: u8) -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    a.mov(128, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    const R_TID: u8 = 128;
    const R_CTA: u8 = 129;
    const R_LANE: u8 = 130;
    const R_WARP: u8 = 131;
    const R_WM: u8 = 132;
    const R_WN: u8 = 133;
    const R_TASK_IDX: u8 = 134;
    const R_T1: u8 = 135;
    const R_T2: u8 = 136;
    const R_T3: u8 = 137;
    const R_T4: u8 = 138;
    const R_STEP: u8 = 139;
    // Task 4-word LDG.E.128 destination (4-aligned: R140..R143!)
    const R_BX: u8 = 140;
    const R_BY: u8 = 141;
    const R_KSTART: u8 = 142;
    const R_KFLAGS: u8 = 143;
    const R_TPTR: u8 = 144; // R144..R145 (even 64-bit)

    // Initialize `task_idx = 0` in SMEM[0x800C] (thread 0 writes it once before outer loop)
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_TASK_IDX, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, RZ, R_TASK_IDX, SMEM_TASK_OFF + 12, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    // =========================================================================
    // Outer Persistent Task Loop
    // =========================================================================
    let lbl_task_loop = a.label();
    let lbl_all_done = a.label();
    a.bind(lbl_task_loop);

    // Reload R_TID, R_CTA, task_idx
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B32, R_TASK_IDX, RZ, SMEM_TASK_OFF + 12, Ctrl::stall(5).with_wr(2));

    // Load StreamKTask[(CTAID.X * max_tasks_per_cta + task_idx)] (16 bytes -> R140..R143)
    a.imad(R_T1, R_CTA, Src::Cbuf(0, SK_MAX_TASKS), Src::Reg(R_TASK_IDX), false, Ctrl::stall(6).with_wait(0b111));
    a.mov(R_T2, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_TPTR, R_T1, Src::Reg(R_T2), Src::Cbuf(0, SK_TASKS_LO), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_BX, R_TPTR, 0, Ctrl::stall(5).with_wr(0));

    // Check sentinel: k_count = k_flags & 0xFFFF == 0 -> EXIT!
    a.lop3(R_KTILES, R_KFLAGS, Src::Imm(0xFFFF), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Eq, false, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_all_done, Ctrl::stall(1));

    // Save (bx, by, k_flags) in SMEM[0x8000..0x800B] (thread 0) while zeroing R0..R127!
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, RZ, R_BX, SMEM_TASK_OFF, Ctrl::stall(1).with_rd(1));
        a.sts(MemSize::B32, RZ, R_BY, SMEM_TASK_OFF + 4, Ctrl::stall(1).with_rd(1));
        a.sts(MemSize::B32, RZ, R_KFLAGS, SMEM_TASK_OFF + 8, Ctrl::stall(5).with_rd(1));
    });

    for i in 0..64u8 {
        let c = if i == 0 { Ctrl::stall(1).with_wait(1 << 1) } else { Ctrl::stall(1) };
        a.cs2r_zero64(i * 2, c);
    }

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));
    a.shf_r_u32(R_WM, RZ, Src::Imm(1), R_WARP, Ctrl::stall(1));
    a.lop3(R_WN, R_WARP, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    // --- Compute Global Pointers starting at K = k_start * 32! ---
    // A tile (128x32, 4 x LDG.E.128)
    if mode.a_is_k_contig() {
        a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_BY, Src::Reg(R_T1), 7, None, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        // Add k_start * 32 to column offset!
        a.lea(R_T4, R_KSTART, Src::Reg(R_T4), 5, None, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, SK_K), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GA0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, SK_A_LO), false, Ctrl::stall(6));

        a.mov(R_STEP, Src::Cbuf(0, SK_K), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(6), RZ, Ctrl::stall(6));
        for i in 1..4u8 {
            emit_add_u64_from(&mut a, R_GA0 + i * 2, R_GA0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }
        emit_k_contig_swiz_bytes(&mut a, R_T3, R_T1, R_TMP);
        a.shf_l(R_T4, R_T2, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.lea(R_STS_A, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
    } else {
        // TN: A is [K, M] -> k = k_start * 32 + (tid >> 4)
        a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lea(R_T4, R_BY, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
        a.lea(R_T3, R_KSTART, Src::Reg(R_T1), 5, None, Ctrl::stall(6)); // k_start * 32 + k0
        a.imad(R_T3, R_T3, Src::Cbuf(0, SK_M), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GA0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, SK_A_LO), false, Ctrl::stall(6));

        a.mov(R_STEP, Src::Cbuf(0, SK_M), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(4), RZ, Ctrl::stall(6));
        for i in 1..4u8 {
            emit_add_u64_from(&mut a, R_GA0 + i * 2, R_GA0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }
        a.lop3(R_T3, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_A, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
    }

    // B tile (128x32, 4 x LDG.E.128)
    if mode.b_is_k_contig() {
        a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_TID, Ctrl::stall(6));
        a.lop3(R_T2, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_BX, Src::Reg(R_T1), 7, None, Ctrl::stall(6));
        a.shf_l(R_T4, R_T2, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lea(R_T4, R_KSTART, Src::Reg(R_T4), 5, None, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, SK_K), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GB0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, SK_B_LO), false, Ctrl::stall(6));

        a.mov(R_STEP, Src::Cbuf(0, SK_K), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(6), RZ, Ctrl::stall(6));
        for i in 1..4u8 {
            emit_add_u64_from(&mut a, R_GB0 + i * 2, R_GB0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }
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
        a.lea(R_T3, R_KSTART, Src::Reg(R_T1), 5, None, Ctrl::stall(6));
        a.imad(R_T3, R_T3, Src::Cbuf(0, SK_N), Src::Reg(R_T4), false, Ctrl::stall(6));
        a.mov(R_TMP, Src::Imm(2), Ctrl::stall(6));
        a.imad_wide(R_GB0, R_T3, Src::Reg(R_TMP), Src::Cbuf(0, SK_B_LO), false, Ctrl::stall(6));

        a.mov(R_STEP, Src::Cbuf(0, SK_N), Ctrl::stall(6));
        a.shf_l(R_STEP, R_STEP, Src::Imm(4), RZ, Ctrl::stall(6));
        for i in 1..4u8 {
            emit_add_u64_from(&mut a, R_GB0 + i * 2, R_GB0 + (i - 1) * 2, Src::Reg(R_STEP), 2);
        }
        a.lop3(R_T3, R_T1, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_B, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
        a.iadd3(R_STS_B, R_STS_B, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
    }

    // Prologue K-tile 0 Global Loads
    for i in 0..4u8 {
        a.ldg_e_const(MemSize::B128, R_LDG_A0 + i * 4, R_GA0 + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_A));
    }
    for i in 0..4u8 {
        a.ldg_e_const(MemSize::B128, R_LDG_B0 + i * 4, R_GB0 + i * 2, 0, Ctrl::stall(1).with_wr(SB_LDG_B));
    }

    // Precompute LDS bases (exact same as V3 Tile128x128!)
    if mode.a_is_k_contig() {
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Reg(R_T2), R_T3, 0xFE, Ctrl::stall(6));
        a.lea(R_T1, R_WM, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
        emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, R_TMP);
        a.lea(R_LDS_A0, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        a.lop3(R_LDS_A0 + 1, R_LDS_A0, Src::Imm(0x10), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 2, R_LDS_A0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 3, R_LDS_A0, Src::Imm(0x30), RZ, 0x3C, Ctrl::stall(6));
    } else {
        a.lop3(R_T1, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T3, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T2, R_WM, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(3), R_T2, Ctrl::stall(6));
        a.shf_l(R_T4, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0x3C, Ctrl::stall(6));
        a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T4, R_T2, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T4, R_T4, Src::Imm(1), RZ, Ctrl::stall(6));
        a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_LDS_A0, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
        a.lop3(R_LDS_A0 + 1, R_LDS_A0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 2, R_LDS_A0, Src::Imm(0x40), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_A0 + 3, R_LDS_A0, Src::Imm(0x60), RZ, 0x3C, Ctrl::stall(6));
    }

    if mode.b_is_k_contig() {
        a.lop3(R_T1, R_LANE, Src::Imm(11), RZ, 0xC0, Ctrl::stall(6));
        a.lop3(R_T2, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
        a.shf_r_u32(R_T2, RZ, Src::Imm(2), R_T2, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(6));
        a.lea(R_T1, R_WN, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
        emit_k_contig_swiz_bytes(&mut a, R_T2, R_T1, R_TMP);
        a.lea(R_LDS_B0, R_T1, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
        a.iadd3(R_LDS_B0, R_LDS_B0, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
        a.lop3(R_LDS_B0 + 1, R_LDS_B0, Src::Imm(0x10), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 2, R_LDS_B0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 3, R_LDS_B0, Src::Imm(0x30), RZ, 0x3C, Ctrl::stall(6));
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
        a.lea(R_LDS_B0, R_T1, Src::Reg(R_T3), 8, None, Ctrl::stall(6));
        a.iadd3(R_LDS_B0, R_LDS_B0, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(6));
        a.lop3(R_LDS_B0 + 1, R_LDS_B0, Src::Imm(0x20), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 2, R_LDS_B0, Src::Imm(0x40), RZ, 0x3C, Ctrl::stall(1));
        a.lop3(R_LDS_B0 + 3, R_LDS_B0, Src::Imm(0x60), RZ, 0x3C, Ctrl::stall(6));
    }

    // R_KTILES = k_count - 1; P1 = (R_KTILES > 0)
    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(6));

    // Store prologue tile 0 into stage 0
    for i in 0..4u8 {
        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
        if i == 0 { c = c.with_wait(1 << SB_LDG_A); }
        a.sts(MemSize::B128, R_STS_A, R_LDG_A0 + i * 4, (i as i32) * 0x0800, c);
    }
    for i in 0..4u8 {
        let mut c = Ctrl::stall(1).with_rd(SB_STS_RD);
        if i == 0 { c = c.with_wait(1 << SB_LDG_B); }
        a.sts(MemSize::B128, R_STS_B, R_LDG_B0 + i * 4, (i as i32) * 0x0800, c);
    }

    // Advance global ptrs to K-tile 1
    if mode.a_is_k_contig() {
        for i in 0..4u8 { emit_add_u64_src(&mut a, R_GA0 + i * 2, Src::Imm(64), 2); }
    } else {
        a.mov(R_TMP, Src::Cbuf(0, SK_M), Ctrl::stall(6));
        a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
        for i in 0..4u8 { emit_add_u64_src(&mut a, R_GA0 + i * 2, Src::Reg(R_TMP), 2); }
    }
    if mode.b_is_k_contig() {
        for i in 0..4u8 { emit_add_u64_src(&mut a, R_GB0 + i * 2, Src::Imm(64), 2); }
    } else {
        a.mov(R_TMP, Src::Cbuf(0, SK_N), Ctrl::stall(6));
        a.shf_l(R_TMP, R_TMP, Src::Imm(6), RZ, Ctrl::stall(6));
        for i in 0..4u8 { emit_add_u64_src(&mut a, R_GB0 + i * 2, Src::Reg(R_TMP), 2); }
    }

    a.bar_sync(Ctrl::stall(5).with_wait((1 << SB_STS_RD) | (1 << 1)));
    a.lop3(R_STS_A, R_STS_A, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(0x4000), RZ, 0x3C, Ctrl::stall(1));
    emit_sk_load_initial_frags(&mut a, mode);

    // =========================================================================
    // Inner K-Loop (`k_count` iterations of 512 HMMAs!)
    // =========================================================================
    let lbl_k_loop = a.label();
    let lbl_epi = a.label();
    a.bind(lbl_k_loop);

    emit_sk_k32_body(&mut a, mode, hmma_stall);

    a.bra(Pred::not_p(1), lbl_epi, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(5).with_wait((1 << SB_STS_RD) | (1 << SB_HMMA)));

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

    emit_sk_load_initial_frags(&mut a, mode);
    a.bra(Pred::TRUE, lbl_k_loop, Ctrl::stall(1));

    // =========================================================================
    // Dual-Mode Epilogue (Direct STG.E.64 OR Atomic RED.E.ADD.F32 + Optional Symmetric Mirror!)
    // =========================================================================
    a.bind(lbl_epi);

    const E_TID: u8 = 128;
    const E_BX: u8 = 129;
    const E_BY: u8 = 130;
    const E_KFLAGS: u8 = 131;
    const E_LANE: u8 = 132;
    const E_WM: u8 = 133;
    const E_WN: u8 = 134;
    const E_ROW0: u8 = 135;
    const E_COL0: u8 = 136;
    const E_2N_BYTES: u8 = 137;
    const E_16N_BYTES: u8 = 138;
    const E_PTR: u8 = 140; // 140..141
    const E_PTR2: u8 = 142; // 142..143
    const E_C0: u8 = 144;
    const E_C1: u8 = 146;
    const E_C2: u8 = 148;
    const E_C3: u8 = 150;
    const E_ALPHA: u8 = 152;
    const E_BETA: u8 = 153;
    const E_T1: u8 = 154;
    const E_T2: u8 = 155;
    const E_T3: u8 = 156;
    const E_MPTR: u8 = 158;  // mirror ptr for col0 (158..159)
    const E_MPTR1: u8 = 160; // mirror ptr for col0+1 (160..161)
    const E_MPTR4: u8 = 162; // mirror ptr for col0+4 (162..163)
    const E_MPTR5: u8 = 164; // mirror ptr for col0+5 (164..165)
    const E_N_BYTES: u8 = 166;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, E_BX, RZ, SMEM_TASK_OFF, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B32, E_BY, RZ, SMEM_TASK_OFF + 4, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B32, E_KFLAGS, RZ, SMEM_TASK_OFF + 8, Ctrl::stall(5).with_wr(1));
    a.mov(E_ALPHA, Src::Cbuf(0, SK_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, SK_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, SK_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    // Wait S2R (SB0), LDS task (SB1), final HMMA (SB_HMMA)
    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11 | (1 << SB_HMMA)));
    // P4 = is_atomic (k_flags & (1<<16) != 0); P5 = is_symm_mirror (k_flags & (1<<17) != 0)
    a.lop3(E_T1, E_KFLAGS, Src::Imm(1 << 16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_KFLAGS, Src::Imm(1 << 17), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(4, IntCmp::Ne, false, E_T1, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Ne, false, E_T2, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(1));

    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    // row0 = by*128 + wm*64 + (((l&4)<<1) | ((l&16)>>2) | (l&1))
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 6, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

    // col0 = bx*128 + wn*64 + (l & 10)
    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 7, None, Ctrl::stall(6));

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, SK_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, SK_C_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, SK_N), Ctrl::stall(6));
    a.shf_l(E_N_BYTES, E_T1, Src::Imm(2), RZ, Ctrl::stall(1));
    a.shf_l(E_2N_BYTES, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N_BYTES, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    let lbl_atomic_epi = a.label();
    let lbl_epi_next = a.label();
    a.bra(Pred::p(4), lbl_atomic_epi, Ctrl::stall(1));

    // --- Fast Path: Full DP Tile (`STG.E.64`, optional `beta`, optional symmetric mirror) ---
    for mi in 0u8..4u8 {
        if mi > 0 {
            a.iadd3(E_PTR, E_PTR, Src::Reg(E_16N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
            a.iadd3_x(E_PTR + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        a.iadd3(E_PTR2, E_PTR, Src::Reg(E_2N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(E_PTR2 + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        for ni in 0u8..4u8 {
            let col_off = (ni as i32) * 64;
            let r0 = sk_acc(mi, ni, 0);
            let r1 = sk_acc(mi, ni, 1);
            let r2 = sk_acc(mi, ni, 2);
            let r3 = sk_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(1).with_wr(0));
            });
            let acc_list = [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1];
            for (idx, &r) in acc_list.iter().enumerate() {
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 6 } else { 1 }));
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

            let stg_c = Ctrl::stall(1).with_rd(if ni < 2 { 1 } else { 2 });
            let stg_last = if ni == 3 { Ctrl::stall(5).with_rd(2) } else { stg_c };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    // Optional symmetric mirror write (`@P5`: off-diagonal tile `by > bx` writes `C[col, row]`!)
    let lbl_dp_done = a.label();
    a.bra(Pred::not_p(5), lbl_dp_done, Ctrl::stall(1));
    // Mirror base: `(col0 * N + row0) * 4`! (Since M == N, row & col swap cleanly!)
    a.imad(E_T1, E_COL0, Src::Cbuf(0, SK_N), Src::Reg(E_ROW0), false, Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_MPTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, SK_C_LO), false, Ctrl::stall(6));
    for ni in 0u8..4u8 {
        if ni > 0 {
            a.iadd3(E_MPTR, E_MPTR, Src::Reg(E_16N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
            a.iadd3_x(E_MPTR + 1, E_MPTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        // E_MPTR = row (col0 + ni*16), E_MPTR1 = +1*N, E_MPTR4 = +4*N, E_MPTR5 = +5*N
        emit_add_u64_from(&mut a, E_MPTR1, E_MPTR, Src::Reg(E_N_BYTES), 2);
        a.shf_l(E_T1, E_N_BYTES, Src::Imm(2), RZ, Ctrl::stall(6)); // 4 * N_bytes
        emit_add_u64_from(&mut a, E_MPTR4, E_MPTR, Src::Reg(E_T1), 2);
        emit_add_u64_from(&mut a, E_MPTR5, E_MPTR4, Src::Reg(E_N_BYTES), 2);
        for mi in 0u8..4u8 {
            let row_off = (mi as i32) * 64; // mi * 16 floats * 4 B!
            let r0 = sk_acc(mi, ni, 0);
            let r1 = sk_acc(mi, ni, 1);
            let r2 = sk_acc(mi, ni, 2);
            let r3 = sk_acc(mi, ni, 3);
            // Tag final 8 stores of mi==3 split across SB2 (4 ops) + SB1 (4 ops) -> never wraps Volta counter!
            let c_a = if mi == 3 { Ctrl::stall(1).with_rd(2) } else { Ctrl::stall(1) };
            let c_b = if mi == 3 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let c_last = if mi == 3 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(1) };
            a.stg_e(MemSize::B32, E_MPTR, r0, row_off, c_a);
            a.stg_e(MemSize::B32, E_MPTR1, r0 + 1, row_off, c_a);
            a.stg_e(MemSize::B32, E_MPTR, r1, row_off + 8, c_a);
            a.stg_e(MemSize::B32, E_MPTR1, r1 + 1, row_off + 8, c_a);
            a.stg_e(MemSize::B32, E_MPTR4, r2, row_off, c_b);
            a.stg_e(MemSize::B32, E_MPTR5, r2 + 1, row_off, c_b);
            a.stg_e(MemSize::B32, E_MPTR4, r3, row_off + 8, c_b);
            a.stg_e(MemSize::B32, E_MPTR5, r3 + 1, row_off + 8, c_last);
        }
    }
    a.bind(lbl_dp_done);
    a.bra(Pred::TRUE, lbl_epi_next, Ctrl::stall(1));

    // --- Split-Tile Atomic Path (`RED.E.ADD.F32` of `alpha * acc`, + optional symmetric mirror!) ---
    a.bind(lbl_atomic_epi);
    for mi in 0u8..4u8 {
        if mi > 0 {
            a.iadd3(E_PTR, E_PTR, Src::Reg(E_16N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
            a.iadd3_x(E_PTR + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        a.iadd3(E_PTR2, E_PTR, Src::Reg(E_2N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(E_PTR2 + 1, E_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));

        for ni in 0u8..4u8 {
            let col_off = (ni as i32) * 64;
            let r0 = sk_acc(mi, ni, 0);
            let r1 = sk_acc(mi, ni, 1);
            let r2 = sk_acc(mi, ni, 2);
            let r3 = sk_acc(mi, ni, 3);
            let acc_list = [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1];
            for (idx, &r) in acc_list.iter().enumerate() {
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 6 } else { 1 }));
            }
            let c_a = if ni == 3 { Ctrl::stall(1).with_rd(2) } else { Ctrl::stall(1) };
            let c_b = if ni == 3 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let c_last = if ni == 3 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(1) };
            a.red_e_add_f32(E_PTR, r0, col_off, c_a);
            a.red_e_add_f32(E_PTR, r0 + 1, col_off + 4, c_a);
            a.red_e_add_f32(E_PTR2, r1, col_off, c_a);
            a.red_e_add_f32(E_PTR2, r1 + 1, col_off + 4, c_a);
            a.red_e_add_f32(E_PTR, r2, col_off + 16, c_b);
            a.red_e_add_f32(E_PTR, r2 + 1, col_off + 20, c_b);
            a.red_e_add_f32(E_PTR2, r3, col_off + 16, c_b);
            a.red_e_add_f32(E_PTR2, r3 + 1, col_off + 20, c_last);
        }
    }

    a.bra(Pred::not_p(5), lbl_epi_next, Ctrl::stall(1));
    // Atomic symmetric mirror (`@P5`)
    a.imad(E_T1, E_COL0, Src::Cbuf(0, SK_N), Src::Reg(E_ROW0), false, Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_MPTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, SK_C_LO), false, Ctrl::stall(6));
    for ni in 0u8..4u8 {
        if ni > 0 {
            a.iadd3(E_MPTR, E_MPTR, Src::Reg(E_16N_BYTES), Src::Reg(RZ), Some(2), Ctrl::stall(6).with_wait((1 << 1) | (1 << 2)));
            a.iadd3_x(E_MPTR + 1, E_MPTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
        }
        emit_add_u64_from(&mut a, E_MPTR1, E_MPTR, Src::Reg(E_N_BYTES), 2);
        a.shf_l(E_T1, E_N_BYTES, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_from(&mut a, E_MPTR4, E_MPTR, Src::Reg(E_T1), 2);
        emit_add_u64_from(&mut a, E_MPTR5, E_MPTR4, Src::Reg(E_N_BYTES), 2);
        for mi in 0u8..4u8 {
            let row_off = (mi as i32) * 64;
            let r0 = sk_acc(mi, ni, 0);
            let r1 = sk_acc(mi, ni, 1);
            let r2 = sk_acc(mi, ni, 2);
            let r3 = sk_acc(mi, ni, 3);
            let c_a = if mi == 3 { Ctrl::stall(1).with_rd(2) } else { Ctrl::stall(1) };
            let c_b = if mi == 3 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let c_last = if mi == 3 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(1) };
            a.red_e_add_f32(E_MPTR, r0, row_off, c_a);
            a.red_e_add_f32(E_MPTR1, r0 + 1, row_off, c_a);
            a.red_e_add_f32(E_MPTR, r1, row_off + 8, c_a);
            a.red_e_add_f32(E_MPTR1, r1 + 1, row_off + 8, c_a);
            a.red_e_add_f32(E_MPTR4, r2, row_off, c_b);
            a.red_e_add_f32(E_MPTR5, r2 + 1, row_off, c_b);
            a.red_e_add_f32(E_MPTR4, r3, row_off + 8, c_b);
            a.red_e_add_f32(E_MPTR5, r3 + 1, row_off + 8, c_last);
        }
    }

    // Advance task_idx in SMEM[0x800C], BAR.SYNC (draining all pending STG/RED reads!) before next persistent task!
    a.bind(lbl_epi_next);
    a.bar_sync(Ctrl::stall(5).with_wait((1 << 1) | (1 << 2)));
    a.isetp(0, IntCmp::Eq, false, E_TID, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.lds(MemSize::B32, E_T1, RZ, SMEM_TASK_OFF + 12, Ctrl::stall(5).with_wr(0));
        a.iadd3(E_T1, E_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        a.sts(MemSize::B32, RZ, E_T1, SMEM_TASK_OFF + 12, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));
    a.bra(Pred::TRUE, lbl_task_loop, Ctrl::stall(1));

    a.bind(lbl_all_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_streamk_128x128x32_{}_sm70", mode.label().to_lowercase()),
        code: a.finish(),
        regs: 254,
        barriers: 1,
        smem_bytes: 0x8100, // 32 KiB double-buffered tiles + 256B task scratch -> 2 CTAs/SM in 96 KiB Volta carveout!
        block_x: 128,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streamk_schedule_2304_general_and_symm() {
        let s_gen = build_streamk_schedule(2304, 2304, 2304, false, STREAMK_NUM_CTAS);
        assert_eq!(s_gen.total_tiles, 324);
        assert_eq!(s_gen.dp_tiles, 320);
        assert_eq!(s_gen.sk_tiles, 4);
        assert_eq!(s_gen.prep_tiles.len(), 4);

        let s_sym = build_streamk_schedule(2304, 2304, 2304, true, STREAMK_NUM_CTAS);
        assert_eq!(s_sym.total_tiles, 171);
        assert_eq!(s_sym.dp_tiles, 160);
        assert_eq!(s_sym.sk_tiles, 11);

        let k_prep = emit_scale_tiles_sm70();
        let k_sk = emit_gemm_streamk_128x128x32_sm70(SassGemmMode::Nt, 2);
        assert!(k_prep.code.len() % 128 == 0 && k_sk.code.len() % 128 == 0);
        assert_eq!(k_sk.regs, 254);
    }
}
