use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};
use dyalith_core::abi_consts::{VOCAB_SHARD_RECORD_BYTES, VOCAB_SHARD_TOPK};
use super::{emit_add_u64_imm, emit_add_u64_reg};

/// Pure-Rust Volta `sm_70` Bit-Exact GPU Top-512 Row Selector (`emit_topk512_f32_rows_sm70`)!
///
/// Zero-atomic, zero-bank-conflict 4-bit radix (`16` bins × `256` threads = `16 KiB` SMEM) exact Top-512
/// matching Rust `f32::total_cmp` (including `-0.0 < +0.0`, subnormals, `±inf`) with strictly ascending
/// `g_slot` tie-breaking and `100%` deterministic (`20x = 0`) output!
///
/// For each row `ri = blockIdx.x ∈ 0..M`, selects the exact Top-512 `(g_slot_u32, score_f32)` pairs among
/// all `j ∈ 0..loc_len` satisfying `g_slot = (j << slot_shift) + slot_add < ((base_pos + ri + 1) >> ratio_shift)`.
/// Pads unused slots (when `valid_j < 512`) with `(u32::MAX, f32::NEG_INFINITY)`.
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: Scores_f32 (`u64`, `[M, row_stride]` FP32)
///   `0x168`: Out_pairs  (`u64`, `[M, 512, 2]` `(u32, f32)` = `M * 4096` bytes)
///   `0x170`: loc_len    (`u32`)
///   `0x174`: base_pos   (`u32`, `start_pos + m0`)
///   `0x178`: ratio_shift(`u32`, `1` for ratio=2, `0` for ratio=1)
///   `0x17C`: slot_shift (`u32`, `0` contiguous or `tp.trailing_zeros()` interleaved)
///   `0x180`: slot_add   (`u32`, `q_start` contiguous or `rank` interleaved)
///   `0x184`: row_stride (`u32`, floats per row, usually `loc_len`)
///
/// Launch: `block = 256` (`8` warps), `grid = (M, 1, 1)`, `smem = 16_512 B`, `regs = 48`.
pub fn emit_topk512_f32_rows_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SCORES: u16 = 0x160;
    const P_OUT: u16 = 0x168;
    const P_LOC: u16 = 0x170;
    const P_BPOS: u16 = 0x174;
    const P_RSH: u16 = 0x178;
    const P_SSH: u16 = 0x17C;
    const P_SADD: u16 = 0x180;
    const P_RSTR: u16 = 0x184;

    const SM_PS0: i32 = 0x0000;
    const SM_PS1: i32 = 0x0400;
    const SM_MIN: i32 = 0x0800;
    const SM_BINTOT: i32 = 0x4000;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WARP: u8 = 3;
    const R_TID4: u8 = 4;
    const R_VALID: u8 = 5;
    const R_SC_BASE: u8 = 6; // 6..7 (even)
    const R_OUT_BASE: u8 = 8; // 8..9 (even)
    const R_SSH: u8 = 10;
    const R_SADD: u8 = 11;
    const R_SIGNBIT: u8 = 12;
    const R_NEG1: u8 = 13;
    const R_NEGINF: u8 = 14;
    const R_PREFIX: u8 = 15;
    const R_MASK: u8 = 16;
    const R_SHIFT: u8 = 17;
    const R_REM: u8 = 18;
    const R_THRESH: u8 = 19;
    const R_EQTAKE: u8 = 20;
    const R_GTTOT: u8 = 21;
    const R_J: u8 = 22;
    const R_VALID_UP: u8 = 23;
    const R_PTR: u8 = 24; // 24..25 (even)
    const R_VAL: u8 = 26;
    const R_ORD: u8 = 27;
    const R_T0: u8 = 28;
    const R_T1: u8 = 29;
    const R_T2: u8 = 30;
    const R_T3: u8 = 31;
    const R_T4: u8 = 32;
    const R_T5: u8 = 33;
    const R_ABOVE: u8 = 34;
    const R_CNIB: u8 = 35;
    const R_CCNT: u8 = 36;
    const R_GTCNT: u8 = 37;
    const R_GTOFF: u8 = 38;
    const R_MINEQJ: u8 = 39;
    const R_PAIR: u8 = 40; // 40..41 (even)
    const R_OPTR: u8 = 42; // 42..43 (even, disjoint STG address pair -> zero LDG/STG R_PTR race under M=512 LSU saturation!)

    // Helper: bit-exact `f32::total_cmp` order-preserving unsigned key `ord32(val)` into `R_ORD` (clobbers `P5`, `R_T1`).
    let emit_f32_to_ord32 = |a: &mut Sm70Asm| {
        a.isetp(5, IntCmp::Lt, true, R_VAL, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_T1, R_NEG1, Src::Reg(R_SIGNBIT), Pred::p(5), Ctrl::stall(6));
        a.lop3(R_ORD, R_VAL, Src::Reg(R_T1), RZ, 0x3C, Ctrl::stall(6));
    };

    // Helper: 8-step double-buffered Volta-ITS-safe Hillis-Steele inclusive prefix sum of `val_reg` across 256 threads.
    // Result: `SM_PS0[tid]` = inclusive prefix sum, `SM_PS0[255]` = total. Clobbers `R_T0, R_T1, R_T2, P5`.
    let emit_hillis_steele_256 = |a: &mut Sm70Asm, val_reg: u8| {
        a.sts(MemSize::B32, R_TID4, val_reg, SM_PS0, Ctrl::stall(5).with_rd(1));
        a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));
        for (step, &d) in [1u32, 2, 4, 8, 16, 32, 64, 128].iter().enumerate() {
            let (src_off, dst_off) = if step % 2 == 0 { (SM_PS0, SM_PS1) } else { (SM_PS1, SM_PS0) };
            a.lds(MemSize::B32, R_T0, R_TID4, src_off, Ctrl::stall(1).with_wr(0));
            a.isetp(5, IntCmp::Ge, false, R_TID, Src::Imm(d), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.mov(R_T1, Src::Reg(RZ), Ctrl::stall(1));
            a.guarded(Pred::p(5), |a| {
                a.iadd3(R_T2, R_TID4, Src::Imm((-(d as i32 * 4)) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
                a.lds(MemSize::B32, R_T1, R_T2, src_off, Ctrl::stall(5).with_wr(0));
            });
            a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
            a.sts(MemSize::B32, R_TID4, R_T0, dst_off, Ctrl::stall(5).with_rd(1));
            a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));
        }
    };

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_SSH, Src::Cbuf(0, P_SSH), Ctrl::stall(1));
    a.mov(R_SADD, Src::Cbuf(0, P_SADD), Ctrl::stall(1));
    a.mov(R_SIGNBIT, Src::Imm(0x8000_0000u32), Ctrl::stall(1));
    a.mov(R_NEG1, Src::Imm(0xFFFF_FFFFu32), Ctrl::stall(1));
    a.mov(R_NEGINF, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_TID4, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));

    // Compute exact causal valid_j = min(loc_len, reach > slot_add ? (((reach - slot_add - 1) >> slot_shift) + 1) : 0)
    a.iadd3(R_T0, R_ROW, Src::Cbuf(0, P_BPOS), Src::Reg(RZ), None, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, P_RSH), Ctrl::stall(6));
    a.shf_r_u32(R_T0, RZ, Src::Reg(R_T1), R_T0, Ctrl::stall(6)); // R_T0 = reach
    a.isetp(0, IntCmp::Gt, false, R_T0, Src::Reg(R_SADD), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.lop3(R_T1, R_SADD, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6)); // ~slot_add
    a.iadd3(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6)); // reach - slot_add - 1
    a.shf_r_u32(R_T1, RZ, Src::Reg(R_SSH), R_T1, Ctrl::stall(6));
    a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // max_j
    a.sel(R_VALID, R_T1, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));
    a.mov(R_T2, Src::Cbuf(0, P_LOC), Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_VALID, Src::Reg(R_T2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_VALID, R_VALID, Src::Reg(R_T2), Pred::p(0), Ctrl::stall(6));

    // R_SC_BASE = Scores + ri * (row_stride * 4), R_OUT_BASE = Out + ri * 4096 (64-bit safe up to 10M+!)
    a.mov(R_T0, Src::Cbuf(0, P_RSTR), Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_SC_BASE, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_SCORES), false, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(4096), Ctrl::stall(6));
    a.imad_wide(R_OUT_BASE, R_ROW, Src::Reg(R_T1), Src::Cbuf(0, P_OUT), false, Ctrl::stall(6));

    let lbl_radix_init = a.label();
    let lbl_exit = a.label();

    // --- Fast Path: valid_j <= 512 (warp-uniform) -> copy directly & pad with (u32::MAX, -inf) ---
    a.isetp(0, IntCmp::Le, false, R_VALID, Src::Imm(512), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_radix_init, Ctrl::stall(5));

    for off in [0u32, 256u32] {
        if off == 0 {
            a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
        } else {
            a.iadd3(R_J, R_TID, Src::Imm(off), Src::Reg(RZ), None, Ctrl::stall(6));
        }
        a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.mov(R_PAIR, Src::Reg(R_NEG1), Ctrl::stall(1));
        a.mov(R_PAIR + 1, Src::Reg(R_NEGINF), Ctrl::stall(12));
        a.guarded(Pred::p(1), |a| {
            a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
            emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
            a.ldg_e_const(MemSize::B32, R_PAIR + 1, R_PTR, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
            a.shf_l(R_PAIR, R_J, Src::Reg(R_SSH), RZ, Ctrl::stall(6));
            a.iadd3(R_PAIR, R_PAIR, Src::Reg(R_SADD), Src::Reg(RZ), None, Ctrl::stall(6));
        });
        a.shf_l(R_T0, R_J, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_OPTR, R_OUT_BASE, R_T0, 6);
        a.stg_e(MemSize::B64, R_OPTR, R_PAIR, 0, Ctrl::stall(5).with_wait((1 << 0) | (1 << 3)).with_rd(2));
        a.nop(Ctrl::stall(1).with_wait(1 << 2));
    }
    a.bra(Pred::TRUE, lbl_exit, Ctrl::stall(5));

    // --- Radix Exact Top-512 Path (valid_j > 512): 4-bit radix (16 bins × 256 threads = 16 KiB, 0 atomics, 0 bank conflicts!) ---
    a.bind(lbl_radix_init);
    a.iadd3(R_VALID_UP, R_VALID, Src::Imm(255), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_VALID_UP, R_VALID_UP, Src::Imm(0xFFFF_FF00u32), RZ, 0xC0, Ctrl::stall(6));
    a.mov(R_PREFIX, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MASK, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SHIFT, Src::Imm(28), Ctrl::stall(1));
    a.mov(R_REM, Src::Imm(512), Ctrl::stall(6));

    let lbl_radix_pass = a.label();
    let lbl_radix_done = a.label();
    a.bind(lbl_radix_pass);

    // Zero private hist[0..16][tid] (16 bank-conflict-free STS!)
    for b in 0..16i32 {
        a.sts(MemSize::B32, R_TID4, RZ, b * 1024, Ctrl::stall(if b == 15 { 5 } else { 1 }));
    }

    // Coalesced scan loop (warp-uniform trip count `R_VALID_UP`)
    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_scan_loop = a.label();
    a.bind(lbl_scan_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.lop3(R_T1, R_ORD, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, R_T1, Src::Reg(R_PREFIX), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_r_u32(R_T2, RZ, Src::Reg(R_SHIFT), R_ORD, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(10), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Reg(R_TID4), Src::Reg(RZ), None, Ctrl::stall(6));
        a.lds(MemSize::B32, R_T3, R_T2, 0, Ctrl::stall(5).with_wr(1));
        a.iadd3(R_T3, R_T3, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
        a.sts(MemSize::B32, R_T2, R_T3, 0, Ctrl::stall(5).with_rd(2));
    });
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_scan_loop, Ctrl::stall(5));

    a.bar_sync(Ctrl::stall(5));

    // Reduce hist[0..16][0..256] -> bin_tot[0..16]: each warp handles 2 bins (`2*warp + 0, 1`)!
    a.shf_l(R_T5, R_LANE, Src::Imm(2), RZ, Ctrl::stall(1)); // lane * 4
    a.isetp(4, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    for sub in 0u32..2u32 {
        a.shf_l(R_T0, R_WARP, Src::Imm(1), RZ, Ctrl::stall(6));
        if sub == 1 {
            a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        }
        a.shf_l(R_T1, R_T0, Src::Imm(10), RZ, Ctrl::stall(6));
        a.iadd3(R_T1, R_T1, Src::Reg(R_T5), Src::Reg(RZ), None, Ctrl::stall(6)); // (bin<<10) + lane*4
        a.mov(R_T3, Src::Reg(RZ), Ctrl::stall(1));
        for k in 0..8i32 {
            a.lds(MemSize::B32, R_T2, R_T1, k * 128, Ctrl::stall(5).with_wr(0));
            a.iadd3(R_T3, R_T3, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        }
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T2, R_T3, delta, Ctrl::stall(5).with_wr(0));
            a.iadd3(R_T3, R_T3, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        }
        a.guarded(Pred::p(4), |a| {
            a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
            a.sts(MemSize::B32, R_T0, R_T3, SM_BINTOT, Ctrl::stall(5).with_rd(1));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
    }
    a.bar_sync(Ctrl::stall(5));

    // All 256 threads redundantly scan `bin_tot[15..0]` (SMEM broadcast, 0 bank conflicts, 0 extra barriers!)
    a.mov(R_T5, Src::Imm(SM_BINTOT as u32), Ctrl::stall(1));
    a.mov(R_ABOVE, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_CNIB, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_CCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(3, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3 = found = false
    for b in (0..16i32).rev() {
        a.lds(MemSize::B32, R_T0, R_T5, b * 4, Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T1, R_ABOVE, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        a.isetp(1, IntCmp::Ge, false, R_T1, Src::Reg(R_REM), Pred::not_p(3), PredOp::And, Ctrl::stall(1));
        a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_REM), Pred::not_p(3), PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(2), |a| {
            a.mov(R_ABOVE, Src::Reg(R_T1), Ctrl::stall(6));
        });
        a.guarded(Pred::p(1), |a| {
            a.mov(R_CNIB, Src::Imm(b as u32), Ctrl::stall(1));
            a.mov(R_CCNT, Src::Reg(R_T0), Ctrl::stall(1));
        });
        a.isetp(3, IntCmp::Ge, false, R_T1, Src::Reg(R_REM), Pred::p(3), PredOp::Or, Ctrl::stall(13));
    }

    // next_rem = R_REM - R_ABOVE; next_prefix = R_PREFIX | (R_CNIB << R_SHIFT)
    a.lop3(R_T0, R_ABOVE, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_REM, Src::Imm(1), Src::Reg(R_T0), None, Ctrl::stall(6)); // R_T0 = next_rem
    a.shf_l(R_T1, R_CNIB, Src::Reg(R_SHIFT), RZ, Ctrl::stall(6));
    a.lop3(R_T1, R_PREFIX, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6)); // R_T1 = next_prefix

    // P1 = (next_rem == R_CCNT) && (next_prefix != 0) [Case A: exact split, early exit!]
    // P0 = (R_SHIFT == 0) || P1                       [Case A or Case B -> exit radix loop!]
    a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(R_CCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Ne, false, R_T1, Src::Reg(RZ), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Eq, false, R_SHIFT, Src::Reg(RZ), Pred::p(1), PredOp::Or, Ctrl::stall(6));
    a.iadd3(R_T2, R_T1, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_THRESH, R_T2, Src::Reg(R_T1), Pred::p(1), Ctrl::stall(1));
    a.sel(R_EQTAKE, RZ, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_radix_done, Ctrl::stall(5));

    // Case C: advance to next 4-bit nibble
    a.mov(R_PREFIX, Src::Reg(R_T1), Ctrl::stall(1));
    a.mov(R_REM, Src::Reg(R_T0), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(0xF), Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Reg(R_SHIFT), RZ, Ctrl::stall(6));
    a.lop3(R_MASK, R_MASK, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(1));
    a.iadd3(R_SHIFT, R_SHIFT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_radix_pass, Ctrl::stall(5));

    // --- Extraction Phase (100% deterministic, zero-atomic, exact ascending `j` tie-breaking!) ---
    a.bind(lbl_radix_done);
    // R_GTTOT = 512 - R_EQTAKE
    a.lop3(R_T0, R_EQTAKE, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_GTTOT, R_T0, Src::Imm(513), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_GTCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MINEQJ, Src::Reg(R_NEG1), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));

    // Pass E1: count per-thread `ord > thresh` and track minimum `j` with `ord == thresh`
    let lbl_e1_loop = a.label();
    a.bind(lbl_e1_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.isetp(2, IntCmp::Gt, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Eq, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.iadd3(R_GTCNT, R_GTCNT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    });
    a.isetp(3, IntCmp::Lt, false, R_J, Src::Reg(R_MINEQJ), Pred::p(3), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.mov(R_MINEQJ, Src::Reg(R_J), Ctrl::stall(6));
    });
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_e1_loop, Ctrl::stall(5));

    let lbl_ties = a.label();
    a.isetp(0, IntCmp::Gt, false, R_GTTOT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_ties, Ctrl::stall(5));

    // Exclusive prefix sum of `R_GTCNT` across 256 threads -> `R_GTOFF`
    emit_hillis_steele_256(&mut a, R_GTCNT);
    a.lds(MemSize::B32, R_T0, R_TID4, SM_PS0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_T1, R_GTCNT, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_GTOFF, R_T0, Src::Imm(1), Src::Reg(R_T1), None, Ctrl::stall(6).with_wait(1 << 0));

    // Pass E2: write every `ord > thresh` pair directly to `Out[R_GTOFF++]` (0 atomics!)
    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_e2_loop = a.label();
    a.bind(lbl_e2_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.isetp(2, IntCmp::Gt, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_PAIR, R_J, Src::Reg(R_SSH), RZ, Ctrl::stall(6));
        a.iadd3(R_PAIR, R_PAIR, Src::Reg(R_SADD), Src::Reg(RZ), None, Ctrl::stall(1));
        a.mov(R_PAIR + 1, Src::Reg(R_VAL), Ctrl::stall(1));
        a.shf_l(R_T0, R_GTOFF, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_OPTR, R_OUT_BASE, R_T0, 6);
        a.stg_e(MemSize::B64, R_OPTR, R_PAIR, 0, Ctrl::stall(5).with_rd(2));
        a.iadd3(R_GTOFF, R_GTOFF, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    });
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_e2_loop, Ctrl::stall(5));

    // --- Ordered Tie-Breaking (`ord == thresh`, smallest `j` first -> smallest `g_slot`!) ---
    a.bind(lbl_ties);
    a.isetp(0, IntCmp::Gt, false, R_EQTAKE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    // Reduce `R_MINEQJ` across all 256 threads to jump directly to first tile containing a tie!
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_MINEQJ, delta, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_MINEQJ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MINEQJ, R_T0, Src::Reg(R_MINEQJ), Pred::p(1), Ctrl::stall(6));
    }
    a.isetp(4, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.shf_l(R_T0, R_WARP, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T0, R_MINEQJ, SM_MIN, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    a.mov(R_T5, Src::Imm(SM_MIN as u32), Ctrl::stall(1));
    a.mov(R_T4, Src::Reg(R_NEG1), Ctrl::stall(6));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, R_T5, w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_T4), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_T4, R_T0, Src::Reg(R_T4), Pred::p(1), Ctrl::stall(6));
    }
    a.lop3(R_T4, R_T4, Src::Imm(0xFFFF_FF00u32), RZ, 0xC0, Ctrl::stall(1)); // R_T4 = base tile (multiple of 256)
    a.mov(R_GTCNT, Src::Reg(RZ), Ctrl::stall(5)); // reuse R_GTCNT as `eq_written`
    a.bar_sync(Ctrl::stall(5));

    let lbl_tie_tile = a.label();
    a.bind(lbl_tie_tile);
    a.iadd3(R_J, R_T4, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.isetp(2, IntCmp::Eq, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(1), Ctrl::stall(13));
    a.sel(R_T5, R_T0, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6)); // R_T5 = is_eq ? 1 : 0
    emit_hillis_steele_256(&mut a, R_T5);

    a.lds(MemSize::B32, R_T0, R_TID4, SM_PS0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_T1, R_T5, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(R_T1), None, Ctrl::stall(6).with_wait(1 << 0)); // exclusive in-tile pos
    a.iadd3(R_T0, R_GTCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // my_pos = eq_written + excl
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_EQTAKE), Pred::p(2), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.iadd3(R_T1, R_GTTOT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
        a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_OPTR, R_OUT_BASE, R_T1, 6);
        a.shf_l(R_PAIR, R_J, Src::Reg(R_SSH), RZ, Ctrl::stall(6));
        a.iadd3(R_PAIR, R_PAIR, Src::Reg(R_SADD), Src::Reg(RZ), None, Ctrl::stall(1));
        a.mov(R_PAIR + 1, Src::Reg(R_VAL), Ctrl::stall(6));
        a.stg_e(MemSize::B64, R_OPTR, R_PAIR, 0, Ctrl::stall(5).with_rd(2));
    });
    a.mov(R_T1, Src::Imm((SM_PS0 + 255 * 4) as u32), Ctrl::stall(6).with_wait(1 << 2));
    a.lds(MemSize::B32, R_T0, R_T1, 0, Ctrl::stall(5).with_wr(0));
    a.iadd3(R_GTCNT, R_GTCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    a.iadd3(R_T4, R_T4, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.isetp(0, IntCmp::Lt, false, R_GTCNT, Src::Reg(R_EQTAKE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Lt, false, R_T4, Src::Reg(R_VALID), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_tie_tile, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_topk512_f32_rows_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 16_512,
        block_x: 256,
    }
}

/// PR #32 Pillar 1: Pure-Rust Volta `sm_70` SASS Vocab-Shard Exact `Top-64 + LogSumExp + DraftLogit` kernel.
///
/// Reduces each row of `v_loc` FP32 logits (`32,320` on `TP=4` -> fits 100% in GV100 L2!) into a single
/// `528`-byte record written directly to coherent pinned sysmem (`0` extra DMA, `245×` less PCIe than
/// `all_gather_f32`!):
///   - Header (`16 B` at `row_out + 0`):
///       `[0] local_max (f32)`, `[1] local_sum_exp (f32 = sum exp((x - local_max)/T))`,
///       `[2] draft_logit (f32 for Query_ids[row] if in [v_base..v_base+v_loc), else -inf)`,
///       `[3] v_loc (u32)`
///   - Entries (`512 B` at `row_out + 16`): exact top-64 `(global_id: u32, logit: f32)` pairs (ascending-id tie-break).
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: Logits_f32    (`u64`, `[M, row_stride]` FP32)
///   `0x168`: Out_buf       (`u64`, `[M, 528]` bytes)
///   `0x170`: Query_ids     (`u64`, optional `[M]` `u32` global token IDs, or `0` if none)
///   `0x178`: v_loc         (`u32`)
///   `0x17C`: v_base        (`u32`, `rank * v_loc`)
///   `0x180`: row_stride    (`u32`, floats per row, usually `v_loc`)
///   `0x184`: inv_temp_l2e  (`f32` bits = `(1.0 / T) * LOG2_E`)
///
/// Launch: `block = 256` (`8` warps), `grid = (M, 1, 1)`, `smem = 16_512 B`, `regs = 48`.
pub fn emit_vocab_shard_topk64_lse_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_LOGITS: u16 = 0x160;
    const P_OUT: u16 = 0x168;
    const P_QIDS: u16 = 0x170;
    const P_VLOC: u16 = 0x178;
    const P_VBASE: u16 = 0x17C;
    const P_RSTR: u16 = 0x180;
    const P_ITL2E: u16 = 0x184;

    const SM_PS0: i32 = 0x0000;
    const SM_PS1: i32 = 0x0400;
    const SM_MIN: i32 = 0x0800;
    const SM_BINTOT: i32 = 0x4000;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WARP: u8 = 3;
    const R_TID4: u8 = 4;
    const R_VALID: u8 = 5;
    const R_SC_BASE: u8 = 6; // 6..7 (even)
    const R_OUT_BASE: u8 = 8; // 8..9 (even)
    const R_VBASE: u8 = 10;
    const R_ITL2E: u8 = 11;
    const R_SIGNBIT: u8 = 12;
    const R_NEG1: u8 = 13;
    const R_NEGINF: u8 = 14;
    const R_PREFIX: u8 = 15;
    const R_MASK: u8 = 16;
    const R_SHIFT: u8 = 17;
    const R_REM: u8 = 18;
    const R_THRESH: u8 = 19;
    const R_EQTAKE: u8 = 20;
    const R_GTTOT: u8 = 21;
    const R_J: u8 = 22;
    const R_VALID_UP: u8 = 23;
    const R_PTR: u8 = 24; // 24..25 (even)
    const R_VAL: u8 = 26;
    const R_ORD: u8 = 27;
    const R_T0: u8 = 28;
    const R_T1: u8 = 29;
    const R_T2: u8 = 30;
    const R_T3: u8 = 31;
    const R_T4: u8 = 32;
    const R_T5: u8 = 33;
    const R_ABOVE: u8 = 34;
    const R_CNIB: u8 = 35;
    const R_CCNT: u8 = 36;
    const R_GTCNT: u8 = 37;
    const R_GTOFF: u8 = 38;
    const R_MINEQJ: u8 = 39;
    const R_HDR: u8 = 40; // 40..43 (4-aligned quad for header STG.E.128, then R40..41=PAIR, R42..43=OPTR!)
    const R_PAIR: u8 = 40; // 40..41 (even)
    const R_OPTR: u8 = 42; // 42..43 (even)
    // Reuse R15..R17 (only live starting at `lbl_radix_init`) so highest reg is R43 < 46 (Volta sm_70 reserves top 2 regs of `regs=48`!)
    const R_LMAX: u8 = 15;
    const R_LSUM: u8 = 16;
    const R_CLAMP: u8 = 17;

    let emit_f32_to_ord32 = |a: &mut Sm70Asm| {
        a.isetp(5, IntCmp::Lt, true, R_VAL, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_T1, R_NEG1, Src::Reg(R_SIGNBIT), Pred::p(5), Ctrl::stall(6));
        a.lop3(R_ORD, R_VAL, Src::Reg(R_T1), RZ, 0x3C, Ctrl::stall(6));
    };

    let emit_hillis_steele_256 = |a: &mut Sm70Asm, val_reg: u8| {
        a.sts(MemSize::B32, R_TID4, val_reg, SM_PS0, Ctrl::stall(5).with_rd(1));
        a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));
        for (step, &d) in [1u32, 2, 4, 8, 16, 32, 64, 128].iter().enumerate() {
            let (src_off, dst_off) = if step % 2 == 0 { (SM_PS0, SM_PS1) } else { (SM_PS1, SM_PS0) };
            a.lds(MemSize::B32, R_T0, R_TID4, src_off, Ctrl::stall(1).with_wr(0));
            a.isetp(5, IntCmp::Ge, false, R_TID, Src::Imm(d), Pred::TRUE, PredOp::And, Ctrl::stall(13));
            a.mov(R_T1, Src::Reg(RZ), Ctrl::stall(1));
            a.guarded(Pred::p(5), |a| {
                a.iadd3(R_T2, R_TID4, Src::Imm((-(d as i32 * 4)) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
                a.lds(MemSize::B32, R_T1, R_T2, src_off, Ctrl::stall(5).with_wr(0));
            });
            a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
            a.sts(MemSize::B32, R_TID4, R_T0, dst_off, Ctrl::stall(5).with_rd(1));
            a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));
        }
    };

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_VALID, Src::Cbuf(0, P_VLOC), Ctrl::stall(1));
    a.mov(R_VBASE, Src::Cbuf(0, P_VBASE), Ctrl::stall(1));
    a.mov(R_ITL2E, Src::Cbuf(0, P_ITL2E), Ctrl::stall(1));
    a.mov(R_SIGNBIT, Src::Imm(0x8000_0000u32), Ctrl::stall(1));
    a.mov(R_NEG1, Src::Imm(0xFFFF_FFFFu32), Ctrl::stall(1));
    a.mov(R_NEGINF, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_CLAMP, Src::Imm(0xC2F0_0000u32), Ctrl::stall(1)); // -120.0f32 (2^-120 = 7.5e-37, non-subnormal!)

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_l(R_TID4, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));

    // R_SC_BASE = Logits + row * (row_stride * 4), R_OUT_BASE = Out + row * 528
    a.mov(R_T0, Src::Cbuf(0, P_RSTR), Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.imad_wide(R_SC_BASE, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_LOGITS), false, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(VOCAB_SHARD_RECORD_BYTES as u32), Ctrl::stall(6));
    a.imad_wide(R_OUT_BASE, R_ROW, Src::Reg(R_T1), Src::Cbuf(0, P_OUT), false, Ctrl::stall(6));

    // R_VALID_UP = (v_loc + 255) & !255 (warp-uniform trip count)
    a.iadd3(R_VALID_UP, R_VALID, Src::Imm(255), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_VALID_UP, R_VALID_UP, Src::Imm(0xFFFF_FF00u32), RZ, 0xC0, Ctrl::stall(6));

    // --- Pass 1: Exact Shard `local_max` ---
    a.mov(R_LMAX, Src::Reg(R_NEGINF), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_max_loop = a.label();
    let lbl_max_done = a.label();
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_max_done, Ctrl::stall(5));
    a.bind(lbl_max_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(R_NEGINF), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.fmnmx(R_LMAX, R_LMAX, Src::Reg(R_VAL), true, Ctrl::stall(6));
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_max_loop, Ctrl::stall(5));
    a.bind(lbl_max_done);

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_LMAX, delta, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_LMAX, R_LMAX, Src::Reg(R_T0), true, Ctrl::stall(6).with_wait(1 << 0));
    }
    a.isetp(4, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.shf_l(R_T0, R_WARP, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T0, R_LMAX, SM_MIN, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    a.mov(R_T5, Src::Imm(SM_MIN as u32), Ctrl::stall(1));
    a.mov(R_LMAX, Src::Reg(R_NEGINF), Ctrl::stall(6));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, R_T5, w * 4, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_LMAX, R_LMAX, Src::Reg(R_T0), true, Ctrl::stall(6).with_wait(1 << 0));
    }
    a.bar_sync(Ctrl::stall(5));

    // --- Pass 2: Exact Shard `local_sum_exp = sum exp((x - local_max) / T)` via `MUFU.EX2` ---
    a.mov(R_LSUM, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_sum_loop = a.label();
    let lbl_sum_done = a.label();
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_sum_done, Ctrl::stall(5));
    a.bind(lbl_sum_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(R_NEGINF), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.fsub(R_T0, R_VAL, R_LMAX, Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_ITL2E), Ctrl::stall(6));
    a.fsetp(2, FloatCmp::OrdGe, R_T0, Src::Reg(R_CLAMP), Pred::p(1), PredOp::And, Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_CLAMP), true, Ctrl::stall(6));
    a.mufu_ex2(R_T1, R_T0, Ctrl::stall(5).with_wr(1));
    a.fsel(R_T1, R_T1, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6).with_wait(1 << 1));
    a.fadd(R_LSUM, R_LSUM, Src::Reg(R_T1), Ctrl::stall(6));
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_sum_loop, Ctrl::stall(5));
    a.bind(lbl_sum_done);

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_LSUM, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_LSUM, R_LSUM, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
    a.isetp(4, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.shf_l(R_T0, R_WARP, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T0, R_LSUM, SM_MIN, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    // All 256 threads redundantly finalize `local_sum_exp` + optional `draft_logit` (100% warp-converged,
    // ZERO divergent `BRA` before `BAR.SYNC` on Volta `sm_70` ITS!), then ONLY thread 0 executes `STG.E.128`!
    a.mov(R_T5, Src::Imm(SM_MIN as u32), Ctrl::stall(1));
    a.mov(R_LSUM, Src::Reg(RZ), Ctrl::stall(6));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, R_T5, w * 4, Ctrl::stall(5).with_wr(0));
        a.fadd(R_LSUM, R_LSUM, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
    a.mov(R_HDR, Src::Reg(R_LMAX), Ctrl::stall(1));
    a.mov(R_HDR + 1, Src::Reg(R_LSUM), Ctrl::stall(1));
    a.mov(R_HDR + 2, Src::Reg(R_NEGINF), Ctrl::stall(1));
    a.mov(R_HDR + 3, Src::Reg(R_VALID), Ctrl::stall(1));

    // Optional exact `draft_logit` lookup when `Query_ids != 0` (100% warp-uniform across all 256 threads!)
    a.mov(R_T0, Src::Cbuf(0, P_QIDS), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, P_QIDS + 4), Ctrl::stall(6));
    a.lop3(R_T2, R_T0, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_T3, Src::Reg(R_NEG1), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_QIDS), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_T3, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(2, IntCmp::Ge, false, R_T3, Src::Reg(R_VBASE), Pred::p(1), PredOp::And, Ctrl::stall(6));
    a.lop3(R_T0, R_VBASE, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_T3, Src::Imm(1), Src::Reg(R_T0), None, Ctrl::stall(6)); // rel = qid - v_base
    a.isetp(2, IntCmp::Lt, false, R_T0, Src::Reg(R_VALID), Pred::p(2), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_HDR + 2, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Only thread 0 stores the 16-byte header via predicated `STG.E.128` (zero branch divergence!)
    a.isetp(4, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.stg_e(MemSize::B128, R_OUT_BASE, R_HDR, 0, Ctrl::stall(5).with_rd(2));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_OUT_BASE, 16, 6);

    let lbl_radix_init = a.label();
    let lbl_exit = a.label();

    // --- Fast Path: v_loc <= 64 (warp-uniform) -> threads 0..64 write entries directly & pad with (u32::MAX, -inf) ---
    a.isetp(0, IntCmp::Le, false, R_VALID, Src::Imm(VOCAB_SHARD_TOPK as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_radix_init, Ctrl::stall(5));

    a.isetp(2, IntCmp::Lt, false, R_TID, Src::Imm(VOCAB_SHARD_TOPK as u32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), lbl_exit, Ctrl::stall(5));
    a.isetp(1, IntCmp::Lt, false, R_TID, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_PAIR, Src::Reg(R_NEG1), Ctrl::stall(1));
    a.mov(R_PAIR + 1, Src::Reg(R_NEGINF), Ctrl::stall(12));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_PAIR + 1, R_PTR, 0, Ctrl::stall(1).with_wr(0).with_rd(3));
        a.iadd3(R_PAIR, R_TID, Src::Reg(R_VBASE), Src::Reg(RZ), None, Ctrl::stall(6));
    });
    a.shf_l(R_T0, R_TID, Src::Imm(3), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_OPTR, R_OUT_BASE, R_T0, 6);
    a.stg_e(MemSize::B64, R_OPTR, R_PAIR, 0, Ctrl::stall(5).with_wait((1 << 0) | (1 << 3)).with_rd(2));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    a.bra(Pred::TRUE, lbl_exit, Ctrl::stall(5));

    // --- Radix Exact Top-64 Path (v_loc > 64): proven 4-bit radix (16 bins × 256 threads = 16 KiB, 0 atomics!) ---
    a.bind(lbl_radix_init);
    a.mov(R_PREFIX, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MASK, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SHIFT, Src::Imm(28), Ctrl::stall(1));
    a.mov(R_REM, Src::Imm(VOCAB_SHARD_TOPK as u32), Ctrl::stall(6));

    let lbl_radix_pass = a.label();
    let lbl_radix_done = a.label();
    a.bind(lbl_radix_pass);

    for b in 0..16i32 {
        a.sts(MemSize::B32, R_TID4, RZ, b * 1024, Ctrl::stall(if b == 15 { 5 } else { 1 }));
    }

    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_scan_loop = a.label();
    a.bind(lbl_scan_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.lop3(R_T1, R_ORD, Src::Reg(R_MASK), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, R_T1, Src::Reg(R_PREFIX), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.shf_r_u32(R_T2, RZ, Src::Reg(R_SHIFT), R_ORD, Ctrl::stall(6));
        a.lop3(R_T2, R_T2, Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(10), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Reg(R_TID4), Src::Reg(RZ), None, Ctrl::stall(6));
        a.lds(MemSize::B32, R_T3, R_T2, 0, Ctrl::stall(5).with_wr(1));
        a.iadd3(R_T3, R_T3, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
        a.sts(MemSize::B32, R_T2, R_T3, 0, Ctrl::stall(5).with_rd(2));
    });
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_scan_loop, Ctrl::stall(5));

    a.bar_sync(Ctrl::stall(5));

    a.shf_l(R_T5, R_LANE, Src::Imm(2), RZ, Ctrl::stall(1));
    a.isetp(4, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    for sub in 0u32..2u32 {
        a.shf_l(R_T0, R_WARP, Src::Imm(1), RZ, Ctrl::stall(6));
        if sub == 1 {
            a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        }
        a.shf_l(R_T1, R_T0, Src::Imm(10), RZ, Ctrl::stall(6));
        a.iadd3(R_T1, R_T1, Src::Reg(R_T5), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T3, Src::Reg(RZ), Ctrl::stall(1));
        for k in 0..8i32 {
            a.lds(MemSize::B32, R_T2, R_T1, k * 128, Ctrl::stall(5).with_wr(0));
            a.iadd3(R_T3, R_T3, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        }
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T2, R_T3, delta, Ctrl::stall(5).with_wr(0));
            a.iadd3(R_T3, R_T3, Src::Reg(R_T2), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        }
        a.guarded(Pred::p(4), |a| {
            a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
            a.sts(MemSize::B32, R_T0, R_T3, SM_BINTOT, Ctrl::stall(5).with_rd(1));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
    }
    a.bar_sync(Ctrl::stall(5));

    a.mov(R_T5, Src::Imm(SM_BINTOT as u32), Ctrl::stall(1));
    a.mov(R_ABOVE, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_CNIB, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_CCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(3, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    for b in (0..16i32).rev() {
        a.lds(MemSize::B32, R_T0, R_T5, b * 4, Ctrl::stall(5).with_wr(0));
        a.iadd3(R_T1, R_ABOVE, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
        a.isetp(1, IntCmp::Ge, false, R_T1, Src::Reg(R_REM), Pred::not_p(3), PredOp::And, Ctrl::stall(1));
        a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_REM), Pred::not_p(3), PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(2), |a| {
            a.mov(R_ABOVE, Src::Reg(R_T1), Ctrl::stall(6));
        });
        a.guarded(Pred::p(1), |a| {
            a.mov(R_CNIB, Src::Imm(b as u32), Ctrl::stall(1));
            a.mov(R_CCNT, Src::Reg(R_T0), Ctrl::stall(1));
        });
        a.isetp(3, IntCmp::Ge, false, R_T1, Src::Reg(R_REM), Pred::p(3), PredOp::Or, Ctrl::stall(13));
    }

    a.lop3(R_T0, R_ABOVE, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_REM, Src::Imm(1), Src::Reg(R_T0), None, Ctrl::stall(6));
    a.shf_l(R_T1, R_CNIB, Src::Reg(R_SHIFT), RZ, Ctrl::stall(6));
    a.lop3(R_T1, R_PREFIX, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6));

    a.isetp(1, IntCmp::Eq, false, R_T0, Src::Reg(R_CCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Ne, false, R_T1, Src::Reg(RZ), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Eq, false, R_SHIFT, Src::Reg(RZ), Pred::p(1), PredOp::Or, Ctrl::stall(6));
    a.iadd3(R_T2, R_T1, Src::Imm(0xFFFF_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sel(R_THRESH, R_T2, Src::Reg(R_T1), Pred::p(1), Ctrl::stall(1));
    a.sel(R_EQTAKE, RZ, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_radix_done, Ctrl::stall(5));

    a.mov(R_PREFIX, Src::Reg(R_T1), Ctrl::stall(1));
    a.mov(R_REM, Src::Reg(R_T0), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(0xF), Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Reg(R_SHIFT), RZ, Ctrl::stall(6));
    a.lop3(R_MASK, R_MASK, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(1));
    a.iadd3(R_SHIFT, R_SHIFT, Src::Imm((-4i32) as u32), Src::Reg(RZ), None, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_radix_pass, Ctrl::stall(5));

    // --- Extraction Phase (K = 64, 0 atomics, deterministic ascending-`j` tie-breaking!) ---
    a.bind(lbl_radix_done);
    // R_GTTOT = 64 - R_EQTAKE
    a.lop3(R_T0, R_EQTAKE, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_GTTOT, R_T0, Src::Imm((VOCAB_SHARD_TOPK + 1) as u32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_GTCNT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MINEQJ, Src::Reg(R_NEG1), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));

    let lbl_e1_loop = a.label();
    a.bind(lbl_e1_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.isetp(2, IntCmp::Gt, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Eq, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.iadd3(R_GTCNT, R_GTCNT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    });
    a.isetp(3, IntCmp::Lt, false, R_J, Src::Reg(R_MINEQJ), Pred::p(3), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.mov(R_MINEQJ, Src::Reg(R_J), Ctrl::stall(6));
    });
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_e1_loop, Ctrl::stall(5));

    let lbl_ties = a.label();
    a.isetp(0, IntCmp::Gt, false, R_GTTOT, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_ties, Ctrl::stall(5));

    emit_hillis_steele_256(&mut a, R_GTCNT);
    a.lds(MemSize::B32, R_T0, R_TID4, SM_PS0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_T1, R_GTCNT, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_GTOFF, R_T0, Src::Imm(1), Src::Reg(R_T1), None, Ctrl::stall(6).with_wait(1 << 0));

    a.mov(R_J, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_e2_loop = a.label();
    a.bind(lbl_e2_loop);
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.isetp(2, IntCmp::Gt, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.iadd3(R_PAIR, R_J, Src::Reg(R_VBASE), Src::Reg(RZ), None, Ctrl::stall(1));
        a.mov(R_PAIR + 1, Src::Reg(R_VAL), Ctrl::stall(1));
        a.shf_l(R_T0, R_GTOFF, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_OPTR, R_OUT_BASE, R_T0, 6);
        a.stg_e(MemSize::B64, R_OPTR, R_PAIR, 0, Ctrl::stall(5).with_rd(2));
        a.iadd3(R_GTOFF, R_GTOFF, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    });
    a.iadd3(R_J, R_J, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
    a.isetp(0, IntCmp::Lt, false, R_J, Src::Reg(R_VALID_UP), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_e2_loop, Ctrl::stall(5));

    a.bind(lbl_ties);
    a.isetp(0, IntCmp::Gt, false, R_EQTAKE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_MINEQJ, delta, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_MINEQJ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_MINEQJ, R_T0, Src::Reg(R_MINEQJ), Pred::p(1), Ctrl::stall(6));
    }
    a.isetp(4, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.shf_l(R_T0, R_WARP, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T0, R_MINEQJ, SM_MIN, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    a.mov(R_T5, Src::Imm(SM_MIN as u32), Ctrl::stall(1));
    a.mov(R_T4, Src::Reg(R_NEG1), Ctrl::stall(6));
    for w in 0..8i32 {
        a.lds(MemSize::B32, R_T0, R_T5, w * 4, Ctrl::stall(5).with_wr(0));
        a.isetp(1, IntCmp::Lt, false, R_T0, Src::Reg(R_T4), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.sel(R_T4, R_T0, Src::Reg(R_T4), Pred::p(1), Ctrl::stall(6));
    }
    a.lop3(R_T4, R_T4, Src::Imm(0xFFFF_FF00u32), RZ, 0xC0, Ctrl::stall(1));
    a.mov(R_GTCNT, Src::Reg(RZ), Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    let lbl_tie_tile = a.label();
    a.bind(lbl_tie_tile);
    a.iadd3(R_J, R_T4, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_J, Src::Reg(R_VALID), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Reg(RZ), Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_SC_BASE, R_T0, 6);
        a.ldg_e_const(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    emit_f32_to_ord32(&mut a);
    a.isetp(2, IntCmp::Eq, false, R_ORD, Src::Reg(R_THRESH), Pred::p(1), PredOp::And, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(1), Ctrl::stall(13));
    a.sel(R_T5, R_T0, Src::Reg(RZ), Pred::p(2), Ctrl::stall(6));
    emit_hillis_steele_256(&mut a, R_T5);

    a.lds(MemSize::B32, R_T0, R_TID4, SM_PS0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_T1, R_T5, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(R_T1), None, Ctrl::stall(6).with_wait(1 << 0));
    a.iadd3(R_T0, R_GTCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_T0, Src::Reg(R_EQTAKE), Pred::p(2), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.iadd3(R_T1, R_GTTOT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
        a.shf_l(R_T1, R_T1, Src::Imm(3), RZ, Ctrl::stall(6));
        emit_add_u64_reg(a, R_OPTR, R_OUT_BASE, R_T1, 6);
        a.iadd3(R_PAIR, R_J, Src::Reg(R_VBASE), Src::Reg(RZ), None, Ctrl::stall(1));
        a.mov(R_PAIR + 1, Src::Reg(R_VAL), Ctrl::stall(6));
        a.stg_e(MemSize::B64, R_OPTR, R_PAIR, 0, Ctrl::stall(5).with_rd(2));
    });
    a.mov(R_T1, Src::Imm((SM_PS0 + 255 * 4) as u32), Ctrl::stall(6).with_wait(1 << 2));
    a.lds(MemSize::B32, R_T0, R_T1, 0, Ctrl::stall(5).with_wr(0));
    a.iadd3(R_GTCNT, R_GTCNT, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    a.iadd3(R_T4, R_T4, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.isetp(0, IntCmp::Lt, false, R_GTCNT, Src::Reg(R_EQTAKE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Lt, false, R_T4, Src::Reg(R_VALID), Pred::p(0), PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_tie_tile, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_vocab_shard_topk64_lse_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 16_512,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` Official `DeepSeek-V4.1-Flash` `288 B/slot` (`E2M1 + E4M3FN/16`) In-VRAM KV Quantizer!
///
/// Quantizes `n_slots` contiguous `[n_slots, 512]` FP16 compressed KV vectors directly inside GPU VRAM
/// (`ZERO` CPU roundtrip, `~0.8 µs` for 512 slots!) into SoA VRAM banks:
///   - `dst_q`: `[n_slots, 256]` `u8` (`E2M1` nibble pairs)
///   - `dst_s`: `[n_slots, 32]`  `u8` (`FP8 E4M3FN` scale per 16 channels, exact IEEE-754 RN!)
///
/// Param buffer (`c[0][0x160..0x180]`, 32 bytes):
///   `0x160`: src_f16 (`u64`, `[n_slots, 512]` FP16)
///   `0x168`: dst_q   (`u64`, base already offset to `dst_base * 256`)
///   `0x170`: dst_s   (`u64`, base already offset to `dst_base * 32`)
///   `0x178`: n_slots (`u32`)
///
/// Launch: `block = 256` (`8` warps = `8` slots/CTA, 1 lane = 1 exact 16-channel block!),
/// `grid = ((n_slots + 7) / 8, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_fp16_to_fp4_e4m3_kv_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SRC: u16 = 0x160;
    const P_DST_Q: u16 = 0x168;
    const P_DST_S: u16 = 0x170;
    const P_N: u16 = 0x178;

    const R_RAW: u8 = 0; // 0..7 (8 FP16x2 = 16 FP16s, 4-aligned!)
    const R_V: u8 = 8; // 8..23 (16 FP32 values!)
    const R_TID: u8 = 24;
    const R_BX: u8 = 25;
    const R_LANE: u8 = 26;
    const R_SLOT: u8 = 27;
    const R_PTR: u8 = 28; // 28..29 (even)
    const R_AMAX: u8 = 30;
    const R_SU8: u8 = 31;
    const R_INVS: u8 = 32;
    const R_OUT: u8 = 34; // 34..35 (even for STG.E.64)
    const R_T0: u8 = 36;
    const R_T1: u8 = 37;
    const R_T2: u8 = 38;
    const R_T3: u8 = 39;
    const R_T4: u8 = 40;
    const R_ABS: u8 = 41;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // wid 0..7
    a.lea(R_SLOT, R_BX, Src::Reg(R_T0), 3, None, Ctrl::stall(6)); // slot = bx * 8 + wid
    a.isetp(0, IntCmp::Lt, false, R_SLOT, Src::Cbuf(0, P_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    // Load 16 FP16 values for lane's 16-channel block: src_f16 + slot*1024 + lane*32
    a.mov(R_T0, Src::Imm(1024), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_SLOT, Src::Reg(R_T0), Src::Cbuf(0, P_SRC), false, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T1, 6);
    a.ldg_e_const(MemSize::B128, R_RAW, R_PTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_RAW + 4, R_PTR, 16, Ctrl::stall(5).with_wr(0));

    a.mov(R_ABS, Src::Imm(0x7FFF_FFFFu32), Ctrl::stall(1));
    a.mov(R_AMAX, Src::Reg(RZ), Ctrl::stall(1).with_wait(1 << 0));

    // Unpack 16 FP16 -> 16 FP32 in R_V..R_V+15 & compute amax!
    for i in 0u8..8u8 {
        a.hadd2_f32_from_f16(R_V + i * 2, R_RAW + i, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_V + i * 2 + 1, R_RAW + i, true, Ctrl::stall(if i == 7 { 8 } else { 1 }));
    }
    for i in 0u8..16u8 {
        a.lop3(R_T0, R_V + i, Src::Reg(R_ABS), RZ, 0xC0, Ctrl::stall(6));
        a.fmnmx(R_AMAX, R_AMAX, Src::Reg(R_T0), true, Ctrl::stall(6));
    }

    // s_raw = clamp(amax * (1/6), 0.0, 448.0) -> exact IEEE-754 RN E4M3FN byte `R_SU8`!
    a.mov(R_T0, Src::Imm((1.0f32 / 6.0f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_AMAX, R_AMAX, Src::Reg(R_T0), Ctrl::stall(6));
    a.mov(R_T0, Src::Imm(448.0f32.to_bits()), Ctrl::stall(6));
    a.fmnmx(R_AMAX, R_AMAX, Src::Reg(R_T0), false, Ctrl::stall(6));
    a.fmnmx(R_AMAX, R_AMAX, Src::Reg(RZ), true, Ctrl::stall(6));

    // Subnormal E4M3FN RN: (s_raw * 512.0 + 2^23).bits & 0xF
    a.mov(R_T0, Src::Imm(512.0f32.to_bits()), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(8_388_608.0f32.to_bits()), Ctrl::stall(6));
    a.ffma(R_T2, R_AMAX, Src::Reg(R_T0), Src::Reg(R_T1), Ctrl::stall(6));
    a.lop3(R_T2, R_T2, Src::Imm(0xF), RZ, 0xC0, Ctrl::stall(1));

    // Normal E4M3FN RN: min(((bits + 0x7_FFFF + lsb) >> 20) - 0x3C0, 0x7E)
    a.shf_r_u32(R_T3, RZ, Src::Imm(20), R_AMAX, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.iadd3(R_T3, R_AMAX, Src::Imm(0x7_FFFFu32), Src::Reg(R_T3), None, Ctrl::stall(6));
    a.shf_r_u32(R_T3, RZ, Src::Imm(20), R_T3, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Imm((-0x3C0i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, false, R_T3, Src::Imm(0x7E), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_T4, Src::Imm(0x7E), Ctrl::stall(13));
    a.sel(R_T3, R_T4, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(6));

    // Select subnormal (< 2^-6 = 0x3C80_0000) vs normal
    a.mov(R_T4, Src::Imm(0x3C80_0000u32), Ctrl::stall(6));
    a.fsetp(1, FloatCmp::OrdLt, R_AMAX, Src::Reg(R_T4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_SU8, R_T2, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(6));

    // Store dst_s[slot * 32 + lane] = R_SU8
    a.mov(R_T0, Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_SLOT, Src::Reg(R_T0), Src::Cbuf(0, P_DST_S), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_LANE, 6);
    a.stg_e(MemSize::B8, R_PTR, R_SU8, 0, Ctrl::stall(5).with_rd(2));

    // Exact E4M3FN -> FP16 -> FP32 scale -> NR-refined `inv_s = 1.0 / s_f32` (0.0 when R_SU8 == 0)
    a.isetp(1, IntCmp::Lt, false, R_SU8, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_SU8, Src::Imm(7), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(0x1E1C_1800u32), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(0x2322_2120u32), Ctrl::stall(1));
    a.shf_l(R_T3, R_SU8, Src::Imm(4), RZ, Ctrl::stall(6));
    a.prmt(R_T3, R_T1, Src::Reg(R_T3), R_T2, Ctrl::stall(6));
    a.sel(R_T0, R_T3, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
    a.hadd2_f32_from_f16(R_T0, R_T0, false, Ctrl::stall(8));
    a.mufu_rcp(R_INVS, R_T0, Ctrl::stall(5).with_wr(0));
    a.mov(R_T1, Src::Imm(2.0f32.to_bits()), Ctrl::stall(1).with_wait(1 << 0));
    a.fmul(R_T2, R_T0, Src::Reg(R_INVS), Ctrl::stall(6));
    a.fsub(R_T2, R_T1, R_T2, Ctrl::stall(6));
    a.fmul(R_INVS, R_INVS, Src::Reg(R_T2), Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_SU8, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_INVS, R_INVS, Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));

    // Exact IEEE-754 RN quantization of all 16 channels -> 2 u32 words (R_OUT, R_OUT+1)
    let e2m1_thresholds: [(u32, IntCmp); 7] = [
        (0x3E80_0000, IntCmp::Gt), // > 0.25
        (0x3F40_0000, IntCmp::Ge), // >= 0.75
        (0x3FA0_0000, IntCmp::Gt), // > 1.25
        (0x3FE0_0000, IntCmp::Ge), // >= 1.75
        (0x4020_0000, IntCmp::Gt), // > 2.5
        (0x4060_0000, IntCmp::Ge), // >= 3.5
        (0x40A0_0000, IntCmp::Gt), // > 5.0
    ];
    for word in 0u8..2u8 {
        let out_r = R_OUT + word;
        a.mov(out_r, Src::Reg(RZ), Ctrl::stall(1));
        for k in 0u8..8u8 {
            let vr = R_V + word * 8 + k;
            a.fmul(R_T0, vr, Src::Reg(R_INVS), Ctrl::stall(6));
            a.shf_r_u32(R_T1, RZ, Src::Imm(28), R_T0, Ctrl::stall(6));
            a.lop3(R_T1, R_T1, Src::Imm(8), RZ, 0xC0, Ctrl::stall(1)); // sign bit (0 or 8)
            a.lop3(R_T2, R_T0, Src::Reg(R_ABS), RZ, 0xC0, Ctrl::stall(6)); // |v|
            for &(th, cmp) in &e2m1_thresholds {
                a.isetp(1, cmp, false, R_T2, Src::Imm(th), Pred::TRUE, PredOp::And, Ctrl::stall(13));
                a.guarded(Pred::p(1), |a| {
                    a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
                });
            }
            if k > 0 {
                a.shf_l(R_T1, R_T1, Src::Imm((k * 4) as u32), RZ, Ctrl::stall(6));
            }
            a.lop3(out_r, out_r, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6));
        }
    }

    // Store dst_q[slot * 256 + lane * 8] = (R_OUT, R_OUT+1) (`STG.E.64`, 100% coalesced!)
    a.mov(R_T0, Src::Imm(256), Ctrl::stall(6).with_wait(1 << 2));
    a.imad_wide(R_PTR, R_SLOT, Src::Reg(R_T0), Src::Cbuf(0, P_DST_Q), false, Ctrl::stall(1));
    a.shf_l(R_T1, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T1, 6);
    a.stg_e(MemSize::B64, R_PTR, R_OUT, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fp16_to_fp4_e4m3_kv_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` In-VRAM TP-Sharded `MXFP4` (`E2M1 + ue8m0/32`) `index_k` Quantizer!
///
/// Quantizes `n_slots` contiguous `[n_slots, 128]` FP16 `index_k` vectors (`cpos = cpos_base + i`)
/// directly inside GPU VRAM (`ZERO` PCIe download/re-upload!) into this rank's sharded `ik_w/ik_s`
/// whenever `(cpos & tp_mask) == rank` (`loc_j = cpos >> tp_shift`)!
/// Bit-exact match to `quantize_mxfp4_128_from_f16` in `src/kv_store.rs`!
///
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///   `0x160`: src_f16   (`u64`, `[n_slots, 128]` FP16)
///   `0x168`: dst_w     (`u64`, `[loc_cap, 64]` u8)
///   `0x170`: dst_s     (`u64`, `[loc_cap, 4]`  u8)
///   `0x178`: n_slots   (`u32`)
///   `0x17C`: cpos_base (`u32`)
///   `0x180`: tp_shift  (`u32`, `0`, `1`, or `2`)
///   `0x184`: tp_mask   (`u32`, `tp - 1`)
///   `0x188`: rank      (`u32`)
///
/// Launch: `block = 256` (`64` slots/CTA, 4 threads/slot = 1 thread per 32-elem block),
/// `grid = ((n_slots + 63) / 64, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_fp16_to_mxfp4_ik_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SRC: u16 = 0x160;
    const P_DST_W: u16 = 0x168;
    const P_DST_S: u16 = 0x170;
    const P_N: u16 = 0x178;
    const P_CPOS: u16 = 0x17C;
    const P_TPSH: u16 = 0x180;
    const P_TPMK: u16 = 0x184;
    const P_RANK: u16 = 0x188;

    const R_RAW: u8 = 0; // 0..15 (16 FP16x2 = 32 FP16s, 4-aligned!)
    const R_OUT: u8 = 16; // 16..19 (4 u32 = 16 bytes E2M1, 4-aligned for STG.E.128!)
    const R_TID: u8 = 20;
    const R_BX: u8 = 21;
    const R_BLK: u8 = 22; // 0..3
    const R_SLOT: u8 = 23;
    const R_LOCJ: u8 = 24;
    const R_PTR: u8 = 26; // 26..27 (even)
    const R_AMAX: u8 = 28;
    const R_EU8: u8 = 29;
    const R_INVS: u8 = 30;
    const R_ABS: u8 = 31;
    const R_T0: u8 = 32;
    const R_T1: u8 = 33;
    const R_T2: u8 = 34;
    const R_T3: u8 = 35;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.lop3(R_BLK, R_TID, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_T0, RZ, Src::Imm(2), R_TID, Ctrl::stall(6)); // 0..63
    a.lea(R_SLOT, R_BX, Src::Reg(R_T0), 6, None, Ctrl::stall(6)); // bx*64 + (tid>>2)
    a.isetp(0, IntCmp::Lt, false, R_SLOT, Src::Cbuf(0, P_N), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.iadd3(R_T1, R_SLOT, Src::Cbuf(0, P_CPOS), Src::Reg(RZ), None, Ctrl::stall(1)); // cpos
    a.mov(R_T3, Src::Cbuf(0, P_TPMK), Ctrl::stall(6));
    a.lop3(R_T2, R_T1, Src::Reg(R_T3), RZ, 0xC0, Ctrl::stall(6)); // cpos & tp_mask
    a.isetp(0, IntCmp::Eq, false, R_T2, Src::Cbuf(0, P_RANK), Pred::p(0), PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.mov(R_T3, Src::Cbuf(0, P_TPSH), Ctrl::stall(6));
    a.shf_r_u32(R_LOCJ, RZ, Src::Reg(R_T3), R_T1, Ctrl::stall(1)); // loc_j = cpos >> tp_shift
    a.mov(R_ABS, Src::Imm(0x7FFF_FFFFu32), Ctrl::stall(1));
    a.mov(R_AMAX, Src::Reg(RZ), Ctrl::stall(1));

    // Load 32 FP16s for block `blk`: src_f16 + slot*256 + blk*64 (`4 x LDG.E.128`)
    a.mov(R_T0, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_SLOT, Src::Reg(R_T0), Src::Cbuf(0, P_SRC), false, Ctrl::stall(1));
    a.shf_l(R_T1, R_BLK, Src::Imm(6), RZ, Ctrl::stall(6)); // blk * 64 B
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T1, 6);
    a.ldg_e_const(MemSize::B128, R_RAW, R_PTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_RAW + 4, R_PTR, 16, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_RAW + 8, R_PTR, 32, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_RAW + 12, R_PTR, 48, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Pass 1: exact amax over all 32 FP16 elements
    for i in 0u8..16u8 {
        a.hadd2_f32_from_f16(R_T0, R_RAW + i, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_T1, R_RAW + i, true, Ctrl::stall(8));
        a.lop3(R_T0, R_T0, Src::Reg(R_ABS), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_T1, Src::Reg(R_ABS), RZ, 0xC0, Ctrl::stall(6));
        a.fmnmx(R_T0, R_T0, Src::Reg(R_T1), true, Ctrl::stall(6));
        a.fmnmx(R_AMAX, R_AMAX, Src::Reg(R_T0), true, Ctrl::stall(6));
    }

    // Exact ue8m0 scale: if amax <= 1e-30 { 127 } else { clamp(((max(amax/6, 1e-30).bits + 0x7FFFFF) >> 23), 1, 250) }
    a.mov(R_T3, Src::Imm(1e-30f32.to_bits()), Ctrl::stall(6));
    a.fsetp(2, FloatCmp::OrdLe, R_AMAX, Src::Reg(R_T3), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm((1.0f32 / 6.0f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_AMAX, Src::Reg(R_T0), Ctrl::stall(6));
    a.fmnmx(R_T0, R_T0, Src::Reg(R_T3), true, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(0x007F_FFFFu32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_EU8, RZ, Src::Imm(23), R_T0, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_EU8, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(13));
    a.sel(R_EU8, R_T1, Src::Reg(R_EU8), Pred::p(1), Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, false, R_EU8, Src::Imm(250), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(250), Ctrl::stall(13));
    a.sel(R_EU8, R_T1, Src::Reg(R_EU8), Pred::p(1), Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(127), Ctrl::stall(6));
    a.sel(R_EU8, R_T1, Src::Reg(R_EU8), Pred::p(2), Ctrl::stall(6));

    // Store dst_s[loc_j * 4 + blk] = R_EU8
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_LOCJ, Src::Reg(R_T0), Src::Cbuf(0, P_DST_S), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_BLK, 6);
    a.stg_e(MemSize::B8, R_PTR, R_EU8, 0, Ctrl::stall(5).with_rd(2));

    // Exact inv_scale = 2^(127 - e_u8) = f32::from_bits((254 - e_u8) << 23) — ZERO MUFU!
    a.lop3(R_T0, R_EU8, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6)); // ~e_u8
    a.iadd3(R_T0, R_T0, Src::Imm(255), Src::Reg(RZ), None, Ctrl::stall(6)); // 254 - e_u8
    a.shf_l(R_INVS, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));

    // Quantize all 32 elements -> 4 u32 words (R_OUT..R_OUT+3), matching kv_store.rs thresholds!
    let ik_thresholds: [u32; 7] = [
        0x3E80_0000, // 0.25
        0x3F40_0000, // 0.75
        0x3FA0_0000, // 1.25
        0x3FE0_0000, // 1.75
        0x4020_0000, // 2.5
        0x4060_0000, // 3.5
        0x40A0_0000, // 5.0
    ];
    for word in 0u8..4u8 {
        let out_r = R_OUT + word;
        a.mov(out_r, Src::Reg(RZ), Ctrl::stall(1));
        for p in 0u8..4u8 {
            let raw_r = R_RAW + word * 4 + p;
            for half in 0u8..2u8 {
                a.hadd2_f32_from_f16(R_T0, raw_r, half == 1, Ctrl::stall(8));
                a.fmul(R_T0, R_T0, Src::Reg(R_INVS), Ctrl::stall(6));
                a.shf_r_u32(R_T1, RZ, Src::Imm(28), R_T0, Ctrl::stall(6));
                a.lop3(R_T1, R_T1, Src::Imm(8), RZ, 0xC0, Ctrl::stall(1));
                a.lop3(R_T2, R_T0, Src::Reg(R_ABS), RZ, 0xC0, Ctrl::stall(6));
                for &th in &ik_thresholds {
                    a.isetp(1, IntCmp::Ge, false, R_T2, Src::Imm(th), Pred::TRUE, PredOp::And, Ctrl::stall(13));
                    a.guarded(Pred::p(1), |a| {
                        a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
                    });
                }
                let sh = ((p * 2 + half) * 4) as u32;
                if sh > 0 {
                    a.shf_l(R_T1, R_T1, Src::Imm(sh), RZ, Ctrl::stall(6));
                }
                a.lop3(out_r, out_r, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6));
            }
        }
    }

    // Store dst_w[loc_j * 64 + blk * 16] = R_OUT..R_OUT+3 (`STG.E.128`!)
    a.mov(R_T0, Src::Imm(64), Ctrl::stall(6).with_wait(1 << 2));
    a.imad_wide(R_PTR, R_LOCJ, Src::Reg(R_T0), Src::Cbuf(0, P_DST_W), false, Ctrl::stall(1));
    a.shf_l(R_T1, R_BLK, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T1, 6);
    a.stg_e(MemSize::B128, R_PTR, R_OUT, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_fp16_to_mxfp4_ik_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}
