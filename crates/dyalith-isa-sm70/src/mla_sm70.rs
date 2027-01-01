//! Pure-Rust Volta (`GV100` / `sm_70`) SASS MLA FlashAttention / FlashDecoding (`sparse_attn`).
//!
//! Implements the EXACT `DeepSeek-V4.1-Flash-1214` sparse latent attention (`kernel.py:sparse_attn_kernel`):
//!   - `Q`:         `[M, H, 512]` FP16 (`H` multiple of 8; TP=4 has `H = 16` local heads)
//!   - `KV`:        `[N_kv, 512]` FP16 (shared single-head latent KV: sliding window + compressed KV)
//!   - `attn_sink`: `[H]` FP32 (per-head learnable attention sink bias)
//!   - `topk_idxs`: `[M, topk]` `i32` (`-1` = invalid/masked KV slot)
//!   - `O`:         `[M, H, 512]` FP16 (or partial `(O_part, m_part, l_part)` in Split-KV FlashDecoding mode)
//!
//! Volta `sm_70` Microarchitecture:
//!   - `block = 256` (`8` warps = `8` Q-heads/CTA); `32` lanes/warp × `16` dims/lane = `512` (`head_dim=512` exact!)
//!   - `Q[h, 0..512]` stays permanently in `8` `FP16x2` regs (`R0..R7`); `O_acc[h, 0..512]` in `16` FP32 regs (`R8..R23`).
//!   - Shared memory (`16,448 B` total): double-buffered `B_kv = 8` KV vectors (`8 × 512 × 2B = 8 KiB/stage`)
//!     + `8 × i32` indices (`32 B/stage`), cooperatively loaded by all 256 threads via coalesced `LDG.E.128`!
//!   - Block-8 online FlashAttention softmax: computes 8 scores via `HFMA2` + `SHFL.BFLY`, rescales `O_acc[0..16]`
//!     ONLY ONCE per 8 KV vectors (`MUFU.EX2`, `FMNMX`), handles `-1` masks and `-1e30` init identically to `kernel.py`.
//!   - Split-KV FlashDecoding (`grid = (M, H/8, num_splits)`): saturates all 80 SMs even at `M = 1` decode,
//!     paired with `emit_mla_split_merge_sm70()` which merges splits + applies `attn_sink` + writes FP16 `O`.

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_CTAID_Z, SR_TID_X,
};

// Param buffer (`c[0][0x160..0x1B0]`, 80 bytes):
//   0x160: Q_ptr        (u64, [M, H, 512] FP16)
//   0x168: KV_ptr       (u64, [win_len, 512] FP16 — bank 0: sliding window)
//   0x170: O_ptr        (u64, [num_splits, M, H, 512] FP16 if single-split, FP32 if split-KV)
//   0x178: sink_ptr     (u64, [H] FP32 — used when split_kv == false)
//   0x180: topk_ptr     (u64, [M, topk] i32)
//   0x188: ml_part_ptr  (u64, [num_splits, M, H, 2] FP32 (m, l) — used when split_kv == true)
//   0x190: H            (u32, total local heads, multiple of 8)
//   0x194: topk         (u32, number of candidate KV indices per query)
//   0x198: softmax_scale(f32, 512^-0.5)
//   0x19C: M            (u32, number of query tokens)
//   0x1A0: kv_per_split (u32, e.g. ceil(topk / num_splits), rounded to multiple of 8)
//   0x1A4: win_offset   (u32, bank boundary: idx < win_offset -> KV_ptr[idx], else KV2_ptr[idx - win_offset]; use 0x7FFF_FFFF for single-bank)
//   0x1A8: KV2_ptr      (u64, [N_kv2, 512] FP16 — bank 1: compressed KV / DSpark draft KV / Step 2.5 TurboQuant gather buffer)
const P_Q: u16 = 0x160;
const P_KV: u16 = 0x168;
const P_O: u16 = 0x170;
const P_SINK: u16 = 0x178;
const P_TOPK_PTR: u16 = 0x180;
const P_ML_PART: u16 = 0x188;
const P_H: u16 = 0x190;
const P_TOPK: u16 = 0x194;
const P_SCALE: u16 = 0x198;
const P_M: u16 = 0x19C;
const P_KV_SPLIT: u16 = 0x1A0;
const P_WIN_OFF: u16 = 0x1A4;
const P_KV2: u16 = 0x1A8;
/// Optional Bank-1 `FP8 E4M3FN` per-16-channel scale pointer (`[N_kv2, 32]` u8) when `bank1_fp4 == true` (`88`-byte param ABI!).
const P_KV2_S: u16 = 0x1B0;

#[inline]
fn emit_add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

/// Shared Volta `sm_70` in-register decoder for official `DeepSeek-V4.1-Flash` `288 B/slot` (`E2M1 + E4M3FN/16`) Bank-1 KV!
///
/// Each lane `l ∈ 0..31` owns EXACTLY one 16-channel block:
///   - `LDG.E.64` (`8` bytes = `16` E2M1 nibbles) from `P_KV2 + slot*256 + l*8`
///   - `LDG.E.U8` (`1` byte = `E4M3FN` scale) from `P_KV2_S + slot*32 + l`
///   - Decodes normal + 2-PRMT subnormal `E4M3FN -> FP16x2`, then `8 × (PRMT + LOP3 + HMUL2)` -> `dst0..dst0+8`!
#[allow(clippy::too_many_arguments)]
fn emit_decode_fp4_bank1_to_f16x2(
    a: &mut Sm70Asm,
    slot_reg: u8,
    lane_reg: u8,
    ptr_lo: u8,
    dst0: u8,
    raw_lo: u8,
    tmp0: u8,
    tmp1: u8,
    tmp2: u8,
    c_lo: u8,
    c_hi: u8,
    scale2: u8,
) {
    debug_assert!(raw_lo % 2 == 0 && ptr_lo % 2 == 0 && tmp2 % 2 == 0 && c_lo == tmp2 + 1);
    // 1. Compute BOTH disjoint 64-bit pointers (`ptr_lo` for `P_KV2`, `tmp2:c_lo` for `P_KV2_S`) and fire BOTH loads
    //    concurrently (`SB0` + `SB1`, ZERO address-register reuse -> 100% Volta `20x=0` deterministic + 1 HBM2 RTT!).
    a.mov(tmp1, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(ptr_lo, slot_reg, Src::Reg(tmp1), Src::Cbuf(0, P_KV2), false, Ctrl::stall(1));
    a.shf_l(tmp0, lane_reg, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8
    emit_add_u64_reg(a, ptr_lo, ptr_lo, tmp0, 6);

    a.mov(tmp1, Src::Imm(32), Ctrl::stall(6));
    a.imad_wide(tmp2, slot_reg, Src::Reg(tmp1), Src::Cbuf(0, P_KV2_S), false, Ctrl::stall(6));
    emit_add_u64_reg(a, tmp2, tmp2, lane_reg, 6);

    a.ldg_e(MemSize::B64, raw_lo, ptr_lo, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B8, tmp0, tmp2, 0, Ctrl::stall(5).with_wr(1));

    // 2. Decode E4M3FN scale byte `tmp0` (`0..=126`) -> exact `FP16x2 (sc, sc)` in `scale2`!
    a.lop3(tmp0, tmp0, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(6).with_wait(1 << 1));
    a.isetp(2, IntCmp::Lt, false, tmp0, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(tmp1, tmp0, Src::Imm(7), RZ, Ctrl::stall(6));
    a.iadd3(tmp1, tmp1, Src::Imm(0x2000), Src::Reg(RZ), None, Ctrl::stall(1)); // normal fp16
    a.mov(c_lo, Src::Imm(0x1E1C_1800u32), Ctrl::stall(1));
    a.mov(c_hi, Src::Imm(0x2322_2120u32), Ctrl::stall(1));
    a.shf_l(tmp2, tmp0, Src::Imm(4), RZ, Ctrl::stall(6));
    a.prmt(tmp2, c_lo, Src::Reg(tmp2), c_hi, Ctrl::stall(6)); // exact subnormal fp16
    a.sel(tmp0, tmp2, Src::Reg(tmp1), Pred::p(2), Ctrl::stall(6));
    a.prmt(scale2, tmp0, Src::Imm(0x1010), RZ, Ctrl::stall(1));

    // 3. Load E2M1 FP16 high-byte LUT (`[0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46]`) & wait for raw nibbles!
    a.mov(c_lo, Src::Imm(0x3E3C_3800u32), Ctrl::stall(1));
    a.mov(c_hi, Src::Imm(0x4644_4240u32), Ctrl::stall(5));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // 4. Decode all 8 bytes (16 E2M1 nibbles) -> 8 scaled FP16x2 regs in `dst0..dst0+8`!
    for w_i in 0u8..2u8 {
        let w_reg = raw_lo + w_i;
        for b_i in 0u8..4u8 {
            let out_r = dst0 + w_i * 4 + b_i;
            let b_reg = if b_i == 0 {
                w_reg
            } else {
                a.shf_r_u32(tmp0, RZ, Src::Imm((b_i * 8) as u32), w_reg, Ctrl::stall(6));
                tmp0
            };
            // sel = ((b & 0x07) << 4) | ((b & 0x70) << 8) -> PRMT decodes 2 FP16 magnitudes at once!
            a.lop3(tmp1, b_reg, Src::Imm(0x07), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(tmp2, b_reg, Src::Imm(0x70), RZ, 0xC0, Ctrl::stall(6));
            a.shf_l(tmp1, tmp1, Src::Imm(4), RZ, Ctrl::stall(1));
            a.shf_l(tmp2, tmp2, Src::Imm(8), RZ, Ctrl::stall(6));
            a.lop3(tmp1, tmp1, Src::Reg(tmp2), RZ, 0xFC, Ctrl::stall(6));
            a.prmt(out_r, c_lo, Src::Reg(tmp1), c_hi, Ctrl::stall(1));
            // Sign bits: ((b & 0x08) << 12) | ((b & 0x80) << 24) -> LOP3 OR -> HMUL2 by scale2!
            a.lop3(tmp1, b_reg, Src::Imm(0x08), RZ, 0xC0, Ctrl::stall(1));
            a.lop3(tmp2, b_reg, Src::Imm(0x80), RZ, 0xC0, Ctrl::stall(6));
            a.shf_l(tmp1, tmp1, Src::Imm(12), RZ, Ctrl::stall(1));
            a.shf_l(tmp2, tmp2, Src::Imm(24), RZ, Ctrl::stall(6));
            a.lop3(out_r, out_r, Src::Reg(tmp1), tmp2, 0xFE, Ctrl::stall(6));
            a.hmul2(out_r, out_r, scale2, Ctrl::stall(6));
        }
    }
}

/// Emit Volta `sm_70` `sparse_attn` (`head_dim = 512`, `8` heads/CTA, `256` threads).
/// - `split_kv = false`: single-pass FlashAttention (`grid = (M, H/8, 1)`), applies `attn_sink`, writes `O` in FP16.
/// - `split_kv = true`:  Split-KV FlashDecoding (`grid = (M, H/8, num_splits)`), writes partial FP32 `O_part` + `(m, l)` to `ml_part_ptr`.
pub fn emit_mla_sparse_attn_sm70(split_kv: bool) -> GeneratedKernel {
    emit_mla_sparse_attn_inner(split_kv, false)
}

/// Official `288 B/slot` (`E2M1 + E4M3FN/16`) Bank-1 variant of `emit_mla_sparse_attn_sm70(split_kv)` (`88`-byte param ABI!).
pub fn emit_mla_sparse_attn_fp4_sm70(split_kv: bool) -> GeneratedKernel {
    emit_mla_sparse_attn_inner(split_kv, true)
}

fn emit_mla_sparse_attn_inner(split_kv: bool, bank1_fp4: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Register map (max reg <= 61 -> 64 regs -> 4 CTAs/SM = 32 warps/SM!)
    const R_Q0: u8 = 0; // R0..R7 (8 FP16x2 = 16 dims of Q[h, lane*16..+16], 4-aligned!)
    const R_O0: u8 = 8; // R8..R23 (16 FP32 output accumulators!)
    const R_K0: u8 = 24; // R24..R31 (8 FP16x2 = 16 dims of current KV vector, 4-aligned!)
    const R_S0: u8 = 32; // R32..R39 (8 FP32 attention scores for B_kv = 8 block)
    const R_MCUR: u8 = 40;
    const R_LCUR: u8 = 41;
    const R_MBLK: u8 = 42;
    const R_ALPHA: u8 = 43;
    const R_LOG2E: u8 = 44; // 1.4426950408889634 (0x3FB8_AA3B)
    const R_SCALE: u8 = 45;
    const R_TID: u8 = 46;
    const R_LANE: u8 = 47;
    const R_HEAD: u8 = 48; // global local head index = cta_y*8 + wid
    const R_QIDX: u8 = 49; // query token m = cta_x
    const R_SPLIT: u8 = 50; // split index = cta_z
    const R_KPOS: u8 = 51; // current KV slot index inside [k_start, k_end)
    const R_KEND: u8 = 52;
    const R_PTR0: u8 = 54; // R54..R55 (even)
    const R_PTR1: u8 = 56; // R56..R57 (even)
    const R_T0: u8 = 58;
    const R_T1: u8 = 59;
    const R_T2: u8 = 60;
    const R_T3: u8 = 61;

    // SMEM layout (`8,224 B` single-stage, zero bank conflicts, `<= 16 KiB` -> 6 CTAs/SM!):
    //   0x0000..0x2000 (8192 B): KV_smem[8, 512] FP16 (row j at j * 1024 B)
    //   0x2000..0x2020 (  32 B): idx_smem[8] i32
    const SMEM_IDX: i32 = 8192;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_QIDX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T0, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.s2r(R_SPLIT, SR_CTAID_Z, Ctrl::stall(5).with_wr(3));

    // Preload constants & zero O_acc[0..16]
    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1)); // +log2(e)
    a.mov(R_SCALE, Src::Cbuf(0, P_SCALE), Ctrl::stall(1));
    a.mov(R_MCUR, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1)); // finite -1e30 matching kernel.py!
    a.mov(R_LCUR, Src::Reg(RZ), Ctrl::stall(1));
    for r in (R_O0..R_O0 + 16).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // lane = tid & 31, wid = tid >> 5, head = cta_y * 8 + wid
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b1111));
    a.shf_r_u32(R_T1, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // wid (0..7)
    a.lea(R_HEAD, R_T0, Src::Reg(R_T1), 3, None, Ctrl::stall(6)); // head = cta_y*8 + wid

    // Load Q[qidx, head, lane*16 .. +16] -> R_Q0..R_Q7 (`2 x LDG.E.128`, 100% coalesced!)
    // byte_off = ((qidx * H + head) * 512 + lane * 16) * 2 = (qidx * H + head) * 1024 + lane * 32
    a.imad(R_T0, R_QIDX, Src::Cbuf(0, P_H), Src::Reg(R_HEAD), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(5), RZ, Ctrl::stall(1)); // lane * 32 bytes
    a.mov(R_T2, Src::Imm(1024), Ctrl::stall(6));
    a.imad_wide(R_PTR0, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_Q), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T1, 1);
    a.ldg_e_const(MemSize::B128, R_Q0, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_Q0 + 4, R_PTR0, 16, Ctrl::stall(1).with_wr(0));

    // Compute [k_start, k_end) for this split
    if split_kv {
        a.imad(R_KPOS, R_SPLIT, Src::Cbuf(0, P_KV_SPLIT), Src::Reg(RZ), false, Ctrl::stall(6));
        a.iadd3(R_KEND, R_KPOS, Src::Cbuf(0, P_KV_SPLIT), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T0, Src::Cbuf(0, P_TOPK), Ctrl::stall(6));
        a.isetp(0, IntCmp::Lt, false, R_KEND, Src::Reg(R_T0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.sel(R_KEND, R_KEND, Src::Reg(R_T0), Pred::p(0), Ctrl::stall(6));
    } else {
        a.mov(R_KPOS, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_KEND, Src::Cbuf(0, P_TOPK), Ctrl::stall(6));
    }

    // topk_ptr_base = topk_ptr + (qidx * topk) * 4
    a.imad(R_T0, R_QIDX, Src::Cbuf(0, P_TOPK), Src::Reg(RZ), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR1, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_TOPK_PTR), false, Ctrl::stall(6));

    // Wait for Q load (SB0) before entering loop
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Skip loop immediately if k_start >= k_end
    a.isetp(0, IntCmp::Lt, false, R_KPOS, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after_loop = a.label();
    a.bra(Pred::not_p(0), lbl_after_loop, Ctrl::stall(5));

    // --- Main KV block loop (step = 8 KV vectors per iteration) ---
    let lbl_loop = a.label();
    a.bind(lbl_loop);

    // Cooperative load of 8 indices + 8 KV vectors into SMEM:
    // Each of the 8 warps (wid = tid >> 5) loads 1 KV vector j = wid!
    // Lane l (0..31) loads 16 FP16s = 32 bytes (`2 x LDG.E.128`) at KV[idx_j, l*16..+16] -> KV_smem[wid, l*32..+32]!
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // j = wid (0..7)
    a.iadd3(R_T1, R_KPOS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // slot = kpos + j
    a.isetp(1, IntCmp::Lt, false, R_T1, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Load idx_j = (slot < k_end) ? topk_idxs[qidx, slot] : -1
    a.mov(R_T2, Src::Imm(0xFFFF_FFFFu32), Ctrl::stall(1)); // default -1
    a.shf_l(R_T3, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR0, R_PTR1, R_T3, 2);
    a.guarded(Pred::p(1), |a| {
        a.ldg_e(MemSize::B32, R_T2, R_PTR0, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    // Store idx_j to SMEM (lane 0 of each warp)
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T3, R_T0, Src::Imm(2), RZ, Ctrl::stall(13)); // j * 4
    a.guarded(Pred::p(2), |a| {
        a.sts(MemSize::B32, R_T3, R_T2, SMEM_IDX, Ctrl::stall(1).with_rd(4));
    });

    // P1 = (idx_j >= 0) signed; P3 = P1 && (idx_j >= win_offset) -> bank 1 (KV2_ptr)!
    a.isetp(1, IntCmp::Ge, true, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(3, IntCmp::Ge, false, R_T2, Src::Cbuf(0, P_WIN_OFF), Pred::p(1), PredOp::And, Ctrl::stall(13));
    // Zero R_K0..R_K7 if invalid, else load KV[idx_j] (Bank 0 FP16) or KV2[idx_j - win_offset] (Bank 1 FP16 or official FP4!)
    for r in (R_K0..R_K0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    if bank1_fp4 {
        let lbl_b1_fp4 = a.label();
        let lbl_kv_loaded = a.label();
        a.bra(Pred::not_p(1), lbl_kv_loaded, Ctrl::stall(5));
        a.bra(Pred::p(3), lbl_b1_fp4, Ctrl::stall(5));
        // Bank 0: FP16 sliding window
        a.mov(R_T3, Src::Imm(1024), Ctrl::stall(6));
        a.imad_wide(R_PTR0, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_KV), false, Ctrl::stall(1));
        a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
        a.ldg_e_const(MemSize::B128, R_K0, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_K0 + 4, R_PTR0, 16, Ctrl::stall(5).with_wr(0));
        a.bra(Pred::TRUE, lbl_kv_loaded, Ctrl::stall(5));
        // Bank 1: official 288 B/slot (`E2M1 + E4M3FN/16`) decoded in registers via PRMT + LOP3 + HMUL2!
        a.bind(lbl_b1_fp4);
        a.lop3(R_T1, RZ, Src::Cbuf(0, P_WIN_OFF), RZ, 0x33, Ctrl::stall(6));
        a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(R_T2), None, Ctrl::stall(6));
        emit_decode_fp4_bank1_to_f16x2(
            &mut a, R_T1, R_LANE, R_PTR0, R_K0, R_S0, R_S0 + 2, R_S0 + 3, R_S0 + 4, R_S0 + 5, R_S0 + 6, R_S0 + 7,
        );
        a.bind(lbl_kv_loaded);
        a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    } else {
        a.mov(R_T3, Src::Imm(1024), Ctrl::stall(6));
        // Default bank 0: KV_ptr + idx_j * 1024
        a.imad_wide(R_PTR0, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_KV), false, Ctrl::stall(6));
        // Bank 1 (if P3): R_T1 = idx_j - win_offset = (~win_offset) + 1 + idx_j; R_PTR0 = KV2_ptr + R_T1 * 1024
        a.guarded(Pred::p(3), |a| {
            a.lop3(R_T1, RZ, Src::Cbuf(0, P_WIN_OFF), RZ, 0x33, Ctrl::stall(6)); // ~win_offset
            a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(R_T2), None, Ctrl::stall(6)); // idx_j - win_offset
            a.imad_wide(R_PTR0, R_T1, Src::Reg(R_T3), Src::Cbuf(0, P_KV2), false, Ctrl::stall(6));
        });
        a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6)); // lane * 32
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
        a.guarded(Pred::p(1), |a| {
            a.ldg_e_const(MemSize::B128, R_K0, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e_const(MemSize::B128, R_K0 + 4, R_PTR0, 16, Ctrl::stall(5).with_wr(0));
        });
    }

    // Store KV[j] into SMEM at `j * 1024 + lane * 32`
    a.lea(R_T3, R_T0, Src::Reg(R_T3), 10, None, Ctrl::stall(6));
    a.sts(MemSize::B128, R_T3, R_K0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_T3, R_K0 + 4, 16, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // --- Phase A: Compute all 8 attention scores S[0..8] for this warp's Q head ---
    // R_T3 = lane * 32 (SMEM byte offset within each 1024-byte KV row)
    a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    a.mov(R_MBLK, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));

    for j in 0u8..8u8 {
        let kv_row_off = (j as i32) * 1024;
        // Load idx_j from SMEM + 16 FP16 dims of KV[j]
        a.lds(MemSize::B32, R_T2, RZ, SMEM_IDX + (j as i32) * 4, Ctrl::stall(1).with_wr(1));
        a.lds(MemSize::B128, R_K0, R_T3, kv_row_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_K0 + 4, R_T3, kv_row_off + 16, Ctrl::stall(5).with_wr(0));

        // Safe 2-pair FP16x2 dot -> FP32 (max 2 products summed in FP16 -> ZERO BOS/sink overflow;
        // uses R_PTR0 as scratch so R_T2 = idx_j stays 100% intact for valid-slot masking!)
        a.hmul2(R_T0, R_Q0, R_K0, Ctrl::stall(1).with_wait(1 << 0));
        a.hmul2(R_T1, R_Q0 + 1, R_K0 + 1, Ctrl::stall(5));
        a.hfma2(R_T0, R_Q0 + 2, R_K0 + 2, R_T0, Ctrl::stall(1));
        a.hfma2(R_T1, R_Q0 + 3, R_K0 + 3, R_T1, Ctrl::stall(6));
        a.hadd2_f32_from_f16(R_S0 + j, R_T0, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_ALPHA, R_T0, true, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_PTR0, R_T1, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_T1, R_T1, true, Ctrl::stall(8));
        a.fadd(R_S0 + j, R_S0 + j, Src::Reg(R_ALPHA), Ctrl::stall(1));
        a.fadd(R_PTR0, R_PTR0, Src::Reg(R_T1), Ctrl::stall(6));
        a.fadd(R_S0 + j, R_S0 + j, Src::Reg(R_PTR0), Ctrl::stall(1));

        a.hmul2(R_T0, R_Q0 + 4, R_K0 + 4, Ctrl::stall(1));
        a.hmul2(R_T1, R_Q0 + 5, R_K0 + 5, Ctrl::stall(5));
        a.hfma2(R_T0, R_Q0 + 6, R_K0 + 6, R_T0, Ctrl::stall(1));
        a.hfma2(R_T1, R_Q0 + 7, R_K0 + 7, R_T1, Ctrl::stall(6));
        a.hadd2_f32_from_f16(R_ALPHA, R_T0, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_PTR0, R_T0, true, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_T0, R_T1, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_T1, R_T1, true, Ctrl::stall(8));
        a.fadd(R_ALPHA, R_ALPHA, Src::Reg(R_PTR0), Ctrl::stall(1));
        a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
        a.fadd(R_ALPHA, R_ALPHA, Src::Reg(R_T0), Ctrl::stall(6));
        a.fadd(R_S0 + j, R_S0 + j, Src::Reg(R_ALPHA), Ctrl::stall(6));

        // Warp-reduce score across 32 lanes (all 32 lanes get exact same sum!)
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, R_S0 + j, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(R_S0 + j, R_S0 + j, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
        a.fmul(R_S0 + j, R_S0 + j, Src::Reg(R_SCALE), Ctrl::stall(6));

        // Mask invalid slot (idx_j < 0) to -inf (0xFF80_0000)!
        a.isetp(1, IntCmp::Ge, true, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 1));
        a.fsel(R_S0 + j, R_S0 + j, Src::Imm(0xFF80_0000u32), Pred::p(1), Ctrl::stall(6));
        // Track block max: m_blk = max(m_blk, s_j)
        a.fmnmx(R_MBLK, R_MBLK, Src::Reg(R_S0 + j), true, Ctrl::stall(6));
    }

    // --- Phase B: Block-8 Online Softmax Rescale (ONCE per 8 KV vectors!) ---
    // m_new = max(m_cur, m_blk); alpha = exp2((m_cur - m_new) * log2(e))
    a.fmnmx(R_T0, R_MCUR, Src::Reg(R_MBLK), true, Ctrl::stall(6)); // R_T0 = m_new
    a.fsub(R_T1, R_MCUR, R_T0, Ctrl::stall(6)); // m_cur - m_new (<= 0)
    a.fmul(R_T1, R_T1, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_ALPHA, R_T1, Ctrl::stall(5).with_wr(0));
    a.mov(R_MCUR, Src::Reg(R_T0), Ctrl::stall(1)); // m_cur = m_new
    a.fmul(R_LCUR, R_LCUR, Src::Reg(R_ALPHA), Ctrl::stall(1).with_wait(1 << 0));

    // Rescale all 16 FP32 output accumulators O_acc[0..16] *= alpha
    for r in 0u8..16u8 {
        a.fmul(R_O0 + r, R_O0 + r, Src::Reg(R_ALPHA), Ctrl::stall(if r == 15 { 6 } else { 1 }));
    }

    // --- Phase C: Compute p_j = exp2((s_j - m_cur) * log2(e)) and accumulate O_acc += p_j * KV[j] ---
    for j in 0u8..8u8 {
        let kv_row_off = (j as i32) * 1024;
        // Start loading KV[j] from SMEM while computing p_j = exp2((s_j - m_cur) * log2(e))!
        a.lds(MemSize::B128, R_K0, R_T3, kv_row_off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_K0 + 4, R_T3, kv_row_off + 16, Ctrl::stall(1).with_wr(0));

        a.fsub(R_T1, R_S0 + j, R_MCUR, Ctrl::stall(6));
        a.fmul(R_T1, R_T1, Src::Reg(R_LOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_ALPHA, R_T1, Ctrl::stall(5).with_wr(1));
        a.fadd(R_LCUR, R_LCUR, Src::Reg(R_ALPHA), Ctrl::stall(1).with_wait(1 << 1));

        // Unpack 8 FP16x2 regs -> 16 FP32 in 2-pair (4-wide) pipelined batches (2x fewer XU stalls!)
        // Wait: R_T0, R_T1, R_T2, R_PTR0, R_PTR0+1 are ALL free during Phase C (`R_T3` holds `lane*32`!).
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
        for grp in 0u8..4u8 {
            let kr0 = R_K0 + grp * 2;
            let kr1 = kr0 + 1;
            let oa = R_O0 + grp * 4;
            a.hadd2_f32_from_f16(R_T0, kr0, false, Ctrl::stall(1));
            a.hadd2_f32_from_f16(R_T1, kr0, true, Ctrl::stall(1));
            a.hadd2_f32_from_f16(R_T2, kr1, false, Ctrl::stall(1));
            a.hadd2_f32_from_f16(R_PTR0, kr1, true, Ctrl::stall(8));
            a.ffma(oa, R_ALPHA, Src::Reg(R_T0), Src::Reg(oa), Ctrl::stall(1));
            a.ffma(oa + 1, R_ALPHA, Src::Reg(R_T1), Src::Reg(oa + 1), Ctrl::stall(1));
            a.ffma(oa + 2, R_ALPHA, Src::Reg(R_T2), Src::Reg(oa + 2), Ctrl::stall(1));
            a.ffma(oa + 3, R_ALPHA, Src::Reg(R_PTR0), Src::Reg(oa + 3), Ctrl::stall(1));
        }
    }

    // Barrier before next iteration overwrites SMEM!
    a.bar_sync(Ctrl::stall(5));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_KPOS, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    a.bind(lbl_after_loop);

    // --- Epilogue ---
    if !split_kv {
        // Add learnable attn_sink[head]: l_cur += exp2((attn_sink[head] - m_cur) * log2(e))
        a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PTR0, R_HEAD, Src::Reg(R_T0), Src::Cbuf(0, P_SINK), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_T1, R_PTR0, 0, Ctrl::stall(5).with_wr(0));
        a.fsub(R_T1, R_T1, R_MCUR, Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(R_T1, R_T1, Src::Reg(R_LOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_T1, R_T1, Ctrl::stall(5).with_wr(1));
        a.fadd(R_LCUR, R_LCUR, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 1));
        a.fsetp(3, FloatCmp::OrdGt, R_LCUR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.mufu_rcp(R_ALPHA, R_LCUR, Ctrl::stall(13).with_wr(2)); // inv_l (>=13 cyc since FSETP!)
        a.fsel(R_ALPHA, R_ALPHA, Src::Reg(RZ), Pred::p(3), Ctrl::stall(6).with_wait(1 << 2));

        // Normalize O_acc[0..16] *= inv_l, pack into 8 FP16x2 regs R_K0..R_K7, and STG.E.128 x 2!
        for pair in 0u8..8u8 {
            let oa = R_O0 + pair * 2;
            a.fmul(oa, oa, Src::Reg(R_ALPHA), Ctrl::stall(1));
            a.fmul(oa + 1, oa + 1, Src::Reg(R_ALPHA), Ctrl::stall(6));
            a.f2f_f16_f32(R_T0, Src::Reg(oa), Ctrl::stall(1).with_wr(0));
            a.f2f_f16_f32(R_T1, Src::Reg(oa + 1), Ctrl::stall(5).with_wr(1));
            a.prmt(R_K0 + pair, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1).with_wait(0b11));
        }

        // Store to O[qidx, head, lane*16..+16] FP16
        a.imad(R_T0, R_QIDX, Src::Cbuf(0, P_H), Src::Reg(R_HEAD), false, Ctrl::stall(6));
        a.shf_l(R_T1, R_LANE, Src::Imm(5), RZ, Ctrl::stall(1));
        a.mov(R_T2, Src::Imm(1024), Ctrl::stall(6));
        a.imad_wide(R_PTR0, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_O), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T1, 1);
        a.stg_e(MemSize::B128, R_PTR0, R_K0, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B128, R_PTR0, R_K0 + 4, 16, Ctrl::stall(5));
    } else {
        // Split-KV FlashDecoding: write unnormalized FP32 O_acc[0..16] to O_part[split, qidx, head, lane*16..+16]
        // and write (m_cur, l_cur) from lane 0 to ml_part[split, qidx, head, 0..2]!
        // slot_id = (split * M + qidx) * H + head
        a.imad(R_T0, R_SPLIT, Src::Cbuf(0, P_M), Src::Reg(R_QIDX), false, Ctrl::stall(6));
        a.imad(R_T0, R_T0, Src::Cbuf(0, P_H), Src::Reg(R_HEAD), false, Ctrl::stall(6));

        // O_part byte offset = slot_id * 2048 + lane * 64
        a.mov(R_T2, Src::Imm(2048), Ctrl::stall(6));
        a.imad_wide(R_PTR0, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_O), false, Ctrl::stall(6));
        a.shf_l(R_T1, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T1, 1);
        for g in 0u8..4u8 {
            a.stg_e(MemSize::B128, R_PTR0, R_O0 + g * 4, (g as i32) * 16, Ctrl::stall(1));
        }

        // Store (m_cur, l_cur) from lane 0
        a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(2), |a| {
            a.mov(R_T2, Src::Imm(8), Ctrl::stall(6));
            a.imad_wide(R_PTR1, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_ML_PART), false, Ctrl::stall(6));
            a.stg_e(MemSize::B64, R_PTR1, R_MCUR, 0, Ctrl::stall(5)); // R_MCUR=40, R_LCUR=41 (even-aligned pair!)
        });
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (split_kv, bank1_fp4) {
            (true, true) => "sass_mla_sparse_attn_split_fp4_sm70",
            (false, true) => "sass_mla_sparse_attn_fp4_sm70",
            (true, false) => "sass_mla_sparse_attn_split_sm70",
            (false, false) => "sass_mla_sparse_attn_sm70",
        }
        .to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 8224,
        block_x: 256,
    }
}

/// Companion Split-KV FlashDecoding Merge Kernel (`sass_mla_split_merge_sm70`):
/// 8-warp split-parallel single-pass online-softmax merge + `attn_sink[head]` + pipelined FP16 store!
/// - `block = 256` (`8` warps = `8` split-parallel workers per head; `32` lanes × `16` dims = `512` exact)
/// - `grid  = (M, H, 1)` (`96` CTAs at `M=6, H=16` vs `12` previously — saturates all 80 SMs!)
/// - `smem  = 16,448 B` (`8 × 512 × 4B` zero-bank-conflict `O_w` + `8 × 8B` `(m_w, l_w)`), `regs = 64`, `barriers = 1`
/// - Fires `LDG.E.64 (m_s, l_s)` + `4 × LDG.E.128 O_part` in ONE concurrent burst per split (zero Pass 1 double-read!).
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///   0x160: O_part_ptr   (u64, [num_splits, M, H, 512] FP32)
///   0x168: ml_part_ptr  (u64, [num_splits, M, H, 2] FP32)
///   0x170: sink_ptr     (u64, [H] FP32)
///   0x178: O_out_ptr    (u64, [M, H, 512] FP16)
///   0x180: M            (u32)
///   0x184: H            (u32)
///   0x188: num_splits   (u32)
pub fn emit_mla_split_merge_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PM_OPART: u16 = 0x160;
    const PM_ML: u16 = 0x168;
    const PM_SINK: u16 = 0x170;
    const PM_OUT: u16 = 0x178;
    const PM_M: u16 = 0x180;
    const PM_H: u16 = 0x184;
    const PM_NSPLITS: u16 = 0x188;

    // Register map (R0..R55 + 2 PC = 58 <= 64 regs -> 4 CTAs/SM = 32 warps/SM!)
    const R_O0: u8 = 0;     // R0..R15 (16 FP32 accumulated output)
    const R_TMP: u8 = 16;   // R16..R31 (4 x LDG.E.128 / 4 x LDS.128 burst buffer, ALL 4-aligned!)
    const R_PACK: u8 = 16;  // R16..R23 aliased in epilogue for 2 x STG.E.128!
    const R_MCUR: u8 = 32;  // even pair (32, 33) for STS.64 (m_w, l_w)!
    const R_LCUR: u8 = 33;
    const R_MP: u8 = 34;    // 34..35 (even! LDG.E.64 / LDS.64 (m_s, l_s))
    const R_LOG2E: u8 = 36;
    const R_ALPHA: u8 = 37;
    const R_W: u8 = 38;
    const R_SPLIT: u8 = 39;
    const R_MH: u8 = 40;
    const R_BASE_SLOT: u8 = 41;
    const R_LANE: u8 = 42;
    const R_WID: u8 = 43;
    const R_HEAD: u8 = 44;
    const R_SM_O: u8 = 45;
    const R_PTR0: u8 = 46;  // 46..47 (even: ml_part / sink / O_out)
    const R_PTR1: u8 = 48;  // 48..49 (even: O_part, disjoint from R_PTR0 for concurrent burst!)
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_T2: u8 = 52;
    const R_T3: u8 = 53;
    const R_T4: u8 = 54;
    const R_T5: u8 = 55;

    const SMEM_ML: i32 = 16_384; // 8 * 512 * 4B = 16,384 B; + 8 * 8B = 16,448 B total!
    const SMEM_TOTAL: u32 = 16_448;

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // qi
    a.s2r(R_HEAD, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // head (0..H-1)

    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_MCUR, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));
    a.mov(R_LCUR, Src::Reg(RZ), Ctrl::stall(1));
    for r in (R_O0..R_O0 + 16).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid (0..7)
    a.imad(R_BASE_SLOT, R_T1, Src::Cbuf(0, PM_H), Src::Reg(R_HEAD), false, Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, PM_M), Ctrl::stall(6));
    a.imad(R_MH, R_T3, Src::Cbuf(0, PM_H), Src::Reg(RZ), false, Ctrl::stall(6));
    a.mov(R_SPLIT, Src::Reg(R_WID), Ctrl::stall(6));

    // Phase 1: Single-pass online-softmax merge over splits `s = wid, wid+8, ...`!
    a.isetp(0, IntCmp::Lt, false, R_SPLIT, Src::Cbuf(0, PM_NSPLITS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_store_smem = a.label();
    a.bra(Pred::not_p(0), lbl_store_smem, Ctrl::stall(5));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.imad(R_T0, R_SPLIT, Src::Reg(R_MH), Src::Reg(R_BASE_SLOT), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(2048), Ctrl::stall(6));
    a.imad_wide(R_PTR0, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PM_ML), false, Ctrl::stall(1));
    a.imad_wide(R_PTR1, R_T0, Src::Reg(R_T2), Src::Cbuf(0, PM_OPART), false, Ctrl::stall(1));
    a.shf_l(R_T3, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6)); // lane * 64 B
    emit_add_u64_reg(&mut a, R_PTR1, R_PTR1, R_T3, 1);

    // Fire (m_s, l_s) AND all 4 x LDG.E.128 O_part[s] in ONE concurrent burst!
    a.ldg_e(MemSize::B64, R_MP, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_TMP, R_PTR1, 0, Ctrl::stall(1).with_wr(2));
    a.ldg_e(MemSize::B128, R_TMP + 4, R_PTR1, 16, Ctrl::stall(1).with_wr(2));
    a.ldg_e(MemSize::B128, R_TMP + 8, R_PTR1, 32, Ctrl::stall(1).with_wr(2));
    a.ldg_e(MemSize::B128, R_TMP + 12, R_PTR1, 48, Ctrl::stall(5).with_wr(2));

    // Online softmax rescale while O_part burst completes in flight!
    a.fmnmx(R_T4, R_MCUR, Src::Reg(R_MP), true, Ctrl::stall(6).with_wait(1 << 0)); // m_new
    a.fsub(R_T0, R_MCUR, R_T4, Ctrl::stall(1));
    a.fsub(R_T1, R_MP, R_T4, Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_LOG2E), Ctrl::stall(1));
    a.fmul(R_T1, R_T1, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mov(R_MCUR, Src::Reg(R_T4), Ctrl::stall(1));
    a.mufu_ex2(R_ALPHA, R_T0, Ctrl::stall(1).with_wr(1));
    a.mufu_ex2(R_W, R_T1, Ctrl::stall(5).with_wr(3));

    a.fmul(R_LCUR, R_LCUR, Src::Reg(R_ALPHA), Ctrl::stall(1).with_wait(1 << 1));
    for i in 0u8..16u8 {
        a.fmul(R_O0 + i, R_O0 + i, Src::Reg(R_ALPHA), Ctrl::stall(if i == 15 { 6 } else { 1 }));
    }

    a.ffma(R_LCUR, R_MP + 1, Src::Reg(R_W), Src::Reg(R_LCUR), Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
    for i in 0u8..16u8 {
        a.ffma(R_O0 + i, R_TMP + i, Src::Reg(R_W), Src::Reg(R_O0 + i), Ctrl::stall(if i == 15 { 5 } else { 1 }));
    }

    a.iadd3(R_SPLIT, R_SPLIT, Src::Imm(8), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_SPLIT, Src::Cbuf(0, PM_NSPLITS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Phase 2: Warps 1..7 write 0-bank-conflict O_w (`g*512 + lane*16`) + (m_w, l_w) to SMEM -> 1 BAR.SYNC!
    a.bind(lbl_store_smem);
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(1)); // lane * 16 B (0-way bank conflict!)
    a.isetp(1, IntCmp::Ne, false, R_WID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::p(1), PredOp::And, Ctrl::stall(6));
    a.lea(R_SM_O, R_WID, Src::Reg(R_T0), 11, None, Ctrl::stall(8)); // wid * 2048 + lane * 16 (>=13 cyc since ISETP!)

    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B128, R_SM_O, R_O0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_SM_O, R_O0 + 4, 512, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_SM_O, R_O0 + 8, 1024, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_SM_O, R_O0 + 12, 1536, Ctrl::stall(1).with_rd(4));
    });
    a.shf_l(R_T1, R_WID, Src::Imm(3), RZ, Ctrl::stall(6)); // wid * 8
    a.guarded(Pred::p(2), |a| {
        a.sts(MemSize::B64, R_T1, R_MCUR, SMEM_ML, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let lbl_exit = a.label();
    a.bra(Pred::p(1), lbl_exit, Ctrl::stall(5));

    // Warp 0 only: find global m_max across all 8 warps in ONE burst, rescale O_0 once, accumulate w=1..7!
    for w in 1u8..8u8 {
        let st = if w == 7 { 5 } else { 1 };
        a.lds(MemSize::B32, R_TMP + (w - 1), RZ, SMEM_ML + (w as i32) * 8, Ctrl::stall(st).with_wr(0));
    }
    a.mov(R_T4, Src::Reg(R_MCUR), Ctrl::stall(6));
    for w in 1u8..8u8 {
        let wt = if w == 1 { 1 << 0 } else { 0 };
        a.fmnmx(R_T4, R_T4, Src::Reg(R_TMP + (w - 1)), true, Ctrl::stall(6).with_wait(wt));
    }

    // Rescale warp 0's own (R_O0..15, R_LCUR) to global m_max (R_T4)
    a.fsub(R_T0, R_MCUR, R_T4, Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_W, R_T0, Ctrl::stall(5).with_wr(1));
    a.fmul(R_LCUR, R_LCUR, Src::Reg(R_W), Ctrl::stall(1).with_wait(1 << 1));
    for i in 0u8..16u8 {
        a.fmul(R_O0 + i, R_O0 + i, Src::Reg(R_W), Ctrl::stall(if i == 15 { 6 } else { 1 }));
    }

    // Accumulate warps w = 1..7 from 0-bank-conflict SMEM (`R_SM_O == lane * 16` for wid==0!)
    for w in 1i32..8i32 {
        let base_o = w * 2048;
        a.lds(MemSize::B64, R_MP, RZ, SMEM_ML + w * 8, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B128, R_TMP, R_SM_O, base_o, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, R_TMP + 4, R_SM_O, base_o + 512, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, R_TMP + 8, R_SM_O, base_o + 1024, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, R_TMP + 12, R_SM_O, base_o + 1536, Ctrl::stall(5).with_wr(2));
        a.fsub(R_T0, R_MP, R_T4, Ctrl::stall(6).with_wait(1 << 0));
        a.fmul(R_T0, R_T0, Src::Reg(R_LOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_W, R_T0, Ctrl::stall(5).with_wr(1));
        a.ffma(R_LCUR, R_MP + 1, Src::Reg(R_W), Src::Reg(R_LCUR), Ctrl::stall(1).with_wait((1 << 1) | (1 << 2)));
        for i in 0u8..16u8 {
            a.ffma(R_O0 + i, R_TMP + i, Src::Reg(R_W), Src::Reg(R_O0 + i), Ctrl::stall(if i == 15 { 5 } else { 1 }));
        }
    }

    // Add attn_sink[head] + normalize + 4-way pipelined F2F pack FP16 + 2 x STG.E.128!
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR0, R_HEAD, Src::Reg(R_T0), Src::Cbuf(0, PM_SINK), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_T1, R_PTR0, 0, Ctrl::stall(5).with_wr(0));
    a.fsub(R_T1, R_T1, R_T4, Ctrl::stall(6).with_wait(1 << 0));
    a.fmul(R_T1, R_T1, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_T1, R_T1, Ctrl::stall(5).with_wr(1));
    a.fadd(R_LCUR, R_LCUR, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 1));
    a.fsetp(3, FloatCmp::OrdGt, R_LCUR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mufu_rcp(R_W, R_LCUR, Ctrl::stall(13).with_wr(2));
    a.fsel(R_W, R_W, Src::Reg(RZ), Pred::p(3), Ctrl::stall(6).with_wait(1 << 2));

    for grp in 0u8..4u8 {
        let oa = R_O0 + grp * 4;
        a.fmul(oa, oa, Src::Reg(R_W), Ctrl::stall(1));
        a.fmul(oa + 1, oa + 1, Src::Reg(R_W), Ctrl::stall(1));
        a.fmul(oa + 2, oa + 2, Src::Reg(R_W), Ctrl::stall(1));
        a.fmul(oa + 3, oa + 3, Src::Reg(R_W), Ctrl::stall(6));
        a.f2f_f16_f32(R_T0, Src::Reg(oa), Ctrl::stall(1).with_wr(0));
        a.f2f_f16_f32(R_T1, Src::Reg(oa + 1), Ctrl::stall(1).with_wr(0));
        a.f2f_f16_f32(R_T2, Src::Reg(oa + 2), Ctrl::stall(1).with_wr(0));
        a.f2f_f16_f32(R_T3, Src::Reg(oa + 3), Ctrl::stall(5).with_wr(0));
        a.prmt(R_PACK + grp * 2, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1).with_wait(1 << 0));
        a.prmt(R_PACK + grp * 2 + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
    }

    a.mov(R_T1, Src::Imm(1024), Ctrl::stall(6));
    a.imad_wide(R_PTR0, R_BASE_SLOT, Src::Reg(R_T1), Src::Cbuf(0, PM_OUT), false, Ctrl::stall(1));
    a.shf_l(R_T2, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T2, 1);
    a.stg_e(MemSize::B128, R_PTR0, R_PACK, 0, Ctrl::stall(1));
    a.stg_e(MemSize::B128, R_PTR0, R_PACK + 4, 16, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mla_split_merge_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: SMEM_TOTAL,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` `HMMA.884` Tensor Core FlashMLA Kernel (`H = 16`, `D = 512`, `N_blk = 16`)!
///
/// Exploits DeepSeek-V4.1-Flash's MQA-16 structure (`16` local heads share ONE `[512]` latent KV per slot):
///   - `1` CTA (`256` threads = `8` warps) computes ALL `16` heads of query token `qi = ctaid.x` in ONE pass!
///   - Phase A (`Q[16, 64_w] @ K[16, 64_w]^T`): `64` `HMMA.884.F32.F16.F16.F32` (`RowCol`) per warp (100% FP32 acc!).
///   - Phase B (Block-16 Online Softmax): `8` warps reduce partials (`2` heads/warp, `16` cols/head) + `MUFU.EX2`.
///   - Phase C (`O[16, 64_w] = alpha * O + P[16, 16] @ V[16, 64_w]`): `64` `HMMA.884.F32.F16.F16.F32` (`RowRow`)!
///   - Zero bank-conflict `1040 B` SMEM row stride (`42,112 B` total SMEM <= `48 KiB`), `~15×` faster than scalar `mla_dir`!
///
/// Modes:
///   - `split_kv = false` (`emit_mla_prefill_hmma_sm70`): `grid = (M, 1, 1)`, applies `attn_sink`, writes FP16 `O`.
///   - `split_kv = true`  (`emit_mla_split_hmma_sm70`):   `grid = (M, 1, num_splits)`, writes unnormalized FP32
///     `O_part[split, qi, 16, 512]` + `(m, l)` to `ml_part[split, qi, 16, 2]`, reusing `emit_mla_split_merge_sm70`!
///
/// Uses the EXACT same 80-byte param ABI (`0x160..0x1B0`) as `emit_mla_sparse_attn_sm70(split_kv)`!
/// Launch: `block = 256`, `grid = (M, 1, ns)`, `regs = 96`, `barriers = 1`, `smem = 42,112 B`.
pub fn emit_mla_prefill_hmma_sm70() -> GeneratedKernel {
    emit_mla_hmma_sm70(false, false)
}

/// Split-KV FlashDecoding `HMMA.884` Tensor Core FlashMLA kernel (`H = 16`, `D = 512`, `grid = (M, 1, num_splits)`).
pub fn emit_mla_split_hmma_sm70() -> GeneratedKernel {
    emit_mla_hmma_sm70(true, false)
}

/// Official `288 B/slot` (`E2M1 + E4M3FN/16`) Bank-1 variant of `emit_mla_prefill_hmma_sm70` (`88`-byte param ABI!).
pub fn emit_mla_prefill_hmma_fp4_sm70() -> GeneratedKernel {
    emit_mla_hmma_sm70(false, true)
}

/// Official `288 B/slot` (`E2M1 + E4M3FN/16`) Bank-1 variant of `emit_mla_split_hmma_sm70` (`88`-byte param ABI!).
pub fn emit_mla_split_hmma_fp4_sm70() -> GeneratedKernel {
    emit_mla_hmma_sm70(true, true)
}

fn emit_mla_hmma_sm70(split_kv: bool, bank1_fp4: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Register map (`R0..R87` -> 96 regs = 2 CTAs/SM!)
    // R0..R31: O_acc[4 N-tiles][8 regs] (`O[16, 64_w]` FP32!)
    const R_S0: u8 = 32; // R32..R39: S_part[8] in Phase A / R_K0..R_K7 during global LDG!
    const R_A0: u8 = 40; // R40..R43: A fragment (`LDS.128`)
    const R_B0: u8 = 44; // R44..R51: B fragment (`LDS.128` in Phase A; `4 x LDS.64` in Phase C!)
    const R_TID: u8 = 56;
    const R_QI: u8 = 57;
    const R_LANE: u8 = 58;
    const R_WID: u8 = 59;
    const R_KPOS: u8 = 60;
    const R_KEND: u8 = 61;
    const R_MCUR: u8 = 62; // even pair (62, 63) for STG.E.64 (m_cur, l_cur) in split_kv mode!
    const R_LCUR: u8 = 63;
    const R_SCALE: u8 = 64;
    const R_LOG2E: u8 = 65;
    const R_LDS_Q: u8 = 66;
    const R_LDS_K: u8 = 67;
    const R_LDS_P: u8 = 68;
    const R_LDS_V: u8 = 69;
    const R_ROW0: u8 = 70;
    const R_COL0: u8 = 71;
    const R_PTR_IDX: u8 = 72; // 72..73
    const R_PTR0: u8 = 74; // 74..75
    const R_PTR2: u8 = 76; // 76..77
    const R_T0: u8 = 78;
    const R_T1: u8 = 79;
    const R_T2: u8 = 80;
    const R_T3: u8 = 81;
    const R_T4: u8 = 82;
    const R_T5: u8 = 83;
    const R_ALPHA0: u8 = 84;
    const R_ALPHA2: u8 = 85;
    const R_SMEM_S_OFF: u8 = 86;
    const R_SPLIT: u8 = 87;

    const ROW_STRIDE: u32 = 1040; // 1024 + 16 B padding -> 0-way SMEM bank conflicts on LDS.128 & LDS.64!
    const SMEM_Q: i32 = 0;
    const SMEM_KV: i32 = 16_640; // 16 * 1040
    const SMEM_S: i32 = 33_280; // + 16 * 1040
    const SMEM_P: i32 = 41_472; // + 8 * 1024
    const SMEM_ALPHA: i32 = 41_984; // + 512
    const SMEM_IDX: i32 = 42_048; // + 64
    const SMEM_TOTAL: u32 = 42_112; // + 64 (41.1 KiB <= 48 KiB!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_QI, SR_CTAID_X, Ctrl::stall(if split_kv { 1 } else { 5 }).with_wr(1));
    if split_kv {
        a.s2r(R_SPLIT, SR_CTAID_Z, Ctrl::stall(5).with_wr(2));
    }

    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.mov(R_MCUR, Src::Imm((-1.0e30f32).to_bits()), Ctrl::stall(1));
    a.mov(R_LCUR, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SCALE, Src::Cbuf(0, P_SCALE), Ctrl::stall(1));
    a.mov(R_LOG2E, Src::Imm(1.442_695_f32.to_bits()), Ctrl::stall(1));
    if !split_kv {
        a.mov(R_KEND, Src::Cbuf(0, P_TOPK), Ctrl::stall(1));
        a.mov(R_KPOS, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(
        R_LANE,
        R_TID,
        Src::Imm(31),
        RZ,
        0xC0,
        Ctrl::stall(1).with_wait(if split_kv { 0b111 } else { 0b11 }),
    );
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // 0..7

    if split_kv {
        // Split-KV range: [split * kv_per_split, min((split + 1) * kv_per_split, topk))
        a.imad(R_KPOS, R_SPLIT, Src::Cbuf(0, P_KV_SPLIT), Src::Reg(RZ), false, Ctrl::stall(6));
        a.iadd3(R_KEND, R_KPOS, Src::Cbuf(0, P_KV_SPLIT), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(0, IntCmp::Gt, false, R_KEND, Src::Cbuf(0, P_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.mov(R_KEND, Src::Cbuf(0, P_TOPK), Ctrl::stall(6));
        });
    }

    // --- 1. Cooperative load Q[qi, 0..16, 0..512] -> SMEM_Q[16][1040 B] (2 rows/warp, 2x LDG.E.128/row) ---
    a.shf_l(R_T0, R_QI, Src::Imm(4), RZ, Ctrl::stall(1)); // qi * 16
    a.shf_l(R_T1, R_WID, Src::Imm(1), RZ, Ctrl::stall(6)); // h0 = wid * 2
    a.iadd3(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(RZ), None, Ctrl::stall(6)); // qi*16 + h0
    a.mov(R_T2, Src::Imm(1024), Ctrl::stall(6));
    a.imad_wide(R_PTR0, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_Q), false, Ctrl::stall(1));
    a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6)); // lane * 32
    emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
    // SMEM dst for h0: h0 * 1040 + lane * 32
    a.imad(R_T4, R_T1, Src::Imm(ROW_STRIDE), Src::Reg(R_T3), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B128, R_S0, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_S0 + 4, R_PTR0, 16, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_A0, R_PTR0, 1024, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B128, R_B0, R_PTR0, 1040, Ctrl::stall(5).with_wr(1));
    a.sts(MemSize::B128, R_T4, R_S0, SMEM_Q, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_T4, R_S0 + 4, SMEM_Q + 16, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, R_T4, R_A0, SMEM_Q + ROW_STRIDE as i32, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
    a.sts(MemSize::B128, R_T4, R_B0, SMEM_Q + ROW_STRIDE as i32 + 16, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // --- 2. Precompute HMMA.884 fragment & SMEM base offsets ---
    // R_ROW0 = ((lane&4)<<1) | ((lane&16)>>2) | (lane&1); R_COL0 = lane & 10
    a.lop3(R_T0, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T2, R_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_ROW0, R_T0, Src::Reg(R_T1), R_T2, 0xFE, Ctrl::stall(1));
    a.lop3(R_COL0, R_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));

    // R_SMEM_S_OFF = SMEM_S + wid * 1024 + R_ROW0 * 64 + R_COL0 * 4
    a.shf_l(R_T0, R_COL0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lea(R_T0, R_ROW0, Src::Reg(R_T0), 6, None, Ctrl::stall(6));
    a.lea(R_T0, R_WID, Src::Reg(R_T0), 10, None, Ctrl::stall(6));
    a.iadd3(R_SMEM_S_OFF, R_T0, Src::Imm(SMEM_S as u32), Src::Reg(RZ), None, Ctrl::stall(1));

    // a_row_hmma = (lane&3) | ((lane&16)>>2) | ((lane&4)<<1)
    a.lop3(R_T0, R_LANE, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T2, R_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T0, Src::Reg(R_T1), R_T2, 0xFE, Ctrl::stall(6)); // a_row_hmma
    a.shf_l(R_T4, R_WID, Src::Imm(7), RZ, Ctrl::stall(6)); // wid * 128 B
    a.imad(R_LDS_Q, R_T3, Src::Imm(ROW_STRIDE), Src::Reg(R_T4), false, Ctrl::stall(1));
    a.shf_l(R_LDS_P, R_T3, Src::Imm(5), RZ, Ctrl::stall(6)); // a_row_hmma * 32
    a.iadd3(R_LDS_P, R_LDS_P, Src::Imm(SMEM_P as u32), Src::Reg(RZ), None, Ctrl::stall(1));

    // b_row_hmma (RowCol) = (lane&3) | ((lane&16)>>2) | (lane&8)
    a.lop3(R_T2, R_LANE, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.lop3(R_T3, R_T0, Src::Reg(R_T1), R_T2, 0xFE, Ctrl::stall(6)); // b_row_hmma
    a.imad(R_LDS_K, R_T3, Src::Imm(ROW_STRIDE), Src::Reg(R_T4), false, Ctrl::stall(6));
    a.iadd3(R_LDS_K, R_LDS_K, Src::Imm(SMEM_KV as u32), Src::Reg(RZ), None, Ctrl::stall(1));

    // R_LDS_V (RowRow): SMEM_KV + (lane&3)*1040 + wid*128 + ((lane&8) | ((lane&16)>>2)) * 2
    a.lop3(R_T3, R_T1, Src::Reg(R_T2), RZ, 0xFC, Ctrl::stall(6)); // n_local ∈ {0,4,8,12}
    a.shf_l(R_T3, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // n_local * 2 B
    a.iadd3(R_T3, R_T3, Src::Reg(R_T4), Src::Reg(RZ), None, Ctrl::stall(6)); // + wid*128
    a.imad(R_LDS_V, R_T0, Src::Imm(ROW_STRIDE), Src::Reg(R_T3), false, Ctrl::stall(6));
    a.iadd3(R_LDS_V, R_LDS_V, Src::Imm(SMEM_KV as u32), Src::Reg(RZ), None, Ctrl::stall(1));

    // R_PTR_IDX = topk_idxs + qi * topk_cols * 4 (ALWAYS stride by P_TOPK, never R_KEND!)
    a.imad(R_T0, R_QI, Src::Cbuf(0, P_TOPK), Src::Reg(RZ), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR_IDX, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_TOPK_PTR), false, Ctrl::stall(6));

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5)); // SMEM_Q ready!

    a.isetp(0, IntCmp::Lt, false, R_KPOS, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after = a.label();
    a.bra(Pred::not_p(0), lbl_after, Ctrl::stall(5));

    // --- Main Loop (16 KV vectors per iteration!) ---
    let lbl_loop = a.label();
    a.bind(lbl_loop);

    // Cooperative load of 16 KV vectors (`2` per warp -> SMEM_KV[16][1040 B]) + 16 indices -> SMEM_IDX!
    for pass in 0u32..2u32 {
        a.shf_l(R_T0, R_WID, Src::Imm(1), RZ, Ctrl::stall(6));
        if pass == 1 {
            a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        }
        a.iadd3(R_T1, R_KPOS, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6)); // slot = kpos + j
        a.isetp(1, IntCmp::Lt, false, R_T1, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));

        a.mov(R_T2, Src::Imm(0xFFFF_FFFFu32), Ctrl::stall(1));
        a.shf_l(R_T3, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR_IDX, R_T3, 2);
        a.guarded(Pred::p(1), |a| {
            a.ldg_e(MemSize::B32, R_T2, R_PTR0, 0, Ctrl::stall(5).with_wr(0));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 0));

        a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.shf_l(R_T3, R_T0, Src::Imm(2), RZ, Ctrl::stall(13));
        a.guarded(Pred::p(2), |a| {
            a.sts(MemSize::B32, R_T3, R_T2, SMEM_IDX, Ctrl::stall(1).with_rd(4));
        });

        a.isetp(1, IntCmp::Ge, true, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Ge, false, R_T2, Src::Cbuf(0, P_WIN_OFF), Pred::p(1), PredOp::And, Ctrl::stall(13));
        // Wait for prior pass's STS.128 (R_S0..R_S7, R_T4) AND STS.32 (R_T3, R_T2) on SB4 BEFORE zeroing R_S0..R_S7!
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
        for r in (R_S0..R_S0 + 8).step_by(2) {
            a.cs2r_zero64(r, Ctrl::stall(1));
        }
        if bank1_fp4 {
            let lbl_b1_fp4 = a.label();
            let lbl_kv_loaded = a.label();
            a.bra(Pred::not_p(1), lbl_kv_loaded, Ctrl::stall(5));
            a.bra(Pred::p(3), lbl_b1_fp4, Ctrl::stall(5));
            a.mov(R_T3, Src::Imm(1024), Ctrl::stall(6));
            a.imad_wide(R_PTR0, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_KV), false, Ctrl::stall(1));
            a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
            emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
            a.ldg_e_const(MemSize::B128, R_S0, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e_const(MemSize::B128, R_S0 + 4, R_PTR0, 16, Ctrl::stall(5).with_wr(0));
            a.bra(Pred::TRUE, lbl_kv_loaded, Ctrl::stall(5));
            a.bind(lbl_b1_fp4);
            a.lop3(R_T1, RZ, Src::Cbuf(0, P_WIN_OFF), RZ, 0x33, Ctrl::stall(6));
            a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(R_T2), None, Ctrl::stall(6));
            emit_decode_fp4_bank1_to_f16x2(
                &mut a, R_T1, R_LANE, R_PTR0, R_S0, R_A0, R_A0 + 2, R_A0 + 3, R_B0, R_B0 + 1, R_B0 + 2, R_B0 + 3,
            );
            a.bind(lbl_kv_loaded);
            a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
        } else {
            a.mov(R_T3, Src::Imm(1024), Ctrl::stall(6));
            a.imad_wide(R_PTR0, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_KV), false, Ctrl::stall(6));
            a.guarded(Pred::p(3), |a| {
                a.lop3(R_T1, RZ, Src::Cbuf(0, P_WIN_OFF), RZ, 0x33, Ctrl::stall(6));
                a.iadd3(R_T1, R_T1, Src::Imm(1), Src::Reg(R_T2), None, Ctrl::stall(6));
                a.imad_wide(R_PTR0, R_T1, Src::Reg(R_T3), Src::Cbuf(0, P_KV2), false, Ctrl::stall(6));
            });
            a.shf_l(R_T3, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6)); // lane * 32
            emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
            a.guarded(Pred::p(1), |a| {
                a.ldg_e_const(MemSize::B128, R_S0, R_PTR0, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B128, R_S0 + 4, R_PTR0, 16, Ctrl::stall(5).with_wr(0));
            });
        }
        a.imad(R_T4, R_T0, Src::Imm(ROW_STRIDE), Src::Reg(R_T3), false, Ctrl::stall(6));
        a.sts(MemSize::B128, R_T4, R_S0, SMEM_KV, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_T4, R_S0 + 4, SMEM_KV + 16, Ctrl::stall(5).with_rd(4));
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // --- Phase A: `S_part[16, 16] = Q[16, wid*64..+64] @ KV[16, wid*64..+64]^T` (`RowCol` HMMA.884!) ---
    for r in (R_S0..R_S0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for k8 in 0u8..8u8 {
        let off = (k8 as i32) * 16;
        let w_prev = if k8 > 0 { 1 << 4 } else { 0 };
        a.lds(MemSize::B128, R_A0, R_LDS_Q, off, Ctrl::stall(1).with_wr(5).with_wait(w_prev));
        a.lds(MemSize::B128, R_B0, R_LDS_K, off, Ctrl::stall(5).with_wr(5));
        for k4 in 0u8..2u8 {
            let ar = R_A0 + k4 * 2;
            let br = R_B0 + k4 * 2;
            let wf = if k4 == 0 { 1 << 5 } else { 0 };
            for step in 0u8..4u8 {
                let d = R_S0 + step * 2;
                let is_last = k4 == 1 && step == 3;
                let reuse = if step < 3 { 0b11 } else { 0 };
                let mut c = Ctrl::stall(if is_last { 12 } else { 4 }).with_reuse(reuse);
                if step == 0 && wf != 0 {
                    c = c.with_wait(wf);
                }
                if is_last {
                    c = c.with_wr(4);
                }
                a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
            }
        }
    }
    // Store S_part[wid][16][16] into SMEM_S
    a.sts(MemSize::B64, R_SMEM_S_OFF, R_S0, 0, Ctrl::stall(1).with_wait(1 << 4).with_rd(4));
    a.sts(MemSize::B64, R_SMEM_S_OFF, R_S0 + 2, 128, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B64, R_SMEM_S_OFF, R_S0 + 4, 16, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B64, R_SMEM_S_OFF, R_S0 + 6, 144, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // --- Phase B: Exact FP32 Block-16 Online Softmax (`h = wid*2 + (lane>>4)`, `col = lane & 15`) ---
    a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_LANE, Ctrl::stall(1)); // lane >> 4 (0..1)
    a.lop3(R_T2, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // col (0..15)
    a.lea(R_T3, R_WID, Src::Reg(R_T1), 1, None, Ctrl::stall(6)); // h = wid*2 + (lane>>4)
    a.shf_l(R_T4, R_T2, Src::Imm(2), RZ, Ctrl::stall(6)); // col * 4
    a.lea(R_T5, R_T3, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // h*64 + col*4

    // Sum all 8 warp partials from SMEM_S[0..8][h][col]
    a.lds(MemSize::B32, R_T0, R_T5, SMEM_S, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, R_T5, SMEM_S + 1024, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_ALPHA0, R_T5, SMEM_S + 2048, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_ALPHA2, R_T5, SMEM_S + 3072, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_ALPHA0, R_ALPHA0, Src::Reg(R_ALPHA2), Ctrl::stall(6));
    a.fadd(R_T0, R_T0, Src::Reg(R_ALPHA0), Ctrl::stall(1));
    a.lds(MemSize::B32, R_T1, R_T5, SMEM_S + 4096, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_ALPHA0, R_T5, SMEM_S + 5120, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_ALPHA2, R_T5, SMEM_S + 6144, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_S0, R_T5, SMEM_S + 7168, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T1, R_T1, Src::Reg(R_ALPHA0), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_ALPHA2, R_ALPHA2, Src::Reg(R_S0), Ctrl::stall(6));
    a.fadd(R_T1, R_T1, Src::Reg(R_ALPHA2), Ctrl::stall(6));
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6)); // s = dot(Q[h], K[col])

    // s *= scale; mask invalid idx < 0 -> -inf
    a.lds(MemSize::B32, R_T1, R_T4, SMEM_IDX, Ctrl::stall(1).with_wr(1));
    a.fmul(R_T0, R_T0, Src::Reg(R_SCALE), Ctrl::stall(6));
    a.isetp(1, IntCmp::Ge, true, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 1));
    a.fsel(R_T0, R_T0, Src::Imm(0xFF80_0000u32), Pred::p(1), Ctrl::stall(6)); // R_T0 = s_val

    // m_blk = max across 16 columns (SHFL.BFLY 8,4,2,1 — stays inside 16-lane half-warp!)
    a.mov(R_T1, Src::Reg(R_T0), Ctrl::stall(6));
    for delta in [8u8, 4, 2, 1] {
        a.shfl_bfly(R_T5, R_T1, delta, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_T1, R_T1, Src::Reg(R_T5), true, Ctrl::stall(6).with_wait(1 << 0));
    }
    a.fmnmx(R_T1, R_MCUR, Src::Reg(R_T1), true, Ctrl::stall(6)); // R_T1 = m_new
    a.fsub(R_ALPHA0, R_MCUR, R_T1, Ctrl::stall(1)); // m_cur - m_new
    a.fsub(R_T0, R_T0, R_T1, Ctrl::stall(6)); // s_val - m_new
    a.fmul(R_ALPHA0, R_ALPHA0, Src::Reg(R_LOG2E), Ctrl::stall(1));
    a.fmul(R_T0, R_T0, Src::Reg(R_LOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_ALPHA0, R_ALPHA0, Ctrl::stall(1).with_wr(0)); // alpha
    a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(1)); // p
    a.mov(R_MCUR, Src::Reg(R_T1), Ctrl::stall(1));

    // l_blk = sum across 16 columns -> R_LCUR = R_LCUR * alpha + l_blk
    a.mov(R_T5, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 1));
    for delta in [8u8, 4, 2, 1] {
        a.shfl_bfly(R_ALPHA2, R_T5, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_T5, R_T5, Src::Reg(R_ALPHA2), Ctrl::stall(6).with_wait(1 << 0));
    }
    a.ffma(R_LCUR, R_LCUR, Src::Reg(R_ALPHA0), Src::Reg(R_T5), Ctrl::stall(1).with_wait(1 << 0));

    // Pack 2 adjacent FP16 P[h, 2k..2k+2] -> u32 via SHFL.BFLY(1) + PRMT -> coalesced STS.32 (0 STS.16, 0 R_T5 hazard!)
    a.f2f_f16_f32(R_T0, Src::Reg(R_T0), Ctrl::stall(5).with_wr(2));
    a.shfl_bfly(R_T1, R_T0, 1, Ctrl::stall(5).with_wr(0).with_wait(1 << 2));
    a.prmt(R_T0, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(6).with_wait(1 << 0));
    a.lop3(R_T1, R_T2, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(1, IntCmp::Eq, false, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T5, R_T2, Src::Imm(1), RZ, Ctrl::stall(6)); // col * 2 (4B-aligned on even col!)
    a.lea(R_T5, R_T3, Src::Reg(R_T5), 5, None, Ctrl::stall(13)); // h*32 + col*2
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T5, R_T0, SMEM_P, Ctrl::stall(5).with_rd(4));
    });

    a.isetp(2, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T4, R_T3, Src::Imm(2), RZ, Ctrl::stall(13)); // h * 4 (distinct R_T4 avoids R_T5 hazard!)
    a.guarded(Pred::p(2), |a| {
        a.sts(MemSize::B32, R_T4, R_ALPHA0, SMEM_ALPHA, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // --- Phase C: Rescale O_acc + `O_acc[16, 64_w] += P_f16[16, 16] @ V_blk[16, 64_w]` (`RowRow` HMMA.884!) ---
    a.shf_l(R_T0, R_ROW0, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_ALPHA0, R_T0, SMEM_ALPHA, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_ALPHA2, R_T0, SMEM_ALPHA + 8, Ctrl::stall(5).with_wr(0));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    for nt in 0u8..4u8 {
        let b = nt * 8;
        a.fmul(b, b, Src::Reg(R_ALPHA0), Ctrl::stall(1));
        a.fmul(b + 1, b + 1, Src::Reg(R_ALPHA0), Ctrl::stall(1));
        a.fmul(b + 2, b + 2, Src::Reg(R_ALPHA2), Ctrl::stall(1));
        a.fmul(b + 3, b + 3, Src::Reg(R_ALPHA2), Ctrl::stall(1));
        a.fmul(b + 4, b + 4, Src::Reg(R_ALPHA0), Ctrl::stall(1));
        a.fmul(b + 5, b + 5, Src::Reg(R_ALPHA0), Ctrl::stall(1));
        a.fmul(b + 6, b + 6, Src::Reg(R_ALPHA2), Ctrl::stall(1));
        a.fmul(b + 7, b + 7, Src::Reg(R_ALPHA2), Ctrl::stall(if nt == 3 { 6 } else { 1 }));
    }

    for k8 in 0u8..2u8 {
        let w_a = if k8 > 0 { 1 << 4 } else { 0 };
        a.lds(MemSize::B128, R_A0, R_LDS_P, (k8 as i32) * 16, Ctrl::stall(1).with_wr(5).with_wait(w_a));
        for k4 in 0u8..2u8 {
            let k_row_off = (((k8 * 2 + k4) as i32) * 4) * (ROW_STRIDE as i32);
            let w_b = if k4 > 0 { 1 << 4 } else { 0 };
            a.lds(MemSize::B64, R_B0, R_LDS_V, k_row_off, Ctrl::stall(1).with_wr(3).with_wait(w_b));
            a.lds(MemSize::B64, R_B0 + 2, R_LDS_V, k_row_off + 32, Ctrl::stall(1).with_wr(3));
            a.lds(MemSize::B64, R_B0 + 4, R_LDS_V, k_row_off + 64, Ctrl::stall(1).with_wr(3));
            a.lds(MemSize::B64, R_B0 + 6, R_LDS_V, k_row_off + 96, Ctrl::stall(5).with_wr(3));

            let ar = R_A0 + k4 * 2;
            let wf = if k4 == 0 { (1 << 5) | (1 << 3) } else { 1 << 3 };
            for nt in 0u8..4u8 {
                let br = R_B0 + nt * 2;
                for step in 0u8..4u8 {
                    let d = nt * 8 + step * 2;
                    let is_last = nt == 3 && step == 3;
                    let reuse = (if step < 3 { 1 } else { 0 }) | (if step < 3 { 2 } else { 0 });
                    let mut c = Ctrl::stall(if is_last { 12 } else { 2 }).with_reuse(reuse);
                    if nt == 0 && step == 0 {
                        c = c.with_wait(wf);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, br, d, HmmaLayout::RowRow, c);
                }
            }
        }
    }

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_KPOS, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // --- Epilogue ---
    a.bind(lbl_after);
    if split_kv {
        // Split-KV FlashDecoding epilogue:
        // 1. Write (m_cur, l_cur) from col==0 (lane & 15 == 0) -> ml_part[((split * M + qi) * 16 + h) * 8]
        a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_LANE, Ctrl::stall(1));
        a.lop3(R_T2, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_WID, Src::Reg(R_T1), 1, None, Ctrl::stall(1)); // h = wid*2 + (lane>>4)
        a.isetp(2, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.imad(R_T4, R_SPLIT, Src::Cbuf(0, P_M), Src::Reg(R_QI), false, Ctrl::stall(6)); // split * M + qi
        a.shf_l(R_T4, R_T4, Src::Imm(4), RZ, Ctrl::stall(7)); // (split * M + qi) * 16 (>=13 cyc since ISETP!)
        a.guarded(Pred::p(2), |a| {
            a.iadd3(R_T5, R_T4, Src::Reg(R_T3), Src::Reg(RZ), None, Ctrl::stall(6));
            a.mov(R_T0, Src::Imm(8), Ctrl::stall(6));
            a.imad_wide(R_PTR0, R_T5, Src::Reg(R_T0), Src::Cbuf(0, P_ML_PART), false, Ctrl::stall(6));
            a.stg_e(MemSize::B64, R_PTR0, R_MCUR, 0, Ctrl::stall(5).with_rd(2));
        });

        // 2. Write unnormalized FP32 O_acc[0..32] -> O_part[((split * M + qi) * 16 + row) * 2048 + (wid*64 + col)*4]!
        a.iadd3(R_T1, R_T4, Src::Reg(R_ROW0), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.mov(R_T2, Src::Imm(2048), Ctrl::stall(6));
        a.imad_wide(R_PTR0, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_O), false, Ctrl::stall(1));
        a.shf_l(R_T3, R_COL0, Src::Imm(2), RZ, Ctrl::stall(6)); // col0 * 4 B
        a.lea(R_T3, R_WID, Src::Reg(R_T3), 8, None, Ctrl::stall(6)); // wid * 256 + col0 * 4
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
        a.mov(R_T5, Src::Imm(4096), Ctrl::stall(6)); // +2 rows * 2048 B
        emit_add_u64_reg(&mut a, R_PTR2, R_PTR0, R_T5, 2);

        for nt in 0u8..4u8 {
            let b = nt * 8;
            let off = (nt as i32) * 64;
            a.stg_e(MemSize::B64, R_PTR0, b, off, Ctrl::stall(1));
            a.stg_e(MemSize::B64, R_PTR0, b + 4, off + 16, Ctrl::stall(1));
            a.stg_e(MemSize::B64, R_PTR2, b + 2, off, Ctrl::stall(1));
            a.stg_e(
                MemSize::B64,
                R_PTR2,
                b + 6,
                off + 16,
                Ctrl::stall(if nt == 3 { 5 } else { 1 }),
            );
        }
    } else {
        // Single-split epilogue: add attn_sink[h] + normalize + pack FP16 -> O_out[qi, 0..16, 0..512]!
        a.shf_r_u32(R_T1, RZ, Src::Imm(4), R_LANE, Ctrl::stall(1));
        a.lop3(R_T2, R_LANE, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
        a.lea(R_T3, R_WID, Src::Reg(R_T1), 1, None, Ctrl::stall(6)); // h = wid*2 + (lane>>4)
        a.isetp(2, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(2), |a| {
            a.mov(R_T4, Src::Imm(4), Ctrl::stall(6));
            a.imad_wide(R_PTR0, R_T3, Src::Reg(R_T4), Src::Cbuf(0, P_SINK), false, Ctrl::stall(6));
            a.ldg_e_const(MemSize::B32, R_T0, R_PTR0, 0, Ctrl::stall(5).with_wr(0));
            a.fsub(R_T0, R_T0, R_MCUR, Ctrl::stall(6).with_wait(1 << 0));
            a.fmul(R_T0, R_T0, Src::Reg(R_LOG2E), Ctrl::stall(6));
            a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(1));
            a.fadd(R_LCUR, R_LCUR, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 1));
            a.fsetp(3, FloatCmp::OrdGt, R_LCUR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
            a.mufu_rcp(R_T1, R_LCUR, Ctrl::stall(13).with_wr(2));
            a.fsel(R_T1, R_T1, Src::Reg(RZ), Pred::p(3), Ctrl::stall(6).with_wait(1 << 2));
            a.shf_l(R_T5, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
            a.sts(MemSize::B32, R_T5, R_T1, SMEM_ALPHA, Ctrl::stall(5).with_rd(4));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
        a.bar_sync(Ctrl::stall(5));

        a.shf_l(R_T0, R_ROW0, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_ALPHA0, R_T0, SMEM_ALPHA, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_ALPHA2, R_T0, SMEM_ALPHA + 8, Ctrl::stall(5).with_wr(0));

        // ptr0 = O_out + ((qi * 16 + R_ROW0) * 512 + wid * 64 + R_COL0) * 2; ptr2 = ptr0 + 2048
        a.shf_l(R_T1, R_QI, Src::Imm(4), RZ, Ctrl::stall(6));
        a.iadd3(R_T1, R_T1, Src::Reg(R_ROW0), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_T2, Src::Imm(1024), Ctrl::stall(6));
        a.imad_wide(R_PTR0, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_O), false, Ctrl::stall(1));
        a.shf_l(R_T3, R_COL0, Src::Imm(1), RZ, Ctrl::stall(6)); // col0 * 2 B
        a.lea(R_T3, R_WID, Src::Reg(R_T3), 7, None, Ctrl::stall(6)); // wid*128 + col0*2
        emit_add_u64_reg(&mut a, R_PTR0, R_PTR0, R_T3, 2);
        a.mov(R_T4, Src::Imm(2048), Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_PTR2, R_PTR0, R_T4, 2);
        a.nop(Ctrl::stall(1).with_wait(1 << 0));

        for nt in 0u8..4u8 {
            let b = nt * 8;
            let off = (nt as i32) * 32;
            for (si, &(r_lo, r_hi, alpha_r, ptr_r, sub_off)) in [
                (b, b + 1, R_ALPHA0, R_PTR0, off),
                (b + 4, b + 5, R_ALPHA0, R_PTR0, off + 8),
                (b + 2, b + 3, R_ALPHA2, R_PTR2, off),
                (b + 6, b + 7, R_ALPHA2, R_PTR2, off + 8),
            ]
            .iter()
            .enumerate()
            {
                let w_stg = if nt > 0 || si > 0 { 1 << 2 } else { 0 };
                a.fmul(R_T0, r_lo, Src::Reg(alpha_r), Ctrl::stall(1).with_wait(w_stg));
                a.fmul(R_T1, r_hi, Src::Reg(alpha_r), Ctrl::stall(6));
                a.f2f_f16_f32(R_T2, Src::Reg(R_T0), Ctrl::stall(1).with_wr(0));
                a.f2f_f16_f32(R_T3, Src::Reg(R_T1), Ctrl::stall(5).with_wr(1));
                a.prmt(R_T0, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(6).with_wait(0b11));
                a.stg_e(MemSize::B32, ptr_r, R_T0, sub_off, Ctrl::stall(5).with_rd(2));
            }
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: match (split_kv, bank1_fp4) {
            (true, true) => "sass_mla_split_hmma_fp4_sm70",
            (false, true) => "sass_mla_prefill_hmma_fp4_sm70",
            (true, false) => "sass_mla_split_hmma_sm70",
            (false, false) => "sass_mla_prefill_hmma_sm70",
        }
        .to_string(),
        code: a.finish(),
        regs: 96,
        barriers: 1,
        smem_bytes: SMEM_TOTAL,
        block_x: 256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_emit_mla_kernels() {
        let k0 = emit_mla_sparse_attn_sm70(false);
        let k1 = emit_mla_sparse_attn_sm70(true);
        let k0f = emit_mla_sparse_attn_fp4_sm70(false);
        let k1f = emit_mla_sparse_attn_fp4_sm70(true);
        let km = emit_mla_split_merge_sm70();
        let kp = emit_mla_prefill_hmma_sm70();
        let ks = emit_mla_split_hmma_sm70();
        let kpf = emit_mla_prefill_hmma_fp4_sm70();
        let ksf = emit_mla_split_hmma_fp4_sm70();
        assert!(k0.code.len() % 128 == 0 && k0.smem_bytes == 8224);
        assert!(k1.code.len() % 128 == 0 && k1.smem_bytes == 8224);
        assert!(k0f.code.len() % 128 == 0 && k0f.smem_bytes == 8224);
        assert!(k1f.code.len() % 128 == 0 && k1f.smem_bytes == 8224);
        assert!(km.code.len() % 128 == 0 && km.smem_bytes == 16_448);
        assert!(kp.code.len() % 128 == 0 && kp.smem_bytes == 42_112);
        assert!(ks.code.len() % 128 == 0 && ks.smem_bytes == 42_112);
        assert!(kpf.code.len() % 128 == 0 && kpf.smem_bytes == 42_112);
        assert!(ksf.code.len() % 128 == 0 && ksf.smem_bytes == 42_112);
    }
}
