//! Pure-Rust Volta (`GV100` / `sm_70`) SASS Kernels for Native `MXFP4 (E2M1 + ue8m0)`.
//!
//! Operates DIRECTLY on raw HuggingFace / DeepSeek-V4.1-Flash `safetensors` byte layout
//! (`W[N, K/2]` `u8` low-nibble-first, `S[N, K/32]` `u8` `ue8m0`) — ZERO weight repacking!
//!
//! Key Volta `sm_70` bit-level breakthrough (zero LUT, zero SMEM, zero branches, 100% exact):
//!   For any E2M1 nibble `nib = [s | e1 e0 | m0]`:
//!     `raw_f16 = ((nib & 8) << 12) | ((nib & 7) << 9)`  ==  `E2M1(nib) * 2^-14` (IEEE FP16!)
//!     `w_half  = HMUL2(raw_f16, 8192.0)` (`0x7000`)     ==  `E2M1(nib) / 2.0`   (normal FP16, max 3.0!)
//!     `scale   = ((e_u8 + 1) << 23)`                    ==  `2^(e_u8 - 127) * 2.0` (exact even for `e=0`!)
//!   => `w_half * scale == E2M1(nib) * 2^(e_u8 - 127)` bit-for-bit across all 16 nibbles and `e ∈ 0..253`!
//!
//! Kernels emitted:
//! 1. `sass_mxfp4_gemv_m{1,2,4,6,8}_sm70`         — Zero-SMEM coalesced 512B/warp `HFMA2` decode GEMV
//! 2. `sass_mxfp4_moe_swiglu_m{1,6}_sm70`         — Fused Top-K Experts `W1 + W3 + SwiGLU(clamp=10)` in 1 launch
//! 3. `sass_mxfp4_moe_down_m{1,6}_sm70`           — Fused Top-K Experts `sum_e(r_e * W2_e @ H_e)` in 1 launch (zero atomics)
//! 4. `sass_mxfp4_hmma_64x64x32_sm70`             — Prefill / batched MoE `HMMA.884` Tensor Core GEMM (exact per-K32 FP32 scale)

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};

// Standard GEMV / GEMM parameter buffer offsets (`c[0][0x160..]`, 48 bytes)
const P_X_LO: u16 = 0x160;
const P_W_LO: u16 = 0x168;
const P_S_LO: u16 = 0x170;
const P_Y_LO: u16 = 0x178;
const P_N: u16 = 0x180;
const P_K: u16 = 0x184;
const P_ALPHA: u16 = 0x188;
const P_BETA: u16 = 0x18C;

// Extra parameter for `64x64x32` HMMA GEMM (`M` at 0x190, 52 bytes total)
const P_GEMM_M: u16 = 0x190;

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

/// Emit interleaved pure-register unpack of 1 `u32` word (`8` MXFP4 nibbles `[n7..n0]`)
/// into 4 `FP16x2` registers `wf[0..4]` = `[(n4,n0), (n5,n1), (n6,n2), (n7,n3)] / 2.0`.
/// Uses 4 scratch temps `t[0..4]` (must be distinct from `w_reg`, `wf`, and constants).
fn emit_unpack_mxfp4_u32_to_4xf16x2(
    a: &mut Sm70Asm,
    w_reg: u8,
    wf: [u8; 4],
    t: [u8; 4],
    c_em: u8,   // 0x0E00_0E00
    c_sg: u8,   // 0x8000_8000
    c_2_13: u8, // 0x7000_7000 (8192.0)
) {
    // Stage 1: Extract [e1 e0 m0] shifted into bits [11:9] & [27:25] for all 4 pairs in parallel
    a.shf_l(t[0], w_reg, Src::Imm(9), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[1], w_reg, Src::Imm(5), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[2], w_reg, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(t[3], RZ, Src::Imm(3), w_reg, Ctrl::stall(4));

    // Stage 2: Mask [11:9, 27:25] with 0x0E00_0E00 -> wf[0..4] (holds masked exp+man)
    a.lop3(wf[0], t[0], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(wf[1], t[1], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(wf[2], t[2], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1).reuse_b());
    a.lop3(wf[3], t[3], Src::Reg(c_em), RZ, 0xC0, Ctrl::stall(1));

    // Stage 3: Extract sign bits into [15, 31] (pair 3 is ALREADY at [15, 31]!)
    a.shf_l(t[0], w_reg, Src::Imm(12), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[1], w_reg, Src::Imm(8), RZ, Ctrl::stall(1).reuse_a());
    a.shf_l(t[2], w_reg, Src::Imm(4), RZ, Ctrl::stall(4));

    // Stage 4: Combine `(sign & 0x8000_8000) | masked_em` (LUT 0xEA = (A & B) | C)
    a.lop3(wf[0], t[0], Src::Reg(c_sg), wf[0], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[1], t[1], Src::Reg(c_sg), wf[1], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[2], t[2], Src::Reg(c_sg), wf[2], 0xEA, Ctrl::stall(1).reuse_b());
    a.lop3(wf[3], w_reg, Src::Reg(c_sg), wf[3], 0xEA, Ctrl::stall(4));

    // Stage 5: Scale by 2^13 (8192.0) -> normal FP16 {±0, ±0.25, ±0.5, ±0.75, ±1.0, ±1.5, ±2.0, ±3.0}
    a.hmul2(wf[0], wf[0], c_2_13, Ctrl::stall(1).reuse_b());
    a.hmul2(wf[1], wf[1], c_2_13, Ctrl::stall(1).reuse_b());
    a.hmul2(wf[2], wf[2], c_2_13, Ctrl::stall(1).reuse_b());
    a.hmul2(wf[3], wf[3], c_2_13, Ctrl::stall(6));
}

/// Zero-HMUL2 pure-register unpack of 1 `u32` word (`8` MXFP4 nibbles) into `E2M1 * 2^-14` (`15` insns, `-21%`!).
/// Exact for `HMMA.884.F32.F32` (Volta Tensor Cores preserve FP16 subnormals without FTZ and accumulate in FP32);
/// fold `+14` into `ue8m0` scale (`(e + 14) << 23`, `max_err = 0.0`).
fn emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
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

/// Pure-Rust Volta `sm_70` zero-SMEM coalesced `MXFP4 (E2M1 + ue8m0)` decode GEMV (`M ∈ {1,2,4,6,8}`).
///
/// - `block = 128` (`4` warps), `grid = (N / 4, 1, 1)`, `smem = 0`
/// - `N` must be a multiple of `4`; `K` must be a multiple of `32`
/// - Each warp computes 1 output row with 32 lanes loading `512 B` contiguous `MXFP4` (`100%` coalesced)
/// - Exact for ANY `K % 32 == 0` (`576`, `1280`, `2304`, `5120`, ...) with zero ITS warp divergence!
pub fn emit_mxfp4_gemv_sm70(m_rows: u32) -> GeneratedKernel {
    assert!(matches!(m_rows, 1 | 2 | 4 | 6 | 8), "supported M: 1, 2, 4, 6, 8");
    let m = m_rows as u8;
    let mut a = Sm70Asm::new();

    // Register map (all 128-bit LDG targets 4-aligned, all 64-bit ptrs 2-aligned, max reg <= 59 -> 64 regs!)
    const R_W0: u8 = 0; // R0..R3 (LDG.E.128)
    const R_X0: u8 = 4; // R4..R7 (LDG.E.128)
    const R_WF0: u8 = 8; // R8..R11
    const R_XP0: u8 = 12; // R12..R15
    const R_WPTR: u8 = 16; // R16..R17
    const R_SPTR: u8 = 18; // R18..R19
    const R_XPTR_BASE: u8 = 20; // R20..R21
    const R_XPTR_M: u8 = 22; // R22..R23
    const R_X_ROW_BYTES: u8 = 24;
    const R_KBLK: u8 = 25;
    const R_KBLKS: u8 = 26;
    const R_ITERS: u8 = 27;
    const R_ROW: u8 = 28;
    const R_LANE: u8 = 29;
    const R_C_EM: u8 = 30;
    const R_C_SG: u8 = 31;
    const R_C_2_13: u8 = 32;
    const R_S_U8: u8 = 33;
    const R_SCALE_F32: u8 = 34;
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_T2: u8 = 37;
    const R_T3: u8 = 38;
    const R_HACC_BASE: u8 = 39; // R39..R39+M-1 (or +1 for M=1 dual ILP acc!)
    const R_ACC_BASE: u8 = 48; // R48..R48+M-1 (max R55 for M=8)
    const R_HACC_ALT: u8 = 47; // Second FP16x2 acc for M=1 ILP

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    // Preload constants while S2R resolves
    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in 0..m {
        a.mov(R_ACC_BASE + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    // Wait for S2R (SB0 | SB1)
    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // warp_id = tid >> 5
    a.lea(R_ROW, R_T1, Src::Reg(R_T2), 2, None, Ctrl::stall(6)); // row = cta_x * 4 + warp_id

    // K_blks = K >> 5; iters = (K_blks + 31) >> 5; x_row_bytes = K << 1
    a.mov(R_T0, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_X_ROW_BYTES, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_T1, Ctrl::stall(6));

    // W_ptr = W_base + row * (K >> 1) + lane * 16
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T0, Ctrl::stall(6)); // K/2
    a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_T1), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_T2, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T2, 1);

    // S_ptr = S_base + row * K_blks + lane
    a.imad_wide(R_SPTR, R_ROW, Src::Reg(R_KBLKS), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_LANE, 1);

    // X_ptr_base = X_base + lane * 64 (32 FP16 elements = 64 bytes per block)
    a.shf_l(R_T2, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6));
    a.mov(R_XPTR_BASE, Src::Cbuf(0, P_X_LO), Ctrl::stall(1));
    a.mov(R_XPTR_BASE + 1, Src::Cbuf(0, P_X_LO + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_XPTR_BASE, R_XPTR_BASE, R_T2, 1);

    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);

    // P0 = (k_blk < K_blks) — uniform loop count keeps all 32 lanes in lockstep (ITS-safe!)
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Pre-issue X load for c=0, m=0 right alongside W and S loads (hides L1 latency behind W unpack!)
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_WPTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_SPTR, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e(MemSize::B128, R_X0, R_XPTR_BASE, 0, Ctrl::stall(5).with_wr(2));
    });

    // Process 4 u32 chunks (4 * 8 = 32 MXFP4 weights)
    for c in 0u8..4u8 {
        let w_reg = R_W0 + c;
        let x_off = (c as i32) * 16;

        // Wait on W load only before c == 0
        if c == 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }

        // Unpack 8 MXFP4 weights into R_WF0..R_WF3 (overlapped with prefetched X[c, 0] load!)
        emit_unpack_mxfp4_u32_to_4xf16x2(
            &mut a,
            w_reg,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_EM,
            R_C_SG,
            R_C_2_13,
        );

        // Dot against all M rows of X with ZERO double-loads and overlapped next-X prefetch!
        for row_m in 0..m {
            // Permute already-prefetched X[c, row_m] -> [(x4,x0), (x5,x1), (x6,x2), (x7,x3)]
            a.prmt(R_XP0, R_X0, Src::Imm(0x5410), R_X0 + 2, Ctrl::stall(1).with_wait(1 << 2).reuse_a().reuse_c());
            a.prmt(R_XP0 + 1, R_X0, Src::Imm(0x7632), R_X0 + 2, Ctrl::stall(1));
            a.prmt(R_XP0 + 2, R_X0 + 1, Src::Imm(0x5410), R_X0 + 3, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_XP0 + 3, R_X0 + 1, Src::Imm(0x7632), R_X0 + 3, Ctrl::stall(4));

            // Immediately prefetch NEXT X into R_X0 BEFORE HFMA2 (overlaps L1 latency with compute!)
            if row_m + 1 < m {
                if row_m == 0 {
                    emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_BASE, R_X_ROW_BYTES, 1);
                } else {
                    emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_M, R_X_ROW_BYTES, 1);
                }
                a.guarded(Pred::p(0), |a| {
                    a.ldg_e(MemSize::B128, R_X0, R_XPTR_M, x_off, Ctrl::stall(1).with_wr(2));
                });
            } else if c + 1 < 4 {
                a.guarded(Pred::p(0), |a| {
                    a.ldg_e(MemSize::B128, R_X0, R_XPTR_BASE, x_off + 16, Ctrl::stall(1).with_wr(2));
                });
            }

            let hacc = R_HACC_BASE + row_m;
            if m == 1 {
                if c == 0 {
                    a.hmul2(hacc, R_WF0, R_XP0, Ctrl::stall(1));
                    a.hmul2(R_HACC_ALT, R_WF0 + 1, R_XP0 + 1, Ctrl::stall(5));
                    a.hfma2(hacc, R_WF0 + 2, R_XP0 + 2, hacc, Ctrl::stall(1));
                    a.hfma2(R_HACC_ALT, R_WF0 + 3, R_XP0 + 3, R_HACC_ALT, Ctrl::stall(1));
                } else {
                    a.hfma2(hacc, R_WF0, R_XP0, hacc, Ctrl::stall(1));
                    a.hfma2(R_HACC_ALT, R_WF0 + 1, R_XP0 + 1, R_HACC_ALT, Ctrl::stall(5));
                    a.hfma2(hacc, R_WF0 + 2, R_XP0 + 2, hacc, Ctrl::stall(1));
                    a.hfma2(R_HACC_ALT, R_WF0 + 3, R_XP0 + 3, R_HACC_ALT, Ctrl::stall(if c == 3 { 6 } else { 1 }));
                }
            } else {
                // Dual-accumulator ILP for M > 1
                a.hmul2(R_T0, R_WF0, R_XP0, Ctrl::stall(1));
                a.hmul2(R_T1, R_WF0 + 1, R_XP0 + 1, Ctrl::stall(5));
                a.hfma2(R_T0, R_WF0 + 2, R_XP0 + 2, R_T0, Ctrl::stall(1));
                a.hfma2(R_T1, R_WF0 + 3, R_XP0 + 3, R_T1, Ctrl::stall(6));
                if c == 0 {
                    a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
                } else {
                    a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                    a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
                }
            }
        }
    }

    // Scale = ((e_u8 + 1) << 23) = 2^(e_u8 - 127) * 2.0 (exact even for e_u8 == 0!)
    if m == 1 {
        a.hadd2(R_HACC_BASE, R_HACC_BASE, R_HACC_ALT, Ctrl::stall(6));
    }
    a.iadd3(R_T0, R_S_U8, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
    a.shf_l(R_SCALE_F32, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));

    // Convert FP16x2 block sum -> FP32 and accumulate into R_ACC[m] (guarded by @P0!)
    a.guarded(Pred::p(0), |a| {
        for row_m in 0..m {
            let hacc = R_HACC_BASE + row_m;
            a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1).reuse_a());
            a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
            a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
            a.ffma(
                R_ACC_BASE + row_m,
                R_T0,
                Src::Reg(R_SCALE_F32),
                Src::Reg(R_ACC_BASE + row_m),
                Ctrl::stall(6),
            );
        }
    });

    // Advance pointers for next 32-block warp wave
    emit_add_u64_imm(&mut a, R_WPTR, 512, 1);
    emit_add_u64_imm(&mut a, R_SPTR, 32, 1);
    emit_add_u64_imm(&mut a, R_XPTR_BASE, 2048, 1);
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    // Warp reduction across all 32 lanes (SHFL is MIO variable-latency -> wr=0 + wait!)
    for row_m in 0..m {
        let acc = R_ACC_BASE + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Epilogue: only lane 0 writes Y[m, row] = alpha * acc + beta * Y_old[m, row]
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_T2, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(R_T1, R_T0, Src::Imm(2), RZ, Ctrl::stall(1)); // y_row_bytes = N * 4
    a.mov(R_KBLK, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_KBLK), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    for row_m in 0..m {
        if row_m > 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T1, 1);
        }
        let acc = R_ACC_BASE + row_m;
        a.fmul(acc, acc, Src::Reg(R_T2), Ctrl::stall(6));
        a.guarded(Pred::p(3), |a| {
            a.ldg_e(MemSize::B32, R_T0, R_WPTR, 0, Ctrl::stall(5).with_wr(0));
            a.ffma(acc, R_T0, Src::Reg(R_T3), Src::Reg(acc), Ctrl::stall(6).with_wait(1 << 0));
        });
        a.stg_e(MemSize::B32, R_WPTR, acc, 0, Ctrl::stall(5).with_rd(1));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_mxfp4_gemv_m{m_rows}_sm70"),
        code: a.finish(),
        regs: if m_rows <= 4 { 56 } else { 64 },
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Fused MoE Top-K Gate+Up+SwiGLU(clamp) `MXFP4` GEMV in ONE kernel launch!
///
/// Computes for `e = CTAID.Y ∈ 0..top_k`, `eid = expert_ids[e]`, `m ∈ 0..M`, `row ∈ 0..N`:
///   `gate = W1[eid, row] · X[m]`
///   `up   = W3[eid, row] · X[m]`
///   `H_out[e, m, row] = f16(silu(min(gate, limit)) * clamp(up, -limit, +limit))`
///
/// Param buffer (`c[0][0x160..0x1B0]`, 80 bytes):
///   `0x160`: X_ptr (`[M, K]` FP16)
///   `0x168`: W1_base (`[E, N, K/2]` u8)
///   `0x170`: S1_base (`[E, N, K/32]` u8)
///   `0x178`: W3_base (`[E, N, K/2]` u8)
///   `0x180`: S3_base (`[E, N, K/32]` u8)
///   `0x188`: H_out (`[top_k, M, N]` FP16)
///   `0x190`: expert_ids_ptr (`[top_k]` u32)
///   `0x198`: N (u32, multiple of 4)
///   `0x19C`: K (u32, multiple of 32)
///   `0x1A0`: expert_w_stride_bytes (u32 = N * (K/2))
///   `0x1A4`: expert_s_stride_bytes (u32 = N * (K/32))
///   `0x1A8`: swiglu_limit (f32, e.g. 10.0)
///   `0x1AC`: neg_swiglu_limit (f32, e.g. -10.0)
pub fn emit_mxfp4_moe_swiglu_gemv_sm70(m_rows: u32) -> GeneratedKernel {
    assert!(matches!(m_rows, 1 | 6), "supported MoE SwiGLU M: 1 (decode) or 6 (DSpark verify)");
    let m = m_rows as u8;
    let mut a = Sm70Asm::new();

    const P_MX_X: u16 = 0x160;
    const P_MX_W1: u16 = 0x168;
    const P_MX_S1: u16 = 0x170;
    const P_MX_W3: u16 = 0x178;
    const P_MX_S3: u16 = 0x180;
    const P_MX_H: u16 = 0x188;
    const P_MX_EIDS: u16 = 0x190;
    const P_MX_N: u16 = 0x198;
    const P_MX_K: u16 = 0x19C;
    const P_MX_WSTRIDE: u16 = 0x1A0;
    const P_MX_SSTRIDE: u16 = 0x1A4;
    const P_MX_LIMIT: u16 = 0x1A8;
    const P_MX_NLIMIT: u16 = 0x1AC;

    // Register map (max reg <= 76 -> 80 regs for M=6, 64 regs for M=1)
    const R_W0: u8 = 0; // R0..R3 (LDG.E.128)
    const R_X0: u8 = 4; // R4..R7 (LDG.E.128)
    const R_WF0: u8 = 8; // R8..R11
    const R_XP0: u8 = 12; // R12..R15
    const R_W1PTR: u8 = 16; // R16..R17
    const R_S1PTR: u8 = 18; // R18..R19
    const R_W3PTR: u8 = 20; // R20..R21
    const R_S3PTR: u8 = 22; // R22..R23
    const R_XPTR_BASE: u8 = 24; // R24..R25
    const R_XPTR_M: u8 = 26; // R26..R27
    const R_X_ROW_BYTES: u8 = 28;
    const R_KBLK: u8 = 29;
    const R_KBLKS: u8 = 30;
    const R_ITERS: u8 = 31;
    const R_ROW: u8 = 32;
    const R_LANE: u8 = 33;
    const R_EX_SLOT: u8 = 34; // CTAID.Y
    const R_C_EM: u8 = 35;
    const R_C_SG: u8 = 36;
    const R_C_2_13: u8 = 37;
    const R_S1_U8: u8 = 38;
    const R_S3_U8: u8 = 39;
    const R_SCALE_F32: u8 = 40;
    const R_T0: u8 = 41;
    const R_T1: u8 = 42;
    const R_T2: u8 = 43;
    const R_T3: u8 = 44;
    // Partial FP16x2 & FP32 accumulators:
    // Gate FP32: R48..R48+M-1; Up FP32: R56..R56+M-1; Gate FP16x2: R64..R64+M-1; Up FP16x2: R72..R72+M-1
    const R_G_ACC: u8 = 48;
    const R_U_ACC: u8 = 56;
    const R_G_HACC: u8 = 64;
    const R_U_HACC: u8 = 72;

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_EX_SLOT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in 0..m {
        a.mov(R_G_ACC + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(R_U_ACC + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T2), 2, None, Ctrl::stall(6));

    // Load expert_id = expert_ids[CTAID.Y] (coherent LDG.E.32.SYS since router writes it dynamically!)
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_XPTR_M, R_EX_SLOT, Src::Reg(R_T2), Src::Cbuf(0, P_MX_EIDS), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_T3, R_XPTR_M, 0, Ctrl::stall(5).with_wr(3)); // R_T3 = eid

    // K_blks, iters, x_row_bytes
    a.mov(R_T0, Src::Cbuf(0, P_MX_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_X_ROW_BYTES, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.iadd3(R_T1, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_T1, Ctrl::stall(6));

    // Wait for eid (SB3), compute 64-bit expert base pointers for W1, S1, W3, S3
    a.mov(R_T1, Src::Cbuf(0, P_MX_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T2, Src::Cbuf(0, P_MX_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W1PTR, R_T3, Src::Reg(R_T1), Src::Cbuf(0, P_MX_W1), false, Ctrl::stall(1).with_wait(1 << 3));
    a.imad_wide(R_W3PTR, R_T3, Src::Reg(R_T1), Src::Cbuf(0, P_MX_W3), false, Ctrl::stall(1));
    a.imad_wide(R_S1PTR, R_T3, Src::Reg(R_T2), Src::Cbuf(0, P_MX_S1), false, Ctrl::stall(1));
    a.imad_wide(R_S3PTR, R_T3, Src::Reg(R_T2), Src::Cbuf(0, P_MX_S3), false, Ctrl::stall(6));

    // Add row * (K/2) + lane * 16 to W1PTR, W3PTR; row * K_blks + lane to S1PTR, S3PTR
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T0, Ctrl::stall(6)); // K/2
    a.imad(R_T2, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_T2, R_LANE, Src::Reg(R_T2), 4, None, Ctrl::stall(6)); // row*(K/2) + lane*16
    emit_add_u64_reg(&mut a, R_W1PTR, R_W1PTR, R_T2, 1);
    emit_add_u64_reg(&mut a, R_W3PTR, R_W3PTR, R_T2, 1);

    a.imad(R_T2, R_ROW, Src::Reg(R_KBLKS), Src::Reg(R_LANE), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_S1PTR, R_S1PTR, R_T2, 1);
    emit_add_u64_reg(&mut a, R_S3PTR, R_S3PTR, R_T2, 1);

    // X_ptr_base = X_base + lane * 64
    a.shf_l(R_T2, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6));
    a.mov(R_XPTR_BASE, Src::Cbuf(0, P_MX_X), Ctrl::stall(1));
    a.mov(R_XPTR_BASE + 1, Src::Cbuf(0, P_MX_X + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_XPTR_BASE, R_XPTR_BASE, R_T2, 1);

    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Process branch b=0 (W1 -> gate) then b=1 (W3 -> up) reusing X from L1!
    for branch in 0u8..2u8 {
        let (w_ptr, s_ptr, s_u8, hacc_base, acc_base) = if branch == 0 {
            (R_W1PTR, R_S1PTR, R_S1_U8, R_G_HACC, R_G_ACC)
        } else {
            (R_W3PTR, R_S3PTR, R_S3_U8, R_U_HACC, R_U_ACC)
        };

        a.guarded(Pred::p(0), |a| {
            a.ldg_e_const(MemSize::B128, R_W0, w_ptr, 0, Ctrl::stall(1).with_wr(0));
            a.ldg_e_const(MemSize::B8, s_u8, s_ptr, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e(MemSize::B128, R_X0, R_XPTR_BASE, 0, Ctrl::stall(5).with_wr(2));
        });

        for c in 0u8..4u8 {
            if c == 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 0));
            }
            emit_unpack_mxfp4_u32_to_4xf16x2(
                &mut a,
                R_W0 + c,
                [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
                [R_T0, R_T1, R_T2, R_T3],
                R_C_EM,
                R_C_SG,
                R_C_2_13,
            );
            let x_off = (c as i32) * 16;
            for row_m in 0..m {
                a.prmt(R_XP0, R_X0, Src::Imm(0x5410), R_X0 + 2, Ctrl::stall(1).with_wait(1 << 2));
                a.prmt(R_XP0 + 1, R_X0, Src::Imm(0x7632), R_X0 + 2, Ctrl::stall(1));
                a.prmt(R_XP0 + 2, R_X0 + 1, Src::Imm(0x5410), R_X0 + 3, Ctrl::stall(1));
                a.prmt(R_XP0 + 3, R_X0 + 1, Src::Imm(0x7632), R_X0 + 3, Ctrl::stall(4));

                // Overlap next X load right before HFMA2!
                if row_m + 1 < m {
                    if row_m == 0 {
                        emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_BASE, R_X_ROW_BYTES, 1);
                    } else {
                        emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_M, R_X_ROW_BYTES, 1);
                    }
                    a.guarded(Pred::p(0), |a| {
                        a.ldg_e(MemSize::B128, R_X0, R_XPTR_M, x_off, Ctrl::stall(1).with_wr(2));
                    });
                } else if c + 1 < 4 {
                    a.guarded(Pred::p(0), |a| {
                        a.ldg_e(MemSize::B128, R_X0, R_XPTR_BASE, x_off + 16, Ctrl::stall(1).with_wr(2));
                    });
                }

                let hacc = hacc_base + row_m;
                a.hmul2(R_T0, R_WF0, R_XP0, Ctrl::stall(1));
                a.hmul2(R_T1, R_WF0 + 1, R_XP0 + 1, Ctrl::stall(5));
                a.hfma2(R_T0, R_WF0 + 2, R_XP0 + 2, R_T0, Ctrl::stall(1));
                a.hfma2(R_T1, R_WF0 + 3, R_XP0 + 3, R_T1, Ctrl::stall(6));
                if c == 0 {
                    a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
                } else {
                    a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                    a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
                }
            }
        }

        a.iadd3(R_T0, s_u8, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
        a.shf_l(R_SCALE_F32, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            for row_m in 0..m {
                let hacc = hacc_base + row_m;
                a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1));
                a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
                a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
                a.ffma(acc_base + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(acc_base + row_m), Ctrl::stall(6));
            }
        });
    }

    emit_add_u64_imm(&mut a, R_W1PTR, 512, 1);
    emit_add_u64_imm(&mut a, R_W3PTR, 512, 1);
    emit_add_u64_imm(&mut a, R_S1PTR, 32, 1);
    emit_add_u64_imm(&mut a, R_S3PTR, 32, 1);
    emit_add_u64_imm(&mut a, R_XPTR_BASE, 2048, 1);
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    // Warp reduce gate and up across 32 lanes (SHFL is MIO variable-latency -> wr=0 + wait!)
    for row_m in 0..m {
        for base in [R_G_ACC, R_U_ACC] {
            let acc = base + row_m;
            for delta in [16u8, 8, 4, 2, 1] {
                a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
                a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
            }
        }
    }

    // Epilogue (lane 0): SwiGLU with DeepSeek-V4.1-Flash clamp(gate <= +limit, -limit <= up <= +limit) -> FP16
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    // H_out[e, m, row] FP16: base = H_out + ((e * M) * N + row) * 2
    a.mov(R_T0, Src::Cbuf(0, P_MX_N), Ctrl::stall(6));
    a.shf_l(R_T1, R_T0, Src::Imm(1), RZ, Ctrl::stall(1)); // row_stride_bytes = N * 2
    a.imad(R_T2, R_EX_SLOT, Src::Imm(m as u32), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_T2, R_T2, Src::Reg(R_T0), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T3, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_W1PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_MX_H), false, Ctrl::stall(6));

    // Constants for SwiGLU: -log2(e) = -1.4426950408889634 (0xBFB8_AA3B), 1.0 (0x3F80_0000)
    a.mov(R_C_EM, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1)); // -log2(e)
    a.mov(R_C_SG, Src::Imm(0x3F80_0000u32), Ctrl::stall(1)); // 1.0f

    for row_m in 0..m {
        if row_m > 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 3));
            emit_add_u64_reg(&mut a, R_W1PTR, R_W1PTR, R_T1, 1);
        }
        let g = R_G_ACC + row_m;
        let u = R_U_ACC + row_m;
        // gate = min(gate, +limit)
        a.fmnmx(g, g, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(1));
        // up = clamp(up, -limit, +limit)
        a.fmnmx(u, u, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(6));
        a.fmnmx(u, u, Src::Cbuf(0, P_MX_NLIMIT), true, Ctrl::stall(1));
        // silu(g) = g / (1.0 + exp2(-g * log2(e)))
        a.fmul(R_T2, g, Src::Reg(R_C_EM), Ctrl::stall(6));
        a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
        a.fadd(R_T2, R_T2, Src::Reg(R_C_SG), Ctrl::stall(6).with_wait(1 << 0));
        a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(1));
        a.fmul(R_T2, g, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_T2, R_T2, Src::Reg(u), Ctrl::stall(6));
        // Convert FP32 -> FP16 (XU variable latency -> wr=2!)
        a.f2f_f16_f32(R_T3, Src::Reg(R_T2), Ctrl::stall(5).with_wr(2));
        a.stg_e(MemSize::B16, R_W1PTR, R_T3, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(3));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_mxfp4_moe_swiglu_m{m_rows}_sm70"),
        code: a.finish(),
        regs: if m_rows == 1 { 80 } else { 80 },
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Fused MoE Top-K Down-Projection + Weighted Sum (`W2`) in ONE kernel launch (ZERO atomics!).
///
/// Computes for `m ∈ 0..M`, `row ∈ 0..N`:
///   `Y[m, row] = sum_{e=0..top_k-1} route_w[m, e] * (W2[expert_ids[e], row] · H[e, m])`
///
/// Param buffer (`c[0][0x160..0x1A0]`, 64 bytes):
///   `0x160`: H_ptr (`[top_k, M, K]` FP16)
///   `0x168`: W2_base (`[E, N, K/2]` u8)
///   `0x170`: S2_base (`[E, N, K/32]` u8)
///   `0x178`: Y_out (`[M, N]` FP32)
///   `0x180`: expert_ids_ptr (`[top_k]` u32)
///   `0x188`: route_w_ptr (`[M, top_k]` f32)
///   `0x190`: N (u32, multiple of 4)
///   `0x194`: K (u32, multiple of 32)
///   `0x198`: expert_w_stride_bytes (u32)
///   `0x19C`: expert_s_stride_bytes (u32)
///   `0x1A0`: top_k (u32, e.g. 6)
pub fn emit_mxfp4_moe_down_gemv_sm70(m_rows: u32) -> GeneratedKernel {
    emit_mxfp4_moe_down_gemv_impl(m_rows, false)
}

/// Accumulating (`Y += routed`) variant of `emit_mxfp4_moe_down_gemv_sm70` so `shared_experts.w2` can run
/// CONCURRENTLY with `moe_sw` into `Y` (`beta = 0.0`), and then `moe_dn_add` adds routed output onto `Y`!
pub fn emit_mxfp4_moe_down_add_gemv_sm70(m_rows: u32) -> GeneratedKernel {
    emit_mxfp4_moe_down_gemv_impl(m_rows, true)
}

fn emit_mxfp4_moe_down_gemv_impl(m_rows: u32, add_to_y: bool) -> GeneratedKernel {
    assert!(matches!(m_rows, 1 | 6), "supported MoE Down M: 1 or 6");
    let m = m_rows as u8;
    let mut a = Sm70Asm::new();

    const P_D_H: u16 = 0x160;
    const P_D_W2: u16 = 0x168;
    const P_D_S2: u16 = 0x170;
    const P_D_Y: u16 = 0x178;
    const P_D_EIDS: u16 = 0x180;
    const P_D_RW: u16 = 0x188;
    const P_D_N: u16 = 0x190;
    const P_D_K: u16 = 0x194;
    const P_D_WSTRIDE: u16 = 0x198;
    const P_D_SSTRIDE: u16 = 0x19C;
    const P_D_TOPK: u16 = 0x1A0;

    const R_W0: u8 = 0; // R0..R3
    const R_X0: u8 = 4; // R4..R7
    const R_WF0: u8 = 8; // R8..R11
    const R_XP0: u8 = 12; // R12..R15
    const R_WPTR: u8 = 16; // R16..R17
    const R_SPTR: u8 = 18; // R18..R19
    const R_XPTR_BASE: u8 = 20; // R20..R21
    const R_XPTR_M: u8 = 22; // R22..R23
    const R_X_ROW_BYTES: u8 = 24;
    const R_KBLK: u8 = 25;
    const R_KBLKS: u8 = 26;
    const R_ITERS: u8 = 27;
    const R_ROW: u8 = 28;
    const R_LANE: u8 = 29;
    const R_C_EM: u8 = 30;
    const R_C_SG: u8 = 31;
    const R_C_2_13: u8 = 32;
    const R_S_U8: u8 = 33;
    const R_SCALE_F32: u8 = 34;
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_T2: u8 = 37;
    const R_T3: u8 = 38;
    const R_E_IDX: u8 = 39;
    const R_W_ROW_OFF: u8 = 40;
    const R_S_ROW_OFF: u8 = 41;
    const R_H_EX_STRIDE: u8 = 42;
    const R_HACC_BASE: u8 = 44; // R44..R49
    const R_EACC_BASE: u8 = 50; // R50..R55 (per-expert partial acc)
    const R_TOT_BASE: u8 = 56; // R56..R61 (total weighted sum across experts)

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in 0..m {
        a.mov(R_TOT_BASE + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T2), 2, None, Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, P_D_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_X_ROW_BYTES, R_T0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.imad(R_H_EX_STRIDE, R_X_ROW_BYTES, Src::Imm(m as u32), Src::Reg(RZ), false, Ctrl::stall(1));

    // Precompute row*(K/2) + lane*16 and row*K_blks + lane
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T0, Ctrl::stall(6));
    a.imad(R_W_ROW_OFF, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_W_ROW_OFF, R_LANE, Src::Reg(R_W_ROW_OFF), 4, None, Ctrl::stall(1));
    a.imad(R_S_ROW_OFF, R_ROW, Src::Reg(R_KBLKS), Src::Reg(R_LANE), false, Ctrl::stall(6));

    a.mov(R_E_IDX, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_expert = a.label();
    a.bind(lbl_expert);

    // Zero per-expert accumulators
    for r in 0..m {
        a.mov(R_EACC_BASE + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    // Load eid = expert_ids[e]
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_XPTR_M, R_E_IDX, Src::Reg(R_T2), Src::Cbuf(0, P_D_EIDS), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_T3, R_XPTR_M, 0, Ctrl::stall(5).with_wr(3));

    // Compute W2_ptr, S2_ptr, H_ptr for expert e
    a.mov(R_T0, Src::Cbuf(0, P_D_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, P_D_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_T3, Src::Reg(R_T0), Src::Cbuf(0, P_D_W2), false, Ctrl::stall(1).with_wait(1 << 3));
    a.imad_wide(R_SPTR, R_T3, Src::Reg(R_T1), Src::Cbuf(0, P_D_S2), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_W_ROW_OFF, 1);
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_S_ROW_OFF, 1);

    // H_ptr = H_base + e * H_ex_stride + lane * 64
    a.imad_wide(R_XPTR_BASE, R_E_IDX, Src::Reg(R_H_EX_STRIDE), Src::Cbuf(0, P_D_H), false, Ctrl::stall(6));
    a.shf_l(R_T2, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_XPTR_BASE, R_XPTR_BASE, R_T2, 1);

    a.iadd3(R_T1, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_T1, Ctrl::stall(1));
    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_kloop = a.label();
    a.bind(lbl_kloop);
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_WPTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_SPTR, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e(MemSize::B128, R_X0, R_XPTR_BASE, 0, Ctrl::stall(5).with_wr(2));
    });

    for c in 0u8..4u8 {
        if c == 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        emit_unpack_mxfp4_u32_to_4xf16x2(
            &mut a,
            R_W0 + c,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_EM,
            R_C_SG,
            R_C_2_13,
        );
        let x_off = (c as i32) * 16;
        for row_m in 0..m {
            a.prmt(R_XP0, R_X0, Src::Imm(0x5410), R_X0 + 2, Ctrl::stall(1).with_wait(1 << 2));
            a.prmt(R_XP0 + 1, R_X0, Src::Imm(0x7632), R_X0 + 2, Ctrl::stall(1));
            a.prmt(R_XP0 + 2, R_X0 + 1, Src::Imm(0x5410), R_X0 + 3, Ctrl::stall(1));
            a.prmt(R_XP0 + 3, R_X0 + 1, Src::Imm(0x7632), R_X0 + 3, Ctrl::stall(4));

            if row_m + 1 < m {
                if row_m == 0 {
                    emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_BASE, R_X_ROW_BYTES, 1);
                } else {
                    emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_M, R_X_ROW_BYTES, 1);
                }
                a.guarded(Pred::p(0), |a| {
                    a.ldg_e(MemSize::B128, R_X0, R_XPTR_M, x_off, Ctrl::stall(1).with_wr(2));
                });
            } else if c + 1 < 4 {
                a.guarded(Pred::p(0), |a| {
                    a.ldg_e(MemSize::B128, R_X0, R_XPTR_BASE, x_off + 16, Ctrl::stall(1).with_wr(2));
                });
            }

            let hacc = R_HACC_BASE + row_m;
            a.hmul2(R_T0, R_WF0, R_XP0, Ctrl::stall(1));
            a.hmul2(R_T1, R_WF0 + 1, R_XP0 + 1, Ctrl::stall(5));
            a.hfma2(R_T0, R_WF0 + 2, R_XP0 + 2, R_T0, Ctrl::stall(1));
            a.hfma2(R_T1, R_WF0 + 3, R_XP0 + 3, R_T1, Ctrl::stall(6));
            if c == 0 {
                a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
            } else {
                a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
            }
        }
    }

    a.iadd3(R_T0, R_S_U8, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
    a.shf_l(R_SCALE_F32, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        for row_m in 0..m {
            let hacc = R_HACC_BASE + row_m;
            a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1).reuse_a());
            a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
            a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
            a.ffma(R_EACC_BASE + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(R_EACC_BASE + row_m), Ctrl::stall(6));
        }
    });

    emit_add_u64_imm(&mut a, R_WPTR, 512, 1);
    emit_add_u64_imm(&mut a, R_SPTR, 32, 1);
    emit_add_u64_imm(&mut a, R_XPTR_BASE, 2048, 1);
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_kloop, Ctrl::stall(5));

    // Accumulate weighted expert contribution into R_TOT_BASE[m] (all lanes hold weighted partial; reduce ONCE at end!)
    for row_m in 0..m {
        // rw = route_w[row_m * top_k + e]
        a.mov(R_T0, Src::Cbuf(0, P_D_TOPK), Ctrl::stall(6));
        a.imad(R_T1, R_T0, Src::Imm(row_m as u32), Src::Reg(R_E_IDX), false, Ctrl::stall(6));
        a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_XPTR_M, R_T1, Src::Reg(R_T2), Src::Cbuf(0, P_D_RW), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_T3, R_XPTR_M, 0, Ctrl::stall(5).with_wr(3));
        a.ffma(
            R_TOT_BASE + row_m,
            R_EACC_BASE + row_m,
            Src::Reg(R_T3),
            Src::Reg(R_TOT_BASE + row_m),
            Ctrl::stall(6).with_wait(1 << 3),
        );
    }

    a.iadd3(R_E_IDX, R_E_IDX, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_E_IDX, Src::Cbuf(0, P_D_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), lbl_expert, Ctrl::stall(5));

    // Single final warp reduction across 32 lanes! (SHFL is MIO variable-latency -> wr=0 + wait!)
    for row_m in 0..m {
        let tot = R_TOT_BASE + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, tot, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(tot, tot, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Store Y[m, row] from lane 0
    a.isetp(3, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(3), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Cbuf(0, P_D_N), Ctrl::stall(6));
    a.shf_l(R_T1, R_T0, Src::Imm(2), RZ, Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_T2), Src::Cbuf(0, P_D_Y), false, Ctrl::stall(6));
    for row_m in 0..m {
        if row_m > 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T1, 1);
        }
        if add_to_y {
            a.ldg_e(MemSize::B32, R_T3, R_WPTR, 0, Ctrl::stall(5).with_wr(0));
            a.fadd(R_TOT_BASE + row_m, R_TOT_BASE + row_m, Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 0));
        }
        a.stg_e(MemSize::B32, R_WPTR, R_TOT_BASE + row_m, 0, Ctrl::stall(5).with_rd(1));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if add_to_y {
            format!("sass_mxfp4_moe_down_add_m{m_rows}_sm70")
        } else {
            format!("sass_mxfp4_moe_down_m{m_rows}_sm70")
        },
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Zero-Waste Grouped Indirect MoE SwiGLU (`W1 + W3 + SwiGLU(clamp=10)`) for `g_cnt ∈ 1..=6` tokens per unique expert!
///
/// Reads each unique local expert's `12.16 MB` (`W1 + W3`) EXACTLY ONCE for ONLY the exact `g_cnt` tokens routed to it,
/// and writes directly into `H_out[dst_slot[r], row]` (zero wasted compute, zero precision change!).
///
/// Descriptor layout (`128 B` per group `g = CTAID.Y`, stride = `128 B`):
///   `+0`:        `slot_id: u32`       (expert slot in VRAM pool)
///   `+4..+28`:   `tok_idx[0..6]: u32` (source row in `X[tok_idx, K]` FP16)
///   `+28..+52`:  `dst_slot[0..6]: u32`(destination row in `H_out[dst_slot, N]` FP16)
///   `+52..+76`:  `rw[0..6]: f32`      (routing weights, consumed by `moe_dn_indirect`)
///
/// Param buffer (`c[0][0x160..0x1B0]`, 80 bytes):
///   `0x160`: X_ptr, `0x168`: W1_base, `0x170`: S1_base, `0x178`: W3_base, `0x180`: S3_base,
///   `0x188`: H_out, `0x190`: desc_base, `0x198`: N (u32), `0x19C`: K (u32),
///   `0x1A0`: expert_w_stride_bytes (u32), `0x1A4`: expert_s_stride_bytes (u32),
///   `0x1A8`: swiglu_limit (f32), `0x1AC`: neg_swiglu_limit (f32).
/// Launch: `block = 128` (`4` warps = 4 rows/CTA), `grid = (N / 4, num_groups, 1)`, `smem = g_cnt * 2048` (128-thread coalesced `X` staging), `regs = 56..80`.
pub fn emit_mxfp4_moe_swiglu_indirect_sm70(g_cnt: u32) -> GeneratedKernel {
    assert!((1..=6).contains(&g_cnt), "supported indirect MoE SwiGLU g_cnt: 1..=6");
    let g = g_cnt as u8;
    let mut a = Sm70Asm::new();

    const P_MX_X: u16 = 0x160;
    const P_MX_W1: u16 = 0x168;
    const P_MX_S1: u16 = 0x170;
    const P_MX_W3: u16 = 0x178;
    const P_MX_S3: u16 = 0x180;
    const P_MX_H: u16 = 0x188;
    const P_MX_DESC: u16 = 0x190;
    const P_MX_N: u16 = 0x198;
    const P_MX_K: u16 = 0x19C;
    const P_MX_WSTRIDE: u16 = 0x1A0;
    const P_MX_SSTRIDE: u16 = 0x1A4;
    const P_MX_LIMIT: u16 = 0x1A8;
    const P_MX_NLIMIT: u16 = 0x1AC;

    const R_W0: u8 = 0; // R0..R3
    const R_X0: u8 = 4; // R4..R7 (ping-pong SMEM/LDS buffer A, SB2)
    const R_X1: u8 = 8; // R8..R11 (ping-pong SMEM/LDS buffer B, SB3)
    const R_WF0: u8 = 12; // R12..R15 (unpacked & pre-permuted [(n1,n0),(n3,n2),(n5,n4),(n7,n6)]!)
    const R_W1PTR: u8 = 16; // R16..R17
    const R_S1PTR: u8 = 18; // R18..R19
    const R_W3PTR: u8 = 20; // R20..R21
    const R_S3PTR: u8 = 22; // R22..R23
    const R_DESC_PTR: u8 = 24; // R24..R25
    const R_KBLK: u8 = 26;
    const R_KBLKS: u8 = 27;
    const R_ITERS: u8 = 28;
    const R_ROW: u8 = 29;
    const R_LANE: u8 = 30;
    const R_C_EM: u8 = 31;
    const R_C_SG: u8 = 32;
    const R_C_2_13: u8 = 33;
    const R_S_U8: u8 = 34;
    const R_SCALE_F32: u8 = R_WF0; // live only after c-loop ends!
    const R_T0: u8 = 35;
    const R_T1: u8 = 36;
    const R_T2: u8 = 37;
    const R_T3: u8 = 38;
    const R_STS_OFF: u8 = 39; // (tid & 3) * 512 + (tid >> 2) * 16 (0..2032)
    const R_LDS_OFF: u8 = 40; // lane * 16 (0..496 -> 0-way bank conflict!)
    const R_KLOAD: u8 = 41; // k_base + (tid >> 2) (coalesced X-load guard)
    // Even-aligned coalesced 128-thread R_XPTR[0..g] (`2*g` regs, 0 strided LSU replays!)
    let r_xptr: u8 = 42;
    let r_g_acc: u8 = 42 + 2 * g;
    let r_u_acc: u8 = 42 + 3 * g;
    let r_hacc: u8 = 42 + 4 * g;
    let n_regs: u32 = (((42 + 5 * g) as u32 + 2 + 7) & !7).max(56);

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // group index g

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in 0..g {
        a.mov(r_g_acc + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(r_u_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T3, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T3), 2, None, Ctrl::stall(1));

    // Coalesced SMEM staging offsets for tid = 0..127:
    //   lane_t = tid >> 2 (0..31 -> R_KLOAD), c_t = tid & 3 (0..3)
    //   R_STS_OFF = c_t * 512 + lane_t * 16; R_LDS_OFF = lane * 16 (0-way bank conflict!)
    a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T3, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(R_STS_OFF, R_T3, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(1)); // c_t*512 + lane_t*16
    a.shf_l(R_T3, R_T0, Src::Imm(4), RZ, Ctrl::stall(1)); // tid * 16 (coalesced global X byte offset!)

    // desc_ptr = desc_base + group_idx * 128
    a.mov(R_T1, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_DESC_PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_MX_DESC), false, Ctrl::stall(6));

    // Load slot_id (SB3 -> R_T2) + tok_idx[0..g] into temporary slots `r_hacc + r` (SB2)
    a.ldg_e(MemSize::B32, R_T2, R_DESC_PTR, 0, Ctrl::stall(1).with_wr(3));
    for r in 0..g {
        a.ldg_e(MemSize::B32, r_hacc + r, R_DESC_PTR, 4 + (r as i32) * 4, Ctrl::stall(1).with_wr(2));
    }

    // K_blks, iters, x_row_bytes = K * 2
    a.mov(R_T0, Src::Cbuf(0, P_MX_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_T0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.iadd3(R_ITERS, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));

    // Precompute coalesced 128-thread pointers `r_xptr[r] = X_base + tok_idx[r] * (K * 2) + tid * 16`!
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for r in 0..g {
        a.imad_wide(r_xptr + r * 2, r_hacc + r, Src::Reg(R_T1), Src::Cbuf(0, P_MX_X), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, r_xptr + r * 2, r_xptr + r * 2, R_T3, 1);
    }

    // Wait slot_id (SB3 -> R_T2), compute 64-bit expert base pointers for W1, S1, W3, S3
    a.mov(R_T1, Src::Cbuf(0, P_MX_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, P_MX_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W1PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_MX_W1), false, Ctrl::stall(1).with_wait(1 << 3));
    a.imad_wide(R_W3PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_MX_W3), false, Ctrl::stall(1));
    a.imad_wide(R_S1PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_MX_S1), false, Ctrl::stall(1));
    a.imad_wide(R_S3PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_MX_S3), false, Ctrl::stall(6));

    // Add row * (K/2) + lane * 16 to W1PTR, W3PTR; row * K_blks + lane to S1PTR, S3PTR
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T0, Ctrl::stall(6));
    a.imad(R_T2, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_T2, R_LANE, Src::Reg(R_T2), 4, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_W1PTR, R_W1PTR, R_T2, 1);
    emit_add_u64_reg(&mut a, R_W3PTR, R_W3PTR, R_T2, 1);

    a.imad(R_T2, R_ROW, Src::Reg(R_KBLKS), Src::Reg(R_LANE), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_S1PTR, R_S1PTR, R_T2, 1);
    emit_add_u64_reg(&mut a, R_S3PTR, R_S3PTR, R_T2, 1);

    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Overlap HBM2 W1/S1 load (p0) with 128-thread 100%-coalesced X[0..g] -> SMEM staging (p3)!
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_W1PTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_S1PTR, 0, Ctrl::stall(1).with_wr(1));
    });
    let ldg_x0_st = if g == 1 { 5 } else { 1 };
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(ldg_x0_st).with_wr(2));
    });
    for r in 0..g {
        let (cur_x, cur_sb, nxt_x, nxt_sb) = if r % 2 == 0 {
            (R_X0, 2u8, R_X1, 3u8)
        } else {
            (R_X1, 3u8, R_X0, 2u8)
        };
        if r + 1 < g {
            let w_rd = if r >= 1 { 1u8 << 4 } else { 0 };
            a.guarded(Pred::p(3), |a| {
                a.ldg_e_const(MemSize::B128, nxt_x, r_xptr + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_rd));
            });
        }
        let sts_st = if r + 1 == g { 5 } else { 1 };
        a.guarded(Pred::p(3), |a| {
            a.sts(MemSize::B128, R_STS_OFF, cur_x, (r as i32) * 2048, Ctrl::stall(sts_st).with_wait(1 << cur_sb).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Both branch 0 (W1) and branch 1 (W3) read X straight from 0-bank-conflict SMEM (64x less LSU pressure!)
    let total_steps = 4 * (g as usize);
    for branch in 0u8..2u8 {
        let acc_base = if branch == 0 { r_g_acc } else { r_u_acc };
        if branch == 1 {
            a.guarded(Pred::p(0), |a| {
                a.ldg_e_const(MemSize::B128, R_W0, R_W3PTR, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B8, R_S_U8, R_S3PTR, 0, Ctrl::stall(1).with_wr(1));
            });
        }
        // Preload first SMEM chunk (c=0, row=0) -> R_X0 (SB2)
        a.lds(MemSize::B128, R_X0, R_LDS_OFF, 0, Ctrl::stall(1).with_wr(2));

        for c in 0u8..4u8 {
            if c == 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 0));
            }
            emit_unpack_mxfp4_u32_to_4xf16x2(
                &mut a,
                R_W0 + c,
                [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
                [R_T0, R_T1, R_T2, R_T3],
                R_C_EM,
                R_C_SG,
                R_C_2_13,
            );
            // Hoist 4x PRMT ONCE onto W -> [(n1,n0),(n3,n2),(n5,n4),(n7,n6)] matching X directly (0 PRMTs per row!)
            a.prmt(R_T0, R_WF0, Src::Imm(0x5410), R_WF0 + 1, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_T1, R_WF0 + 2, Src::Imm(0x5410), R_WF0 + 3, Ctrl::stall(1).reuse_a().reuse_c());
            a.prmt(R_T2, R_WF0, Src::Imm(0x7632), R_WF0 + 1, Ctrl::stall(1));
            a.prmt(R_T3, R_WF0 + 2, Src::Imm(0x7632), R_WF0 + 3, Ctrl::stall(4));
            a.mov(R_WF0, Src::Reg(R_T0), Ctrl::stall(1));
            a.mov(R_WF0 + 1, Src::Reg(R_T1), Ctrl::stall(1));
            a.mov(R_WF0 + 2, Src::Reg(R_T2), Ctrl::stall(1));
            a.mov(R_WF0 + 3, Src::Reg(R_T3), Ctrl::stall(4));

            for row_m in 0..g {
                let step_idx = (c as usize) * (g as usize) + (row_m as usize);
                let (cur_x, cur_sb, nxt_x, nxt_sb) = if step_idx % 2 == 0 {
                    (R_X0, 2u8, R_X1, 3u8)
                } else {
                    (R_X1, 3u8, R_X0, 2u8)
                };
                if step_idx + 1 < total_steps {
                    let next_row = ((step_idx + 1) % (g as usize)) as i32;
                    let next_c = ((step_idx + 1) / (g as usize)) as i32;
                    a.lds(MemSize::B128, nxt_x, R_LDS_OFF, next_row * 2048 + next_c * 512, Ctrl::stall(1).with_wr(nxt_sb));
                }

                let hacc = r_hacc + row_m;
                a.hmul2(R_T0, R_WF0, cur_x, Ctrl::stall(1).with_wait(1 << cur_sb));
                a.hmul2(R_T1, R_WF0 + 1, cur_x + 1, Ctrl::stall(5));
                a.hfma2(R_T0, R_WF0 + 2, cur_x + 2, R_T0, Ctrl::stall(1));
                a.hfma2(R_T1, R_WF0 + 3, cur_x + 3, R_T1, Ctrl::stall(6));
                if c == 0 {
                    a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
                } else {
                    a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                    a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
                }
            }
        }

        a.iadd3(R_T0, R_S_U8, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
        a.shf_l(R_SCALE_F32, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.guarded(Pred::p(0), |a| {
            for row_m in 0..g {
                let hacc = r_hacc + row_m;
                a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1));
                a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
                a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
                a.ffma(acc_base + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(acc_base + row_m), Ctrl::stall(1));
            }
        });
    }

    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_W1PTR, 512, 1);
    emit_add_u64_imm(&mut a, R_W3PTR, 512, 1);
    emit_add_u64_imm(&mut a, R_S1PTR, 32, 1);
    emit_add_u64_imm(&mut a, R_S3PTR, 32, 1);
    for r in 0..g {
        emit_add_u64_imm(&mut a, r_xptr + r * 2, 2048, 1);
    }
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    // Warp reduce gate and up across 32 lanes
    for row_m in 0..g {
        for base in [r_g_acc, r_u_acc] {
            let acc = base + row_m;
            for delta in [16u8, 8, 4, 2, 1] {
                a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
                a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
            }
        }
    }

    // Epilogue (lane 0): SwiGLU -> FP16 stored at H_out[dst_slot[row_m], row]
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_KBLKS, Src::Cbuf(0, P_MX_N), Ctrl::stall(1)); // reuse dead R_KBLKS for N
    a.mov(R_C_EM, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1)); // -log2(e)
    a.mov(R_C_SG, Src::Imm(0x3F80_0000u32), Ctrl::stall(1)); // 1.0f
    a.mov(R_C_2_13, Src::Imm(2), Ctrl::stall(6)); // sizeof(f16)

    for row_m in 0..g {
        // Overlap dst_slot load (SB4) with SwiGLU math!
        a.ldg_e(MemSize::B32, R_T0, R_DESC_PTR, 28 + (row_m as i32) * 4, Ctrl::stall(1).with_wr(4));

        let gr = r_g_acc + row_m;
        let ur = r_u_acc + row_m;
        a.fmnmx(gr, gr, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(1));
        a.fmnmx(ur, ur, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(6));
        a.fmnmx(ur, ur, Src::Cbuf(0, P_MX_NLIMIT), true, Ctrl::stall(1));
        a.fmul(R_T2, gr, Src::Reg(R_C_EM), Ctrl::stall(6));
        a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
        a.fadd(R_T2, R_T2, Src::Reg(R_C_SG), Ctrl::stall(6).with_wait(1 << 0));
        a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(1));
        a.fmul(R_T2, gr, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_T2, R_T2, Src::Reg(ur), Ctrl::stall(6));
        let w_f2f = if row_m > 0 { 1u8 << 3 } else { 0 };
        a.f2f_f16_f32(R_T3, Src::Reg(R_T2), Ctrl::stall(5).with_wr(2).with_wait(w_f2f));

        a.imad(R_T1, R_T0, Src::Reg(R_KBLKS), Src::Reg(R_ROW), false, Ctrl::stall(6).with_wait(1 << 4));
        a.imad_wide(R_W1PTR, R_T1, Src::Reg(R_C_2_13), Src::Cbuf(0, P_MX_H), false, Ctrl::stall(8));
        a.stg_e(MemSize::B16, R_W1PTR, R_T3, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(3));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_mxfp4_moe_swiglu_ind_g{g_cnt}_sm70"),
        code: a.finish(),
        regs: n_regs,
        barriers: 1,
        smem_bytes: g_cnt * 2048,
        block_x: 128,
    }
}

/// Zero-Waste Grouped Indirect MoE Down-Projection (`W2`) for `g_cnt ∈ 1..=6` tokens per unique expert!
///
/// Reads each unique local expert's `6.08 MB` `W2` EXACTLY ONCE for ONLY its `g_cnt` active `moe_h` slots,
/// multiplies by `rw[r]`, and writes into `Y_tmp[dst_slot[r], row]` (followed by `emit_moe_reduce_add_f32_sm70`).
/// Uses the EXACT SAME `128 B` descriptor as `emit_mxfp4_moe_swiglu_indirect_sm70`!
///
/// Param buffer (`c[0][0x160..0x198]`, 56 bytes):
///   `0x160`: H_base, `0x168`: W2_base, `0x170`: S2_base, `0x178`: Y_tmp_out, `0x180`: desc_base,
///   `0x188`: N (u32), `0x18C`: K (u32), `0x190`: expert_w_stride_bytes (u32), `0x194`: expert_s_stride_bytes (u32).
/// Launch: `block = 128` (`4` warps = 4 rows/CTA), `grid = (N / 4, num_groups, 1)`, `smem = g_cnt * 2048` (128-thread coalesced `H` staging), `regs = 48..64`.
pub fn emit_mxfp4_moe_down_indirect_sm70(g_cnt: u32) -> GeneratedKernel {
    assert!((1..=6).contains(&g_cnt), "supported indirect MoE Down g_cnt: 1..=6");
    let g = g_cnt as u8;
    let mut a = Sm70Asm::new();

    const P_D_H: u16 = 0x160;
    const P_D_W2: u16 = 0x168;
    const P_D_S2: u16 = 0x170;
    const P_D_Y: u16 = 0x178;
    const P_D_DESC: u16 = 0x180;
    const P_D_N: u16 = 0x188;
    const P_D_K: u16 = 0x18C;
    const P_D_WSTRIDE: u16 = 0x190;
    const P_D_SSTRIDE: u16 = 0x194;

    const R_W0: u8 = 0; // R0..R3
    const R_X0: u8 = 4; // R4..R7 (ping-pong SMEM/LDS buffer A, SB2)
    const R_X1: u8 = 8; // R8..R11 (ping-pong SMEM/LDS buffer B, SB3)
    const R_WF0: u8 = 12; // R12..R15 (unpacked & pre-permuted [(n1,n0),(n3,n2),(n5,n4),(n7,n6)]!)
    const R_WPTR: u8 = 16; // R16..R17
    const R_SPTR: u8 = 18; // R18..R19
    const R_DESC_PTR: u8 = 20; // R20..R21
    const R_KBLK: u8 = 22;
    const R_KBLKS: u8 = 23;
    const R_ITERS: u8 = 24;
    const R_ROW: u8 = 25;
    const R_LANE: u8 = 26;
    const R_C_EM: u8 = 27;
    const R_C_SG: u8 = 28;
    const R_C_2_13: u8 = 29;
    const R_S_U8: u8 = 30;
    const R_SCALE_F32: u8 = R_WF0; // live only after c-loop ends!
    const R_T0: u8 = 31;
    const R_T1: u8 = 32;
    const R_T2: u8 = 33;
    const R_T3: u8 = 34;
    const R_STS_OFF: u8 = 35; // (tid & 3) * 512 + (tid >> 2) * 16
    const R_LDS_OFF: u8 = 36; // lane * 16 (0-way bank conflict!)
    const R_KLOAD: u8 = 37; // k_base + (tid >> 2)
    // Even-aligned coalesced 128-thread R_XPTR[0..g] (`2*g` regs, ALL g=1..6 <= 64 regs!)
    let r_xptr: u8 = 38;
    let r_hacc: u8 = 38 + 2 * g;
    let r_acc: u8 = 38 + 3 * g;
    let n_regs: u32 = (((38 + 4 * g) as u32 + 2 + 7) & !7).max(48);

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in 0..g {
        a.mov(r_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T3, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T3), 2, None, Ctrl::stall(1));

    // Coalesced SMEM staging offsets for tid = 0..127
    a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T3, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(R_STS_OFF, R_T3, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(1));
    a.shf_l(R_T3, R_T0, Src::Imm(4), RZ, Ctrl::stall(1)); // tid * 16

    // desc_ptr = desc_base + group_idx * 128
    a.mov(R_T1, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_DESC_PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_D_DESC), false, Ctrl::stall(6));

    // Load slot_id (SB3 -> R_T2) + dst_slot[0..g] into temporary `r_hacc + r` (SB2)
    a.ldg_e(MemSize::B32, R_T2, R_DESC_PTR, 0, Ctrl::stall(1).with_wr(3));
    for r in 0..g {
        a.ldg_e(MemSize::B32, r_hacc + r, R_DESC_PTR, 28 + (r as i32) * 4, Ctrl::stall(1).with_wr(2));
    }

    a.mov(R_T0, Src::Cbuf(0, P_D_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_T0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.iadd3(R_ITERS, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));

    // Precompute coalesced 128-thread pointers `r_xptr[r] = H_base + dst_slot[r] * (K * 2) + tid * 16`!
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for r in 0..g {
        a.imad_wide(r_xptr + r * 2, r_hacc + r, Src::Reg(R_T1), Src::Cbuf(0, P_D_H), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, r_xptr + r * 2, r_xptr + r * 2, R_T3, 1);
    }

    // Wait slot_id (SB3 -> R_T2), compute W2_ptr & S2_ptr
    a.mov(R_T1, Src::Cbuf(0, P_D_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, P_D_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_D_W2), false, Ctrl::stall(1).with_wait(1 << 3));
    a.imad_wide(R_SPTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_D_S2), false, Ctrl::stall(6));

    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T0, Ctrl::stall(6)); // K/2
    a.imad(R_T2, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_T2, R_LANE, Src::Reg(R_T2), 4, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T2, 1);

    a.imad(R_T2, R_ROW, Src::Reg(R_KBLKS), Src::Reg(R_LANE), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_T2, 1);

    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Overlap HBM2 W2/S2 load (p0) with 128-thread 100%-coalesced H[0..g] -> SMEM staging (p3)!
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_WPTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_SPTR, 0, Ctrl::stall(1).with_wr(1));
    });
    let ldg_x0_st = if g == 1 { 5 } else { 1 };
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(ldg_x0_st).with_wr(2));
    });
    for r in 0..g {
        let (cur_x, cur_sb, nxt_x, nxt_sb) = if r % 2 == 0 {
            (R_X0, 2u8, R_X1, 3u8)
        } else {
            (R_X1, 3u8, R_X0, 2u8)
        };
        if r + 1 < g {
            let w_rd = if r >= 1 { 1u8 << 4 } else { 0 };
            a.guarded(Pred::p(3), |a| {
                a.ldg_e_const(MemSize::B128, nxt_x, r_xptr + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_rd));
            });
        }
        let sts_st = if r + 1 == g { 5 } else { 1 };
        a.guarded(Pred::p(3), |a| {
            a.sts(MemSize::B128, R_STS_OFF, cur_x, (r as i32) * 2048, Ctrl::stall(sts_st).with_wait(1 << cur_sb).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Preload first SMEM chunk (c=0, row=0) -> R_X0 (SB2)
    a.lds(MemSize::B128, R_X0, R_LDS_OFF, 0, Ctrl::stall(1).with_wr(2));

    let total_steps = 4 * (g as usize);
    for c in 0u8..4u8 {
        if c == 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        emit_unpack_mxfp4_u32_to_4xf16x2(
            &mut a,
            R_W0 + c,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_EM,
            R_C_SG,
            R_C_2_13,
        );
        // Hoist 4x PRMT ONCE onto W -> [(n1,n0),(n3,n2),(n5,n4),(n7,n6)] matching X directly (0 PRMTs per row!)
        a.prmt(R_T0, R_WF0, Src::Imm(0x5410), R_WF0 + 1, Ctrl::stall(1).reuse_a().reuse_c());
        a.prmt(R_T1, R_WF0 + 2, Src::Imm(0x5410), R_WF0 + 3, Ctrl::stall(1).reuse_a().reuse_c());
        a.prmt(R_T2, R_WF0, Src::Imm(0x7632), R_WF0 + 1, Ctrl::stall(1));
        a.prmt(R_T3, R_WF0 + 2, Src::Imm(0x7632), R_WF0 + 3, Ctrl::stall(4));
        a.mov(R_WF0, Src::Reg(R_T0), Ctrl::stall(1));
        a.mov(R_WF0 + 1, Src::Reg(R_T1), Ctrl::stall(1));
        a.mov(R_WF0 + 2, Src::Reg(R_T2), Ctrl::stall(1));
        a.mov(R_WF0 + 3, Src::Reg(R_T3), Ctrl::stall(4));

        for row_m in 0..g {
            let step_idx = (c as usize) * (g as usize) + (row_m as usize);
            let (cur_x, cur_sb, nxt_x, nxt_sb) = if step_idx % 2 == 0 {
                (R_X0, 2u8, R_X1, 3u8)
            } else {
                (R_X1, 3u8, R_X0, 2u8)
            };
            if step_idx + 1 < total_steps {
                let next_row = ((step_idx + 1) % (g as usize)) as i32;
                let next_c = ((step_idx + 1) / (g as usize)) as i32;
                a.lds(MemSize::B128, nxt_x, R_LDS_OFF, next_row * 2048 + next_c * 512, Ctrl::stall(1).with_wr(nxt_sb));
            }

            let hacc = r_hacc + row_m;
            a.hmul2(R_T0, R_WF0, cur_x, Ctrl::stall(1).with_wait(1 << cur_sb));
            a.hmul2(R_T1, R_WF0 + 1, cur_x + 1, Ctrl::stall(5));
            a.hfma2(R_T0, R_WF0 + 2, cur_x + 2, R_T0, Ctrl::stall(1));
            a.hfma2(R_T1, R_WF0 + 3, cur_x + 3, R_T1, Ctrl::stall(6));
            if c == 0 {
                a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
            } else {
                a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
            }
        }
    }

    a.iadd3(R_T0, R_S_U8, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));
    a.shf_l(R_SCALE_F32, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        for row_m in 0..g {
            let hacc = r_hacc + row_m;
            a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1).reuse_a());
            a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
            a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
            a.ffma(r_acc + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(r_acc + row_m), Ctrl::stall(1));
        }
    });

    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_WPTR, 512, 1);
    emit_add_u64_imm(&mut a, R_SPTR, 32, 1);
    for r in 0..g {
        emit_add_u64_imm(&mut a, r_xptr + r * 2, 2048, 1);
    }
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    // Warp reduce across 32 lanes
    for row_m in 0..g {
        let acc = r_acc + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Epilogue (lane 0): Y_tmp[dst_slot[row_m], row] = rw[row_m] * acc[row_m]
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_KBLKS, Src::Cbuf(0, P_D_N), Ctrl::stall(1)); // N
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6)); // sizeof(f32)
    for row_m in 0..g {
        a.ldg_e(MemSize::B32, R_T0, R_DESC_PTR, 28 + (row_m as i32) * 4, Ctrl::stall(1).with_wr(0)); // dst_slot
        a.ldg_e(MemSize::B32, R_T1, R_DESC_PTR, 52 + (row_m as i32) * 4, Ctrl::stall(5).with_wr(1)); // rw
        a.fmul(r_acc + row_m, r_acc + row_m, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 1));
        let w_addr = (1u8 << 0) | if row_m > 0 { 1u8 << 2 } else { 0 };
        a.imad(R_T2, R_T0, Src::Reg(R_KBLKS), Src::Reg(R_ROW), false, Ctrl::stall(6).with_wait(w_addr));
        a.imad_wide(R_WPTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_D_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B32, R_WPTR, r_acc + row_m, 0, Ctrl::stall(5).with_rd(2));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_mxfp4_moe_down_ind_g{g_cnt}_sm70"),
        code: a.finish(),
        regs: n_regs,
        barriers: 1,
        smem_bytes: g_cnt * 2048,
        block_x: 128,
    }
}

/// Pure-Rust Volta `sm_70` `64×64×32` `HMMA.884` Tensor Core GEMM for Native `MXFP4 (E2M1 + ue8m0)` Prefill!
///
/// Computes `Y_f32[M, N] = alpha * (X_f16[M, K] @ dequant(W_mxfp4[N, K/2], S_e8m0[N, K/32])^T) + beta * Y_f32[M, N]`.
/// - `block = 128` (`4` warps, `2×2` warp grid of `32×32` warp tiles), `grid = (N/64, M/64, 1)`
/// - `M % 64 == 0`, `N % 64 == 0`, `K % 32 == 0`
/// - `smem = 16,896 B` (`A`: 2×4 KiB XOR-swizzled, `B`: 2×4 KiB XOR-swizzled, `S`: 2×256 B FP32 scales)
/// - Exact IEEE FP32 per-K32 block scaling (`C_acc += C_tmp * scale_b[col]`), ZERO weight repacking!
pub fn emit_mxfp4_hmma_64x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Register map (`R0..R125` + 2 HW PC regs = `128` regs -> 2 CTAs/SM!)
    // C_acc: R0..R31 (2x2 16x16 quads, 8 regs each: ni*16 + mi*8 + step*2)
    // C_tmp: R32..R63 (same layout, zeroed per K=32 block, scaled by S_col into C_acc!)
    const R_A_FRAG: u8 = 64; // R64..R67 (mi=0: R64..65, mi=1: R66..67)
    const R_B_FRAG: u8 = 68; // R68..R71 (ni=0: R68..69, ni=1: R70..71)
    const R_SCOL: u8 = 72; // R72..R79 (8 FP32 column scales for ni=0,1 x 4 cols)
    const R_LDG_A0: u8 = 80; // R80..R83 (LDG.E.128, 4-aligned!)
    const R_LDG_A1: u8 = 84; // R84..R87 (LDG.E.128, 4-aligned!)
    const R_LDG_B0: u8 = 88; // R88..R89 (LDG.E.64 = 16 MXFP4 weights!)
    const R_S_U8: u8 = 90;
    const R_WF0: u8 = 92; // R92..R95 (4-aligned for STS.128!)
    const R_WF1: u8 = 96; // R96..R99 (4-aligned for STS.128!)
    const R_GA0: u8 = 100; // R100..R101
    const R_GA1: u8 = 102; // R102..R103
    const R_GB: u8 = 104; // R104..R105
    const R_GS: u8 = 106; // R106..R107
    const R_STS_A0: u8 = 108;
    const R_STS_A1: u8 = 109;
    const R_STS_B0: u8 = 110;
    const R_STS_B1: u8 = 111;
    const R_STS_S: u8 = 112;
    const R_LDS_A: u8 = 113;
    const R_LDS_B: u8 = 114;
    const R_LDS_S: u8 = 115;
    const R_KTILES: u8 = 116;
    const R_C_EM: u8 = 117;
    const R_C_SG: u8 = 118;
    const R_C_2_13: u8 = 119;
    const R_T0: u8 = 120;
    const R_T1: u8 = 121;
    const R_T2: u8 = 122;
    const R_T3: u8 = 123;
    const R_T4: u8 = 124;
    const R_T5: u8 = 125;

    const STAGE_A: u32 = 4096; // 64 * 32 * 2B
    const BASE_B: u32 = 8192; // 2 * 4096
    const STAGE_B: u32 = 4096;
    const BASE_S: u32 = 16384; // 2 * 8192
    const STAGE_S: u32 = 256; // 64 * 4B

    #[inline]
    const fn c_acc(mi: u8, ni: u8, step: u8) -> u8 {
        ni * 16 + mi * 8 + step * 2
    }
    #[inline]
    const fn c_tmp(mi: u8, ni: u8, step: u8) -> u8 {
        32 + ni * 16 + mi * 8 + step * 2
    }

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/64)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // by (M/64)

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // Wait for S2R
    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1)); // K / 32

    // --- Global A[M, K] FP16 load pointers (4 threads/row, 2 passes of 32 rows = 64 rows) ---
    // a_row = tid >> 2 (0..31), a_col_f16 = (tid & 3) * 8 (0, 8, 16, 24)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row (0..31)
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6)); // a_col_f16
    a.lea(R_S_U8, R_T2, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // by*64 + a_row
    a.imad(R_S_U8, R_S_U8, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_S_U8, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    // GA1 = GA0 + 32 * K * 2 = GA0 + K * 64
    a.shf_l(R_S_U8, R_T3, Src::Imm(6), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_S_U8, 1);

    // STS_A0 / STS_A1 swizzled byte offsets in stage 0
    emit_swiz(&mut a, R_S_U8, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6)); // a_col_bytes = (tid&3)*16
    a.lop3(R_S_U8, R_T5, Src::Reg(R_S_U8), RZ, 0x3C, Ctrl::stall(6)); // col ^ swiz
    a.lea(R_STS_A0, R_T4, Src::Reg(R_S_U8), 6, None, Ctrl::stall(6)); // a_row*64 + swiz_col (6 cyc before R_STS_A1!)
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(32 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B[N, K/2] MXFP4 & S[N, K/32] load pointers (2 threads/row, 64 rows in 1 pass!) ---
    // b_row = tid >> 1 (0..63), b_half = tid & 1 (0 or 1 -> 0 or 8 bytes in W, 0 or 32 bytes in B_smem)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row (0..63)
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half (0..1)
    a.isetp(4, IntCmp::Eq, false, R_T5, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P4: scale loader!

    a.lea(R_S_U8, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // bx*64 + b_row
    a.shf_r_u32(R_STS_B0, RZ, Src::Imm(1), R_T3, Ctrl::stall(6)); // K/2
    a.imad_wide(R_GB, R_S_U8, Src::Reg(R_STS_B0), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_B1, R_T5, Src::Imm(3), RZ, Ctrl::stall(6)); // b_half * 8 bytes
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B1, 1);

    // S pointer: S_base + (bx*64 + b_row) * (K/32)
    a.imad_wide(R_GS, R_S_U8, Src::Reg(R_KTILES), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));

    // STS_B0 (first 16B of b_half), STS_B1 (second 16B of b_half), STS_S (b_row * 4)
    emit_swiz(&mut a, R_S_U8, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_S_U8), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T5, R_T5, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T5, Src::Reg(R_S_U8), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T4, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- LDS base addresses for 2x2 warp grid (32x32 per warp, exact HMMA.884 RowCol layout!) ---
    // lane = tid & 31, wid = tid >> 5 (0..3), wm = wid >> 1 (0..1), wn = wid & 1 (0..1)
    // A row for HMMA.884 RowCol: (lane & 3) + ((lane & 16) >> 2) + ((lane & 4) << 1) + wm * 32
    // Wait: let's match gemm_sm70.rs exact A/B NT LDS lane mapping!
    // In Volta HMMA.884 RowCol:
    //   A row within 16x16 quad = (lane & 3) | (lane & 4)*2? No, check gemm_sm70.rs:
    //   A_row = (lane & 3) + ((lane & 16) >> 2) + ((lane & 4) << 1) -> wait: bits: (lane&3) in 0..3, (lane&16)>>2 in {0,4}, (lane&4)<<1 in {0,8} -> 0..15!
    //   Wait: in gemm_sm70.rs RowCol: A is loaded by quadpair (lane&4 -> row+8, lane&16 -> row+4, lane&3 -> row 0..3)!
    //   B_row within 16x16 quad = (lane & 3) + ((lane & 16) >> 2) + ((lane & 8)) -> {0..3} + {0,4} + {0,8} = 0..15!
    //   And k4_chunk (8 FP16 = 16B) = 0, 16, 32, 48 bytes XOR swiz(row)!
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T5, Ctrl::stall(1)); // wm
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // wn

    // A_lds_row = (lane & 3) | ((lane & 16) >> 2) | ((lane & 4) << 1) + wm * 32
    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_S_U8, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_S_U8, RZ, Src::Imm(2), R_S_U8, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_S_U8), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T1, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // + wm * 32
    emit_swiz(&mut a, R_S_U8, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_S_U8), 6, None, Ctrl::stall(6)); // row*64 + swiz(row)

    // B_lds_row = (lane & 3) | ((lane & 16) >> 2) | (lane & 8) + wn * 32
    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_S_U8, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_S_U8, RZ, Src::Imm(2), R_S_U8, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_S_U8), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // + wn * 32
    emit_swiz(&mut a, R_S_U8, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_S_U8), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // S_lds_base = BASE_S + (wn * 32 + (lane & 10)) * 4
    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // wn*32 + (lane&10)
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Helper closure: unpack R_LDG_B0..1 (16 MXFP4) into R_WF0..3 & R_WF1..3 in contiguous FP16 order and STS ---
    let emit_unpack_and_sts_b = |a: &mut Sm70Asm| {
        for half in 0u8..2u8 {
            let w_reg = R_LDG_B0 + half;
            let dst4 = if half == 0 { R_WF0 } else { R_WF1 };
            // First unpack into R_T0..R_T3 as [(n4,n0),(n5,n1),(n6,n2),(n7,n3)] * 2^-14 (0 HMUL2!)
            emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
                a,
                w_reg,
                [R_T0, R_T1, R_T2, R_T3],
                [dst4, dst4 + 1, dst4 + 2, dst4 + 3],
                R_C_EM,
                R_C_SG,
            );
            // Permute to contiguous FP16x2: [n1:n0], [n3:n2], [n5:n4], [n7:n6]
            a.prmt(dst4, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
            a.prmt(dst4 + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
            a.prmt(dst4 + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
            a.prmt(dst4 + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
        }
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(5).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue: Load first K=32 tile into stage 0 ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    // Wait on each LDG's wr_bar BEFORE advancing its address register (Volta LSU WAR safety!)
    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1); // 32 FP16 = 64 bytes
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GB, 16, 1); // 32 MXFP4 = 16 bytes
    emit_unpack_and_sts_b(&mut a);
    a.guarded(Pred::p(4), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1); // 1 ue8m0 scale byte
    });

    // Flip STS stage to stage 1
    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K-tile loop (`K / 32` iterations) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Prefetch next K=32 tile from global memory while computing current tile!
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    // Compute P5 = P0 & P4 cleanly for scale prefetch!
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    // Load 8 column FP32 scales for current stage (`4 x LDS.U.64`, 8-byte aligned!)
    a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(3));
    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(3));
    a.lds(MemSize::B64, R_SCOL + 4, R_LDS_S, 64, Ctrl::stall(1).with_wr(3));
    a.lds(MemSize::B64, R_SCOL + 6, R_LDS_S, 80, Ctrl::stall(1).with_wr(3));

    // Zero C_tmp[32..63] (`16 x CS2R.64`)
    for r in (32u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // 4 K8 sub-blocks (= 32 K elements = 8 K4 HMMA.884 steps!)
    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev_hmma = if k8 > 0 { 1 << 4 } else { 0 };
        let (base_a, base_b) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
            (R_T4, R_T5)
        };
        a.lds(MemSize::B128, R_A_FRAG, base_a, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev_hmma));
        a.lds(MemSize::B128, R_B_FRAG, base_b, 0, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_WF0, base_a, 16 * 64, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_WF1, base_b, 16 * 64, Ctrl::stall(5).with_wr(5));

        for k4 in 0u8..2u8 {
            let a0 = R_A_FRAG + k4 * 2;
            let a1 = R_WF0 + k4 * 2;
            let b0 = R_B_FRAG + k4 * 2;
            let b1 = R_WF1 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
            for ni in 0u8..2u8 {
                let br = if ni == 0 { b0 } else { b1 };
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let d = c_tmp(mi, ni, step);
                        let is_last = k4 == 1 && ni == 1 && mi == 1 && step == 3;
                        let reuse_a = step < 3;
                        let reuse_b = !(mi == 1 && step == 3);
                        let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                        let mut c = Ctrl::stall(if is_last { 5 } else { 1 }).with_reuse(reuse);
                        if ni == 0 && mi == 0 && step == 0 && wait_first != 0 {
                            c = c.with_wait(wait_first);
                        }
                        if is_last {
                            c = c.with_wr(4); // SB4 tracks HMMA completion before next LDS / FFMA!
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                    }
                }
            }
        }
    }

    // Accumulate C_acc += C_tmp * scale_b[col] (wait on SB3=S_col AND SB4=HMMA!)
    for ni in 0u8..2u8 {
        let sb = R_SCOL + ni * 4;
        for mi in 0u8..2u8 {
            let w0 = if ni == 0 && mi == 0 { (1 << 3) | (1 << 4) } else { 0 };
            for step in 0u8..4u8 {
                let ca = c_acc(mi, ni, step);
                let ct = c_tmp(mi, ni, step);
                let sc0 = if step < 2 { sb } else { sb + 2 };
                let sc1 = sc0 + 1;
                a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(if step == 0 { w0 } else { 0 }));
                a.ffma(ca + 1, ct + 1, Src::Reg(sc1), Src::Reg(ca + 1), Ctrl::stall(1));
            }
        }
    }

    // Store prefetched next K=32 tile into opposite SMEM stage (wait on each LDG wr_bar before advancing ptrs!)
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GA0, 64, 1);
        emit_add_u64_imm(a, R_GA1, 64, 1);
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        emit_add_u64_imm(a, R_GB, 16, 1);
        emit_unpack_and_sts_b(a);
    });
    a.guarded(Pred::p(5), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1);
    });

    // Swap SMEM stages & barrier
    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: Write 32x32 warp tile (exact HMMA.884 output mapping from gemm_sm70.rs!) ---
    const E_TID: u8 = 64;
    const E_BX: u8 = 65;
    const E_BY: u8 = 66;
    const E_LANE: u8 = 67;
    const E_WM: u8 = 68;
    const E_WN: u8 = 69;
    const E_ROW0: u8 = 70;
    const E_COL0: u8 = 71;
    const E_PTR: u8 = 72; // 72..73
    const E_PTR2: u8 = 74; // 74..75
    const E_2N: u8 = 76;
    const E_16N: u8 = 77;
    const E_C0: u8 = 78; // 78..79
    const E_C1: u8 = 80; // 80..81
    const E_C2: u8 = 82; // 82..83
    const E_C3: u8 = 84; // 84..85
    const E_ALPHA: u8 = 86;
    const E_BETA: u8 = 87;
    const E_T1: u8 = 88;
    const E_T2: u8 = 89;
    const E_T3: u8 = 90;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    // row0 = ((lane&4)<<1) | ((lane&16)>>2) | (lane&1) + wm*32 + by*64
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 6, None, Ctrl::stall(6));

    // col0 = (lane&10) + wn*32 + bx*64
    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1)); // wait for mi=0 STGs to finish reading E_PTR/E_PTR2!
            emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_16N, 2);
        }
        emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2N, 2);
        for ni in 0u8..2u8 {
            let col_off = (ni as i32) * 64;
            let r0 = c_acc(mi, ni, 0);
            let r1 = c_acc(mi, ni, 1);
            let r2 = c_acc(mi, ni, 2);
            let r3 = c_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(5).with_wr(0));
            });

            for (idx, &r) in [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1].iter().enumerate() {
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

            let stg_c = if mi == 0 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let stg_last = if mi == 0 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_hmma_64x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 16_896,
        block_x: 128,
    }
}

/// High-throughput Volta `sm_70` `128×64×32` `HMMA.884` Tensor Core GEMM for Native `MXFP4` Prefill!
///
/// - `block = 256` (`8` warps: `4×2` warp grid of `32×32` tiles), `grid = (N/64, M/128, 1)`
/// - `M % 128 == 0`, `N % 64 == 0`, `K % 32 == 0`, `smem = 25,088 B`, `regs = 128` (`2` CTAs/SM = `16` warps/SM)
/// - `2×` less `MXFP4` dequant work per thread (1 `u32` = 8 nibbles/thread), `2×` higher weight reuse,
///   and **double-buffered `k8` `LDS` fragments** hiding SMEM latency behind back-to-back `HMMA.884`!
pub fn emit_mxfp4_hmma_128x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Register map (`R0..R125` + 2 PC = 128 regs -> 2 CTAs/SM = 16 warps/SM!)
    // C_acc: R0..R31, C_tmp: R32..R63
    // Double-buffered HMMA fragments (`buf 0` = R64..R79, `buf 1` = R80..R95 — all 4-aligned for LDS.128!)
    //   buf p: A0 = base+0..3, B0 = base+4..7, A1 = base+8..11, B1 = base+12..15
    const R_BUF0: u8 = 64; // R64..R79
    const R_BUF1: u8 = 80; // R80..R95
    // Prefetch / scratch (reuses R_BUF1 during prologue/epilogue & STS phase? No: keep LDG_A0/A1 separate so prefetch overlaps HMMA!)
    // Wait: during HMMA, R_BUF0 & R_BUF1 are live (32 regs), R_SCOL (8 regs) is live ONLY after k8==3 (we can load R_SCOL into R_BUF1 after k8==3!!),
    // leaving R96..R125 (30 regs!) for LDG_A0 (4), LDG_A1 (4), LDG_B0 (1), S_U8 (1), GA0/GA1/GB/GS (8), STS/LDS (7), consts/temps (5)!
    const R_LDG_A0: u8 = 96; // R96..R99 (4-aligned!)
    const R_LDG_A1: u8 = 100; // R100..R103 (4-aligned!)
    const R_GA0: u8 = 104; // R104..R105
    const R_GA1: u8 = 106; // R106..R107
    const R_GB: u8 = 108; // R108..R109
    const R_GS: u8 = 110; // R110..R111
    const R_LDG_B0: u8 = 112; // 1 u32 = 8 MXFP4 weights!
    const R_S_U8: u8 = 113;
    const R_STS_A0: u8 = 114;
    const R_STS_A1: u8 = 115;
    const R_STS_B: u8 = 116; // ONLY 1 STS.128 per thread!
    const R_STS_S: u8 = 117;
    const R_LDS_A: u8 = 118;
    const R_LDS_B: u8 = 119;
    const R_LDS_S: u8 = 120;
    const R_KTILES: u8 = 121;
    const R_C_EM: u8 = 122;
    const R_C_SG: u8 = 123;
    const R_C_2_13: u8 = 124;
    const R_T5: u8 = 125;

    // R_BUF0/R_BUF1 (`R64..R95`) are completely FREE during unpack/STS and scale-accumulate!
    const R_WF0: u8 = 64; // R64..R67 (4-aligned for STS.128!)
    const R_SCOL: u8 = 64; // R64..R71 (8 FP32 scales loaded after k8==3 HMMA finishes!)
    const R_T0: u8 = 72;
    const R_T1: u8 = 73;
    const R_T2: u8 = 74;
    const R_T3: u8 = 75;
    const R_T4: u8 = 76;

    const STAGE_A: u32 = 8192; // 128 * 32 * 2B
    const BASE_B: u32 = 16384; // 2 * 8192
    const STAGE_B: u32 = 4096; // 64 * 32 * 2B
    const BASE_S: u32 = 24576; // 16384 + 8192
    const STAGE_S: u32 = 256; // 64 * 4B

    #[inline]
    const fn c_acc(mi: u8, ni: u8, step: u8) -> u8 {
        ni * 16 + mi * 8 + step * 2
    }
    #[inline]
    const fn c_tmp(mi: u8, ni: u8, step: u8) -> u8 {
        32 + ni * 16 + mi * 8 + step * 2
    }

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/64)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // by (M/128)

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_C_2_13, Src::Imm(0x7000_7000), Ctrl::stall(1));
    for r in (0u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1)); // K / 32

    // --- Global A[M, K] FP16 pointers (4 threads/row, 64 rows per pass x 2 passes = 128 rows!) ---
    // a_row = tid >> 2 (0..63), a_col_f16 = (tid & 3) * 8
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row (0..63)
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6)); // a_col_f16
    a.lea(R_S_U8, R_T2, Src::Reg(R_T4), 7, None, Ctrl::stall(6)); // by*128 + a_row
    a.imad(R_S_U8, R_S_U8, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_S_U8, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    // GA1 = GA0 + 64 * K * 2 = GA0 + K * 128
    a.shf_l(R_S_U8, R_T3, Src::Imm(7), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_S_U8, 1);

    emit_swiz(&mut a, R_S_U8, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6)); // a_col_bytes = (tid&3)*16
    a.lop3(R_S_U8, R_T5, Src::Reg(R_S_U8), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_S_U8), 6, None, Ctrl::stall(6)); // a_row*64 + swiz_col
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(64 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B[N, K/2] MXFP4 & S[N, K/32] pointers (4 threads/row -> 1 u32 = 8 MXFP4/thread!) ---
    // b_row = tid >> 2 (0..63), b_qtr = tid & 3 (0..3 -> 0,4,8,12 bytes in W, 0,16,32,48 bytes in SMEM)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // b_qtr 0..3
    a.isetp(4, IntCmp::Eq, false, R_T5, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P4: scale loader!

    a.lea(R_S_U8, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6)); // bx*64 + b_row
    a.shf_r_u32(R_STS_B, RZ, Src::Imm(1), R_T3, Ctrl::stall(6)); // K/2
    a.imad_wide(R_GB, R_S_U8, Src::Reg(R_STS_B), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_S, R_T5, Src::Imm(2), RZ, Ctrl::stall(6)); // b_qtr * 4 bytes
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_S, 1);

    a.imad_wide(R_GS, R_S_U8, Src::Reg(R_KTILES), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));

    // STS_B (single STS.128 per thread!) & STS_S
    emit_swiz(&mut a, R_S_U8, R_T4, R_STS_B);
    a.shf_l(R_T5, R_T5, Src::Imm(4), RZ, Ctrl::stall(6)); // b_qtr * 16 bytes in SMEM
    a.lop3(R_STS_B, R_T5, Src::Reg(R_S_U8), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B, R_T4, Src::Reg(R_STS_B), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- LDS bases for 4x2 warp grid (wm = wid >> 1 in 0..3, wn = wid & 1 in 0..1) ---
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid (0..7)
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T5, Ctrl::stall(1)); // wm (0..3)
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // wn (0..1)

    // A_lds_row = (lane&3) | ((lane&16)>>2) | ((lane&4)<<1) + wm * 32
    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_S_U8, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_S_U8, RZ, Src::Imm(2), R_S_U8, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_S_U8), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T1, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // + wm * 32
    emit_swiz(&mut a, R_S_U8, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_S_U8), 6, None, Ctrl::stall(6));

    // B_lds_row = (lane&3) | ((lane&16)>>2) | (lane&8) + wn * 32
    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_S_U8, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_S_U8, RZ, Src::Imm(2), R_S_U8, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_S_U8), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // + wn * 32
    emit_swiz(&mut a, R_S_U8, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_S_U8), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // S_lds_base = BASE_S + (wn * 32 + (lane & 10)) * 4
    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Helper: unpack ONLY 1 u32 (8 MXFP4 nibbles!) into R_WF0..3 (* 2^-14, 0 HMUL2!) and 1x STS.128!
    let emit_unpack_1_and_sts_b = |a: &mut Sm70Asm| {
        emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
            a,
            R_LDG_B0,
            [R_T0, R_T1, R_T2, R_T3],
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            R_C_EM,
            R_C_SG,
        );
        a.prmt(R_WF0, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
        a.prmt(R_WF0 + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
        a.prmt(R_WF0 + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
        a.prmt(R_WF0 + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
        a.sts(MemSize::B128, R_STS_B, R_WF0, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue: Load first K=32 tile into stage 0 ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    // Wait on each LDG's wr_bar BEFORE advancing its address register (Volta LSU WAR safety!)
    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GB, 16, 1);
    emit_unpack_1_and_sts_b(&mut a);

    a.guarded(Pred::p(4), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1);
    });

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K-tile loop with DOUBLE-BUFFERED k8 LDS fragments! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Prefetch next K=32 global tile
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    // Issue k8 = 0 LDS into R_BUF0 (SB5) while zeroing C_tmp[32..63]!
    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_A, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 12, R_LDS_B, 16 * 64, Ctrl::stall(1).with_wr(5));
    for r in (32u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // 4 K8 sub-blocks with ping-pong LDS interleaved INSIDE 32-HMMA bursts (ZERO cur_sb/SB4 upfront stall!)
    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;
        let xor_nxt = ((k8 + 1) as u32) * 16;

        for k4 in 0u8..2u8 {
            let a0 = cur_buf + k4 * 2;
            let b0 = cur_buf + 4 + k4 * 2;
            let a1 = cur_buf + 8 + k4 * 2;
            let b1 = cur_buf + 12 + k4 * 2;
            for ni in 0u8..2u8 {
                let br = if ni == 0 { b0 } else { b1 };
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let slot = k4 * 16 + ni * 8 + mi * 4 + step;
                        let d = c_tmp(mi, ni, step);
                        let is_last = slot == 31;
                        let reuse_a = step < 3;
                        let reuse_b = !(mi == 1 && step == 3);
                        let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                        let mut c = Ctrl::stall(1).with_reuse(reuse);
                        if slot == 0 {
                            c = c.with_wait(1 << cur_sb);
                        }
                        if is_last {
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                        if do_nxt {
                            match slot {
                                4 => {
                                    let w = if k8 >= 1 { 1 << 4 } else { 0 };
                                    a.lop3(nxt_buf, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(w));
                                }
                                5 => a.lop3(R_T5, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1)),
                                10 => a.lds(MemSize::B128, nxt_buf + 8, nxt_buf, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                12 => a.lds(MemSize::B128, nxt_buf + 4, R_T5, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                14 => a.lds(MemSize::B128, nxt_buf + 12, R_T5, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                16 => a.lds(MemSize::B128, nxt_buf, nxt_buf, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                _ => {}
                            }
                        } else {
                            // k8 == 3: hoist R_SCOL (R64..R71) into dead R_BUF0 once k8==2 SB4 finishes!
                            match slot {
                                8 => a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(5).with_wait(1 << 4)),
                                12 => a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(5)),
                                16 => a.lds(MemSize::B64, R_SCOL + 4, R_LDS_S, 64, Ctrl::stall(1).with_wr(5)),
                                20 => a.lds(MemSize::B64, R_SCOL + 6, R_LDS_S, 80, Ctrl::stall(1).with_wr(5)),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    for ni in 0u8..2u8 {
        let sb = R_SCOL + ni * 4;
        for mi in 0u8..2u8 {
            let w0 = if ni == 0 && mi == 0 { (1 << 5) | (1 << 4) } else { 0 };
            for step in 0u8..4u8 {
                let ca = c_acc(mi, ni, step);
                let ct = c_tmp(mi, ni, step);
                let sc0 = if step < 2 { sb } else { sb + 2 };
                let sc1 = sc0 + 1;
                a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(if step == 0 { w0 } else { 0 }));
                a.ffma(ca + 1, ct + 1, Src::Reg(sc1), Src::Reg(ca + 1), Ctrl::stall(1));
            }
        }
    }

    // Store prefetched next K=32 tile into opposite SMEM stage (wait on wr_bar before advancing ptrs!)
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GA0, 64, 1);
        emit_add_u64_imm(a, R_GA1, 64, 1);

        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        emit_add_u64_imm(a, R_GB, 16, 1);
        emit_unpack_1_and_sts_b(a);
    });
    a.guarded(Pred::p(5), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1);
    });

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: 4x2 warp grid (`by * 128 + wm * 32`, `bx * 64 + wn * 32`) ---
    const E_TID: u8 = 64;
    const E_BX: u8 = 65;
    const E_BY: u8 = 66;
    const E_LANE: u8 = 67;
    const E_WM: u8 = 68;
    const E_WN: u8 = 69;
    const E_ROW0: u8 = 70;
    const E_COL0: u8 = 71;
    const E_PTR: u8 = 72;
    const E_PTR2: u8 = 74;
    const E_2N: u8 = 76;
    const E_16N: u8 = 77;
    const E_C0: u8 = 78;
    const E_C1: u8 = 80;
    const E_C2: u8 = 82;
    const E_C3: u8 = 84;
    const E_ALPHA: u8 = 86;
    const E_BETA: u8 = 87;
    const E_T1: u8 = 88;
    const E_T2: u8 = 89;
    const E_T3: u8 = 90;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1)); // 0..3
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // 0..1

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6)); // + wm * 32
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6)); // + by * 128

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 5, None, Ctrl::stall(6)); // + wn * 32
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6)); // + bx * 64

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_16N, 2);
        }
        emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2N, 2);
        for ni in 0u8..2u8 {
            let col_off = (ni as i32) * 64;
            let r0 = c_acc(mi, ni, 0);
            let r1 = c_acc(mi, ni, 1);
            let r2 = c_acc(mi, ni, 2);
            let r3 = c_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(5).with_wr(0));
            });

            for (idx, &r) in [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1].iter().enumerate() {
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

            let stg_c = if mi == 0 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let stg_last = if mi == 0 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_hmma_128x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 25_088,
        block_x: 256,
    }
}

/// Peak-throughput Volta `sm_70` `128×128×32` `HMMA.884` Tensor Core GEMM for Native `MXFP4` (`W1/W3 N=2304`, `W2 N=5120`)!
///
/// - `block = 256` (`8` warps: `4×2` warp grid of `32×64` tiles), `grid = (N/128, M/128, 1)`
/// - `M % 128 == 0`, `N % 128 == 0`, `K % 32 == 0`, `smem = 33,792 B`, `regs = 255` (`1` CTA/SM = `8` warps/SM)
/// - `256` `HMMA.884` per K=32 tile (`2×` arithmetic intensity vs `128×64`, `1× LDG.E.64` = 16 nibbles/thread!)
/// - Pre-XORed `R_LDS_A[0..4]` / `R_LDS_B[0..4]` -> ZERO `LOP3`s in the 256-HMMA main loop,
///   interleaved `LDS` + `LDG` + hoisted `R_SCOL[0..16]` scale loads inside 64-HMMA bursts!
pub fn emit_mxfp4_hmma_128x128x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // C_acc: R0..R63, C_tmp: R64..R127
    // Double-buffered HMMA fragments (`24` regs/buf, 4-aligned):
    //   buf + 0..3 = A0, +4..7 = A1, +8..11 = B0, +12..15 = B1, +16..19 = B2, +20..23 = B3
    const R_BUF0: u8 = 128; // R128..R151 (also holds hoisted R_SCOL[0..16] during k8==3!)
    const R_SCOL: u8 = 128; // R128..R143 (16 FP32 scales = 4 per ni for ni=0..4)
    const R_BUF1: u8 = 152; // R152..R175
    const R_LDG_A0: u8 = 176; // R176..R179
    const R_LDG_A1: u8 = 180; // R180..R183
    const R_LDG_B: u8 = 184; // R184..R185 (LDG.E.64 = 8 bytes = 16 MXFP4 nibbles!)
    const R_S_U8: u8 = 186;
    const R_GA0: u8 = 188; // R188..R189
    const R_GA1: u8 = 190; // R190..R191
    const R_GB: u8 = 192; // R192..R193
    const R_GS: u8 = 194; // R194..R195
    const R_STS_A0: u8 = 196;
    const R_STS_A1: u8 = 197;
    const R_STS_B0: u8 = 198;
    const R_STS_B1: u8 = 199;
    const R_STS_S: u8 = 200;
    const R_LDS_S: u8 = 201;
    const R_LDS_A: u8 = 202; // R202..R205 (k8 = 0..3 pre-XORed!)
    const R_LDS_B: u8 = 206; // R206..R209 (k8 = 0..3 pre-XORed!)
    const R_KTILES: u8 = 210;
    const R_C_EM: u8 = 211;
    const R_C_SG: u8 = 212;
    const R_WF0: u8 = 216; // R216..R219 (4-aligned for STS.128!)
    const R_T0: u8 = 220;
    const R_T1: u8 = 221;
    const R_T2: u8 = 222;
    const R_T3: u8 = 223;
    const R_T4: u8 = 224;
    const R_T5: u8 = 225;
    const R_TMP: u8 = 226;

    const STAGE_A: u32 = 8192; // 128 * 32 * 2B
    const BASE_B: u32 = 16384; // 2 * 8192
    const STAGE_B: u32 = 8192; // 128 * 32 * 2B
    const BASE_S: u32 = 32768; // 16384 + 16384
    const STAGE_S: u32 = 512; // 128 * 4B

    #[inline]
    const fn c_acc(mi: u8, ni: u8, step: u8) -> u8 {
        ni * 16 + mi * 8 + step * 2
    }
    #[inline]
    const fn c_tmp(mi: u8, ni: u8, step: u8) -> u8 {
        64 + ni * 16 + mi * 8 + step * 2
    }

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/128)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // by (M/128)

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1)); // K / 32

    // Global A[M, K] FP16 pointers (4 threads/row, 2 passes of 64 rows = 128 rows)
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row 0..63
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 7, None, Ctrl::stall(6)); // by*128 + a_row
    a.imad(R_TMP, R_TMP, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_TMP, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(6));
    a.shf_l(R_TMP, R_T3, Src::Imm(7), RZ, Ctrl::stall(6)); // 64 * K * 2
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_TMP, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(64 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global B[N, K/2] MXFP4 & S[N, K/32] pointers (2 threads/row -> LDG.E.64 = 16 nibbles/thread!)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..127
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.isetp(4, IntCmp::Eq, false, R_T5, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P4: 128 scale loaders!

    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 7, None, Ctrl::stall(6)); // bx*128 + b_row
    a.shf_r_u32(R_STS_B0, RZ, Src::Imm(1), R_T3, Ctrl::stall(6)); // K/2
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_STS_B0), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.shf_l(R_STS_S, R_T5, Src::Imm(3), RZ, Ctrl::stall(6)); // b_half * 8 bytes in W!
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_S, 1);

    a.imad_wide(R_GS, R_TMP, Src::Reg(R_KTILES), Src::Cbuf(0, P_S_LO), false, Ctrl::stall(6));

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 bytes in FP16 SMEM
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Warp indices (4x2 of 32x64 tiles) + pre-XORed LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid 0..7
    a.shf_r_u32(R_TMP, RZ, Src::Imm(1), R_T5, Ctrl::stall(1)); // wm 0..3
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // wn 0..1

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_TMP, Src::Reg(R_T3), 5, None, Ctrl::stall(6)); // wm * 32
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    for k8 in 1u8..4u8 {
        a.lop3(R_LDS_A + k8, R_LDS_A, Src::Imm((k8 as u32) * 16), RZ, 0x3C, Ctrl::stall(1));
    }

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 6, None, Ctrl::stall(6)); // wn * 64
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    for k8 in 1u8..4u8 {
        a.lop3(R_LDS_B + k8, R_LDS_B, Src::Imm((k8 as u32) * 16), RZ, 0x3C, Ctrl::stall(1));
    }

    // S_lds_base = BASE_S + (wn * 64 + (lane & 10)) * 4
    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 6, None, Ctrl::stall(6)); // wn * 64
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Helper: unpack 2 u32s (16 MXFP4 nibbles!) -> 2 × STS.128 into R_STS_B0, R_STS_B1!
    let emit_unpack_2_and_sts_b = |a: &mut Sm70Asm| {
        emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
            a,
            R_LDG_B,
            [R_T0, R_T1, R_T2, R_T3],
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            R_C_EM,
            R_C_SG,
        );
        a.prmt(R_WF0, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
        a.prmt(R_WF0 + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
        a.prmt(R_WF0 + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
        a.prmt(R_WF0 + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(5).with_rd(4));
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
        emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
            a,
            R_LDG_B + 1,
            [R_T0, R_T1, R_T2, R_T3],
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            R_C_EM,
            R_C_SG,
        );
        a.prmt(R_WF0, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
        a.prmt(R_WF0 + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
        a.prmt(R_WF0 + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
        a.prmt(R_WF0 + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
        a.sts(MemSize::B128, R_STS_B1, R_WF0, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GB, 16, 1);
    emit_unpack_2_and_sts_b(&mut a);

    a.guarded(Pred::p(4), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1);
    });

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop: 256 HMMAs with ZERO LOP3s & interleaved LDS/LDG/R_SCOL! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    // Issue k8 = 0 LDS into R_BUF0 (SB5) while 32 × CS2R.ZERO64 hide 100% of SMEM latency!
    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_A, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 12, R_LDS_B, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 16, R_LDS_B, 32 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 20, R_LDS_B, 48 * 64, Ctrl::stall(1).with_wr(5));
    for r in (64u8..128u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    for k8 in 0u8..4u8 {
        let cur_buf = if (k8 & 1) == 0 { R_BUF0 } else { R_BUF1 };
        let nxt_buf = if (k8 & 1) == 0 { R_BUF1 } else { R_BUF0 };
        let cur_sb = if (k8 & 1) == 0 { 5u8 } else { 3u8 };
        let nxt_sb = if (k8 & 1) == 0 { 3u8 } else { 5u8 };
        let do_nxt = k8 + 1 < 4;

        for k4 in 0u8..2u8 {
            let a0 = cur_buf + k4 * 2;
            let a1 = cur_buf + 4 + k4 * 2;
            for ni in 0u8..4u8 {
                let br = cur_buf + 8 + ni * 4 + k4 * 2;
                for mi in 0u8..2u8 {
                    let ar = if mi == 0 { a0 } else { a1 };
                    for step in 0u8..4u8 {
                        let slot = k4 * 32 + ni * 8 + mi * 4 + step;
                        let d = c_tmp(mi, ni, step);
                        let is_last = slot == 63;
                        let reuse_a = step < 3;
                        let reuse_b = !(mi == 1 && step == 3);
                        let reuse = (if reuse_a { 1 } else { 0 }) | (if reuse_b { 2 } else { 0 });
                        let mut c = Ctrl::stall(1).with_reuse(reuse);
                        if slot == 0 {
                            c = c.with_wait(1 << cur_sb);
                        }
                        if is_last {
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);

                        if k8 == 0 {
                            match slot {
                                4 => a.guarded(Pred::p(0), |a| {
                                    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
                                }),
                                10 => a.guarded(Pred::p(0), |a| {
                                    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
                                }),
                                14 => a.guarded(Pred::p(0), |a| {
                                    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
                                }),
                                18 => a.guarded(Pred::p(5), |a| {
                                    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(1).with_wr(2));
                                }),
                                _ => {}
                            }
                        }
                        if do_nxt {
                            let la = R_LDS_A + k8 + 1;
                            let lb = R_LDS_B + k8 + 1;
                            match slot {
                                8 => {
                                    let w = if k8 >= 1 { 1 << 4 } else { 0 };
                                    a.lds(MemSize::B128, nxt_buf, la, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w));
                                }
                                12 => a.lds(MemSize::B128, nxt_buf + 4, la, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                16 => a.lds(MemSize::B128, nxt_buf + 8, lb, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                20 => a.lds(MemSize::B128, nxt_buf + 12, lb, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                24 => a.lds(MemSize::B128, nxt_buf + 16, lb, 32 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                28 => a.lds(MemSize::B128, nxt_buf + 20, lb, 48 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                _ => {}
                            }
                        } else {
                            // k8 == 3: hoist all 16 FP32 scales (8 × LDS.64) into dead R_BUF0 (`SB5`)!
                            match slot {
                                8 => a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(5).with_wait(1 << 4)),
                                12 => a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(5)),
                                16 => a.lds(MemSize::B64, R_SCOL + 4, R_LDS_S, 64, Ctrl::stall(1).with_wr(5)),
                                20 => a.lds(MemSize::B64, R_SCOL + 6, R_LDS_S, 80, Ctrl::stall(1).with_wr(5)),
                                24 => a.lds(MemSize::B64, R_SCOL + 8, R_LDS_S, 128, Ctrl::stall(1).with_wr(5)),
                                28 => a.lds(MemSize::B64, R_SCOL + 10, R_LDS_S, 144, Ctrl::stall(1).with_wr(5)),
                                32 => a.lds(MemSize::B64, R_SCOL + 12, R_LDS_S, 192, Ctrl::stall(1).with_wr(5)),
                                36 => a.lds(MemSize::B64, R_SCOL + 14, R_LDS_S, 208, Ctrl::stall(1).with_wr(5)),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    // Scale accumulate (`ni=0..4`, `mi=0..2`, `step=0..4` = 64 FFMAs!)
    for ni in 0u8..4u8 {
        let sb = R_SCOL + ni * 4;
        for mi in 0u8..2u8 {
            let w0 = if ni == 0 && mi == 0 { (1 << 5) | (1 << 4) } else { 0 };
            for step in 0u8..4u8 {
                let ca = c_acc(mi, ni, step);
                let ct = c_tmp(mi, ni, step);
                let sc0 = if step < 2 { sb } else { sb + 2 };
                let sc1 = sc0 + 1;
                a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(if step == 0 { w0 } else { 0 }));
                a.ffma(ca + 1, ct + 1, Src::Reg(sc1), Src::Reg(ca + 1), Ctrl::stall(1));
            }
        }
    }

    // Store prefetched next K=32 tile into opposite SMEM stage
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
        a.iadd3(R_GA0, R_GA0, Src::Imm(64), Src::Reg(RZ), Some(1), Ctrl::stall(1));
        a.iadd3(R_GA1, R_GA1, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(6));
        a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
        a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));

        a.iadd3(R_GB, R_GB, Src::Imm(16), Src::Reg(RZ), Some(1), Ctrl::stall(6).with_wait(1 << 1));
        a.iadd3_x(R_GB + 1, R_GB + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
        emit_unpack_2_and_sts_b(a);
    });
    a.guarded(Pred::p(5), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1);
    });

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    for k8 in 0u8..4u8 {
        a.lop3(R_LDS_A + k8, R_LDS_A + k8, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    }
    for k8 in 0u8..4u8 {
        a.lop3(R_LDS_B + k8, R_LDS_B + k8, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(if k8 == 3 { 5 } else { 1 }));
    }
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: 4x2 warp grid (`by * 128 + wm * 32`, `bx * 128 + wn * 64`) ---
    const E_TID: u8 = 128;
    const E_BX: u8 = 129;
    const E_BY: u8 = 130;
    const E_LANE: u8 = 131;
    const E_WM: u8 = 132;
    const E_WN: u8 = 133;
    const E_ROW0: u8 = 134;
    const E_COL0: u8 = 135;
    const E_PTR: u8 = 136;
    const E_PTR2: u8 = 138;
    const E_2N: u8 = 140;
    const E_16N: u8 = 141;
    const E_C0: u8 = 142;
    const E_C1: u8 = 144;
    const E_C2: u8 = 146;
    const E_C3: u8 = 148;
    const E_ALPHA: u8 = 150;
    const E_BETA: u8 = 151;
    const E_T1: u8 = 152;
    const E_T2: u8 = 153;
    const E_T3: u8 = 154;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));
    a.mov(E_ALPHA, Src::Cbuf(0, P_ALPHA), Ctrl::stall(1));
    a.mov(E_BETA, Src::Cbuf(0, P_BETA), Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, P_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6)); // wm * 32
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6)); // by * 128

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 6, None, Ctrl::stall(6)); // wn * 64
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 7, None, Ctrl::stall(6)); // bx * 128

    a.imad(E_T1, E_ROW0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, P_Y_LO), false, Ctrl::stall(6));

    a.mov(E_T1, Src::Cbuf(0, P_N), Ctrl::stall(6));
    a.shf_l(E_2N, E_T1, Src::Imm(3), RZ, Ctrl::stall(1));
    a.shf_l(E_16N, E_T1, Src::Imm(6), RZ, Ctrl::stall(6));

    for mi in 0u8..2u8 {
        if mi == 1 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, E_PTR, E_PTR, E_16N, 2);
        }
        emit_add_u64_reg(&mut a, E_PTR2, E_PTR, E_2N, 2);
        for ni in 0u8..4u8 {
            let col_off = (ni as i32) * 64;
            let r0 = c_acc(mi, ni, 0);
            let r1 = c_acc(mi, ni, 1);
            let r2 = c_acc(mi, ni, 2);
            let r3 = c_acc(mi, ni, 3);

            a.guarded(Pred::p(3), |a| {
                a.ldg_e(MemSize::B64, E_C0, E_PTR, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C1, E_PTR2, col_off, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C2, E_PTR, col_off + 16, Ctrl::stall(1).with_wr(0));
                a.ldg_e(MemSize::B64, E_C3, E_PTR2, col_off + 16, Ctrl::stall(5).with_wr(0));
            });

            for (idx, &r) in [r0, r0 + 1, r1, r1 + 1, r2, r2 + 1, r3, r3 + 1].iter().enumerate() {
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

            let stg_c = if mi == 0 { Ctrl::stall(1).with_rd(1) } else { Ctrl::stall(1) };
            let stg_last = if mi == 0 { Ctrl::stall(5).with_rd(1) } else { Ctrl::stall(5) };
            a.stg_e(MemSize::B64, E_PTR, r0, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r1, col_off, stg_c);
            a.stg_e(MemSize::B64, E_PTR, r2, col_off + 16, stg_c);
            a.stg_e(MemSize::B64, E_PTR2, r3, col_off + 16, stg_last);
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_hmma_128x128x32_sm70".to_string(),
        code: a.finish(),
        regs: 255,
        barriers: 1,
        smem_bytes: 33_792,
        block_x: 256,
    }
}

/// High-throughput Volta `sm_70` Small-M (`g ∈ 1..=16`) Grouped Indirect MoE `W1+W3+SwiGLU` on `HMMA.884` Tensor Cores!
///
/// Breakthrough design for `200+ tok/s` DSpark/HashCopy decode:
/// - `BM = 16`, `BN = 32`, `BK = 64` (`block = 64` = 2 warps of `16×16` tiles, `grid = (N / 32, num_groups, 1)`).
/// - **`BK = 64` guarantees 100% 32-byte L2/HBM2 sector coalescing** on MXFP4 weights (`b_k32 ∈ {0, 1}` × `16 B = 32 B/row`)!
/// - **ZERO `F2F` XU ops**, **ZERO `HMUL2` unpack ops**, **ZERO `SHFL` reductions**, **100% latency-hidden** (`W3` prefetched behind `W1` HMMA, next `A+W1` prefetched behind `W3` HMMA)!
/// - Unified `256 B` descriptor per group `gy = ctaid.y`:
///     `[0..4]`: `slot_id (u32)`, `[4..8]`: `g_cnt (u32, 1..=16)`,
///     `[8..72]`: `tok_idx[16] (u32)`, `[72..136]`: `dst_slot[16] (u32)`, `[136..200]`: `rw[16] (f32)`.
/// - Param buffer (`c[0][0x160..0x1B0]`, 80 bytes — identical ABI to `emit_mxfp4_moe_swiglu_indirect_sm70`!):
///     `0x160`: X, `0x168`: W1, `0x170`: S1, `0x178`: W3, `0x180`: S3, `0x188`: H_out, `0x190`: desc_base,
///     `0x198`: N (u32, mult of 32), `0x19C`: K (u32, mult of 64), `0x1A0`: w_stride, `0x1A4`: s_stride,
///     `0x1A8`: limit (+10.0), `0x1AC`: neg_limit (-10.0).
pub fn emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_MX_X: u16 = 0x160;
    const P_MX_W1: u16 = 0x168;
    const P_MX_S1: u16 = 0x170;
    const P_MX_W3: u16 = 0x178;
    const P_MX_S3: u16 = 0x180;
    const P_MX_H: u16 = 0x188;
    const P_MX_DESC: u16 = 0x190;
    const P_MX_N: u16 = 0x198;
    const P_MX_K: u16 = 0x19C;
    const P_MX_WSTRIDE: u16 = 0x1A0;
    const P_MX_SSTRIDE: u16 = 0x1A4;
    const P_MX_LIMIT: u16 = 0x1A8;
    const P_MX_NLIMIT: u16 = 0x1AC;

    // Register map (R0..R77 + 2 PC = 80 regs exact -> 12 CTAs/SM = 24 warps/SM!)
    // C_g_acc: R0..R7, C_u_acc: R8..R15, C_tmp: R16..R23
    const R_A_FRAG: u8 = 24; // R24..R27 (4-aligned)
    const R_B_FRAG: u8 = 28; // R28..R31 (4-aligned)
    const R_LDG_A0: u8 = 32; // R32..R35 (4-aligned, k=0..31)
    const R_LDG_A1: u8 = 36; // R36..R39 (4-aligned, k=32..63)
    const R_LDG_B: u8 = 40; // R40..R43 (4-aligned, 32 MXFP4 = 16 B)
    const R_WF: u8 = 44; // R44..R47 (4-aligned, unpacked 8 FP16x2 -> STS.128)
    const R_SCOL: u8 = 48; // R48..R51 (2-aligned, 4 FP32 col scales)
    const R_GA: u8 = 52; // 52..53
    const R_GW1: u8 = 54; // 54..55
    const R_GS1: u8 = 56; // 56..57
    const R_GW3: u8 = 58; // 58..59
    const R_GS3: u8 = 60; // 60..61
    const R_S_U8: u8 = 62;
    const R_KTILES: u8 = 63;
    const R_STS_A: u8 = 64;
    const R_STS_B: u8 = 65;
    const R_STS_S: u8 = 66;
    const R_LDS_A: u8 = 67;
    const R_LDS_B: u8 = 68;
    const R_LDS_S: u8 = 69;
    const R_C_EM: u8 = 70;
    const R_C_SG: u8 = 71;
    const R_T0: u8 = 72;
    const R_T1: u8 = 73;
    const R_T2: u8 = 74;
    const R_T3: u8 = 75;
    const R_T4: u8 = 76;
    const R_T5: u8 = 77;

    // Single-stage SMEM (`6,400 B` -> 14 CTAs/SM!):
    //   0..1024   : A_k0[16, 32] FP16    1024..2048 : A_k1[16, 32] FP16
    //   2048..4096: B_k0[32, 32] FP16    4096..6144 : B_k1[32, 32] FP16
    //   6144..6272: S_k0[32] FP32        6272..6400 : S_k1[32] FP32
    const BASE_B: u32 = 2048;
    const BASE_S: u32 = 6144;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (N/32)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // group_idx

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // desc_ptr -> R_GA temporarily (loaded cleanly before setting GA = X_ptr!)
    a.mov(R_T3, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_MX_DESC), false, Ctrl::stall(6));

    // Load slot_id (R_T4, SB0) & g_cnt (R_T5, SB0)
    a.ldg_e(MemSize::B32, R_T4, R_GA, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_T5, R_GA, 4, Ctrl::stall(5).with_wr(0));

    // a_row = tid >> 2 (0..15), a_col_f16 = (tid & 3) * 8
    a.shf_r_u32(R_STS_A, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row
    a.lop3(R_STS_B, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.isetp(4, IntCmp::Lt, false, R_STS_A, Src::Reg(R_T5), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0)); // P4: a_row < g_cnt
    // Load tok_idx[a_row] from [desc + 8 + a_row*4] -> R_S_U8 (SB1)
    a.shf_l(R_T3, R_STS_A, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW1, R_GA, R_T3, 1);
    a.mov(R_S_U8, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_S_U8, R_GW1, 8, Ctrl::stall(5).with_wr(1));
    });

    // K, K/64, K/32, K/2, K*2
    a.mov(R_T3, Src::Cbuf(0, P_MX_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_T3, Ctrl::stall(1)); // K / 64

    // Global A pointer: X + tok_idx[a_row] * (K*2) + (tid&3)*16
    a.shf_l(R_T2, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.imad_wide(R_GA, R_S_U8, Src::Reg(R_T2), Src::Cbuf(0, P_MX_X), false, Ctrl::stall(1).with_wait(1 << 1));
    a.shf_l(R_STS_B, R_STS_B, Src::Imm(4), RZ, Ctrl::stall(6)); // (tid&3)*16
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B, 1);

    // STS_A = a_row*64 + ((tid&3)*16 ^ swiz(a_row))
    emit_swiz(&mut a, R_T2, R_STS_A, R_STS_S);
    a.lop3(R_T2, R_STS_B, Src::Reg(R_T2), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_T2), 6, None, Ctrl::stall(6));

    // Expert base pointers for W1, S1, W3, S3 (slot_id in R_T4!)
    a.mov(R_T2, Src::Cbuf(0, P_MX_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T5, Src::Cbuf(0, P_MX_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_GW1, R_T4, Src::Reg(R_T2), Src::Cbuf(0, P_MX_W1), false, Ctrl::stall(1));
    a.imad_wide(R_GW3, R_T4, Src::Reg(R_T2), Src::Cbuf(0, P_MX_W3), false, Ctrl::stall(1));
    a.imad_wide(R_GS1, R_T4, Src::Reg(R_T5), Src::Cbuf(0, P_MX_S1), false, Ctrl::stall(1));
    a.imad_wide(R_GS3, R_T4, Src::Reg(R_T5), Src::Cbuf(0, P_MX_S3), false, Ctrl::stall(6));

    // b_row = tid >> 1 (0..31), b_k32 = tid & 1 (0..1)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..31
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_k32 0..1
    a.lea(R_T2, R_T1, Src::Reg(R_T4), 5, None, Ctrl::stall(6)); // bx*32 + b_row

    // W offset = (bx*32 + b_row) * (K/2) + b_k32 * 16
    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(1), R_T3, Ctrl::stall(6)); // K/2
    a.imad(R_LDS_A, R_T2, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T5, Src::Reg(R_LDS_A), 4, None, Ctrl::stall(6)); // + b_k32 * 16
    emit_add_u64_reg(&mut a, R_GW1, R_GW1, R_LDS_A, 1);
    emit_add_u64_reg(&mut a, R_GW3, R_GW3, R_LDS_A, 1);

    // S offset = (bx*32 + b_row) * (K/32) + b_k32
    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(5), R_T3, Ctrl::stall(6)); // K/32
    a.imad(R_LDS_A, R_T2, Src::Reg(R_LDS_A), Src::Reg(R_T5), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS1, R_GS1, R_LDS_A, 1);
    emit_add_u64_reg(&mut a, R_GS3, R_GS3, R_LDS_A, 1);

    // STS_B = BASE_B + b_k32 * 2048 + b_row * 64 + swiz(b_row)
    emit_swiz(&mut a, R_T2, R_T4, R_STS_B);
    a.lea(R_STS_B, R_T4, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B, R_T5, Src::Reg(R_STS_B), 11, None, Ctrl::stall(6)); // + b_k32 * 2048
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));

    // STS_S = BASE_S + b_k32 * 128 + b_row * 4
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lea(R_STS_S, R_T5, Src::Reg(R_STS_S), 7, None, Ctrl::stall(6)); // + b_k32 * 128
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases (`lane = tid & 31`, `wn = tid >> 5` in 0..1)
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wn

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS_S = BASE_S + (wn * 16 + (lane & 10)) * 4
    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Helper: unpack 4 u32s in R_LDG_B[0..4] (32 MXFP4 weights = 64 B FP16) -> 4x STS.128!
    let emit_unpack_4_and_sts_b = |a: &mut Sm70Asm| {
        for c in 0u8..4u8 {
            if c > 0 {
                // Wait for previous STS.128 (rd=4) to finish reading R_WF[0..4] before overwriting!
                a.nop(Ctrl::stall(1).with_wait(1 << 4));
            }
            emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
                a,
                R_LDG_B + c,
                [R_T0, R_T1, R_T2, R_T3],
                [R_WF, R_WF + 1, R_WF + 2, R_WF + 3],
                R_C_EM,
                R_C_SG,
            );
            a.prmt(R_WF, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
            a.prmt(R_WF + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
            a.prmt(R_WF + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
            a.prmt(R_WF + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
            let addr_r = if c == 0 {
                R_STS_B
            } else {
                a.lop3(R_T4, R_STS_B, Src::Imm((c as u32) * 16), RZ, 0x3C, Ctrl::stall(6));
                R_T4
            };
            a.sts(MemSize::B128, addr_r, R_WF, 0, Ctrl::stall(5).with_rd(4));
        }
    };

    // Helper: execute 2x K=32 HMMA blocks from SMEM_A + SMEM_B + SMEM_S into acc_base (0 or 8)
    let emit_hmma_k64 = |a: &mut Sm70Asm, acc_base: u8| {
        for k32 in 0u8..2u8 {
            let a_off = (k32 as i32) * 1024;
            let b_off = (k32 as i32) * 2048;
            let s_off = (k32 as i32) * 128;
            for r in (16u8..24u8).step_by(2) {
                a.cs2r_zero64(r, Ctrl::stall(1));
            }
            for k8 in 0u8..4u8 {
                let xor_b = (k8 as u32) * 16;
                let wait_prev = if k8 > 0 { 1 << 4 } else { 0 };
                let (ba, bb) = if xor_b == 0 {
                    (R_LDS_A, R_LDS_B)
                } else {
                    a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
                    a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
                    (R_T4, R_T5)
                };
                if k8 == 0 {
                    a.lds(MemSize::B64, R_SCOL, R_LDS_S, s_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
                    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, s_off + 16, Ctrl::stall(1).with_wr(5));
                    a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5));
                } else {
                    a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
                }
                a.lds(MemSize::B128, R_B_FRAG, bb, b_off, Ctrl::stall(5).with_wr(5));

                for k4 in 0u8..2u8 {
                    let ar = R_A_FRAG + k4 * 2;
                    let br = R_B_FRAG + k4 * 2;
                    let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
                    for step in 0u8..4u8 {
                        let d = 16 + step * 2;
                        let is_last = k4 == 1 && step == 3;
                        let reuse = if step < 3 { 0b11 } else { 0 };
                        // Volta sm_70 HMMA.884.F32.F32 accumulator latency (~14-16 cyc -> 4 cyc/step matches ptxas!)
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
            for step in 0u8..4u8 {
                let ca = acc_base + step * 2;
                let ct = 16 + step * 2;
                let sc0 = if step < 2 { R_SCOL } else { R_SCOL + 2 };
                let w = if step == 0 { 1 << 4 } else { 0 };
                a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(w));
                a.ffma(ca + 1, ct + 1, Src::Reg(sc0 + 1), Src::Reg(ca + 1), Ctrl::stall(1));
            }
        }
    };

    // --- Prologue: Load first K=64 tile (A0/A1 + W1 + S1) into SMEM ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW1, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS1, 0, Ctrl::stall(5).with_wr(2));

    // Wait on each LDG's wr_bar BEFORE advancing its address register (Volta LSU WAR safety!)
    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW1, 32, 1);
    emit_unpack_4_and_sts_b(&mut a);

    a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait((1 << 2) | (1 << 4)));
    a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
    a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GS1, 2, 1);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 loop: W1 HMMA (overlaps W3 prefetch) -> W3 HMMA (overlaps next A+W1 prefetch)! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    // Prefetch W3 + S3 while running W1 HMMA!
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW3, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS3, 0, Ctrl::stall(1).with_wr(2));

    emit_hmma_k64(&mut a, 0); // Accumulate W1 -> C_g_acc (R0..R7)
    a.bar_sync(Ctrl::stall(5));

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GW3, 32, 1);
    emit_unpack_4_and_sts_b(&mut a);
    a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait((1 << 2) | (1 << 4)));
    a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
    a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GS3, 2, 1);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Prefetch NEXT A + W1 + S1 while running W3 HMMA!
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS1, 0, Ctrl::stall(1).with_wr(2));
    });

    emit_hmma_k64(&mut a, 8); // Accumulate W3 -> C_u_acc (R8..R15)
    a.bar_sync(Ctrl::stall(5));

    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GA, 128, 1);

        a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
        emit_add_u64_imm(a, R_GW1, 32, 1);
        emit_unpack_4_and_sts_b(a);

        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait((1 << 2) | (1 << 4)));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS1, 2, 1);
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
    });
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: Fused SwiGLU(G=R0..7, U=R8..15) -> packed FP16x2 STG.E.32 to H_out[dst_slot[row], col]! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_ROW2: u8 = 22;
    const E_COL0: u8 = 23;
    const E_DPTR: u8 = 24; // 24..25
    const E_PTR0: u8 = 26; // 26..27 (H_out[dst0, col0])
    const E_PTR1: u8 = 28; // 28..29 (H_out[dst1, col0])
    const E_GCNT: u8 = 30;
    const E_DST0: u8 = 31;
    const E_DST1: u8 = 32;
    const E_NLOG2E: u8 = 33;
    const E_ONE: u8 = 34;
    const E_TWO: u8 = 35;
    const E_F0: u8 = 36;
    const E_F1: u8 = 37;
    const E_T1: u8 = 38;
    const E_T2: u8 = 39;
    const E_T3: u8 = 40;
    const E_PACK: u8 = 41; // 41..44: 4 disjoint STG.E.32 source regs (ZERO LSU WAR across STGs!)

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(E_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1)); // -log2(e)
    a.mov(E_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1)); // 1.0
    a.mov(E_TWO, Src::Imm(2), Ctrl::stall(1));

    a.mov(E_T1, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T1), Src::Cbuf(0, P_MX_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.iadd3(E_ROW2, E_ROW0, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));

    // P5 = (row0 < g_cnt), P6 = (row0+2 < g_cnt)
    a.isetp(5, IntCmp::Lt, false, E_ROW0, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(6, IntCmp::Lt, false, E_ROW2, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Load dst0 = desc.dst_slot[row0] and dst1 = desc.dst_slot[row0+2] (at offset 72!)
    // OBS-13 FIX: advance `E_DPTR` in place (NEVER alias `E_PTR0`!) + `.with_rd(4)` so `@P5 IMAD.WIDE E_PTR0`
    // can NEVER clobber the LSU address register of `@P6 LDG.E E_DST1` under concurrent `wb=0` congestion!
    a.shf_l(E_T1, E_ROW0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_DPTR, E_DPTR, E_T1, 1);
    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B32, E_DST0, E_DPTR, 72, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e(MemSize::B32, E_DST1, E_DPTR, 80, Ctrl::stall(5).with_wr(1).with_rd(4)); // (row0+2)*4 + 72 = row0*4 + 80!
    });

    // Compute SwiGLU(G[i], U[i]) in-place into R0..R7 for all 8 elements!
    for r in 0u8..8u8 {
        let g = r;
        let u = 8 + r;
        a.fmnmx(g, g, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(1));
        a.fmnmx(u, u, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(6));
        a.fmnmx(u, u, Src::Cbuf(0, P_MX_NLIMIT), true, Ctrl::stall(1));
        a.fmul(E_T2, g, Src::Reg(E_NLOG2E), Ctrl::stall(6));
        a.mufu_ex2(E_T2, E_T2, Ctrl::stall(5).with_wr(2));
        a.fadd(E_T2, E_T2, Src::Reg(E_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_rcp(E_T2, E_T2, Ctrl::stall(5).with_wr(3));
        a.fmul(E_T2, g, Src::Reg(E_T2), Ctrl::stall(6).with_wait(1 << 3));
        a.fmul(g, E_T2, Src::Reg(u), Ctrl::stall(6));
    }

    // Build H_out pointers for dst0 & dst1 (`stall(8)` guarantees 64-bit IMAD.WIDE writeback before STG.E!)
    a.guarded(Pred::p(5), |a| {
        a.imad(E_T1, E_DST0, Src::Cbuf(0, P_MX_N), Src::Reg(E_COL0), false, Ctrl::stall(6).with_wait((1 << 0) | (1 << 4)));
        a.imad_wide(E_PTR0, E_T1, Src::Reg(E_TWO), Src::Cbuf(0, P_MX_H), false, Ctrl::stall(8));
    });
    a.guarded(Pred::p(6), |a| {
        a.imad(E_T2, E_DST1, Src::Cbuf(0, P_MX_N), Src::Reg(E_COL0), false, Ctrl::stall(6).with_wait(1 << 1));
        a.imad_wide(E_PTR1, E_T2, Src::Reg(E_TWO), Src::Cbuf(0, P_MX_H), false, Ctrl::stall(8));
    });

    // Pack pairs into 4 disjoint regs `E_PACK + 0..3` & STG.E.32 (2 FP16 = 4 bytes coalesced, ZERO STG WAR!)
    for (idx, &(pred_i, ptr_r, r_lo, r_hi, byte_off)) in [
        (5u8, E_PTR0, 0u8, 1u8, 0i32),
        (5, E_PTR0, 4, 5, 8),
        (6, E_PTR1, 2, 3, 0),
        (6, E_PTR1, 6, 7, 8),
    ]
    .iter()
    .enumerate()
    {
        let r_pk = E_PACK + (idx as u8);
        a.f2f_f16_f32(E_F0, Src::Reg(r_lo), Ctrl::stall(1).with_wr(2));
        a.f2f_f16_f32(E_F1, Src::Reg(r_hi), Ctrl::stall(5).with_wr(3));
        a.prmt(r_pk, E_F0, Src::Imm(0x5410), E_F1, Ctrl::stall(8).with_wait((1 << 2) | (1 << 3)));
        a.guarded(Pred::p(pred_i), |a| {
            a.stg_e(MemSize::B32, ptr_r, r_pk, byte_off, Ctrl::stall(5).with_rd(4));
        });
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_hmma_16x32x64_ind_swiglu_sm70".to_string(),
        code: a.finish(),
        regs: 80,
        barriers: 1,
        smem_bytes: 6_400,
        block_x: 64,
    }
}

/// High-throughput Volta `sm_70` Small-M (`g ∈ 1..=16`) Grouped Indirect MoE Down (`W2`) on `HMMA.884` Tensor Cores!
///
/// Uses the EXACT SAME `256 B` descriptor as `emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70`!
/// - `BM = 16`, `BN = 32`, `BK = 64` (100% 32-byte L2 sector coalescing on `W2`!), double-buffered `12,800 B` SMEM, `64` regs!
/// - Writes `Y_tmp[dst_slot[row], col] = rw[row] * (W2_slot @ H[dst_slot[row]])` via `STG.E.64` (0 atomics!).
/// - Param buffer (`c[0][0x160..0x198]`, 56 bytes — identical ABI to `emit_mxfp4_moe_down_indirect_sm70`!).
pub fn emit_mxfp4_hmma_16x32x64_ind_down_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_D_H: u16 = 0x160;
    const P_D_W2: u16 = 0x168;
    const P_D_S2: u16 = 0x170;
    const P_D_Y: u16 = 0x178;
    const P_D_DESC: u16 = 0x180;
    const P_D_N: u16 = 0x188;
    const P_D_K: u16 = 0x18C;
    const P_D_WSTRIDE: u16 = 0x190;
    const P_D_SSTRIDE: u16 = 0x194;

    // Register map (R0..R63 -> 64 regs? R0..R61 + 2 PC = 64 regs -> 16 CTAs/SM = 32 warps/SM!
    // Wait: let's count exact regs: C_acc 8 + C_tmp 8 + A_frag 4 + B_frag 4 + LDG_A0 4 + LDG_A1 4 + LDG_B 4
    // + WF 4 + SCOL 4 + GA 2 + GW 2 + GS 2 + 10 scalars + 6 temps = 66 -> 72 regs = 14 CTAs/SM!)
    const R_A_FRAG: u8 = 16; // 16..19
    const R_B_FRAG: u8 = 20; // 20..23
    const R_LDG_A0: u8 = 24; // 24..27
    const R_LDG_A1: u8 = 28; // 28..31
    const R_LDG_B: u8 = 32; // 32..35
    const R_WF: u8 = 36; // 36..39
    const R_SCOL: u8 = 40; // 40..43
    const R_GA: u8 = 44; // 44..45
    const R_GW: u8 = 46; // 46..47
    const R_GS: u8 = 48; // 48..49
    const R_S_U8: u8 = 50;
    const R_KTILES: u8 = 51;
    const R_STS_A: u8 = 52;
    const R_STS_B: u8 = 53;
    const R_STS_S: u8 = 54;
    const R_LDS_A: u8 = 55;
    const R_LDS_B: u8 = 56;
    const R_LDS_S: u8 = 57;
    const R_C_EM: u8 = 58;
    const R_C_SG: u8 = 59;
    const R_T0: u8 = 60;
    const R_T1: u8 = 61;
    const R_T2: u8 = 62;
    const R_T3: u8 = 63;
    const R_T4: u8 = 64;
    const R_T5: u8 = 65;

    // Double-buffered SMEM (`12,800 B`), power-of-two aligned so XOR stage flips never collide:
    //   B: 2 × 4096 B (`0..8192`), BASE_B = 0, STAGE_B = 4096 (`0x0000 ^ 0x1000`)
    //   A: 2 × 2048 B (`8192..12288`), BASE_A = 8192, STAGE_A = 2048 (`0x2000 ^ 0x0800`)
    //   S: 2 × 256 B  (`12288..12800`), BASE_S = 12288, STAGE_S = 256 (`0x3000 ^ 0x0100`)
    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;
    const BASE_S: u32 = 12288;
    const STAGE_S: u32 = 256;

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
    for r in (0u8..8u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A0..R_LDG_A0 + 8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.mov(R_T3, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_D_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_T4, R_GA, 0, Ctrl::stall(1).with_wr(0)); // slot_id
    a.ldg_e(MemSize::B32, R_T5, R_GA, 4, Ctrl::stall(5).with_wr(0)); // g_cnt

    a.shf_r_u32(R_STS_A, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // a_row 0..15
    a.lop3(R_STS_B, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(4, IntCmp::Lt, false, R_STS_A, Src::Reg(R_T5), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    // Load dst_slot[a_row] from [desc + 72 + a_row*4] -> R_S_U8 (SB1)
    a.shf_l(R_T3, R_STS_A, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GA, R_T3, 1);
    a.mov(R_S_U8, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_S_U8, R_GW, 72, Ctrl::stall(5).with_wr(1));
    });

    a.mov(R_T3, Src::Cbuf(0, P_D_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_T3, Ctrl::stall(1)); // K / 64

    // GA = H_base + dst_slot[a_row] * (K*2) + (tid&3)*16
    a.shf_l(R_T2, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_GA, R_S_U8, Src::Reg(R_T2), Src::Cbuf(0, P_D_H), false, Ctrl::stall(1).with_wait(1 << 1));
    a.shf_l(R_STS_B, R_STS_B, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_STS_B, 1);

    emit_swiz(&mut a, R_T2, R_STS_A, R_STS_S);
    a.lop3(R_T2, R_STS_B, Src::Reg(R_T2), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // W2 & S2 base pointers
    a.mov(R_T2, Src::Cbuf(0, P_D_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T5, Src::Cbuf(0, P_D_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_GW, R_T4, Src::Reg(R_T2), Src::Cbuf(0, P_D_W2), false, Ctrl::stall(1));
    a.imad_wide(R_GS, R_T4, Src::Reg(R_T5), Src::Cbuf(0, P_D_S2), false, Ctrl::stall(6));

    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..31
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_k32 0..1
    a.lea(R_T2, R_T1, Src::Reg(R_T4), 5, None, Ctrl::stall(6)); // bx*32 + b_row

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(1), R_T3, Ctrl::stall(6)); // K/2
    a.imad(R_LDS_A, R_T2, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T5, Src::Reg(R_LDS_A), 4, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GW, R_LDS_A, 1);

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(5), R_T3, Ctrl::stall(6)); // K/32
    a.imad(R_LDS_A, R_T2, Src::Reg(R_LDS_A), Src::Reg(R_T5), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_LDS_A, 1);

    emit_swiz(&mut a, R_T2, R_T4, R_STS_B);
    a.lea(R_STS_B, R_T4, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B, R_T5, Src::Reg(R_STS_B), 11, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));

    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lea(R_STS_S, R_T5, Src::Reg(R_STS_S), 7, None, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wn

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    let emit_unpack_4_and_sts_b = |a: &mut Sm70Asm| {
        for c in 0u8..4u8 {
            if c > 0 {
                // Wait for previous STS.128 (rd=4) to finish reading R_WF[0..4] before overwriting!
                a.nop(Ctrl::stall(1).with_wait(1 << 4));
            }
            emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
                a,
                R_LDG_B + c,
                [R_T0, R_T1, R_T2, R_T3],
                [R_WF, R_WF + 1, R_WF + 2, R_WF + 3],
                R_C_EM,
                R_C_SG,
            );
            a.prmt(R_WF, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
            a.prmt(R_WF + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
            a.prmt(R_WF + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
            a.prmt(R_WF + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
            let addr_r = if c == 0 {
                R_STS_B
            } else {
                a.lop3(R_T4, R_STS_B, Src::Imm((c as u32) * 16), RZ, 0x3C, Ctrl::stall(6));
                R_T4
            };
            a.sts(MemSize::B128, addr_r, R_WF, 0, Ctrl::stall(5).with_rd(4));
        }
    };

    // --- Prologue ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(5).with_wr(2));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW, 32, 1);
    emit_unpack_4_and_sts_b(&mut a);

    a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait((1 << 2) | (1 << 4)));
    a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
    a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
    emit_add_u64_imm(&mut a, R_GS, 2, 1);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=64 double-buffered loop ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA, 64, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k32 in 0u8..2u8 {
        let a_off = (k32 as i32) * 1024;
        let b_off = (k32 as i32) * 2048;
        let s_off = (k32 as i32) * 128;
        for r in (8u8..16u8).step_by(2) {
            a.cs2r_zero64(r, Ctrl::stall(1));
        }
        for k8 in 0u8..4u8 {
            let xor_b = (k8 as u32) * 16;
            let wait_prev = if k8 > 0 { 1 << 4 } else { 0 };
            let (ba, bb) = if xor_b == 0 {
                (R_LDS_A, R_LDS_B)
            } else {
                a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
                a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
                (R_T4, R_T5)
            };
            if k8 == 0 {
                a.lds(MemSize::B64, R_SCOL, R_LDS_S, s_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
                a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, s_off + 16, Ctrl::stall(1).with_wr(5));
                a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5));
            } else {
                a.lds(MemSize::B128, R_A_FRAG, ba, a_off, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
            }
            a.lds(MemSize::B128, R_B_FRAG, bb, b_off, Ctrl::stall(5).with_wr(5));

            for k4 in 0u8..2u8 {
                let ar = R_A_FRAG + k4 * 2;
                let br = R_B_FRAG + k4 * 2;
                let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
                for step in 0u8..4u8 {
                    let d = 8 + step * 2;
                    let is_last = k4 == 1 && step == 3;
                    let reuse = if step < 3 { 0b11 } else { 0 };
                    // Volta sm_70 HMMA.884.F32.F32 accumulator latency (~14-16 cyc -> 4 cyc/step matches ptxas!)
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
        for step in 0u8..4u8 {
            let ca = step * 2;
            let ct = 8 + step * 2;
            let sc0 = if step < 2 { R_SCOL } else { R_SCOL + 2 };
            let w = if step == 0 { 1 << 4 } else { 0 };
            let last_f = step == 3;
            a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(w));
            a.ffma(ca + 1, ct + 1, Src::Reg(sc0 + 1), Src::Reg(ca + 1), Ctrl::stall(if last_f { 6 } else { 1 }));
        }
    }

    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.sts(MemSize::B128, R_STS_A, R_LDG_A1, 1024, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GA, 128, 1);

        a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
        emit_add_u64_imm(a, R_GW, 32, 1);
        emit_unpack_4_and_sts_b(a);

        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait((1 << 2) | (1 << 4)));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: multiply by rw[row] and STG.E.64 -> Y_tmp[dst_slot[row], col0..+2]! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_ROW2: u8 = 22;
    const E_COL0: u8 = 23;
    const E_DPTR: u8 = 24; // 24..25
    const E_PTR0: u8 = 26; // 26..27
    const E_PTR1: u8 = 28; // 28..29
    const E_GCNT: u8 = 30;
    const E_DST0: u8 = 31;
    const E_DST1: u8 = 32;
    const E_RW0: u8 = 33;
    const E_RW1: u8 = 34;
    const E_FOUR: u8 = 35;
    const E_T1: u8 = 36;
    const E_T2: u8 = 37;
    const E_T3: u8 = 38;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(E_FOUR, Src::Imm(4), Ctrl::stall(1));

    a.mov(E_T1, Src::Imm(256), Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T1), Src::Cbuf(0, P_D_DESC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.iadd3(E_ROW2, E_ROW0, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 5, None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_ROW0, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(6, IntCmp::Lt, false, E_ROW2, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // OBS-13 P0 FIX: Advance `E_DPTR` in place (NEVER alias `E_PTR0`!) + `.with_rd(4)` + `wait((1<<0)|(1<<4))`
    // + `stall(8)` on 64-bit `IMAD.WIDE` before `STG.E.64`! Eliminates the Volta LSU WAR race where
    // `@P5 IMAD.WIDE E_PTR0` clobbered `E_PTR0` before `@P6 LDG.E E_DST1/E_RW1` read it, causing Xid 31!
    a.shf_l(E_T1, E_ROW0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_DPTR, E_DPTR, E_T1, 1);
    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B32, E_DST0, E_DPTR, 72, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B32, E_RW0, E_DPTR, 136, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e(MemSize::B32, E_DST1, E_DPTR, 80, Ctrl::stall(1).with_wr(1).with_rd(4));
        a.ldg_e(MemSize::B32, E_RW1, E_DPTR, 144, Ctrl::stall(5).with_wr(1).with_rd(4));
    });

    a.guarded(Pred::p(5), |a| {
        a.fmul(0, 0, Src::Reg(E_RW0), Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)));
        a.fmul(1, 1, Src::Reg(E_RW0), Ctrl::stall(1));
        a.fmul(4, 4, Src::Reg(E_RW0), Ctrl::stall(1));
        a.fmul(5, 5, Src::Reg(E_RW0), Ctrl::stall(1));
        a.imad(E_T1, E_DST0, Src::Cbuf(0, P_D_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR0, E_T1, Src::Reg(E_FOUR), Src::Cbuf(0, P_D_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B64, E_PTR0, 0, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR0, 4, 16, Ctrl::stall(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.fmul(2, 2, Src::Reg(E_RW1), Ctrl::stall(1).with_wait(1 << 1));
        a.fmul(3, 3, Src::Reg(E_RW1), Ctrl::stall(1));
        a.fmul(6, 6, Src::Reg(E_RW1), Ctrl::stall(1));
        a.fmul(7, 7, Src::Reg(E_RW1), Ctrl::stall(1));
        a.imad(E_T2, E_DST1, Src::Cbuf(0, P_D_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR1, E_T2, Src::Reg(E_FOUR), Src::Cbuf(0, P_D_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B64, E_PTR1, 2, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR1, 6, 16, Ctrl::stall(5));
    });

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_mxfp4_hmma_16x32x64_ind_down_sm70".to_string(),
        code: a.finish(),
        regs: 72,
        barriers: 1,
        smem_bytes: 12_800,
        block_x: 64,
    }
}

/// Exact `4M`-Context Sharded 4-Bit `MXFP4` `HMMA.884` GPU Indexer (`100%` Exact Needle Recall in `~0.18 ms`!!).
///
/// Directly scans ALL `clen_loc` sharded `MXFP4` `index_k` slots (`68 B/slot` = `178 MiB/GPU` at full `4,194,304` tokens!)
/// against ALL `32` query heads (`Q[m, 32, 128]` FP16) using Volta `HMMA.884` Tensor Cores, applies
/// `sum_{h=0..31} W[m, h] * max(0.0, dot(Q[m, h], dequant(K[t])))` in registers via `3× SHFL.BFLY(1, 4, 16)`,
/// and writes ONE FP32 score per slot (`Out[m, t]`) with ZERO `[32, clen]` intermediate buffer!
///
/// - `block = 128` (`4` warps: `1×4` warp grid of `32×16` tiles, so 1 warp holds ALL 32 heads for 16 slots!)
/// - `grid = ((clen_loc + 63) / 64, M, 1)`, `K = 128` (`4` K32 tiles), `smem = 12,800 B` (double-buffered!), `regs = 96`
/// - Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///     `0x160`: Q_f16 (`[M, 32, 128]` FP16)
///     `0x168`: K_mxfp4 (`[clen_loc, 64]` u8)
///     `0x170`: S_e8m0 (`[clen_loc, 4]` u8)
///     `0x178`: W_f32 (`[M, 32]` FP32)
///     `0x180`: Out_f32 (`[M, clen_loc]` FP32)
///     `0x188`: clen_loc (`u32`, any `>= 1`!)
pub fn emit_indexer_score_mxfp4_hmma_sm70() -> GeneratedKernel {
    emit_indexer_score_mxfp4_hmma_impl(false)
}

/// PR #46 Stage-2 Pruned Variant of [`emit_indexer_score_mxfp4_hmma_sm70`]:
/// Identical `HMMA.884` scoring body (`0 ULP` bit-identical on every surviving block!), plus one CTA-uniform
/// byte-flag check `PI_MASK (0x190)` (`active = mask[mi * ((clen + 63) >> 6) + bx]`). When `active == 0`,
/// threads `0..64` write `-inf` (`0xFF80_0000`) to `out[mi * clen + bx*64 + tid]` and exit immediately
/// (`0` MXFP4 loads, `0` SMEM, `0` HMMA tiles)!
pub fn emit_indexer_score_mxfp4_hmma_pruned_sm70() -> GeneratedKernel {
    emit_indexer_score_mxfp4_hmma_impl(true)
}

fn emit_indexer_score_mxfp4_hmma_impl(pruned: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PI_Q: u16 = 0x160;
    const PI_K: u16 = 0x168;
    const PI_S: u16 = 0x170;
    const PI_W: u16 = 0x178;
    const PI_OUT: u16 = 0x180;
    const PI_CLEN: u16 = 0x188;
    const PI_MASK: u16 = 0x190;

    // Register map (R0..R87 -> 96 regs = 8 CTAs/SM = 32 warps/SM!)
    // C_acc: R0..R15 (mi=0 -> R0..R7, mi=1 -> R8..R15)
    // C_tmp: R16..R31 (mi=0 -> R16..R23, mi=1 -> R24..R31)
    const R_A0: u8 = 32; // 32..35 (mi=0)
    const R_A1: u8 = 36; // 36..39 (mi=1)
    const R_B0: u8 = 40; // 40..43 (ni=0)
    const R_SCOL: u8 = 44; // 44..47 (4 FP32 column scales)
    const R_LDG_A: u8 = 48; // 48..51 (128 thr × 16 B = 32×32 FP16!)
    const R_LDG_B: u8 = 52; // 52..53 (128 thr × 8 B = 64×32 MXFP4!)
    const R_S_U8: u8 = 54;
    const R_KTILES: u8 = 55;
    const R_WF0: u8 = 56; // 56..59 (4-aligned)
    const R_WF1: u8 = 60; // 60..63 (4-aligned)
    const R_GA: u8 = 64; // 64..65
    const R_GB: u8 = 66; // 66..67
    const R_GS: u8 = 68; // 68..69
    const R_STS_A: u8 = 70;
    const R_STS_B0: u8 = 71;
    const R_STS_B1: u8 = 72;
    const R_STS_S: u8 = 73;
    const R_LDS_A: u8 = 74;
    const R_LDS_B: u8 = 75;
    const R_LDS_S: u8 = 76;
    const R_C_EM: u8 = 77;
    const R_C_SG: u8 = 78;
    const R_T0: u8 = 80;
    const R_T1: u8 = 81;
    const R_T2: u8 = 82;
    const R_T3: u8 = 83;
    const R_T4: u8 = 84;
    const R_T5: u8 = 85;

    // Double-buffered SMEM (`12,800 B`), power-of-two aligned so XOR stage flips never collide:
    //   B: 2 × 4096 B (`0..8192`), BASE_B = 0, STAGE_B = 4096 (`0x0000 ^ 0x1000`)
    //   A: 2 × 2048 B (`8192..12288`), BASE_A = 8192, STAGE_A = 2048 (`0x2000 ^ 0x0800`)
    //   S: 2 × 256 B  (`12288..12800`), BASE_S = 12288, STAGE_S = 256 (`0x3000 ^ 0x0100`)
    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;
    const BASE_S: u32 = 12288;
    const STAGE_S: u32 = 256;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx (slot_tile = clen_loc / 64)
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // mi (query token index)

    // PR #46 Stage-2 CTA-uniform active-block gate (`active == 0` -> fill `-inf` & exit with 0 HMMA / 0 MXFP4 reads!)
    if pruned {
        a.mov(R_T3, Src::Cbuf(0, PI_CLEN), Ctrl::stall(6).with_wait(0b111));
        a.iadd3(R_T3, R_T3, Src::Imm(63), Src::Reg(RZ), None, Ctrl::stall(6));
        a.shf_r_u32(R_T3, RZ, Src::Imm(6), R_T3, Ctrl::stall(6)); // n_blks
        a.imad(R_T4, R_T2, Src::Reg(R_T3), Src::Reg(R_T1), false, Ctrl::stall(6)); // mi * n_blks + bx
        a.mov(R_T5, Src::Imm(1), Ctrl::stall(6));
        a.imad_wide(R_GA, R_T4, Src::Reg(R_T5), Src::Cbuf(0, PI_MASK), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B8, R_T5, R_GA, 0, Ctrl::stall(5).with_wr(0));
        a.isetp(0, IntCmp::Ne, false, R_T5, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        let lbl_active_blk = a.label();
        a.bra(Pred::p(0), lbl_active_blk, Ctrl::stall(5));

        // Pruned block: threads `0..64` write `0xFF80_0000` (`-inf`) for `slot = bx*64 + tid < clen`, then EXIT!
        a.isetp(1, IntCmp::Lt, false, R_T0, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        let lbl_prune_exit = a.label();
        a.bra(Pred::not_p(1), lbl_prune_exit, Ctrl::stall(5));
        a.lea(R_T3, R_T1, Src::Reg(R_T0), 6, None, Ctrl::stall(6)); // slot = bx*64 + tid
        a.isetp(1, IntCmp::Lt, false, R_T3, Src::Cbuf(0, PI_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.bra(Pred::not_p(1), lbl_prune_exit, Ctrl::stall(5));
        a.imad(R_T4, R_T2, Src::Cbuf(0, PI_CLEN), Src::Reg(R_T3), false, Ctrl::stall(6));
        a.mov(R_T5, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_GA, R_T4, Src::Reg(R_T5), Src::Cbuf(0, PI_OUT), false, Ctrl::stall(6));
        a.mov(R_T3, Src::Imm(0xFF80_0000), Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_GA, R_T3, 0, Ctrl::stall(5));
        a.bind(lbl_prune_exit);
        a.exit(Ctrl::stall(5));
        a.bind(lbl_active_blk);
    }

    a.mov(R_C_EM, Src::Imm(0x0E00_0E00), Ctrl::stall(1));
    a.mov(R_C_SG, Src::Imm(0x8000_8000), Ctrl::stall(1));
    a.mov(R_KTILES, Src::Imm(4), Ctrl::stall(1)); // K = 128 = 4 * 32
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.cs2r_zero64(R_LDG_B, Ctrl::stall(1));
    a.mov(R_S_U8, Src::Imm(127), Ctrl::stall(1));

    // --- Global A = Q[mi, 32, 128] FP16 (`a_row = tid>>2` in 0..31, `a_col_bytes = (tid&3)*16`) ---
    // Q offset = mi * 8192 + a_row * 256 + a_col_bytes
    a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T0, Ctrl::stall(1).with_wait(0b111)); // a_row 0..31
    a.lop3(R_T4, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_l(R_T4, R_T4, Src::Imm(4), RZ, Ctrl::stall(1)); // a_col_bytes
    a.shf_l(R_T5, R_T2, Src::Imm(5), RZ, Ctrl::stall(6)); // mi * 32 (must stall 6 before iadd3 reads R_T5!)
    a.iadd3(R_T5, R_T5, Src::Reg(R_T3), Src::Reg(RZ), None, Ctrl::stall(6)); // mi*32 + a_row
    a.mov(R_STS_A, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GA, R_T5, Src::Reg(R_STS_A), Src::Cbuf(0, PI_Q), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_T4, 1);

    emit_swiz(&mut a, R_T5, R_T3, R_STS_A);
    a.lop3(R_T5, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T3, Src::Reg(R_T5), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B = K_mxfp4[clen_loc, 64] & S[clen_loc, 4] (`b_row = tid>>1` in 0..63, `b_half = tid&1`) ---
    a.shf_r_u32(R_T3, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T4, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lea(R_T5, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6)); // g_slot = bx*64 + b_row
    // P4 = (g_slot < clen_loc); P5 = P4 && (b_half == 0) (scale loader! must stall 13 after P4 write!)
    a.isetp(4, IntCmp::Lt, false, R_T5, Src::Cbuf(0, PI_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(5, IntCmp::Eq, false, R_T4, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    a.mov(R_STS_B0, Src::Imm(64), Ctrl::stall(6));
    a.imad_wide(R_GB, R_T5, Src::Reg(R_STS_B0), Src::Cbuf(0, PI_K), false, Ctrl::stall(1));
    a.shf_l(R_STS_B1, R_T4, Src::Imm(3), RZ, Ctrl::stall(6)); // b_half * 8 B
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B1, 1);

    a.mov(R_STS_B0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_GS, R_T5, Src::Reg(R_STS_B0), Src::Cbuf(0, PI_S), false, Ctrl::stall(6));

    emit_swiz(&mut a, R_T5, R_T3, R_STS_B0);
    a.shf_l(R_T4, R_T4, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 B
    a.lop3(R_STS_B0, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T4, R_T4, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T3, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T3, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- LDS bases (`lane = tid & 31`, `wn = tid >> 5` in 0..3 -> 16 slots per warp, ALL 32 heads!) ---
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wn 0..3

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6)); // mi=0 at +0, mi=1 at +16*64!
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6)); // + wn * 16
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS_S = BASE_S + (wn * 16 + (lane & 10)) * 4
    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    let emit_unpack_and_sts_b = |a: &mut Sm70Asm| {
        for half in 0u8..2u8 {
            let dst4 = if half == 0 { R_WF0 } else { R_WF1 };
            emit_unpack_mxfp4_u32_to_4xf16x2_hmma(
                a,
                R_LDG_B + half,
                [R_T0, R_T1, R_T2, R_T3],
                [dst4, dst4 + 1, dst4 + 2, dst4 + 3],
                R_C_EM,
                R_C_SG,
            );
            a.prmt(dst4, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(1));
            a.prmt(dst4 + 1, R_T2, Src::Imm(0x5410), R_T3, Ctrl::stall(1));
            a.prmt(dst4 + 2, R_T0, Src::Imm(0x7632), R_T1, Ctrl::stall(1));
            a.prmt(dst4 + 3, R_T2, Src::Imm(0x7632), R_T3, Ctrl::stall(6));
        }
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(5).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 64, 1);

    a.nop(Ctrl::stall(1).with_wait(1 << 1));
    emit_add_u64_imm(&mut a, R_GB, 16, 1);
    emit_unpack_and_sts_b(&mut a);

    a.guarded(Pred::p(5), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 1);
    });

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- 4 K32 tiles (= D=128) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B8, R_S_U8, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for r in (16u8..32u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev = if k8 > 0 { 1 << 4 } else { 0 };
        let (ba, bb) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
            (R_T4, R_T5)
        };
        if k8 == 0 {
            a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
            a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(5));
            a.lds(MemSize::B128, R_A0, ba, 0, Ctrl::stall(1).with_wr(5));
        } else {
            a.lds(MemSize::B128, R_A0, ba, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
        }
        a.lds(MemSize::B128, R_A1, ba, 16 * 64, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_B0, bb, 0, Ctrl::stall(5).with_wr(5));

        for k4 in 0u8..2u8 {
            let a0 = R_A0 + k4 * 2;
            let a1 = R_A1 + k4 * 2;
            let b0 = R_B0 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
            for mi in 0u8..2u8 {
                let ar = if mi == 0 { a0 } else { a1 };
                for step in 0u8..4u8 {
                    let d = 16 + mi * 8 + step * 2;
                    let is_last = k4 == 1 && mi == 1 && step == 3;
                    let reuse = if step < 3 { 0b11 } else if mi == 0 { 0b10 } else { 0 };
                    // 2x1 tiles = 8 HMMAs per k4 -> 2 cyc/HMMA = 16 cycles spacing (matches Volta sm_70 HMMA latency!)
                    let mut c = Ctrl::stall(if is_last { 12 } else { 2 }).with_reuse(reuse);
                    if mi == 0 && step == 0 && wait_first != 0 {
                        c = c.with_wait(wait_first);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, b0, d, HmmaLayout::RowCol, c);
                }
            }
        }
    }

    for mi in 0u8..2u8 {
        for step in 0u8..4u8 {
            let ca = mi * 8 + step * 2;
            let ct = 16 + mi * 8 + step * 2;
            let sc0 = if step < 2 { R_SCOL } else { R_SCOL + 2 };
            let w = if mi == 0 && step == 0 { 1 << 4 } else { 0 };
            let last_f = mi == 1 && step == 3;
            a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(w));
            a.ffma(ca + 1, ct + 1, Src::Reg(sc0 + 1), Src::Reg(ca + 1), Ctrl::stall(if last_f { 6 } else { 1 }));
        }
    }

    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        emit_add_u64_imm(a, R_GA, 64, 3);

        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        emit_add_u64_imm(a, R_GB, 16, 3);
        emit_unpack_and_sts_b(a);
    });
    a.guarded(Pred::p(2), |a| {
        a.iadd3(R_T0, R_S_U8, Src::Imm(14), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 2));
        a.shf_l(R_T0, R_T0, Src::Imm(23), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(5).with_rd(4));
        emit_add_u64_imm(a, R_GS, 1, 3);
    });

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: Fused ReLU + W[mi, h] + 3x SHFL.BFLY(1, 4, 16) -> 16 exact slot scores/warp! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_MI: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_COL0: u8 = 22;
    const E_W0: u8 = 24;
    const E_W2: u8 = 25;
    const E_W16: u8 = 26;
    const E_W18: u8 = 27;
    const E_ACC0: u8 = 28; // col0+0
    const E_ACC1: u8 = 29; // col0+1
    const E_ACC2: u8 = 30; // col0+4
    const E_ACC3: u8 = 31; // col0+5
    const E_PTR: u8 = 32; // 32..33
    const E_T1: u8 = 34;
    const E_T2: u8 = 35;
    const E_T3: u8 = 36;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_MI, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6)); // 0..3

    // row0 = ((lane&4)<<1) | ((lane&16)>>2) | (lane&1) in 0..13
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));

    // Load W[mi, row0], W[mi, row0+2], W[mi, row0+16], W[mi, row0+18]
    a.shf_l(E_T1, E_MI, Src::Imm(5), RZ, Ctrl::stall(6)); // mi * 32
    a.iadd3(E_T1, E_T1, Src::Reg(E_ROW0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, PI_W), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, E_W0, E_PTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, E_W2, E_PTR, 8, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, E_W16, E_PTR, 64, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, E_W18, E_PTR, 72, Ctrl::stall(5).with_wr(0));

    // ReLU all 16 dot products in R0..R15 while W loads complete!
    for r in 0u8..16u8 {
        a.fmnmx(r, r, Src::Reg(RZ), true, Ctrl::stall(if r == 15 { 6 } else { 1 }));
    }
    a.nop(Ctrl::stall(5).with_wait(1 << 0));

    // Weighted sum of the 4 heads owned by this lane for each of its 4 columns:
    //   col0+0: R0*W0 + R2*W2 + R8*W16 + R10*W18 -> E_ACC0
    //   col0+1: R1*W0 + R3*W2 + R9*W16 + R11*W18 -> E_ACC1
    //   col0+4: R4*W0 + R6*W2 + R12*W16 + R14*W18 -> E_ACC2
    //   col0+5: R5*W0 + R7*W2 + R13*W16 + R15*W18 -> E_ACC3
    for &(acc, r0, r2, r16, r18) in &[
        (E_ACC0, 0u8, 2u8, 8u8, 10u8),
        (E_ACC1, 1, 3, 9, 11),
        (E_ACC2, 4, 6, 12, 14),
        (E_ACC3, 5, 7, 13, 15),
    ] {
        a.fmul(acc, r0, Src::Reg(E_W0), Ctrl::stall(6));
        a.ffma(acc, r2, Src::Reg(E_W2), Src::Reg(acc), Ctrl::stall(6));
        a.ffma(acc, r16, Src::Reg(E_W16), Src::Reg(acc), Ctrl::stall(6));
        a.ffma(acc, r18, Src::Reg(E_W18), Src::Reg(acc), Ctrl::stall(6));
    }

    // Reduce across the 8 lanes sharing identical col0 = (lane & 10) via SHFL.BFLY(1, 4, 16)!
    for delta in [1u8, 4, 16] {
        for acc in E_ACC0..=E_ACC3 {
            a.shfl_bfly(E_T1, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(E_T1), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Lanes with (lane & 21) == 0 ({0, 2, 8, 10}) hold ALL 16 exact slot sums for this warp!
    a.lop3(E_T1, E_LANE, Src::Imm(21), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, E_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // col0 = bx*64 + wn*16 + (lane & 10)
    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));

    // Out_ptr = Out_f32 + (mi * clen_loc + col0) * 4
    a.imad(E_T1, E_MI, Src::Cbuf(0, PI_CLEN), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, PI_OUT), false, Ctrl::stall(6));

    for &(acc, c_off) in &[(E_ACC0, 0u32), (E_ACC1, 1), (E_ACC2, 4), (E_ACC3, 5)] {
        a.iadd3(E_T3, E_COL0, Src::Imm(c_off), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, false, E_T3, Src::Cbuf(0, PI_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B32, E_PTR, acc, (c_off as i32) * 4, Ctrl::stall(5));
        });
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if pruned {
            "sass_indexer_score_mxfp4_hmma_pruned_sm70".to_string()
        } else {
            "sass_indexer_score_mxfp4_hmma_sm70".to_string()
        },
        code: a.finish(),
        regs: 96,
        barriers: 1,
        smem_bytes: 12_800,
        block_x: 128,
    }
}

/// PR #46 Pillar 2 (Stage 0): Build per-64-token certified Cauchy-Schwarz ball envelopes
/// (`env_mu[blk, 128]` FP32 centroid + `env_rad[blk]` exact FP32 `L2` radius = `516 B/block`, `0.66%` of FP4 KV!)
/// directly from sharded native `MXFP4` `index_k` (`ik_w[loc, 64]`, `ik_s[loc, 4]`) on Volta `sm_70`!
/// Computes centroid `env_mu[blk, 128]` AND `8` RoPE/NoPE-isolated `16`-dim subspace `L2` radii `env_rad[blk, 8]`
/// with **0 SMEM and 0 BAR.SYNC** (`8` half-warps × `16` lanes = `128` dims)!
/// Grid: `(n_new_blks, 1, 1)`, Block: `128` (`0 B` SMEM, `0` BAR).
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: `ik_w` (`u64`), `0x168`: `ik_s` (`u64`), `0x170`: `env_mu` (`[n_blks, 128]` F32),
///   `0x178`: `env_rad` (`[n_blks, 8]` F32), `0x180`: `start_blk` (`u32`), `0x184`: `clen_loc` (`u32`).
pub fn emit_ik_mxfp4_build_block_env_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_IK_W: u16 = 0x160;
    const P_IK_S: u16 = 0x168;
    const P_ENV_MU: u16 = 0x170;
    const P_ENV_RAD: u16 = 0x178;
    const P_START_BLK: u16 = 0x180;
    const P_CLEN: u16 = 0x184;

    const R_PTR: u8 = 0;    // R0..R1 (even 64-bit addr)
    const R_D: u8 = 2;      // tid_x ∈ 0..127
    const R_BLK: u8 = 3;    // start_blk + ctaid_x
    const R_J: u8 = 4;      // 0..n_valid
    const R_NVAL: u8 = 5;   // min(64, clen - blk*64)
    const R_SLOT: u8 = 6;   // blk*64 + j
    const R_MU: u8 = 7;     // centroid mu[d]
    const R_R2MAX: u8 = 8;  // max_j ||K_{j,g} - mu_g||_2^2 for 16-dim chunk g = d >> 4
    const R_BYTE_D: u8 = 9; // d >> 1
    const R_NIB_SH: u8 = 10; // (d & 1) * 4
    const R_SC_D: u8 = 11;  // d >> 5
    const R_C16384: u8 = 12; // 16384.0f32 (0x4680_0000)
    const R_HW: u8 = 13;    // 16-dim chunk id = d >> 4 ∈ 0..7
    const R_LANE16: u8 = 14; // d & 15 ∈ 0..15
    const R_S0: u8 = 15;
    const R_S1: u8 = 16;
    const R_S2: u8 = 17;
    const R_S3: u8 = 18;
    const R_S4: u8 = 19;    // peak GPR = R19 <= 45 (regs=48, Volta top-2 reserved!)

    // Helper: dequantize `K[R_SLOT, R_D]` into `R_S0` (uses `R_PTR`, `R_S0..R_S4`)
    let emit_dequant_k = |a: &mut Sm70Asm| {
        a.lea(R_S0, R_SLOT, Src::Reg(R_BYTE_D), 6, None, Ctrl::stall(6));
        a.mov(R_S1, Src::Imm(1), Ctrl::stall(6));
        a.imad_wide(R_PTR, R_S0, Src::Reg(R_S1), Src::Cbuf(0, P_IK_W), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B8, R_S2, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));

        a.lea(R_S0, R_SLOT, Src::Reg(R_SC_D), 2, None, Ctrl::stall(6).with_wait(1 << 2));
        a.imad_wide(R_PTR, R_S0, Src::Reg(R_S1), Src::Cbuf(0, P_IK_S), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B8, R_S3, R_PTR, 0, Ctrl::stall(5).with_wr(1));

        a.shf_r_u32(R_S2, RZ, Src::Reg(R_NIB_SH), R_S2, Ctrl::stall(6).with_wait(1 << 0));
        a.lop3(R_S0, R_S2, Src::Imm(8), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_S4, R_S2, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(R_S0, R_S0, Src::Imm(12), RZ, Ctrl::stall(1));
        a.shf_l(R_S4, R_S4, Src::Imm(9), RZ, Ctrl::stall(6));
        a.lop3(R_S0, R_S0, Src::Reg(R_S4), RZ, 0xFC, Ctrl::stall(6));
        a.hadd2_f32_from_f16(R_S0, R_S0, false, Ctrl::stall(8));
        a.fmul(R_S0, R_S0, Src::Reg(R_C16384), Ctrl::stall(6));
        a.shf_l(R_S3, R_S3, Src::Imm(23), RZ, Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_S0, R_S0, Src::Reg(R_S3), Ctrl::stall(6));
    };

    a.shfl_war();
    a.s2r(R_D, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BLK, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.iadd3(R_BLK, R_BLK, Src::Cbuf(0, P_START_BLK), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 1));

    // CTA-uniform `n_valid = min(64, max(0, clen - blk * 64))`
    a.shf_l(R_S0, R_BLK, Src::Imm(6), RZ, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_S0, Src::Cbuf(0, P_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));
    a.lop3(R_S0, R_S0, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_S0, R_S0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -blk*64
    a.iadd3(R_NVAL, R_S0, Src::Cbuf(0, P_CLEN), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, false, R_NVAL, Src::Imm(64), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_S1, Src::Imm(64), Ctrl::stall(6));
    a.sel(R_NVAL, R_S1, Src::Reg(R_NVAL), Pred::p(0), Ctrl::stall(6));

    a.shf_r_u32(R_BYTE_D, RZ, Src::Imm(1), R_D, Ctrl::stall(1).with_wait(1 << 0));
    a.lop3(R_NIB_SH, R_D, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_SC_D, RZ, Src::Imm(5), R_D, Ctrl::stall(1));
    a.shf_r_u32(R_HW, RZ, Src::Imm(4), R_D, Ctrl::stall(1));
    a.lop3(R_LANE16, R_D, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_NIB_SH, R_NIB_SH, Src::Imm(2), RZ, Ctrl::stall(1));
    a.mov(R_C16384, Src::Imm(0x4680_0000), Ctrl::stall(1));

    // Pass 1: compute centroid `mu[d] = (1 / n_valid) * sum_j K[j, d]`
    a.mov(R_MU, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_p1 = a.label();
    let lbl_p1_done = a.label();
    a.bind(lbl_p1);
    a.isetp(0, IntCmp::Ge, false, R_J, Src::Reg(R_NVAL), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p1_done, Ctrl::stall(5));
    a.lea(R_SLOT, R_BLK, Src::Reg(R_J), 6, None, Ctrl::stall(6));
    emit_dequant_k(&mut a);
    a.fadd(R_MU, R_MU, Src::Reg(R_S0), Ctrl::stall(6));
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_p1, Ctrl::stall(5));

    a.bind(lbl_p1_done);
    a.i2f_u32(R_S0, Src::Reg(R_NVAL), Ctrl::stall(5).with_wr(0));
    a.mufu_rcp(R_S1, R_S0, Ctrl::stall(5).with_wr(1).with_wait(1 << 0));
    a.fmul(R_MU, R_MU, Src::Reg(R_S1), Ctrl::stall(6).with_wait(1 << 1));

    // Store centroid `env_mu[blk * 128 + d]`
    a.lea(R_S0, R_BLK, Src::Reg(R_D), 7, None, Ctrl::stall(6));
    a.mov(R_S1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_S0, Src::Reg(R_S1), Src::Cbuf(0, P_ENV_MU), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_MU, 0, Ctrl::stall(5));

    // Pass 2: compute exact `r2_max[hw] = max_{j < n_valid} sum_{d in 16*hw..+16} (K[j, d] - mu[d])^2` (0 BAR, 0 SMEM!)
    a.mov(R_R2MAX, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_p2 = a.label();
    let lbl_p2_done = a.label();
    a.bind(lbl_p2);
    a.isetp(0, IntCmp::Ge, false, R_J, Src::Reg(R_NVAL), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p2_done, Ctrl::stall(5));
    a.lea(R_SLOT, R_BLK, Src::Reg(R_J), 6, None, Ctrl::stall(6));
    emit_dequant_k(&mut a);
    a.fsub(R_S0, R_S0, R_MU, Ctrl::stall(6));
    a.fmul(R_S0, R_S0, Src::Reg(R_S0), Ctrl::stall(6));
    // Half-warp reduction `[8, 4, 2, 1]` stays 100% inside each 16-dim chunk!
    for mask in [8u8, 4, 2, 1] {
        a.shfl_bfly(R_S1, R_S0, mask, Ctrl::stall(5).with_wr(0));
        a.fadd(R_S0, R_S0, Src::Reg(R_S1), Ctrl::stall(6).with_wait(1 << 0));
    }
    a.fmnmx(R_R2MAX, R_R2MAX, Src::Reg(R_S0), true, Ctrl::stall(6));
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_p2, Ctrl::stall(5));

    a.bind(lbl_p2_done);
    // Lane 0 of each 16-thread half-warp writes `env_rad[blk * 8 + hw] = sqrt(r2_max[hw]) * 1.0001 + 1e-5`!
    a.isetp(0, IntCmp::Eq, false, R_LANE16, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));
    a.mufu_sqrt(R_S0, R_R2MAX, Ctrl::stall(5).with_wr(0));
    a.mov(R_S1, Src::Imm(0x3F80_0347), Ctrl::stall(1)); // 1.0001f32
    a.mov(R_S2, Src::Imm(0x3727_C5AC), Ctrl::stall(6)); // 1e-5f32
    a.ffma(R_S0, R_S0, Src::Reg(R_S1), Src::Reg(R_S2), Ctrl::stall(6).with_wait(1 << 0));
    a.lea(R_S2, R_BLK, Src::Reg(R_HW), 3, None, Ctrl::stall(6)); // blk * 8 + hw
    a.mov(R_S1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_S2, Src::Reg(R_S1), Src::Cbuf(0, P_ENV_RAD), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_S0, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_ik_mxfp4_build_block_env_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// PR #46 Pillar 2 (Stage 1): 8-Chunk Split Certified Cauchy-Schwarz Ball Upper Bound Scorer (`64×` fewer elements!).
/// Grid: `(n_blks, cm, 1)`, Block: `128` (`4` warps × `8` heads/warp; `32` lanes = `8` chunks × `4` lanes × `4` dims!).
/// Loads `env_mu[blk, lane*4..+4]` (`1× LDG.E.128`) + chunk radius `env_rad[blk, lane>>2]` ONCE and reuses across 8 heads!
/// Matches `dyalith_kv::kv_store::cert_dsa_block_upper_bound` (`0` false negatives for any signs of `Q` & `W`!).
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///   `0x160`: `Q_f16` (`[cm, 32, 128]`), `0x168`: `W_f32` (`[cm, 32]`),
///   `0x170`: `env_mu` (`[n_blks, 128]` F32), `0x178`: `env_rad` (`[n_blks, 8]` F32),
///   `0x180`: `ub_out` (`[cm, n_blks]` F32), `0x188`: `n_blks` (`u32`).
pub fn emit_indexer_stage1_block_bound_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_Q: u16 = 0x160;
    const P_W: u16 = 0x168;
    const P_ENV_MU: u16 = 0x170;
    const P_ENV_RAD: u16 = 0x178;
    const P_UB: u16 = 0x180;
    const P_NBLKS: u16 = 0x188;

    const R_KMU: u8 = 0;    // R0..R3 (4-aligned LDG.E.128)
    const R_QRAW: u8 = 4;   // R4..R5 (2-aligned LDG.E.64 = 4x FP16)
    const R_PTR: u8 = 6;    // R6..R7 (even 64-bit addr)
    const R_RAD: u8 = 8;    // per-16-dim-chunk L2 radius R_{b, lane>>2}
    const R_TID: u8 = 9;
    const R_BX: u8 = 10;
    const R_MI: u8 = 11;
    const R_WARP: u8 = 12;
    const R_LANE: u8 = 13;
    const R_H: u8 = 14;
    const R_HI: u8 = 15;
    const R_WACC: u8 = 16;  // per-warp accumulated upper bound across 8 heads
    const R_DMU: u8 = 17;   // dot(Q_h, mu)
    const R_QN2: u8 = 18;   // chunk ||Q_{h,g}||_2^2 -> chunk margin -> total margin
    const R_QF: u8 = 19;
    const R_WH: u8 = 20;
    const R_S0: u8 = 21;
    const R_S1: u8 = 22;
    const R_S2: u8 = 23;
    const R_S3: u8 = 24;    // peak GPR = R24 <= 45 (regs=48, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_MI, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // CTA-uniform guard `bx < n_blks` so all 128 threads reach `bar_sync` cleanly!
    a.isetp(0, IntCmp::Lt, false, R_BX, Src::Cbuf(0, P_NBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 1));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(1).with_wait(1 << 0));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));

    // Load `env_mu[bx, lane*4..+4]` (`1× LDG.E.128`) and `env_rad[bx, lane>>2]` (`1× LDG.E.32`) ONCE for all 8 heads!
    a.shf_l(R_S0, R_BX, Src::Imm(7), RZ, Ctrl::stall(6)); // bx * 128
    a.shf_l(R_S1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6)); // lane * 4
    a.iadd3(R_S0, R_S0, Src::Reg(R_S1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_S2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_S0, Src::Reg(R_S2), Src::Cbuf(0, P_ENV_MU), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_KMU, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));
    a.shf_r_u32(R_S1, RZ, Src::Imm(2), R_LANE, Ctrl::stall(6).with_wait(1 << 2)); // chunk g = lane >> 2 ∈ 0..7
    a.lea(R_S0, R_BX, Src::Reg(R_S1), 3, None, Ctrl::stall(6)); // bx * 8 + g
    a.imad_wide(R_PTR, R_S0, Src::Reg(R_S2), Src::Cbuf(0, P_ENV_RAD), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_RAD, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    // Loop `hi = 0..8`: `h = warp * 8 + hi`
    a.mov(R_WACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_HI, Src::Reg(RZ), Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait(0b111)); // wait KMU, RAD, MI

    let lbl_h_loop = a.label();
    let lbl_h_done = a.label();
    a.bind(lbl_h_loop);
    a.isetp(0, IntCmp::Ge, false, R_HI, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_h_done, Ctrl::stall(5));

    // h = warp * 8 + hi; q_row = mi * 32 + h
    a.lea(R_H, R_WARP, Src::Reg(R_HI), 3, None, Ctrl::stall(6));
    a.lea(R_S0, R_MI, Src::Reg(R_H), 5, None, Ctrl::stall(6)); // mi*32 + h
    a.mov(R_S2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_S0, Src::Reg(R_S2), Src::Cbuf(0, P_W), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_WH, R_PTR, 0, Ctrl::stall(5).with_wr(0).with_rd(2));

    a.shf_l(R_S1, R_LANE, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lea(R_S1, R_S0, Src::Reg(R_S1), 7, None, Ctrl::stall(6).with_wait(1 << 2));
    a.mov(R_S2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_S1, Src::Reg(R_S2), Src::Cbuf(0, P_Q), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B64, R_QRAW, R_PTR, 0, Ctrl::stall(5).with_wr(1));

    a.mov(R_DMU, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_QN2, Src::Reg(RZ), Ctrl::stall(6));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    for lane_d in 0u8..4u8 {
        let q_word = R_QRAW + (lane_d >> 1);
        let hi_half = (lane_d & 1) != 0;
        a.hadd2_f32_from_f16(R_QF, q_word, hi_half, Ctrl::stall(8));
        a.ffma(R_DMU, R_QF, Src::Reg(R_KMU + lane_d), Src::Reg(R_DMU), Ctrl::stall(6));
        a.ffma(R_QN2, R_QF, Src::Reg(R_QF), Src::Reg(R_QN2), Ctrl::stall(6));
    }

    // Step 1: 4-lane (`16`-dim chunk) reduction of `R_DMU` and `R_QN2` (`mask = 2, 1`)!
    for mask in [2u8, 1] {
        a.shfl_bfly(R_S0, R_DMU, mask, Ctrl::stall(5).with_wr(1));
        a.fadd(R_DMU, R_DMU, Src::Reg(R_S0), Ctrl::stall(6).with_wait(1 << 1));
        a.shfl_bfly(R_S1, R_QN2, mask, Ctrl::stall(5).with_wr(2));
        a.fadd(R_QN2, R_QN2, Src::Reg(R_S1), Ctrl::stall(6).with_wait(1 << 2));
    }
    // Step 2: Per-chunk Cauchy-Schwarz margin `margin_g = sqrt(||Q_{h,g}||_2^2) * R_{b,g}`!
    a.mufu_sqrt(R_S1, R_QN2, Ctrl::stall(5).with_wr(1));
    a.fmul(R_QN2, R_S1, Src::Reg(R_RAD), Ctrl::stall(6).with_wait(1 << 1));
    // Step 3: Cross-chunk 8-way hypercube sum (`mask = 16, 8, 4`) -> `dot(Q_h, mu)` and `sum_g margin_g`!
    for mask in [16u8, 8, 4] {
        a.shfl_bfly(R_S0, R_DMU, mask, Ctrl::stall(5).with_wr(1));
        a.fadd(R_DMU, R_DMU, Src::Reg(R_S0), Ctrl::stall(6).with_wait(1 << 1));
        a.shfl_bfly(R_S1, R_QN2, mask, Ctrl::stall(5).with_wr(2));
        a.fadd(R_QN2, R_QN2, Src::Reg(R_S1), Ctrl::stall(6).with_wait(1 << 2));
    }

    // `dot_ub = dot_mu + margin`, `dot_lb = dot_mu - margin`!
    a.fadd(R_S2, R_DMU, Src::Reg(R_QN2), Ctrl::stall(6)); // dot_ub
    a.fsub(R_S3, R_DMU, R_QN2, Ctrl::stall(6));           // dot_lb
    a.fmnmx(R_S2, R_S2, Src::Reg(RZ), true, Ctrl::stall(6).with_wait(1 << 0)); // wait R_WH
    a.fmnmx(R_S3, R_S3, Src::Reg(RZ), true, Ctrl::stall(6));
    a.fsetp(0, FloatCmp::OrdGe, R_WH, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_S0, R_S2, Src::Reg(R_S3), Pred::p(0), Ctrl::stall(6));
    a.ffma(R_WACC, R_WH, Src::Reg(R_S0), Src::Reg(R_WACC), Ctrl::stall(6));

    a.iadd3(R_HI, R_HI, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_h_loop, Ctrl::stall(5));

    a.bind(lbl_h_done);
    // Lane 0 of each of the 4 warps writes `R_WACC` to `SMEM[warp * 4]`
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_S0, R_WARP, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_S0, R_WACC, 0, Ctrl::stall(5));
    });
    a.bar_sync(Ctrl::stall(5));

    // Thread 0 sums 4 warps, adds conservative FMA cushion `|ub| * 1e-4 + 1e-4`, and stores `ub_out[mi * n_blks + bx]`!
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.lds(MemSize::B32, R_S0, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_S1, RZ, 4, Ctrl::stall(1).with_wr(1));
    a.lds(MemSize::B32, R_S2, RZ, 8, Ctrl::stall(1).with_wr(2));
    a.lds(MemSize::B32, R_S3, RZ, 12, Ctrl::stall(5).with_wr(3));
    a.fadd(R_S0, R_S0, Src::Reg(R_S1), Ctrl::stall(1).with_wait(0b0011));
    a.fadd(R_S2, R_S2, Src::Reg(R_S3), Ctrl::stall(6).with_wait(0b1100));
    a.fadd(R_WACC, R_S0, Src::Reg(R_S2), Ctrl::stall(6));

    // Conservative FMA rounding cushion: `ub = ub + |ub| * 1e-4 + 1e-4` (`1e-4f32 = 0x38D1_B717`)
    a.lop3(R_S0, R_WACC, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.mov(R_S1, Src::Imm(0x38D1_B717), Ctrl::stall(6));
    a.ffma(R_S0, R_S0, Src::Reg(R_S1), Src::Reg(R_S1), Ctrl::stall(6));
    a.fadd(R_WACC, R_WACC, Src::Reg(R_S0), Ctrl::stall(6));

    a.imad(R_S0, R_MI, Src::Cbuf(0, P_NBLKS), Src::Reg(R_BX), false, Ctrl::stall(6));
    a.mov(R_S1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_S0, Src::Reg(R_S1), Src::Cbuf(0, P_UB), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_WACC, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_indexer_stage1_block_bound_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 16,
        block_x: 128,
    }
}

/// Pure-Rust Volta `sm_70` `HMMA.884` Tensor Core FP16 Indexer Score Kernel (`4` query tokens × `8` heads × `64` slots/CTA)!
///
/// Replaces the scalar `HMUL2` `sass_indexer_score_sm70` during long-context FP16 KV prefill (~30× faster!):
/// Computes `Out_f32[m, slot] = sum_{h=0..7} relu(Q_f16[m, h, 0..128] · K_f16[slot, 0..128]) * W_f32[m, h]`.
/// Packs `4` consecutive query tokens (`4 × 8 = 32` Q rows) into ONE `32 × 64 × 128` `HMMA.884` tile (4× fewer K loads!).
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: Q_f16 (`[M, 8, 128]` FP16)
///   `0x168`: K_f16 (`[clen, 128]` FP16)
///   `0x170`: W_f32 (`[M, 8]` FP32)
///   `0x178`: Out_f32 (`[M, clen]` FP32)
///   `0x180`: clen (`u32`)
///   `0x184`: M (`u32`)
/// Launch: `block = 128` (`4` warps), `grid = ((clen + 63) / 64, (M + 3) / 4, 1)`, `smem = 12,288 B`, `regs = 80`.
pub fn emit_indexer_score_fp16_hmma_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PI_Q: u16 = 0x160;
    const PI_K: u16 = 0x168;
    const PI_W: u16 = 0x170;
    const PI_OUT: u16 = 0x178;
    const PI_CLEN: u16 = 0x180;
    const PI_M: u16 = 0x184;

    // C_acc: R0..R15 (direct HMMA accumulation — zero scales, zero C_tmp!)
    const R_A0: u8 = 16; // 16..19
    const R_A1: u8 = 20; // 20..23
    const R_B0: u8 = 24; // 24..27
    const R_LDG_A: u8 = 28; // 28..31
    const R_LDG_B0: u8 = 32; // 32..35
    const R_LDG_B1: u8 = 36; // 36..39
    const R_GA: u8 = 40; // 40..41
    const R_GB: u8 = 42; // 42..43
    const R_STS_A: u8 = 44;
    const R_STS_B0: u8 = 45;
    const R_STS_B1: u8 = 46;
    const R_LDS_A: u8 = 47;
    const R_LDS_B: u8 = 48;
    const R_KTILES: u8 = 49;
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_T2: u8 = 52;
    const R_T3: u8 = 53;
    const R_T4: u8 = 54;
    const R_T5: u8 = 55;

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
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx = slot_tile
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // by = query_quad (by*4 + 0..3)

    a.mov(R_KTILES, Src::Imm(4), Ctrl::stall(1)); // K = 128 = 4 * 32
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A..R_LDG_B1 + 4).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // --- Global A = Q[by*4 + (a_row >> 3), a_row & 7, 0..128] FP16 ---
    a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T0, Ctrl::stall(1).with_wait(0b111)); // a_row 0..31
    a.lop3(R_T4, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_l(R_T4, R_T4, Src::Imm(4), RZ, Ctrl::stall(1)); // a_col_bytes = (tid&3)*16
    a.shf_r_u32(R_T5, RZ, Src::Imm(3), R_T3, Ctrl::stall(6)); // q_sub = a_row >> 3 (0..3)
    a.lea(R_T5, R_T2, Src::Reg(R_T5), 2, None, Ctrl::stall(6)); // q_idx = by*4 + q_sub
    // P3 = (q_idx < M)
    a.isetp(3, IntCmp::Lt, false, R_T5, Src::Cbuf(0, PI_M), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T5, R_T2, Src::Imm(5), RZ, Ctrl::stall(6)); // by * 32
    a.iadd3(R_T5, R_T5, Src::Reg(R_T3), Src::Reg(RZ), None, Ctrl::stall(6)); // global Q row
    a.mov(R_STS_A, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GA, R_T5, Src::Reg(R_STS_A), Src::Cbuf(0, PI_Q), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_T4, 1);

    emit_swiz(&mut a, R_T5, R_T3, R_STS_A);
    a.lop3(R_T5, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T3, Src::Reg(R_T5), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B = K_f16[bx*64 + b_row, 0..128] FP16 (`b_row = tid>>1`, `b_half = tid&1` -> 32 B = 2x LDG.128!) ---
    a.shf_r_u32(R_T3, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T4, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lea(R_T5, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6)); // g_slot = bx*64 + b_row
    // P4 = (g_slot < clen)
    a.isetp(4, IntCmp::Lt, false, R_T5, Src::Cbuf(0, PI_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_STS_B0, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GB, R_T5, Src::Reg(R_STS_B0), Src::Cbuf(0, PI_K), false, Ctrl::stall(1));
    a.shf_l(R_STS_B1, R_T4, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 B
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B1, 1);

    emit_swiz(&mut a, R_T5, R_T3, R_STS_B0);
    a.shf_l(R_T4, R_T4, Src::Imm(5), RZ, Ctrl::stall(6)); // b_half * 32 B
    a.lop3(R_STS_B0, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T4, R_T4, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T3, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T3, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- LDS bases (identical to indexer_mxfp4_hmma!) ---
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wn 0..3

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue ---
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(5).with_wr(1));
    });
    a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 64, 1);
    a.sts(MemSize::B128, R_STS_B0, R_LDG_B0, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
    a.sts(MemSize::B128, R_STS_B1, R_LDG_B1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GB, 64, 1);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- 4 K32 tiles (= D=128) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(3), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(1).with_wr(1));
    });

    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev = if k8 > 0 { 1 << 4 } else { 0 };
        let (ba, bb) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
            (R_T4, R_T5)
        };
        a.lds(MemSize::B128, R_A0, ba, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
        a.lds(MemSize::B128, R_A1, ba, 16 * 64, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_B0, bb, 0, Ctrl::stall(5).with_wr(5));

        for k4 in 0u8..2u8 {
            let a0 = R_A0 + k4 * 2;
            let a1 = R_A1 + k4 * 2;
            let b0 = R_B0 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
            for mi in 0u8..2u8 {
                let ar = if mi == 0 { a0 } else { a1 };
                for step in 0u8..4u8 {
                    let d = mi * 8 + step * 2;
                    let is_last = k4 == 1 && mi == 1 && step == 3;
                    let reuse = if step < 3 { 0b11 } else if mi == 0 { 0b10 } else { 0 };
                    let mut c = Ctrl::stall(if is_last { 12 } else { 2 }).with_reuse(reuse);
                    if mi == 0 && step == 0 && wait_first != 0 {
                        c = c.with_wait(wait_first);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, b0, d, HmmaLayout::RowCol, c);
                }
            }
        }
    }

    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        emit_add_u64_imm(a, R_GA, 64, 5);
        a.sts(MemSize::B128, R_STS_B0, R_LDG_B0, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_LDG_B1, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GB, 64, 5);
    });

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: 4 query tokens (8 heads each) via 2x SHFL.BFLY(1, 16)! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_COL0: u8 = 22;
    const E_QLO: u8 = 23;
    const E_QHI: u8 = 24;
    const E_W0: u8 = 25;
    const E_W2: u8 = 26;
    const E_W16: u8 = 27;
    const E_W18: u8 = 28;
    const E_LO0: u8 = 30; // 30..33 (q_lo cols 0,1,4,5)
    const E_HI0: u8 = 34; // 34..37 (q_hi cols 0,1,4,5)
    const E_PTR: u8 = 38; // 38..39
    const E_PTR2: u8 = 40; // 40..41
    const E_T1: u8 = 42;
    const E_T2: u8 = 43;
    const E_T3: u8 = 44;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));

    // row0 = ((lane&4)<<1) | ((lane&16)>>2) | (lane&1)
    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));

    // q_lo = by*4 + ((lane>>2)&1), q_hi = q_lo + 2
    a.shf_r_u32(E_T1, RZ, Src::Imm(2), E_LANE, Ctrl::stall(6));
    a.lop3(E_T1, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_QLO, E_BY, Src::Reg(E_T1), 2, None, Ctrl::stall(6));
    a.iadd3(E_QHI, E_QLO, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, E_QLO, Src::Cbuf(0, PI_M), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, E_QHI, Src::Cbuf(0, PI_M), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.mov(E_W0, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(E_W2, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(E_W16, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(E_W18, Src::Reg(RZ), Ctrl::stall(1));

    // W[by*4 + 0..4, 0..8]: flat index = by*32 + row0
    a.shf_l(E_T1, E_BY, Src::Imm(5), RZ, Ctrl::stall(6));
    a.iadd3(E_T1, E_T1, Src::Reg(E_ROW0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, PI_W), false, Ctrl::stall(6));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B32, E_W0, E_PTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, E_W2, E_PTR, 8, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B32, E_W16, E_PTR, 64, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, E_W18, E_PTR, 72, Ctrl::stall(5).with_wr(0));
    });

    for r in 0u8..16u8 {
        a.fmnmx(r, r, Src::Reg(RZ), true, Ctrl::stall(if r == 15 { 6 } else { 1 }));
    }
    a.nop(Ctrl::stall(5).with_wait(1 << 0));

    for &(lo_acc, hi_acc, r0, r2, r16, r18) in &[
        (E_LO0, E_HI0, 0u8, 2u8, 8u8, 10u8),
        (E_LO0 + 1, E_HI0 + 1, 1, 3, 9, 11),
        (E_LO0 + 2, E_HI0 + 2, 4, 6, 12, 14),
        (E_LO0 + 3, E_HI0 + 3, 5, 7, 13, 15),
    ] {
        a.fmul(lo_acc, r0, Src::Reg(E_W0), Ctrl::stall(1));
        a.fmul(hi_acc, r16, Src::Reg(E_W16), Ctrl::stall(6));
        a.ffma(lo_acc, r2, Src::Reg(E_W2), Src::Reg(lo_acc), Ctrl::stall(1));
        a.ffma(hi_acc, r18, Src::Reg(E_W18), Src::Reg(hi_acc), Ctrl::stall(6));
    }

    // Reduce across 4 lanes sharing (lane & 4) and (lane & 10) -> SHFL.BFLY(1) and SHFL.BFLY(16)!
    for delta in [1u8, 16] {
        for acc in E_LO0..=E_HI0 + 3 {
            a.shfl_bfly(E_T1, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(E_T1), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Lanes with (lane & 17) == 0 ({0,2,4,6,8,10,12,14}) store q_lo and q_hi!
    a.lop3(E_T1, E_LANE, Src::Imm(17), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, E_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));

    a.imad(E_T1, E_QLO, Src::Cbuf(0, PI_CLEN), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.imad(E_T3, E_QHI, Src::Cbuf(0, PI_CLEN), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, PI_OUT), false, Ctrl::stall(1));
    a.imad_wide(E_PTR2, E_T3, Src::Reg(E_T2), Src::Cbuf(0, PI_OUT), false, Ctrl::stall(6));

    for &(lo_acc, hi_acc, c_off) in &[
        (E_LO0, E_HI0, 0u32),
        (E_LO0 + 1, E_HI0 + 1, 1),
        (E_LO0 + 2, E_HI0 + 2, 4),
        (E_LO0 + 3, E_HI0 + 3, 5),
    ] {
        a.iadd3(E_T3, E_COL0, Src::Imm(c_off), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, false, E_T3, Src::Cbuf(0, PI_CLEN), Pred::p(2), PredOp::And, Ctrl::stall(1));
        a.isetp(4, IntCmp::Lt, false, E_T3, Src::Cbuf(0, PI_CLEN), Pred::p(3), PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B32, E_PTR, lo_acc, (c_off as i32) * 4, Ctrl::stall(1));
        });
        a.guarded(Pred::p(4), |a| {
            a.stg_e(MemSize::B32, E_PTR2, hi_acc, (c_off as i32) * 4, Ctrl::stall(5));
        });
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_indexer_score_fp16_hmma_sm70".to_string(),
        code: a.finish(),
        regs: 80,
        barriers: 1,
        smem_bytes: 12_288,
        block_x: 128,
    }
}

/// Pure-Rust Volta `sm_70` `HMMA.884` 32-Head Exact FP16 Indexer Score Kernel (`1` query × `32` heads × `64` slots/CTA)!
///
/// Computes exact FP32 `Out_f32[m, slot] = sum_{h=0..31} relu(Q_f16[m, h, 0..128] · K_f16[slot, 0..128]) * W_f32[m, h]`.
/// Enables Way B time-sharded exact-FP16 prefill indexing (`4×` fewer HBM2 reads per GPU, `0` BF16 truncation,
/// followed directly by `sass_topk512_f32_rows_sm70` in VRAM -> `28×` less PCIe traffic & `80×` less CPU work at 256K!).
/// Param buffer (`c[0][0x160..0x184]`, 36 bytes):
///   `0x160`: Q_f16    (`[M, 32, 128]` FP16)
///   `0x168`: K_f16    (`[clen_loc, 128]` FP16)
///   `0x170`: W_f32    (`[M, 32]` FP32)
///   `0x178`: Out_f32  (`[M, clen_loc]` FP32)
///   `0x180`: clen_loc (`u32`)
/// Launch: `block = 128` (`4` warps), `grid = ((clen_loc + 63) / 64, M, 1)`, `smem = 12,288 B`, `regs = 80`.
pub fn emit_indexer_score_fp16_hmma_32h_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PI_Q: u16 = 0x160;
    const PI_K: u16 = 0x168;
    const PI_W: u16 = 0x170;
    const PI_OUT: u16 = 0x178;
    const PI_CLEN: u16 = 0x180;

    // C_acc: R0..R15 (direct HMMA accumulation)
    const R_A0: u8 = 16; // 16..19
    const R_A1: u8 = 20; // 20..23
    const R_B0: u8 = 24; // 24..27
    const R_LDG_A: u8 = 28; // 28..31
    const R_LDG_B0: u8 = 32; // 32..35
    const R_LDG_B1: u8 = 36; // 36..39
    const R_GA: u8 = 40; // 40..41
    const R_GB: u8 = 42; // 42..43
    const R_STS_A: u8 = 44;
    const R_STS_B0: u8 = 45;
    const R_STS_B1: u8 = 46;
    const R_LDS_A: u8 = 47;
    const R_LDS_B: u8 = 48;
    const R_KTILES: u8 = 49;
    const R_T0: u8 = 50;
    const R_T1: u8 = 51;
    const R_T2: u8 = 52;
    const R_T3: u8 = 53;
    const R_T4: u8 = 54;
    const R_T5: u8 = 55;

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
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1)); // bx = slot_tile
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2)); // by = mi (0..M-1)

    a.mov(R_KTILES, Src::Imm(4), Ctrl::stall(1)); // K = 128 = 4 * 32
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    for r in (R_LDG_A..R_LDG_B1 + 4).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    // --- Global A = Q[mi, 0..32, 0..128] FP16 (all 32 rows valid!) ---
    a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_T0, Ctrl::stall(1).with_wait(0b111)); // a_row 0..31
    a.lop3(R_T4, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // tid & 3
    a.shf_l(R_T4, R_T4, Src::Imm(4), RZ, Ctrl::stall(1)); // a_col_bytes = (tid&3)*16
    a.shf_l(R_T5, R_T2, Src::Imm(5), RZ, Ctrl::stall(6)); // mi * 32
    a.iadd3(R_T5, R_T5, Src::Reg(R_T3), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_STS_A, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GA, R_T5, Src::Reg(R_STS_A), Src::Cbuf(0, PI_Q), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_T4, 1);

    emit_swiz(&mut a, R_T5, R_T3, R_STS_A);
    a.lop3(R_T5, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_T3, Src::Reg(R_T5), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Global B = K_f16[bx*64 + b_row, 0..128] FP16 ---
    a.shf_r_u32(R_T3, RZ, Src::Imm(1), R_T0, Ctrl::stall(1)); // b_row 0..63
    a.lop3(R_T4, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half 0..1
    a.lea(R_T5, R_T1, Src::Reg(R_T3), 6, None, Ctrl::stall(6)); // g_slot = bx*64 + b_row
    a.isetp(4, IntCmp::Lt, false, R_T5, Src::Cbuf(0, PI_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_STS_B0, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GB, R_T5, Src::Reg(R_STS_B0), Src::Cbuf(0, PI_K), false, Ctrl::stall(1));
    a.shf_l(R_STS_B1, R_T4, Src::Imm(5), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GB, R_GB, R_STS_B1, 1);

    emit_swiz(&mut a, R_T5, R_T3, R_STS_B0);
    a.shf_l(R_T4, R_T4, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_STS_B0, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T4, R_T4, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T4, Src::Reg(R_T5), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T3, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T3, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- LDS bases ---
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(5).with_wr(1));
    });
    a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 64, 1);
    a.sts(MemSize::B128, R_STS_B0, R_LDG_B0, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
    a.sts(MemSize::B128, R_STS_B1, R_LDG_B1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GB, 64, 1);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- 4 K32 tiles (= D=128) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_B0, R_GB, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B128, R_LDG_B1, R_GB, 16, Ctrl::stall(1).with_wr(1));
    });

    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev = if k8 > 0 { 1 << 4 } else { 0 };
        let (ba, bb) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(6));
            (R_T4, R_T5)
        };
        a.lds(MemSize::B128, R_A0, ba, 0, Ctrl::stall(1).with_wr(5).with_wait(wait_prev));
        a.lds(MemSize::B128, R_A1, ba, 16 * 64, Ctrl::stall(1).with_wr(5));
        a.lds(MemSize::B128, R_B0, bb, 0, Ctrl::stall(5).with_wr(5));

        for k4 in 0u8..2u8 {
            let a0 = R_A0 + k4 * 2;
            let a1 = R_A1 + k4 * 2;
            let b0 = R_B0 + k4 * 2;
            let wait_first = if k4 == 0 { 1 << 5 } else { 0 };
            for mi in 0u8..2u8 {
                let ar = if mi == 0 { a0 } else { a1 };
                for step in 0u8..4u8 {
                    let d = mi * 8 + step * 2;
                    let is_last = k4 == 1 && mi == 1 && step == 3;
                    let reuse = if step < 3 { 0b11 } else if mi == 0 { 0b10 } else { 0 };
                    let mut c = Ctrl::stall(if is_last { 12 } else { 2 }).with_reuse(reuse);
                    if mi == 0 && step == 0 && wait_first != 0 {
                        c = c.with_wait(wait_first);
                    }
                    if is_last {
                        c = c.with_wr(4);
                    }
                    a.hmma_884(step, d, ar, b0, d, HmmaLayout::RowCol, c);
                }
            }
        }
    }

    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B128, R_STS_A, R_LDG_A, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        emit_add_u64_imm(a, R_GA, 64, 5);
        a.sts(MemSize::B128, R_STS_B0, R_LDG_B0, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_LDG_B1, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GB, 64, 5);
    });

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    // --- Epilogue: Fused ReLU + W[mi, 0..32] + 3x SHFL.BFLY(1, 4, 16) -> 16 exact slot scores/warp! ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_MI: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_COL0: u8 = 22;
    const E_W0: u8 = 24;
    const E_W2: u8 = 25;
    const E_W16: u8 = 26;
    const E_W18: u8 = 27;
    const E_ACC0: u8 = 28;
    const E_ACC1: u8 = 29;
    const E_ACC2: u8 = 30;
    const E_ACC3: u8 = 31;
    const E_PTR: u8 = 32; // 32..33
    const E_T1: u8 = 34;
    const E_T2: u8 = 35;
    const E_T3: u8 = 36;

    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_MI, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(E_WN, RZ, Src::Imm(5), E_TID, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));

    a.shf_l(E_T1, E_MI, Src::Imm(5), RZ, Ctrl::stall(6));
    a.iadd3(E_T1, E_T1, Src::Reg(E_ROW0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, PI_W), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, E_W0, E_PTR, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, E_W2, E_PTR, 8, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, E_W16, E_PTR, 64, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, E_W18, E_PTR, 72, Ctrl::stall(5).with_wr(0));

    for r in 0u8..16u8 {
        a.fmnmx(r, r, Src::Reg(RZ), true, Ctrl::stall(if r == 15 { 6 } else { 1 }));
    }
    a.nop(Ctrl::stall(5).with_wait(1 << 0));

    for &(acc, r0, r2, r16, r18) in &[
        (E_ACC0, 0u8, 2u8, 8u8, 10u8),
        (E_ACC1, 1, 3, 9, 11),
        (E_ACC2, 4, 6, 12, 14),
        (E_ACC3, 5, 7, 13, 15),
    ] {
        a.fmul(acc, r0, Src::Reg(E_W0), Ctrl::stall(6));
        a.ffma(acc, r2, Src::Reg(E_W2), Src::Reg(acc), Ctrl::stall(6));
        a.ffma(acc, r16, Src::Reg(E_W16), Src::Reg(acc), Ctrl::stall(6));
        a.ffma(acc, r18, Src::Reg(E_W18), Src::Reg(acc), Ctrl::stall(6));
    }

    for delta in [1u8, 4, 16] {
        for acc in E_ACC0..=E_ACC3 {
            a.shfl_bfly(E_T1, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(E_T1), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    a.lop3(E_T1, E_LANE, Src::Imm(21), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, E_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));

    a.imad(E_T1, E_MI, Src::Cbuf(0, PI_CLEN), Src::Reg(E_COL0), false, Ctrl::stall(6));
    a.mov(E_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(E_PTR, E_T1, Src::Reg(E_T2), Src::Cbuf(0, PI_OUT), false, Ctrl::stall(6));

    for &(acc, c_off) in &[(E_ACC0, 0u32), (E_ACC1, 1), (E_ACC2, 4), (E_ACC3, 5)] {
        a.iadd3(E_T3, E_COL0, Src::Imm(c_off), Src::Reg(RZ), None, Ctrl::stall(6));
        a.isetp(1, IntCmp::Lt, false, E_T3, Src::Cbuf(0, PI_CLEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(1), |a| {
            a.stg_e(MemSize::B32, E_PTR, acc, (c_off as i32) * 4, Ctrl::stall(5));
        });
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_indexer_score_fp16_hmma_32h_sm70".to_string(),
        code: a.finish(),
        regs: 80,
        barriers: 1,
        smem_bytes: 12_288,
        block_x: 128,
    }
}

// ============================================================================
// PR #33 Pillar 2B: Compact `Q2` (`2.5 bpw`: 2-bit Lloyd-Max `{-1.5,-0.5,+0.5,+1.5}` + FP16/32 scale)
// Pure-Rust Volta `sm_70` SASS DSpark MoE Kernels (`10.55 MiB`/expert vs `17.93 MiB`, `-41%` VRAM & HBM!)
// ============================================================================

const Q2_CODEBOOK: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];
const E2M1_SIGNED_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Quantize a raw MXFP4 (`E2M1 + ue8m0/32`) `[n, k]` weight matrix (`k % 32 == 0`) into compact
/// zero-LUT `Q2` (`2.5 bpw`: 2-bit symmetric Lloyd-Max `{-1.5, -0.5, +0.5, +1.5}` + IEEE FP16 scale/32w).
///
/// Packing of each 32-weight block (`2 × u32` words `[w0, w1]` = 8 bytes):
///   - `w0` holds weights `0..16` (`8` consecutive `(even, odd)` pairs):
///     pair `p ∈ 0..8` places `q[2*p]` at bits `[2*p+1 : 2*p]` and `q[2*p+1]` at bits `[16+2*p+1 : 16+2*p]`.
///   - `w1` holds weights `16..32` in the identical halfword-interleaved layout.
///   -> Unpacks 8 weights (`4 × FP16x2`) in ONLY 12 Volta SASS ALU ops (`SHF` + `LOP3` + `HADD2`),
///      ZERO `PRMT`, ZERO `HMUL2`, ZERO LUT, matching `LDG.E.128` of `X` directly!
pub fn quantize_mxfp4_matrix_to_q2(
    w_mxfp4: &[u8],
    s_e8m0: &[u8],
    n: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert!(k % 32 == 0 && w_mxfp4.len() == n * (k / 2) && s_e8m0.len() == n * (k / 32));
    let k_blks = k / 32;
    let mut w_out = vec![0u8; n * (k / 4)];
    let mut s_out = vec![0u8; n * k_blks * 2];

    for row in 0..n {
        let w_row_in = &w_mxfp4[row * (k / 2)..(row + 1) * (k / 2)];
        let s_row_in = &s_e8m0[row * k_blks..(row + 1) * k_blks];
        let w_row_out = &mut w_out[row * (k / 4)..(row + 1) * (k / 4)];
        let s_row_out = &mut s_out[row * k_blks * 2..(row + 1) * k_blks * 2];

        for b in 0..k_blks {
            let e_u8 = s_row_in[b];
            let scale_in = if e_u8 == 0 { 0.0f32 } else { f32::from_bits((e_u8 as u32) << 23) };
            let mut vals = [0.0f32; 32];
            let mut sum_sq = 0.0f32;
            let mut max_abs = 0.0f32;
            let bin = &w_row_in[b * 16..(b + 1) * 16];
            for i in 0..16 {
                let byte = bin[i];
                let v0 = E2M1_SIGNED_LUT[(byte & 0x0F) as usize] * scale_in;
                let v1 = E2M1_SIGNED_LUT[(byte >> 4) as usize] * scale_in;
                vals[2 * i] = v0;
                vals[2 * i + 1] = v1;
                sum_sq += v0 * v0 + v1 * v1;
                max_abs = max_abs.max(v0.abs()).max(v1.abs());
            }

            if max_abs == 0.0 || !max_abs.is_finite() {
                s_row_out[b * 2] = 0;
                s_row_out[b * 2 + 1] = 0;
                w_row_out[b * 8..(b + 1) * 8].fill(0);
                continue;
            }

            // 3-iteration exact alternating 1D Lloyd-Max optimal symmetric 2-bit scale fit
            let mut s = (sum_sq / 32.0).sqrt().max(max_abs / 2.2).max(1e-7);
            let mut q = [0u32; 32];
            for _ in 0..3 {
                let inv_s = 1.0 / s;
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for i in 0..32 {
                    let qi = ((vals[i] * inv_s + 1.5).round() as i32).clamp(0, 3) as usize;
                    q[i] = qi as u32;
                    let c = Q2_CODEBOOK[qi];
                    num += vals[i] * c;
                    den += c * c;
                }
                if den > 0.0 && num > 0.0 {
                    s = (num / den).clamp(6.1e-5, 65_504.0);
                }
            }
            let s_f16 = dyalith_core::dtype::f32_to_f16(s);
            let s_exact = dyalith_core::dtype::f16_to_f32(s_f16);
            if s_exact > 0.0 {
                let inv_s = 1.0 / s_exact;
                for i in 0..32 {
                    q[i] = ((vals[i] * inv_s + 1.5).round() as i32).clamp(0, 3) as u32;
                }
            }
            s_row_out[b * 2..b * 2 + 2].copy_from_slice(&s_f16.to_le_bytes());

            let mut w0 = 0u32;
            let mut w1 = 0u32;
            for p in 0..8usize {
                w0 |= (q[2 * p] << (2 * p)) | (q[2 * p + 1] << (16 + 2 * p));
                w1 |= (q[16 + 2 * p] << (2 * p)) | (q[16 + 2 * p + 1] << (16 + 2 * p));
            }
            w_row_out[b * 8..b * 8 + 4].copy_from_slice(&w0.to_le_bytes());
            w_row_out[b * 8 + 4..b * 8 + 8].copy_from_slice(&w1.to_le_bytes());
        }
    }
    (w_out, s_out)
}

/// Bit-exact reference decoder for one 32-weight `Q2` block matching the Volta `sm_70` SASS kernel 1:1.
pub fn dequant_q2_block32(w0: u32, w1: u32, s_f16: u16) -> [f32; 32] {
    let s = dyalith_core::dtype::f16_to_f32(s_f16);
    let mut out = [0.0f32; 32];
    for p in 0..8usize {
        let q0 = ((w0 >> (2 * p)) & 3) as usize;
        let q1 = ((w0 >> (16 + 2 * p)) & 3) as usize;
        out[2 * p] = Q2_CODEBOOK[q0] * s;
        out[2 * p + 1] = Q2_CODEBOOK[q1] * s;
        let q2 = ((w1 >> (2 * p)) & 3) as usize;
        let q3 = ((w1 >> (16 + 2 * p)) & 3) as usize;
        out[16 + 2 * p] = Q2_CODEBOOK[q2] * s;
        out[16 + 2 * p + 1] = Q2_CODEBOOK[q3] * s;
    }
    out
}

/// Pure-register 12-instruction Volta `sm_70` unpack of 8 `Q2` weights (4 contiguous `FP16x2` pairs)
/// into exact `{-1.5, -0.5, +0.5, +1.5}` using `0x6000 | (q << 1)` + `HADD2(-513.5)` (`0xE003_E003`)
/// with `.reuse` register-cache hints on every repeated operand!
#[allow(clippy::too_many_arguments)]
fn emit_unpack_q2_half_to_4xf16x2(
    a: &mut Sm70Asm,
    w_reg: u8,
    hi_half: bool,
    wf: [u8; 4],
    t: [u8; 4],
    c_mask6: u8,    // 0x0006_0006
    c_512: u8,      // 0x6000_6000 (512.0f16 × 2)
    c_neg513_5: u8, // 0xE003_E003 (-513.5f16 × 2)
) {
    if !hi_half {
        a.shf_l(t[0], w_reg, Src::Imm(1), RZ, Ctrl::stall(1));
        a.shf_r_u32(t[1], RZ, Src::Imm(1), w_reg, Ctrl::stall(1).reuse_c());
        a.shf_r_u32(t[2], RZ, Src::Imm(3), w_reg, Ctrl::stall(1).reuse_c());
        a.shf_r_u32(t[3], RZ, Src::Imm(5), w_reg, Ctrl::stall(4));
    } else {
        a.shf_r_u32(t[0], RZ, Src::Imm(7), w_reg, Ctrl::stall(1).reuse_c());
        a.shf_r_u32(t[1], RZ, Src::Imm(9), w_reg, Ctrl::stall(1).reuse_c());
        a.shf_r_u32(t[2], RZ, Src::Imm(11), w_reg, Ctrl::stall(1).reuse_c());
        a.shf_r_u32(t[3], RZ, Src::Imm(13), w_reg, Ctrl::stall(4));
    }
    a.lop3(wf[0], t[0], Src::Reg(c_mask6), c_512, 0xEA, Ctrl::stall(1).reuse_b().reuse_c());
    a.lop3(wf[1], t[1], Src::Reg(c_mask6), c_512, 0xEA, Ctrl::stall(1).reuse_b().reuse_c());
    a.lop3(wf[2], t[2], Src::Reg(c_mask6), c_512, 0xEA, Ctrl::stall(1).reuse_b().reuse_c());
    a.lop3(wf[3], t[3], Src::Reg(c_mask6), c_512, 0xEA, Ctrl::stall(4));
    a.hadd2(wf[0], wf[0], c_neg513_5, Ctrl::stall(1).reuse_b());
    a.hadd2(wf[1], wf[1], c_neg513_5, Ctrl::stall(1).reuse_b());
    a.hadd2(wf[2], wf[2], c_neg513_5, Ctrl::stall(1).reuse_b());
    a.hadd2(wf[3], wf[3], c_neg513_5, Ctrl::stall(6));
}

/// PR #33 Pillar 2B: Pure-Rust Volta `sm_70` Compact `Q2` Grouped Indirect DSpark MoE SwiGLU (`g_cnt ∈ 1..=6`).
/// Uses the EXACT same `128 B` descriptor and 128-thread coalesced SMEM `X` staging as
/// `emit_mxfp4_moe_swiglu_indirect_sm70`, reading `2.0×` fewer weight bytes (`LDG.E.64` + `LDG.E.U16` FP16 scale)
/// and unpacking 8 weights in 12 ALU ops (`2.33×` fewer unpack instructions, zero `PRMT`)!
pub fn emit_q2_dspark_moe_swiglu_indirect_sm70(g_cnt: u32) -> GeneratedKernel {
    assert!((1..=6).contains(&g_cnt), "supported Q2 DSpark MoE SwiGLU g_cnt: 1..=6");
    let g = g_cnt as u8;
    let mut a = Sm70Asm::new();

    const P_MX_X: u16 = 0x160;
    const P_MX_W1: u16 = 0x168;
    const P_MX_S1: u16 = 0x170;
    const P_MX_W3: u16 = 0x178;
    const P_MX_S3: u16 = 0x180;
    const P_MX_H: u16 = 0x188;
    const P_MX_DESC: u16 = 0x190;
    const P_MX_N: u16 = 0x198;
    const P_MX_K: u16 = 0x19C;
    const P_MX_WSTRIDE: u16 = 0x1A0;
    const P_MX_SSTRIDE: u16 = 0x1A4;
    const P_MX_LIMIT: u16 = 0x1A8;
    const P_MX_NLIMIT: u16 = 0x1AC;

    const R_W0: u8 = 0; // R0..R1 (even pair: LDG.E.64 = 32 Q2 weights!)
    const R_S_U16: u8 = 2;
    const R_X0: u8 = 4; // R4..R7 (4-aligned ping-pong SMEM/LDS buffer A, SB2)
    const R_X1: u8 = 8; // R8..R11 (4-aligned ping-pong SMEM/LDS buffer B, SB3)
    const R_WF0: u8 = 12; // R12..R15 (unpacked 4x FP16x2 directly matching X!)
    const R_W1PTR: u8 = 16; // R16..R17
    const R_S1PTR: u8 = 18; // R18..R19
    const R_W3PTR: u8 = 20; // R20..R21
    const R_S3PTR: u8 = 22; // R22..R23
    const R_DESC_PTR: u8 = 24; // R24..R25
    const R_KBLK: u8 = 26;
    const R_KBLKS: u8 = 27;
    const R_ITERS: u8 = 28;
    const R_ROW: u8 = 29;
    const R_LANE: u8 = 30;
    const R_C_MASK6: u8 = 31;
    const R_C_512: u8 = 32;
    const R_C_NEG: u8 = 33;
    const R_SCALE_F32: u8 = R_WF0; // live only after c-loop ends!
    const R_T0: u8 = 34;
    const R_T1: u8 = 35;
    const R_T2: u8 = 36;
    const R_T3: u8 = 37;
    const R_STS_OFF: u8 = 38;
    const R_LDS_OFF: u8 = 39;
    const R_KLOAD: u8 = 40;
    let r_xptr: u8 = 42; // even-aligned 2*g regs
    let r_g_acc: u8 = 42 + 2 * g;
    let r_u_acc: u8 = 42 + 3 * g;
    let r_hacc: u8 = 42 + 4 * g;
    // +2 for Volta sm_70 top-2 hardware-reserved GPRs (`max_gpr <= n_regs - 3`)!
    let n_regs: u32 = (((42 + 5 * g) as u32 + 2 + 7) & !7).max(56);

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_MASK6, Src::Imm(0x0006_0006u32), Ctrl::stall(1));
    a.mov(R_C_512, Src::Imm(0x6000_6000u32), Ctrl::stall(1));
    a.mov(R_C_NEG, Src::Imm(0xE003_E003u32), Ctrl::stall(1));
    for r in 0..g {
        a.mov(r_g_acc + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(r_u_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T3, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T3), 2, None, Ctrl::stall(1));

    a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T3, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(R_STS_OFF, R_T3, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(1));
    a.shf_l(R_T3, R_T0, Src::Imm(4), RZ, Ctrl::stall(1));

    a.mov(R_T1, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_DESC_PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_MX_DESC), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_T2, R_DESC_PTR, 0, Ctrl::stall(1).with_wr(3));
    for r in 0..g {
        a.ldg_e(MemSize::B32, r_hacc + r, R_DESC_PTR, 4 + (r as i32) * 4, Ctrl::stall(1).with_wr(2));
    }

    a.mov(R_T0, Src::Cbuf(0, P_MX_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_T0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.iadd3(R_ITERS, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));

    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for r in 0..g {
        a.imad_wide(r_xptr + r * 2, r_hacc + r, Src::Reg(R_T1), Src::Cbuf(0, P_MX_X), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, r_xptr + r * 2, r_xptr + r * 2, R_T3, 1);
    }

    a.mov(R_T1, Src::Cbuf(0, P_MX_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, P_MX_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W1PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_MX_W1), false, Ctrl::stall(1).with_wait(1 << 3));
    a.imad_wide(R_W3PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_MX_W3), false, Ctrl::stall(1));
    a.imad_wide(R_S1PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_MX_S1), false, Ctrl::stall(1));
    a.imad_wide(R_S3PTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_MX_S3), false, Ctrl::stall(6));

    // W byte offset = row * (K/4) + lane * 8; S byte offset = (row * K_blks + lane) * 2
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T0, Ctrl::stall(6));
    a.imad(R_T2, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_T2, R_LANE, Src::Reg(R_T2), 3, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_W1PTR, R_W1PTR, R_T2, 1);
    emit_add_u64_reg(&mut a, R_W3PTR, R_W3PTR, R_T2, 1);

    a.imad(R_T2, R_ROW, Src::Reg(R_KBLKS), Src::Reg(R_LANE), false, Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_S1PTR, R_S1PTR, R_T2, 1);
    emit_add_u64_reg(&mut a, R_S3PTR, R_S3PTR, R_T2, 1);

    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B64, R_W0, R_W1PTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_S_U16, R_S1PTR, 0, Ctrl::stall(1).with_wr(1));
    });
    let ldg_x0_st = if g == 1 { 5 } else { 1 };
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(ldg_x0_st).with_wr(2));
    });
    for r in 0..g {
        let (cur_x, cur_sb, nxt_x, nxt_sb) = if r % 2 == 0 {
            (R_X0, 2u8, R_X1, 3u8)
        } else {
            (R_X1, 3u8, R_X0, 2u8)
        };
        if r + 1 < g {
            let w_rd = if r >= 1 { 1u8 << 4 } else { 0 };
            a.guarded(Pred::p(3), |a| {
                a.ldg_e_const(MemSize::B128, nxt_x, r_xptr + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_rd));
            });
        }
        let sts_st = if r + 1 == g { 5 } else { 1 };
        a.guarded(Pred::p(3), |a| {
            a.sts(MemSize::B128, R_STS_OFF, cur_x, (r as i32) * 2048, Ctrl::stall(sts_st).with_wait(1 << cur_sb).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    let total_steps = 4 * (g as usize);
    for branch in 0u8..2u8 {
        let acc_base = if branch == 0 { r_g_acc } else { r_u_acc };
        if branch == 1 {
            a.guarded(Pred::p(0), |a| {
                a.ldg_e_const(MemSize::B64, R_W0, R_W3PTR, 0, Ctrl::stall(1).with_wr(0));
                a.ldg_e_const(MemSize::B16, R_S_U16, R_S3PTR, 0, Ctrl::stall(1).with_wr(1));
            });
        }
        a.lds(MemSize::B128, R_X0, R_LDS_OFF, 0, Ctrl::stall(1).with_wr(2));

        for c in 0u8..4u8 {
            if c == 0 {
                a.nop(Ctrl::stall(1).with_wait(1 << 0));
            }
            emit_unpack_q2_half_to_4xf16x2(
                &mut a,
                R_W0 + (c >> 1),
                (c & 1) != 0,
                [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
                [R_T0, R_T1, R_T2, R_T3],
                R_C_MASK6,
                R_C_512,
                R_C_NEG,
            );

            for row_m in 0..g {
                let step_idx = (c as usize) * (g as usize) + (row_m as usize);
                let (cur_x, cur_sb, nxt_x, nxt_sb) = if step_idx % 2 == 0 {
                    (R_X0, 2u8, R_X1, 3u8)
                } else {
                    (R_X1, 3u8, R_X0, 2u8)
                };
                if step_idx + 1 < total_steps {
                    let next_row = ((step_idx + 1) % (g as usize)) as i32;
                    let next_c = ((step_idx + 1) / (g as usize)) as i32;
                    a.lds(MemSize::B128, nxt_x, R_LDS_OFF, next_row * 2048 + next_c * 512, Ctrl::stall(1).with_wr(nxt_sb));
                }

                let hacc = r_hacc + row_m;
                let ra_hint = if row_m + 1 < g { crate::sass_sm70::REUSE_A } else { 0 };
                a.hmul2(R_T0, R_WF0, cur_x, Ctrl::stall(1).with_wait(1 << cur_sb).with_reuse(ra_hint));
                a.hmul2(R_T1, R_WF0 + 1, cur_x + 1, Ctrl::stall(5).with_reuse(ra_hint));
                a.hfma2(R_T0, R_WF0 + 2, cur_x + 2, R_T0, Ctrl::stall(1).with_reuse(ra_hint));
                a.hfma2(R_T1, R_WF0 + 3, cur_x + 3, R_T1, Ctrl::stall(6).with_reuse(ra_hint));
                if c == 0 {
                    a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
                } else {
                    a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                    a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
                }
            }
        }

        // Exact FP16 -> FP32 scale conversion (1 op, 0 XU scoreboard!)
        a.hadd2_f32_from_f16(R_SCALE_F32, R_S_U16, false, Ctrl::stall(8).with_wait(1 << 1));
        a.guarded(Pred::p(0), |a| {
            for row_m in 0..g {
                let hacc = r_hacc + row_m;
                a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1));
                a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
                a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
                let sc_hint = if row_m + 1 < g { crate::sass_sm70::REUSE_B } else { 0 };
                a.ffma(acc_base + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(acc_base + row_m), Ctrl::stall(1).with_reuse(sc_hint));
            }
        });
    }

    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_W1PTR, 256, 1);
    emit_add_u64_imm(&mut a, R_W3PTR, 256, 1);
    emit_add_u64_imm(&mut a, R_S1PTR, 64, 1);
    emit_add_u64_imm(&mut a, R_S3PTR, 64, 1);
    for r in 0..g {
        emit_add_u64_imm(&mut a, r_xptr + r * 2, 2048, 1);
    }
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    for row_m in 0..g {
        for base in [r_g_acc, r_u_acc] {
            let acc = base + row_m;
            for delta in [16u8, 8, 4, 2, 1] {
                a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
                a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
            }
        }
    }

    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_KBLKS, Src::Cbuf(0, P_MX_N), Ctrl::stall(1));
    a.mov(R_C_MASK6, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1)); // -log2(e)
    a.mov(R_C_512, Src::Imm(0x3F80_0000u32), Ctrl::stall(1)); // 1.0f
    a.mov(R_C_NEG, Src::Imm(2), Ctrl::stall(6)); // sizeof(f16)

    for row_m in 0..g {
        a.ldg_e(MemSize::B32, R_T0, R_DESC_PTR, 28 + (row_m as i32) * 4, Ctrl::stall(1).with_wr(4));

        let gr = r_g_acc + row_m;
        let ur = r_u_acc + row_m;
        a.fmnmx(gr, gr, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(1));
        a.fmnmx(ur, ur, Src::Cbuf(0, P_MX_LIMIT), false, Ctrl::stall(6));
        a.fmnmx(ur, ur, Src::Cbuf(0, P_MX_NLIMIT), true, Ctrl::stall(1));
        a.fmul(R_T2, gr, Src::Reg(R_C_MASK6), Ctrl::stall(6));
        a.mufu_ex2(R_T2, R_T2, Ctrl::stall(5).with_wr(0));
        a.fadd(R_T2, R_T2, Src::Reg(R_C_512), Ctrl::stall(6).with_wait(1 << 0));
        a.mufu_rcp(R_T2, R_T2, Ctrl::stall(5).with_wr(1));
        a.fmul(R_T2, gr, Src::Reg(R_T2), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_T2, R_T2, Src::Reg(ur), Ctrl::stall(6));
        let w_f2f = if row_m > 0 { 1u8 << 3 } else { 0 };
        a.f2f_f16_f32(R_T3, Src::Reg(R_T2), Ctrl::stall(5).with_wr(2).with_wait(w_f2f));

        a.imad(R_T1, R_T0, Src::Reg(R_KBLKS), Src::Reg(R_ROW), false, Ctrl::stall(6).with_wait(1 << 4));
        a.imad_wide(R_W1PTR, R_T1, Src::Reg(R_C_NEG), Src::Cbuf(0, P_MX_H), false, Ctrl::stall(8));
        a.stg_e(MemSize::B16, R_W1PTR, R_T3, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(3));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_q2_dspark_moe_swiglu_ind_g{g_cnt}_sm70"),
        code: a.finish(),
        regs: n_regs,
        barriers: 1,
        smem_bytes: g_cnt * 2048,
        block_x: 128,
    }
}

/// PR #33 Pillar 2B: Pure-Rust Volta `sm_70` Compact `Q2` Grouped Indirect DSpark MoE Down-Projection (`g_cnt ∈ 1..=6`).
pub fn emit_q2_dspark_moe_down_indirect_sm70(g_cnt: u32) -> GeneratedKernel {
    assert!((1..=6).contains(&g_cnt), "supported Q2 DSpark MoE Down g_cnt: 1..=6");
    let g = g_cnt as u8;
    let mut a = Sm70Asm::new();

    const P_D_H: u16 = 0x160;
    const P_D_W2: u16 = 0x168;
    const P_D_S2: u16 = 0x170;
    const P_D_Y: u16 = 0x178;
    const P_D_DESC: u16 = 0x180;
    const P_D_N: u16 = 0x188;
    const P_D_K: u16 = 0x18C;
    const P_D_WSTRIDE: u16 = 0x190;
    const P_D_SSTRIDE: u16 = 0x194;

    const R_W0: u8 = 0; // R0..R1 (even pair: LDG.E.64)
    const R_S_U16: u8 = 2;
    const R_X0: u8 = 4; // R4..R7 (4-aligned)
    const R_X1: u8 = 8; // R8..R11 (4-aligned)
    const R_WF0: u8 = 12; // R12..R15
    const R_WPTR: u8 = 16; // R16..R17
    const R_SPTR: u8 = 18; // R18..R19
    const R_DESC_PTR: u8 = 20; // R20..R21
    const R_KBLK: u8 = 22;
    const R_KBLKS: u8 = 23;
    const R_ITERS: u8 = 24;
    const R_ROW: u8 = 25;
    const R_LANE: u8 = 26;
    const R_C_MASK6: u8 = 27;
    const R_C_512: u8 = 28;
    const R_C_NEG: u8 = 29;
    const R_SCALE_F32: u8 = R_WF0;
    const R_T0: u8 = 30;
    const R_T1: u8 = 31;
    const R_T2: u8 = 32;
    const R_T3: u8 = 33;
    const R_STS_OFF: u8 = 34;
    const R_LDS_OFF: u8 = 35;
    const R_KLOAD: u8 = 36;
    let r_xptr: u8 = 38; // even-aligned 2*g regs
    let r_hacc: u8 = 38 + 2 * g;
    let r_acc: u8 = 38 + 3 * g;
    let n_regs: u32 = (((38 + 4 * g) as u32 + 2 + 7) & !7).max(48);

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_MASK6, Src::Imm(0x0006_0006u32), Ctrl::stall(1));
    a.mov(R_C_512, Src::Imm(0x6000_6000u32), Ctrl::stall(1));
    a.mov(R_C_NEG, Src::Imm(0xE003_E003u32), Ctrl::stall(1));
    for r in 0..g {
        a.mov(r_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T3, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_T3), 2, None, Ctrl::stall(1));

    a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T3, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(R_STS_OFF, R_T3, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(1));
    a.shf_l(R_T3, R_T0, Src::Imm(4), RZ, Ctrl::stall(1));

    a.mov(R_T1, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_DESC_PTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_D_DESC), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_T2, R_DESC_PTR, 0, Ctrl::stall(1).with_wr(3));
    for r in 0..g {
        a.ldg_e(MemSize::B32, r_hacc + r, R_DESC_PTR, 28 + (r as i32) * 4, Ctrl::stall(1).with_wr(2));
    }

    a.mov(R_T0, Src::Cbuf(0, P_D_K), Ctrl::stall(6));
    a.shf_r_u32(R_KBLKS, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));
    a.shf_l(R_T1, R_T0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.iadd3(R_ITERS, R_KBLKS, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));

    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for r in 0..g {
        a.imad_wide(r_xptr + r * 2, r_hacc + r, Src::Reg(R_T1), Src::Cbuf(0, P_D_H), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, r_xptr + r * 2, r_xptr + r * 2, R_T3, 1);
    }

    a.mov(R_T1, Src::Cbuf(0, P_D_WSTRIDE), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, P_D_SSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_T2, Src::Reg(R_T1), Src::Cbuf(0, P_D_W2), false, Ctrl::stall(1).with_wait(1 << 3));
    a.imad_wide(R_SPTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_D_S2), false, Ctrl::stall(6));

    // W byte offset = row * (K/4) + lane * 8; S byte offset = (row * K_blks + lane) * 2
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T0, Ctrl::stall(6));
    a.imad(R_T2, R_ROW, Src::Reg(R_T1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_T2, R_LANE, Src::Reg(R_T2), 3, None, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T2, 1);

    a.imad(R_T2, R_ROW, Src::Reg(R_KBLKS), Src::Reg(R_LANE), false, Ctrl::stall(6));
    a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_SPTR, R_SPTR, R_T2, 1);

    a.mov(R_KBLK, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(0, IntCmp::Lt, false, R_KBLK, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_KBLKS), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B64, R_W0, R_WPTR, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_S_U16, R_SPTR, 0, Ctrl::stall(1).with_wr(1));
    });
    let ldg_x0_st = if g == 1 { 5 } else { 1 };
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(ldg_x0_st).with_wr(2));
    });
    for r in 0..g {
        let (cur_x, cur_sb, nxt_x, nxt_sb) = if r % 2 == 0 {
            (R_X0, 2u8, R_X1, 3u8)
        } else {
            (R_X1, 3u8, R_X0, 2u8)
        };
        if r + 1 < g {
            let w_rd = if r >= 1 { 1u8 << 4 } else { 0 };
            a.guarded(Pred::p(3), |a| {
                a.ldg_e_const(MemSize::B128, nxt_x, r_xptr + (r + 1) * 2, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_rd));
            });
        }
        let sts_st = if r + 1 == g { 5 } else { 1 };
        a.guarded(Pred::p(3), |a| {
            a.sts(MemSize::B128, R_STS_OFF, cur_x, (r as i32) * 2048, Ctrl::stall(sts_st).with_wait(1 << cur_sb).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.lds(MemSize::B128, R_X0, R_LDS_OFF, 0, Ctrl::stall(1).with_wr(2));

    let total_steps = 4 * (g as usize);
    for c in 0u8..4u8 {
        if c == 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        emit_unpack_q2_half_to_4xf16x2(
            &mut a,
            R_W0 + (c >> 1),
            (c & 1) != 0,
            [R_WF0, R_WF0 + 1, R_WF0 + 2, R_WF0 + 3],
            [R_T0, R_T1, R_T2, R_T3],
            R_C_MASK6,
            R_C_512,
            R_C_NEG,
        );

        for row_m in 0..g {
            let step_idx = (c as usize) * (g as usize) + (row_m as usize);
            let (cur_x, cur_sb, nxt_x, nxt_sb) = if step_idx % 2 == 0 {
                (R_X0, 2u8, R_X1, 3u8)
            } else {
                (R_X1, 3u8, R_X0, 2u8)
            };
            if step_idx + 1 < total_steps {
                let next_row = ((step_idx + 1) % (g as usize)) as i32;
                let next_c = ((step_idx + 1) / (g as usize)) as i32;
                a.lds(MemSize::B128, nxt_x, R_LDS_OFF, next_row * 2048 + next_c * 512, Ctrl::stall(1).with_wr(nxt_sb));
            }

            let hacc = r_hacc + row_m;
            let ra_hint = if row_m + 1 < g { crate::sass_sm70::REUSE_A } else { 0 };
            a.hmul2(R_T0, R_WF0, cur_x, Ctrl::stall(1).with_wait(1 << cur_sb).with_reuse(ra_hint));
            a.hmul2(R_T1, R_WF0 + 1, cur_x + 1, Ctrl::stall(5).with_reuse(ra_hint));
            a.hfma2(R_T0, R_WF0 + 2, cur_x + 2, R_T0, Ctrl::stall(1).with_reuse(ra_hint));
            a.hfma2(R_T1, R_WF0 + 3, cur_x + 3, R_T1, Ctrl::stall(6).with_reuse(ra_hint));
            if c == 0 {
                a.hadd2(hacc, R_T0, R_T1, Ctrl::stall(1));
            } else {
                a.hadd2(R_T0, R_T0, R_T1, Ctrl::stall(6));
                a.hadd2(hacc, hacc, R_T0, Ctrl::stall(1));
            }
        }
    }

    a.hadd2_f32_from_f16(R_SCALE_F32, R_S_U16, false, Ctrl::stall(8).with_wait(1 << 1));
    a.guarded(Pred::p(0), |a| {
        for row_m in 0..g {
            let hacc = r_hacc + row_m;
            a.hadd2_f32_from_f16(R_T0, hacc, false, Ctrl::stall(1).reuse_a());
            a.hadd2_f32_from_f16(R_T1, hacc, true, Ctrl::stall(8));
            a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6));
            let sc_hint = if row_m + 1 < g { crate::sass_sm70::REUSE_B } else { 0 };
            a.ffma(r_acc + row_m, R_T0, Src::Reg(R_SCALE_F32), Src::Reg(r_acc + row_m), Ctrl::stall(1).with_reuse(sc_hint));
        }
    });

    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_WPTR, 256, 1);
    emit_add_u64_imm(&mut a, R_SPTR, 64, 1);
    for r in 0..g {
        emit_add_u64_imm(&mut a, r_xptr + r * 2, 2048, 1);
    }
    a.iadd3(R_KBLK, R_KBLK, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    for row_m in 0..g {
        let acc = r_acc + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_KBLKS, Src::Cbuf(0, P_D_N), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    for row_m in 0..g {
        a.ldg_e(MemSize::B32, R_T0, R_DESC_PTR, 28 + (row_m as i32) * 4, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B32, R_T1, R_DESC_PTR, 52 + (row_m as i32) * 4, Ctrl::stall(5).with_wr(1));
        a.fmul(r_acc + row_m, r_acc + row_m, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 1));
        let w_addr = (1u8 << 0) | if row_m > 0 { 1u8 << 2 } else { 0 };
        a.imad(R_T2, R_T0, Src::Reg(R_KBLKS), Src::Reg(R_ROW), false, Ctrl::stall(6).with_wait(w_addr));
        a.imad_wide(R_WPTR, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_D_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B32, R_WPTR, r_acc + row_m, 0, Ctrl::stall(5).with_rd(2));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_q2_dspark_moe_down_ind_g{g_cnt}_sm70"),
        code: a.finish(),
        regs: n_regs,
        barriers: 1,
        smem_bytes: g_cnt * 2048,
        block_x: 128,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q2_dspark_quantizer_and_f16_bit_hack_exact() {
        assert_eq!(dyalith_core::dtype::f32_to_f16(512.0), 0x6000);
        assert_eq!(dyalith_core::dtype::f32_to_f16(-513.5), 0xE003);
        // Verify exact bit-hack `(0x6000 | (q << 1)) + (-513.5) == {-1.5, -0.5, +0.5, +1.5}`!
        for q in 0u16..4u16 {
            let v = dyalith_core::dtype::f16_to_f32(0x6000 | (q << 1))
                + dyalith_core::dtype::f16_to_f32(0xE003);
            assert_eq!(v, Q2_CODEBOOK[q as usize]);
        }
        // Verify Lloyd-Max MXFP4 -> Q2 quantizer achieves high cosine similarity (> 0.94) on Gaussian-like weights
        let (n, k) = (8usize, 64usize);
        let mut w_mx = vec![0u8; n * (k / 2)];
        let mut s_mx = vec![0u8; n * (k / 32)];
        let mut state = 0x33_002B_CAFE_BEEFu64;
        for b in 0..s_mx.len() {
            s_mx[b] = 123; // 2^-4
        }
        for i in 0..w_mx.len() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let lo = ((state >> 32) & 0xF) as u8;
            let hi = ((state >> 36) & 0xF) as u8;
            w_mx[i] = lo | (hi << 4);
        }
        let (wq, sq) = quantize_mxfp4_matrix_to_q2(&w_mx, &s_mx, n, k);
        assert_eq!(wq.len(), n * (k / 4));
        assert_eq!(sq.len(), n * (k / 32) * 2);
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        for r in 0..n {
            for b in 0..(k / 32) {
                let s_in = f32::from_bits((s_mx[r * (k / 32) + b] as u32) << 23);
                let bo = r * (k / 4) + b * 8;
                let w0 = u32::from_le_bytes(wq[bo..bo + 4].try_into().unwrap());
                let w1 = u32::from_le_bytes(wq[bo + 4..bo + 8].try_into().unwrap());
                let so = (r * (k / 32) + b) * 2;
                let sf = u16::from_le_bytes([sq[so], sq[so + 1]]);
                let dq = dequant_q2_block32(w0, w1, sf);
                let bi = r * (k / 2) + b * 16;
                for i in 0..16 {
                    let byte = w_mx[bi + i];
                    let orig0 = E2M1_SIGNED_LUT[(byte & 0xF) as usize] * s_in;
                    let orig1 = E2M1_SIGNED_LUT[(byte >> 4) as usize] * s_in;
                    dot += (orig0 as f64) * (dq[2 * i] as f64) + (orig1 as f64) * (dq[2 * i + 1] as f64);
                    n1 += (orig0 as f64).powi(2) + (orig1 as f64).powi(2);
                    n2 += (dq[2 * i] as f64).powi(2) + (dq[2 * i + 1] as f64).powi(2);
                }
            }
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(cos > 0.94, "Q2 Lloyd-Max cosine={cos:.4} <= 0.94!");
    }

    #[test]
    fn test_emit_all_mxfp4_kernels() {
        for m in [1, 2, 4, 6, 8] {
            let k = emit_mxfp4_gemv_sm70(m);
            assert!(k.code.len() % 128 == 0 && !k.code.is_empty());
            assert_eq!(k.smem_bytes, 0);
        }
        for m in [1, 6] {
            let ks = emit_mxfp4_moe_swiglu_gemv_sm70(m);
            let kd = emit_mxfp4_moe_down_gemv_sm70(m);
            assert!(ks.code.len() % 128 == 0 && kd.code.len() % 128 == 0);
        }
        for g in 1u32..=6u32 {
            let ksi = emit_mxfp4_moe_swiglu_indirect_sm70(g);
            let kdi = emit_mxfp4_moe_down_indirect_sm70(g);
            assert!(ksi.code.len() % 128 == 0 && kdi.code.len() % 128 == 0);
            let qsw = emit_q2_dspark_moe_swiglu_indirect_sm70(g);
            let qdn = emit_q2_dspark_moe_down_indirect_sm70(g);
            assert!(qsw.code.len() % 128 == 0 && qdn.code.len() % 128 == 0);
        }
        let kg = emit_mxfp4_hmma_64x64x32_sm70();
        assert!(kg.code.len() % 128 == 0);
        assert_eq!(kg.regs, 128);
        assert_eq!(kg.smem_bytes, 16_896);
        let ksw16 = emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70();
        let kdn16 = emit_mxfp4_hmma_16x32x64_ind_down_sm70();
        let kidx = emit_indexer_score_mxfp4_hmma_sm70();
        let kidx_pruned = emit_indexer_score_mxfp4_hmma_pruned_sm70();
        let kenv = emit_ik_mxfp4_build_block_env_sm70();
        let ks1 = emit_indexer_stage1_block_bound_sm70();
        let kidxf16 = emit_indexer_score_fp16_hmma_sm70();
        let kidxf16_32 = emit_indexer_score_fp16_hmma_32h_sm70();
        assert!(ksw16.code.len() % 128 == 0 && ksw16.smem_bytes == 6_400);
        assert!(kdn16.code.len() % 128 == 0 && kdn16.smem_bytes == 12_800);
        assert!(kidx.code.len() % 128 == 0 && kidx.smem_bytes == 12_800);
        assert!(kidx_pruned.code.len() % 128 == 0 && kidx_pruned.smem_bytes == 12_800);
        assert!(kenv.code.len() % 128 == 0 && kenv.smem_bytes == 0);
        assert!(ks1.code.len() % 128 == 0 && ks1.smem_bytes == 16);
        assert!(kidxf16.code.len() % 128 == 0 && kidxf16.smem_bytes == 12_288);
        assert!(kidxf16_32.code.len() % 128 == 0 && kidxf16_32.smem_bytes == 12_288);
    }
}
