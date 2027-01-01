//! Pure-Rust Volta (`GV100` / `sm_70`) GPU Ternary Quantizer & Dual-Direction Packer (Step 3.2).
//!
//! Emits two pure-Rust `sm_70` SASS kernels (zero CUDA, zero `ptxas`):
//! 1. **`emit_absmean_reduce_sm70`**:
//!    Computes `gamma = (1 / (N * K)) * sum |W_f32[i]|` via 100% coalesced `LDG.E.128.CONSTANT.GPU`,
//!    exact sign-bit clear (`& 0x7FFF_FFFF`), warp butterfly reduction (`SHFL.BFLY`), block SMEM reduction,
//!    and hardware global atomic `RED.E.ADD.F32` into `*gamma_out` (caller zeroes `*gamma_out` before launch).
//! 2. **`emit_pack_f32_to_ternary2b_dual_sm70`**:
//!    Reads `W_f32[N, K]` ONCE (`32x32` tile per CTA, `256` threads, `LDG.E.128`), reads `*gamma_ptr` on GPU
//!    (zero CPU sync!), quantizes `w -> clamp(round(w / gamma), -1, +1)` via pure INT32 IEEE-754 magnitude
//!    compare (`|w| >= max(0.5 * gamma, 5e-7)`), stages in padded `32x33` SMEM (zero bank conflicts!), and
//!    writes **BOTH** directions simultaneously in one pass:
//!    - `W_2b_fwd[K/16, N]` (`u32`) for Forward `Y[M, N] = X[M, K] @ W^T`
//!    - `W_2b_bwd[N/16, K]` (`u32`) for Backward `dX[M, K] = dY[M, N] @ W`

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_TID_X,
};

const F32_HALF_BITS: u32 = 0x3F00_0000; // 0.5f
const F32_MIN_THRESH_BITS: u32 = 0x3506_37BD; // 5e-7f (gamma clamp 1e-6 * 0.5)

/// CPU reference for BitNet b1.58 absmean quantization + dual packing (`W_2b_fwd[K/16, N]`, `W_2b_bwd[N/16, K]`, `gamma`).
pub fn cpu_quantize_pack_dual(w_f32: &[f32], n: usize, k: usize) -> (f32, Vec<i8>, Vec<u32>, Vec<u32>) {
    assert_eq!(w_f32.len(), n * k);
    assert!(n % 16 == 0 && k % 16 == 0);
    let mut sum = 0.0f64;
    for &v in w_f32 {
        sum += (v.abs()) as f64;
    }
    let gamma = (sum / ((n * k) as f64)) as f32;
    let thresh = (0.5f32 * gamma).max(5e-7f32);
    let thresh_bits = thresh.to_bits();

    let mut trits = vec![0i8; n * k];
    for (i, &v) in w_f32.iter().enumerate() {
        let bits = v.to_bits();
        let abs_bits = bits & 0x7FFF_FFFF;
        if abs_bits >= thresh_bits {
            trits[i] = if (bits >> 31) != 0 { -1 } else { 1 };
        }
    }
    let fwd = crate::ternary_sm70::pack_ternary_2bit_kn(&trits, n, k);
    // Transpose trits [N, K] -> [K, N] and pack along N -> W_2b_bwd[N/16, K]
    let mut trits_t = vec![0i8; k * n];
    for r in 0..n {
        for c in 0..k {
            trits_t[c * n + r] = trits[r * k + c];
        }
    }
    let bwd = crate::ternary_sm70::pack_ternary_2bit_kn(&trits_t, k, n);
    (gamma, trits, fwd, bwd)
}

/// Emit `absmean_reduce_f32_sm70`:
/// Grid: `(grid_x, 1, 1)` (e.g., `128`), Block: `(256, 1, 1)`.
/// Params (24B at `c[0x0][0x160]`):
/// - `0x160`: `W_f32*` (u64)
/// - `0x168`: `gamma_out*` (u64, must be zeroed before launch!)
/// - `0x170`: `total_vec4` (u32 = `N * K / 4`)
/// - `0x174`: `inv_total_f32` (f32 = `1.0 / (N * K)`)
pub fn emit_absmean_reduce_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    a.mov(1, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    const P_GRID_X: u16 = 0x00C;
    const P_W_LO: u16 = 0x160;
    const P_OUT_LO: u16 = 0x168;
    const P_NVEC4: u16 = 0x170;
    const P_INV_N: u16 = 0x174;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_STRIDE: u8 = 3;
    const R_NVEC4: u8 = 4;
    const R_SUM: u8 = 5;
    const R_WARP: u8 = 6;
    const R_LANE: u8 = 7;
    const R_V0: u8 = 8; // R8..R11 (4-aligned for LDG.E.128)
    const R_PTR: u8 = 12; // R12..R13 (64-bit)
    const R_STEP_B: u8 = 14;
    const R_T1: u8 = 15;
    const R_T2: u8 = 16;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_NVEC4, Src::Cbuf(0, P_NVEC4), Ctrl::stall(1));
    a.mov(R_SUM, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, P_GRID_X), Ctrl::stall(6).with_wait(0b11));

    // idx = bx * 256 + tid; stride = grid_x * 256
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(1));
    a.shf_l(R_STRIDE, R_T1, Src::Imm(8), RZ, Ctrl::stall(6));
    a.shf_l(R_STEP_B, R_STRIDE, Src::Imm(4), RZ, Ctrl::stall(1)); // stride * 16 bytes
    a.mov(R_T2, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_IDX, Src::Reg(R_T2), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));

    let lbl_loop = a.label();
    let lbl_done = a.label();
    a.bind(lbl_loop);
    a.isetp(1, IntCmp::Lt, false, R_IDX, Src::Reg(R_NVEC4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(1));

    a.ldg_e_const(MemSize::B128, R_V0, R_PTR, 0, Ctrl::stall(1).with_wr(0));
    // Advance ptr & idx while LDG is in flight!
    a.iadd3(R_IDX, R_IDX, Src::Reg(R_STRIDE), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_PTR, R_PTR, Src::Reg(R_STEP_B), Src::Reg(RZ), Some(2), Ctrl::stall(6));
    a.iadd3_x(R_PTR + 1, R_PTR + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));

    // Wait for LDG, abs all 4 floats, accumulate into R_SUM
    a.lop3(R_V0, R_V0, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 0));
    a.lop3(R_V0 + 1, R_V0 + 1, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_V0 + 2, R_V0 + 2, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_V0 + 3, R_V0 + 3, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, Ctrl::stall(6));
    a.fadd(R_V0, R_V0, Src::Reg(R_V0 + 1), Ctrl::stall(1));
    a.fadd(R_V0 + 2, R_V0 + 2, Src::Reg(R_V0 + 3), Ctrl::stall(6));
    a.fadd(R_V0, R_V0, Src::Reg(R_V0 + 2), Ctrl::stall(6));
    a.fadd(R_SUM, R_SUM, Src::Reg(R_V0), Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_loop, Ctrl::stall(1));

    a.bind(lbl_done);
    // Warp butterfly reduce (16, 8, 4, 2, 1)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T1, R_SUM, delta, Ctrl::stall(6).with_wr(0));
        a.fadd(R_SUM, R_SUM, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    }

    // Store lane 0 of each warp (0..7) into SMEM[warp * 4]
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T1, R_WARP, Src::Imm(2), RZ, Ctrl::stall(6));
    a.guarded(Pred::p(2), |a| {
        a.sts(MemSize::B32, R_T1, R_SUM, 0, Ctrl::stall(5).with_rd(1));
    });
    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    // Only threads 0..7 reduce the 8 warp sums
    a.isetp(3, IntCmp::Lt, false, R_TID, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(3), lbl_exit, Ctrl::stall(1));

    a.shf_l(R_T1, R_TID, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_SUM, R_T1, 0, Ctrl::stall(5).with_wr(0));
    a.mov(R_T2, Src::Reg(RZ), Ctrl::stall(1).with_wait(1 << 0));
    for delta in [4u8, 2, 1] {
        a.shfl_bfly(R_T1, R_SUM, delta, Ctrl::stall(6).with_wr(0));
        a.fadd(R_SUM, R_SUM, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    }
    // Thread 0 scales by inv_total_f32 and atomically adds into *gamma_out
    a.isetp(4, IntCmp::Eq, false, R_TID, Src::Imm(0), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(4), lbl_exit, Ctrl::stall(1));

    a.fmul(R_SUM, R_SUM, Src::Cbuf(0, P_INV_N), Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_OUT_LO), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_OUT_LO + 4), Ctrl::stall(6));
    a.red_e_add_f32(R_PTR, R_SUM, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "absmean_reduce_f32_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// Emit `pack_f32_to_ternary2b_dual_sm70`:
/// Quantizes `W_f32[N, K]` (`N % 32 == 0, K % 32 == 0`) using `*gamma_ptr` and packs BOTH:
/// - `W_2b_fwd[K/16, N]` (`u32`) for Forward `Y = X @ W^T`
/// - `W_2b_bwd[N/16, K]` (`u32`) for Backward `dX = dY @ W`
/// Grid: `(K / 32, N / 32, 1)`, Block: `(256, 1, 1)`.
/// Params (40B at `c[0x0][0x160]`):
/// - `0x160`: `W_f32*`    (u64)
/// - `0x168`: `W_2b_fwd*` (u64)
/// - `0x170`: `W_2b_bwd*` (u64)
/// - `0x178`: `gamma_ptr*` (u64)
/// - `0x180`: `N` (u32)
/// - `0x184`: `K` (u32)
pub fn emit_pack_f32_to_ternary2b_dual_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    a.mov(1, Src::Cbuf(0, 0x28), Ctrl::stall(2));
    a.shfl_war();

    const P_W_LO: u16 = 0x160;
    const P_FWD_LO: u16 = 0x168;
    const P_BWD_LO: u16 = 0x170;
    const P_GAMMA_LO: u16 = 0x178;
    const P_N: u16 = 0x180;
    const P_K: u16 = 0x184;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1; // K / 32
    const R_BY: u8 = 2; // N / 32
    const R_WARP: u8 = 3;
    const R_LANE: u8 = 4;
    const R_THRESH: u8 = 5;
    const R_ROW: u8 = 6;
    const R_COL: u8 = 7;
    const R_W0: u8 = 8; // R8..R11 (4-aligned for LDG.E.128)
    const R_PTR: u8 = 12; // R12..R13 (64-bit)
    const R_SMEM: u8 = 14;
    const R_WORD: u8 = 15;
    const R_T0: u8 = 16; // R16..R17 (even for LDS.U.64!)
    const R_T2: u8 = 18;
    const R_T3: u8 = 19;
    const R_T4: u8 = 20;

    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_BY, SR_CTAID_Y, Ctrl::stall(1).with_wr(2));

    // Load *gamma_ptr via coherent `LDG.E.32.SYS` (never .CONSTANT: absmean just wrote it via RED.E.ADD.F32!)
    a.mov(R_PTR, Src::Cbuf(0, P_GAMMA_LO), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_GAMMA_LO + 4), Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_THRESH, R_PTR, 0, Ctrl::stall(5).with_wr(3).with_rd(2));

    // Wait S2R (SB0..2), compute row = tid >> 3 (0..31), col = (tid & 7) << 2 (0,4..28)
    a.shf_r_u32(R_ROW, RZ, Src::Imm(3), R_TID, Ctrl::stall(1).with_wait(0b0111));
    a.lop3(R_COL, R_TID, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_COL, R_COL, Src::Imm(2), RZ, Ctrl::stall(6));

    // Global W_f32 address: ((by * 32 + row) * K + (bx * 32 + col)) * 4
    a.lea(R_T0, R_BY, Src::Reg(R_ROW), 5, None, Ctrl::stall(1));
    a.lea(R_T2, R_BX, Src::Reg(R_COL), 5, None, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Cbuf(0, P_K), Src::Reg(R_T2), false, Ctrl::stall(6));
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_T3), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6).with_wait(1 << 2));
    a.ldg_e_const(MemSize::B128, R_W0, R_PTR, 0, Ctrl::stall(1).with_wr(0));

    // Finish thresh while LDG W_f32 is in flight!
    a.fmul(R_THRESH, R_THRESH, Src::Imm(F32_HALF_BITS), Ctrl::stall(6).with_wait(1 << 3));
    a.fsetp(0, FloatCmp::OrdLt, R_THRESH, Src::Imm(F32_MIN_THRESH_BITS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_THRESH, R_THRESH, Src::Imm(F32_MIN_THRESH_BITS), Pred::not_p(0), Ctrl::stall(1));

    // SMEM base addr for this thread's 4 elements: (row * 33 + col) * 4
    a.imad(R_SMEM, R_ROW, Src::Imm(33), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.shf_l(R_SMEM, R_SMEM, Src::Imm(2), RZ, Ctrl::stall(6));

    // Quantize all 4 floats W0..W3 -> 2-bit codes {0, 1, 3} and store to SMEM[row][col+i]!
    for i in 0u8..4u8 {
        let w = R_W0 + i;
        let c_first = if i == 0 { Ctrl::stall(6).with_wait(1 << 0) } else { Ctrl::stall(6) };
        let c_shf = if i > 0 { Ctrl::stall(1).with_wait(1 << 1) } else { Ctrl::stall(1) };
        a.lop3(R_T0, w, Src::Imm(0x7FFF_FFFF), RZ, 0xC0, c_first);
        a.shf_r_u32(R_T2, RZ, Src::Imm(31), w, c_shf);
        a.isetp(1, IntCmp::Ge, false, R_T0, Src::Reg(R_THRESH), Pred::TRUE, PredOp::And, Ctrl::stall(6));
        a.shf_l(R_T2, R_T2, Src::Imm(1), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
        a.sel(R_T2, R_T2, Src::Imm(0), Pred::p(1), Ctrl::stall(6));
        a.sts(MemSize::B32, R_SMEM, R_T2, (i as i32) * 4, Ctrl::stall(5).with_rd(1));
    }

    a.bar_sync(Ctrl::stall(5).with_wait(1 << 1));

    // Phase 2: Only warps 0..3 (tid < 128) pack BOTH directions simultaneously!
    a.shf_r_u32(R_WARP, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_WARP, Src::Imm(4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_exit = a.label();
    let lbl_bwd = a.label();
    a.bra(Pred::not_p(2), lbl_exit, Ctrl::stall(1));

    // Split Warps 0..1 (W_2b_fwd) vs Warps 2..3 (W_2b_bwd)
    a.isetp(3, IntCmp::Ge, false, R_WARP, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(3), lbl_bwd, Ctrl::stall(1));

    // --- Warps 0..1: Pack W_2b_fwd[K/16, N] (row = lane, c0 = warp * 16) ---
    // SMEM base = (lane * 33 + warp * 16) * 4
    a.shf_l(R_T2, R_WARP, Src::Imm(4), RZ, Ctrl::stall(6)); // warp * 16
    a.imad(R_SMEM, R_LANE, Src::Imm(33), Src::Reg(R_T2), false, Ctrl::stall(6));
    a.shf_l(R_SMEM, R_SMEM, Src::Imm(2), RZ, Ctrl::stall(6));
    a.mov(R_WORD, Src::Reg(RZ), Ctrl::stall(1));

    for j in 0u8..8u8 {
        let off = (j as i32) * 8; // 2 u32s = 8 bytes (note: stride=33 -> odd rows are 4-byte aligned, NOT 8-byte aligned!)
        a.lds(MemSize::B32, R_T0, R_SMEM, off, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T0 + 1, R_SMEM, off + 4, Ctrl::stall(5).with_wr(0));
        if j == 0 {
            a.shf_l(R_T3, R_T0 + 1, Src::Imm(16), RZ, Ctrl::stall(6).with_wait(1 << 0));
            a.lop3(R_WORD, R_T0, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(1));
        } else {
            let sh_e = (2 * j) as u32;
            let sh_o = (16 + 2 * j) as u32;
            a.shf_l(R_T2, R_T0, Src::Imm(sh_e), RZ, Ctrl::stall(1).with_wait(1 << 0));
            a.shf_l(R_T3, R_T0 + 1, Src::Imm(sh_o), RZ, Ctrl::stall(6));
            a.lop3(R_WORD, R_WORD, Src::Reg(R_T2), R_T3, 0xFE, Ctrl::stall(1));
        }
    }
    // Global dst: W_2b_fwd[(bx * 2 + warp) * N + by * 32 + lane]
    a.lea(R_T2, R_BX, Src::Reg(R_WARP), 1, None, Ctrl::stall(1)); // bx * 2 + warp
    a.lea(R_T3, R_BY, Src::Reg(R_LANE), 5, None, Ctrl::stall(6)); // by * 32 + lane
    a.imad(R_T2, R_T2, Src::Cbuf(0, P_N), Src::Reg(R_T3), false, Ctrl::stall(6));
    a.mov(R_T4, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T2, Src::Reg(R_T4), Src::Cbuf(0, P_FWD_LO), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_WORD, 0, Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_exit, Ctrl::stall(1));

    // --- Warps 2..3: Pack W_2b_bwd[N/16, K] (col = lane, r0 = (warp - 2) * 16) ---
    a.bind(lbl_bwd);
    a.lop3(R_T4, R_WARP, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // n_half = warp & 1
    a.shf_l(R_T2, R_T4, Src::Imm(4), RZ, Ctrl::stall(6)); // r0 = n_half * 16
    a.imad(R_SMEM, R_T2, Src::Imm(33), Src::Reg(R_LANE), false, Ctrl::stall(6));
    a.shf_l(R_SMEM, R_SMEM, Src::Imm(2), RZ, Ctrl::stall(6));
    a.mov(R_WORD, Src::Reg(RZ), Ctrl::stall(1));

    for j in 0u8..8u8 {
        let off_e = (2 * (j as i32)) * 132;
        let off_o = (2 * (j as i32) + 1) * 132;
        a.lds(MemSize::B32, R_T0, R_SMEM, off_e, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T0 + 1, R_SMEM, off_o, Ctrl::stall(5).with_wr(0));
        if j == 0 {
            a.shf_l(R_T3, R_T0 + 1, Src::Imm(16), RZ, Ctrl::stall(6).with_wait(1 << 0));
            a.lop3(R_WORD, R_T0, Src::Reg(R_T3), RZ, 0xFC, Ctrl::stall(1));
        } else {
            let sh_e = (2 * j) as u32;
            let sh_o = (16 + 2 * j) as u32;
            a.shf_l(R_T2, R_T0, Src::Imm(sh_e), RZ, Ctrl::stall(1).with_wait(1 << 0));
            a.shf_l(R_T3, R_T0 + 1, Src::Imm(sh_o), RZ, Ctrl::stall(6));
            a.lop3(R_WORD, R_WORD, Src::Reg(R_T2), R_T3, 0xFE, Ctrl::stall(1));
        }
    }
    // Global dst: W_2b_bwd[(by * 2 + n_half) * K + bx * 32 + lane]
    a.lea(R_T2, R_BY, Src::Reg(R_T4), 1, None, Ctrl::stall(1)); // by * 2 + n_half
    a.lea(R_T3, R_BX, Src::Reg(R_LANE), 5, None, Ctrl::stall(6)); // bx * 32 + lane
    a.imad(R_T2, R_T2, Src::Cbuf(0, P_K), Src::Reg(R_T3), false, Ctrl::stall(6));
    a.mov(R_T4, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T2, Src::Reg(R_T4), Src::Cbuf(0, P_BWD_LO), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_WORD, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "pack_f32_to_ternary2b_dual_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 1,
        smem_bytes: 32 * 33 * 4, // 4224 B -> zero bank conflicts on transpose!
        block_x: 256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_quantize_pack_dual_and_emit() {
        let n = 32usize;
        let k = 64usize;
        let mut w = vec![0.0f32; n * k];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = (((i * 19 + 7) % 23) as f32 - 11.0) * 0.1;
        }
        let (gamma, trits, fwd, bwd) = cpu_quantize_pack_dual(&w, n, k);
        assert!(gamma > 0.4 && gamma < 0.7);
        assert_eq!(fwd.len(), (k / 16) * n);
        assert_eq!(bwd.len(), (n / 16) * k);
        // Check forward & backward unpack consistency on random spots
        for r in 0..n {
            for c in 0..k {
                let w_fwd = fwd[(c / 16) * n + r];
                let j_fwd = (c % 16) / 2;
                let (lo, hi) = crate::ternary_sm70::unpack_pair_f16_bits(w_fwd, j_fwd);
                let h = if c % 2 == 0 { lo } else { hi };
                let val_fwd = match h { 0x0000 => 0, 0x4000 => 1, 0xC000 => -1, _ => panic!() };
                assert_eq!(val_fwd, trits[r * k + c]);

                let w_bwd = bwd[(r / 16) * k + c];
                let j_bwd = (r % 16) / 2;
                let (lo_b, hi_b) = crate::ternary_sm70::unpack_pair_f16_bits(w_bwd, j_bwd);
                let hb = if r % 2 == 0 { lo_b } else { hi_b };
                let val_bwd = match hb { 0x0000 => 0, 0x4000 => 1, 0xC000 => -1, _ => panic!() };
                assert_eq!(val_bwd, trits[r * k + c]);
            }
        }
        let k1 = emit_absmean_reduce_sm70();
        let k2 = emit_pack_f32_to_ternary2b_dual_sm70();
        assert!(k1.code.len() % 128 == 0 && k2.code.len() % 128 == 0);
    }
}
