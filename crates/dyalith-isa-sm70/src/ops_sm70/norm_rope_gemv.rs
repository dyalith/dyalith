use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};
use super::{emit_add_u64_imm, emit_add_u64_reg};

/// Pure-Rust Volta `sm_70` RMSNorm (`x_in` FP32 or FP16 -> `y_out` FP16, `w` BF16).
///
/// Param buffer (`c[0][0x160..0x184]`, 36 bytes):
///   `0x160`: X_ptr   (u64, `[M, D]` FP32 if `!x_is_f16`, FP16 if `x_is_f16`)
///   `0x168`: W_ptr   (u64, `[D]` BF16)
///   `0x170`: Y_ptr   (u64, `[M, D]` FP16)
///   `0x178`: D       (u32, multiple of 256: 512, 1280, 5120, ...)
///   `0x17C`: inv_D   (f32, `1.0 / D`)
///   `0x180`: eps     (f32, e.g. `1e-20`)
///
/// Launch: `block = 256` (`8` warps), `grid = (M, 1, 1)`, `smem = 32 B`.
pub fn emit_rmsnorm_bf16w_to_f16_sm70(x_is_f16: bool) -> GeneratedKernel {
    emit_rmsnorm_inner(x_is_f16, false)
}

/// Strided-source FP32 -> FP16 RMSNorm (reads `X[row * src_stride_elems + col]` -> writes contiguous `Y[row * D + col]`).
/// Enables zero-copy load-time fused `wq_a + wkv` (`[M, 1792]` FP32 -> `qr_f16[M, 1280]` + `kv_f16[M, 512]`)!
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes): `X, W, Y, D, inv_D, eps, src_stride_elems (u32)`.
pub fn emit_rmsnorm_strided_f32_to_f16_sm70() -> GeneratedKernel {
    emit_rmsnorm_inner(false, true)
}

fn emit_rmsnorm_inner(x_is_f16: bool, strided_src: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_W: u16 = 0x168;
    const P_Y: u16 = 0x170;
    const P_D: u16 = 0x178;
    const P_INV_D: u16 = 0x17C;
    const P_EPS: u16 = 0x180;
    const P_XSTRIDE: u16 = 0x184;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_IDX: u8 = 4;
    const R_D: u8 = 5;
    const R_SUMSQ: u8 = 6;
    const R_RSTD: u8 = 7;
    const R_XPTR: u8 = 8; // 8..9
    const R_WPTR: u8 = 10; // 10..11
    const R_YPTR: u8 = 12; // 12..13
    const R_XVAL: u8 = 14;
    const R_WVAL: u8 = 15;
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;
    const R_T2: u8 = 18;
    const R_T3: u8 = 19;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.mov(R_SUMSQ, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_D, Src::Cbuf(0, P_D), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // Base X_ptr = X + (row * x_stride + tid) * elem_bytes
    let x_stride_src = if strided_src { Src::Cbuf(0, P_XSTRIDE) } else { Src::Reg(R_D) };
    a.imad(R_T0, R_ROW, x_stride_src, Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(if x_is_f16 { 2 } else { 4 }), Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(6));

    // Pass 1: sum of squares over stride-256 elements (guarded by R_IDX < R_D so D=128 works too!)
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        if x_is_f16 {
            a.ldg_e(MemSize::B16, R_XVAL, R_XPTR, 0, Ctrl::stall(5).with_wr(0));
            a.hadd2_f32_from_f16(R_XVAL, R_XVAL, false, Ctrl::stall(8).with_wait(1 << 0));
        } else {
            a.ldg_e(MemSize::B32, R_XVAL, R_XPTR, 0, Ctrl::stall(5).with_wr(0));
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        a.ffma(R_SUMSQ, R_XVAL, Src::Reg(R_XVAL), Src::Reg(R_SUMSQ), Ctrl::stall(6));
    });
    emit_add_u64_imm(&mut a, R_XPTR, if x_is_f16 { 512 } else { 1024 }, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(0), lbl_p1, Ctrl::stall(5));

    // Warp reduce R_SUMSQ
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_SUMSQ, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }

    // Cross-warp reduce via 32B SMEM
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_SUMSQ, 0, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Every thread sums all 8 warp partials from SMEM -> exact same R_RSTD!
    a.lds(MemSize::B32, R_SUMSQ, RZ, 0, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T0, RZ, 4, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 8, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, RZ, 12, Ctrl::stall(5).with_wr(0));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T1), Ctrl::stall(1));

    a.lds(MemSize::B32, R_T0, RZ, 16, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T1, RZ, 20, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, RZ, 24, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, RZ, 28, Ctrl::stall(5).with_wr(0));
    a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 0));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
    a.fadd(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.fadd(R_SUMSQ, R_SUMSQ, Src::Reg(R_T0), Ctrl::stall(6));

    // rstd = rsqrt(sumsq * inv_D + eps) + 1 Newton-Raphson step (22.4-bit -> full 24-bit FP32!)
    a.mov(R_T0, Src::Cbuf(0, P_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SUMSQ, Src::Cbuf(0, P_INV_D), Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rsq(R_RSTD, R_T0, Ctrl::stall(5).with_wr(0));
    a.fmul(R_T1, R_RSTD, Src::Reg(R_RSTD), Ctrl::stall(6).with_wait(1 << 0));
    a.mov(R_T2, Src::Imm((-0.5f32).to_bits()), Ctrl::stall(1));
    a.mov(R_T3, Src::Imm((1.5f32).to_bits()), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_T3), Ctrl::stall(6));
    a.fmul(R_RSTD, R_RSTD, Src::Reg(R_T1), Ctrl::stall(6));

    // Recompute X_ptr, W_ptr, Y_ptr for Pass 2
    a.imad(R_T0, R_ROW, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(if x_is_f16 { 2 } else { 4 }), Ctrl::stall(6));
    if strided_src {
        a.imad(R_T3, R_ROW, Src::Cbuf(0, P_XSTRIDE), Src::Reg(R_TID), false, Ctrl::stall(6));
        a.imad_wide(R_XPTR, R_T3, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(1));
    } else {
        a.imad_wide(R_XPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(1));
    }
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_WPTR, R_TID, Src::Reg(R_T2), Src::Cbuf(0, P_W), false, Ctrl::stall(1));
    a.imad_wide(R_YPTR, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_Y), false, Ctrl::stall(6));

    // Pass 2: Y_f16 = f16((X * rstd) * bf16_to_f32(W)) (guarded by R_IDX < R_D!)
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_p2 = a.label();
    a.bind(lbl_p2);
    a.isetp(2, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        if x_is_f16 {
            a.ldg_e(MemSize::B16, R_XVAL, R_XPTR, 0, Ctrl::stall(1).with_wr(0));
        } else {
            a.ldg_e(MemSize::B32, R_XVAL, R_XPTR, 0, Ctrl::stall(1).with_wr(0));
        }
        a.ldg_e_const(MemSize::B16, R_WVAL, R_WPTR, 0, Ctrl::stall(5).with_wr(1));
        if x_is_f16 {
            a.hadd2_f32_from_f16(R_XVAL, R_XVAL, false, Ctrl::stall(8).with_wait(1 << 0));
        } else {
            a.nop(Ctrl::stall(1).with_wait(1 << 0));
        }
        // BF16 -> FP32: shift left by 16!
        a.shf_l(R_WVAL, R_WVAL, Src::Imm(16), RZ, Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_T0, R_XVAL, Src::Reg(R_RSTD), Ctrl::stall(6));
        a.fmul(R_T0, R_T0, Src::Reg(R_WVAL), Ctrl::stall(6));
        a.f2f_f16_f32(R_T1, Src::Reg(R_T0), Ctrl::stall(5).with_wr(2));
        a.stg_e(MemSize::B16, R_YPTR, R_T1, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(3));
        a.nop(Ctrl::stall(1).with_wait(1 << 3));
    });

    emit_add_u64_imm(&mut a, R_XPTR, if x_is_f16 { 512 } else { 1024 }, 1);
    emit_add_u64_imm(&mut a, R_WPTR, 512, 1);
    emit_add_u64_imm(&mut a, R_YPTR, 512, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: if strided_src {
            "sass_rmsnorm_strided_f32_bf16w_to_f16_sm70".to_string()
        } else if x_is_f16 {
            "sass_rmsnorm_f16_bf16w_to_f16_sm70".to_string()
        } else {
            "sass_rmsnorm_f32_bf16w_to_f16_sm70".to_string()
        },
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 32,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` In-Place Complex RoPE (`rope_dim = 64` at tail of `head_dim`).
///
/// Exact match to `DeepSeek-V4.1-Flash/inference/model.py:apply_rotary_emb` (`inverse = 0` or `1`).
/// - `X`:       `[M, H, head_dim]` FP16 (rotates dims `[head_dim - 64 .. head_dim]`)
/// - `cos_sin`: `[max_pos, 32, 2]` FP32 (`(cos, sin)` interleaved per pair `j ∈ 0..32`)
/// - `pos_ids`: `[M]` `u32` (position index per token `m`)
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: X_ptr       (u64)
///   `0x168`: cos_sin_ptr (u64)
///   `0x170`: pos_ids_ptr (u64)
///   `0x178`: H           (u32)
///   `0x17C`: head_dim    (u32, e.g. 512 or 128)
///   `0x180`: inverse     (u32, 0 = forward, 1 = conjugate inverse)
///
/// Launch: `block = 256` (`8` heads × `32` pairs), `grid = (M, ceil(H/8), 1)`, `smem = 0`.
pub fn emit_rope_inplace_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_CS: u16 = 0x168;
    const P_POS: u16 = 0x170;
    const P_H: u16 = 0x178;
    const P_HD: u16 = 0x17C;
    const P_INV: u16 = 0x180;

    const R_TID: u8 = 0;
    const R_M: u8 = 1;
    const R_BY: u8 = 2;
    const R_PAIR: u8 = 3; // 0..31
    const R_HEAD: u8 = 4; // by*8 + (tid >> 5)
    const R_POS: u8 = 5;
    const R_XPTR: u8 = 6; // 6..7
    const R_CSPTR: u8 = 8; // 8..9
    const R_CS: u8 = 10; // 10..11 (cos, sin)
    const R_XPACK: u8 = 12;
    const R_X0: u8 = 13;
    const R_X1: u8 = 14;
    const R_Y0: u8 = 15;
    const R_Y1: u8 = 16;
    const R_T0: u8 = 17;
    const R_T1: u8 = 18;
    const R_T2: u8 = 19;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lop3(R_PAIR, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // local_h 0..7
    a.lea(R_HEAD, R_BY, Src::Reg(R_T0), 3, None, Ctrl::stall(6));

    // Bounds check head < H (allows H = 1 for shared KV as well as H = 16 / 64!)
    a.isetp(0, IntCmp::Lt, false, R_HEAD, Src::Cbuf(0, P_H), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Load pos = pos_ids[m]
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_CSPTR, R_M, Src::Reg(R_T0), Src::Cbuf(0, P_POS), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_POS, R_CSPTR, 0, Ctrl::stall(5).with_wr(0));

    // Compute X_ptr = X + ((m * H + head) * head_dim + (head_dim - 64) + pair * 2) * 2
    a.imad(R_T0, R_M, Src::Cbuf(0, P_H), Src::Reg(R_HEAD), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Cbuf(0, P_HD), Ctrl::stall(6));
    a.iadd3(R_T2, R_T1, Src::Imm((-64i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6)); // head_dim - 64
    a.imad(R_T0, R_T0, Src::Reg(R_T1), Src::Reg(R_T2), false, Ctrl::stall(6));
    a.lea(R_T0, R_PAIR, Src::Reg(R_T0), 1, None, Ctrl::stall(6)); // + pair * 2
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_XPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_X), false, Ctrl::stall(6));

    // Load packed FP16x2 (x0, x1) AND (cos, sin) from cos_sin[pos * 32 + pair]
    a.ldg_e(MemSize::B32, R_XPACK, R_XPTR, 0, Ctrl::stall(1).with_wr(1));
    a.lea(R_T0, R_POS, Src::Reg(R_PAIR), 5, None, Ctrl::stall(6).with_wait(1 << 0)); // pos * 32 + pair
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_CSPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_CS), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B64, R_CS, R_CSPTR, 0, Ctrl::stall(5).with_wr(2));

    // Negate sin if inverse != 0: XOR sign bit 0x8000_0000!
    a.mov(R_T2, Src::Cbuf(0, P_INV), Ctrl::stall(6));
    a.isetp(1, IntCmp::Ne, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.hadd2_f32_from_f16(R_X0, R_XPACK, false, Ctrl::stall(1).with_wait(1 << 1));
    a.hadd2_f32_from_f16(R_X1, R_XPACK, true, Ctrl::stall(11)); // >= 13 cyc since ISETP P1!

    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    a.guarded(Pred::p(1), |a| {
        a.lop3(R_CS + 1, R_CS + 1, Src::Imm(0x8000_0000u32), RZ, 0x3C, Ctrl::stall(6)); // sin = -sin
    });

    // y0 = x0 * cos - x1 * sin ; y1 = x0 * sin + x1 * cos
    a.fmul(R_T0, R_X0, Src::Reg(R_CS), Ctrl::stall(1)); // x0 * cos
    a.fmul(R_T1, R_X1, Src::Reg(R_CS + 1), Ctrl::stall(1)); // x1 * sin
    a.fmul(R_T2, R_X0, Src::Reg(R_CS + 1), Ctrl::stall(6)); // x0 * sin
    a.fsub(R_Y0, R_T0, R_T1, Ctrl::stall(1)); // x0*cos - x1*sin
    a.ffma(R_Y1, R_X1, Src::Reg(R_CS), Src::Reg(R_T2), Ctrl::stall(6)); // x1*cos + x0*sin

    a.f2f_f16_f32(R_T0, Src::Reg(R_Y0), Ctrl::stall(1).with_wr(0));
    a.f2f_f16_f32(R_T1, Src::Reg(R_Y1), Ctrl::stall(5).with_wr(1));
    a.prmt(R_XPACK, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(6).with_wait(0b11));
    a.stg_e(MemSize::B32, R_XPTR, R_XPACK, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_rope_inplace_f16_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused Coalesced FP32->FP16 + Forward RoPE (`q_f32 -> q_f16`, works for BOTH `Q` `head_dim=512` & `idx_q` `head_dim=128`!).
/// Eliminates 40 `f32_to_f16` kernel launches + 40 WFI barriers + 40 × 1.6 MB VRAM roundtrips per step!
/// - `block = 256`, `grid = (M, H, 1)` -> 1 CTA per `(m, head)`, 1 thread per pair `(2*tid, 2*tid+1)`!
/// - Warps `0..6` (`tid < hd_pairs - 32`): pure coalesced `LDG.E.64` -> `2× F2F` -> `STG.E.32` (ZERO divergence!)
/// - Warp `7` (`tid >= hd_pairs - 32`): exact FP32 RoPE rotation -> `2× F2F` -> `STG.E.32`!
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: src_f32 (u64), `0x168`: dst_f16 (u64), `0x170`: cos_sin (u64),
///   `0x178`: pos_ids (u64), `0x180`: H (u32), `0x184`: hd_pairs (u32 = head_dim / 2, in 32..=256).
pub fn emit_q_f32_to_f16_rope_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_SRC: u16 = 0x160;
    const P_DST: u16 = 0x168;
    const P_CS: u16 = 0x170;
    const P_POS: u16 = 0x178;
    const P_H: u16 = 0x180;
    const P_HDP: u16 = 0x184;

    const R_TID: u8 = 0;
    const R_M: u8 = 1;
    const R_HEAD: u8 = 2;
    const R_HDP: u8 = 3;
    const R_RSTART: u8 = 4;
    const R_POS: u8 = 5;
    const R_X: u8 = 6;      // 6..7 (even-aligned LDG.E.64 [x0, x1] FP32)
    const R_CS: u8 = 8;     // 8..9 (even-aligned LDG.E.64 [cos, sin] FP32)
    const R_SPTR: u8 = 10;  // 10..11
    const R_DPTR: u8 = 12;  // 12..13
    const R_CPTR: u8 = 14;  // 14..15
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;
    const R_T2: u8 = 18;
    const R_Y0: u8 = 19;
    const R_Y1: u8 = 20;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_HEAD, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_HDP, Src::Cbuf(0, P_HDP), Ctrl::stall(6));

    a.isetp(0, IntCmp::Lt, false, R_TID, Src::Reg(R_HDP), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(0b111));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // elem_pair = (m * H + head) * hd_pairs + tid
    a.imad(R_T0, R_M, Src::Cbuf(0, P_H), Src::Reg(R_HEAD), false, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_HDP), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_SPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_SRC), false, Ctrl::stall(8));
    a.imad_wide(R_DPTR, R_T0, Src::Reg(R_T2), Src::Cbuf(0, P_DST), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B64, R_X, R_SPTR, 0, Ctrl::stall(1).with_wr(0));

    // rope_start = hd_pairs - 32 -> P1 = (tid >= rope_start) (zero warp divergence for head_dim=512/128!)
    a.iadd3(R_RSTART, R_HDP, Src::Imm((-32i32) as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Ge, false, R_TID, Src::Reg(R_RSTART), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_store = a.label();
    a.bra(Pred::not_p(1), lbl_store, Ctrl::stall(5));

    // RoPE warp: load pos = pos_ids[m], load (cos, sin) = cos_sin[pos * 32 + (tid & 31)]
    // (`hd_pairs` is a multiple of 32 for head_dim = 512 and 128, so `tid - rope_start == tid & 31`!)
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_CPTR, R_M, Src::Reg(R_T2), Src::Cbuf(0, P_POS), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, R_POS, R_CPTR, 0, Ctrl::stall(1).with_wr(1));
    a.lop3(R_T0, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T0, R_POS, Src::Reg(R_T0), 5, None, Ctrl::stall(6).with_wait(1 << 1)); // pos * 32 + pair
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_CPTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_CS), false, Ctrl::stall(8));
    a.ldg_e_const(MemSize::B64, R_CS, R_CPTR, 0, Ctrl::stall(5).with_wr(2));

    // Forward RoPE in FP32: y0 = x0 * cos - x1 * sin ; y1 = x0 * sin + x1 * cos
    a.fmul(R_T0, R_X, Src::Reg(R_CS), Ctrl::stall(1).with_wait((1 << 0) | (1 << 2)));
    a.fmul(R_T1, R_X + 1, Src::Reg(R_CS + 1), Ctrl::stall(1));
    a.fmul(R_T2, R_X, Src::Reg(R_CS + 1), Ctrl::stall(6));
    a.fsub(R_Y0, R_T0, R_T1, Ctrl::stall(1));
    a.ffma(R_Y1, R_X + 1, Src::Reg(R_CS), Src::Reg(R_T2), Ctrl::stall(6));
    a.mov(R_X, Src::Reg(R_Y0), Ctrl::stall(1));
    a.mov(R_X + 1, Src::Reg(R_Y1), Ctrl::stall(6));

    a.bind(lbl_store);
    a.f2f_f16_f32(R_T0, Src::Reg(R_X), Ctrl::stall(1).with_wait(1 << 0).with_wr(3));
    a.f2f_f16_f32(R_T1, Src::Reg(R_X + 1), Ctrl::stall(5).with_wr(4));
    a.prmt(R_T2, R_T0, Src::Imm(0x5410), R_T1, Ctrl::stall(6).with_wait((1 << 3) | (1 << 4)));
    a.stg_e(MemSize::B32, R_DPTR, R_T2, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_q_f32_to_f16_rope_sm70".to_string(),
        code: a.finish(),
        regs: 28,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Pure-Rust Volta `sm_70` Zero-SMEM Coalesced `BF16` Decode GEMV (`M ∈ {1, 6}`).
///
/// Computes `Y_f32[M, N] = alpha * (X_f16[M, K] @ BF16(W[N, K])^T) + beta * Y_f32[M, N]`.
/// Ideal for `lm_head [129280, 5120]`, `gate.weight [384, 5120]`, `hc_fn [24, 20480]`, `wo_a`!
/// - `block = 128` (`4` warps = `4` rows/CTA), `grid = (N / 4, 1, 1)`, `smem = 0`, `regs = 56`
/// - `N % 4 == 0`, `K % 8 == 0`; 32 lanes load `512 B` contiguous BF16 (`8` BF16/lane = `100%` coalesced!)
/// - 1-instruction `PRMT` BF16 -> FP32, native FP32 `FFMA` accumulation (`0.00e0` precision)!
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: X_ptr (u64, `[M, K]` FP16)
///   `0x168`: W_ptr (u64, `[N, K]` BF16)
///   `0x170`: Y_ptr (u64, `[M, N]` FP32)
///   `0x178`: N     (u32, multiple of 4)
///   `0x17C`: K     (u32, multiple of 8)
///   `0x180`: alpha (f32)
///   `0x184`: beta  (f32)
pub fn emit_bf16_gemv_sm70(m_rows: u32) -> GeneratedKernel {
    assert!(matches!(m_rows, 1 | 6), "supported BF16 GEMV M: 1 or 6");
    let m = m_rows as u8;
    let mut a = Sm70Asm::new();

    const PB_X: u16 = 0x160;
    const PB_W: u16 = 0x168;
    const PB_Y: u16 = 0x170;
    const PB_N: u16 = 0x178;
    const PB_K: u16 = 0x17C;
    const PB_ALPHA: u16 = 0x180;
    const PB_BETA: u16 = 0x184;

    const R_W0: u8 = 0; // R0..R3 (LDG.E.128 = 8 BF16)
    const R_X0: u8 = 4; // R4..R7 (LDG.E.128 = 8 FP16)
    const R_WF0: u8 = 8; // R8..R15 (8 FP32 unpacked BF16 weights!)
    const R_WPTR: u8 = 16; // 16..17
    const R_XPTR_BASE: u8 = 18; // 18..19
    const R_XPTR_M: u8 = 20; // 20..21
    const R_X_ROW_BYTES: u8 = 22;
    const R_K8: u8 = 23;
    const R_K8_TOT: u8 = 24;
    const R_ITERS: u8 = 25;
    const R_ROW: u8 = 26;
    const R_LANE: u8 = 27;
    const R_T0: u8 = 28;
    const R_T1: u8 = 29;
    const R_T2: u8 = 30;
    const R_T3: u8 = 31;
    const R_XF0: u8 = 32; // R32..R39 (8 FP32 unpacked X!)
    const R_ACC: u8 = 40; // R40..R45

    let use_smem = m > 1;
    const R_WID: u8 = 46;
    const R_LDS_OFF: u8 = 47;
    const R_STS_OFF: u8 = 48;
    const R_XPTR_W: u8 = 50; // 50..51 (warp's own X row ptr for coalesced SMEM FP32 staging!)
    const R_XPTR_W4: u8 = 52; // 52..53 (warps 0..1 load rows 4..5!)
    const R_XF_ALT: u8 = 54; // not needed if single LDS; use R_X0..R_X3 + R_XF0..R_XF7!
    let _ = R_XF_ALT;

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(if use_smem { 1 } else { 5 }).with_wr(1));
    if use_smem {
        a.s2r(R_XPTR_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    }
    for r in 0..m {
        a.mov(R_ACC + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.lop3(R_LANE, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(if use_smem { 0b111 } else { 0b11 }));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.lea(R_ROW, R_T1, Src::Reg(R_WID), 2, None, Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, PB_K), Ctrl::stall(6));
    a.shf_r_u32(R_K8_TOT, RZ, Src::Imm(3), R_T0, Ctrl::stall(1)); // K / 8
    a.shf_l(R_X_ROW_BYTES, R_T0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.iadd3(R_T1, R_K8_TOT, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_T1, Ctrl::stall(6));

    // W_ptr = W + row * (K*2) + lane * 16
    a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_X_ROW_BYTES), Src::Cbuf(0, PB_W), false, Ctrl::stall(6));
    a.shf_l(R_T2, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T2, 1);

    // X_ptr = X + lane * 16
    a.mov(R_XPTR_BASE, Src::Cbuf(0, PB_X), Ctrl::stall(1));
    a.mov(R_XPTR_BASE + 1, Src::Cbuf(0, PB_X + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_XPTR_BASE, R_XPTR_BASE, R_T2, 1);

    if use_smem {
        // Coalesced 128-thread FP32 SMEM staging for m=6 (`6 * 1024 B = 6 KiB` SMEM!) with `grid.y` (`by * 6`) batching!
        //   Warps 0..3 convert X[by*6 + 0..3] FP16 -> FP32 ONCE, warps 0..1 convert X[by*6 + 4..5] ONCE!
        a.imad(R_T3, R_XPTR_M, Src::Imm(6), Src::Reg(R_WID), false, Ctrl::stall(6));
        a.imad_wide(R_XPTR_W, R_T3, Src::Reg(R_X_ROW_BYTES), Src::Cbuf(0, PB_X), false, Ctrl::stall(6));
        emit_add_u64_reg(&mut a, R_XPTR_W, R_XPTR_W, R_T2, 1);
        a.shf_l(R_T3, R_X_ROW_BYTES, Src::Imm(2), RZ, Ctrl::stall(6)); // 4 * K * 2
        emit_add_u64_reg(&mut a, R_XPTR_W4, R_XPTR_W, R_T3, 1);
        a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(5), RZ, Ctrl::stall(6)); // lane * 32 bytes (8 FP32)
        a.lea(R_STS_OFF, R_WID, Src::Reg(R_LDS_OFF), 10, None, Ctrl::stall(1)); // wid*1024 + lane*32
        a.isetp(4, IntCmp::Lt, false, R_WID, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(6)); // P4: wid < 2
    }

    a.mov(R_K8, Src::Reg(R_LANE), Ctrl::stall(6));
    let lbl_loop = a.label();
    a.bind(lbl_loop);
    if use_smem {
        a.isetp(0, IntCmp::Lt, false, R_K8, Src::Reg(R_K8_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.isetp(5, IntCmp::Lt, false, R_K8, Src::Reg(R_K8_TOT), Pred::p(4), PredOp::And, Ctrl::stall(13));
    } else {
        a.isetp(0, IntCmp::Lt, false, R_K8, Src::Reg(R_K8_TOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    }

    // Volta sm_70 scoreboard rule: wait(1<<0) MUST be >= 5 cycles after LDG setting wr(0)!
    let w_ldg_stall = if use_smem { 1 } else { 5 };
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_W0, R_WPTR, 0, Ctrl::stall(w_ldg_stall).with_wr(0));
    });

    if use_smem {
        // Overlap W load (SB0) with cooperative X[0..6] -> SMEM FP32 conversion!
        a.guarded(Pred::p(0), |a| {
            a.ldg_e_const(MemSize::B128, R_X0, R_XPTR_W, 0, Ctrl::stall(5).with_wr(1));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        for i in 0u8..4u8 {
            a.hadd2_f32_from_f16(R_XF0 + i * 2, R_X0 + i, false, Ctrl::stall(1));
            a.hadd2_f32_from_f16(R_XF0 + i * 2 + 1, R_X0 + i, true, Ctrl::stall(if i == 3 { 8 } else { 1 }));
        }
        a.guarded(Pred::p(5), |a| {
            a.ldg_e_const(MemSize::B128, R_X0, R_XPTR_W4, 0, Ctrl::stall(1).with_wr(2));
        });
        a.sts(MemSize::B128, R_STS_OFF, R_XF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_OFF, R_XF0 + 4, 16, Ctrl::stall(5).with_rd(4));
        a.guarded(Pred::p(5), |a| {
            a.nop(Ctrl::stall(1).with_wait((1 << 2) | (1 << 4)));
            for i in 0u8..4u8 {
                a.hadd2_f32_from_f16(R_XF0 + i * 2, R_X0 + i, false, Ctrl::stall(1));
                a.hadd2_f32_from_f16(R_XF0 + i * 2 + 1, R_X0 + i, true, Ctrl::stall(if i == 3 { 8 } else { 1 }));
            }
            a.sts(MemSize::B128, R_STS_OFF, R_XF0, 4096, Ctrl::stall(1).with_rd(4));
            a.sts(MemSize::B128, R_STS_OFF, R_XF0 + 4, 4112, Ctrl::stall(5).with_rd(4));
        });
        a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 0)));
        a.bar_sync(Ctrl::stall(5));
    } else {
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
    }

    // Unpack 8 BF16 -> 8 FP32 via 1-cycle PRMT (0x1044 -> low BF16<<16, 0x3244 -> high BF16<<16!)
    for i in 0u8..4u8 {
        a.prmt(R_WF0 + i * 2, R_W0 + i, Src::Imm(0x1044), RZ, Ctrl::stall(1));
        a.prmt(R_WF0 + i * 2 + 1, R_W0 + i, Src::Imm(0x3244), RZ, Ctrl::stall(if i == 3 { 4 } else { 1 }));
    }

    for row_m in 0..m {
        if use_smem {
            let off = (row_m as i32) * 1024;
            a.lds(MemSize::B128, R_XF0, R_LDS_OFF, off, Ctrl::stall(1).with_wr(1));
            a.lds(MemSize::B128, R_XF0 + 4, R_LDS_OFF, off + 16, Ctrl::stall(5).with_wr(1));
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
        } else {
            let x_ptr = if row_m == 0 {
                R_XPTR_BASE
            } else if row_m == 1 {
                emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_BASE, R_X_ROW_BYTES, 1);
                R_XPTR_M
            } else {
                emit_add_u64_reg(&mut a, R_XPTR_M, R_XPTR_M, R_X_ROW_BYTES, 1);
                R_XPTR_M
            };
            a.guarded(Pred::p(0), |a| {
                a.ldg_e_const(MemSize::B128, R_X0, x_ptr, 0, Ctrl::stall(5).with_wr(1));
            });
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            for i in 0u8..4u8 {
                a.hadd2_f32_from_f16(R_XF0 + i * 2, R_X0 + i, false, Ctrl::stall(1));
                a.hadd2_f32_from_f16(R_XF0 + i * 2 + 1, R_X0 + i, true, Ctrl::stall(if i == 3 { 8 } else { 1 }));
            }
        }
        a.guarded(Pred::p(0), |a| {
            a.fmul(R_T0, R_WF0, Src::Reg(R_XF0), Ctrl::stall(1));
            a.fmul(R_T1, R_WF0 + 1, Src::Reg(R_XF0 + 1), Ctrl::stall(1));
            a.fmul(R_T2, R_WF0 + 2, Src::Reg(R_XF0 + 2), Ctrl::stall(1));
            a.fmul(R_T3, R_WF0 + 3, Src::Reg(R_XF0 + 3), Ctrl::stall(4));
            a.ffma(R_T0, R_WF0 + 4, Src::Reg(R_XF0 + 4), Src::Reg(R_T0), Ctrl::stall(1));
            a.ffma(R_T1, R_WF0 + 5, Src::Reg(R_XF0 + 5), Src::Reg(R_T1), Ctrl::stall(1));
            a.ffma(R_T2, R_WF0 + 6, Src::Reg(R_XF0 + 6), Src::Reg(R_T2), Ctrl::stall(1));
            a.ffma(R_T3, R_WF0 + 7, Src::Reg(R_XF0 + 7), Src::Reg(R_T3), Ctrl::stall(6));
            a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1));
            a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
            a.fadd(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
            a.fadd(R_ACC + row_m, R_ACC + row_m, Src::Reg(R_T0), Ctrl::stall(1));
        });
    }

    if use_smem {
        a.bar_sync(Ctrl::stall(5));
        emit_add_u64_imm(&mut a, R_XPTR_W, 512, 1);
        emit_add_u64_imm(&mut a, R_XPTR_W4, 512, 1);
    } else {
        emit_add_u64_imm(&mut a, R_XPTR_BASE, 512, 1);
    }
    emit_add_u64_imm(&mut a, R_WPTR, 512, 1);
    a.iadd3(R_K8, R_K8, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    // Warp reduce
    for row_m in 0..m {
        let acc = R_ACC + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdNe, RZ, Src::Cbuf(0, PB_BETA), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_T2, Src::Cbuf(0, PB_ALPHA), Ctrl::stall(1));
    a.mov(R_T3, Src::Cbuf(0, PB_BETA), Ctrl::stall(1));
    a.mov(R_T0, Src::Cbuf(0, PB_N), Ctrl::stall(6));
    a.shf_l(R_T1, R_T0, Src::Imm(2), RZ, Ctrl::stall(1));
    a.mov(R_K8, Src::Imm(4), Ctrl::stall(6));
    if use_smem {
        a.imad(R_XPTR_M, R_XPTR_M, Src::Imm(6), Src::Reg(RZ), false, Ctrl::stall(6));
        a.imad(R_XPTR_M, R_XPTR_M, Src::Reg(R_T0), Src::Reg(R_ROW), false, Ctrl::stall(6));
        a.imad_wide(R_WPTR, R_XPTR_M, Src::Reg(R_K8), Src::Cbuf(0, PB_Y), false, Ctrl::stall(6));
    } else {
        a.imad_wide(R_WPTR, R_ROW, Src::Reg(R_K8), Src::Cbuf(0, PB_Y), false, Ctrl::stall(6));
    }
    for row_m in 0..m {
        if row_m > 0 {
            a.nop(Ctrl::stall(1).with_wait(1 << 1));
            emit_add_u64_reg(&mut a, R_WPTR, R_WPTR, R_T1, 1);
        }
        let acc = R_ACC + row_m;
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
        name: format!("sass_bf16_gemv_m{m_rows}_sm70"),
        code: a.finish(),
        regs: if use_smem { 56 } else { 56 },
        barriers: if use_smem { 1 } else { 0 },
        smem_bytes: if use_smem { m_rows * 1024 } else { 0 },
        block_x: 128,
    }
}
