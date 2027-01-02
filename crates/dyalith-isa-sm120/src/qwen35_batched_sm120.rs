//! High-throughput Blackwell (`sm_120a`) fused, multi-token batched (`M = 4, 8`),
//! and Tensor Core (`HMMA.16816.BF16`) prefill kernels for Qwen3.5 hybrid DeltaNet + GQA.
//!
//! Ported directly from Dyalith's V100S (`sm_70`) production architecture:
//! - Fused residual add + vectorized RMSNorm (`res_add_rmsnorm_f32_sm120`)
//! - Zero-DMA GPU-resident Q4_G32 embedding lookup (`embed_lookup_q4g32_f32_sm120`)
//! - Packed `gate||up` SwiGLU (`swiglu_packed_f32_sm120`)
//! - Register-resident multi-token Conv1D + Gated DeltaNet with separate `state_in`/`state_out`
//!   pointers for zero-copy speculative checkpoints & bit-exact rollback
//! - Multi-token QK-Norm+RoPE (direct `k_cache` write), causal GQA FlashDecoding, and 2-stage argmax
//! - `M`-batched (`M = 4, 8`) GDDR7-saturated quantized GEMVs (`Q4_G32`, `Q5_G32`, `Q6_G16`, `Q8_G32`)
//!   reading each weight tile ONCE across all `M` tokens
//! - Linear-coalesced `Q4/Q5/Q6 -> BF16` dequantizers + `f32 -> BF16` padded cast feeding
//!   Blackwell's `102 TFLOP/s` `HMMA.16816.F32.BF16` Tensor Core GEMM for multi-thousand tok/s prefill.
//!
//! Zero CUDA libraries, zero external crates, zero `unsafe`.

use crate::sass_sm120::{
    CmpOp, Ctrl, GeneratedKernelSm120, LdsmMode, MemWidth, MufuOp, Pred, SReg, Sm120Asm, RZ, URZ,
    SM120_CBUF0_PARAM_BASE,
};

fn emit_warp_sum_f32(a: &mut Sm120Asm, val_reg: u8, tmp_reg: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_reg, val_reg, delta, Ctrl::stall(2).wr(5));
        a.fadd(val_reg, val_reg, tmp_reg, false, Ctrl::alu_stall().wait_bar(5));
    }
}

fn emit_warp_argmax_f32(a: &mut Sm120Asm, val_reg: u8, idx_reg: u8, tmp_v: u8, tmp_i: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_v, val_reg, delta, Ctrl::stall(1).wr(5));
        a.shfl_bfly(tmp_i, idx_reg, delta, Ctrl::stall(2).wr(5));
        a.fsetp(CmpOp::Gt, 0, tmp_v, val_reg, Ctrl::pred_stall().wait_bar(5));
        a.mov_reg_p(Pred::P(0), val_reg, tmp_v, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), idx_reg, tmp_i, Ctrl::alu_stall());
    }
}

/// Fused vectorized (`LDG.E.128`/`STG.E.128`) residual add + RMSNorm supporting `M` rows:
///   `x[r, i] = x[r, i] + delta[r, i]` (in-place update)
///   `y[r, i] = x[r, i] * rsqrt(mean_i(x[r, i]^2) + eps) * w[i]`
///
/// Launch with `grid = (M, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`, `H % 4 == 0`.
/// Eliminates all 64 `vec_add` launches + 64 full-GPU WFI stalls per token!
///
/// Params at `c[0x0][0x380]` (40 bytes):
/// `[p_x: u64, p_delta: u64, p_w: u64, p_y: u64, h_dim: u32, eps: f32]`.
pub fn emit_res_add_rmsnorm_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_x, R4:5=p_delta, R6:7=p_w, R8:9=p_y, R10=H, R11=eps, R12=tid, R13=row
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // row_off = row * (H * 4) -> advance p_x, p_delta, p_y
    a.shf_l_imm(14, 10, 2, Ctrl::alu_stall().wait_bar(1)); // H * 4
    a.imad(18, 13, 14, RZ, Ctrl::stall(1).wait_bar(2));
    a.imad_hi(19, 13, 14, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::stall(1));
    a.iadd64(4, 4, 18, Ctrl::stall(1));
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

    // Pass 1: vectorized 4-f32-per-thread x += delta and sum(x^2)
    a.mov_imm(15, 0, Ctrl::stall(1)); // acc_ss = 0.0
    a.shf_l_imm(16, 12, 2, Ctrl::alu_stall().wait_bar(0)); // i = tid * 4
    let l_p1 = a.new_label();
    let l_p1_end = a.new_label();
    a.bind_label(l_p1);
    a.isetp(CmpOp::Ge, false, 0, 16, 10, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_p1_end, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall()); // i * 4
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(20, 2, 18, Ctrl::stall(1)); // &x[i]
    a.iadd64(22, 4, 18, Ctrl::addr_stall()); // &delta[i]
    a.ldg(MemWidth::B128, 24, 20, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 28, 22, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.iadd_imm(16, 16, 1024, Ctrl::stall(1));
    a.fadd(24, 24, 28, false, Ctrl::stall(1).wait_bar(3).wait_bar(4));
    a.fadd(25, 25, 29, false, Ctrl::stall(1));
    a.fadd(26, 26, 30, false, Ctrl::stall(1));
    a.fadd(27, 27, 31, false, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 20, 24, desc_ur, 0, Ctrl::stall(1).rd(2));
    a.ffma(15, 24, 24, 15, Ctrl::alu_stall());
    a.ffma(15, 25, 25, 15, Ctrl::alu_stall());
    a.ffma(15, 26, 26, 15, Ctrl::alu_stall());
    a.ffma(15, 27, 27, 15, Ctrl::alu_stall().wait_bar(2));
    a.bra(l_p1, Ctrl::stall(5));
    a.bind_label(l_p1_end);

    // Block reduction across 8 warps via SMEM[0..32]
    emit_warp_sum_f32(&mut a, 15, 24);
    a.lop3_imm(25, 12, 31, RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32_imm(26, 12, 5, Ctrl::alu_stall()); // warp
    a.shf_l_imm(26, 26, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 25, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 26, 15, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    a.mov_imm(26, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 28, 26, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 32, 26, 16, Ctrl::stall(2).wr(4));
    a.fadd(15, 28, 29, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(28, 30, 31, false, Ctrl::alu_stall());
    a.fadd(15, 15, 28, false, Ctrl::alu_stall());
    a.fadd(32, 32, 33, false, Ctrl::alu_stall().wait_bar(4));
    a.fadd(34, 34, 35, false, Ctrl::alu_stall());
    a.fadd(32, 32, 34, false, Ctrl::alu_stall());
    a.fadd(15, 15, 32, false, Ctrl::alu_stall());

    // inv_rms = rsqrt(sum / H + eps) -> R15
    a.i2fp_s32(24, 10, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 24, 24, Ctrl::stall(4).wr(3));
    a.ffma(15, 15, 24, 11, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rsq, 15, 15, Ctrl::stall(4).wr(3));

    // Pass 2: vectorized y[i..i+4] = x[i..i+4] * inv_rms * w[i..i+4]
    a.shf_l_imm(16, 12, 2, Ctrl::alu_stall().wait_bar(3));
    let l_p2 = a.new_label();
    let l_p2_end = a.new_label();
    a.bind_label(l_p2);
    a.isetp(CmpOp::Ge, false, 0, 16, 10, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_p2_end, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(20, 2, 18, Ctrl::stall(1)); // &x[i]
    a.iadd64(22, 6, 18, Ctrl::stall(1)); // &w[i]
    a.iadd64(36, 8, 18, Ctrl::addr_stall()); // &y[i]
    a.ldg(MemWidth::B128, 24, 20, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 28, 22, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.iadd_imm(16, 16, 1024, Ctrl::stall(1));
    a.fmul(24, 24, 15, Ctrl::stall(1).wait_bar(3));
    a.fmul(25, 25, 15, Ctrl::stall(1));
    a.fmul(26, 26, 15, Ctrl::stall(1));
    a.fmul(27, 27, 15, Ctrl::alu_stall());
    a.fmul(24, 24, 28, Ctrl::stall(1).wait_bar(4));
    a.fmul(25, 25, 29, Ctrl::stall(1));
    a.fmul(26, 26, 30, Ctrl::stall(1));
    a.fmul(27, 27, 31, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 36, 24, desc_ur, 0, Ctrl::stall(2).rd(2));
    a.nop(Ctrl::stall(1).wait_bar(2));
    a.bra(l_p2, Ctrl::stall(5));
    a.bind_label(l_p2_end);

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "res_add_rmsnorm_f32_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// GPU-resident `Q4_G32_BF16` token embedding lookup for `M` tokens (0 CPU dequant, 0 CE DMA!).
///
/// Reads `tok = p_toks[cta_x]` (may reside in pinned sysmem!) and unpacks row `tok` of
/// `token_embd` (`p_qs: [V, H/2]`, `p_dm: [V, H/32]`) directly to `p_out[cta_x * H .. +H]` (`f32`).
/// Launch with `grid = (M, 1, 1)`, `block = (128, 1, 1)`, `H % 32 == 0`.
///
/// Params at `c[0x0][0x380]` (36 bytes):
/// `[p_qs: u64, p_dm: u64, p_toks: u64, p_out: u64, h_dim: u32]`.
pub fn emit_embed_lookup_q4g32_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qs, R4:5=p_dm, R6:7=p_toks, R8:9=p_out, R10=H, R11=tid, R12=cta_x (token idx)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // Load tok_id = p_toks[cta_x] -> R13
    a.shf_l_imm(14, 12, 2, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 14, Ctrl::addr_stall().wait_bar(1));
    a.ldg(MemWidth::B32, 13, 6, desc_ur, 0, Ctrl::stall(2).wait_bar(0).wr(3));

    // ng = H >> 5 (R16), row_qs_bytes = H >> 1 (R17), row_out_bytes = H << 2 (R18)
    a.shf_r_u32_imm(16, 10, 5, Ctrl::stall(1));
    a.shf_r_u32_imm(17, 10, 1, Ctrl::stall(1));
    a.shf_l_imm(18, 10, 2, Ctrl::alu_stall());

    // Advance p_out += cta_x * H * 4
    a.imad(14, 12, 18, RZ, Ctrl::stall(1));
    a.imad_hi(15, 12, 18, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 14, Ctrl::addr_stall());

    // Advance p_qs += tok_id * (H/2), p_dm += tok_id * ng * 4
    a.imad(14, 13, 17, RZ, Ctrl::stall(1).wait_bar(3));
    a.imad_hi(15, 13, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::addr_stall());
    a.shf_l_imm(17, 16, 2, Ctrl::alu_stall()); // ng * 4
    a.imad(14, 13, 17, RZ, Ctrl::stall(1));
    a.imad_hi(15, 13, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 14, Ctrl::addr_stall());

    // R19 = 16.0f (0x4180_0000), g = tid (R11)
    a.mov_imm(19, 0x4180_0000, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 11, 16, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // &qs[g*16] in R32:33, &dm[g*4] in R34:35, &out[g*128] in R36:37 (ZERO address-reg WAR hazards!)
    a.shf_l_imm(14, 11, 4, Ctrl::alu_stall()); // g * 16
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(32, 2, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 32, desc_ur, 0, Ctrl::stall(1).wr(3));

    a.shf_l_imm(14, 11, 2, Ctrl::alu_stall()); // g * 4
    a.iadd64(34, 4, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 24, 34, desc_ur, 0, Ctrl::stall(2).wr(4));

    a.shf_l_imm(14, 11, 7, Ctrl::alu_stall()); // g * 128
    a.iadd64(36, 8, 14, Ctrl::addr_stall());

    // Unpack d = R25, neg_m_bias = -(m + 16.0f * d) = R26
    a.shf_l_imm(25, 24, 16, Ctrl::stall(1).wait_bar(4));
    a.lop3_imm(26, 24, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(26, 25, 19, 26, Ctrl::alu_stall());
    a.lop3_imm(26, 26, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());

    for w in 0..4usize {
        let qreg = 20 + (w as u8);
        let out_off = (w as i32) * 32;
        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1).wait_bar(1) };
        // Lo 4 nibbles
        a.shf_l_imm(28, qreg, 19, c0);
        a.shf_l_imm(29, qreg, 15, Ctrl::stall(1));
        a.shf_l_imm(30, qreg, 11, Ctrl::stall(1));
        a.shf_l_imm(31, qreg, 7, Ctrl::alu_stall());
        a.lop3_imm(28, 28, 0x0078_0000, 19, 0xEA, Ctrl::stall(1));
        a.lop3_imm(29, 29, 0x0078_0000, 19, 0xEA, Ctrl::stall(1));
        a.lop3_imm(30, 30, 0x0078_0000, 19, 0xEA, Ctrl::stall(1));
        a.lop3_imm(31, 31, 0x0078_0000, 19, 0xEA, Ctrl::alu_stall());
        a.ffma(28, 28, 25, 26, Ctrl::stall(1));
        a.ffma(29, 29, 25, 26, Ctrl::stall(1));
        a.ffma(30, 30, 25, 26, Ctrl::stall(1));
        a.ffma(31, 31, 25, 26, Ctrl::alu_stall());
        a.stg(MemWidth::B128, 36, 28, desc_ur, out_off, Ctrl::stall(2).rd(1));

        // Hi 4 nibbles
        a.shf_l_imm(28, qreg, 3, Ctrl::stall(1).wait_bar(1));
        a.shf_r_u32_imm(29, qreg, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(30, qreg, 5, Ctrl::stall(1));
        a.shf_r_u32_imm(31, qreg, 9, Ctrl::alu_stall());
        a.lop3_imm(28, 28, 0x0078_0000, 19, 0xEA, Ctrl::stall(1));
        a.lop3_imm(29, 29, 0x0078_0000, 19, 0xEA, Ctrl::stall(1));
        a.lop3_imm(30, 30, 0x0078_0000, 19, 0xEA, Ctrl::stall(1));
        a.lop3_imm(31, 31, 0x0078_0000, 19, 0xEA, Ctrl::alu_stall());
        a.ffma(28, 28, 25, 26, Ctrl::stall(1));
        a.ffma(29, 29, 25, 26, Ctrl::stall(1));
        a.ffma(30, 30, 25, 26, Ctrl::stall(1));
        a.ffma(31, 31, 25, 26, Ctrl::alu_stall());
        a.stg(MemWidth::B128, 36, 28, desc_ur, out_off + 16, Ctrl::stall(2).rd(1));
    }

    a.iadd_imm(11, 11, 128, Ctrl::alu_stall().wait_bar(1));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "embed_lookup_q4g32_f32_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 0,
        smem_bytes: 0,
        block_x: 128,
    }
}

/// Multi-token vectorized (`LDG.128`/`STG.128`, 4 floats/thread) packed SwiGLU over
/// horizontally concatenated `[M, 2 * inter]` (`gate || up`) -> `[M, inter]` (`inter % 4 == 0`).
///
/// Launch with `grid = (((inter / 4) + 255) / 256, M, 1)`, `block = (256, 1, 1)`.
/// Params at `c[0x0][0x380]` (20 bytes): `[p_gate_up: u64, p_out: u64, inter: u32]`.
pub fn emit_swiglu_packed_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_gate_up, R4:5=p_out, R6=inter, R7=tid, R8=cta_x, R9=cta_y (token idx)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(7, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(9, SReg::CtaIdY, Ctrl::stall(2).wr(2));

    // i = (cta_x * 256 + tid) * 4
    a.imad_imm(10, 8, 256, 7, Ctrl::alu_stall().wait_bar(2));
    a.shf_l_imm(10, 10, 2, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 10, 6, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.imad(11, 9, 6, 10, Ctrl::stall(1)); // out_idx
    a.shf_l_imm(12, 6, 1, Ctrl::alu_stall()); // 2 * inter
    a.imad(13, 9, 12, 10, Ctrl::alu_stall()); // gate_idx
    a.iadd(14, 13, 6, Ctrl::alu_stall()); // up_idx

    a.imad_imm(16, 13, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 13, 4, RZ, Ctrl::alu_stall());
    a.iadd64(16, 2, 16, Ctrl::stall(1)); // &gate[0..4]

    a.imad_imm(18, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(19, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(18, 2, 18, Ctrl::stall(1)); // &up[0..4]

    a.imad_imm(20, 11, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(21, 11, 4, RZ, Ctrl::alu_stall());
    a.iadd64(20, 4, 20, Ctrl::addr_stall()); // &out[0..4]

    a.ldg(MemWidth::B128, 24, 16, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // gate R24..27
    a.ldg(MemWidth::B128, 28, 18, desc_ur, 0, Ctrl::stall(2).wr(4)); // up R28..31

    // 4-way pipelined SiLU(gate) * up!
    for k in 0..4u8 {
        let mut c = Ctrl::stall(if k == 3 { 3 } else { 1 });
        if k == 0 {
            c = c.wait_bar(3);
        }
        a.fmul_imm(32 + k, 24 + k, -std::f32::consts::LOG2_E, c);
    }
    for k in 0..4u8 {
        a.mufu(MufuOp::Ex2, 32 + k, 32 + k, Ctrl::stall(if k == 3 { 4 } else { 1 }).wr(3));
    }
    for k in 0..4u8 {
        let mut c = Ctrl::stall(if k == 3 { 3 } else { 1 });
        if k == 0 {
            c = c.wait_bar(3);
        }
        a.fadd_imm(32 + k, 32 + k, 1.0, c);
    }
    for k in 0..4u8 {
        a.mufu(MufuOp::Rcp, 32 + k, 32 + k, Ctrl::stall(if k == 3 { 4 } else { 1 }).wr(3));
    }
    for k in 0..4u8 {
        let mut c = Ctrl::stall(if k == 3 { 3 } else { 1 });
        if k == 0 {
            c = c.wait_bar(3);
        }
        a.fmul(24 + k, 24 + k, 32 + k, c);
    }
    for k in 0..4u8 {
        let mut c = Ctrl::stall(if k == 3 { 6 } else { 1 });
        if k == 0 {
            c = c.wait_bar(4);
        }
        a.fmul(24 + k, 24 + k, 28 + k, c);
    }
    a.stg(MemWidth::B128, 20, 24, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "swiglu_packed_f32_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Register-resident 2D time-tiled multi-token causal 4-tap Conv1D + SiLU with separate
/// `p_state_in` / `p_state_out` pointers (`16` tokens/CTA along `grid.y` -> 100% GPU occupancy on prefill!).
///
/// Launch with `grid = ((C + 255) / 256, (n_tokens + 15) / 16, 1)`, `block = (256, 1, 1)`.
/// Note: when `grid.y > 1` (`n_tokens > 16`), `p_state_out` MUST NOT alias `p_state_in` (use the alternate state bank!).
///
/// Params at `c[0x0][0x380]` (48 bytes):
/// `[p_in: u64, p_state_in: u64, p_state_out: u64, p_w: u64, p_out: u64, c_dim: u32, n_tokens: u32]`.
pub fn emit_conv1d_silu_k4_multi_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_in, R4:5=p_state_in, R6:7=p_state_out, R8:9=p_w, R10:11=p_out, R12=C, R13=n_tokens
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.s2r(14, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(15, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(38, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // time tile id

    // c = cta_x * 256 + tid (R16), t_start = cta_y * 16 (R17)
    a.imad_imm(16, 15, 256, 14, Ctrl::stall(1).wait_bar(2));
    a.shf_l_imm(17, 38, 4, Ctrl::alu_stall()); // t_start = cta_y * 16
    a.isetp(CmpOp::Ge, false, 0, 16, 12, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.isetp(CmpOp::Ge, false, 0, 17, 13, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // t_end = min(t_start + 16, n_tokens) -> R32
    a.iadd_imm(32, 17, 16, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 13, 32, Ctrl::pred_stall());
    a.sel(32, 13, 32, 0, false, Ctrl::stall(1));

    // c_off = c * 4 (R18:19), c_stride = C * 4 (R20:21)
    a.shf_l_imm(18, 16, 2, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::stall(1));
    a.shf_l_imm(20, 12, 2, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());

    // Select 3-row history base pointer into R4:5:
    //   cta_y == 0 -> &state_in[0, c]
    //   cta_y >  0 -> &in[t_start - 3, c]  (since t_start >= 16 >= 3!)
    a.isetp_imm(CmpOp::Eq, false, 0, 38, 0, Ctrl::pred_stall());
    let l_hist_in = a.new_label();
    let l_hist_ready = a.new_label();
    a.bra_p(Pred::NotP(0), l_hist_in, Ctrl::stall(5));
    a.iadd64(4, 4, 18, Ctrl::alu_stall()); // &state_in[0, c]
    a.bra(l_hist_ready, Ctrl::stall(5));
    a.bind_label(l_hist_in);
    a.iadd_imm(33, 17, -3, Ctrl::alu_stall()); // t_start - 3
    a.imad(34, 33, 20, RZ, Ctrl::stall(1));
    a.imad_hi(35, 33, 20, RZ, Ctrl::alu_stall());
    a.iadd64(34, 34, 18, Ctrl::alu_stall());
    a.iadd64(4, 2, 34, Ctrl::alu_stall()); // &in[t_start - 3, c]
    a.bind_label(l_hist_ready);

    // Advance p_in & p_out to [t_start, c]; p_state_out to [0, c]; p_w to [c * 4]
    a.imad(34, 17, 20, RZ, Ctrl::stall(1));
    a.imad_hi(35, 17, 20, RZ, Ctrl::alu_stall());
    a.iadd64(34, 34, 18, Ctrl::alu_stall());
    a.iadd64(2, 2, 34, Ctrl::stall(1)); // &in[t_start, c]
    a.iadd64(10, 10, 34, Ctrl::stall(1)); // &out[t_start, c]
    a.iadd64(6, 6, 18, Ctrl::alu_stall()); // &state_out[0, c]

    a.iadd64(34, 4, 20, Ctrl::alu_stall()); // &hist[1, c]
    a.iadd64(36, 34, 20, Ctrl::stall(1)); // &hist[2, c]
    a.shf_l_imm(18, 16, 4, Ctrl::alu_stall()); // c * 16
    a.iadd64(8, 8, 18, Ctrl::addr_stall()); // &w[c*4]

    // Load 3-tap history (s0=R23, s1=R24, s2=R25) and w0..w3 (R28..31) ONCE!
    a.ldg(MemWidth::B32, 23, 4, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 24, 34, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 25, 36, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 28, 8, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.nop(Ctrl::stall(1).wait_bar(3).wait_bar(4));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 32, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B32, 22, 2, desc_ur, 0, Ctrl::stall(2).wr(3)); // cur = in[t, c]
    a.fmul(26, 23, 28, Ctrl::alu_stall());
    a.ffma(26, 24, 29, 26, Ctrl::alu_stall());
    a.ffma(26, 25, 30, 26, Ctrl::alu_stall());
    a.ffma(26, 22, 31, 26, Ctrl::alu_stall().wait_bar(3));

    // Shift state in registers: (s0, s1, s2) <- (s1, s2, cur)
    a.mov_reg(23, 24, Ctrl::stall(1));
    a.mov_reg(24, 25, Ctrl::stall(1));
    a.mov_reg(25, 22, Ctrl::alu_stall());

    // SiLU(y) = y / (1 + exp2(-y * LOG2_E))
    a.fmul_imm(27, 26, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 27, 27, Ctrl::stall(4).wr(3));
    a.fadd_imm(27, 27, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 27, 27, Ctrl::stall(4).wr(3));
    a.fmul(26, 26, 27, Ctrl::alu_stall().wait_bar(3));
    a.stg(MemWidth::B32, 10, 26, desc_ur, 0, Ctrl::stall(1).rd(2));

    a.iadd_imm(17, 17, 1, Ctrl::stall(1));
    a.iadd64(2, 2, 20, Ctrl::stall(1));
    a.iadd64(10, 10, 20, Ctrl::addr_stall().wait_bar(2));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    // ONLY the final time tile (`t_end == n_tokens`) writes final (s0, s1, s2) to p_state_out!
    a.isetp(CmpOp::Ne, false, 0, 32, 13, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.iadd64(34, 6, 20, Ctrl::alu_stall());
    a.iadd64(36, 34, 20, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 6, 23, desc_ur, 0, Ctrl::stall(1));
    a.stg(MemWidth::B32, 34, 24, desc_ur, 0, Ctrl::stall(1));
    a.stg(MemWidth::B32, 36, 25, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "conv1d_silu_k4_multi_f32_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Register-resident multi-token Gated DeltaNet (`H_v = 32, H_k = 16, S = 128`) with separate
/// `p_state_in` / `p_state_out` pointers (0-cost speculative checkpointing & 30x faster prefill!).
///
/// Loads `M[h, j, 0..128]` into 4 registers per lane ONCE from `p_state_in`, runs all `T` steps
/// keeping `M` 100% in registers (zero intermediate 2 MiB VRAM reads/writes!), and writes final `M`
/// ONCE to `p_state_out` (may alias `p_state_in`!).
/// Reads packed `[alpha: 32, beta: 32]` (`stride = 64 f32s = 256 B` per token).
///
/// Launch with `grid = (512, 1, 1)`, `block = (256, 1, 1)`.
/// Params at `c[0x0][0x380]` (64 bytes):
/// `[p_qkv_conv: u64, p_alpha_beta: u64, p_dt_bias: u64, p_ssm_a: u64,
///   p_state_in: u64, p_state_out: u64, p_out: u64, eps_sq: f32, n_tokens: u32]`.
pub fn emit_deltanet_multi_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qkv, R4:5=p_ab, R6:7=p_dt_bias (-> p_state_out), R8:9=p_ssm_a (-> p_v),
    // R10:11=p_state_in, R12:13=p_state_out, R14:15=p_out, R16=eps_sq, R17=n_tokens
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc64(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc64(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(16, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1));
    a.ldc(17, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1));
    a.s2r(18, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(19, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R20, lane=R21, row=cta_x*8+warp (R22), h=row>>7 (R23), kh=h&15 (R24)
    a.shf_r_u32_imm(20, 18, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(21, 18, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(22, 19, 8, 20, Ctrl::alu_stall());
    a.shf_r_u32_imm(23, 22, 7, Ctrl::alu_stall()); // h (4-cycle SHF latency before LOP3!)
    a.lop3_imm(24, 23, 15, RZ, 0xC0, Ctrl::alu_stall()); // kh

    // Load dt_bias[h] -> R41, ssm_a[h] -> R42 ONCE
    a.shf_l_imm(26, 23, 2, Ctrl::alu_stall()); // h * 4
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 26, Ctrl::stall(1).wait_bar(1));
    a.iadd64(8, 8, 26, Ctrl::stall(1));
    a.iadd64(4, 4, 26, Ctrl::addr_stall()); // &alpha[0, h] (beta is at +128B!)
    a.ldg(MemWidth::B32, 41, 6, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(4)); // dt_h
    a.ldg(MemWidth::B32, 42, 8, desc_ur, 0, Ctrl::stall(1).wr(4)); // a_h

    // Load initial state M[h, j, lane*4..+4] -> R44..47 ONCE from p_state_in; advance p_state_out too!
    a.shf_l_imm(26, 22, 9, Ctrl::alu_stall()); // row * 512
    a.imad_imm(26, 21, 16, 26, Ctrl::alu_stall()); // + lane * 16
    a.iadd64(10, 10, 26, Ctrl::stall(1));
    a.iadd64(12, 12, 26, Ctrl::addr_stall()); // &state_out[h, j, lane*4]
    a.ldg(MemWidth::B128, 44, 10, desc_ur, 0, Ctrl::stall(2).wr(2)); // M[0..4]

    // Wait for dt_h/a_h/M loads BEFORE reusing R8:9 as &V[0, row]!
    a.nop(Ctrl::stall(1).wait_bar(2).wait_bar(4));

    // Precompute per-warp base pointers at t = 0:
    //   R8:9  = &V[0, row] = p_qkv + 4096*4 + row*4
    //   R2:3  = &Q[0, kh, lane*4] = p_qkv + kh*512 + lane*16 (K is at +2048*4 = +8192B!)
    //   R14:15 = &out[0, row] = p_out + row*4
    a.shf_l_imm(26, 22, 2, Ctrl::alu_stall()); // row * 4
    a.iadd64(14, 14, 26, Ctrl::stall(1));
    a.iadd64(8, 2, 26, Ctrl::alu_stall());
    a.iadd64_imm(8, 8, 4096 * 4, Ctrl::stall(1)); // &V[0, row]

    a.shf_l_imm(26, 24, 9, Ctrl::alu_stall()); // kh * 512
    a.imad_imm(26, 21, 16, 26, Ctrl::alu_stall()); // + lane * 16
    a.iadd64(2, 2, 26, Ctrl::addr_stall()); // &Q[0, kh, lane*4]

    // P1 = (lane == 0) for storing out[t, row]
    a.isetp_imm(CmpOp::Eq, false, 1, 21, 0, Ctrl::stall(1));
    a.mov_imm(25, 0, Ctrl::alu_stall()); // t = 0; M, dt_h, a_h ready!

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 25, 17, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Issue Q[t], K[t], V[t], alpha[t], beta[t] loads
    a.ldg(MemWidth::B128, 28, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 32, 2, desc_ur, 2048 * 4, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 38, 8, desc_ur, 0, Ctrl::stall(1).wr(4)); // v_j
    a.ldg(MemWidth::B32, 39, 4, desc_ur, 0, Ctrl::stall(1).wr(4)); // alpha_h
    a.ldg(MemWidth::B32, 40, 4, desc_ur, 32 * 4, Ctrl::stall(2).wr(4)); // beta_h (+128B)

    // L2-norm Q (R28..31) * (1 / sqrt(128))
    a.fmul(48, 28, 28, Ctrl::alu_stall().wait_bar(3));
    a.ffma(48, 29, 29, 48, Ctrl::alu_stall());
    a.ffma(48, 30, 30, 48, Ctrl::alu_stall());
    a.ffma(48, 31, 31, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fmnmx(48, 48, 16, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.fmul_imm(48, 48, 1.0f32 / 128.0f32.sqrt(), Ctrl::alu_stall().wait_bar(3));
    for r in 28..32u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    // L2-norm K (R32..35)
    a.fmul(48, 32, 32, Ctrl::alu_stall());
    a.ffma(48, 33, 33, 48, Ctrl::alu_stall());
    a.ffma(48, 34, 34, 48, Ctrl::alu_stall());
    a.ffma(48, 35, 35, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fmnmx(48, 48, 16, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for r in 32..36u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    // beta_sig (R40) = sigmoid(beta_h)
    a.fmul_imm(49, 40, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Ex2, 49, 49, Ctrl::stall(4).wr(3));
    a.fadd_imm(49, 49, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 40, 49, Ctrl::stall(4).wr(3));

    // decay (R49) = exp(softplus(alpha_h + dt_h) * a_h)
    a.fadd(50, 39, 41, false, Ctrl::alu_stall());
    a.mov_imm(51, 20.0f32.to_bits(), Ctrl::alu_stall());
    a.fmnmx(52, 50, 51, false, Ctrl::alu_stall());
    a.fmul_imm(52, 52, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(4));
    a.fadd_imm(52, 52, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Lg2, 52, 52, Ctrl::stall(4).wr(4));
    a.fmul_imm(52, 52, std::f32::consts::LN_2, Ctrl::alu_stall().wait_bar(4));
    a.fsetp_imm(CmpOp::Gt, 0, 50, 20.0, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 52, 50, Ctrl::alu_stall());
    a.fmul(52, 52, 42, Ctrl::alu_stall());
    a.fmul_imm(52, 52, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 49, 52, Ctrl::stall(4).wr(4));

    // 1. Decay M *= decay
    a.fmul(44, 44, 49, Ctrl::stall(1).wait_bar(4));
    a.fmul(45, 45, 49, Ctrl::stall(1));
    a.fmul(46, 46, 49, Ctrl::stall(1));
    a.fmul(47, 47, 49, Ctrl::alu_stall());

    // 2. sk = warp_sum(M * k)
    a.fmul(50, 44, 32, Ctrl::alu_stall());
    a.ffma(50, 45, 33, 50, Ctrl::alu_stall());
    a.ffma(50, 46, 34, 50, Ctrl::alu_stall());
    a.ffma(50, 47, 35, 50, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 50, 51);

    // 3. d = (v_j - sk) * beta_sig
    a.fadd(50, 50, 38, true, Ctrl::alu_stall().wait_bar(3));
    a.fmul(50, 50, 40, Ctrl::alu_stall());

    // 4. M += k * d (in registers only!)
    a.ffma(44, 32, 50, 44, Ctrl::stall(1));
    a.ffma(45, 33, 50, 45, Ctrl::stall(1));
    a.ffma(46, 34, 50, 46, Ctrl::stall(1));
    a.ffma(47, 35, 50, 47, Ctrl::alu_stall());

    // 5. o = warp_sum(M * q)
    a.fmul(50, 44, 28, Ctrl::alu_stall());
    a.ffma(50, 45, 29, 50, Ctrl::alu_stall());
    a.ffma(50, 46, 30, 50, Ctrl::alu_stall());
    a.ffma(50, 47, 31, 50, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 50, 51);

    // Lane 0 stores out[t, row]
    a.stg_p(Pred::P(1), MemWidth::B32, 14, 50, desc_ur, 0, Ctrl::stall(2).rd(1));

    // Advance pointers for next token (t += 1)
    a.iadd_imm(25, 25, 1, Ctrl::stall(1));
    a.iadd64_imm(2, 2, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(8, 8, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64 * 4, Ctrl::stall(1));
    a.iadd64_imm(14, 14, 4096 * 4, Ctrl::addr_stall().wait_bar(1));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    // Write final updated M[0..4] ONCE to p_state_out!
    a.stg(MemWidth::B128, 12, 44, desc_ur, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "deltanet_multi_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Multi-token per-head gated RMSNorm (`d = 128`, `H = 32`): `grid = (32, M, 1)`, `block = (128, 1, 1)`.
///
/// Params at `c[0x0][0x380]` (36 bytes): `[p_in: u64, p_w: u64, p_z: u64, p_out: u64, eps: f32]`.
pub fn emit_rmsnorm_gated_d128_multi_f32_sm120() -> GeneratedKernelSm120 {
    let desc_ur = 4u8;
    let mut b = Sm120Asm::new();
    b.emit_prologue(desc_ur);
    b.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    b.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    b.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    b.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    b.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    b.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2)); // d (0..127)
    b.s2r(12, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h (0..31)
    b.s2r(13, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t (0..M-1)

    // elem_idx = t * 4096 + h * 128 + d
    b.imad_imm(14, 12, 128, 11, Ctrl::alu_stall().wait_bar(2));
    b.imad_imm(14, 13, 4096, 14, Ctrl::alu_stall());
    b.shf_l_imm(14, 14, 2, Ctrl::stall(1));
    b.mov_imm(15, 0, Ctrl::stall(1));
    b.shf_l_imm(16, 11, 2, Ctrl::stall(1));
    b.mov_imm(17, 0, Ctrl::alu_stall());
    b.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    b.iadd64(4, 4, 16, Ctrl::stall(1));
    b.iadd64(6, 6, 14, Ctrl::stall(1));
    b.iadd64(8, 8, 14, Ctrl::addr_stall());

    b.ldg(MemWidth::B32, 18, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    b.ldg(MemWidth::B32, 19, 4, desc_ur, 0, Ctrl::stall(1).wr(4));
    b.ldg(MemWidth::B32, 20, 6, desc_ur, 0, Ctrl::stall(2).wr(4));

    b.fmul(21, 18, 18, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut b, 21, 22);
    b.lop3_imm(22, 11, 31, RZ, 0xC0, Ctrl::stall(1));
    b.shf_r_u32_imm(23, 11, 5, Ctrl::alu_stall());
    b.shf_l_imm(23, 23, 2, Ctrl::alu_stall());
    b.isetp_imm(CmpOp::Eq, false, 0, 22, 0, Ctrl::pred_stall());
    b.sts_p(Pred::P(0), MemWidth::B32, 23, 21, 0, Ctrl::stall(2).rd(0));
    b.nop(Ctrl::stall(1).wait_bar(0));
    b.bar_sync(Ctrl::stall(6));
    b.nop(Ctrl::stall(6));

    b.mov_imm(23, 0, Ctrl::alu_stall());
    b.lds(MemWidth::B128, 24, 23, 0, Ctrl::stall(2).wr(3));
    b.fadd(21, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    b.fadd(24, 26, 27, false, Ctrl::alu_stall());
    b.fadd(21, 21, 24, false, Ctrl::alu_stall());
    b.mov_imm(22, (1.0f32 / 128.0f32).to_bits(), Ctrl::alu_stall());
    b.ffma(21, 21, 22, 10, Ctrl::alu_stall());
    b.mufu(MufuOp::Rsq, 21, 21, Ctrl::stall(4).wr(3));

    b.fmul_imm(22, 20, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    b.mufu(MufuOp::Ex2, 22, 22, Ctrl::stall(4).wr(4));
    b.fadd_imm(22, 22, 1.0, Ctrl::alu_stall().wait_bar(4));
    b.mufu(MufuOp::Rcp, 22, 22, Ctrl::stall(4).wr(4));
    b.fmul(20, 20, 22, Ctrl::alu_stall().wait_bar(4));

    b.fmul(18, 18, 21, Ctrl::alu_stall().wait_bar(3));
    b.fmul(18, 18, 19, Ctrl::alu_stall());
    b.fmul(18, 18, 20, Ctrl::alu_stall());
    b.stg(MemWidth::B32, 8, 18, desc_ur, 0, Ctrl::stall(5));

    b.exit(Ctrl::stall(5));
    b.bra_self();

    GeneratedKernelSm120 {
        name: "rmsnorm_gated_d128_multi_f32_sm120".into(),
        code: b.finish(),
        regs: 36,
        barriers: 1,
        smem_bytes: 256,
        block_x: 128,
    }
}

/// Multi-token per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim=64`) writing directly
/// into either scratch `Q[t, h, d]` or directly into `k_cache[pos_base + t, h, d]` (0 `kv_append`!).
///
/// Launch with `grid = (n_heads, M, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`.
/// Params at `c[0x0][0x380]` (64 bytes):
/// - `+0x00`: `p_src: u64`, `+0x08`: `p_w: u64`, `+0x10`: `p_cos_tbl: u64`, `+0x18`: `p_sin_tbl: u64`,
/// - `+0x20`: `p_dst: u64`, `+0x28`: `src_tok_stride: u32`, `+0x2c`: `head_stride: u32`,
/// - `+0x30`: `dst_tok_stride: u32`, `+0x34`: `pos_base: u32`, `+0x38`: `dst_pos_base: u32`, `+0x3c`: `eps: f32`.
pub fn emit_qwen35_head_norm_rope_d256_multi_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_src, R4:5=p_w, R6:7=p_cos_tbl, R8:9=p_sin_tbl, R10:11=p_dst
    // R12=src_tok_stride, R13=head_stride, R32=dst_tok_stride, R33=pos_base, R34=dst_pos_base, R35=eps
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.ldc(32, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(33, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1));
    a.ldc(34, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1));
    a.ldc(35, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1));
    a.s2r(14, SReg::TidX, Ctrl::stall(1).wr(2)); // d (0..255)
    a.s2r(15, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(36, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t (0..M-1)

    // src_idx = t * src_tok_stride + h * head_stride + d
    a.imad(16, 15, 13, 14, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.imad(16, 36, 12, 16, Ctrl::alu_stall());
    a.imad_imm(17, 16, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(19, 16, 4, RZ, Ctrl::alu_stall());
    // Use even pair R16:17 for 64-bit offset
    a.mov_reg(16, 17, Ctrl::stall(1));
    a.mov_reg(17, 19, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::alu_stall());

    a.shf_l_imm(16, 14, 2, Ctrl::stall(1)); // d * 4
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 18, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // x
    a.ldg(MemWidth::B32, 19, 4, desc_ur, 0, Ctrl::stall(2).wr(4)); // w

    // Warp + 8-warp SMEM reduction at smem[1024..1056]
    a.fmul(20, 18, 18, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut a, 20, 21);
    a.lop3_imm(21, 14, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(22, 14, 5, Ctrl::alu_stall());
    a.shf_l_imm(22, 22, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 21, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 20, 1024, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    a.mov_imm(22, 1024, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(2).wr(3));
    a.fadd(20, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(24, 26, 27, false, Ctrl::alu_stall());
    a.fadd(20, 20, 24, false, Ctrl::alu_stall());
    a.fadd(28, 28, 29, false, Ctrl::alu_stall());
    a.fadd(30, 30, 31, false, Ctrl::alu_stall());
    a.fadd(28, 28, 30, false, Ctrl::alu_stall());
    a.fadd(20, 20, 28, false, Ctrl::alu_stall());
    a.mov_imm(21, (1.0f32 / 256.0f32).to_bits(), Ctrl::alu_stall());
    a.ffma(20, 20, 21, 35, Ctrl::alu_stall()); // mean + eps
    a.mufu(MufuOp::Rsq, 20, 20, Ctrl::stall(4).wr(3));

    a.fmul(18, 18, 20, Ctrl::alu_stall().wait_bar(3));
    a.fmul(18, 18, 19, Ctrl::alu_stall().wait_bar(4));
    a.shf_l_imm(22, 14, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Lt, false, 0, 14, 64, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 18, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    let l_store = a.new_label();
    a.isetp_imm(CmpOp::Ge, false, 0, 14, 64, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_store, Ctrl::stall(5));

    a.lop3_imm(23, 14, 31, RZ, 0xC0, Ctrl::stall(1)); // j = d & 31
    a.lop3_imm(24, 14, 32, RZ, 0x3C, Ctrl::alu_stall()); // partner = d ^ 32
    a.shf_l_imm(24, 24, 2, Ctrl::alu_stall());
    a.lds(MemWidth::B32, 25, 24, 0, Ctrl::stall(2).wr(3)); // x_partner

    // cos/sin offset = ((pos_base + t) * 32 + j) * 4
    a.iadd(37, 33, 36, Ctrl::alu_stall()); // pos = pos_base + t
    a.imad_imm(37, 37, 32, 23, Ctrl::alu_stall());
    a.shf_l_imm(16, 37, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 16, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 26, 6, desc_ur, 0, Ctrl::stall(1).wr(4)); // cos
    a.ldg(MemWidth::B32, 27, 8, desc_ur, 0, Ctrl::stall(2).wr(4)); // sin

    a.fmul(28, 18, 26, Ctrl::alu_stall().wait_bar(4));
    a.fmul(29, 25, 27, Ctrl::alu_stall().wait_bar(3));
    a.fadd(30, 29, 28, true, Ctrl::stall(1));
    a.fadd(31, 28, 29, false, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Lt, false, 0, 14, 32, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 18, 30, Ctrl::stall(1));
    a.mov_reg_p(Pred::NotP(0), 18, 31, Ctrl::alu_stall());

    a.bind_label(l_store);
    // dst_idx = (dst_pos_base + t) * dst_tok_stride + h * 256 + d
    a.iadd(37, 34, 36, Ctrl::alu_stall()); // dst_pos_base + t
    a.imad_imm(20, 15, 256, 14, Ctrl::alu_stall()); // h * 256 + d
    a.imad(20, 37, 32, 20, Ctrl::alu_stall());
    a.imad_imm(16, 20, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 20, 4, RZ, Ctrl::alu_stall());
    a.iadd64(10, 10, 16, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 10, 18, desc_ur, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "qwen35_head_norm_rope_d256_multi_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 256,
    }
}

/// Multi-token 8-warp Split-K causal GQA FlashDecoding (`d=256`, 8 warps = 256 threads per `(h, t)`)
/// + fused `sigmoid(gate)`.
///
/// Each of the 8 warps in CTA `(h, t)` scans strided KV positions `s = warp, warp + 8, ... < pos_base + t + 1`
/// completely in registers (8x shorter loop + full SM/L2 latency hiding across 128+ active warps!), then
/// merges all 8 partial online-softmax states in 8.3 KiB SMEM via exact log-sum-exp rescaling.
/// Launch with `grid = (n_heads, M, 1)`, `block = (256, 1, 1)`, `smem = 8320 B`, `barriers = 1`.
///
/// Params at `c[0x0][0x380]` (64 bytes):
/// - `+0x00`: `p_q: u64` (`[M, n_heads, 256]`)
/// - `+0x08`: `p_k_cache: u64` (`[max_seq, n_kv_heads, 256]`)
/// - `+0x10`: `p_v_cache: u64` (`[max_seq, n_kv_heads, 256]`)
/// - `+0x18`: `p_qk_full: u64` (`[M, qk_tok_stride]`, gate for head `h` at `h*512 + 256`)
/// - `+0x20`: `p_o: u64` (`[M, n_heads, 256]`)
/// - `+0x28`: `pos_base: u32`, `+0x2c`: `n_kv_heads: u32`, `+0x30`: `gqa_ratio: u32`,
/// - `+0x34`: `scale: f32`, `+0x38`: `qk_tok_stride: u32`, `+0x3c`: `n_heads: u32`.
pub fn emit_attention_causal_multi_d256_gated_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // gqa
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // scale
    a.ldc(56, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // qk_tok_stride
    a.ldc(57, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // n_heads
    a.s2r(16, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (0..255)
    a.s2r(17, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(58, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t_tok

    // seq_len = pos_base + t_tok + 1 (R12); warp = tid >> 5 (R18); lane = tid & 31 (R16)
    a.iadd(12, 12, 58, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.iadd_imm(12, 12, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(18, 16, 5, Ctrl::stall(1)); // R18 = warp (0..7)
    a.lop3_imm(16, 16, 31, RZ, 0xC0, Ctrl::alu_stall()); // R16 = lane (0..31)

    // kv_h = h / gqa_ratio (R14 reused after division? Keep in R14 since gqa no longer needed!)
    a.mov_imm(59, 0, Ctrl::stall(1)); // kv_h acc
    a.mov_reg(19, 17, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 19, 14, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(38, 14, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(38, 38, 1, Ctrl::alu_stall());
    a.iadd(19, 19, 38, Ctrl::stall(1));
    a.iadd_imm(59, 59, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);
    a.mov_reg(14, 59, Ctrl::alu_stall()); // R14 = kv_h!

    // Q / O byte offset: ((t_tok * n_heads + h) * 256 + lane * 4) * 4
    a.imad(59, 58, 57, 17, Ctrl::alu_stall()); // t_tok * n_heads + h
    a.shf_l_imm(59, 59, 8, Ctrl::alu_stall()); // * 256 elems
    a.imad_imm(59, 16, 4, 59, Ctrl::alu_stall()); // + lane * 4
    a.imad_imm(38, 59, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(39, 59, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 38, Ctrl::stall(1));
    a.iadd64(10, 10, 38, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 512, Ctrl::stall(1).wr(3));

    // Gate byte offset: (t_tok * qk_tok_stride + h * 512 + 256 + lane * 4) * 4
    a.imad_imm(59, 17, 512, RZ, Ctrl::alu_stall());
    a.iadd_imm(59, 59, 256, Ctrl::alu_stall());
    a.imad_imm(59, 16, 4, 59, Ctrl::alu_stall());
    a.imad(59, 58, 56, 59, Ctrl::alu_stall());
    a.imad_imm(38, 59, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(39, 59, 4, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 38, Ctrl::addr_stall());

    // Initial K/V pointers at s = warp: ((warp * n_kv + kv_h) * 1024 + lane * 16)
    a.imad(38, 18, 13, 14, Ctrl::alu_stall()); // warp * n_kv + kv_h
    a.shf_l_imm(38, 38, 10, Ctrl::alu_stall()); // * 1024
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall()); // + lane * 16
    a.mov_imm(39, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());

    // 8-token K/V byte stride = 8 * n_kv_heads * 1024 = n_kv << 13 (R38:39)
    a.shf_l_imm(38, 13, 13, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::stall(1));

    for r in 28..36u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(36, (-1.0e30f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(37, 0, Ctrl::stall(1));
    a.mov_reg(19, 18, Ctrl::alu_stall().wait_bar(3)); // s = warp

    a.fmul_imm(15, 15, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    for r in 20..28u8 {
        a.fmul(r, r, 15, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());

    let l_tok = a.new_label();
    let l_tok_done = a.new_label();
    a.bind_label(l_tok);
    a.isetp(CmpOp::Ge, false, 0, 19, 12, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_tok_done, Ctrl::stall(5));

    a.ldg(MemWidth::B128, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 44, 4, desc_ur, 512, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 48, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 52, 6, desc_ur, 512, Ctrl::stall(2).wr(4));
    a.iadd_imm(19, 19, 8, Ctrl::stall(1));

    a.fmul(56, 20, 40, Ctrl::alu_stall().wait_bar(3));
    for i in 1..8u8 {
        a.ffma(56, 20 + i, 40 + i, 56, Ctrl::alu_stall());
    }
    emit_warp_sum_f32(&mut a, 56, 57);

    a.fmnmx(57, 36, 56, true, Ctrl::alu_stall());
    a.fadd(58, 57, 36, true, Ctrl::stall(1));
    a.fadd(59, 57, 56, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 58, 58, Ctrl::stall(1).wr(3));
    a.mufu(MufuOp::Ex2, 59, 59, Ctrl::stall(4).wr(3));
    a.mov_reg(36, 57, Ctrl::stall(1));
    a.ffma(37, 37, 58, 59, Ctrl::alu_stall().wait_bar(3));

    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 58, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(4));
    for i in 0..8u8 {
        a.ffma(28 + i, 59, 48 + i, 28 + i, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());
    a.bra(l_tok, Ctrl::stall(5));

    a.bind_label(l_tok_done);
    // Cross-warp exact online-softmax reduction via 8.3 KiB SMEM:
    //   smem[0..32]   = m_w[0..8]
    //   smem[32..64]  = l_w_scaled[0..8]
    //   smem[128..]   = acc_w_scaled[warp * 1024 + lane * 16 (+ 512)]
    a.shf_l_imm(56, 18, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 16, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 56, 36, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // All 8 warps compute global m_max (R57) across m_w[0..8]
    a.mov_imm(56, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 40, 56, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 44, 56, 16, Ctrl::stall(2).wr(3));
    a.fmnmx(57, 40, 41, true, Ctrl::alu_stall().wait_bar(3));
    a.fmnmx(58, 42, 43, true, Ctrl::alu_stall());
    a.fmnmx(57, 57, 58, true, Ctrl::alu_stall());
    a.fmnmx(58, 44, 45, true, Ctrl::alu_stall());
    a.fmnmx(59, 46, 47, true, Ctrl::alu_stall());
    a.fmnmx(58, 58, 59, true, Ctrl::alu_stall());
    a.fmnmx(57, 57, 58, true, Ctrl::alu_stall()); // R57 = m_max

    // Rescale each warp's (l_w, acc_w) by alpha_w = exp2(m_w - m_max) and store to SMEM!
    a.fadd(58, 57, 36, true, Ctrl::alu_stall()); // m_w - m_max <= 0
    a.mufu(MufuOp::Ex2, 58, 58, Ctrl::stall(4).wr(3));
    a.fmul(37, 37, 58, Ctrl::alu_stall().wait_bar(3)); // l_w_scaled
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 58, Ctrl::stall(1));
    }
    a.shf_l_imm(57, 18, 2, Ctrl::alu_stall()); // warp * 4 (distinct from R56!)
    a.isetp_imm(CmpOp::Eq, false, 0, 16, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 57, 37, 32, Ctrl::stall(1).rd(0));
    a.shf_l_imm(56, 18, 10, Ctrl::alu_stall()); // warp * 1024
    a.imad_imm(56, 16, 16, 56, Ctrl::alu_stall()); // + lane * 16
    a.sts(MemWidth::B128, 56, 28, 128, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B128, 56, 32, 128 + 512, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // Only warp 0 sums the 8 warps' l_scaled & acc_scaled, applies sigmoid(gate), and writes O!
    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 18, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Overlap gate LDG.128 (bar 4) with SMEM cross-warp reduction!
    a.ldg(MemWidth::B128, 40, 8, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 44, 8, desc_ur, 512, Ctrl::stall(1).wr(4));

    // Sum l_scaled[0..8] -> R37, then R37 = 1.0 / l_total
    a.mov_imm(56, 32, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 48, 56, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 52, 56, 16, Ctrl::stall(2).wr(3));
    a.fadd(37, 48, 49, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(57, 50, 51, false, Ctrl::alu_stall());
    a.fadd(37, 37, 57, false, Ctrl::alu_stall());
    a.fadd(58, 52, 53, false, Ctrl::alu_stall());
    a.fadd(59, 54, 55, false, Ctrl::alu_stall());
    a.fadd(58, 58, 59, false, Ctrl::alu_stall());
    a.fadd(37, 37, 58, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 37, 37, Ctrl::stall(4).wr(2)); // bar(2) = inv_l!

    // Accumulate warps w = 1..8 into warp 0's R28..35
    a.shf_l_imm(56, 16, 4, Ctrl::alu_stall()); // lane * 16
    for w in 1..8i32 {
        let base_off = 128 + w * 1024;
        a.lds(MemWidth::B128, 48, 56, base_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B128, 52, 56, base_off + 512, Ctrl::stall(2).wr(3));
        a.nop(Ctrl::stall(1).wait_bar(3));
        for i in 0..8u8 {
            let c = if i == 7 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            a.fadd(28 + i, 28 + i, 48 + i, false, c);
        }
    }

    a.nop(Ctrl::stall(1).wait_bar(2).wait_bar(4));
    for i in 0..8u8 {
        let ar = 28 + i;
        let gr = 40 + i;
        a.fmul(ar, ar, 37, Ctrl::stall(1));
        a.fmul_imm(56, gr, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
        a.mufu(MufuOp::Ex2, 56, 56, Ctrl::stall(4).wr(3));
        a.fadd_imm(56, 56, 1.0, Ctrl::alu_stall().wait_bar(3));
        a.mufu(MufuOp::Rcp, 56, 56, Ctrl::stall(4).wr(3));
        a.fmul(ar, ar, 56, Ctrl::alu_stall().wait_bar(3));
    }
    a.stg(MemWidth::B128, 10, 28, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B128, 10, 32, desc_ur, 512, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_multi_d256_gated_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 8320,
        block_x: 256,
    }
}

/// High-throughput SMEM-tiled `Br = 8` causal GQA FlashAttention (`d=256`, 8 warps = 8 query tokens/CTA)
/// + fused `sigmoid(gate)` for Blackwell `sm_120a` prefill (`8x` less K/V VRAM traffic & 4-way FMA!).
///
/// Each of the 8 warps in CTA `(h, cta_y)` owns 1 query token `t = cta_y * 8 + warp` (`t < m_real`)
/// completely in registers (zero cross-warp reduction!). All 8 warps cooperatively load `8` KV positions
/// (`8 KiB K + 8 KiB V = 16 KiB SMEM`, 0 bank conflicts!) per outer step and reuse them across all 8 queries.
/// Launch with `grid = (n_heads, (m_real + 7) / 8, 1)`, `block = (256, 1, 1)`, `smem = 16384 B`, `barriers = 1`.
///
/// Params at `c[0x0][0x380]` (64 bytes):
/// - `+0x00`: `p_q: u64` (`[M, n_heads, 256]`)
/// - `+0x08`: `p_k_cache: u64` (`[max_seq, n_kv_heads, 256]`)
/// - `+0x10`: `p_v_cache: u64` (`[max_seq, n_kv_heads, 256]`)
/// - `+0x18`: `p_qk_full: u64` (`[M, qk_tok_stride]`, gate for head `h` at `h*512 + 256`)
/// - `+0x20`: `p_o: u64` (`[M, n_heads, 256]`)
/// - `+0x28`: `pos_base: u32`, `+0x2c`: `n_kv_heads: u32`, `+0x30`: `gqa_ratio: u32`,
/// - `+0x34`: `scale: f32`, `+0x38`: `qk_tok_stride: u32`, `+0x3c`: `n_heads | (m_real << 16)`.
pub fn emit_attention_causal_br8_d256_gated_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_k_cache
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_v_cache
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_qk_full (gate)
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_o
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // gqa
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // scale
    a.ldc(56, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // qk_tok_stride
    a.ldc(57, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // n_heads | (m_real << 16)
    a.s2r(16, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (0..255)
    a.s2r(18, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(58, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_y

    // warp = tid >> 5 (R17), lane = tid & 31 (R16), n_heads (R59), m_real (R57)
    a.shf_r_u32_imm(17, 16, 5, Ctrl::stall(1).wait_bar(2));
    a.lop3_imm(16, 16, 31, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(59, 57, 0xFFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(1)); // n_heads
    a.shf_r_u32_imm(57, 57, 16, Ctrl::alu_stall()); // m_real

    // t_tok = cta_y * 8 + warp (R19), P1 = (t_tok < m_real)
    a.shf_l_imm(19, 58, 3, Ctrl::alu_stall()); // cta_y * 8
    a.iadd_imm(0, 19, 7, Ctrl::stall(1)); // cta_y * 8 + 7
    a.iadd(19, 19, 17, Ctrl::alu_stall()); // t_tok
    a.isetp(CmpOp::Lt, false, 1, 19, 57, Ctrl::pred_stall()); // P1 = (t_tok < m_real)

    // blk_max_seq = pos_base + min(cta_y * 8 + 7, m_real - 1) + 1 (R0 -> later R13 after kv setup)
    a.iadd_imm(58, 57, -1, Ctrl::alu_stall()); // m_real - 1
    a.isetp(CmpOp::Lt, false, 0, 58, 0, Ctrl::pred_stall());
    a.sel(0, 58, 0, 0, false, Ctrl::alu_stall());
    a.iadd(0, 0, 12, Ctrl::alu_stall());
    a.iadd_imm(58, 0, 1, Ctrl::stall(1)); // R58 = blk_max_seq!

    // my_seq_len = P1 ? (pos_base + t_tok + 1) : 0 (R12)
    a.iadd(12, 12, 19, Ctrl::alu_stall());
    a.iadd_imm(12, 12, 1, Ctrl::alu_stall());
    a.sel(12, 12, RZ, 1, false, Ctrl::stall(1));

    // kv_h = h / gqa (into R0)
    a.mov_imm(0, 0, Ctrl::stall(1));
    a.mov_reg(38, 18, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 38, 14, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(39, 14, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(39, 39, 1, Ctrl::alu_stall());
    a.iadd(38, 38, 39, Ctrl::stall(1));
    a.iadd_imm(0, 0, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Q / O byte offset: ((t_tok * n_heads + h) * 256 + lane * 4) * 4
    a.imad(38, 19, 59, 18, Ctrl::alu_stall());
    a.shf_l_imm(38, 38, 8, Ctrl::alu_stall());
    a.imad_imm(38, 16, 4, 38, Ctrl::alu_stall());
    a.imad_imm(28, 38, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(29, 38, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 28, Ctrl::stall(1));
    a.iadd64(10, 10, 28, Ctrl::addr_stall());
    a.ldg_p(Pred::P(1), MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg_p(Pred::P(1), MemWidth::B128, 24, 2, desc_ur, 512, Ctrl::stall(1).wr(3));

    // Gate byte offset: (t_tok * qk_tok_stride + h * 512 + 256 + lane * 4) * 4 -> R8:9
    a.imad_imm(38, 18, 512, RZ, Ctrl::alu_stall());
    a.iadd_imm(38, 38, 256, Ctrl::alu_stall());
    a.imad_imm(38, 16, 4, 38, Ctrl::alu_stall());
    a.imad(38, 19, 56, 38, Ctrl::alu_stall());
    a.imad_imm(28, 38, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(29, 38, 4, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 28, Ctrl::addr_stall());

    // Cooperative K/V load pointers for s = warp: ((warp * n_kv + kv_h) * 1024 + lane * 16)
    a.imad(38, 17, 13, 0, Ctrl::alu_stall()); // warp * n_kv + kv_h
    a.shf_l_imm(38, 38, 10, Ctrl::alu_stall());
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());

    // R38:39 = 8 * n_kv * 1024 (tile stride), R13 = blk_max_seq, R14 = smem_wr, R15 = smem_rd!
    a.shf_l_imm(38, 13, 13, Ctrl::stall(1));
    a.mov_imm(39, 0, Ctrl::stall(1));
    a.mov_reg(13, 58, Ctrl::stall(1)); // blk_max_seq
    a.fmul_imm(59, 15, std::f32::consts::LOG2_E, Ctrl::stall(1)); // scale * LOG2_E
    a.shf_l_imm(15, 16, 4, Ctrl::stall(1)); // R15 = lane * 16
    a.shf_l_imm(14, 17, 10, Ctrl::alu_stall()); // warp * 1024
    a.iadd(14, 14, 15, Ctrl::alu_stall()); // R14 = warp * 1024 + lane * 16

    for r in 28..36u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(36, (-1.0e30f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(37, 0, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::alu_stall().wait_bar(3)); // s_blk = 0

    // Pre-scale Q[0..8] by scale * LOG2_E (R59)
    for r in 20..28u8 {
        a.fmul(r, r, 59, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());

    // Outer KV tile loop: 8 KV positions per iteration (16 KiB SMEM: K[0..8K], V[8K..16K])
    let l_blk = a.new_label();
    let l_blk_done = a.new_label();
    a.bind_label(l_blk);
    a.isetp(CmpOp::Ge, false, 0, 19, 13, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_blk_done, Ctrl::stall(5));

    // Cooperatively load K[s_blk + warp] & V[s_blk + warp] -> SMEM!
    a.iadd(56, 19, 17, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 2, 56, 13, Ctrl::pred_stall());
    a.ldg_p(Pred::P(2), MemWidth::B128, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B128, 44, 4, desc_ur, 512, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B128, 48, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg_p(Pred::P(2), MemWidth::B128, 52, 6, desc_ur, 512, Ctrl::stall(2).wr(4));
    a.sts_p(Pred::P(2), MemWidth::B128, 14, 40, 0, Ctrl::stall(1).wait_bar(3).rd(0));
    a.sts_p(Pred::P(2), MemWidth::B128, 14, 44, 512, Ctrl::stall(1).rd(0));
    a.sts_p(Pred::P(2), MemWidth::B128, 14, 48, 0x2000, Ctrl::stall(1).wait_bar(4).rd(0));
    a.sts_p(Pred::P(2), MemWidth::B128, 14, 52, 0x2200, Ctrl::stall(2).rd(0));
    a.iadd64(4, 4, 38, Ctrl::stall(1).wait_bar(0));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));

    // Unrolled inner loop over k = 0..8 KV tokens in SMEM (uniform per-warp causal early exit!)
    let l_tile_end = a.new_label();
    for k in 0..8i32 {
        let k_off = k * 1024;
        a.iadd_imm(56, 19, k, Ctrl::alu_stall());
        a.isetp(CmpOp::Ge, false, 0, 56, 12, Ctrl::pred_stall());
        a.bra_p(Pred::P(0), l_tile_end, Ctrl::stall(5));

        a.lds(MemWidth::B128, 40, 15, k_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B128, 44, 15, k_off + 512, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B128, 48, 15, 0x2000 + k_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B128, 52, 15, 0x2200 + k_off, Ctrl::stall(2).wr(4));

        // 4-way parallel dot product (exact 6-cyc spacing via 1+1+1+3!)
        a.fmul(56, 20, 40, Ctrl::stall(1).wait_bar(3));
        a.fmul(57, 21, 41, Ctrl::stall(1));
        a.fmul(58, 22, 42, Ctrl::stall(1));
        a.fmul(59, 23, 43, Ctrl::stall(3));
        a.ffma(56, 24, 44, 56, Ctrl::stall(1));
        a.ffma(57, 25, 45, 57, Ctrl::stall(1));
        a.ffma(58, 26, 46, 58, Ctrl::stall(1));
        a.ffma(59, 27, 47, 59, Ctrl::stall(3));
        a.fadd(56, 56, 57, false, Ctrl::stall(1));
        a.fadd(58, 58, 59, false, Ctrl::alu_stall());
        a.fadd(56, 56, 58, false, Ctrl::alu_stall());
        emit_warp_sum_f32(&mut a, 56, 57);

        // Online softmax update: m_new = max(m, score), alpha = exp2(m - m_new), p = exp2(score - m_new)
        a.fmnmx(57, 36, 56, true, Ctrl::alu_stall());
        a.fadd(58, 57, 36, true, Ctrl::stall(1));
        a.fadd(59, 57, 56, true, Ctrl::alu_stall());
        a.mufu(MufuOp::Ex2, 58, 58, Ctrl::stall(1).wr(3));
        a.mufu(MufuOp::Ex2, 59, 59, Ctrl::stall(4).wr(3));
        a.mov_reg(36, 57, Ctrl::stall(1));
        a.ffma(37, 37, 58, 59, Ctrl::stall(1).wait_bar(3));

        for i in 0..8u8 {
            a.fmul(28 + i, 28 + i, 58, Ctrl::stall(if i == 7 { 2 } else { 1 }));
        }
        a.nop(Ctrl::stall(2).wait_bar(4));
        for i in 0..8u8 {
            a.ffma(28 + i, 59, 48 + i, 28 + i, Ctrl::stall(if i == 7 { 2 } else { 1 }));
        }
    }

    a.bind_label(l_tile_end);
    a.iadd_imm(19, 19, 8, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_blk, Ctrl::stall(5));

    a.bind_label(l_blk_done);
    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));

    // Normalize O by 1/l, apply sigmoid(gate), and write O[t_tok, h] (2 x STG.128)!
    a.ldg(MemWidth::B128, 40, 8, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 44, 8, desc_ur, 512, Ctrl::stall(1).wr(4));
    a.mufu(MufuOp::Rcp, 37, 37, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3).wait_bar(4));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 37, Ctrl::stall(1));
    }
    for i in 0..8u8 {
        a.fmul_imm(40 + i, 40 + i, -std::f32::consts::LOG2_E, Ctrl::stall(if i == 7 { 3 } else { 1 }));
    }
    for i in 0..8u8 {
        a.mufu(MufuOp::Ex2, 40 + i, 40 + i, Ctrl::stall(if i == 7 { 4 } else { 1 }).wr(3));
    }
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fadd_imm(40 + i, 40 + i, 1.0, Ctrl::stall(if i == 7 { 3 } else { 1 }));
    }
    for i in 0..8u8 {
        a.mufu(MufuOp::Rcp, 40 + i, 40 + i, Ctrl::stall(if i == 7 { 4 } else { 1 }).wr(3));
    }
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 40 + i, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 10, 28, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B128, 10, 32, desc_ur, 512, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_br8_d256_gated_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 16 * 1024,
        block_x: 256,
    }
}

/// Multi-row GPU Argmax Stage 1: `grid = (256, M, 1)`, `block = (256, 1, 1)`, `smem = 256 B`.
/// Params (28 bytes): `[p_logits: u64, p_pval: u64, p_pidx: u64, n: u32]`.
pub fn emit_argmax_f32_stage1_multi_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(23, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // row m

    // p_logits += m * n * 4
    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall().wait_bar(1)); // n * 4
    a.imad(16, 23, 14, RZ, Ctrl::stall(1).wait_bar(2));
    a.imad_hi(17, 23, 14, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::stall(1));
    // p_pval/p_pidx += m * 256 * 4 = m * 1024
    a.shf_l_imm(16, 23, 10, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 16, Ctrl::addr_stall());

    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall());
    a.mov_imm(12, (-1.0e38f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(13, 0, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));
    a.shf_l_imm(14, 11, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(16, 2, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 18, 16, desc_ur, 0, Ctrl::stall(2).wait_bar(0).wr(3));
    a.fsetp(CmpOp::Gt, 0, 18, 12, Ctrl::pred_stall().wait_bar(3));
    a.mov_reg_p(Pred::P(0), 12, 18, Ctrl::stall(1));
    a.mov_reg_p(Pred::P(0), 13, 11, Ctrl::stall(1));
    a.iadd_imm(11, 11, 256 * 256, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);

    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1).rd(0));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.mov_imm(22, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 32, 22, 32, Ctrl::stall(1).wr(4));
    a.lds(MemWidth::B128, 36, 22, 48, Ctrl::stall(2).wr(4));
    a.mov_reg(12, 24, Ctrl::stall(1).wait_bar(3));
    a.mov_reg(13, 32, Ctrl::alu_stall().wait_bar(4));
    for w in 1..8u8 {
        a.fsetp(CmpOp::Gt, 0, 24 + w, 12, Ctrl::pred_stall());
        a.mov_reg_p(Pred::P(0), 12, 24 + w, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), 13, 32 + w, Ctrl::alu_stall());
    }
    a.shf_l_imm(14, 10, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 14, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 4, 12, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 6, 13, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "argmax_f32_stage1_multi_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// Multi-row GPU Argmax Stage 2: `grid = (1, M, 1)`, `block = (256, 1, 1)`, `smem = 256 B`.
/// Writes `M` winning token IDs directly to `p_out_ids[0..M]` (supports pinned sysmem!).
/// Params (24 bytes): `[p_pval: u64, p_pidx: u64, p_out_ids: u64]`.
pub fn emit_argmax_f32_stage2_multi_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // row m

    // p_pval/p_pidx += (m * 256 + tid) * 4; p_out_ids += m * 4
    a.imad_imm(14, 10, 256, 9, Ctrl::alu_stall().wait_bar(2));
    a.shf_l_imm(14, 14, 2, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    a.iadd64(4, 4, 14, Ctrl::stall(1));
    a.shf_l_imm(14, 10, 2, Ctrl::alu_stall());
    a.iadd64(6, 6, 14, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 12, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 13, 4, desc_ur, 0, Ctrl::stall(2).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));

    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1).rd(0));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.mov_imm(22, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 32, 22, 32, Ctrl::stall(1).wr(4));
    a.lds(MemWidth::B128, 36, 22, 48, Ctrl::stall(2).wr(4));
    a.mov_reg(12, 24, Ctrl::stall(1).wait_bar(3));
    a.mov_reg(13, 32, Ctrl::alu_stall().wait_bar(4));
    for w in 1..8u8 {
        a.fsetp(CmpOp::Gt, 0, 24 + w, 12, Ctrl::pred_stall());
        a.mov_reg_p(Pred::P(0), 12, 24 + w, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), 13, 32 + w, Ctrl::alu_stall());
    }
    a.stg(MemWidth::B32, 6, 13, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "argmax_f32_stage2_multi_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

// =============================================================================
// M-Batched Quantized GEMVs (M = 4 or 8 tokens in ONE GDDR7 weight pass!)
// =============================================================================

/// Pipelined 2-way `LDG.E.128 -> STS.128` cooperative `X[0..M]` SMEM tile loader +
/// ONE-TIME sub-warp `sum_x` precomputation into `smem[m_batch * 4096 ..]`!
///
/// Computing `sum_x[mi, g]` ONCE per group during cooperative X staging eliminates ALL
/// `sum_x` FP32 adds from the inner weight dot loop (2.1x fewer inner-loop FP32 cycles!).
/// - `q6_mode == false` (Q4/Q5): 32-element group sum via 8-lane butterfly (`delta = 4, 2, 1`, `128 B/tok`).
/// - `q6_mode == true`  (Q6):    16-element half-group sum via 4-lane butterfly (`delta = 2, 1`, `256 B/tok`).
/// Uses `bar(1)` for `SHFL.BFLY` so in-flight GDDR7 `qs`/`dm` loads on `bar(3)`/`bar(5)` stay untouched!
fn emit_stage_x_and_sum_smem(
    a: &mut Sm120Asm,
    m_batch: u8,
    x_base_reg: u8,
    desc_ur: u8,
    q6_mode: bool,
) {
    assert!(m_batch % 2 == 0);
    let pairs = m_batch / 2;
    let sum_smem_base = (m_batch as i32) * 4096;
    let sum_row_stride = if q6_mode { 256i32 } else { 128i32 };
    let deltas: &[u8] = if q6_mode { &[2, 1] } else { &[4, 2, 1] };

    // P3 = sub-group leader (`(lane & 3) == 0` for Q6, `(lane & 7) == 0` for Q4/Q5)
    // R42 = sum_x SMEM byte offset (`(tid >> 2) * 4` for Q6, `(tid >> 3) * 4` for Q4/Q5)
    a.lop3_imm(38, 15, if q6_mode { 3 } else { 7 }, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 3, 38, 0, Ctrl::stall(1));
    if q6_mode {
        a.shf_r_u32_imm(39, 15, 2, Ctrl::alu_stall()); // (lane >> 2)
        a.lop3_imm(39, 39, 1, RZ, 0xC0, Ctrl::alu_stall()); // half bit (0 or 1)
        a.shf_l_imm(42, 10, 1, Ctrl::alu_stall()); // g_tid * 2
        a.iadd(42, 42, 39, Ctrl::alu_stall()); // h_tid = g_tid * 2 + half
        a.shf_l_imm(42, 42, 2, Ctrl::alu_stall()); // h_tid * 4
    } else {
        a.shf_l_imm(42, 10, 2, Ctrl::alu_stall()); // g_tid * 4
    }

    a.mov64_reg(18, x_base_reg, Ctrl::addr_stall());
    for p in 0..pairs {
        let mi0 = p * 2;
        let mi1 = mi0 + 1;
        a.iadd64(36, 18, 20, Ctrl::addr_stall());
        let c_ldg0 = if p == 0 {
            Ctrl::stall(1).wr(4)
        } else {
            Ctrl::stall(1).wait_bar(0).wr(4)
        };
        a.ldg_p(Pred::P(0), MemWidth::B128, 28, 18, desc_ur, 0, c_ldg0);
        a.ldg_p(Pred::P(0), MemWidth::B128, 32, 36, desc_ur, 0, Ctrl::stall(2).wr(2));

        // Token mi0: STS.128 to XOR-swizzled SMEM + sub-warp sum_x -> smem_sum[mi0]
        a.nop(Ctrl::stall(1).wait_bar(4));
        a.sts_p(Pred::P(0), MemWidth::B128, 14, 28, (mi0 as i32) * 4096, Ctrl::stall(1).rd(0));
        a.fadd(40, 28, 29, false, Ctrl::stall(1));
        a.fadd(38, 30, 31, false, Ctrl::alu_stall());
        a.fadd(40, 40, 38, false, Ctrl::alu_stall());
        for &d in deltas {
            a.shfl_bfly(38, 40, d, Ctrl::stall(2).wr(1));
            a.fadd(40, 40, 38, false, Ctrl::alu_stall().wait_bar(1));
        }
        a.sts_p(
            Pred::P(3),
            MemWidth::B32,
            42,
            40,
            sum_smem_base + (mi0 as i32) * sum_row_stride,
            Ctrl::stall(1).rd(0),
        );

        // Token mi1: STS.128 to XOR-swizzled SMEM + sub-warp sum_x -> smem_sum[mi1]
        a.nop(Ctrl::stall(1).wait_bar(2));
        a.sts_p(Pred::P(0), MemWidth::B128, 14, 32, (mi1 as i32) * 4096, Ctrl::stall(1).rd(0));
        a.fadd(41, 32, 33, false, Ctrl::stall(1));
        a.fadd(39, 34, 35, false, Ctrl::alu_stall());
        a.fadd(41, 41, 39, false, Ctrl::alu_stall());
        for &d in deltas {
            a.shfl_bfly(39, 41, d, Ctrl::stall(2).wr(1));
            a.fadd(41, 41, 39, false, Ctrl::alu_stall().wait_bar(1));
        }
        a.sts_p(
            Pred::P(3),
            MemWidth::B32,
            42,
            41,
            sum_smem_base + (mi1 as i32) * sum_row_stride,
            Ctrl::stall(2).rd(0),
        );

        if p + 1 < pairs {
            a.iadd64(18, 36, 20, Ctrl::addr_stall());
        } else {
            a.nop(Ctrl::stall(1).wait_bar(0));
        }
    }
}

/// Peak-FFMA 2-token-interleaved M-batched dot accumulation (`8 FFMA`s / 10 cycles per 2 tokens!):
/// uses dual accumulators (`dqa_base + mi`, `dqb_base + mi`) so ZERO `sum_x` adds and ZERO
/// intra-loop merge instructions run per weight — every RAW distance >= 6 cycles!
fn emit_batched_4w_dot_smem(
    a: &mut Sm120Asm,
    m_batch: u8,
    smem_load_reg: u8,
    dqa_base: u8,
    dqb_base: u8,
) {
    assert!(m_batch % 2 == 0);
    let pairs = m_batch / 2;
    a.lds(MemWidth::B128, 28, smem_load_reg, 0, Ctrl::stall(1).wr(4));
    a.lds(MemWidth::B128, 32, smem_load_reg, 4096, Ctrl::stall(2).wr(2));

    for p in 0..pairs {
        let mi0 = p * 2;
        let mi1 = mi0 + 1;
        let a0 = dqa_base + mi0;
        let b0 = dqb_base + mi0;
        let a1 = dqa_base + mi1;
        let b1 = dqb_base + mi1;

        a.ffma(a0, 36, 28, a0, Ctrl::stall(1).wait_bar(4)); // t=0
        a.ffma(b0, 37, 29, b0, Ctrl::stall(1));             // t=1
        a.ffma(a1, 36, 32, a1, Ctrl::stall(1).wait_bar(2)); // t=2
        a.ffma(b1, 37, 33, b1, Ctrl::stall(3));             // t=3..5 (6 cyc to t=6!)
        a.ffma(a0, 38, 30, a0, Ctrl::stall(1));             // t=6
        a.ffma(b0, 39, 31, b0, Ctrl::stall(1));             // t=7
        a.ffma(a1, 38, 34, a1, Ctrl::stall(1));             // t=8
        a.ffma(b1, 39, 35, b1, Ctrl::stall(1));             // t=9
        if p + 1 < pairs {
            let n0 = ((p + 1) * 2) as i32;
            let n1 = n0 + 1;
            a.lds(MemWidth::B128, 28, smem_load_reg, n0 * 4096, Ctrl::stall(1).wr(4));
            a.lds(MemWidth::B128, 32, smem_load_reg, n1 * 4096, Ctrl::stall(2).wr(2));
        }
    }
}

/// Compute XOR-swizzled SMEM store offset (`R14`) and load base (`R43 = lane * 128`) with 0 padding!
/// `g_tid = tid >> 3` (`R10`), `R14 = g_tid * 128 + ((tid & 7) ^ (g_tid & 7)) * 16`, `R43 = lane * 128`.
fn emit_xor_smem_setup(a: &mut Sm120Asm) {
    a.shf_r_u32_imm(10, 12, 3, Ctrl::alu_stall()); // R10 = g_tid = tid >> 3
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::stall(1)); // tid & 7
    a.lop3_imm(18, 10, 7, RZ, 0xC0, Ctrl::alu_stall()); // g_tid & 7
    a.lop3(14, 14, 18, RZ, 0x3C, Ctrl::alu_stall()); // swiz_chunk = (tid & 7) ^ (g_tid & 7)
    a.shf_l_imm(14, 14, 4, Ctrl::stall(1)); // swiz_chunk * 16
    a.shf_l_imm(43, 15, 7, Ctrl::alu_stall()); // R43 = lane * 128
    a.imad_imm(14, 10, 128, 14, Ctrl::alu_stall()); // R14 = g_tid * 128 + swiz_chunk * 16
}

/// Compute XOR-swizzled SMEM load address for `c_lo = (w_reg << 1) + c_base` into `R18`!
fn emit_xor_smem_load_addr(a: &mut Sm120Asm, w_reg: u8, c_base: i32) {
    a.shf_l_imm(40, w_reg, 1, Ctrl::stall(1));
    a.lop3_imm(41, 15, 7, RZ, 0xC0, Ctrl::alu_stall()); // lane & 7
    if c_base != 0 {
        a.iadd_imm(40, 40, c_base, Ctrl::alu_stall());
    }
    a.lop3(40, 40, 41, RZ, 0x3C, Ctrl::alu_stall()); // (lane & 7) ^ c_lo
    a.shf_l_imm(40, 40, 4, Ctrl::alu_stall()); // * 16
    a.iadd(18, 43, 40, Ctrl::alu_stall()); // R18 = lane * 128 + ((lane & 7) ^ c_lo) * 16
}

/// `M`-batched (`M = 4` or `8`) GDDR7-saturated `Q4_G32_BF16` GEMV (`Y[M, N] = X[M, K] * W^T`).
///
/// Reads each weight tile from GDDR7 ONCE and computes `M` output tokens simultaneously
/// (amortizing both GDDR7 weight bandwidth and 4-bit IEEE-754 unpack `M`x!).
/// Launch with `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = M * 4608 B`.
/// Params (40 bytes): `[p_qs: u64, p_dm: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemv_q4g32_m_bf16_f32_sm120(m_batch: u8) -> GeneratedKernelSm120 {
    assert!(m_batch >= 2 && m_batch <= 8, "m_batch must be in 2..=8");
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    let acc_base = 44u8;
    let dot_base = acc_base + m_batch;
    let sum_base = dot_base + m_batch;
    let max_reg = sum_base + m_batch - 1;
    let regs = (((max_reg as u32) + 5 + 7) & !7).max(48);

    // R2:3=p_qs, R4:5=p_dm, R6:7=p_x, R8:9=p_y, R10=N (-> g_tid), R11=K (-> ng)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R14, lane=R15, row=R16; P1 = (row < N); safe_row = min(row, N-1) (R22)
    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    // Save y_row_stride = N * 4 (R13) and x_row_stride_64 = K * 4 (R20:21); apply grid.y batch offset!
    a.shf_l_imm(13, 10, 2, Ctrl::stall(1)); // N * 4
    a.shf_l_imm(20, 11, 2, Ctrl::stall(1)); // K * 4
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.s2r(23, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // batch_group
    a.imad_imm(23, 23, m_batch as u32, RZ, Ctrl::alu_stall().wait_bar(2)); // m0 = cta_y * m_batch
    a.imad(18, 23, 20, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 20, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::stall(1)); // p_x += m0 * K * 4
    a.imad(18, 23, 13, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 13, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::addr_stall()); // p_y += m0 * N * 4

    // Zero-padding XOR-swizzled SMEM setup (4096 B/token -> 3 CTAs/SM for M=8!)
    emit_xor_smem_setup(&mut a);

    // p_x_coop = p_x + tid * 16 (R6:7)
    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    // ng = K >> 5 (R11), row_qs_bytes = K >> 1 (R17)
    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    // p_qs += safe_row * (K/2) + lane * 16
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    // p_dm += (safe_row * ng + lane) * 4
    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    // Init g_base=0 (R17), 16.0f (R12), acc[0..M]=0.0; wait UR_desc (bar 0) once!
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4180_0000, Ctrl::stall(1));
    for mi in 0..m_batch {
        a.mov_imm(acc_base + mi, 0, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Issue GDDR7 qs + dm loads FIRST so they overlap with cooperative X[0..M] SMEM staging!
    a.iadd(36, 17, 10, Ctrl::stall(1)); // g_base + (tid>>3)
    a.iadd(37, 17, 15, Ctrl::alu_stall()); // g_base + lane
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1)); // P0 = x in bounds
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall()); // P2 = qs/dm in bounds
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 4, desc_ur, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));

    // Zero dot_q[0..M] and sum_x[0..M]
    for mi in 0..m_batch {
        a.mov_imm(dot_base + mi, 0, Ctrl::stall(1));
        a.mov_imm(sum_base + mi, 0, Ctrl::stall(1));
    }

    // Cooperatively load X[0..M] + precompute sum_x[0..M, 0..32] ONCE in SMEM!
    emit_stage_x_and_sum_smem(&mut a, m_batch, 6, desc_ur, false);
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // Looped 4-word (32 x 4-bit) unpack -> keeps code ~4.8 KiB (< 12 KiB L0 I-cache, 0 thrash!)
    a.mov_imm(19, 0, Ctrl::alu_stall().wait_bar(3)); // w = 0
    let l_w4 = a.new_label();
    a.bind_label(l_w4);
    emit_xor_smem_load_addr(&mut a, 19, 0);
    // Lo 4 nibbles of R24 -> R36..39 = 16.0f + nib[0..4]
    a.shf_l_imm(36, 24, 19, Ctrl::stall(1));
    a.shf_l_imm(37, 24, 15, Ctrl::stall(1));
    a.shf_l_imm(38, 24, 11, Ctrl::stall(1));
    a.shf_l_imm(39, 24, 7, Ctrl::alu_stall());
    a.lop3_imm(36, 36, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(37, 37, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(38, 38, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(39, 39, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall());
    emit_batched_4w_dot_smem(&mut a, m_batch, 18, dot_base, sum_base);

    // Hi 4 nibbles of R24 -> toggle bit 4 of R18 (`^= 16`) for XOR-swizzled hi chunk!
    a.lop3_imm(18, 18, 16, RZ, 0x3C, Ctrl::stall(1));
    a.shf_l_imm(36, 24, 3, Ctrl::stall(1));
    a.shf_r_u32_imm(37, 24, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(38, 24, 5, Ctrl::stall(1));
    a.shf_r_u32_imm(39, 24, 9, Ctrl::alu_stall());
    a.lop3_imm(36, 36, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(37, 37, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(38, 38, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(39, 39, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall());
    emit_batched_4w_dot_smem(&mut a, m_batch, 18, dot_base, sum_base);

    // Rotate R24 <- R25 <- R26 <- R27 and advance w
    a.mov_reg(24, 25, Ctrl::stall(1));
    a.mov_reg(25, 26, Ctrl::stall(1));
    a.mov_reg(26, 27, Ctrl::stall(1));
    a.iadd_imm(19, 19, 1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Lt, false, 0, 19, 4, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_w4, Ctrl::stall(5));

    // Merge dual accumulators (dot_base += sum_base), load precomputed sum_x[0..M] from SMEM, apply (d, -(m+16d))!
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.fadd(dot_base + mi, dot_base + mi, sum_base + mi, false, c);
    }
    a.shf_l_imm(42, 15, 2, Ctrl::alu_stall()); // lane * 4
    let sum_smem_base = (m_batch as i32) * 4096;
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::stall(2).wr(4) } else { Ctrl::stall(1).wr(4) };
        a.lds(MemWidth::B32, sum_base + mi, 42, sum_smem_base + (mi as i32) * 128, c);
    }
    a.nop(Ctrl::stall(1).wait_bar(5));
    a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::alu_stall());
    a.shf_l_imm(36, 22, 16, Ctrl::stall(1));
    a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(37, 36, 12, 37, Ctrl::alu_stall());
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.ffma(acc_base + mi, 36, dot_base + mi, acc_base + mi, c);
    }
    a.nop(Ctrl::stall(1).wait_bar(4));
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.ffma(acc_base + mi, 37, sum_base + mi, acc_base + mi, c);
    }

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 128, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    for mi in 0..m_batch {
        emit_warp_sum_f32(&mut a, acc_base + mi, 28);
    }

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Store Y[mi, row] for mi = 0..M using y_row_stride_64 in R20:21 (R20 = N*4, R21 = 0)
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.mov_reg(20, 13, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    for mi in 0..m_batch {
        a.stg(MemWidth::B32, 24, acc_base + mi, desc_ur, 0, Ctrl::stall(2).rd(1));
        if mi + 1 < m_batch {
            a.iadd64(24, 24, 20, Ctrl::addr_stall().wait_bar(1));
        }
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: format!("gemv_q4g32_m{m_batch}_bf16_f32_sm120"),
        code: a.finish(),
        regs,
        barriers: 1,
        smem_bytes: (m_batch as u32) * (4096 + 128),
        block_x: 256,
    }
}

/// `M`-batched (`M = 4` or `8`) GDDR7-saturated `Q5_G32_BF16` GEMV (`Y[M, N] = X[M, K] * W^T`).
/// Params (40 bytes): `[p_qs: u64, p_aux: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemv_q5g32_m_bf16_f32_sm120(m_batch: u8) -> GeneratedKernelSm120 {
    assert!(m_batch >= 2 && m_batch <= 8, "m_batch must be in 2..=8");
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R44:45 = (dm, qh), R46..49 = qh_shift[0..4]; acc/dot/sum start at R50!
    let acc_base = 50u8;
    let dot_base = acc_base + m_batch;
    let sum_base = dot_base + m_batch;
    let max_reg = sum_base + m_batch - 1;
    let regs = (((max_reg as u32) + 5 + 7) & !7).max(56);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    a.shf_l_imm(13, 10, 2, Ctrl::stall(1)); // N * 4
    a.shf_l_imm(20, 11, 2, Ctrl::stall(1)); // K * 4
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.s2r(23, SReg::CtaIdY, Ctrl::stall(2).wr(2));
    a.imad_imm(23, 23, m_batch as u32, RZ, Ctrl::alu_stall().wait_bar(2));
    a.imad(18, 23, 20, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 20, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::stall(1));
    a.imad(18, 23, 13, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 13, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

    emit_xor_smem_setup(&mut a);

    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    // p_qs += safe_row * (K/2) + lane * 16
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    // p_aux += (safe_row * ng + lane) * 8
    a.shf_l_imm(17, 11, 3, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 3, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4200_0000, Ctrl::stall(1)); // 32.0f 5-bit bias
    for mi in 0..m_batch {
        a.mov_imm(acc_base + mi, 0, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B64, 44, 4, desc_ur, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));

    for mi in 0..m_batch {
        a.mov_imm(dot_base + mi, 0, Ctrl::stall(1));
        a.mov_imm(sum_base + mi, 0, Ctrl::stall(1));
    }

    emit_stage_x_and_sum_smem(&mut a, m_batch, 6, desc_ur, false);
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // Looped 4-word (32 x 5-bit) unpack -> keeps code ~5.4 KiB (< 12 KiB L0 I-cache!)
    a.mov_imm(19, 0, Ctrl::alu_stall().wait_bar(3).wait_bar(5)); // w = 0
    let l_w5 = a.new_label();
    a.bind_label(l_w5);
    emit_xor_smem_load_addr(&mut a, 19, 0);

    // Lo 4 weights (bits 0..15 of R24, bits 0..3 of R45) -> 32.0f + q_u5
    a.shf_l_imm(36, 24, 18, Ctrl::stall(1));
    a.shf_l_imm(37, 24, 14, Ctrl::stall(1));
    a.shf_l_imm(38, 24, 10, Ctrl::stall(1));
    a.shf_l_imm(39, 24, 6, Ctrl::stall(1));
    a.shf_l_imm(46, 45, 22, Ctrl::stall(1));
    a.shf_l_imm(47, 45, 21, Ctrl::stall(1));
    a.shf_l_imm(48, 45, 20, Ctrl::stall(1));
    a.shf_l_imm(49, 45, 19, Ctrl::alu_stall());
    a.lop3_imm(36, 36, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(37, 37, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(38, 38, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(39, 39, 0x003C_0000, 12, 0xEA, Ctrl::alu_stall());
    a.lop3_imm(36, 46, 0x0040_0000, 36, 0xEA, Ctrl::stall(1));
    a.lop3_imm(37, 47, 0x0040_0000, 37, 0xEA, Ctrl::stall(1));
    a.lop3_imm(38, 48, 0x0040_0000, 38, 0xEA, Ctrl::stall(1));
    a.lop3_imm(39, 49, 0x0040_0000, 39, 0xEA, Ctrl::alu_stall());
    emit_batched_4w_dot_smem(&mut a, m_batch, 18, dot_base, sum_base);

    // Hi 4 weights (bits 16..31 of R24, bits 4..7 of R45)
    a.lop3_imm(18, 18, 16, RZ, 0x3C, Ctrl::stall(1));
    a.shf_l_imm(36, 24, 2, Ctrl::stall(1));
    a.shf_r_u32_imm(37, 24, 2, Ctrl::stall(1));
    a.shf_r_u32_imm(38, 24, 6, Ctrl::stall(1));
    a.shf_r_u32_imm(39, 24, 10, Ctrl::stall(1));
    a.shf_l_imm(46, 45, 18, Ctrl::stall(1));
    a.shf_l_imm(47, 45, 17, Ctrl::stall(1));
    a.shf_l_imm(48, 45, 16, Ctrl::stall(1));
    a.shf_l_imm(49, 45, 15, Ctrl::alu_stall());
    a.lop3_imm(36, 36, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(37, 37, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(38, 38, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
    a.lop3_imm(39, 39, 0x003C_0000, 12, 0xEA, Ctrl::alu_stall());
    a.lop3_imm(36, 46, 0x0040_0000, 36, 0xEA, Ctrl::stall(1));
    a.lop3_imm(37, 47, 0x0040_0000, 37, 0xEA, Ctrl::stall(1));
    a.lop3_imm(38, 48, 0x0040_0000, 38, 0xEA, Ctrl::stall(1));
    a.lop3_imm(39, 49, 0x0040_0000, 39, 0xEA, Ctrl::alu_stall());
    emit_batched_4w_dot_smem(&mut a, m_batch, 18, dot_base, sum_base);

    // Rotate qs words and shift qh mask right by 8 bits for next word!
    a.mov_reg(24, 25, Ctrl::stall(1));
    a.mov_reg(25, 26, Ctrl::stall(1));
    a.mov_reg(26, 27, Ctrl::stall(1));
    a.shf_r_u32_imm(45, 45, 8, Ctrl::stall(1));
    a.iadd_imm(19, 19, 1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Lt, false, 0, 19, 4, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_w5, Ctrl::stall(5));

    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.fadd(dot_base + mi, dot_base + mi, sum_base + mi, false, c);
    }
    a.shf_l_imm(42, 15, 2, Ctrl::alu_stall());
    let sum_smem_base = (m_batch as i32) * 4096;
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::stall(2).wr(4) } else { Ctrl::stall(1).wr(4) };
        a.lds(MemWidth::B32, sum_base + mi, 42, sum_smem_base + (mi as i32) * 128, c);
    }
    a.mov_imm_p(Pred::NotP(2), 44, 0, Ctrl::alu_stall());
    a.shf_l_imm(36, 44, 16, Ctrl::stall(1));
    a.lop3_imm(37, 44, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(37, 36, 12, 37, Ctrl::alu_stall());
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.ffma(acc_base + mi, 36, dot_base + mi, acc_base + mi, c);
    }
    a.nop(Ctrl::stall(1).wait_bar(4));
    for mi in 0..m_batch {
        let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.ffma(acc_base + mi, 37, sum_base + mi, acc_base + mi, c);
    }

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 256, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    for mi in 0..m_batch {
        emit_warp_sum_f32(&mut a, acc_base + mi, 28);
    }

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.mov_reg(20, 13, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    for mi in 0..m_batch {
        a.stg(MemWidth::B32, 24, acc_base + mi, desc_ur, 0, Ctrl::stall(2).rd(1));
        if mi + 1 < m_batch {
            a.iadd64(24, 24, 20, Ctrl::addr_stall().wait_bar(1));
        }
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: format!("gemv_q5g32_m{m_batch}_bf16_f32_sm120"),
        code: a.finish(),
        regs,
        barriers: 1,
        smem_bytes: (m_batch as u32) * (4096 + 128),
        block_x: 256,
    }
}

/// `M`-batched (`M = 4` or `8`) GDDR7-saturated `Q6_G16_BF16` GEMV (`Y[M, N] = X[M, K] * W^T`).
/// Params (48 bytes): `[p_qs: u64, p_qh: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemv_q6g16_m_bf16_f32_sm120(m_batch: u8) -> GeneratedKernelSm120 {
    assert!(m_batch >= 2 && m_batch <= 8, "m_batch must be in 2..=8");
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R50:51 = p_y; acc/dot/sum start at R52!
    let acc_base = 52u8;
    let dot_base = acc_base + m_batch;
    let sum_base = dot_base + m_batch;
    let max_reg = sum_base + m_batch - 1;
    let regs = (((max_reg as u32) + 5 + 7) & !7).max(64);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(50, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    a.shf_l_imm(13, 10, 2, Ctrl::stall(1)); // N * 4
    a.shf_l_imm(20, 11, 2, Ctrl::stall(1)); // K * 4
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.s2r(23, SReg::CtaIdY, Ctrl::stall(2).wr(2));
    a.imad_imm(23, 23, m_batch as u32, RZ, Ctrl::alu_stall().wait_bar(2));
    a.imad(18, 23, 20, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 20, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::stall(1)); // p_x += m0 * K * 4
    a.imad(18, 23, 13, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 13, RZ, Ctrl::alu_stall());
    a.iadd64(50, 50, 18, Ctrl::addr_stall()); // p_y += m0 * N * 4

    emit_xor_smem_setup(&mut a);

    // p_x_coop = p_x + tid * 16 (R8:9)
    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 11, 3, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 3, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4280_0000, Ctrl::stall(1)); // 64.0f 6-bit bias
    for mi in 0..m_batch {
        a.mov_imm(acc_base + mi, 0, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B64, 44, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 6, desc_ur, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));

    emit_stage_x_and_sum_smem(&mut a, m_batch, 8, desc_ur, true);
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    a.nop(Ctrl::stall(1).wait_bar(3));
    for half16 in 0..2usize {
        let qh_reg = 44 + (half16 as u8);
        for mi in 0..m_batch {
            a.mov_imm(dot_base + mi, 0, Ctrl::stall(1));
            a.mov_imm(sum_base + mi, 0, Ctrl::stall(1));
        }
        // Looped sub = 0..2 (rotating R24..27 and shifting qh_reg >>= 16) -> keeps code ~7.4 KiB (< 12 KiB L0!)
        a.mov_imm(19, 0, Ctrl::alu_stall());
        let l_sub = a.new_label();
        a.bind_label(l_sub);
        emit_xor_smem_load_addr(&mut a, 19, (half16 as i32) * 4);

        // Lo 4 weights (bits 0..15 of R24, bits 0..7 of qh_reg) -> 64.0f + q_u6 = 96.0f + q_s6
        a.shf_l_imm(36, 24, 17, Ctrl::stall(1));
        a.shf_l_imm(37, 24, 13, Ctrl::stall(1));
        a.shf_l_imm(38, 24, 9, Ctrl::stall(1));
        a.shf_l_imm(39, 24, 5, Ctrl::stall(1));
        a.shf_l_imm(46, qh_reg, 21, Ctrl::stall(1));
        a.shf_l_imm(47, qh_reg, 19, Ctrl::stall(1));
        a.shf_l_imm(48, qh_reg, 17, Ctrl::stall(1));
        a.shf_l_imm(49, qh_reg, 15, Ctrl::alu_stall());
        a.lop3_imm(36, 36, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 39, 0x001E_0000, 12, 0xEA, Ctrl::alu_stall());
        a.lop3_imm(36, 46, 0x0060_0000, 36, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 47, 0x0060_0000, 37, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 48, 0x0060_0000, 38, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 49, 0x0060_0000, 39, 0xEA, Ctrl::alu_stall());
        emit_batched_4w_dot_smem(&mut a, m_batch, 18, dot_base, sum_base);

        // Hi 4 weights (bits 16..31 of R24, bits 8..15 of qh_reg)
        a.lop3_imm(18, 18, 16, RZ, 0x3C, Ctrl::stall(1));
        a.shf_l_imm(36, 24, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(37, 24, 3, Ctrl::stall(1));
        a.shf_r_u32_imm(38, 24, 7, Ctrl::stall(1));
        a.shf_r_u32_imm(39, 24, 11, Ctrl::stall(1));
        a.shf_l_imm(46, qh_reg, 13, Ctrl::stall(1));
        a.shf_l_imm(47, qh_reg, 11, Ctrl::stall(1));
        a.shf_l_imm(48, qh_reg, 9, Ctrl::stall(1));
        a.shf_l_imm(49, qh_reg, 7, Ctrl::alu_stall());
        a.lop3_imm(36, 36, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 39, 0x001E_0000, 12, 0xEA, Ctrl::alu_stall());
        a.lop3_imm(36, 46, 0x0060_0000, 36, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 47, 0x0060_0000, 37, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 48, 0x0060_0000, 38, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 49, 0x0060_0000, 39, 0xEA, Ctrl::alu_stall());
        emit_batched_4w_dot_smem(&mut a, m_batch, 18, dot_base, sum_base);

        // Rotate qs words and shift qh_reg >>= 16 for sub = 1
        a.mov_reg(24, 25, Ctrl::stall(1));
        a.mov_reg(25, 26, Ctrl::stall(1));
        a.mov_reg(26, 27, Ctrl::stall(1));
        a.shf_r_u32_imm(qh_reg, qh_reg, 16, Ctrl::stall(1));
        a.iadd_imm(19, 19, 1, Ctrl::alu_stall());
        a.isetp_imm(CmpOp::Lt, false, 0, 19, 2, Ctrl::pred_stall());
        a.bra_p(Pred::P(0), l_sub, Ctrl::stall(5));

        // Merge dual accumulators (dot_base += sum_base) and load precomputed 16-elem sum_x[0..M, half16]!
        for mi in 0..m_batch {
            let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            a.fadd(dot_base + mi, dot_base + mi, sum_base + mi, false, c);
        }
        a.shf_l_imm(42, 15, 3, Ctrl::alu_stall()); // lane * 8
        let sum_smem_base = (m_batch as i32) * 4096 + (half16 as i32) * 4;
        for mi in 0..m_batch {
            let c = if mi + 1 == m_batch { Ctrl::stall(2).wr(4) } else { Ctrl::stall(1).wr(4) };
            a.lds(MemWidth::B32, sum_base + mi, 42, sum_smem_base + (mi as i32) * 256, c);
        }
        if half16 == 0 {
            a.nop(Ctrl::stall(1).wait_bar(5));
            a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::alu_stall());
            a.shf_l_imm(37, 22, 16, Ctrl::alu_stall()); // s0
        } else {
            a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // s1
        }
        a.nop(Ctrl::stall(1).wait_bar(4));
        for mi in 0..m_batch {
            let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            a.fmul_imm(sum_base + mi, sum_base + mi, -96.0, c);
        }
        for mi in 0..m_batch {
            let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            a.fadd(dot_base + mi, dot_base + mi, sum_base + mi, false, c);
        }
        for mi in 0..m_batch {
            let c = if mi + 1 == m_batch { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            a.ffma(acc_base + mi, 37, dot_base + mi, acc_base + mi, c);
        }
    }

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 256, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 128, Ctrl::stall(1));
    a.iadd64_imm(8, 8, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    for mi in 0..m_batch {
        emit_warp_sum_f32(&mut a, acc_base + mi, 28);
    }

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 50, 18, Ctrl::addr_stall());
    a.mov_reg(20, 13, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    for mi in 0..m_batch {
        a.stg(MemWidth::B32, 24, acc_base + mi, desc_ur, 0, Ctrl::stall(2).rd(1));
        if mi + 1 < m_batch {
            a.iadd64(24, 24, 20, Ctrl::addr_stall().wait_bar(1));
        }
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: format!("gemv_q6g16_m{m_batch}_bf16_f32_sm120"),
        code: a.finish(),
        regs,
        barriers: 1,
        smem_bytes: (m_batch as u32) * (4096 + 256),
        block_x: 256,
    }
}

/// `M`-batched (`M = 4` or `8`) `Q8_G32_F32` GEMV (`Y[M, N] = X[M, K] * W^T`, zero SMEM, L1-cached `X`).
/// Params (40 bytes): `[p_qs: u64, p_s: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemv_q8g32_m_f32_sm120(m_batch: u8) -> GeneratedKernelSm120 {
    assert!(m_batch >= 2 && m_batch <= 8, "m_batch must be in 2..=8");
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    let acc_base = 44u8;
    let dot_base = acc_base + m_batch;
    let max_reg = dot_base + m_batch - 1;
    let regs = (((max_reg as u32) + 5 + 7) & !7).max(56);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 16, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Save y_stride = N * 4 (R13) and x_stride_64 = K * 4 (R42:43); apply grid.y batch offset!
    a.shf_l_imm(13, 10, 2, Ctrl::stall(1));
    a.shf_l_imm(42, 11, 2, Ctrl::stall(1));
    a.mov_imm(43, 0, Ctrl::stall(1));
    a.s2r(23, SReg::CtaIdY, Ctrl::stall(2).wr(2));
    a.imad_imm(23, 23, m_batch as u32, RZ, Ctrl::alu_stall().wait_bar(2));
    a.imad(18, 23, 42, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 42, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::stall(1));
    a.imad(18, 23, 13, RZ, Ctrl::stall(1));
    a.imad_hi(19, 23, 13, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

    // p_qs += row * K + lane * 16
    a.imad(18, 16, 11, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 11, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    // p_s += (row * ng + (lane >> 1)) * 4
    a.shf_r_u32_imm(17, 11, 5, Ctrl::alu_stall());
    a.shf_l_imm(17, 17, 2, Ctrl::alu_stall());
    a.imad(18, 16, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_r_u32_imm(18, 15, 1, Ctrl::alu_stall());
    a.shf_l_imm(18, 18, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    // p_x += lane * 64
    a.shf_l_imm(18, 15, 6, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 15, 4, Ctrl::stall(1)); // k_pos = lane * 16
    a.mov_imm(40, 0x4380_0000, Ctrl::stall(1)); // 256.0f
    for mi in 0..m_batch {
        a.mov_imm(acc_base + mi, 0, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 22, 4, desc_ur, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 512, Ctrl::stall(1));
    for mi in 0..m_batch {
        a.mov_imm(dot_base + mi, 0, Ctrl::stall(1));
    }

    for chunk in 0..4usize {
        let w_reg = 24 + (chunk as u8);
        let x_off = (chunk as i32) * 16;
        let c0 = if chunk == 0 { Ctrl::alu_stall().wait_bar(3) } else { Ctrl::alu_stall() };
        a.lop3_imm(39, w_reg, 0x8080_8080, RZ, 0x3C, c0);
        a.shf_l_imm(32, 39, 15, Ctrl::stall(1));
        a.shf_l_imm(33, 39, 7, Ctrl::stall(1));
        a.shf_r_u32_imm(34, 39, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(35, 39, 9, Ctrl::alu_stall());
        a.lop3_imm(32, 32, 0x007F_8000, 40, 0xEA, Ctrl::stall(1));
        a.lop3_imm(33, 33, 0x007F_8000, 40, 0xEA, Ctrl::stall(1));
        a.lop3_imm(34, 34, 0x007F_8000, 40, 0xEA, Ctrl::stall(1));
        a.lop3_imm(35, 35, 0x007F_8000, 40, 0xEA, Ctrl::alu_stall());
        a.fadd_imm(32, 32, -384.0, Ctrl::stall(1));
        a.fadd_imm(33, 33, -384.0, Ctrl::stall(1));
        a.fadd_imm(34, 34, -384.0, Ctrl::stall(1));
        a.fadd_imm(35, 35, -384.0, Ctrl::alu_stall());

        // Loop mi = 0..M reusing unpacked weights R32..35 (6-cycle RAW-safe via scratch R36, R37)!
        a.mov64_reg(18, 6, Ctrl::addr_stall());
        for mi in 0..m_batch {
            a.ldg(MemWidth::B128, 28, 18, desc_ur, x_off, Ctrl::stall(2).wr(4));
            a.ffma(dot_base + mi, 32, 28, dot_base + mi, Ctrl::stall(1).wait_bar(4));
            a.fmul(36, 33, 29, Ctrl::stall(1));
            a.fmul(37, 34, 30, Ctrl::stall(4));
            a.ffma(dot_base + mi, 35, 31, dot_base + mi, Ctrl::stall(1));
            a.fadd(36, 36, 37, false, Ctrl::alu_stall());
            a.fadd(dot_base + mi, dot_base + mi, 36, false, Ctrl::alu_stall());
            if mi + 1 < m_batch {
                a.iadd64(18, 18, 42, Ctrl::addr_stall());
            }
        }
    }

    a.nop(Ctrl::stall(1).wait_bar(5));
    for mi in 0..m_batch {
        a.ffma(acc_base + mi, 22, dot_base + mi, acc_base + mi, Ctrl::alu_stall());
    }

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 2048, Ctrl::addr_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    for mi in 0..m_batch {
        emit_warp_sum_f32(&mut a, acc_base + mi, 28);
    }

    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.mov_reg(20, 13, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    for mi in 0..m_batch {
        a.stg(MemWidth::B32, 24, acc_base + mi, desc_ur, 0, Ctrl::stall(2).rd(1));
        if mi + 1 < m_batch {
            a.iadd64(24, 24, 20, Ctrl::addr_stall().wait_bar(1));
        }
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: format!("gemv_q8g32_m{m_batch}_f32_sm120"),
        code: a.finish(),
        regs,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// =============================================================================
// Tensor Core HMMA.16816.BF16 Prefill Cast & Linear-Coalesced Dequantizers
// =============================================================================

/// Convert `X_f32[M_real, K]` -> `A_bf16[M_pad, K]` (zero-padding rows `M_real..M_pad`) via
/// hardware `F2FP.BF16.F32.PACK_AB`, feeding `emit_hmma_gemm_128x128x32_bf16_sm120`!
///
/// Each thread converts 8 floats -> 8 BF16s (`16 B` `STG.E.128`). `K % 8 == 0`.
/// Launch with `grid = ((K / 8 + 255) / 256, M_pad, 1)`, `block = (256, 1, 1)`.
/// Params (24 bytes): `[p_src: u64, p_dst: u64, m_real: u32, k_dim: u32]`.
pub fn emit_f32_to_bf16_pad_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_src, R4:5=p_dst, R6=m_real, R7=K
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(7, SM120_CBUF0_PARAM_BASE + 20, Ctrl::stall(1).wr(1));
    a.s2r(8, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(9, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // row

    // col8 = cta_x * 256 + tid (R11), k8 = K >> 3 (R12)
    a.imad_imm(11, 9, 256, 8, Ctrl::alu_stall().wait_bar(2));
    a.shf_r_u32_imm(12, 7, 3, Ctrl::alu_stall().wait_bar(1));
    a.isetp(CmpOp::Ge, false, 0, 11, 12, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // dst_off = (row * K + col8 * 8) * 2
    a.shf_l_imm(13, 11, 3, Ctrl::alu_stall()); // col = col8 * 8
    a.imad(14, 10, 7, 13, Ctrl::alu_stall()); // elem_idx = row * K + col
    a.imad_imm(16, 14, 2, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 2, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());

    let l_zero = a.new_label();
    let l_store = a.new_label();
    a.isetp(CmpOp::Ge, false, 0, 10, 6, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_zero, Ctrl::stall(5));

    // src_off = elem_idx * 4
    a.imad_imm(16, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 16, Ctrl::stall(2).wr(3));
    a.f2fp_bf16_pack(28, 21, 20, Ctrl::stall(1).wait_bar(3));
    a.f2fp_bf16_pack(29, 23, 22, Ctrl::stall(1));
    a.f2fp_bf16_pack(30, 25, 24, Ctrl::stall(1));
    a.f2fp_bf16_pack(31, 27, 26, Ctrl::alu_stall());
    a.bra(l_store, Ctrl::stall(5));

    a.bind_label(l_zero);
    a.mov_imm(28, 0, Ctrl::stall(1));
    a.mov_imm(29, 0, Ctrl::stall(1));
    a.mov_imm(30, 0, Ctrl::stall(1));
    a.mov_imm(31, 0, Ctrl::alu_stall().wait_bar(0));

    a.bind_label(l_store);
    a.stg(MemWidth::B128, 4, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "f32_to_bf16_pad_sm120".into(),
        code: a.finish(),
        regs: 36,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Linear-coalesced `Q4_G32_BF16 -> BF16` weight dequantizer (1 thread = 32-element group = 64B BF16).
///
/// Launch with `grid = ((total_groups + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
/// Params (28 bytes): `[p_qs: u64, p_dm: u64, p_dst: u64, total_groups: u32]`.
pub fn emit_dequant_q4g32_to_bf16_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2)); // gid
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // p_qs += gid * 16, p_dm += gid * 4, p_dst += gid * 64
    a.imad_imm(12, 11, 16, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 16, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::stall(1));

    a.imad_imm(12, 11, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 4, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 12, Ctrl::stall(1));

    a.imad_imm(12, 11, 64, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 64, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 12, Ctrl::addr_stall());

    a.ldg(MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // qs R16..19
    a.ldg(MemWidth::B32, 20, 4, desc_ur, 0, Ctrl::stall(2).wr(4)); // dm R20
    a.mov_imm(15, 0x4180_0000, Ctrl::stall(1)); // 16.0f

    a.shf_l_imm(21, 20, 16, Ctrl::stall(1).wait_bar(4)); // d
    a.lop3_imm(22, 20, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // m
    a.ffma(22, 21, 15, 22, Ctrl::alu_stall());
    a.lop3_imm(22, 22, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall()); // -(m + 16*d)

    for w in 0..4usize {
        let qreg = 16 + (w as u8);
        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1).wait_bar(1) };
        // Lo 4 nibbles -> R24..27 -> packed BF16 in R28..29
        a.shf_l_imm(24, qreg, 19, c0);
        a.shf_l_imm(25, qreg, 15, Ctrl::stall(1));
        a.shf_l_imm(26, qreg, 11, Ctrl::stall(1));
        a.shf_l_imm(27, qreg, 7, Ctrl::alu_stall());
        a.lop3_imm(24, 24, 0x0078_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(25, 25, 0x0078_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(26, 26, 0x0078_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(27, 27, 0x0078_0000, 15, 0xEA, Ctrl::alu_stall());
        a.ffma(24, 24, 21, 22, Ctrl::stall(1));
        a.ffma(25, 25, 21, 22, Ctrl::stall(1));
        a.ffma(26, 26, 21, 22, Ctrl::stall(1));
        a.ffma(27, 27, 21, 22, Ctrl::alu_stall());
        a.f2fp_bf16_pack(28, 25, 24, Ctrl::stall(1));
        a.f2fp_bf16_pack(29, 27, 26, Ctrl::stall(1));

        // Hi 4 nibbles -> R24..27 -> packed BF16 in R30..31
        a.shf_l_imm(24, qreg, 3, Ctrl::stall(1));
        a.shf_r_u32_imm(25, qreg, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(26, qreg, 5, Ctrl::stall(1));
        a.shf_r_u32_imm(27, qreg, 9, Ctrl::alu_stall());
        a.lop3_imm(24, 24, 0x0078_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(25, 25, 0x0078_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(26, 26, 0x0078_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(27, 27, 0x0078_0000, 15, 0xEA, Ctrl::alu_stall());
        a.ffma(24, 24, 21, 22, Ctrl::stall(1));
        a.ffma(25, 25, 21, 22, Ctrl::stall(1));
        a.ffma(26, 26, 21, 22, Ctrl::stall(1));
        a.ffma(27, 27, 21, 22, Ctrl::alu_stall());
        a.f2fp_bf16_pack(30, 25, 24, Ctrl::stall(1));
        a.f2fp_bf16_pack(31, 27, 26, Ctrl::alu_stall());

        a.stg(MemWidth::B128, 6, 28, desc_ur, (w as i32) * 16, Ctrl::stall(2).rd(1));
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "dequant_q4g32_to_bf16_sm120".into(),
        code: a.finish(),
        regs: 36,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Linear-coalesced `Q5_G32_BF16 -> BF16` weight dequantizer (1 thread = 32-element group = 64B BF16).
/// Params (28 bytes): `[p_qs: u64, p_aux: u64, p_dst: u64, total_groups: u32]`.
pub fn emit_dequant_q5g32_to_bf16_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.imad_imm(12, 11, 16, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 16, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::stall(1));

    a.imad_imm(12, 11, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 8, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 12, Ctrl::stall(1));

    a.imad_imm(12, 11, 64, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 64, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 12, Ctrl::addr_stall());

    a.ldg(MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // qs R16..19
    a.ldg(MemWidth::B64, 20, 4, desc_ur, 0, Ctrl::stall(2).wr(4)); // R20=dm, R21=qh
    a.mov_imm(15, 0x4200_0000, Ctrl::stall(1)); // 32.0f

    a.shf_l_imm(22, 20, 16, Ctrl::stall(1).wait_bar(4)); // d
    a.lop3_imm(23, 20, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // m
    a.ffma(23, 22, 15, 23, Ctrl::alu_stall());
    a.lop3_imm(23, 23, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall()); // -(m + 32*d)

    for w in 0..4usize {
        let qreg = 16 + (w as u8);
        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1).wait_bar(1) };

        // Lo 4 weights -> R24..27 -> R28..29
        a.shf_l_imm(24, qreg, 18, c0);
        a.shf_l_imm(25, qreg, 14, Ctrl::stall(1));
        a.shf_l_imm(26, qreg, 10, Ctrl::stall(1));
        a.shf_l_imm(27, qreg, 6, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + k) as u32;
            let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            if bit <= 22 {
                a.shf_l_imm(32 + k as u8, 21, 22 - bit, ctrl);
            } else {
                a.shf_r_u32_imm(32 + k as u8, 21, bit - 22, ctrl);
            }
        }
        a.lop3_imm(24, 24, 0x003C_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(25, 25, 0x003C_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(26, 26, 0x003C_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(27, 27, 0x003C_0000, 15, 0xEA, Ctrl::alu_stall());
        a.lop3_imm(24, 32, 0x0040_0000, 24, 0xEA, Ctrl::stall(1));
        a.lop3_imm(25, 33, 0x0040_0000, 25, 0xEA, Ctrl::stall(1));
        a.lop3_imm(26, 34, 0x0040_0000, 26, 0xEA, Ctrl::stall(1));
        a.lop3_imm(27, 35, 0x0040_0000, 27, 0xEA, Ctrl::alu_stall());
        a.ffma(24, 24, 22, 23, Ctrl::stall(1));
        a.ffma(25, 25, 22, 23, Ctrl::stall(1));
        a.ffma(26, 26, 22, 23, Ctrl::stall(1));
        a.ffma(27, 27, 22, 23, Ctrl::alu_stall());
        a.f2fp_bf16_pack(28, 25, 24, Ctrl::stall(1));
        a.f2fp_bf16_pack(29, 27, 26, Ctrl::stall(1));

        // Hi 4 weights -> R24..27 -> R30..31
        a.shf_l_imm(24, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(25, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(26, qreg, 6, Ctrl::stall(1));
        a.shf_r_u32_imm(27, qreg, 10, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + 4 + k) as u32;
            let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            if bit <= 22 {
                a.shf_l_imm(32 + k as u8, 21, 22 - bit, ctrl);
            } else {
                a.shf_r_u32_imm(32 + k as u8, 21, bit - 22, ctrl);
            }
        }
        a.lop3_imm(24, 24, 0x003C_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(25, 25, 0x003C_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(26, 26, 0x003C_0000, 15, 0xEA, Ctrl::stall(1));
        a.lop3_imm(27, 27, 0x003C_0000, 15, 0xEA, Ctrl::alu_stall());
        a.lop3_imm(24, 32, 0x0040_0000, 24, 0xEA, Ctrl::stall(1));
        a.lop3_imm(25, 33, 0x0040_0000, 25, 0xEA, Ctrl::stall(1));
        a.lop3_imm(26, 34, 0x0040_0000, 26, 0xEA, Ctrl::stall(1));
        a.lop3_imm(27, 35, 0x0040_0000, 27, 0xEA, Ctrl::alu_stall());
        a.ffma(24, 24, 22, 23, Ctrl::stall(1));
        a.ffma(25, 25, 22, 23, Ctrl::stall(1));
        a.ffma(26, 26, 22, 23, Ctrl::stall(1));
        a.ffma(27, 27, 22, 23, Ctrl::alu_stall());
        a.f2fp_bf16_pack(30, 25, 24, Ctrl::stall(1));
        a.f2fp_bf16_pack(31, 27, 26, Ctrl::alu_stall());

        a.stg(MemWidth::B128, 6, 28, desc_ur, (w as i32) * 16, Ctrl::stall(2).rd(1));
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "dequant_q5g32_to_bf16_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Linear-coalesced `Q6_G16_BF16 -> BF16` weight dequantizer (1 thread = 32-element group = 64B BF16).
/// Params (36 bytes): `[p_qs: u64, p_qh: u64, p_sc: u64, p_dst: u64, total_groups: u32]`.
pub fn emit_dequant_q6g16_to_bf16_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(13, 12, 256, 11, Ctrl::alu_stall().wait_bar(2)); // gid
    a.isetp(CmpOp::Ge, false, 0, 13, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.imad_imm(14, 13, 16, RZ, Ctrl::stall(1));
    a.imad_hi_imm(15, 13, 16, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1));

    a.imad_imm(14, 13, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(15, 13, 8, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 14, Ctrl::stall(1));

    a.imad_imm(14, 13, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(15, 13, 4, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 14, Ctrl::stall(1));

    a.imad_imm(14, 13, 64, RZ, Ctrl::stall(1));
    a.imad_hi_imm(15, 13, 64, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 14, Ctrl::addr_stall());

    a.ldg(MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // qs R16..19
    a.ldg(MemWidth::B64, 20, 4, desc_ur, 0, Ctrl::stall(1).wr(3)); // qh R20..21
    a.ldg(MemWidth::B32, 22, 6, desc_ur, 0, Ctrl::stall(2).wr(4)); // sc R22
    a.mov_imm(38, 0x4280_0000, Ctrl::stall(1)); // 64.0f

    for half16 in 0..2usize {
        let qh_reg = 20 + (half16 as u8);
        if half16 == 0 {
            a.shf_l_imm(23, 22, 16, Ctrl::alu_stall().wait_bar(4)); // s0
        } else {
            a.lop3_imm(23, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // s1
        }
        // bias_shift = -96.0f * s (R39) so s * (96 + q_s6) + (-96*s) = s * q_s6!
        a.fmul_imm(39, 23, -96.0, Ctrl::alu_stall());

        for sub in 0..2usize {
            let w = half16 * 2 + sub;
            let qreg = 16 + (w as u8);
            let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1).wait_bar(1) };

            // Lo 4 weights -> R24..27 -> R28..29
            a.shf_l_imm(24, qreg, 17, c0);
            a.shf_l_imm(25, qreg, 13, Ctrl::stall(1));
            a.shf_l_imm(26, qreg, 9, Ctrl::stall(1));
            a.shf_l_imm(27, qreg, 5, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + k * 2) as u32;
                let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
                if bit <= 21 {
                    a.shf_l_imm(32 + k as u8, qh_reg, 21 - bit, ctrl);
                } else {
                    a.shf_r_u32_imm(32 + k as u8, qh_reg, bit - 21, ctrl);
                }
            }
            a.lop3_imm(24, 24, 0x001E_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(25, 25, 0x001E_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(26, 26, 0x001E_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(27, 27, 0x001E_0000, 38, 0xEA, Ctrl::alu_stall());
            a.lop3_imm(24, 32, 0x0060_0000, 24, 0xEA, Ctrl::stall(1));
            a.lop3_imm(25, 33, 0x0060_0000, 25, 0xEA, Ctrl::stall(1));
            a.lop3_imm(26, 34, 0x0060_0000, 26, 0xEA, Ctrl::stall(1));
            a.lop3_imm(27, 35, 0x0060_0000, 27, 0xEA, Ctrl::alu_stall());
            a.ffma(24, 24, 23, 39, Ctrl::stall(1));
            a.ffma(25, 25, 23, 39, Ctrl::stall(1));
            a.ffma(26, 26, 23, 39, Ctrl::stall(1));
            a.ffma(27, 27, 23, 39, Ctrl::alu_stall());
            a.f2fp_bf16_pack(28, 25, 24, Ctrl::stall(1));
            a.f2fp_bf16_pack(29, 27, 26, Ctrl::stall(1));

            // Hi 4 weights -> R24..27 -> R30..31
            a.shf_l_imm(24, qreg, 1, Ctrl::stall(1));
            a.shf_r_u32_imm(25, qreg, 3, Ctrl::stall(1));
            a.shf_r_u32_imm(26, qreg, 7, Ctrl::stall(1));
            a.shf_r_u32_imm(27, qreg, 11, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + (4 + k) * 2) as u32;
                let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
                if bit <= 21 {
                    a.shf_l_imm(32 + k as u8, qh_reg, 21 - bit, ctrl);
                } else {
                    a.shf_r_u32_imm(32 + k as u8, qh_reg, bit - 21, ctrl);
                }
            }
            a.lop3_imm(24, 24, 0x001E_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(25, 25, 0x001E_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(26, 26, 0x001E_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(27, 27, 0x001E_0000, 38, 0xEA, Ctrl::alu_stall());
            a.lop3_imm(24, 32, 0x0060_0000, 24, 0xEA, Ctrl::stall(1));
            a.lop3_imm(25, 33, 0x0060_0000, 25, 0xEA, Ctrl::stall(1));
            a.lop3_imm(26, 34, 0x0060_0000, 26, 0xEA, Ctrl::stall(1));
            a.lop3_imm(27, 35, 0x0060_0000, 27, 0xEA, Ctrl::alu_stall());
            a.ffma(24, 24, 23, 39, Ctrl::stall(1));
            a.ffma(25, 25, 23, 39, Ctrl::stall(1));
            a.ffma(26, 26, 23, 39, Ctrl::stall(1));
            a.ffma(27, 27, 23, 39, Ctrl::alu_stall());
            a.f2fp_bf16_pack(30, 25, 24, Ctrl::stall(1));
            a.f2fp_bf16_pack(31, 27, 26, Ctrl::alu_stall());

            a.stg(MemWidth::B128, 8, 28, desc_ur, (w as i32) * 16, Ctrl::stall(2).rd(1));
        }
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "dequant_q6g16_to_bf16_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

// =============================================================================
// Fused M = 16 Quantized -> BF16 -> HMMA.16816.F32.BF16 Tensor Core GEMMs
// =============================================================================
//
// Blackwell's native `HMMA.16816.F32.BF16` hardware shape is literally `M = 16, N = 8, K = 16`!
// Unpacking `Q4_G32` / `Q5_G32` / `Q6_G16` directly in registers into `B` fragments and executing
// Tensor Core MMAs against `4 KiB` XOR-swizzled SMEM `A_bf16[16, 128]` reads every weight ONCE
// from GDDR7 (64B coalesced sectors, ZERO intermediate BF16 weight VRAM traffic!) and runs at
// 4 CTAs/SM (`<= 64` regs, `4 KiB` SMEM) — unlocking near-M=1 latency for M=16 speculative verify!

/// Broadcast `src` across each 4-lane group `t = lane & 3` (`0..3`) into `(d0, d1, d2, d3)`.
/// Requires `P1 = (t & 1) != 0` and `P2 = (t & 2) != 0`. Uses barrier `5`.
#[allow(clippy::too_many_arguments)]
fn emit_bcast4_u32(
    a: &mut Sm120Asm,
    src: u8,
    d0: u8,
    d1: u8,
    d2: u8,
    d3: u8,
    tmp0: u8,
    tmp1: u8,
) {
    a.shfl_bfly(tmp0, src, 1, Ctrl::stall(2).wr(5));
    a.sel(d0, tmp0, src, 1, false, Ctrl::stall(1).wait_bar(5));
    a.sel(d1, src, tmp0, 1, false, Ctrl::alu_stall());
    a.shfl_bfly(tmp0, d0, 2, Ctrl::stall(1).wr(5));
    a.shfl_bfly(tmp1, d1, 2, Ctrl::stall(2).wr(5));
    a.sel(d2, d0, tmp0, 2, false, Ctrl::stall(1).wait_bar(5));
    a.sel(d3, d1, tmp1, 2, false, Ctrl::stall(1));
    a.sel(d0, tmp0, d0, 2, false, Ctrl::stall(1));
    a.sel(d1, tmp1, d1, 2, false, Ctrl::alu_stall());
}

/// Byte-repack + 4x4 sub-warp transpose of 4 quant groups' `qs` (`w0..w3`) across lanes `t = 0..3`.
/// Input: lane `t` holds `[w0, w1, w2, w3]` (`16 B`) of quant group `kg = t`.
/// Output: lane `t` holds `[g0_bytes, g1_bytes, g2_bytes, g3_bytes]` where each `u32` packs
/// `[byte_t(w0), byte_t(w1), byte_t(w2), byte_t(w3)]` = exact 8 nibbles needed for its 2 HMMAs!
/// Requires `P1 = (t & 1) != 0` and `P2 = (t & 2) != 0`. Uses barrier `5`.
#[allow(clippy::too_many_arguments)]
fn emit_qs_transpose4x4(
    a: &mut Sm120Asm,
    w0: u8,
    w1: u8,
    w2: u8,
    w3: u8,
    t0: u8,
    t1: u8,
    t2: u8,
    t3: u8,
) {
    // 1. Repack 4x4 bytes inside each thread into `[for_t0, for_t1, for_t2, for_t3]`
    a.prmt(t0, w0, 0x5140, w1, Ctrl::stall(1));
    a.prmt(t1, w2, 0x5140, w3, Ctrl::stall(1));
    a.prmt(t2, w0, 0x7362, w1, Ctrl::stall(1));
    a.prmt(t3, w2, 0x7362, w3, Ctrl::alu_stall());
    a.prmt(w0, t0, 0x5410, t1, Ctrl::stall(1));
    a.prmt(w1, t0, 0x7632, t1, Ctrl::stall(1));
    a.prmt(w2, t2, 0x5410, t3, Ctrl::stall(1));
    a.prmt(w3, t2, 0x7632, t3, Ctrl::alu_stall());

    // 2. Transpose 4x4 u32 matrix across `t = 0..3` (4 SHFL.BFLY + 12 SEL)
    a.sel(t0, w0, w1, 1, false, Ctrl::stall(1));
    a.sel(t1, w2, w3, 1, false, Ctrl::alu_stall());
    a.shfl_bfly(t2, t0, 1, Ctrl::stall(1).wr(5));
    a.shfl_bfly(t3, t1, 1, Ctrl::stall(2).wr(5));
    a.sel(w0, t2, w0, 1, false, Ctrl::stall(1).wait_bar(5));
    a.sel(w1, w1, t2, 1, false, Ctrl::stall(1));
    a.sel(w2, t3, w2, 1, false, Ctrl::stall(1));
    a.sel(w3, w3, t3, 1, false, Ctrl::alu_stall());

    a.sel(t0, w0, w2, 2, false, Ctrl::stall(1));
    a.sel(t1, w1, w3, 2, false, Ctrl::alu_stall());
    a.shfl_bfly(t2, t0, 2, Ctrl::stall(1).wr(5));
    a.shfl_bfly(t3, t1, 2, Ctrl::stall(2).wr(5));
    a.sel(w0, t2, w0, 2, false, Ctrl::stall(1).wait_bar(5));
    a.sel(w1, t3, w1, 2, false, Ctrl::stall(1));
    a.sel(w2, w2, t2, 2, false, Ctrl::stall(1));
    a.sel(w3, w3, t3, 2, false, Ctrl::alu_stall());
}

/// Shared epilogue for fused `M = 16` / `M = 32` HMMA kernels (`block_x = 128`, `32` rows/CTA):
/// drains HMMA pipeline and stores `C[cta_y*M + g + {0,8,(16,24)}, c_col..c_col+1]`.
fn emit_hmma_m_epilogue(a: &mut Sm120Asm, desc_ur: u8, py_cbuf_off: u32, n_cbuf_off: u32, m_tile: u8) {
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    a.ldc64(2, SM120_CBUF0_PARAM_BASE + py_cbuf_off, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + n_cbuf_off, Ctrl::stall(1).wr(1));
    a.s2r(17, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(18, SReg::CtaIdY, Ctrl::stall(2).wr(2));

    // c_col = cta_x * 32 + warp * 8 + t * 2 (R19)
    a.imad_imm(19, 17, 32, RZ, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(19, 14, 8, 19, Ctrl::alu_stall());
    a.imad_imm(19, 16, 2, 19, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 19, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // c_row = cta_y * m_tile + g (R20)
    a.imad_imm(20, 18, m_tile as u32, 15, Ctrl::alu_stall());
    // row_stride = N * 4 (R11), stride_8rows_64 = (N * 32) in R4:5
    a.shf_l_imm(11, 10, 2, Ctrl::alu_stall());
    a.imad_imm(4, 11, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(5, 11, 8, RZ, Ctrl::alu_stall());

    // p_c0 = p_y + c_row * row_stride + c_col * 4 (R6:7), p_c1 = p_c0 + 8*N*4 (R8:9)
    a.imad(6, 20, 11, RZ, Ctrl::stall(1));
    a.imad_hi(7, 20, 11, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 2, Ctrl::addr_stall());
    a.shf_l_imm(8, 19, 2, Ctrl::alu_stall());
    a.mov_imm(9, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 8, Ctrl::addr_stall());
    a.iadd64(8, 6, 4, Ctrl::addr_stall());

    if m_tile == 32 {
        a.stg(MemWidth::B64, 6, 24, desc_ur, 0, Ctrl::stall(2).rd(0));
        a.stg(MemWidth::B64, 8, 26, desc_ur, 0, Ctrl::stall(2).rd(0));
        a.iadd64(6, 8, 4, Ctrl::alu_stall().wait_bar(0));
        a.iadd64(8, 6, 4, Ctrl::addr_stall());
        a.stg(MemWidth::B64, 6, 76, desc_ur, 0, Ctrl::stall(2));
        a.stg(MemWidth::B64, 8, 78, desc_ur, 0, Ctrl::stall(5));
    } else {
        a.stg(MemWidth::B64, 6, 24, desc_ur, 0, Ctrl::stall(2));
        a.stg(MemWidth::B64, 8, 26, desc_ur, 0, Ctrl::stall(5));
    }

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
}

/// Shared prologue for double-buffered software-pipelined fused `M = 16` / `M = 32` HMMA kernels
/// (`block_x = 128` = 4 warps = `32` output rows/CTA, `smem = 2 * (M * 256) B` XOR-swizzled).
fn emit_hmma_m_prologue(
    a: &mut Sm120Asm,
    desc_ur: u8,
    aux_stride_shift: u32,
    is_q6: bool,
    bias_f32_bits: u32,
    m_tile: u8,
) {
    assert!(m_tile == 16 || m_tile == 32);
    a.emit_prologue(desc_ur);
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_qs
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dm / p_aux / p_qh
    if is_q6 {
        a.ldc64(8, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_sc
        a.ldc64(6, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_a_bf16
        a.ldc(10, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // N
        a.ldc(21, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // K
    } else {
        a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_a_bf16
        a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // N
        a.ldc(21, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    }
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(17, SReg::CtaIdY, Ctrl::stall(2).wr(2));

    for r in 24..28u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    if m_tile == 32 {
        for r in 76..80u8 {
            a.mov_imm(r, 0, Ctrl::stall(1));
        }
    }

    // warp=R14 (0..3), lane=R18 (0..31), g=R15 (0..7), t=R16 (0..3), P1=(t&1)!=0, P2=(t&2)!=0
    a.shf_r_u32_imm(14, 12, 5, Ctrl::stall(1).wait_bar(2));
    a.lop3_imm(18, 12, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_r_u32_imm(15, 18, 2, Ctrl::stall(1));
    a.lop3_imm(16, 18, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3_imm(19, 16, 1, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(20, 16, 2, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 1, 19, 0, Ctrl::stall(1));
    a.isetp_imm(CmpOp::Ne, false, 2, 20, 0, Ctrl::pred_stall());

    // row = cta_x * 32 + warp * 8 + g (R19); safe_row = min(row, N - 1) (R20)
    a.imad_imm(19, 13, 32, 15, Ctrl::alu_stall());
    a.imad_imm(19, 14, 8, 19, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 19, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(20, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(0), 20, 19, Ctrl::alu_stall());

    // Cooperative A_bf16[M, 128] load across 128 threads:
    //   r_ld = tid >> 4 (0..7, R22), c16 = tid & 15 (0..15, R23)
    //   p_a0 (R6:7), p_a1 (R56:57), [p_a2 (R80:81), p_a3 (R82:83) if m_tile == 32]
    a.shf_r_u32_imm(22, 12, 4, Ctrl::stall(1));
    a.lop3_imm(23, 12, 15, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(28, 17, m_tile as u32, 22, Ctrl::stall(1)); // a_row0 = cta_y * m_tile + r_ld
    a.shf_l_imm(29, 21, 1, Ctrl::alu_stall()); // K * 2 bytes/row
    a.imad(30, 28, 29, RZ, Ctrl::stall(1));
    a.imad_hi(31, 28, 29, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 30, Ctrl::addr_stall());
    a.shf_l_imm(30, 23, 4, Ctrl::alu_stall()); // c16 * 16
    a.mov_imm(31, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 30, Ctrl::addr_stall()); // R6:7 = p_a0
    a.imad_imm(30, 29, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(31, 29, 8, RZ, Ctrl::alu_stall());
    a.iadd64(56, 6, 30, Ctrl::addr_stall()); // R56:57 = p_a1 = p_a0 + 8 * K * 2
    if m_tile == 32 {
        a.iadd64(80, 56, 30, Ctrl::addr_stall()); // R80:81 = p_a2 = p_a1 + 8 * K * 2
        a.iadd64(82, 80, 30, Ctrl::addr_stall()); // R82:83 = p_a3 = p_a2 + 8 * K * 2
    }

    // smem_wr_off = r_ld * 256 + (c16 ^ r_ld) * 16 (R11)
    a.lop3(28, 23, 22, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(29, 22, 8, Ctrl::alu_stall());
    a.imad_imm(11, 28, 16, 29, Ctrl::alu_stall());

    // smem_a_base = g * 256 + g * 16 + t * 4 (R12; XOR by c16*16 gives 0-bank-conflict LDS addr!)
    a.shf_l_imm(28, 15, 8, Ctrl::stall(1));
    a.shf_l_imm(29, 15, 4, Ctrl::alu_stall());
    a.iadd(12, 28, 29, Ctrl::alu_stall());
    a.imad_imm(12, 16, 4, 12, Ctrl::alu_stall());

    // p_qs += safe_row * (K / 2) + t * 16
    a.shf_r_u32_imm(28, 21, 1, Ctrl::alu_stall());
    a.imad(30, 20, 28, RZ, Ctrl::stall(1));
    a.imad_hi(31, 20, 28, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 30, Ctrl::addr_stall());
    a.shf_l_imm(30, 16, 4, Ctrl::alu_stall());
    a.mov_imm(31, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 30, Ctrl::addr_stall());

    // ng = K >> 5 (R28)
    a.shf_r_u32_imm(28, 21, 5, Ctrl::alu_stall());
    a.shf_l_imm(29, 28, aux_stride_shift, Ctrl::alu_stall());
    a.imad(30, 20, 29, RZ, Ctrl::stall(1));
    a.imad_hi(31, 20, 29, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 30, Ctrl::addr_stall());
    a.shf_l_imm(30, 16, aux_stride_shift, Ctrl::alu_stall());
    a.mov_imm(31, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 30, Ctrl::addr_stall());

    if is_q6 {
        a.shf_l_imm(29, 28, 2, Ctrl::alu_stall());
        a.imad(30, 20, 29, RZ, Ctrl::stall(1));
        a.imad_hi(31, 20, 29, RZ, Ctrl::alu_stall());
        a.iadd64(8, 8, 30, Ctrl::addr_stall());
        a.shf_l_imm(30, 16, 2, Ctrl::alu_stall());
        a.mov_imm(31, 0, Ctrl::alu_stall());
        a.iadd64(8, 8, 30, Ctrl::addr_stall());
    }

    // k_iters = K >> 7 (R10), bias_const (R13), double-buffer bases R58=wr, R59=rd; wait UR_desc (bar 0)
    a.shf_r_u32_imm(10, 21, 7, Ctrl::stall(1));
    a.mov_imm(58, 0, Ctrl::stall(1));
    a.mov_imm(59, 0, Ctrl::stall(1));
    a.mov_imm(13, bias_f32_bits, Ctrl::alu_stall().wait_bar(0));
}

/// Fused `M = 16` or `M = 32` `Q4_G32_BF16 -> BF16 -> HMMA.16816.F32.BF16` Tensor Core GEMM
/// (reads weights ONCE from GDDR7 even for `M = 32` tokens simultaneously!).
///
/// Launch with `grid = ((N + 31) / 32, M_pad / m_tile, 1)`, `block = (128, 1, 1)`.
/// Params (40 bytes): `[p_qs: u64, p_dm: u64, p_a_bf16: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemm_m_q4g32_hmma_bf16_sm120(m_tile: u8) -> GeneratedKernelSm120 {
    assert!(m_tile == 16 || m_tile == 32);
    let buf_bytes: u32 = (m_tile as u32) * 256;
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    emit_hmma_m_prologue(&mut a, desc_ur, 2, false, 0x4180_0000, m_tile);

    let emit_prefetch = |a: &mut Sm120Asm| {
        a.ldg(MemWidth::B128, 60, 6, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B128, 64, 56, desc_ur, 0, Ctrl::stall(1).wr(1));
        if m_tile == 32 {
            a.ldg(MemWidth::B128, 84, 80, desc_ur, 0, Ctrl::stall(1).wr(1));
            a.ldg(MemWidth::B128, 88, 82, desc_ur, 0, Ctrl::stall(1).wr(1));
        }
        a.ldg(MemWidth::B128, 68, 2, desc_ur, 0, Ctrl::stall(1).wr(2));
        a.ldg(MemWidth::B32, 72, 4, desc_ur, 0, Ctrl::stall(2).wr(3));
    };
    let emit_drain_to_cur = |a: &mut Sm120Asm| {
        a.iadd(17, 11, 58, Ctrl::alu_stall());
        a.sts(MemWidth::B128, 17, 60, 0, Ctrl::stall(1).wait_bar(1).rd(0));
        if m_tile == 32 {
            a.sts(MemWidth::B128, 17, 64, 2048, Ctrl::stall(1).rd(0));
            a.sts(MemWidth::B128, 17, 84, 4096, Ctrl::stall(1).rd(0));
            a.sts(MemWidth::B128, 17, 88, 6144, Ctrl::stall(2).rd(0));
        } else {
            a.sts(MemWidth::B128, 17, 64, 2048, Ctrl::stall(2).rd(0));
        }
        a.mov_reg(32, 68, Ctrl::stall(1).wait_bar(2));
        a.mov_reg(33, 69, Ctrl::stall(1));
        a.mov_reg(34, 70, Ctrl::stall(1));
        a.mov_reg(35, 71, Ctrl::stall(1));
        a.mov_reg(21, 72, Ctrl::stall(1).wait_bar(3));
        a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
        a.iadd64_imm(4, 4, 16, Ctrl::stall(1));
        a.iadd64_imm(6, 6, 256, Ctrl::stall(1));
        if m_tile == 32 {
            a.iadd64_imm(56, 56, 256, Ctrl::stall(1));
            a.iadd64_imm(80, 80, 256, Ctrl::stall(1));
            a.iadd64_imm(82, 82, 256, Ctrl::addr_stall());
        } else {
            a.iadd64_imm(56, 56, 256, Ctrl::addr_stall());
        }
        a.bar_sync(Ctrl::stall(6));
        a.nop(Ctrl::stall(6));
    };
    let emit_compute_tile = |a: &mut Sm120Asm| {
        a.iadd(0, 12, 59, Ctrl::stall(1));
        emit_qs_transpose4x4(a, 32, 33, 34, 35, 36, 37, 38, 39);
        emit_bcast4_u32(a, 21, 42, 43, 44, 45, 46, 47);

        for kg in 0..4usize {
            let qreg = 32 + kg as u8;
            let dmreg = 42 + kg as u8;
            a.shf_l_imm(19, dmreg, 16, Ctrl::stall(1));
            a.lop3_imm(20, dmreg, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
            a.ffma(20, 19, 13, 20, Ctrl::alu_stall());
            a.lop3_imm(20, 20, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());

            for h in 0..2usize {
                let c_lo_off = ((kg * 4 + h * 2) * 16) as u32;
                let c_hi_off = c_lo_off + 16;
                if h == 0 {
                    a.shf_l_imm(36, qreg, 19, Ctrl::stall(1));
                    a.shf_l_imm(37, qreg, 15, Ctrl::stall(1));
                    a.shf_l_imm(38, qreg, 11, Ctrl::stall(1));
                    a.shf_l_imm(39, qreg, 7, Ctrl::stall(1));
                } else {
                    a.shf_l_imm(36, qreg, 3, Ctrl::stall(1));
                    a.shf_r_u32_imm(37, qreg, 1, Ctrl::stall(1));
                    a.shf_r_u32_imm(38, qreg, 5, Ctrl::stall(1));
                    a.shf_r_u32_imm(39, qreg, 9, Ctrl::stall(1));
                }
                a.lop3_imm(17, 0, c_lo_off, RZ, 0x3C, Ctrl::stall(1));
                a.lop3_imm(18, 0, c_hi_off, RZ, 0x3C, Ctrl::alu_stall());
                a.lds(MemWidth::B32, 28, 17, 0, Ctrl::stall(1));
                a.lds(MemWidth::B32, 29, 17, 2048, Ctrl::stall(1));
                a.lds(MemWidth::B32, 30, 18, 0, Ctrl::stall(1));
                if m_tile == 32 {
                    a.lds(MemWidth::B32, 31, 18, 2048, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 92, 17, 4096, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 93, 17, 6144, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 94, 18, 4096, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 95, 18, 6144, Ctrl::stall(2).wr(4));
                } else {
                    a.lds(MemWidth::B32, 31, 18, 2048, Ctrl::stall(2).wr(4));
                }

                a.lop3_imm(36, 36, 0x0078_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(37, 37, 0x0078_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(38, 38, 0x0078_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(39, 39, 0x0078_0000, 13, 0xEA, Ctrl::stall(3));
                a.ffma(36, 36, 19, 20, Ctrl::stall(1));
                a.ffma(37, 37, 19, 20, Ctrl::stall(1));
                a.ffma(38, 38, 19, 20, Ctrl::stall(1));
                a.ffma(39, 39, 19, 20, Ctrl::stall(5));
                a.f2fp_bf16_pack(40, 37, 36, Ctrl::stall(1));
                a.f2fp_bf16_pack(41, 39, 38, Ctrl::alu_stall());

                if m_tile == 32 {
                    a.hmma_16816_f32_bf16(24, 28, 40, 24, Ctrl::stall(1).wait_bar(4));
                    a.hmma_16816_f32_bf16(76, 92, 40, 76, Ctrl::stall(2));
                } else {
                    a.hmma_16816_f32_bf16(24, 28, 40, 24, Ctrl::stall(2).wait_bar(4));
                }
            }
        }
    };

    emit_prefetch(&mut a);
    emit_drain_to_cur(&mut a);
    a.mov_imm(58, buf_bytes, Ctrl::stall(1));
    a.iadd_imm(10, 10, -1, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_drain = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 10, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_drain, Ctrl::stall(5));

    a.bind_label(l_loop);
    emit_prefetch(&mut a);
    emit_compute_tile(&mut a);
    emit_drain_to_cur(&mut a);
    a.lop3_imm(58, 58, buf_bytes, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(59, 59, buf_bytes, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(10, 10, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 10, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    a.bind_label(l_drain);
    emit_compute_tile(&mut a);
    emit_hmma_m_epilogue(&mut a, desc_ur, 24, 32, m_tile);

    GeneratedKernelSm120 {
        name: format!("gemm_m{m_tile}_q4g32_hmma_bf16_sm120"),
        code: a.finish(),
        regs: if m_tile == 32 { 104 } else { 80 },
        barriers: 1,
        smem_bytes: buf_bytes * 2,
        block_x: 128,
    }
}

/// Convenience wrapper for `M = 16` fused Q4 HMMA GEMM.
pub fn emit_gemm_m16_q4g32_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_m_q4g32_hmma_bf16_sm120(16)
}

/// Fused `M = 16` or `M = 32` `Q5_G32_BF16 -> BF16 -> HMMA.16816.F32.BF16` Tensor Core GEMM!
pub fn emit_gemm_m_q5g32_hmma_bf16_sm120(m_tile: u8) -> GeneratedKernelSm120 {
    assert!(m_tile == 16 || m_tile == 32);
    let buf_bytes: u32 = (m_tile as u32) * 256;
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    emit_hmma_m_prologue(&mut a, desc_ur, 3, false, 0x4200_0000, m_tile);

    let emit_prefetch = |a: &mut Sm120Asm| {
        a.ldg(MemWidth::B128, 60, 6, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B128, 64, 56, desc_ur, 0, Ctrl::stall(1).wr(1));
        if m_tile == 32 {
            a.ldg(MemWidth::B128, 84, 80, desc_ur, 0, Ctrl::stall(1).wr(1));
            a.ldg(MemWidth::B128, 88, 82, desc_ur, 0, Ctrl::stall(1).wr(1));
        }
        a.ldg(MemWidth::B128, 68, 2, desc_ur, 0, Ctrl::stall(1).wr(2));
        a.ldg(MemWidth::B64, 72, 4, desc_ur, 0, Ctrl::stall(2).wr(3));
    };
    let emit_drain_to_cur = |a: &mut Sm120Asm| {
        a.iadd(17, 11, 58, Ctrl::alu_stall());
        a.sts(MemWidth::B128, 17, 60, 0, Ctrl::stall(1).wait_bar(1).rd(0));
        if m_tile == 32 {
            a.sts(MemWidth::B128, 17, 64, 2048, Ctrl::stall(1).rd(0));
            a.sts(MemWidth::B128, 17, 84, 4096, Ctrl::stall(1).rd(0));
            a.sts(MemWidth::B128, 17, 88, 6144, Ctrl::stall(2).rd(0));
        } else {
            a.sts(MemWidth::B128, 17, 64, 2048, Ctrl::stall(2).rd(0));
        }
        a.mov_reg(32, 68, Ctrl::stall(1).wait_bar(2));
        a.mov_reg(33, 69, Ctrl::stall(1));
        a.mov_reg(34, 70, Ctrl::stall(1));
        a.mov_reg(35, 71, Ctrl::stall(1));
        a.mov64_reg(22, 72, Ctrl::stall(1).wait_bar(3));
        a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
        a.iadd64_imm(4, 4, 32, Ctrl::stall(1));
        a.iadd64_imm(6, 6, 256, Ctrl::stall(1));
        if m_tile == 32 {
            a.iadd64_imm(56, 56, 256, Ctrl::stall(1));
            a.iadd64_imm(80, 80, 256, Ctrl::stall(1));
            a.iadd64_imm(82, 82, 256, Ctrl::addr_stall());
        } else {
            a.iadd64_imm(56, 56, 256, Ctrl::addr_stall());
        }
        a.bar_sync(Ctrl::stall(6));
        a.nop(Ctrl::stall(6));
    };
    let emit_compute_tile = |a: &mut Sm120Asm| {
        a.iadd(0, 12, 59, Ctrl::stall(1));
        emit_qs_transpose4x4(a, 32, 33, 34, 35, 36, 37, 38, 39);
        emit_bcast4_u32(a, 22, 42, 43, 44, 45, 54, 55);
        emit_bcast4_u32(a, 23, 46, 47, 48, 49, 54, 55);

        for kg in 0..4usize {
            let qreg = 32 + kg as u8;
            let dmreg = 42 + kg as u8;
            let qhreg = 46 + kg as u8;

            a.shf_r_u32_imm(54, qhreg, 2, Ctrl::alu_stall());
            a.sel(qhreg, 54, qhreg, 1, false, Ctrl::alu_stall());
            a.shf_r_u32_imm(54, qhreg, 4, Ctrl::alu_stall());
            a.sel(qhreg, 54, qhreg, 2, false, Ctrl::stall(1));

            a.shf_l_imm(19, dmreg, 16, Ctrl::stall(1));
            a.lop3_imm(20, dmreg, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
            a.ffma(20, 19, 13, 20, Ctrl::alu_stall());
            a.lop3_imm(20, 20, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());

            for h in 0..2usize {
                let c_lo_off = ((kg * 4 + h * 2) * 16) as u32;
                let c_hi_off = c_lo_off + 16;
                if h == 0 {
                    a.shf_l_imm(36, qreg, 18, Ctrl::stall(1));
                    a.shf_l_imm(37, qreg, 14, Ctrl::stall(1));
                    a.shf_l_imm(38, qreg, 10, Ctrl::stall(1));
                    a.shf_l_imm(39, qreg, 6, Ctrl::stall(1));
                    a.shf_l_imm(50, qhreg, 22, Ctrl::stall(1));
                    a.shf_l_imm(51, qhreg, 21, Ctrl::stall(1));
                    a.shf_l_imm(52, qhreg, 14, Ctrl::stall(1));
                    a.shf_l_imm(53, qhreg, 13, Ctrl::stall(1));
                } else {
                    a.shf_l_imm(36, qreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(37, qreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(38, qreg, 6, Ctrl::stall(1));
                    a.shf_r_u32_imm(39, qreg, 10, Ctrl::stall(1));
                    a.shf_l_imm(50, qhreg, 6, Ctrl::stall(1));
                    a.shf_l_imm(51, qhreg, 5, Ctrl::stall(1));
                    a.shf_r_u32_imm(52, qhreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(53, qhreg, 3, Ctrl::stall(1));
                }
                a.lop3_imm(17, 0, c_lo_off, RZ, 0x3C, Ctrl::stall(1));
                a.lop3_imm(18, 0, c_hi_off, RZ, 0x3C, Ctrl::alu_stall());
                a.lds(MemWidth::B32, 28, 17, 0, Ctrl::stall(1));
                a.lds(MemWidth::B32, 29, 17, 2048, Ctrl::stall(1));
                a.lds(MemWidth::B32, 30, 18, 0, Ctrl::stall(1));
                if m_tile == 32 {
                    a.lds(MemWidth::B32, 31, 18, 2048, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 92, 17, 4096, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 93, 17, 6144, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 94, 18, 4096, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 95, 18, 6144, Ctrl::stall(2).wr(4));
                } else {
                    a.lds(MemWidth::B32, 31, 18, 2048, Ctrl::stall(2).wr(4));
                }

                a.lop3_imm(36, 36, 0x003C_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(37, 37, 0x003C_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(38, 38, 0x003C_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(39, 39, 0x003C_0000, 13, 0xEA, Ctrl::stall(3));
                a.lop3_imm(36, 50, 0x0040_0000, 36, 0xEA, Ctrl::stall(1));
                a.lop3_imm(37, 51, 0x0040_0000, 37, 0xEA, Ctrl::stall(1));
                a.lop3_imm(38, 52, 0x0040_0000, 38, 0xEA, Ctrl::stall(1));
                a.lop3_imm(39, 53, 0x0040_0000, 39, 0xEA, Ctrl::stall(3));
                a.ffma(36, 36, 19, 20, Ctrl::stall(1));
                a.ffma(37, 37, 19, 20, Ctrl::stall(1));
                a.ffma(38, 38, 19, 20, Ctrl::stall(1));
                a.ffma(39, 39, 19, 20, Ctrl::stall(5));
                a.f2fp_bf16_pack(40, 37, 36, Ctrl::stall(1));
                a.f2fp_bf16_pack(41, 39, 38, Ctrl::alu_stall());

                if m_tile == 32 {
                    a.hmma_16816_f32_bf16(24, 28, 40, 24, Ctrl::stall(1).wait_bar(4));
                    a.hmma_16816_f32_bf16(76, 92, 40, 76, Ctrl::stall(2));
                } else {
                    a.hmma_16816_f32_bf16(24, 28, 40, 24, Ctrl::stall(2).wait_bar(4));
                }
            }
        }
    };

    emit_prefetch(&mut a);
    emit_drain_to_cur(&mut a);
    a.mov_imm(58, buf_bytes, Ctrl::stall(1));
    a.iadd_imm(10, 10, -1, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_drain = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 10, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_drain, Ctrl::stall(5));

    a.bind_label(l_loop);
    emit_prefetch(&mut a);
    emit_compute_tile(&mut a);
    emit_drain_to_cur(&mut a);
    a.lop3_imm(58, 58, buf_bytes, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(59, 59, buf_bytes, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(10, 10, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 10, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    a.bind_label(l_drain);
    emit_compute_tile(&mut a);
    emit_hmma_m_epilogue(&mut a, desc_ur, 24, 32, m_tile);

    GeneratedKernelSm120 {
        name: format!("gemm_m{m_tile}_q5g32_hmma_bf16_sm120"),
        code: a.finish(),
        regs: if m_tile == 32 { 104 } else { 80 },
        barriers: 1,
        smem_bytes: buf_bytes * 2,
        block_x: 128,
    }
}

/// Convenience wrapper for `M = 16` fused Q5 HMMA GEMM.
pub fn emit_gemm_m16_q5g32_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_m_q5g32_hmma_bf16_sm120(16)
}

/// Fused `M = 16` or `M = 32` `Q6_G16_BF16 -> BF16 -> HMMA.16816.F32.BF16` Tensor Core GEMM!
pub fn emit_gemm_m_q6g16_hmma_bf16_sm120(m_tile: u8) -> GeneratedKernelSm120 {
    assert!(m_tile == 16 || m_tile == 32);
    let buf_bytes: u32 = (m_tile as u32) * 256;
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    emit_hmma_m_prologue(&mut a, desc_ur, 3, true, 0x4280_0000, m_tile);

    let emit_prefetch = |a: &mut Sm120Asm| {
        a.ldg(MemWidth::B128, 60, 6, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B128, 64, 56, desc_ur, 0, Ctrl::stall(1).wr(1));
        if m_tile == 32 {
            a.ldg(MemWidth::B128, 84, 80, desc_ur, 0, Ctrl::stall(1).wr(1));
            a.ldg(MemWidth::B128, 88, 82, desc_ur, 0, Ctrl::stall(1).wr(1));
        }
        a.ldg(MemWidth::B128, 68, 2, desc_ur, 0, Ctrl::stall(1).wr(2));
        a.ldg(MemWidth::B64, 72, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
        a.ldg(MemWidth::B32, 74, 8, desc_ur, 0, Ctrl::stall(2).wr(3));
    };
    let emit_drain_to_cur = |a: &mut Sm120Asm| {
        a.iadd(17, 11, 58, Ctrl::alu_stall());
        a.sts(MemWidth::B128, 17, 60, 0, Ctrl::stall(1).wait_bar(1).rd(0));
        if m_tile == 32 {
            a.sts(MemWidth::B128, 17, 64, 2048, Ctrl::stall(1).rd(0));
            a.sts(MemWidth::B128, 17, 84, 4096, Ctrl::stall(1).rd(0));
            a.sts(MemWidth::B128, 17, 88, 6144, Ctrl::stall(2).rd(0));
        } else {
            a.sts(MemWidth::B128, 17, 64, 2048, Ctrl::stall(2).rd(0));
        }
        a.mov_reg(32, 68, Ctrl::stall(1).wait_bar(2));
        a.mov_reg(33, 69, Ctrl::stall(1));
        a.mov_reg(34, 70, Ctrl::stall(1));
        a.mov_reg(35, 71, Ctrl::stall(1));
        a.mov64_reg(22, 72, Ctrl::stall(1).wait_bar(3));
        a.mov_reg(21, 74, Ctrl::stall(1));
        a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
        a.iadd64_imm(4, 4, 32, Ctrl::stall(1));
        a.iadd64_imm(8, 8, 16, Ctrl::stall(1));
        a.iadd64_imm(6, 6, 256, Ctrl::stall(1));
        if m_tile == 32 {
            a.iadd64_imm(56, 56, 256, Ctrl::stall(1));
            a.iadd64_imm(80, 80, 256, Ctrl::stall(1));
            a.iadd64_imm(82, 82, 256, Ctrl::addr_stall());
        } else {
            a.iadd64_imm(56, 56, 256, Ctrl::addr_stall());
        }
        a.bar_sync(Ctrl::stall(6));
        a.nop(Ctrl::stall(6));
    };
    let emit_compute_tile = |a: &mut Sm120Asm| {
        a.iadd(0, 12, 59, Ctrl::stall(1));
        emit_qs_transpose4x4(a, 32, 33, 34, 35, 36, 37, 38, 39);
        emit_bcast4_u32(a, 21, 42, 43, 44, 45, 54, 55);

        for h in 0..2usize {
            let qh_src = if h == 0 { 22u8 } else { 23u8 };
            emit_bcast4_u32(a, qh_src, 46, 47, 48, 49, 54, 55);

            for kg in 0..4usize {
                let qreg = 32 + kg as u8;
                let screg = 42 + kg as u8;
                let qhreg = 46 + kg as u8;
                let c_lo_off = ((kg * 4 + h * 2) * 16) as u32;
                let c_hi_off = c_lo_off + 16;

                a.shf_r_u32_imm(54, qhreg, 4, Ctrl::alu_stall());
                a.sel(qhreg, 54, qhreg, 1, false, Ctrl::alu_stall());
                a.shf_r_u32_imm(54, qhreg, 8, Ctrl::alu_stall());
                a.sel(qhreg, 54, qhreg, 2, false, Ctrl::stall(1));

                if h == 0 {
                    a.shf_l_imm(19, screg, 16, Ctrl::alu_stall());
                } else {
                    a.lop3_imm(19, screg, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
                }
                a.fmul_imm(20, 19, -96.0, Ctrl::stall(1));

                if h == 0 {
                    a.shf_l_imm(36, qreg, 17, Ctrl::stall(1));
                    a.shf_l_imm(37, qreg, 13, Ctrl::stall(1));
                    a.shf_l_imm(38, qreg, 9, Ctrl::stall(1));
                    a.shf_l_imm(39, qreg, 5, Ctrl::stall(1));
                } else {
                    a.shf_l_imm(36, qreg, 1, Ctrl::stall(1));
                    a.shf_r_u32_imm(37, qreg, 3, Ctrl::stall(1));
                    a.shf_r_u32_imm(38, qreg, 7, Ctrl::stall(1));
                    a.shf_r_u32_imm(39, qreg, 11, Ctrl::stall(1));
                }
                a.shf_l_imm(50, qhreg, 21, Ctrl::stall(1));
                a.shf_l_imm(51, qhreg, 19, Ctrl::stall(1));
                a.shf_l_imm(52, qhreg, 5, Ctrl::stall(1));
                a.shf_l_imm(53, qhreg, 3, Ctrl::stall(1));

                a.lop3_imm(17, 0, c_lo_off, RZ, 0x3C, Ctrl::stall(1));
                a.lop3_imm(18, 0, c_hi_off, RZ, 0x3C, Ctrl::alu_stall());
                a.lds(MemWidth::B32, 28, 17, 0, Ctrl::stall(1));
                a.lds(MemWidth::B32, 29, 17, 2048, Ctrl::stall(1));
                a.lds(MemWidth::B32, 30, 18, 0, Ctrl::stall(1));
                if m_tile == 32 {
                    a.lds(MemWidth::B32, 31, 18, 2048, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 92, 17, 4096, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 93, 17, 6144, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 94, 18, 4096, Ctrl::stall(1));
                    a.lds(MemWidth::B32, 95, 18, 6144, Ctrl::stall(2).wr(4));
                } else {
                    a.lds(MemWidth::B32, 31, 18, 2048, Ctrl::stall(2).wr(4));
                }

                a.lop3_imm(36, 36, 0x001E_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(37, 37, 0x001E_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(38, 38, 0x001E_0000, 13, 0xEA, Ctrl::stall(1));
                a.lop3_imm(39, 39, 0x001E_0000, 13, 0xEA, Ctrl::stall(3));
                a.lop3_imm(36, 50, 0x0060_0000, 36, 0xEA, Ctrl::stall(1));
                a.lop3_imm(37, 51, 0x0060_0000, 37, 0xEA, Ctrl::stall(1));
                a.lop3_imm(38, 52, 0x0060_0000, 38, 0xEA, Ctrl::stall(1));
                a.lop3_imm(39, 53, 0x0060_0000, 39, 0xEA, Ctrl::stall(3));
                a.ffma(36, 36, 19, 20, Ctrl::stall(1));
                a.ffma(37, 37, 19, 20, Ctrl::stall(1));
                a.ffma(38, 38, 19, 20, Ctrl::stall(1));
                a.ffma(39, 39, 19, 20, Ctrl::stall(5));
                a.f2fp_bf16_pack(40, 37, 36, Ctrl::stall(1));
                a.f2fp_bf16_pack(41, 39, 38, Ctrl::alu_stall());

                if m_tile == 32 {
                    a.hmma_16816_f32_bf16(24, 28, 40, 24, Ctrl::stall(1).wait_bar(4));
                    a.hmma_16816_f32_bf16(76, 92, 40, 76, Ctrl::stall(2));
                } else {
                    a.hmma_16816_f32_bf16(24, 28, 40, 24, Ctrl::stall(2).wait_bar(4));
                }
            }
        }
    };

    emit_prefetch(&mut a);
    emit_drain_to_cur(&mut a);
    a.mov_imm(58, buf_bytes, Ctrl::stall(1));
    a.iadd_imm(10, 10, -1, Ctrl::alu_stall());

    let l_loop = a.new_label();
    let l_drain = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 10, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_drain, Ctrl::stall(5));

    a.bind_label(l_loop);
    emit_prefetch(&mut a);
    emit_compute_tile(&mut a);
    emit_drain_to_cur(&mut a);
    a.lop3_imm(58, 58, buf_bytes, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(59, 59, buf_bytes, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(10, 10, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 10, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    a.bind_label(l_drain);
    emit_compute_tile(&mut a);
    emit_hmma_m_epilogue(&mut a, desc_ur, 32, 40, m_tile);

    GeneratedKernelSm120 {
        name: format!("gemm_m{m_tile}_q6g16_hmma_bf16_sm120"),
        code: a.finish(),
        regs: if m_tile == 32 { 104 } else { 80 },
        barriers: 1,
        smem_bytes: buf_bytes * 2,
        block_x: 128,
    }
}

/// Convenience wrapper for `M = 16` fused Q6 HMMA GEMM.
pub fn emit_gemm_m16_q6g16_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_m_q6g16_hmma_bf16_sm120(16)
}

// =============================================================================
// Fast Multi-Token DeltaNet Prep + Slim Recurrence (4-5x faster prefill!)
// =============================================================================

/// Pre-normalizes `Q` (`* 1/sqrt(128)`) and `K` in-place inside `p_qkv_conv[T, 8192]` and
/// pre-computes `decay[T, 32]` and `beta_sig[T, 32]` into `p_gate_out[T, 64]` ONCE per `(head, token)`,
/// eliminating 128x redundant `MUFU` / L2-norm recomputation across the 128 state rows per head!
///
/// Launch with `grid = (32, T, 1)`, `block = (32, 1, 1)` (`1` warp per `(h, t)`).
/// Params (44 bytes): `[p_qkv_conv: u64, p_ab_in: u64, p_dt_bias: u64, p_ssm_a: u64, p_gate_out: u64, eps_sq: f32]`.
pub fn emit_deltanet_prep_multi_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qkv, R4:5=p_ab_in, R6:7=p_dt_bias, R8:9=p_ssm_a, R10:11=p_gate_out, R12=eps_sq
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.s2r(13, SReg::LaneId, Ctrl::stall(1).wr(2)); // lane (0..31)
    a.s2r(14, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h (0..31)
    a.s2r(15, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t (0..T-1)

    // 1. All 32 heads: compute decay = exp(softplus(alpha + dt) * a) & beta_sig = sigmoid(beta)
    //    Executed uniformly across all 32 lanes (broadcast L1 hit, 0 warp divergence!) with lane-0 predicated STG!
    a.isetp_imm(CmpOp::Eq, false, 1, 13, 0, Ctrl::stall(1).wait_bar(2)); // P1 = (lane == 0)

    // ab_off = t * 256 + h * 4 (R16), h_off = h * 4 (R18)
    a.shf_l_imm(18, 14, 2, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.imad_imm(16, 15, 256, 18, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::stall(1).wait_bar(1));
    a.iadd64(10, 10, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 18, Ctrl::stall(1));
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 20, 4, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // alpha
    a.ldg(MemWidth::B32, 21, 4, desc_ur, 128, Ctrl::stall(1).wr(3)); // beta
    a.ldg(MemWidth::B32, 22, 6, desc_ur, 0, Ctrl::stall(1).wr(3)); // dt_bias
    a.ldg(MemWidth::B32, 23, 8, desc_ur, 0, Ctrl::stall(2).wr(3)); // ssm_a

    // beta_sig -> R24
    a.fmul_imm(24, 21, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Ex2, 24, 24, Ctrl::stall(4).wr(4));
    a.fadd_imm(24, 24, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Rcp, 24, 24, Ctrl::stall(4).wr(4));

    // decay -> R25
    a.fadd(25, 20, 22, false, Ctrl::alu_stall());
    a.mov_imm(26, 20.0f32.to_bits(), Ctrl::alu_stall());
    a.fmnmx(27, 25, 26, false, Ctrl::alu_stall());
    a.fmul_imm(27, 27, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 27, 27, Ctrl::stall(4).wr(5));
    a.fadd_imm(27, 27, 1.0, Ctrl::alu_stall().wait_bar(5));
    a.mufu(MufuOp::Lg2, 27, 27, Ctrl::stall(4).wr(5));
    a.fmul_imm(27, 27, std::f32::consts::LN_2, Ctrl::alu_stall().wait_bar(5));
    a.fsetp_imm(CmpOp::Gt, 0, 25, 20.0, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 27, 25, Ctrl::alu_stall());
    a.fmul(27, 27, 23, Ctrl::alu_stall());
    a.fmul_imm(27, 27, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 25, 27, Ctrl::stall(4).wr(5));

    a.stg_p(Pred::P(1), MemWidth::B32, 10, 24, desc_ur, 128, Ctrl::stall(1).wait_bar(4));
    a.stg_p(Pred::P(1), MemWidth::B32, 10, 25, desc_ur, 0, Ctrl::stall(2).wait_bar(5));

    // 2. Heads h < 16 only (warp-uniform CTA branch!): L2-normalize Q (* 1/sqrt(128)) and K in-place!
    a.isetp_imm(CmpOp::Ge, false, 0, 14, 16, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // q_off = t * 32768 + h * 512 + lane * 16 (R16:17)
    a.shf_l_imm(16, 14, 9, Ctrl::alu_stall()); // h * 512
    a.imad_imm(16, 13, 16, 16, Ctrl::alu_stall());
    a.imad_imm(18, 15, 32768, 16, Ctrl::stall(1));
    a.imad_hi_imm(19, 15, 32768, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wr(3)); // Q[0..4]
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 8192, Ctrl::stall(2).wr(4)); // K[0..4]

    // Q L2-norm * (1 / sqrt(128))
    a.fmul(28, 20, 20, Ctrl::stall(1).wait_bar(3));
    a.fmul(29, 21, 21, Ctrl::stall(5));
    a.ffma(28, 22, 22, 28, Ctrl::stall(1));
    a.ffma(29, 23, 23, 29, Ctrl::alu_stall());
    a.fadd(28, 28, 29, false, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 28, 29);
    a.fmnmx(28, 28, 12, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 28, 28, Ctrl::stall(4).wr(3));
    a.fmul_imm(28, 28, 1.0f32 / 128.0f32.sqrt(), Ctrl::alu_stall().wait_bar(3));
    for r in 20..24u8 {
        a.fmul(r, r, 28, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());
    a.stg(MemWidth::B128, 2, 20, desc_ur, 0, Ctrl::stall(1));

    // K L2-norm
    a.fmul(28, 24, 24, Ctrl::stall(1).wait_bar(4));
    a.fmul(29, 25, 25, Ctrl::stall(5));
    a.ffma(28, 26, 26, 28, Ctrl::stall(1));
    a.ffma(29, 27, 27, 29, Ctrl::alu_stall());
    a.fadd(28, 28, 29, false, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 28, 29);
    a.fmnmx(28, 28, 12, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 28, 28, Ctrl::stall(4).wr(4));
    a.nop(Ctrl::stall(1).wait_bar(4));
    for r in 24..28u8 {
        a.fmul(r, r, 28, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());
    a.stg(MemWidth::B128, 2, 24, desc_ur, 8192, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "deltanet_prep_multi_f32_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Slim register-resident 4-row-per-warp multi-token Gated DeltaNet (`H_v = 32, H_k = 16, S = 128`)
/// consuming pre-normalized `(Q, K)` and pre-computed `(decay, beta_sig)` from `deltanet_prep_multi_f32_sm120`.
///
/// Launch with `grid = (512, 1, 1)`, `block = (64, 1, 1)` (1,024 warps = 6.1 CTAs/SM across 84 SMs ->
/// balanced single-wave occupancy, 4x fewer Q/K/gate loads, `LDG.128`/`STG.128` for V/out, 4-way lockstep SHFL!).
/// Params (44 bytes): `[p_qkv_norm: u64, p_gate: u64, p_state_in: u64, p_state_out: u64, p_out: u64, n_tokens: u32]`.
pub fn emit_deltanet_slim_multi_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_q, R4:5=p_gate, R6:7=p_v, R8:9=p_state_out, R10:11=p_out, R12=n_tokens, R13=t
    // R14:15=p_state_in (prologue), R16..31=M0..M3 (4 rows x 4 floats/lane)
    // Slot A (bar 3): Q=R32..35, K=R36..39, V=R40..43, dec=R44, beta=R45
    // Slot B (bar 4): Q=R48..51, K=R52..55, V=R56..59, dec=R46, beta=R47
    // Scratch: R60..63 (s0..3 / out0..3), R64..67 (t0..3 / shfl tmp)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_qkv
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_gate
    a.ldc64(14, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_state_in
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_state_out
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_out
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // n_tokens
    a.s2r(60, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(61, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R62 (0..1), lane=R63 (0..31), row0=(cta*2 + warp)*4 (R64, always %4==0 -> same head!), h=R65, kh=R66
    a.shf_r_u32_imm(62, 60, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(63, 60, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(64, 61, 2, 62, Ctrl::alu_stall());
    a.shf_l_imm(64, 64, 2, Ctrl::alu_stall()); // row0 = wg * 4 (0..4092)
    a.shf_r_u32_imm(65, 64, 7, Ctrl::alu_stall()); // h (0..31)
    a.lop3_imm(66, 65, 15, RZ, 0xC0, Ctrl::alu_stall()); // kh (0..15)

    // Load initial states M0..M3 -> R16..31 (4 x LDG.128 at +0, +512, +1024, +1536)
    a.shf_l_imm(32, 64, 9, Ctrl::alu_stall()); // row0 * 512
    a.imad_imm(32, 63, 16, 32, Ctrl::alu_stall()); // + lane * 16
    a.mov_imm(33, 0, Ctrl::alu_stall());
    a.iadd64(14, 14, 32, Ctrl::stall(1).wait_bar(1));
    a.iadd64(8, 8, 32, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 16, 14, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(2));
    a.ldg(MemWidth::B128, 20, 14, desc_ur, 512, Ctrl::stall(1).wr(2));
    a.ldg(MemWidth::B128, 24, 14, desc_ur, 1024, Ctrl::stall(1).wr(2));
    a.ldg(MemWidth::B128, 28, 14, desc_ur, 1536, Ctrl::stall(2).wr(2));

    // Per-warp pointers at t = 0:
    //   R4:5  = &decay[0, h] (beta_sig at +128B)
    //   R6:7  = &V[0, row0] = p_qkv + 4096*4 + row0*4 (16B aligned -> LDG.128 loads v0..v3!)
    //   R10:11 = &out[0, row0] = p_out + row0*4 (16B aligned -> STG.128 writes o0..o3!)
    //   R2:3  = &Q[0, kh, lane*4] (K at +8192B)
    a.shf_l_imm(32, 65, 2, Ctrl::alu_stall());
    a.iadd64(4, 4, 32, Ctrl::stall(1));
    a.shf_l_imm(32, 64, 2, Ctrl::alu_stall());
    a.iadd64(10, 10, 32, Ctrl::stall(1));
    a.iadd64(6, 2, 32, Ctrl::alu_stall());
    a.iadd64_imm(6, 6, 4096 * 4, Ctrl::stall(1));
    a.shf_l_imm(32, 66, 9, Ctrl::alu_stall());
    a.imad_imm(32, 63, 16, 32, Ctrl::alu_stall());
    a.iadd64(2, 2, 32, Ctrl::addr_stall());

    a.isetp_imm(CmpOp::Eq, false, 1, 63, 0, Ctrl::stall(1)); // P1 = (lane == 0)
    a.mov_imm(13, 0, Ctrl::alu_stall().wait_bar(2)); // t = 0, M0..M3 ready!

    let l_done = a.new_label();
    a.isetp(CmpOp::Ge, false, 0, 13, 12, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Prologue: prefetch t = 0 into Slot A (Q=R32..35, K=R36..39, V=R40..43, dec=R44, beta=R45, bar 3)
    a.ldg(MemWidth::B32, 44, 4, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0));
    a.ldg(MemWidth::B32, 45, 4, desc_ur, 128, Ctrl::stall(1).wr(3).rd(0));
    a.ldg(MemWidth::B128, 40, 6, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0));
    a.ldg(MemWidth::B128, 36, 2, desc_ur, 8192, Ctrl::stall(1).wr(3).rd(0));
    a.ldg(MemWidth::B128, 32, 2, desc_ur, 0, Ctrl::stall(2).wr(3).rd(0));
    a.iadd_imm(13, 13, 1, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(2, 2, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64 * 4, Ctrl::addr_stall());

    // Helper: lockstep 4-row warp sum reduction of R60..63 using R64..67 (zero alu_stall waste!)
    let emit_quad_warp_sum = |a: &mut Sm120Asm| {
        for &delta in &[16u8, 8, 4, 2, 1] {
            a.shfl_bfly(64, 60, delta, Ctrl::stall(1).wr(5));
            a.shfl_bfly(65, 61, delta, Ctrl::stall(1).wr(5));
            a.shfl_bfly(66, 62, delta, Ctrl::stall(1).wr(5));
            a.shfl_bfly(67, 63, delta, Ctrl::stall(2).wr(5));
            a.fadd(60, 60, 64, false, Ctrl::stall(1).wait_bar(5));
            a.fadd(61, 61, 65, false, Ctrl::stall(1));
            a.fadd(62, 62, 66, false, Ctrl::stall(1));
            a.fadd(63, 63, 67, false, Ctrl::stall(3));
        }
    };

    // Helper: 1 quad-row DeltaNet step consuming slot (q0, k0, v0, dec, beta) waiting on `cur_bar`
    let emit_dn_step4 = |a: &mut Sm120Asm, q0: u8, k0: u8, v0: u8, dr: u8, br: u8, cur_bar: u8| {
        // 1. Decay ALL 4 state rows M0..M3 (R16..31) in 16 back-to-back independent FMULs!
        for i in 0..16u8 {
            let c = if i == 0 { Ctrl::stall(1).wait_bar(cur_bar) } else { Ctrl::stall(1) };
            a.fmul(16 + i, 16 + i, dr, c);
        }

        // 2. sk0..3 = warp_sum(M0..3 * K) (8-way interleaved FMUL/FFMA -> ZERO RAW stalls!)
        for row in 0..4u8 {
            a.fmul(60 + row, 16 + row * 4, k0, Ctrl::stall(1));
        }
        for row in 0..4u8 {
            a.fmul(64 + row, 17 + row * 4, k0 + 1, Ctrl::stall(1));
        }
        for row in 0..4u8 {
            a.ffma(60 + row, 18 + row * 4, k0 + 2, 60 + row, Ctrl::stall(1));
        }
        for row in 0..4u8 {
            a.ffma(64 + row, 19 + row * 4, k0 + 3, 64 + row, Ctrl::stall(if row == 3 { 2 } else { 1 }));
        }
        for row in 0..4u8 {
            a.fadd(60 + row, 60 + row, 64 + row, false, Ctrl::stall(if row == 3 { 3 } else { 1 }));
        }
        emit_quad_warp_sum(a);

        // 3. d0..3 = (v0..3 - sk0..3) * beta
        for row in 0..4u8 {
            a.fadd(60 + row, 60 + row, v0 + row, true, Ctrl::stall(if row == 3 { 3 } else { 1 }));
        }
        for row in 0..4u8 {
            a.fmul(60 + row, 60 + row, br, Ctrl::stall(if row == 3 { 3 } else { 1 }));
        }

        // 4. M0..M3 += K * d0..3 (16 back-to-back independent FFMAs!)
        for row in 0..4u8 {
            for j in 0..4u8 {
                a.ffma(16 + row * 4 + j, k0 + j, 60 + row, 16 + row * 4 + j, Ctrl::stall(1));
            }
        }

        // 5. o0..3 = warp_sum(M0..3 * Q)
        for row in 0..4u8 {
            a.fmul(60 + row, 16 + row * 4, q0, Ctrl::stall(1));
        }
        for row in 0..4u8 {
            a.fmul(64 + row, 17 + row * 4, q0 + 1, Ctrl::stall(1));
        }
        for row in 0..4u8 {
            a.ffma(60 + row, 18 + row * 4, q0 + 2, 60 + row, Ctrl::stall(1));
        }
        for row in 0..4u8 {
            a.ffma(64 + row, 19 + row * 4, q0 + 3, 64 + row, Ctrl::stall(if row == 3 { 2 } else { 1 }));
        }
        for row in 0..4u8 {
            a.fadd(60 + row, 60 + row, 64 + row, false, Ctrl::stall(if row == 3 { 3 } else { 1 }));
        }
        emit_quad_warp_sum(a);

        // Lane 0 stores ALL 4 outputs out[t, row0..row0+4] via ONE coalesced STG.128 (R60..63)!
        a.stg_p(Pred::P(1), MemWidth::B128, 10, 60, desc_ur, 0, Ctrl::stall(2).rd(1));
        a.iadd64_imm(10, 10, 4096 * 4, Ctrl::addr_stall().wait_bar(1));
    };

    let l_loop = a.new_label();
    a.bind_label(l_loop);

    // Stage 0: prefetch next token into Slot B (Q=R48..51, K=R52..55, V=R56..59, dec=R46, beta=R47, bar 4)
    a.isetp(CmpOp::Lt, false, 0, 13, 12, Ctrl::pred_stall());
    a.ldg_p(Pred::P(0), MemWidth::B32, 46, 4, desc_ur, 0, Ctrl::stall(1).wr(4).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B32, 47, 4, desc_ur, 128, Ctrl::stall(1).wr(4).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B128, 56, 6, desc_ur, 0, Ctrl::stall(1).wr(4).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B128, 52, 2, desc_ur, 8192, Ctrl::stall(1).wr(4).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B128, 48, 2, desc_ur, 0, Ctrl::stall(2).wr(4).rd(0));
    a.iadd_imm(13, 13, 1, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(2, 2, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64 * 4, Ctrl::addr_stall());
    emit_dn_step4(&mut a, 32, 36, 40, 44, 45, 3);
    a.bra_p(Pred::NotP(0), l_done, Ctrl::stall(5));

    // Stage 1: prefetch next token into Slot A (Q=R32..35, K=R36..39, V=R40..43, dec=R44, beta=R45, bar 3)
    a.isetp(CmpOp::Lt, false, 0, 13, 12, Ctrl::pred_stall());
    a.ldg_p(Pred::P(0), MemWidth::B32, 44, 4, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B32, 45, 4, desc_ur, 128, Ctrl::stall(1).wr(3).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B128, 40, 6, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B128, 36, 2, desc_ur, 8192, Ctrl::stall(1).wr(3).rd(0));
    a.ldg_p(Pred::P(0), MemWidth::B128, 32, 2, desc_ur, 0, Ctrl::stall(2).wr(3).rd(0));
    a.iadd_imm(13, 13, 1, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(2, 2, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 8192 * 4, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64 * 4, Ctrl::addr_stall());
    emit_dn_step4(&mut a, 48, 52, 56, 46, 47, 4);
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    a.stg(MemWidth::B128, 8, 16, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B128, 8, 20, desc_ur, 512, Ctrl::stall(2));
    a.stg(MemWidth::B128, 8, 24, desc_ur, 1024, Ctrl::stall(2));
    a.stg(MemWidth::B128, 8, 28, desc_ur, 1536, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "deltanet_slim_multi_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 80,
        barriers: 0,
        smem_bytes: 0,
        block_x: 64,
    }
}

// =============================================================================
// Fused 128x128x64 Quantized (Q4/Q5/Q6) -> BF16 -> HMMA.16816.F32.BF16 Prefill!
// =============================================================================
//
// Eliminates the 15.5 GB intermediate BF16 weight VRAM write + re-read (~40 ms on Qwen3.5-9B!)
// by unpacking 128x64 quantized weights directly in registers into 32 KiB XOR-swizzled SMEM
// (`2 CTAs/SM`, `128` regs, `100%` 32B GDDR7 sector coalescing) while driving 64 HMMA.16816.BF16
// Tensor Core instructions per outer K=64 tile!

#[derive(Clone, Copy, PartialEq, Eq)]
enum Quant128Kind {
    Q4G32,
    Q5G32,
    Q6G16,
}

fn emit_gemm_128x128_quant_hmma_bf16_sm120(qkind: Quant128Kind) -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    let is_q6 = qkind == Quant128Kind::Q6G16;
    let aux_shift: u32 = if qkind == Quant128Kind::Q4G32 { 2 } else { 3 };
    let bias_bits: u32 = match qkind {
        Quant128Kind::Q4G32 => 0x4180_0000, // 16.0f
        Quant128Kind::Q5G32 => 0x4200_0000, // 32.0f
        Quant128Kind::Q6G16 => 0x4280_0000, // 64.0f
    };

    // True double-buffered 128x128x32 (`32 KiB` SMEM = 2 x 16 KiB, `128` regs = 2 CTAs/SM, ONLY 1 BAR.SYNC/tile!):
    //   R2:3=p_a0, R4:5=p_qs, R6:7=p_aux, R8=bias, R9=k_iters, R10=smem_wr_base, R11=smem_rd_base,
    //   R12=smem_wr_a0, R13=smem_wr_b0, R14:15=p_a1, R16=smem_rd_a_base, R17=smem_rd_b_base,
    //   R18..21=col_swz, R23=warp_m, R24=warp_n, R25=g, R26=t, R28..91=64 accs,
    //   R92..99=B frags / unpack scratch, R100..107=A frags / unpack out+scales,
    //   R108..115=pf_a0..a1, R116..117=pf_qs, R118..119=pf_aux, R120..121=p_sc (Q6 only).

    // 1. Load params & zero all 64 accumulators (R28..R91)
    a.ldc64(4, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_qs
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dm / p_aux / p_qh
    if is_q6 {
        a.ldc64(120, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_sc
        a.ldc64(2, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_a_bf16
        a.ldc(9, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // K
    } else {
        a.ldc64(2, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_a_bf16
        a.ldc(9, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    }
    a.s2r(22, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // cta_n

    for r in 28..92u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }

    // 2. Cooperative A_bf16[128, 32] load pointers (`r_ld = tid >> 2` in 0..63, `c16 = tid & 3` in 0..3)
    a.shf_r_u32_imm(12, 22, 2, Ctrl::stall(1).wait_bar(2)); // r_ld
    a.lop3_imm(13, 22, 3, RZ, 0xC0, Ctrl::alu_stall()); // c16
    a.shf_l_imm(8, 9, 1, Ctrl::alu_stall().wait_bar(1)); // k_bytes = K * 2

    a.imad_imm(14, 0, 128, 12, Ctrl::alu_stall()); // row_a
    a.imad(92, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi(93, 14, 8, RZ, Ctrl::alu_stall());
    a.iadd64(2, 92, 2, Ctrl::addr_stall());
    a.shf_l_imm(92, 13, 4, Ctrl::alu_stall()); // c16 * 16
    a.mov_imm(93, 0, Ctrl::alu_stall());
    a.iadd64(2, 92, 2, Ctrl::addr_stall()); // R2:3 = p_a0
    a.imad_imm(92, 8, 64, RZ, Ctrl::stall(1));
    a.imad_hi_imm(93, 8, 64, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 92, Ctrl::addr_stall()); // R14:15 = p_a1 = p_a0 + 64 * K * 2

    // smem_wr_a0 = r_ld * 64 + (c16 ^ ((r_ld >> 1) & 3)) * 16 (R12, in 0..4095; a1 = +4096)
    a.shf_r_u32_imm(0, 12, 1, Ctrl::alu_stall());
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3(0, 13, 0, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(12, 12, 6, Ctrl::alu_stall());
    a.imad_imm(12, 0, 16, 12, Ctrl::alu_stall());

    // 3. Cooperative quantized B[128, 32] load pointers (`b_row = tid >> 1` in 0..127, `b_half = tid & 1`)
    a.shf_r_u32_imm(94, 22, 1, Ctrl::stall(1)); // b_row (0..127)
    a.lop3_imm(95, 22, 1, RZ, 0xC0, Ctrl::alu_stall()); // b_half (0..1)
    a.isetp_imm(CmpOp::Ne, false, 1, 95, 0, Ctrl::stall(1)); // P1 = (b_half != 0)
    a.imad_imm(96, 27, 128, 94, Ctrl::alu_stall()); // global_b_row = cta_n * 128 + b_row

    // p_qs += global_b_row * (K / 2) + b_half * 8
    a.shf_r_u32_imm(97, 9, 1, Ctrl::alu_stall()); // K / 2
    a.imad(92, 96, 97, RZ, Ctrl::stall(1));
    a.imad_hi(93, 96, 97, RZ, Ctrl::alu_stall());
    a.iadd64(4, 92, 4, Ctrl::addr_stall());
    a.shf_l_imm(92, 95, 3, Ctrl::alu_stall()); // b_half * 8
    a.mov_imm(93, 0, Ctrl::alu_stall());
    a.iadd64(4, 92, 4, Ctrl::addr_stall()); // R4:5 = p_qs

    // ng = K >> 5 (R97)
    a.shf_r_u32_imm(97, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(98, 97, aux_shift, Ctrl::alu_stall());
    a.imad(92, 96, 98, RZ, Ctrl::stall(1));
    a.imad_hi(93, 96, 98, RZ, Ctrl::alu_stall());
    a.iadd64(6, 92, 6, Ctrl::addr_stall());
    if is_q6 {
        a.shf_l_imm(92, 95, 2, Ctrl::alu_stall()); // b_half * 4
        a.mov_imm(93, 0, Ctrl::alu_stall());
        a.iadd64(6, 92, 6, Ctrl::addr_stall()); // R6:7 = p_qh32
        a.shf_l_imm(98, 97, 2, Ctrl::alu_stall());
        a.imad(92, 96, 98, RZ, Ctrl::stall(1));
        a.imad_hi(93, 96, 98, RZ, Ctrl::alu_stall());
        a.iadd64(120, 92, 120, Ctrl::addr_stall()); // R120:121 = p_sc
    }

    // smem_wr_b0 = 8192 + b_row * 64 + (((b_row >> 1) & 3) ^ (b_half * 2)) * 16 (R13, in 8192..16383)
    a.shf_r_u32_imm(98, 94, 1, Ctrl::alu_stall());
    a.lop3_imm(98, 98, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(99, 95, 1, Ctrl::alu_stall());
    a.lop3(98, 98, 99, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(13, 94, 6, Ctrl::alu_stall());
    a.imad_imm(13, 98, 16, 13, Ctrl::alu_stall());
    a.iadd_imm(13, 13, 8192, Ctrl::alu_stall());

    // 4. Warp & lane coordinates for 2x4 warp grid (`block_x = 256`, 64x32 output per warp!)
    a.shf_r_u32_imm(0, 22, 5, Ctrl::alu_stall());
    a.shf_r_u32_imm(23, 0, 2, Ctrl::stall(1)); // warp_m (0..1)
    a.lop3_imm(24, 0, 3, RZ, 0xC0, Ctrl::stall(1)); // warp_n (0..3)
    a.lop3_imm(27, 22, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane (0..31)
    a.shf_r_u32_imm(25, 27, 2, Ctrl::stall(1)); // g (0..7)
    a.lop3_imm(26, 27, 3, RZ, 0xC0, Ctrl::alu_stall()); // t (0..3)

    // R16 = warp_m * 4096 + g * 64 (A_buf[0]), R17 = 8192 + warp_n * 2048 + g * 64 (B_buf[0])
    a.shf_l_imm(0, 25, 6, Ctrl::alu_stall());
    a.imad_imm(16, 23, 4096, 0, Ctrl::stall(1));
    a.imad_imm(17, 24, 2048, 0, Ctrl::alu_stall());
    a.iadd_imm(17, 17, 8192, Ctrl::alu_stall());

    a.shf_r_u32_imm(0, 25, 1, Ctrl::alu_stall());
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(27, 26, 2, Ctrl::alu_stall());
    a.shf_l_imm(18, 0, 4, Ctrl::alu_stall());
    a.iadd(18, 18, 27, Ctrl::stall(1));
    a.lop3_imm(19, 0, 1, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(19, 19, 4, Ctrl::alu_stall());
    a.iadd(19, 19, 27, Ctrl::stall(1));
    a.lop3_imm(20, 0, 2, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(20, 20, 4, Ctrl::alu_stall());
    a.iadd(20, 20, 27, Ctrl::stall(1));
    a.lop3_imm(21, 0, 3, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 4, Ctrl::alu_stall());
    a.iadd(21, 21, 27, Ctrl::alu_stall());

    // k_iters = K >> 5 (R9), R10 = smem_wr_base = 0, R11 = smem_rd_base = 0, R8 = bias_const
    a.shf_r_u32_imm(9, 9, 5, Ctrl::stall(1));
    a.mov_imm(10, 0, Ctrl::stall(1));
    a.mov_imm(11, 0, Ctrl::stall(1));
    a.mov_imm(8, bias_bits, Ctrl::alu_stall().wait_bar(0));

    let emit_prefetch = |a: &mut Sm120Asm| {
        a.ldg(MemWidth::B128, 108, 2, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B128, 112, 14, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B64, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2));
        match qkind {
            Quant128Kind::Q4G32 => {
                a.ldg(MemWidth::B32, 118, 6, desc_ur, 0, Ctrl::stall(2).wr(2));
            }
            Quant128Kind::Q5G32 => {
                a.ldg(MemWidth::B64, 118, 6, desc_ur, 0, Ctrl::stall(2).wr(2));
            }
            Quant128Kind::Q6G16 => {
                a.ldg(MemWidth::B32, 118, 6, desc_ur, 0, Ctrl::stall(1).wr(2));
                a.ldg(MemWidth::B32, 119, 120, desc_ur, 0, Ctrl::stall(2).wr(2));
            }
        }
    };

    // Store A into wr_buf (R10) + unpack 16 quantized B weights (`R116..119`) into wr_buf + 8192 (0 loops!)
    let emit_store_a_and_unpack_b = |a: &mut Sm120Asm| {
        a.iadd(0, 12, 10, Ctrl::alu_stall().wait_bar(0));
        a.sts(MemWidth::B128, 0, 108, 0, Ctrl::stall(1).wait_bar(1).rd(0));
        a.sts(MemWidth::B128, 0, 112, 4096, Ctrl::stall(1).rd(0));
        a.iadd(107, 13, 10, Ctrl::stall(1)); // smem_wr_b0 = R13 + smem_wr_base
        a.lop3_imm(27, 13, 16, RZ, 0x3C, Ctrl::alu_stall());
        a.iadd(27, 27, 10, Ctrl::stall(1)); // smem_wr_b1 = (R13 ^ 16) + smem_wr_base

        match qkind {
            Quant128Kind::Q4G32 => {
                a.shf_l_imm(104, 118, 16, Ctrl::stall(1).wait_bar(2)); // d
                a.lop3_imm(105, 118, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // m
                a.ffma(105, 104, 8, 105, Ctrl::alu_stall());
                a.lop3_imm(105, 105, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());

                for w in 0..2usize {
                    let qreg = 116 + (w as u8);
                    let dst_addr = if w == 0 { 107u8 } else { 27u8 };
                    a.shf_l_imm(92, qreg, 19, Ctrl::stall(1));
                    a.shf_l_imm(93, qreg, 15, Ctrl::stall(1));
                    a.shf_l_imm(94, qreg, 11, Ctrl::stall(1));
                    a.shf_l_imm(95, qreg, 7, Ctrl::stall(3));
                    a.lop3_imm(92, 92, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 93, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 94, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 95, 0x0078_0000, 8, 0xEA, Ctrl::stall(3));
                    a.ffma(92, 92, 104, 105, Ctrl::stall(1));
                    a.ffma(93, 93, 104, 105, Ctrl::stall(1));
                    a.ffma(94, 94, 104, 105, Ctrl::stall(1));
                    a.ffma(95, 95, 104, 105, Ctrl::stall(5));
                    a.f2fp_bf16_pack(100, 93, 92, Ctrl::stall(1).wait_bar(0));
                    a.f2fp_bf16_pack(101, 95, 94, Ctrl::stall(1));

                    a.shf_l_imm(92, qreg, 3, Ctrl::stall(1));
                    a.shf_r_u32_imm(93, qreg, 1, Ctrl::stall(1));
                    a.shf_r_u32_imm(94, qreg, 5, Ctrl::stall(1));
                    a.shf_r_u32_imm(95, qreg, 9, Ctrl::stall(3));
                    a.lop3_imm(92, 92, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 93, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 94, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 95, 0x0078_0000, 8, 0xEA, Ctrl::stall(3));
                    a.ffma(92, 92, 104, 105, Ctrl::stall(1));
                    a.ffma(93, 93, 104, 105, Ctrl::stall(1));
                    a.ffma(94, 94, 104, 105, Ctrl::stall(1));
                    a.ffma(95, 95, 104, 105, Ctrl::stall(5));
                    a.f2fp_bf16_pack(102, 93, 92, Ctrl::stall(1));
                    a.f2fp_bf16_pack(103, 95, 94, Ctrl::alu_stall());
                    a.sts(MemWidth::B128, dst_addr, 100, 0, Ctrl::stall(2).rd(0));
                }
            }
            Quant128Kind::Q5G32 => {
                a.shf_l_imm(104, 118, 16, Ctrl::stall(1).wait_bar(2)); // d
                a.lop3_imm(105, 118, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1)); // m
                a.shf_r_u32_imm(106, 119, 16, Ctrl::alu_stall());
                a.sel(106, 106, 119, 1, false, Ctrl::stall(1));
                a.ffma(105, 104, 8, 105, Ctrl::alu_stall());
                a.lop3_imm(105, 105, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());

                for w in 0..2usize {
                    let qreg = 116 + (w as u8);
                    let dst_addr = if w == 0 { 107u8 } else { 27u8 };
                    let sh = (w * 8) as u32;
                    a.shf_l_imm(92, qreg, 18, Ctrl::stall(1));
                    a.shf_l_imm(93, qreg, 14, Ctrl::stall(1));
                    a.shf_l_imm(94, qreg, 10, Ctrl::stall(1));
                    a.shf_l_imm(95, qreg, 6, Ctrl::stall(1));
                    a.shf_l_imm(96, 106, 22 - sh, Ctrl::stall(1));
                    a.shf_l_imm(97, 106, 21 - sh, Ctrl::stall(1));
                    a.shf_l_imm(98, 106, 20 - sh, Ctrl::stall(1));
                    a.shf_l_imm(99, 106, 19 - sh, Ctrl::stall(3));
                    a.lop3_imm(92, 92, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 93, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 94, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 95, 0x003C_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(92, 96, 0x0040_0000, 92, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 97, 0x0040_0000, 93, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 98, 0x0040_0000, 94, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 99, 0x0040_0000, 95, 0xEA, Ctrl::stall(3));
                    a.ffma(92, 92, 104, 105, Ctrl::stall(1));
                    a.ffma(93, 93, 104, 105, Ctrl::stall(1));
                    a.ffma(94, 94, 104, 105, Ctrl::stall(1));
                    a.ffma(95, 95, 104, 105, Ctrl::stall(5));
                    a.f2fp_bf16_pack(100, 93, 92, Ctrl::stall(1).wait_bar(0));
                    a.f2fp_bf16_pack(101, 95, 94, Ctrl::stall(1));

                    a.shf_l_imm(92, qreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(93, qreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(94, qreg, 6, Ctrl::stall(1));
                    a.shf_r_u32_imm(95, qreg, 10, Ctrl::stall(1));
                    a.shf_l_imm(96, 106, 18 - sh, Ctrl::stall(1));
                    a.shf_l_imm(97, 106, 17 - sh, Ctrl::stall(1));
                    a.shf_l_imm(98, 106, 16 - sh, Ctrl::stall(1));
                    a.shf_l_imm(99, 106, 15 - sh, Ctrl::stall(3));
                    a.lop3_imm(92, 92, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 93, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 94, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 95, 0x003C_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(92, 96, 0x0040_0000, 92, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 97, 0x0040_0000, 93, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 98, 0x0040_0000, 94, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 99, 0x0040_0000, 95, 0xEA, Ctrl::stall(3));
                    a.ffma(92, 92, 104, 105, Ctrl::stall(1));
                    a.ffma(93, 93, 104, 105, Ctrl::stall(1));
                    a.ffma(94, 94, 104, 105, Ctrl::stall(1));
                    a.ffma(95, 95, 104, 105, Ctrl::stall(5));
                    a.f2fp_bf16_pack(102, 93, 92, Ctrl::stall(1));
                    a.f2fp_bf16_pack(103, 95, 94, Ctrl::alu_stall());
                    a.sts(MemWidth::B128, dst_addr, 100, 0, Ctrl::stall(2).rd(0));
                }
            }
            Quant128Kind::Q6G16 => {
                a.shf_l_imm(92, 119, 16, Ctrl::stall(1).wait_bar(2)); // s0
                a.lop3_imm(93, 119, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // s1
                a.sel(104, 93, 92, 1, false, Ctrl::alu_stall());
                a.fmul_imm(105, 104, -96.0, Ctrl::alu_stall());

                for w in 0..2usize {
                    let qreg = 116 + (w as u8);
                    let dst_addr = if w == 0 { 107u8 } else { 27u8 };
                    let emit_qh_shift = |a: &mut Sm120Asm, rd: u8, k: usize, c: Ctrl| {
                        let bit = (w * 16 + k * 2) as u32;
                        if bit <= 21 {
                            a.shf_l_imm(rd, 118, 21 - bit, c);
                        } else {
                            a.shf_r_u32_imm(rd, 118, bit - 21, c);
                        }
                    };
                    a.shf_l_imm(92, qreg, 17, Ctrl::stall(1));
                    a.shf_l_imm(93, qreg, 13, Ctrl::stall(1));
                    a.shf_l_imm(94, qreg, 9, Ctrl::stall(1));
                    a.shf_l_imm(95, qreg, 5, Ctrl::stall(1));
                    emit_qh_shift(a, 96, 0, Ctrl::stall(1));
                    emit_qh_shift(a, 97, 1, Ctrl::stall(1));
                    emit_qh_shift(a, 98, 2, Ctrl::stall(1));
                    emit_qh_shift(a, 99, 3, Ctrl::stall(3));
                    a.lop3_imm(92, 92, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 93, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 94, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 95, 0x001E_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(92, 96, 0x0060_0000, 92, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 97, 0x0060_0000, 93, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 98, 0x0060_0000, 94, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 99, 0x0060_0000, 95, 0xEA, Ctrl::stall(3));
                    a.ffma(92, 92, 104, 105, Ctrl::stall(1));
                    a.ffma(93, 93, 104, 105, Ctrl::stall(1));
                    a.ffma(94, 94, 104, 105, Ctrl::stall(1));
                    a.ffma(95, 95, 104, 105, Ctrl::stall(5));
                    a.f2fp_bf16_pack(100, 93, 92, Ctrl::stall(1).wait_bar(0));
                    a.f2fp_bf16_pack(101, 95, 94, Ctrl::stall(1));

                    a.shf_l_imm(92, qreg, 1, Ctrl::stall(1));
                    a.shf_r_u32_imm(93, qreg, 3, Ctrl::stall(1));
                    a.shf_r_u32_imm(94, qreg, 7, Ctrl::stall(1));
                    a.shf_r_u32_imm(95, qreg, 11, Ctrl::stall(1));
                    emit_qh_shift(a, 96, 4, Ctrl::stall(1));
                    emit_qh_shift(a, 97, 5, Ctrl::stall(1));
                    emit_qh_shift(a, 98, 6, Ctrl::stall(1));
                    emit_qh_shift(a, 99, 7, Ctrl::stall(3));
                    a.lop3_imm(92, 92, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 93, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 94, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 95, 0x001E_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(92, 96, 0x0060_0000, 92, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(93, 97, 0x0060_0000, 93, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(94, 98, 0x0060_0000, 94, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(95, 99, 0x0060_0000, 95, 0xEA, Ctrl::stall(3));
                    a.ffma(92, 92, 104, 105, Ctrl::stall(1));
                    a.ffma(93, 93, 104, 105, Ctrl::stall(1));
                    a.ffma(94, 94, 104, 105, Ctrl::stall(1));
                    a.ffma(95, 95, 104, 105, Ctrl::stall(5));
                    a.f2fp_bf16_pack(102, 93, 92, Ctrl::stall(1));
                    a.f2fp_bf16_pack(103, 95, 94, Ctrl::alu_stall());
                    a.sts(MemWidth::B128, dst_addr, 100, 0, Ctrl::stall(2).rd(0));
                }
            }
        }

        // Advance global pointers by K=32 tile stride
        a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
        a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
        a.iadd64_imm(4, 4, 16, Ctrl::stall(1));
        match qkind {
            Quant128Kind::Q4G32 => a.iadd64_imm(6, 6, 4, Ctrl::addr_stall()),
            Quant128Kind::Q5G32 => a.iadd64_imm(6, 6, 8, Ctrl::addr_stall()),
            Quant128Kind::Q6G16 => {
                a.iadd64_imm(6, 6, 8, Ctrl::stall(1));
                a.iadd64_imm(120, 120, 4, Ctrl::addr_stall());
            }
        }
        a.bar_sync(Ctrl::stall(6));
    };

    // 32 HMMA.16816.F32.BF16 instructions per warp on `smem_rd_base` (R11)!
    let emit_k32_mmas = |a: &mut Sm120Asm| {
        for ksub in 0..2usize {
            let (col_lo, col_hi) = if ksub == 0 { (18u8, 19u8) } else { (20u8, 21u8) };
            a.iadd3(0, 11, 17, col_lo, Ctrl::stall(1).wait_bar(0));
            a.iadd3(27, 11, 17, col_hi, Ctrl::alu_stall());
            for ni in 0..4usize {
                let b_reg = 92 + (ni as u8) * 2;
                let n_off = (ni as i32) * 512;
                let c_lo = if ni == 3 { Ctrl::stall(1).rd(0) } else { Ctrl::stall(1) };
                let c_hi = if ni == 3 { Ctrl::stall(2).wr(3).rd(0) } else { Ctrl::stall(1) };
                a.lds(MemWidth::B32, b_reg, 0, n_off, c_lo);
                a.lds(MemWidth::B32, b_reg + 1, 27, n_off, c_hi);
            }

            a.iadd3(0, 11, 16, col_lo, Ctrl::stall(1).wait_bar(0));
            a.iadd3(27, 11, 16, col_hi, Ctrl::alu_stall());
            a.lds(MemWidth::B32, 100, 0, 0, Ctrl::stall(1));
            a.lds(MemWidth::B32, 101, 0, 512, Ctrl::stall(1));
            a.lds(MemWidth::B32, 102, 27, 0, Ctrl::stall(1));
            a.lds(MemWidth::B32, 103, 27, 512, Ctrl::stall(2).wr(4));

            for mi in 0..4usize {
                let a_cur = if mi % 2 == 0 { 100u8 } else { 104u8 };
                let a_bar = if mi % 2 == 0 { 4u8 } else { 5u8 };
                let a_nxt = if mi % 2 == 0 { 104u8 } else { 100u8 };
                let nxt_bar = if mi % 2 == 0 { 5u8 } else { 4u8 };

                if mi + 1 < 4 {
                    let m_off = ((mi + 1) as i32) * 1024;
                    let is_last_a = mi == 2;
                    a.lds(MemWidth::B32, a_nxt, 0, m_off, Ctrl::stall(1));
                    a.lds(
                        MemWidth::B32,
                        a_nxt + 1,
                        0,
                        m_off + 512,
                        if is_last_a { Ctrl::stall(1).rd(0) } else { Ctrl::stall(1) },
                    );
                    a.lds(MemWidth::B32, a_nxt + 2, 27, m_off, Ctrl::stall(1));
                    a.lds(
                        MemWidth::B32,
                        a_nxt + 3,
                        27,
                        m_off + 512,
                        if is_last_a {
                            Ctrl::stall(2).wr(nxt_bar).rd(0)
                        } else {
                            Ctrl::stall(2).wr(nxt_bar)
                        },
                    );
                }

                for ni in 0..4usize {
                    let acc = 28 + ((mi * 4 + ni) as u8) * 4;
                    let b_reg = 92 + (ni as u8) * 2;
                    let mut c = Ctrl::stall(if ni == 3 { 2 } else { 1 });
                    if ni == 0 {
                        c = c.wait_bar(a_bar);
                        if mi == 0 {
                            c = c.wait_bar(3);
                        }
                    }
                    a.hmma_16816_f32_bf16(acc, a_cur, b_reg, acc, c);
                }
            }
        }
    };

    // 5. PROLOGUE: Load tile 0 into buf 0
    emit_prefetch(&mut a);
    emit_store_a_and_unpack_b(&mut a);
    a.mov_imm(10, 16384, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());

    // 6. MAIN TRUE DOUBLE-BUFFERED K=32 LOOP (ONLY 1 BAR.SYNC PER ITERATION!)
    let l_loop = a.new_label();
    let l_drain = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_drain, Ctrl::stall(5));

    a.bind_label(l_loop);
    emit_prefetch(&mut a);
    emit_k32_mmas(&mut a);
    emit_store_a_and_unpack_b(&mut a);
    a.lop3_imm(10, 10, 16384, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(11, 11, 16384, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    a.bind_label(l_drain);
    emit_k32_mmas(&mut a);

    // 7. EPILOGUE (identical 128x128 store!)
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    let (pc_off, n_off) = if is_q6 { (32u32, 40u32) } else { (24u32, 32u32) };
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + pc_off, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + n_off, Ctrl::stall(1).wr(1));
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2));
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(12, 0, 128, 25, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(12, 23, 64, 12, Ctrl::alu_stall());
    a.imad_imm(13, 27, 128, RZ, Ctrl::alu_stall());
    a.imad_imm(13, 24, 32, 13, Ctrl::alu_stall());
    a.imad_imm(13, 26, 2, 13, Ctrl::alu_stall());

    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall().wait_bar(1));
    a.imad_imm(6, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(7, 14, 8, RZ, Ctrl::alu_stall());

    a.imad(10, 12, 14, RZ, Ctrl::stall(1));
    a.imad_hi(11, 12, 14, RZ, Ctrl::alu_stall());
    a.iadd64(4, 10, 2, Ctrl::addr_stall());
    a.shf_l_imm(10, 13, 2, Ctrl::alu_stall());
    a.mov_imm(11, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 10, Ctrl::addr_stall());

    for mi in 0..4usize {
        a.iadd64(10, 4, 6, Ctrl::addr_stall());
        for ni in 0..4usize {
            let acc = 28 + ((mi * 4 + ni) as u8) * 4;
            let col_off = (ni as i32) * 32;
            a.stg(MemWidth::B64, 4, acc, desc_ur, col_off, Ctrl::stall(2).rd(0));
            a.stg(MemWidth::B64, 10, acc + 2, desc_ur, col_off, Ctrl::stall(2).rd(1));
        }
        if mi + 1 < 4 {
            a.iadd64(4, 10, 6, Ctrl::addr_stall().wait_bar(0).wait_bar(1));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match qkind {
        Quant128Kind::Q4G32 => "gemm_128x128_q4g32_hmma_bf16_sm120",
        Quant128Kind::Q5G32 => "gemm_128x128_q5g32_hmma_bf16_sm120",
        Quant128Kind::Q6G16 => "gemm_128x128_q6g16_hmma_bf16_sm120",
    };

    GeneratedKernelSm120 {
        name: name.into(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 32 * 1024,
        block_x: 256,
    }
}

/// Fused `128x128x64` `Q4_G32_BF16 -> BF16 -> HMMA.16816.F32.BF16` prefill GEMM (0 VRAM dequant!).
pub fn emit_gemm_128x128_q4g32_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_128x128_quant_hmma_bf16_sm120(Quant128Kind::Q4G32)
}

/// Fused `128x128x64` `Q5_G32_BF16 -> BF16 -> HMMA.16816.F32.BF16` prefill GEMM (0 VRAM dequant!).
pub fn emit_gemm_128x128_q5g32_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_128x128_quant_hmma_bf16_sm120(Quant128Kind::Q5G32)
}

/// Fused `128x128x64` `Q6_G16_BF16 -> BF16 -> HMMA.16816.F32.BF16` prefill GEMM (0 VRAM dequant!).
pub fn emit_gemm_128x128_q6g16_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_128x128_quant_hmma_bf16_sm120(Quant128Kind::Q6G16)
}

// =============================================================================
// High-Occupancy 64x64x32 True Double-Buffered Fused Q4/Q5/Q6 -> HMMA.16816.BF16
// =============================================================================
//
// Designed for full 84-SM saturation on Blackwell RTX 5080 at `pp64` / `pp128` / `pp512` AND
// small/medium `N` (`4096`, `1024`):
// - `block_x = 128` (4 warps = 2x2 warp grid, 32x32/warp = 8 acc tiles = 32 acc regs!)
// - `regs = 96`, `smem = 16 KiB` (TRUE 2x 8 KiB double buffer: `A[64,32]` + `B[64,32]`)
// - **5 CTAs/SM = 420 concurrent CTAs across 84 SMs** (vs 32 CTAs on 128x128 at M=128, N=4096!)
// - **ONLY 1 `BAR.SYNC` per `K = 32` tile** so unpack ALU overlaps seamlessly across concurrent CTAs!

fn emit_gemm_64x64_quant_hmma_bf16_sm120(qkind: Quant128Kind) -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    let is_q6 = qkind == Quant128Kind::Q6G16;
    let aux_shift: u32 = if qkind == Quant128Kind::Q4G32 { 2 } else { 3 };
    let bias_bits: u32 = match qkind {
        Quant128Kind::Q4G32 => 0x4180_0000, // 16.0f
        Quant128Kind::Q5G32 => 0x4200_0000, // 32.0f
        Quant128Kind::Q6G16 => 0x4280_0000, // 64.0f
    };

    // 1. Load params & zero all 32 accumulators (R28..R59)
    a.ldc64(4, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_qs
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dm / p_aux / p_qh
    if is_q6 {
        a.ldc64(88, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_sc
        a.ldc64(2, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_a_bf16
        a.ldc(9, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // K
    } else {
        a.ldc64(2, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_a_bf16
        a.ldc(9, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    }
    a.s2r(22, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // cta_n

    for r in 28..60u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }

    // 2. Cooperative A_bf16[64, 32] load pointers (`r_ld = tid >> 2` in 0..31, `c16 = tid & 3` in 0..3)
    a.shf_r_u32_imm(12, 22, 2, Ctrl::stall(1).wait_bar(2)); // r_ld
    a.lop3_imm(13, 22, 3, RZ, 0xC0, Ctrl::alu_stall()); // c16
    a.shf_l_imm(8, 9, 1, Ctrl::alu_stall().wait_bar(1)); // k_bytes = K * 2

    a.imad_imm(14, 0, 64, 12, Ctrl::alu_stall()); // row_a = cta_m * 64 + r_ld
    a.imad(60, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi(61, 14, 8, RZ, Ctrl::alu_stall());
    a.iadd64(2, 60, 2, Ctrl::addr_stall());
    a.shf_l_imm(60, 13, 4, Ctrl::alu_stall()); // c16 * 16
    a.mov_imm(61, 0, Ctrl::alu_stall());
    a.iadd64(2, 60, 2, Ctrl::addr_stall()); // R2:3 = p_a0
    a.imad_imm(60, 8, 32, RZ, Ctrl::stall(1));
    a.imad_hi_imm(61, 8, 32, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 60, Ctrl::addr_stall()); // R14:15 = p_a1 = p_a0 + 32 * K * 2

    // smem_wr_a0 = r_ld * 64 + (c16 ^ ((r_ld >> 1) & 3)) * 16 (R12, in 0..2047; a1 = +2048)
    a.shf_r_u32_imm(0, 12, 1, Ctrl::alu_stall());
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3(0, 13, 0, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(12, 12, 6, Ctrl::alu_stall());
    a.imad_imm(12, 0, 16, 12, Ctrl::alu_stall());

    // 3. Cooperative quantized B[64, 32] load pointers (`b_row = tid >> 1` in 0..63, `b_half = tid & 1`)
    //    P1 = (b_half != 0) selects hi16 bits of qh (Q5) or s1 (Q6) with ZERO branch divergence!
    a.shf_r_u32_imm(62, 22, 1, Ctrl::stall(1)); // b_row (0..63)
    a.lop3_imm(63, 22, 1, RZ, 0xC0, Ctrl::alu_stall()); // b_half (0..1)
    a.isetp_imm(CmpOp::Ne, false, 1, 63, 0, Ctrl::stall(1)); // P1 = (b_half != 0)
    a.imad_imm(64, 27, 64, 62, Ctrl::alu_stall()); // global_b_row = cta_n * 64 + b_row

    // p_qs += global_b_row * (K / 2) + b_half * 8
    a.shf_r_u32_imm(65, 9, 1, Ctrl::alu_stall()); // K / 2
    a.imad(60, 64, 65, RZ, Ctrl::stall(1));
    a.imad_hi(61, 64, 65, RZ, Ctrl::alu_stall());
    a.iadd64(4, 60, 4, Ctrl::addr_stall());
    a.shf_l_imm(60, 63, 3, Ctrl::alu_stall()); // b_half * 8
    a.mov_imm(61, 0, Ctrl::alu_stall());
    a.iadd64(4, 60, 4, Ctrl::addr_stall()); // R4:5 = p_qs

    // ng = K >> 5 (R65)
    a.shf_r_u32_imm(65, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(66, 65, aux_shift, Ctrl::alu_stall());
    a.imad(60, 64, 66, RZ, Ctrl::stall(1));
    a.imad_hi(61, 64, 66, RZ, Ctrl::alu_stall());
    a.iadd64(6, 60, 6, Ctrl::addr_stall()); // R6:7 = p_dm / p_aux / p_qh_row
    if is_q6 {
        // For Q6, thread b_half loads ONLY its 32-bit half of qh64 (+b_half*4)!
        a.shf_l_imm(60, 63, 2, Ctrl::alu_stall());
        a.mov_imm(61, 0, Ctrl::alu_stall());
        a.iadd64(6, 60, 6, Ctrl::addr_stall());
        // p_sc += global_b_row * (ng * 4)
        a.shf_l_imm(66, 65, 2, Ctrl::alu_stall());
        a.imad(60, 64, 66, RZ, Ctrl::stall(1));
        a.imad_hi(61, 64, 66, RZ, Ctrl::alu_stall());
        a.iadd64(88, 60, 88, Ctrl::addr_stall());
    }

    // smem_wr_b0 = 4096 + b_row * 64 + (((b_row >> 1) & 3) ^ (b_half * 2)) * 16 (R13, in 4096..8191)
    // Second 16-byte chunk (w=1) is simply `R13 ^ 16`!
    a.shf_r_u32_imm(66, 62, 1, Ctrl::alu_stall());
    a.lop3_imm(66, 66, 3, RZ, 0xC0, Ctrl::alu_stall()); // swz = (b_row >> 1) & 3
    a.shf_l_imm(67, 63, 1, Ctrl::alu_stall()); // b_half * 2
    a.lop3(66, 66, 67, RZ, 0x3C, Ctrl::alu_stall()); // swz ^ (b_half * 2)
    a.shf_l_imm(13, 62, 6, Ctrl::alu_stall()); // b_row * 64
    a.imad_imm(13, 66, 16, 13, Ctrl::alu_stall());
    a.iadd_imm(13, 13, 4096, Ctrl::alu_stall());

    // 4. Warp & lane coordinates for 2x2 warp grid (`block_x = 128`, 32x32 output per warp!)
    a.shf_r_u32_imm(0, 22, 5, Ctrl::alu_stall()); // warp_id (0..3)
    a.shf_r_u32_imm(23, 0, 1, Ctrl::stall(1)); // warp_m (0..1)
    a.lop3_imm(24, 0, 1, RZ, 0xC0, Ctrl::stall(1)); // warp_n (0..1)
    a.lop3_imm(27, 22, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane (0..31)
    a.shf_r_u32_imm(25, 27, 2, Ctrl::stall(1)); // g (0..7)
    a.lop3_imm(26, 27, 3, RZ, 0xC0, Ctrl::alu_stall()); // t (0..3)

    // R16 = warp_m * 2048 + g * 64 (A_buf[0] base, 32 rows/warp = 2048 B)
    // R17 = 4096 + warp_n * 2048 + g * 64 (B_buf[0] base, 32 rows/warp = 2048 B)
    a.shf_l_imm(0, 25, 6, Ctrl::alu_stall());
    a.imad_imm(16, 23, 2048, 0, Ctrl::stall(1));
    a.imad_imm(17, 24, 2048, 0, Ctrl::alu_stall());
    a.iadd_imm(17, 17, 4096, Ctrl::alu_stall());

    a.shf_r_u32_imm(0, 25, 1, Ctrl::alu_stall());
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(27, 26, 2, Ctrl::alu_stall());
    a.shf_l_imm(18, 0, 4, Ctrl::alu_stall());
    a.iadd(18, 18, 27, Ctrl::stall(1));
    a.lop3_imm(19, 0, 1, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(19, 19, 4, Ctrl::alu_stall());
    a.iadd(19, 19, 27, Ctrl::stall(1));
    a.lop3_imm(20, 0, 2, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(20, 20, 4, Ctrl::alu_stall());
    a.iadd(20, 20, 27, Ctrl::stall(1));
    a.lop3_imm(21, 0, 3, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 4, Ctrl::alu_stall());
    a.iadd(21, 21, 27, Ctrl::alu_stall());

    // k_iters = K >> 5 (R9), R10 = smem_wr_base = 0, R11 = smem_rd_base = 0, R8 = bias_const
    a.shf_r_u32_imm(9, 9, 5, Ctrl::stall(1));
    a.mov_imm(10, 0, Ctrl::stall(1));
    a.mov_imm(11, 0, Ctrl::stall(1));
    a.mov_imm(8, bias_bits, Ctrl::alu_stall().wait_bar(0));

    let emit_prefetch = |a: &mut Sm120Asm| {
        a.ldg(MemWidth::B128, 76, 2, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B128, 80, 14, desc_ur, 0, Ctrl::stall(1).wr(1));
        a.ldg(MemWidth::B64, 84, 4, desc_ur, 0, Ctrl::stall(1).wr(2));
        match qkind {
            Quant128Kind::Q4G32 => {
                a.ldg(MemWidth::B32, 86, 6, desc_ur, 0, Ctrl::stall(2).wr(2));
            }
            Quant128Kind::Q5G32 => {
                a.ldg(MemWidth::B64, 86, 6, desc_ur, 0, Ctrl::stall(2).wr(2));
            }
            Quant128Kind::Q6G16 => {
                a.ldg(MemWidth::B32, 86, 6, desc_ur, 0, Ctrl::stall(1).wr(2));
                a.ldg(MemWidth::B32, 87, 88, desc_ur, 0, Ctrl::stall(2).wr(2));
            }
        }
    };

    // Unpack 16 quantized B weights (`R84`, `R85`) into 2x STS.128 in `wr_buf + 4096` (0 loops!)
    // Uses ONLY scratch `R60..75`, `R0`, `R27` (all dead outside `emit_k32_mmas`!).
    let emit_store_a_and_unpack_b = |a: &mut Sm120Asm| {
        // Store prefetched A into wr_buf (R10)
        a.iadd(0, 12, 10, Ctrl::alu_stall().wait_bar(0));
        a.sts(MemWidth::B128, 0, 76, 0, Ctrl::stall(1).wait_bar(1).rd(0));
        a.sts(MemWidth::B128, 0, 80, 2048, Ctrl::stall(1).rd(0));
        a.iadd(75, 13, 10, Ctrl::stall(1)); // smem_wr_b0 = R13 + smem_wr_base
        a.lop3_imm(27, 13, 16, RZ, 0x3C, Ctrl::alu_stall());
        a.iadd(27, 27, 10, Ctrl::stall(1)); // smem_wr_b1 = (R13 ^ 16) + smem_wr_base

        match qkind {
            Quant128Kind::Q4G32 => {
                a.shf_l_imm(72, 86, 16, Ctrl::stall(1).wait_bar(2)); // d
                a.lop3_imm(73, 86, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // m
                a.ffma(73, 72, 8, 73, Ctrl::alu_stall());
                a.lop3_imm(73, 73, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall()); // -(m + 16*d)

                for w in 0..2usize {
                    let qreg = 84 + (w as u8);
                    let dst_addr = if w == 0 { 75u8 } else { 27u8 };
                    a.shf_l_imm(60, qreg, 19, Ctrl::stall(1));
                    a.shf_l_imm(61, qreg, 15, Ctrl::stall(1));
                    a.shf_l_imm(62, qreg, 11, Ctrl::stall(1));
                    a.shf_l_imm(63, qreg, 7, Ctrl::stall(3));
                    a.lop3_imm(60, 60, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 61, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 62, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 63, 0x0078_0000, 8, 0xEA, Ctrl::stall(3));
                    a.ffma(60, 60, 72, 73, Ctrl::stall(1));
                    a.ffma(61, 61, 72, 73, Ctrl::stall(1));
                    a.ffma(62, 62, 72, 73, Ctrl::stall(1));
                    a.ffma(63, 63, 72, 73, Ctrl::stall(5));
                    a.f2fp_bf16_pack(68, 61, 60, Ctrl::stall(1).wait_bar(0));
                    a.f2fp_bf16_pack(69, 63, 62, Ctrl::stall(1));

                    a.shf_l_imm(60, qreg, 3, Ctrl::stall(1));
                    a.shf_r_u32_imm(61, qreg, 1, Ctrl::stall(1));
                    a.shf_r_u32_imm(62, qreg, 5, Ctrl::stall(1));
                    a.shf_r_u32_imm(63, qreg, 9, Ctrl::stall(3));
                    a.lop3_imm(60, 60, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 61, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 62, 0x0078_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 63, 0x0078_0000, 8, 0xEA, Ctrl::stall(3));
                    a.ffma(60, 60, 72, 73, Ctrl::stall(1));
                    a.ffma(61, 61, 72, 73, Ctrl::stall(1));
                    a.ffma(62, 62, 72, 73, Ctrl::stall(1));
                    a.ffma(63, 63, 72, 73, Ctrl::stall(5));
                    a.f2fp_bf16_pack(70, 61, 60, Ctrl::stall(1));
                    a.f2fp_bf16_pack(71, 63, 62, Ctrl::alu_stall());
                    a.sts(MemWidth::B128, dst_addr, 68, 0, Ctrl::stall(2).rd(0));
                }
            }
            Quant128Kind::Q5G32 => {
                a.shf_l_imm(72, 86, 16, Ctrl::stall(1).wait_bar(2)); // d
                a.lop3_imm(73, 86, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1)); // m
                a.shf_r_u32_imm(74, 87, 16, Ctrl::alu_stall()); // qh >> 16
                a.sel(74, 74, 87, 1, false, Ctrl::stall(1)); // P1 ? (qh>>16) : qh
                a.ffma(73, 72, 8, 73, Ctrl::alu_stall());
                a.lop3_imm(73, 73, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall()); // -(m + 32*d)

                for w in 0..2usize {
                    let qreg = 84 + (w as u8);
                    let dst_addr = if w == 0 { 75u8 } else { 27u8 };
                    let sh = (w * 8) as u32;
                    a.shf_l_imm(60, qreg, 18, Ctrl::stall(1));
                    a.shf_l_imm(61, qreg, 14, Ctrl::stall(1));
                    a.shf_l_imm(62, qreg, 10, Ctrl::stall(1));
                    a.shf_l_imm(63, qreg, 6, Ctrl::stall(1));
                    a.shf_l_imm(64, 74, 22 - sh, Ctrl::stall(1));
                    a.shf_l_imm(65, 74, 21 - sh, Ctrl::stall(1));
                    a.shf_l_imm(66, 74, 20 - sh, Ctrl::stall(1));
                    a.shf_l_imm(67, 74, 19 - sh, Ctrl::stall(3));
                    a.lop3_imm(60, 60, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 61, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 62, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 63, 0x003C_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(60, 64, 0x0040_0000, 60, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 65, 0x0040_0000, 61, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 66, 0x0040_0000, 62, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 67, 0x0040_0000, 63, 0xEA, Ctrl::stall(3));
                    a.ffma(60, 60, 72, 73, Ctrl::stall(1));
                    a.ffma(61, 61, 72, 73, Ctrl::stall(1));
                    a.ffma(62, 62, 72, 73, Ctrl::stall(1));
                    a.ffma(63, 63, 72, 73, Ctrl::stall(5));
                    a.f2fp_bf16_pack(68, 61, 60, Ctrl::stall(1).wait_bar(0));
                    a.f2fp_bf16_pack(69, 63, 62, Ctrl::stall(1));

                    a.shf_l_imm(60, qreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(61, qreg, 2, Ctrl::stall(1));
                    a.shf_r_u32_imm(62, qreg, 6, Ctrl::stall(1));
                    a.shf_r_u32_imm(63, qreg, 10, Ctrl::stall(1));
                    a.shf_l_imm(64, 74, 18 - sh, Ctrl::stall(1));
                    a.shf_l_imm(65, 74, 17 - sh, Ctrl::stall(1));
                    a.shf_l_imm(66, 74, 16 - sh, Ctrl::stall(1));
                    a.shf_l_imm(67, 74, 15 - sh, Ctrl::stall(3));
                    a.lop3_imm(60, 60, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 61, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 62, 0x003C_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 63, 0x003C_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(60, 64, 0x0040_0000, 60, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 65, 0x0040_0000, 61, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 66, 0x0040_0000, 62, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 67, 0x0040_0000, 63, 0xEA, Ctrl::stall(3));
                    a.ffma(60, 60, 72, 73, Ctrl::stall(1));
                    a.ffma(61, 61, 72, 73, Ctrl::stall(1));
                    a.ffma(62, 62, 72, 73, Ctrl::stall(1));
                    a.ffma(63, 63, 72, 73, Ctrl::stall(5));
                    a.f2fp_bf16_pack(70, 61, 60, Ctrl::stall(1));
                    a.f2fp_bf16_pack(71, 63, 62, Ctrl::alu_stall());
                    a.sts(MemWidth::B128, dst_addr, 68, 0, Ctrl::stall(2).rd(0));
                }
            }
            Quant128Kind::Q6G16 => {
                // R86 = qh32 for this b_half (16 * 2-bit), R87 = sc32 ([s0, s1])
                a.shf_l_imm(60, 87, 16, Ctrl::stall(1).wait_bar(2)); // s0
                a.lop3_imm(61, 87, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // s1
                a.sel(72, 61, 60, 1, false, Ctrl::alu_stall()); // P1 ? s1 : s0
                a.fmul_imm(73, 72, -96.0, Ctrl::alu_stall());

                for w in 0..2usize {
                    let qreg = 84 + (w as u8);
                    let dst_addr = if w == 0 { 75u8 } else { 27u8 };
                    let emit_qh_shift = |a: &mut Sm120Asm, rd: u8, k: usize, c: Ctrl| {
                        let bit = (w * 16 + k * 2) as u32;
                        if bit <= 21 {
                            a.shf_l_imm(rd, 86, 21 - bit, c);
                        } else {
                            a.shf_r_u32_imm(rd, 86, bit - 21, c);
                        }
                    };
                    a.shf_l_imm(60, qreg, 17, Ctrl::stall(1));
                    a.shf_l_imm(61, qreg, 13, Ctrl::stall(1));
                    a.shf_l_imm(62, qreg, 9, Ctrl::stall(1));
                    a.shf_l_imm(63, qreg, 5, Ctrl::stall(1));
                    emit_qh_shift(a, 64, 0, Ctrl::stall(1));
                    emit_qh_shift(a, 65, 1, Ctrl::stall(1));
                    emit_qh_shift(a, 66, 2, Ctrl::stall(1));
                    emit_qh_shift(a, 67, 3, Ctrl::stall(3));
                    a.lop3_imm(60, 60, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 61, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 62, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 63, 0x001E_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(60, 64, 0x0060_0000, 60, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 65, 0x0060_0000, 61, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 66, 0x0060_0000, 62, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 67, 0x0060_0000, 63, 0xEA, Ctrl::stall(3));
                    a.ffma(60, 60, 72, 73, Ctrl::stall(1));
                    a.ffma(61, 61, 72, 73, Ctrl::stall(1));
                    a.ffma(62, 62, 72, 73, Ctrl::stall(1));
                    a.ffma(63, 63, 72, 73, Ctrl::stall(5));
                    a.f2fp_bf16_pack(68, 61, 60, Ctrl::stall(1).wait_bar(0));
                    a.f2fp_bf16_pack(69, 63, 62, Ctrl::stall(1));

                    a.shf_l_imm(60, qreg, 1, Ctrl::stall(1));
                    a.shf_r_u32_imm(61, qreg, 3, Ctrl::stall(1));
                    a.shf_r_u32_imm(62, qreg, 7, Ctrl::stall(1));
                    a.shf_r_u32_imm(63, qreg, 11, Ctrl::stall(1));
                    emit_qh_shift(a, 64, 4, Ctrl::stall(1));
                    emit_qh_shift(a, 65, 5, Ctrl::stall(1));
                    emit_qh_shift(a, 66, 6, Ctrl::stall(1));
                    emit_qh_shift(a, 67, 7, Ctrl::stall(3));
                    a.lop3_imm(60, 60, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 61, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 62, 0x001E_0000, 8, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 63, 0x001E_0000, 8, 0xEA, Ctrl::stall(3));
                    a.lop3_imm(60, 64, 0x0060_0000, 60, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(61, 65, 0x0060_0000, 61, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(62, 66, 0x0060_0000, 62, 0xEA, Ctrl::stall(1));
                    a.lop3_imm(63, 67, 0x0060_0000, 63, 0xEA, Ctrl::stall(3));
                    a.ffma(60, 60, 72, 73, Ctrl::stall(1));
                    a.ffma(61, 61, 72, 73, Ctrl::stall(1));
                    a.ffma(62, 62, 72, 73, Ctrl::stall(1));
                    a.ffma(63, 63, 72, 73, Ctrl::stall(5));
                    a.f2fp_bf16_pack(70, 61, 60, Ctrl::stall(1));
                    a.f2fp_bf16_pack(71, 63, 62, Ctrl::alu_stall());
                    a.sts(MemWidth::B128, dst_addr, 68, 0, Ctrl::stall(2).rd(0));
                }
            }
        }

        // Advance global pointers by K=32 tile stride (all LDGs already consumed by wait_bar 1 & 2!)
        a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
        a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
        a.iadd64_imm(4, 4, 16, Ctrl::stall(1));
        match qkind {
            Quant128Kind::Q4G32 => a.iadd64_imm(6, 6, 4, Ctrl::addr_stall()),
            Quant128Kind::Q5G32 => a.iadd64_imm(6, 6, 8, Ctrl::addr_stall()),
            Quant128Kind::Q6G16 => {
                a.iadd64_imm(6, 6, 8, Ctrl::stall(1));
                a.iadd64_imm(88, 88, 4, Ctrl::addr_stall());
            }
        }
        a.bar_sync(Ctrl::stall(6));
    };

    // 16 HMMA.16816.F32.BF16 instructions per warp on `smem_rd_base` (R11)!
    let emit_k32_mmas = |a: &mut Sm120Asm| {
        for ksub in 0..2usize {
            let (col_lo, col_hi) = if ksub == 0 { (18u8, 19u8) } else { (20u8, 21u8) };
            a.iadd3(0, 11, 17, col_lo, Ctrl::stall(1).wait_bar(0));
            a.iadd3(27, 11, 17, col_hi, Ctrl::alu_stall());
            for ni in 0..4usize {
                let b_reg = 60 + (ni as u8) * 2;
                let n_off = (ni as i32) * 512;
                let c_lo = if ni == 3 { Ctrl::stall(1).rd(0) } else { Ctrl::stall(1) };
                let c_hi = if ni == 3 { Ctrl::stall(2).wr(3).rd(0) } else { Ctrl::stall(1) };
                a.lds(MemWidth::B32, b_reg, 0, n_off, c_lo);
                a.lds(MemWidth::B32, b_reg + 1, 27, n_off, c_hi);
            }

            a.iadd3(0, 11, 16, col_lo, Ctrl::stall(1).wait_bar(0));
            a.iadd3(27, 11, 16, col_hi, Ctrl::alu_stall());
            // Load mi=0 (R68..71, wr(4)) and mi=1 (R72..75, wr(5)) back-to-back!
            a.lds(MemWidth::B32, 68, 0, 0, Ctrl::stall(1));
            a.lds(MemWidth::B32, 69, 0, 512, Ctrl::stall(1));
            a.lds(MemWidth::B32, 70, 27, 0, Ctrl::stall(1));
            a.lds(MemWidth::B32, 71, 27, 512, Ctrl::stall(1).wr(4));
            a.lds(MemWidth::B32, 72, 0, 1024, Ctrl::stall(1));
            a.lds(MemWidth::B32, 73, 0, 1536, Ctrl::stall(1).rd(0));
            a.lds(MemWidth::B32, 74, 27, 1024, Ctrl::stall(1));
            a.lds(MemWidth::B32, 75, 27, 1536, Ctrl::stall(2).wr(5).rd(0));

            for mi in 0..2usize {
                let a_cur = if mi == 0 { 68u8 } else { 72u8 };
                let a_bar = if mi == 0 { 4u8 } else { 5u8 };
                for ni in 0..4usize {
                    let acc = 28 + ((mi * 4 + ni) as u8) * 4;
                    let b_reg = 60 + (ni as u8) * 2;
                    let mut c = Ctrl::stall(if ni == 3 { 2 } else { 1 });
                    if ni == 0 {
                        c = c.wait_bar(a_bar);
                        if mi == 0 {
                            c = c.wait_bar(3);
                        }
                    }
                    a.hmma_16816_f32_bf16(acc, a_cur, b_reg, acc, c);
                }
            }
        }
    };

    // 5. PROLOGUE: Load tile 0 into buf 0
    emit_prefetch(&mut a);
    emit_store_a_and_unpack_b(&mut a);
    a.mov_imm(10, 8192, Ctrl::stall(1)); // smem_wr_base = 8192
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());

    // 6. MAIN DOUBLE-BUFFERED K=32 LOOP (ONLY 1 BAR.SYNC PER ITERATION!)
    let l_loop = a.new_label();
    let l_drain = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_drain, Ctrl::stall(5));

    a.bind_label(l_loop);
    emit_prefetch(&mut a);
    emit_k32_mmas(&mut a);
    emit_store_a_and_unpack_b(&mut a);
    a.lop3_imm(10, 10, 8192, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(11, 11, 8192, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    // Drain final tile
    a.bind_label(l_drain);
    emit_k32_mmas(&mut a);

    // 7. EPILOGUE: Store 64x64 FP32 output tile!
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    let (pc_off, n_off) = if is_q6 { (32u32, 40u32) } else { (24u32, 32u32) };
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + pc_off, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + n_off, Ctrl::stall(1).wr(1));
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2));
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // row0 = cta_m * 64 + warp_m * 32 + g (R12); col0 = cta_n * 64 + warp_n * 32 + t * 2 (R13)
    a.imad_imm(12, 0, 64, 25, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(12, 23, 32, 12, Ctrl::alu_stall());
    a.imad_imm(13, 27, 64, RZ, Ctrl::alu_stall());
    a.imad_imm(13, 24, 32, 13, Ctrl::alu_stall());
    a.imad_imm(13, 26, 2, 13, Ctrl::alu_stall());

    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall().wait_bar(1)); // N * 4
    a.imad_imm(6, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(7, 14, 8, RZ, Ctrl::alu_stall()); // R6:7 = 8 * N * 4

    a.imad(10, 12, 14, RZ, Ctrl::stall(1));
    a.imad_hi(11, 12, 14, RZ, Ctrl::alu_stall());
    a.iadd64(4, 10, 2, Ctrl::addr_stall());
    a.shf_l_imm(10, 13, 2, Ctrl::alu_stall());
    a.mov_imm(11, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 10, Ctrl::addr_stall());

    for mi in 0..2usize {
        a.iadd64(10, 4, 6, Ctrl::addr_stall());
        for ni in 0..4usize {
            let acc = 28 + ((mi * 4 + ni) as u8) * 4;
            let col_off = (ni as i32) * 32;
            a.stg(MemWidth::B64, 4, acc, desc_ur, col_off, Ctrl::stall(2).rd(0));
            a.stg(MemWidth::B64, 10, acc + 2, desc_ur, col_off, Ctrl::stall(2).rd(1));
        }
        if mi == 0 {
            a.iadd64(4, 10, 6, Ctrl::addr_stall().wait_bar(0).wait_bar(1));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match qkind {
        Quant128Kind::Q4G32 => "gemm_64x64_q4g32_hmma_bf16_sm120",
        Quant128Kind::Q5G32 => "gemm_64x64_q5g32_hmma_bf16_sm120",
        Quant128Kind::Q6G16 => "gemm_64x64_q6g16_hmma_bf16_sm120",
    };

    GeneratedKernelSm120 {
        name: name.into(),
        code: a.finish(),
        regs: 96,
        barriers: 1,
        smem_bytes: 16 * 1024,
        block_x: 128,
    }
}

/// High-occupancy fused `64x64x32` `Q4_G32_BF16 -> BF16 -> HMMA.16816.F32.BF16` prefill GEMM (`5 CTAs/SM`!).
pub fn emit_gemm_64x64_q4g32_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_64x64_quant_hmma_bf16_sm120(Quant128Kind::Q4G32)
}

/// High-occupancy fused `64x64x32` `Q5_G32_BF16 -> BF16 -> HMMA.16816.F32.BF16` prefill GEMM (`5 CTAs/SM`!).
pub fn emit_gemm_64x64_q5g32_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_64x64_quant_hmma_bf16_sm120(Quant128Kind::Q5G32)
}

/// High-occupancy fused `64x64x32` `Q6_G16_BF16 -> BF16 -> HMMA.16816.F32.BF16` prefill GEMM (`5 CTAs/SM`!).
pub fn emit_gemm_64x64_q6g16_hmma_bf16_sm120() -> GeneratedKernelSm120 {
    emit_gemm_64x64_quant_hmma_bf16_sm120(Quant128Kind::Q6G16)
}

// =============================================================================
// High-Throughput INT8 IMMA.16832.S8.S8 Fused Quantized Prefill (292 TOP/s Pipe!)
// =============================================================================

/// Quantize `X_f32[M_real, K]` -> `Q8_1` (`A_i8[M_pad, K]` + `A_ds[(x_d, -sum_x)][M_pad, K/32]`),
/// zero-padding rows `M_real..M_pad` for fused `IMMA.16832.S8.S8` prefill GEMMs!
///
/// Geometry: `grid = ((K / 32 + 63) / 64, M_pad, 1)`, `block = (256, 1, 1)` (4 threads per 32-elem group,
/// 8 elements/thread = 2x `LDG.E.128`, 2x `SHFL.BFLY`, zero `F2I` via `0x4B40_0000`, coalesced `STG.E.64`!).
///
/// Params (32 bytes):
/// - `+0x00`: `p_src: u64` (`[M_real, K]` f32)
/// - `+0x08`: `p_aq: u64` (`[M_pad, K]` i8)
/// - `+0x10`: `p_ads: u64` (`[M_pad, K/32]` `(x_d: f32, -sum_x: f32)`)
/// - `+0x18`: `m_real: u32`
/// - `+0x1c`: `k_dim: u32` (multiple of 32)
pub fn emit_f32_to_q8_1_pad_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_src, R4:5=p_aq, R6:7=p_ads, R8=m_real, R9=K
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1));
    a.s2r(10, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // row (0..M_pad-1)

    // g_local = tid >> 2 (0..63), sub = tid & 3 (0..3), grp = cta_x * 64 + g_local (R13)
    a.shf_r_u32_imm(13, 10, 2, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(14, 10, 3, RZ, 0xC0, Ctrl::stall(1)); // sub (0..3)
    a.imad_imm(13, 11, 64, 13, Ctrl::alu_stall()); // grp
    a.shf_r_u32_imm(15, 9, 5, Ctrl::alu_stall().wait_bar(1)); // ng = K / 32
    a.isetp(CmpOp::Ge, false, 0, 13, 15, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // P1 = (row < m_real), P2 = (sub == 0)
    a.isetp(CmpOp::Lt, false, 1, 12, 8, Ctrl::stall(1));
    a.isetp_imm(CmpOp::Eq, false, 2, 14, 0, Ctrl::alu_stall());

    // Compute element index col = grp * 32 + sub * 8 (R10)
    a.shf_l_imm(10, 13, 5, Ctrl::alu_stall());
    a.imad_imm(10, 14, 8, 10, Ctrl::alu_stall());

    // Output p_aq += row * K + col (R4:5)
    a.imad(24, 12, 9, RZ, Ctrl::stall(1));
    a.imad_hi(25, 12, 9, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 24, Ctrl::addr_stall());
    a.mov_reg(26, 10, Ctrl::stall(1));
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::addr_stall());

    // Output p_ads += (row * ng + grp) * 8 (R6:7)
    a.shf_l_imm(28, 15, 3, Ctrl::alu_stall()); // ng * 8
    a.imad(24, 12, 28, RZ, Ctrl::stall(1));
    a.imad_hi(25, 12, 28, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 24, Ctrl::addr_stall());
    a.shf_l_imm(26, 13, 3, Ctrl::alu_stall()); // grp * 8
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 26, Ctrl::addr_stall());

    // Zero x0..x7 (R16..23), then predicated LDG.128 x 2 if row < m_real!
    for r in 16..24u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.shf_l_imm(28, 9, 2, Ctrl::alu_stall()); // K * 4
    a.imad(24, 12, 28, RZ, Ctrl::stall(1));
    a.imad_hi(25, 12, 28, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 24, Ctrl::addr_stall());
    a.shf_l_imm(26, 10, 2, Ctrl::alu_stall()); // col * 4
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 26, Ctrl::addr_stall().wait_bar(0));

    a.ldg_p(Pred::P(1), MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(1), MemWidth::B128, 20, 2, desc_ur, 16, Ctrl::stall(2).wr(3));

    // Local amax (R24) and local sum (R25) over R16..23
    a.lop3_imm(24, 16, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(3));
    a.lop3_imm(26, 17, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(27, 18, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(28, 19, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::alu_stall());
    a.fmnmx(24, 24, 26, true, Ctrl::stall(1));
    a.fmnmx(27, 27, 28, true, Ctrl::stall(1));
    a.fadd(25, 16, 17, false, Ctrl::stall(1));
    a.fadd(29, 18, 19, false, Ctrl::alu_stall());
    a.fmnmx(24, 24, 27, true, Ctrl::stall(1));
    a.fadd(25, 25, 29, false, Ctrl::stall(1));

    a.lop3_imm(26, 20, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(27, 21, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(28, 22, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(29, 23, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::alu_stall());
    a.fmnmx(26, 26, 27, true, Ctrl::stall(1));
    a.fmnmx(28, 28, 29, true, Ctrl::stall(1));
    a.fadd(30, 20, 21, false, Ctrl::stall(1));
    a.fadd(31, 22, 23, false, Ctrl::alu_stall());
    a.fmnmx(26, 26, 28, true, Ctrl::stall(1));
    a.fadd(30, 30, 31, false, Ctrl::alu_stall());
    a.fmnmx(24, 24, 26, true, Ctrl::stall(1));
    a.fadd(25, 25, 30, false, Ctrl::alu_stall());

    // 4-thread subgroup butterfly reduction (xor 1, xor 2) for amax (R24) and sum (R25)
    for &delta in &[1u8, 2u8] {
        a.shfl_bfly(26, 24, delta, Ctrl::stall(1).wr(4));
        a.shfl_bfly(27, 25, delta, Ctrl::stall(2).wr(4));
        a.fmnmx(24, 24, 26, true, Ctrl::stall(1).wait_bar(4));
        a.fadd(25, 25, 27, false, Ctrl::alu_stall());
    }

    // x_d = amax * (1/127) (R26), neg_sum = -sum (R27), inv_d = (amax > 0) ? rcp(x_d) : 0 (R28)
    a.fmul_imm(26, 24, 1.0f32 / 127.0f32, Ctrl::stall(1));
    a.lop3_imm(27, 25, 0x8000_0000, RZ, 0x3C, Ctrl::stall(1)); // -sum_x
    a.fsetp_imm(CmpOp::Gt, 3, 24, 0.0f32, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 28, 26, Ctrl::stall(2).wr(4));
    // Store (x_d, -sum_x) from sub == 0 lane (rd(0) protects R26..27 until read completes!)
    a.stg_p(Pred::P(2), MemWidth::B64, 6, 26, desc_ur, 0, Ctrl::stall(1).rd(0));
    a.mov_imm(29, 127.0f32.to_bits(), Ctrl::stall(1));
    a.mov_imm(30, (-127.0f32).to_bits(), Ctrl::stall(1));
    a.sel(28, 28, RZ, 3, false, Ctrl::alu_stall().wait_bar(4)); // inv_d

    // Quantize R16..23 -> exact i8 in low byte via clamp([-127, 127]) + 0x4B40_0000 (ZERO F2I!)
    for r in 16..24u8 {
        let c = if r == 23 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.fmul(r, r, 28, c);
    }
    for r in 16..24u8 {
        let c = if r == 23 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.fmnmx(r, r, 29, false, c); // min(q, 127.0)
    }
    for r in 16..24u8 {
        let c = if r == 23 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.fmnmx(r, r, 30, true, c); // max(q, -127.0)
    }
    for r in 16..24u8 {
        let c = if r == 23 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.fadd_imm(r, r, 12_582_912.0f32, c); // 0x4B40_0000 -> exact i8 in bits [7:0]!
    }

    // Pack R16..19 -> R32 and R20..23 -> R33 via PRMT, then coalesced STG.E.64!
    a.prmt(24, 16, 0x0040, 17, Ctrl::stall(1).wait_bar(0));
    a.prmt(25, 18, 0x0040, 19, Ctrl::stall(1));
    a.prmt(26, 20, 0x0040, 21, Ctrl::stall(1));
    a.prmt(27, 22, 0x0040, 23, Ctrl::alu_stall());
    a.prmt(32, 24, 0x5410, 25, Ctrl::stall(1));
    a.prmt(33, 26, 0x5410, 27, Ctrl::alu_stall());
    a.stg(MemWidth::B64, 4, 32, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "f32_to_q8_1_pad_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImmaQuantKind {
    Q4G32,
    Q5G32,
    Q6G16,
    Q8G32,
}

/// High-throughput double-buffered `{64,128}x64x64` fused `Q4_G32 / Q5_G32 / Q6_G16 / Q8_G32 x Q8_1 -> IMMA.16832.S8.S8`
/// prefill GEMM on Blackwell `sm_120a` (runs on the **292 TOP/s INT8 Tensor Core pipe**, ZERO `F2FP`,
/// ZERO `I2FP`, ZERO intermediate BF16 weight VRAM, **only 1 `BAR.SYNC` per `K = 64` tile**, 16 warps/SM,
/// overlapped `IMMA #0`, continuous 16-step ping-pong `Q6`, L0-I-cache-fitting 2-iter `kg` loop!).
///
/// - `tile_m == 64` : `block = (128, 1, 1)` (4 warps = `2x2`), `smem = 24 KiB` (4 CTAs/SM), `grid = (N/64, M_pad/64, 1)`.
/// - `tile_m == 128`: `block = (256, 1, 1)` (8 warps = `4x2`), `smem = 32 KiB` (2 CTAs/SM), `grid = (N/64, M_pad/128, 1)`
///   — **2x less weight VRAM/L2 traffic AND 2x less weight unpack work per thread (only 16 weights/thread!)**!
///
/// Params (Q4/Q5/Q8: 48 bytes; Q6: 56 bytes):
/// - Q4/Q5/Q8: `[p_qs: u64, p_aux: u64, p_aq: u64, p_ads: u64, p_c: u64, N: u32, K: u32]`
/// - Q6      : `[p_qs: u64, p_qh: u64, p_sc: u64, p_aq: u64, p_ads: u64, p_c: u64, N: u32, K: u32]`
fn emit_gemm_imma_s8_sm120(tile_m: usize, qkind: ImmaQuantKind) -> GeneratedKernelSm120 {
    debug_assert!(tile_m == 64 || tile_m == 128);
    let is_m128 = tile_m == 128;
    let b_smem_base: i32 = if is_m128 { 0x2000 } else { 0x1000 };
    let ads_smem_base: i32 = if is_m128 { 0x3000 } else { 0x2000 };
    let ads_kg_stride: i32 = if is_m128 { 1024 } else { 512 };
    let bdm_smem_base: i32 = if is_m128 { 0x3800 } else { 0x2400 };
    let bdm_kg_stride: i32 = 256;
    let stage_stride: i32 = if is_m128 { 0x3A00 } else { 0x2600 };
    // 20 KiB for 64x64x64 (2 * 9728 B = 19456 B <= 20 KiB -> 4 CTAs/SM = 84 KiB, leaving +16 KiB L1!)
    let smem_bytes: u32 = if is_m128 { 32 * 1024 } else { 20 * 1024 };
    let block_x: u32 = if is_m128 { 256 } else { 128 };
    let a_half_rows: u32 = (tile_m / 2) as u32;
    let a_half_smem: i32 = (a_half_rows as i32) * 64;

    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    let is_q6 = qkind == ImmaQuantKind::Q6G16;
    let is_q8 = qkind == ImmaQuantKind::Q8G32;
    let aux_shift: u32 = if qkind == ImmaQuantKind::Q4G32 || is_q8 { 2 } else { 3 };
    let ads_wr_reg: u8 = if is_q8 { 114 } else { 123 };
    // For tile_m == 128, bdm_wr (b_g*256 + b_row*4) lives in R118 (Q4/5/6, where pf_qs is R116..117) or R120 (Q8)!
    let bdm_wr_reg_128: u8 = if is_q8 { 120 } else { 118 };

    // 1. Load params & zero all 32 FP32 accumulators (R28..R59)
    a.ldc64(4, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_qs
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dm / p_aux / p_qh
    if is_q6 {
        a.ldc64(114, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_sc
        a.ldc64(2, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_aq
        a.ldc64(8, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_ads
        a.ldc(22, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // K
    } else {
        a.ldc64(2, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_aq
        a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_ads
        a.ldc(22, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // K
    }
    a.s2r(60, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (temp R60)
    a.s2r(0, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // cta_m (inner/fastest -> all M-tiles share W hot in L2!)
    a.s2r(27, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_n (outer -> 1x GDDR7 weight read across M!)

    for r in 28..60u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }

    // 2. Cooperative A_i8[tile_m, 64] pointers (`r_ld = tid >> 2` in 0..(tile_m/2-1), `c16 = tid & 3` in 0..3)
    a.shf_r_u32_imm(12, 60, 2, Ctrl::stall(1).wait_bar(2)); // r_ld
    a.lop3_imm(13, 60, 3, RZ, 0xC0, Ctrl::alu_stall()); // c16

    a.imad_imm(14, 0, tile_m as u32, 12, Ctrl::alu_stall()); // row_a = cta_m * tile_m + r_ld
    a.imad(62, 14, 22, RZ, Ctrl::stall(1).wait_bar(1)); // row_a * K
    a.imad_hi(63, 14, 22, RZ, Ctrl::alu_stall());
    a.iadd64(2, 62, 2, Ctrl::addr_stall());
    a.shf_l_imm(62, 13, 4, Ctrl::alu_stall()); // c16 * 16
    a.mov_imm(63, 0, Ctrl::alu_stall());
    a.iadd64(2, 62, 2, Ctrl::addr_stall()); // R2:3 = p_a0
    a.imad_imm(62, 22, a_half_rows, RZ, Ctrl::stall(1));
    a.imad_hi_imm(63, 22, a_half_rows, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 62, Ctrl::addr_stall()); // R14:15 = p_a1 = p_a0 + (tile_m/2) * K

    // smem_wr_a0 = r_ld * 64 + (c16 ^ ((r_ld >> 1) & 3)) * 16 (R12; a1 = +a_half_smem)
    a.shf_r_u32_imm(64, 12, 1, Ctrl::alu_stall());
    a.lop3_imm(64, 64, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3(64, 13, 64, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(12, 12, 6, Ctrl::alu_stall());
    a.imad_imm(12, 64, 16, 12, Ctrl::alu_stall());

    // 3. Cooperative A_ds[tile_m, 2x8B] pointers (`a_row = tid >> 1` in 0..tile_m-1, `a_g = tid & 1`)
    a.shf_r_u32_imm(64, 60, 1, Ctrl::stall(1)); // a_row
    a.lop3_imm(65, 60, 1, RZ, 0xC0, Ctrl::alu_stall()); // a_g
    a.shf_r_u32_imm(66, 22, 5, Ctrl::alu_stall()); // ng = K / 32

    // ads_wr_reg = a_g * ads_kg_stride + a_row * 8
    a.shf_l_imm(67, 64, 3, Ctrl::alu_stall());
    a.imad_imm(ads_wr_reg, 65, ads_kg_stride as u32, 67, Ctrl::stall(1));

    // p_ads += (cta_m * tile_m + a_row) * (ng * 8) + a_g * 8 (R8:9)
    a.imad_imm(67, 0, tile_m as u32, 64, Ctrl::alu_stall()); // global_a_row
    a.shf_l_imm(68, 66, 3, Ctrl::alu_stall()); // ng * 8
    a.imad(62, 67, 68, RZ, Ctrl::stall(1));
    a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
    a.iadd64(8, 62, 8, Ctrl::addr_stall());
    a.shf_l_imm(62, 65, 3, Ctrl::alu_stall()); // a_g * 8
    a.mov_imm(63, 0, Ctrl::alu_stall());
    a.iadd64(8, 62, 8, Ctrl::addr_stall());

    // 4. Cooperative B[64, 64] pointers
    if is_m128 {
        // 256 threads -> 16 weights/thread (1 chunk!): b_row = tid >> 2 (0..63), b_c4 = tid & 3 (0..3)
        // b_g = b_c4 >> 1 (0..1), b_half = b_c4 & 1 (0..1), P1 = (b_half == 0) (kept live for whole kernel!)
        a.shf_r_u32_imm(64, 60, 2, Ctrl::stall(1)); // b_row (0..63)
        a.lop3_imm(69, 60, 3, RZ, 0xC0, Ctrl::alu_stall()); // b_c4 (0..3)
        a.shf_r_u32_imm(65, 69, 1, Ctrl::stall(1)); // b_g (0..1)
        a.lop3_imm(70, 69, 1, RZ, 0xC0, Ctrl::alu_stall()); // b_half (0..1)
        a.isetp_imm(CmpOp::Eq, false, 1, 70, 0, Ctrl::stall(1)); // P1 = (b_half == 0)

        // bdm_wr_reg_128 = b_g * 256 + b_row * 4
        a.shf_l_imm(67, 64, 2, Ctrl::alu_stall());
        a.imad_imm(bdm_wr_reg_128, 65, 256, 67, Ctrl::stall(1));

        // global_b_row = cta_n * 64 + b_row (R67)
        a.imad_imm(67, 27, 64, 64, Ctrl::alu_stall());
        if is_q8 {
            a.imad(62, 67, 22, RZ, Ctrl::stall(1));
            a.imad_hi(63, 67, 22, RZ, Ctrl::alu_stall());
            a.iadd64(4, 62, 4, Ctrl::addr_stall());
            a.shf_l_imm(62, 69, 4, Ctrl::alu_stall()); // b_c4 * 16
        } else {
            a.shf_r_u32_imm(68, 22, 1, Ctrl::alu_stall()); // K / 2
            a.imad(62, 67, 68, RZ, Ctrl::stall(1));
            a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
            a.iadd64(4, 62, 4, Ctrl::addr_stall());
            a.shf_l_imm(62, 69, 3, Ctrl::alu_stall()); // b_c4 * 8 (8B = 16 nibbles!)
        }
        a.mov_imm(63, 0, Ctrl::alu_stall());
        a.iadd64(4, 62, 4, Ctrl::addr_stall());

        // p_aux += global_b_row * (ng << aux_shift) + (is_q6 ? b_c4*4 : b_g<<aux_shift) (R6:7)
        a.shf_l_imm(68, 66, aux_shift, Ctrl::alu_stall());
        a.imad(62, 67, 68, RZ, Ctrl::stall(1));
        a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
        a.iadd64(6, 62, 6, Ctrl::addr_stall());
        if is_q6 {
            a.shf_l_imm(62, 69, 2, Ctrl::alu_stall()); // b_c4 * 4 (exact u32 of 16x2b qh!)
        } else {
            a.shf_l_imm(62, 65, aux_shift, Ctrl::alu_stall()); // b_g * 4 or 8
        }
        a.mov_imm(63, 0, Ctrl::alu_stall());
        a.iadd64(6, 62, 6, Ctrl::addr_stall());

        if is_q6 {
            // p_sc += global_b_row * (ng * 4) + b_g * 4 (R114:115)
            a.shf_l_imm(68, 66, 2, Ctrl::alu_stall());
            a.imad(62, 67, 68, RZ, Ctrl::stall(1));
            a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
            a.iadd64(114, 62, 114, Ctrl::addr_stall());
            a.shf_l_imm(62, 65, 2, Ctrl::alu_stall());
            a.mov_imm(63, 0, Ctrl::alu_stall());
            a.iadd64(114, 62, 114, Ctrl::addr_stall());
        }

        // smem_wr_b = b_smem_base + b_row * 64 + (((b_row >> 1) & 3) ^ b_c4) * 16 (R13)
        a.shf_r_u32_imm(68, 64, 1, Ctrl::alu_stall());
        a.lop3_imm(68, 68, 3, RZ, 0xC0, Ctrl::alu_stall());
        a.lop3(68, 68, 69, RZ, 0x3C, Ctrl::alu_stall());
        a.shf_l_imm(13, 64, 6, Ctrl::alu_stall());
        a.imad_imm(13, 68, 16, 13, Ctrl::alu_stall());
        a.iadd_imm(13, 13, b_smem_base, Ctrl::alu_stall());
    } else {
        // 128 threads -> 32 weights/thread (2 chunks): b_row = a_row (R64), b_g = a_g (R65)
        a.imad_imm(67, 27, 64, 64, Ctrl::alu_stall());
        if is_q8 {
            a.imad(62, 67, 22, RZ, Ctrl::stall(1));
            a.imad_hi(63, 67, 22, RZ, Ctrl::alu_stall());
            a.iadd64(4, 62, 4, Ctrl::addr_stall());
            a.shf_l_imm(62, 65, 5, Ctrl::alu_stall()); // b_g * 32
        } else {
            a.shf_r_u32_imm(68, 22, 1, Ctrl::alu_stall()); // K / 2
            a.imad(62, 67, 68, RZ, Ctrl::stall(1));
            a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
            a.iadd64(4, 62, 4, Ctrl::addr_stall());
            a.shf_l_imm(62, 65, 4, Ctrl::alu_stall()); // b_g * 16
        }
        a.mov_imm(63, 0, Ctrl::alu_stall());
        a.iadd64(4, 62, 4, Ctrl::addr_stall());

        a.shf_l_imm(68, 66, aux_shift, Ctrl::alu_stall());
        a.imad(62, 67, 68, RZ, Ctrl::stall(1));
        a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
        a.iadd64(6, 62, 6, Ctrl::addr_stall());
        a.shf_l_imm(62, 65, aux_shift, Ctrl::alu_stall());
        a.mov_imm(63, 0, Ctrl::alu_stall());
        a.iadd64(6, 62, 6, Ctrl::addr_stall());

        if is_q6 {
            a.shf_l_imm(68, 66, 2, Ctrl::alu_stall());
            a.imad(62, 67, 68, RZ, Ctrl::stall(1));
            a.imad_hi(63, 67, 68, RZ, Ctrl::alu_stall());
            a.iadd64(114, 62, 114, Ctrl::addr_stall());
            a.shf_l_imm(62, 65, 2, Ctrl::alu_stall());
            a.mov_imm(63, 0, Ctrl::alu_stall());
            a.iadd64(114, 62, 114, Ctrl::addr_stall());
        }

        // smem_wr_b0 = b_smem_base + b_row * 64 + (((b_row >> 1) & 3) ^ (b_g * 2)) * 16 (R13)
        a.shf_r_u32_imm(68, 64, 1, Ctrl::alu_stall());
        a.lop3_imm(68, 68, 3, RZ, 0xC0, Ctrl::alu_stall());
        a.shf_l_imm(69, 65, 1, Ctrl::alu_stall());
        a.lop3(68, 68, 69, RZ, 0x3C, Ctrl::alu_stall());
        a.shf_l_imm(13, 64, 6, Ctrl::alu_stall());
        a.imad_imm(13, 68, 16, 13, Ctrl::alu_stall());
        a.iadd_imm(13, 13, b_smem_base, Ctrl::alu_stall());
    }

    // 5. Warp & lane coordinates (tile_m=64: 2x2 warps; tile_m=128: 4x2 warps — IDENTICAL 32x32 output/warp!)
    a.shf_r_u32_imm(0, 60, 5, Ctrl::alu_stall()); // warp_id (0..3 or 0..7)
    a.shf_r_u32_imm(23, 0, 1, Ctrl::stall(1)); // warp_m (0..1 or 0..3)
    a.lop3_imm(24, 0, 1, RZ, 0xC0, Ctrl::stall(1)); // warp_n (0..1)
    a.lop3_imm(27, 60, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane (0..31)
    a.shf_r_u32_imm(25, 27, 2, Ctrl::stall(1)); // g (0..7)
    a.lop3_imm(26, 27, 3, RZ, 0xC0, Ctrl::alu_stall()); // t (0..3)

    // R16 = ads_smem_base + (warp_m * 32 + g) * 8 (precomputed A_ds base!)
    // R17 = bdm_smem_base + warp_n * 128 + t * 8 (precomputed B_dm base!)
    a.shf_l_imm(0, 25, 3, Ctrl::stall(1));
    a.shf_l_imm(61, 26, 3, Ctrl::alu_stall());
    a.imad_imm(16, 23, 256, 0, Ctrl::stall(1));
    a.imad_imm(17, 24, 128, 61, Ctrl::alu_stall());
    a.iadd_imm(16, 16, ads_smem_base, Ctrl::stall(1));
    a.iadd_imm(17, 17, bdm_smem_base, Ctrl::stall(1));

    // Precompute zero-bank-conflict LDSM.16.M88.4 SMEM addresses:
    //   R18/R19 = A_i8 LDSM addr for kg=0 / kg=1 (a_row=lane&15, a_hi=lane>>4; kg=1 is ^32!)
    //   R20/R21 = B_i8 LDSM addr for kg=0 / kg=1 (b_n=(lane&7)|((lane>>1)&8), b_hi=(lane>>3)&1; kg=1 is ^32!)
    a.lop3_imm(61, 27, 15, RZ, 0xC0, Ctrl::stall(1)); // a_row (0..15)
    a.shf_r_u32_imm(62, 27, 4, Ctrl::alu_stall()); // a_hi (0..1)
    a.shf_r_u32_imm(63, 61, 1, Ctrl::alu_stall());
    a.lop3_imm(63, 63, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3(63, 63, 62, RZ, 0x3C, Ctrl::alu_stall()); // swz_a
    a.shf_l_imm(64, 61, 6, Ctrl::alu_stall()); // a_row * 64
    a.imad_imm(64, 63, 16, 64, Ctrl::alu_stall());
    a.imad_imm(18, 23, 2048, 64, Ctrl::alu_stall()); // R18 = ldsm_a_kg0
    a.lop3_imm(19, 18, 32, RZ, 0x3C, Ctrl::stall(1)); // R19 = ldsm_a_kg1

    a.lop3_imm(61, 27, 7, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(62, 27, 1, Ctrl::alu_stall());
    a.lop3_imm(61, 62, 8, 61, 0xEA, Ctrl::alu_stall()); // b_n = (lane&7) | ((lane>>1)&8)
    a.shf_r_u32_imm(62, 27, 3, Ctrl::alu_stall());
    a.lop3_imm(62, 62, 1, RZ, 0xC0, Ctrl::alu_stall()); // b_hi = (lane>>3)&1
    a.shf_r_u32_imm(63, 61, 1, Ctrl::alu_stall());
    a.lop3_imm(63, 63, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3(63, 63, 62, RZ, 0x3C, Ctrl::alu_stall()); // swz_b
    a.shf_l_imm(64, 61, 6, Ctrl::alu_stall()); // b_n * 64
    a.imad_imm(64, 63, 16, 64, Ctrl::alu_stall());
    a.imad_imm(20, 24, 2048, 64, Ctrl::alu_stall());
    a.iadd_imm(20, 20, b_smem_base, Ctrl::alu_stall()); // R20 = ldsm_b_kg0
    a.lop3_imm(21, 20, 32, RZ, 0x3C, Ctrl::stall(1)); // R21 = ldsm_b_kg1

    // R22 = k_iters = K >> 6, R10 = smem_wr_base = 0, R11 = smem_rd_base = 0
    a.shf_r_u32_imm(22, 22, 6, Ctrl::stall(1));
    a.mov_imm(10, 0, Ctrl::stall(1));
    a.mov_imm(11, 0, Ctrl::alu_stall().wait_bar(0));

    // Helper: issue async global prefetches for next K=64 tile (bars 1 & 2, dst R104..122)
    let emit_prefetch = |a: &mut Sm120Asm| {
        a.ldg(MemWidth::B128, 104, 2, desc_ur, 0, Ctrl::stall(1).wr(1)); // pf_a0
        a.ldg(MemWidth::B128, 108, 14, desc_ur, 0, Ctrl::stall(1).wr(1)); // pf_a1
        a.ldg(MemWidth::B64, 112, 8, desc_ur, 0, Ctrl::stall(1).wr(1)); // pf_ads
        if is_m128 {
            match qkind {
                ImmaQuantKind::Q4G32 => {
                    a.ldg(MemWidth::B64, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2)); // 16 nibbles!
                    a.ldg_p(Pred::P(1), MemWidth::B32, 120, 6, desc_ur, 0, Ctrl::stall(2).wr(2)); // dm
                }
                ImmaQuantKind::Q5G32 => {
                    a.ldg(MemWidth::B64, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2)); // 16 nibbles!
                    a.ldg(MemWidth::B64, 120, 6, desc_ur, 0, Ctrl::stall(2).wr(2)); // (dm, qh32)
                }
                ImmaQuantKind::Q6G16 => {
                    a.ldg(MemWidth::B64, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2)); // 16 nibbles!
                    a.ldg(MemWidth::B32, 120, 6, desc_ur, 0, Ctrl::stall(1).wr(2)); // 16x2b qh!
                    a.ldg_p(Pred::P(1), MemWidth::B32, 122, 114, desc_ur, 0, Ctrl::stall(2).wr(2)); // sc32
                }
                ImmaQuantKind::Q8G32 => {
                    a.ldg(MemWidth::B128, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2)); // 16 i8!
                    a.ldg_p(Pred::P(1), MemWidth::B32, 115, 6, desc_ur, 0, Ctrl::stall(2).wr(2)); // f32 scale
                }
            }
        } else {
            a.ldg(MemWidth::B128, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2)); // pf_qs (32 nibbles or lo 16B i8)
            match qkind {
                ImmaQuantKind::Q4G32 => {
                    a.ldg(MemWidth::B32, 120, 6, desc_ur, 0, Ctrl::stall(2).wr(2)); // dm
                }
                ImmaQuantKind::Q5G32 => {
                    a.ldg(MemWidth::B64, 120, 6, desc_ur, 0, Ctrl::stall(2).wr(2)); // (dm, qh)
                }
                ImmaQuantKind::Q6G16 => {
                    a.ldg(MemWidth::B64, 120, 6, desc_ur, 0, Ctrl::stall(1).wr(2)); // qh64
                    a.ldg(MemWidth::B32, 122, 114, desc_ur, 0, Ctrl::stall(2).wr(2)); // sc32
                }
                ImmaQuantKind::Q8G32 => {
                    a.ldg(MemWidth::B128, 120, 4, desc_ur, 16, Ctrl::stall(1).wr(2)); // pf_qs1 (hi 16B i8)
                    a.ldg(MemWidth::B32, 115, 6, desc_ur, 0, Ctrl::stall(2).wr(2)); // pf_s (f32 scale)
                }
            }
        }
    };

    // Helper: unpack 16 quantized B weights in `(w0, w1)` -> 16 i8 bytes in `out_base..out_base+4` and STS.128!
    // Uses scratch regs `R61..64` (plus `R72..75` for Q6G16). `out_base` is `68` (or `72` for Q4/Q5 chunk 1!).
    let emit_unpack_16_b = |a: &mut Sm120Asm,
                            w0: u8,
                            w1: u8,
                            qh_src: u8,
                            q5_shift: u32,
                            dst_addr: u8,
                            out_base: u8,
                            wait_prev_sts: bool| {
        // Base 4-bit nibble -> i8 unpack (16 weights -> out_base..out_base+4):
        a.lop3_imm(61, w0, 0x0F0F_0F0F, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(62, w0, 4, Ctrl::stall(1));
        a.lop3_imm(63, w1, 0x0F0F_0F0F, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(64, w1, 4, Ctrl::stall(3));
        a.lop3_imm(62, 62, 0x0F0F_0F0F, RZ, 0xC0, Ctrl::stall(1));
        a.lop3_imm(64, 64, 0x0F0F_0F0F, RZ, 0xC0, Ctrl::stall(3));
        let c_p0 = if wait_prev_sts { Ctrl::stall(1).wait_bar(0) } else { Ctrl::stall(1) };
        a.prmt(out_base, 61, 0x5140, 62, c_p0);
        a.prmt(out_base + 1, 61, 0x7362, 62, Ctrl::stall(1));
        a.prmt(out_base + 2, 63, 0x5140, 64, Ctrl::stall(1));
        a.prmt(out_base + 3, 63, 0x7362, 64, Ctrl::stall(if qkind == ImmaQuantKind::Q4G32 { 6 } else { 3 }));

        match qkind {
            ImmaQuantKind::Q4G32 | ImmaQuantKind::Q8G32 => {}
            ImmaQuantKind::Q5G32 => {
                // Inject 16 high bits from `qh_src` starting at bit `q5_shift` (0 or 16) in parallel across 4 regs!
                if q5_shift == 0 {
                    a.lop3_imm(61, qh_src, 0xF, RZ, 0xC0, Ctrl::stall(1));
                } else {
                    a.shf_r_u32_imm(61, qh_src, q5_shift, Ctrl::stall(1));
                }
                a.shf_r_u32_imm(62, qh_src, q5_shift + 4, Ctrl::stall(1));
                a.shf_r_u32_imm(63, qh_src, q5_shift + 8, Ctrl::stall(1));
                a.shf_r_u32_imm(64, qh_src, q5_shift + 12, Ctrl::stall(3));
                if q5_shift != 0 {
                    a.lop3_imm(61, 61, 0xF, RZ, 0xC0, Ctrl::stall(1));
                }
                a.lop3_imm(62, 62, 0xF, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(63, 63, 0xF, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(64, 64, 0xF, RZ, 0xC0, Ctrl::stall(3));
                a.imad_imm(61, 61, 0x0204_0810, RZ, Ctrl::stall(1));
                a.imad_imm(62, 62, 0x0204_0810, RZ, Ctrl::stall(1));
                a.imad_imm(63, 63, 0x0204_0810, RZ, Ctrl::stall(1));
                a.imad_imm(64, 64, 0x0204_0810, RZ, Ctrl::stall(3));
                a.lop3_imm(out_base, 61, 0x1010_1010, out_base, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 1, 62, 0x1010_1010, out_base + 1, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 2, 63, 0x1010_1010, out_base + 2, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 3, 64, 0x1010_1010, out_base + 3, 0xEA, Ctrl::alu_stall());
            }
            ImmaQuantKind::Q6G16 => {
                // 4-way vectorized 16x2-bit high-bit extraction from `qh_src` into bits [5:4] of out_base..+4!
                a.lop3_imm(61, qh_src, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.shf_r_u32_imm(62, qh_src, 8, Ctrl::stall(1));
                a.shf_r_u32_imm(63, qh_src, 16, Ctrl::stall(1));
                a.shf_r_u32_imm(64, qh_src, 24, Ctrl::stall(1));
                a.shf_r_u32_imm(72, qh_src, 4, Ctrl::stall(1));
                a.shf_r_u32_imm(73, qh_src, 12, Ctrl::stall(1));
                a.shf_r_u32_imm(74, qh_src, 20, Ctrl::stall(1));
                a.shf_r_u32_imm(75, qh_src, 28, Ctrl::stall(1));
                a.lop3_imm(62, 62, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(63, 63, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(64, 64, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(72, 72, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(73, 73, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.lop3_imm(74, 74, 0x0F, RZ, 0xC0, Ctrl::stall(1));
                a.imad_imm(61, 61, 0x0000_0410, RZ, Ctrl::stall(1));
                a.imad_imm(62, 62, 0x0000_0410, RZ, Ctrl::stall(1));
                a.imad_imm(63, 63, 0x0000_0410, RZ, Ctrl::stall(1));
                a.imad_imm(64, 64, 0x0000_0410, RZ, Ctrl::stall(1));
                a.imad_imm(72, 72, 0x0410_0000, RZ, Ctrl::stall(1));
                a.imad_imm(73, 73, 0x0410_0000, RZ, Ctrl::stall(1));
                a.imad_imm(74, 74, 0x0410_0000, RZ, Ctrl::stall(1));
                a.imad_imm(75, 75, 0x0410_0000, RZ, Ctrl::stall(3));
                a.lop3(61, 61, 72, RZ, 0xFC, Ctrl::stall(1));
                a.lop3(62, 62, 73, RZ, 0xFC, Ctrl::stall(1));
                a.lop3(63, 63, 74, RZ, 0xFC, Ctrl::stall(1));
                a.lop3(64, 64, 75, RZ, 0xFC, Ctrl::stall(3));
                a.lop3_imm(out_base, 61, 0x3030_3030, out_base, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 1, 62, 0x3030_3030, out_base + 1, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 2, 63, 0x3030_3030, out_base + 2, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 3, 64, 0x3030_3030, out_base + 3, 0xEA, Ctrl::stall(3));
                // Vectorized u6 -> s6 (-32) across all 4 regs in parallel (exact 6-cyc spacing!)
                a.lop3_imm(61, out_base, 0x2020_2020, RZ, 0x0C, Ctrl::stall(1));
                a.lop3_imm(62, out_base + 1, 0x2020_2020, RZ, 0x0C, Ctrl::stall(1));
                a.lop3_imm(63, out_base + 2, 0x2020_2020, RZ, 0x0C, Ctrl::stall(1));
                a.lop3_imm(64, out_base + 3, 0x2020_2020, RZ, 0x0C, Ctrl::stall(3));
                a.imad_imm(61, 61, 7, RZ, Ctrl::stall(1));
                a.imad_imm(62, 62, 7, RZ, Ctrl::stall(1));
                a.imad_imm(63, 63, 7, RZ, Ctrl::stall(1));
                a.imad_imm(64, 64, 7, RZ, Ctrl::stall(3));
                a.lop3_imm(out_base, out_base, 0x1F1F_1F1F, 61, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 1, out_base + 1, 0x1F1F_1F1F, 62, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 2, out_base + 2, 0x1F1F_1F1F, 63, 0xEA, Ctrl::stall(1));
                a.lop3_imm(out_base + 3, out_base + 3, 0x1F1F_1F1F, 64, 0xEA, Ctrl::alu_stall());
            }
        }
        a.sts(MemWidth::B128, dst_addr, out_base, 0, Ctrl::stall(2).rd(0));
    };

    // Helper: store prefetched A_i8 + A_ds, unpack quantized B weights -> i8 bytes (ZERO FLOAT!),
    // store B_i8 + B_dm into wr_buf (R10), advance global pointers, BAR.SYNC!
    let emit_store_a_and_unpack_b = |a: &mut Sm120Asm| {
        // Store A_i8 + A_ds into wr_buf (R10)
        a.iadd(0, 12, 10, Ctrl::stall(1).wait_bar(0));
        a.iadd(27, ads_wr_reg, 10, Ctrl::alu_stall());
        a.sts(MemWidth::B128, 0, 104, 0, Ctrl::stall(1).wait_bar(1).rd(0));
        a.sts(MemWidth::B128, 0, 108, a_half_smem, Ctrl::stall(1).rd(0));
        a.sts(MemWidth::B64, 27, 112, ads_smem_base, Ctrl::stall(1).rd(0));

        // B_dm write addr (R60) + B_i8 write addrs (R78, and R79 for tile_m==64)
        let dm_reg = if is_q6 { 122u8 } else if is_q8 { 115u8 } else { 120u8 };
        if is_m128 {
            a.iadd(60, bdm_wr_reg_128, 10, Ctrl::stall(1));
            a.iadd(78, 13, 10, Ctrl::alu_stall());
            a.sts_p(Pred::P(1), MemWidth::B32, 60, dm_reg, bdm_smem_base, Ctrl::stall(1).wait_bar(2).rd(0));
            if is_q8 {
                a.sts(MemWidth::B128, 78, 116, 0, Ctrl::stall(2).rd(0));
            } else if qkind == ImmaQuantKind::Q5G32 {
                a.shf_r_u32_imm(65, 121, 16, Ctrl::alu_stall());
                a.sel(65, 121, 65, 1, false, Ctrl::alu_stall());
                emit_unpack_16_b(a, 116, 117, 65, 0, 78, 68, false);
            } else {
                emit_unpack_16_b(a, 116, 117, 120, 0, 78, 68, false);
            }
        } else {
            a.shf_r_u32_imm(60, ads_wr_reg, 1, Ctrl::stall(1));
            a.iadd(78, 13, 10, Ctrl::stall(1));
            a.lop3_imm(79, 13, 16, RZ, 0x3C, Ctrl::alu_stall());
            a.iadd(60, 60, 10, Ctrl::stall(1));
            a.iadd(79, 79, 10, Ctrl::alu_stall());
            a.sts(MemWidth::B32, 60, dm_reg, bdm_smem_base, Ctrl::stall(1).wait_bar(2).rd(0));
            if is_q8 {
                a.sts(MemWidth::B128, 78, 116, 0, Ctrl::stall(1).rd(0));
                a.sts(MemWidth::B128, 79, 120, 0, Ctrl::stall(2).rd(0));
            } else {
                for chunk in 0..2usize {
                    let w0 = 116 + (chunk as u8) * 2;
                    let w1 = w0 + 1;
                    let qh_src = if is_q6 { 120 + (chunk as u8) } else { 121 };
                    let dst_addr = if chunk == 0 { 78u8 } else { 79u8 };
                    let out_base = if chunk == 1 && !is_q6 { 72u8 } else { 68u8 };
                    let wait_prev = chunk == 1 && is_q6;
                    emit_unpack_16_b(a, w0, w1, qh_src, (chunk * 16) as u32, dst_addr, out_base, wait_prev);
                }
            }
        }

        // Advance global pointers by K=64 tile stride (bars 1 & 2 consumed; bar 0 ensures STS done)
        a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
        a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
        a.iadd64_imm(8, 8, 16, Ctrl::stall(1));
        a.iadd64_imm(4, 4, if is_q8 { 64 } else { 32 }, Ctrl::stall(1));
        match qkind {
            ImmaQuantKind::Q4G32 | ImmaQuantKind::Q8G32 => a.iadd64_imm(6, 6, 8, Ctrl::addr_stall()),
            ImmaQuantKind::Q5G32 => a.iadd64_imm(6, 6, 16, Ctrl::addr_stall()),
            ImmaQuantKind::Q6G16 => {
                a.iadd64_imm(6, 6, 16, Ctrl::stall(1));
                a.iadd64_imm(114, 114, 8, Ctrl::addr_stall());
            }
        }
        a.bar_sync(Ctrl::stall(6));
    };

    // Helper: emit LDSM.16.M88.4 + IMMA.16832.S8.S8 + I2FP FP32 scaling for BOTH K=32 groups (`kg = 0..2`)!
    // - `4 x LDSM.16.M88.4` replaces `16 x LDS.32` (-24 MIO ops & -34 instructions per K=64 tile!).
    // - Touches ONLY R0, R1, R27, R28..103 (R104..123 untouched for global prefetch!).
    let emit_k64_imma_scale = |a: &mut Sm120Asm| {
        let loop_kg = is_q6;
        let kg_iters = if loop_kg { 1usize } else { 2usize };
        let mut l_kg = 0usize;
        if loop_kg {
            a.mov_imm(1, 0, Ctrl::alu_stall()); // kg = 0
            l_kg = a.new_label();
            a.bind_label(l_kg);
            a.isetp_imm(CmpOp::Eq, false, 2, 1, 0, Ctrl::pred_stall()); // P2 = (kg == 0)
            a.sel(60, 20, 21, 2, false, Ctrl::stall(1)); // ldsm_b
            a.sel(61, 18, 19, 2, false, Ctrl::alu_stall()); // ldsm_a
        }

        for kg in 0..kg_iters {
            let (ldsm_b_reg, ldsm_a_reg) = if loop_kg {
                (60u8, 61u8)
            } else if kg == 0 {
                (20u8, 18u8)
            } else {
                (21u8, 19u8)
            };
            let ads_off = (kg as i32) * ads_kg_stride;
            let bdm_off = (kg as i32) * bdm_kg_stride;

            // Compute disjoint SMEM addrs for B_i8 (R0), A_i8 (R27), B_dm (R100), A_ds (R101)
            a.iadd(0, 11, ldsm_b_reg, Ctrl::stall(1));
            a.iadd(27, 11, ldsm_a_reg, Ctrl::stall(1));
            if loop_kg {
                a.imad_imm(100, 1, bdm_kg_stride as u32, 17, Ctrl::stall(1));
                a.imad_imm(101, 1, ads_kg_stride as u32, 16, Ctrl::alu_stall());
                a.ldsm(LdsmMode::M88x4, 60, 0, URZ, 0, Ctrl::stall(1).wr(3));
                a.ldsm(LdsmMode::M88x4, 64, 0, URZ, 1024, Ctrl::stall(1).wr(3));
                a.ldsm(LdsmMode::M88x4, 68, 27, URZ, 0, Ctrl::stall(1).wr(5));
                a.ldsm(LdsmMode::M88x4, 72, 27, URZ, 1024, Ctrl::stall(1).wr(5));
                a.iadd(100, 100, 11, Ctrl::stall(1));
                a.iadd(101, 101, 11, Ctrl::alu_stall());
            } else {
                a.iadd(100, 11, 17, Ctrl::stall(1));
                a.iadd(101, 11, 16, Ctrl::alu_stall());
                a.ldsm(LdsmMode::M88x4, 60, 0, URZ, 0, Ctrl::stall(1).wr(3));
                a.ldsm(LdsmMode::M88x4, 64, 0, URZ, 1024, Ctrl::stall(1).wr(3));
                a.ldsm(LdsmMode::M88x4, 68, 27, URZ, 0, Ctrl::stall(1).wr(5));
                a.ldsm(LdsmMode::M88x4, 72, 27, URZ, 1024, Ctrl::stall(1).wr(5));
            }

            for ni in 0..4usize {
                let dm_reg = 84 + (ni as u8) * 2;
                let off = bdm_off + (ni as i32) * 32;
                a.lds(MemWidth::B64, dm_reg, 100, off, Ctrl::stall(1).wr(4));
            }
            for k in 0..4usize {
                let rd = 76 + (k as u8) * 2;
                let off = ads_off + (k as i32) * 64;
                // Q6 has NO -sum_x term -> load ONLY x_d (LDS.32), leaving R77, R79, R81, R83 FREE!
                let w = if is_q6 { MemWidth::B32 } else { MemWidth::B64 };
                a.lds(w, rd, 101, off, Ctrl::stall(if k == 3 { 2 } else { 1 }).wr(4));
            }

            if !is_q6 {
                // Continuous 8-step ping-pong IMMA pipeline with hardware I2FP + FMUL!
                a.imma_16832_s8(92, 68, 60, RZ, Ctrl::stall(2).wait_bar(3).wait_bar(5));
                for step in 0..8usize {
                    let ni = step / 2;
                    let mi = step % 2;
                    let tmp = if step % 2 == 0 { 92u8 } else { 96u8 };
                    let nxt_tmp = if step % 2 == 0 { 96u8 } else { 92u8 };
                    let acc = 28 + ((mi * 4 + ni) as u8) * 4;
                    let xd0 = 76 + (mi as u8) * 4;
                    let xd1 = xd0 + 2;
                    let dm0 = 84 + (ni as u8) * 2;
                    let dm1 = dm0 + 1;

                    // Launch next IMMA immediately so its entire latency overlaps this step!
                    if step + 1 < 8 {
                        let nxt_ni = (step + 1) / 2;
                        let nxt_mi = (step + 1) % 2;
                        let nxt_a = if nxt_mi == 0 { 68u8 } else { 72u8 };
                        let nxt_b = 60 + (nxt_ni as u8) * 2;
                        a.imma_16832_s8(nxt_tmp, nxt_a, nxt_b, RZ, Ctrl::stall(1));
                    }

                    if is_q8 {
                        if step == 0 {
                            a.nop(Ctrl::stall(11).wait_bar(4));
                            a.nop(Ctrl::stall(11));
                        }
                        a.i2fp_s32(tmp, tmp, Ctrl::stall(1));
                        a.fmul(0, xd0, dm0, Ctrl::stall(1));
                        a.i2fp_s32(tmp + 1, tmp + 1, Ctrl::stall(1));
                        a.fmul(27, xd0, dm1, Ctrl::stall(1));
                        a.i2fp_s32(tmp + 2, tmp + 2, Ctrl::stall(1));
                        a.fmul(101, xd1, dm0, Ctrl::stall(1));
                        a.i2fp_s32(tmp + 3, tmp + 3, Ctrl::stall(1));
                        a.fmul(103, xd1, dm1, Ctrl::stall(3));
                    } else {
                        if mi == 0 {
                            let acc_m1 = 28 + ((4 + ni) as u8) * 4;
                            let c0 = if step == 0 { Ctrl::stall(1).wait_bar(4) } else { Ctrl::stall(1) };
                            a.shf_l_imm(100, dm0, 16, c0); // wd0 (kept live for mi=1!)
                            a.lop3_imm(101, dm0, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1)); // wm0
                            a.shf_l_imm(102, dm1, 16, Ctrl::stall(1)); // wd1 (kept live for mi=1!)
                            a.lop3_imm(103, dm1, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(3)); // wm1
                            a.ffma(acc, 101, 77, acc, Ctrl::stall(1));
                            a.ffma(acc + 1, 103, 77, acc + 1, Ctrl::stall(1));
                            a.ffma(acc + 2, 101, 79, acc + 2, Ctrl::stall(1));
                            a.ffma(acc + 3, 103, 79, acc + 3, Ctrl::stall(1));
                            a.ffma(acc_m1, 101, 81, acc_m1, Ctrl::stall(1));
                            a.ffma(acc_m1 + 1, 103, 81, acc_m1 + 1, Ctrl::stall(1));
                            a.ffma(acc_m1 + 2, 101, 83, acc_m1 + 2, Ctrl::stall(1));
                            a.ffma(acc_m1 + 3, 103, 83, acc_m1 + 3, Ctrl::stall(if step == 0 { 6 } else { 1 }));
                        }
                        a.i2fp_s32(tmp, tmp, Ctrl::stall(1));
                        a.fmul(0, xd0, 100, Ctrl::stall(1));
                        a.i2fp_s32(tmp + 1, tmp + 1, Ctrl::stall(1));
                        a.fmul(27, xd0, 102, Ctrl::stall(1));
                        a.i2fp_s32(tmp + 2, tmp + 2, Ctrl::stall(1));
                        a.fmul(101, xd1, 100, Ctrl::stall(1));
                        a.i2fp_s32(tmp + 3, tmp + 3, Ctrl::stall(1));
                        a.fmul(103, xd1, 102, Ctrl::stall(3));
                    }

                    a.ffma(acc, tmp, 0, acc, Ctrl::stall(1));
                    a.ffma(acc + 1, tmp + 1, 27, acc + 1, Ctrl::stall(1));
                    a.ffma(acc + 2, tmp + 2, 101, acc + 2, Ctrl::stall(1));
                    a.ffma(acc + 3, tmp + 3, 103, acc + 3, Ctrl::stall(if is_q8 { 6 } else { 1 }));
                }
            } else {
                // Q6G16: Continuous 16-step I2FP ping-pong IMMA pipeline (-128 insns/tile!)
                a.mov_reg(102, 60, Ctrl::stall(1).wait_bar(3).wait_bar(5));
                a.mov_imm(103, 0, Ctrl::alu_stall());
                a.imma_16832_s8(92, 68, 102, RZ, Ctrl::stall(2)); // step 0 IMMA starts while bar 4 returns!
                for step in 0..16usize {
                    let grp = step / 2; // 0..7
                    let ni = grp / 2; // 0..3
                    let mi = step % 2; // 0..1
                    let tmp = if step % 2 == 0 { 92u8 } else { 96u8 };
                    let nxt_tmp = if step % 2 == 0 { 96u8 } else { 92u8 };
                    let acc = 28 + ((mi * 4 + ni) as u8) * 4;
                    let xd0 = 76 + (mi as u8) * 4;
                    let xd1 = xd0 + 2;

                    if step + 1 < 16 {
                        let nxt_grp = (step + 1) / 2;
                        let nxt_half = nxt_grp % 2;
                        let nxt_mi = (step + 1) % 2;
                        let nxt_a = if nxt_mi == 0 { 68u8 } else { 72u8 };
                        let nxt_b = if nxt_half == 0 { 102u8 } else { 100u8 };
                        a.imma_16832_s8(nxt_tmp, nxt_a, nxt_b, RZ, Ctrl::stall(1));
                    }

                    if step == 0 {
                        a.shf_l_imm(77, 84, 16, Ctrl::stall(1).wait_bar(4));
                        a.shf_l_imm(79, 85, 16, Ctrl::stall(11));
                        a.nop(Ctrl::stall(6));
                    }

                    a.i2fp_s32(tmp, tmp, Ctrl::stall(1));
                    a.fmul(0, xd0, 77, Ctrl::stall(1));
                    a.i2fp_s32(tmp + 1, tmp + 1, Ctrl::stall(1));
                    a.fmul(27, xd0, 79, Ctrl::stall(1));
                    a.i2fp_s32(tmp + 2, tmp + 2, Ctrl::stall(1));
                    a.fmul(81, xd1, 77, Ctrl::stall(1));
                    a.i2fp_s32(tmp + 3, tmp + 3, Ctrl::stall(1));
                    if mi == 0 && grp + 1 < 8 {
                        let ng_ni = (grp + 1) / 2;
                        let ng_half = (grp + 1) % 2;
                        let nb_reg = 60 + (ng_ni as u8) * 2;
                        a.fmul(83, xd1, 79, Ctrl::stall(1));
                        if ng_half == 0 {
                            a.mov_reg(102, nb_reg, Ctrl::stall(1));
                            a.mov_imm(103, 0, Ctrl::stall(1));
                        } else {
                            a.mov_imm(100, 0, Ctrl::stall(1));
                            a.mov_reg(101, nb_reg + 1, Ctrl::stall(1));
                        }
                    } else if mi == 1 && grp + 1 < 8 {
                        let ng_ni = (grp + 1) / 2;
                        let ng_half = (grp + 1) % 2;
                        let nsc0 = 84 + (ng_ni as u8) * 2;
                        let nsc1 = nsc0 + 1;
                        a.fmul(83, xd1, 79, Ctrl::stall(1));
                        if ng_half == 0 {
                            a.shf_l_imm(77, nsc0, 16, Ctrl::stall(1));
                            a.shf_l_imm(79, nsc1, 16, Ctrl::stall(1));
                        } else {
                            a.lop3_imm(77, nsc0, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1));
                            a.lop3_imm(79, nsc1, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1));
                        }
                    } else {
                        a.fmul(83, xd1, 79, Ctrl::stall(3));
                    }

                    a.ffma(acc, tmp, 0, acc, Ctrl::stall(1));
                    a.ffma(acc + 1, tmp + 1, 27, acc + 1, Ctrl::stall(1));
                    a.ffma(acc + 2, tmp + 2, 81, acc + 2, Ctrl::stall(1));
                    a.ffma(acc + 3, tmp + 3, 83, acc + 3, Ctrl::stall(4));
                }
            }
        }

        if loop_kg {
            // Loop once for kg = 1 (P2 was true when kg == 0; alu_stall ensures R1=1 commits before taken BRA!)
            a.mov_imm(1, 1, Ctrl::alu_stall());
            a.bra_p(Pred::P(2), l_kg, Ctrl::stall(5));
        }
    };

    // 6. PROLOGUE: Load tile 0 into buf 0
    emit_prefetch(&mut a);
    emit_store_a_and_unpack_b(&mut a);
    a.mov_imm(10, stage_stride as u32, Ctrl::stall(1)); // smem_wr_base = stage_stride
    a.iadd_imm(22, 22, -1, Ctrl::alu_stall());

    // 7. MAIN DOUBLE-BUFFERED K=64 LOOP (1 BAR.SYNC PER 64 K-ELEMENTS!)
    let l_loop = a.new_label();
    let l_compute = a.new_label();
    let l_done = a.new_label();

    a.bind_label(l_loop);
    a.isetp_imm(CmpOp::Ne, false, 0, 22, 0, Ctrl::pred_stall());
    a.bra_p(Pred::NotP(0), l_compute, Ctrl::stall(5));
    emit_prefetch(&mut a);

    a.bind_label(l_compute);
    emit_k64_imma_scale(&mut a);
    a.bra_p(Pred::NotP(0), l_done, Ctrl::stall(5));
    emit_store_a_and_unpack_b(&mut a);
    a.lop3_imm(10, 10, stage_stride as u32, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(11, 11, stage_stride as u32, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(22, 22, -1, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    a.nop(Ctrl::stall(6));

    // 8. EPILOGUE: Store tile_m x 64 FP32 output tile!
    let (pc_off, n_off) = if is_q6 { (40u32, 48u32) } else { (32u32, 40u32) };
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + pc_off, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + n_off, Ctrl::stall(1).wr(1));
    a.s2r(0, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_n

    a.imad_imm(12, 0, tile_m as u32, 25, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(12, 23, 32, 12, Ctrl::alu_stall());
    a.imad_imm(13, 27, 64, RZ, Ctrl::alu_stall());
    a.imad_imm(13, 24, 32, 13, Ctrl::alu_stall());
    a.imad_imm(13, 26, 2, 13, Ctrl::alu_stall());

    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall().wait_bar(1)); // N * 4
    a.imad_imm(6, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(7, 14, 8, RZ, Ctrl::alu_stall()); // R6:7 = 8 * N * 4

    a.imad(10, 12, 14, RZ, Ctrl::stall(1));
    a.imad_hi(11, 12, 14, RZ, Ctrl::alu_stall());
    a.iadd64(4, 10, 2, Ctrl::addr_stall());
    a.shf_l_imm(10, 13, 2, Ctrl::alu_stall());
    a.mov_imm(11, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 10, Ctrl::addr_stall());

    for mi in 0..2usize {
        a.iadd64(10, 4, 6, Ctrl::addr_stall());
        for ni in 0..4usize {
            let acc = 28 + ((mi * 4 + ni) as u8) * 4;
            let col_off = (ni as i32) * 32;
            a.stg(MemWidth::B64, 4, acc, desc_ur, col_off, Ctrl::stall(2).rd(0));
            a.stg(MemWidth::B64, 10, acc + 2, desc_ur, col_off, Ctrl::stall(2).rd(1));
        }
        if mi == 0 {
            a.iadd64(4, 10, 6, Ctrl::addr_stall().wait_bar(0).wait_bar(1));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match (tile_m, qkind) {
        (64, ImmaQuantKind::Q4G32) => "gemm_64x64x64_q4g32_imma_s8_sm120",
        (64, ImmaQuantKind::Q5G32) => "gemm_64x64x64_q5g32_imma_s8_sm120",
        (64, ImmaQuantKind::Q6G16) => "gemm_64x64x64_q6g16_imma_s8_sm120",
        (64, ImmaQuantKind::Q8G32) => "gemm_64x64x64_q8g32_imma_s8_sm120",
        (128, ImmaQuantKind::Q4G32) => "gemm_128x64x64_q4g32_imma_s8_sm120",
        (128, ImmaQuantKind::Q5G32) => "gemm_128x64x64_q5g32_imma_s8_sm120",
        (128, ImmaQuantKind::Q6G16) => "gemm_128x64x64_q6g16_imma_s8_sm120",
        (128, ImmaQuantKind::Q8G32) => "gemm_128x64x64_q8g32_imma_s8_sm120",
        _ => unreachable!(),
    };

    GeneratedKernelSm120 {
        name: name.into(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes,
        block_x,
    }
}

/// Fused `64x64x64` `Q4_G32 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (292 TOP/s pipe!).
pub fn emit_gemm_64x64x64_q4g32_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(64, ImmaQuantKind::Q4G32)
}

/// Fused `64x64x64` `Q5_G32 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (292 TOP/s pipe!).
pub fn emit_gemm_64x64x64_q5g32_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(64, ImmaQuantKind::Q5G32)
}

/// Fused `64x64x64` `Q6_G16 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (292 TOP/s pipe!).
pub fn emit_gemm_64x64x64_q6g16_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(64, ImmaQuantKind::Q6G16)
}

/// Fused `64x64x64` `Q8_G32 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (zero unpack!).
pub fn emit_gemm_64x64x64_q8g32_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(64, ImmaQuantKind::Q8G32)
}

/// Fused `128x64x64` `Q4_G32 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (2x weight reuse, 16 weights/thread!).
pub fn emit_gemm_128x64x64_q4g32_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(128, ImmaQuantKind::Q4G32)
}

/// Fused `128x64x64` `Q5_G32 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (2x weight reuse, 16 weights/thread!).
pub fn emit_gemm_128x64x64_q5g32_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(128, ImmaQuantKind::Q5G32)
}

/// Fused `128x64x64` `Q6_G16 x Q8_1 -> IMMA.16832.S8.S8` INT8 Tensor Core prefill GEMM (2x weight reuse, 16 weights/thread!).
pub fn emit_gemm_128x64x64_q6g16_imma_s8_sm120() -> GeneratedKernelSm120 {
    emit_gemm_imma_s8_sm120(128, ImmaQuantKind::Q6G16)
}

// =============================================================================
// Fused M=1 Q4_G32 Gate||Up + SiLU(gate)*up GEMV (Saves 32 Launches + 3.1 MiB/tok!)
// =============================================================================

/// Fused `M=1` `Q4_G32_BF16` FFN `gate||up` GEMV + `SiLU(gate) * up`:
/// reads packed `w_ffn_gate_up` (`[2*inter, K]`, `gate` in `[0..inter]`, `up` in `[inter..2*inter]`),
/// shares one 144B-padded SMEM `x` tile across BOTH `gate` and `up` rows per warp, and writes
/// `y[n] = SiLU(gate[n]) * up[n]` directly to `va_ffn_act[inter]`!
///
/// Grid: `((inter + 7) / 8, 1, 1)`, Block: `(256, 1, 1)`, `smem = 4608 B`, `regs = 64`.
/// Params (40 bytes): `[p_qs: u64, p_dm: u64, p_x: u64, p_y: u64, inter: u32, K: u32]`.
pub fn emit_gemv_q4g32_swiglu_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qs_g, R4:5=p_dm_g, R6:7=p_x, R8:9=p_y, R10=inter (-> g_tid), R11=K (-> ng)
    // R44:45=p_qs_u, R46:47=p_dm_u
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // inter
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R14, lane=R15, row=R16; P1 = (row < inter); safe_row = min(row, inter - 1) (R22)
    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall()); // safe_row (0..inter-1)
    a.iadd(54, 22, 10, Ctrl::stall(1)); // safe_row_up = safe_row + inter (R54)

    // Cooperative x-tile metadata: R10 = tid >> 3, R14 = (tid>>3)*144 + (tid&7)*16, R43 = lane * 144
    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall());
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1));
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall());

    // p_x_coop = p_x + tid * 16 (R6:7)
    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    // ng = K >> 5 (R11), row_qs_bytes = K >> 1 (R17)
    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall());

    // Gate & Up p_qs pointers (R2:3 = gate, R44:45 = up)
    a.shf_l_imm(48, 15, 4, Ctrl::stall(1)); // lane * 16
    a.mov_imm(49, 0, Ctrl::alu_stall());
    a.imad(18, 54, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 54, 17, RZ, Ctrl::alu_stall());
    a.iadd64(44, 2, 18, Ctrl::addr_stall());
    a.iadd64(44, 44, 48, Ctrl::addr_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.iadd64(2, 2, 48, Ctrl::addr_stall());

    // Gate & Up p_dm pointers (R4:5 = gate, R46:47 = up)
    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall()); // ng * 4
    a.shf_l_imm(48, 15, 2, Ctrl::stall(1)); // lane * 4
    a.mov_imm(49, 0, Ctrl::alu_stall());
    a.imad(18, 54, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 54, 17, RZ, Ctrl::alu_stall());
    a.iadd64(46, 4, 18, Ctrl::addr_stall());
    a.iadd64(46, 46, 48, Ctrl::addr_stall());
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.iadd64(4, 4, 48, Ctrl::addr_stall());

    // R17 = g_base = 0, R20 = acc_g = 0, R21 = acc_u = 0, R12 = 16.0f (0x4180_0000)
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4180_0000, Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1)); // P0 = x in bounds
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall()); // P2 = qs/dm in bounds

    // Overlap x cooperative LDG with BOTH gate & up weight LDGs!
    a.ldg_p(Pred::P(0), MemWidth::B128, 28, 6, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3)); // qs_g
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 4, desc_ur, 0, Ctrl::stall(1).wr(5)); // dm_g
    a.ldg_p(Pred::P(2), MemWidth::B128, 48, 44, desc_ur, 0, Ctrl::stall(1).wr(4)); // qs_u
    a.ldg_p(Pred::P(2), MemWidth::B32, 52, 46, desc_ur, 0, Ctrl::stall(2).wr(5)); // dm_u
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));

    a.sts_p(Pred::P(0), MemWidth::B128, 14, 28, 0, Ctrl::stall(2).wait_bar(1));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // Zero per-group accumulators: R38 = dot_g, R39 = dot_u, R40 = sum_x
    a.mov_imm(38, 0, Ctrl::stall(1));
    a.mov_imm(39, 0, Ctrl::stall(1));
    a.mov_imm(40, 0, Ctrl::stall(1));

    for chunk in 0..4usize {
        let g_reg = 24 + (chunk as u8);
        let u_reg = 48 + (chunk as u8);
        let x_off = (chunk as i32) * 32;

        // Lo 4 elements: load x ONCE from SMEM (R28..31) and accumulate into gate, up, AND sum_x!
        let c_lds0 = if chunk == 0 {
            Ctrl::stall(1).wr(1).wait_bar(3)
        } else {
            Ctrl::stall(1).wr(1)
        };
        a.lds(MemWidth::B128, 28, 43, x_off, c_lds0);

        // Unpack gate lo 4 nibbles -> R32..35 (16.0f + nib)
        a.shf_l_imm(32, g_reg, 19, Ctrl::stall(1));
        a.shf_l_imm(33, g_reg, 15, Ctrl::stall(1));
        a.shf_l_imm(34, g_reg, 11, Ctrl::stall(1));
        a.shf_l_imm(35, g_reg, 7, Ctrl::alu_stall());
        a.lop3_imm(32, 32, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(33, 33, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(34, 34, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(35, 35, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall().wait_bar(1));
        a.ffma(38, 32, 28, 38, Ctrl::stall(1));
        a.fmul(36, 33, 29, Ctrl::stall(1));
        a.fmul(37, 34, 30, Ctrl::stall(1));
        a.fadd(41, 28, 29, false, Ctrl::stall(1));
        a.fadd(42, 30, 31, false, Ctrl::stall(1));
        a.ffma(38, 35, 31, 38, Ctrl::alu_stall());
        a.fadd(36, 36, 37, false, Ctrl::stall(1));
        a.fadd(41, 41, 42, false, Ctrl::alu_stall());
        a.fadd(38, 38, 36, false, Ctrl::stall(1));
        a.fadd(40, 40, 41, false, Ctrl::stall(1));

        // Unpack up lo 4 nibbles -> R32..35 reusing SAME R28..31!
        let cu0 = if chunk == 0 { Ctrl::stall(1).wait_bar(4) } else { Ctrl::stall(1) };
        a.shf_l_imm(32, u_reg, 19, cu0);
        a.shf_l_imm(33, u_reg, 15, Ctrl::stall(1));
        a.shf_l_imm(34, u_reg, 11, Ctrl::stall(1));
        a.shf_l_imm(35, u_reg, 7, Ctrl::alu_stall());
        a.lop3_imm(32, 32, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(33, 33, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(34, 34, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(35, 35, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall());
        a.ffma(39, 32, 28, 39, Ctrl::stall(1));
        a.fmul(36, 33, 29, Ctrl::stall(1));
        a.fmul(37, 34, 30, Ctrl::stall(4));
        a.ffma(39, 35, 31, 39, Ctrl::stall(1));
        a.fadd(36, 36, 37, false, Ctrl::alu_stall());
        a.fadd(39, 39, 36, false, Ctrl::stall(1));

        // Hi 4 elements: load x ONCE from SMEM (R28..31)
        a.lds(MemWidth::B128, 28, 43, x_off + 16, Ctrl::stall(1).wr(1));
        a.shf_l_imm(32, g_reg, 3, Ctrl::stall(1));
        a.shf_r_u32_imm(33, g_reg, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(34, g_reg, 5, Ctrl::stall(1));
        a.shf_r_u32_imm(35, g_reg, 9, Ctrl::alu_stall());
        a.lop3_imm(32, 32, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(33, 33, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(34, 34, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(35, 35, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall().wait_bar(1));
        a.ffma(38, 32, 28, 38, Ctrl::stall(1));
        a.fmul(36, 33, 29, Ctrl::stall(1));
        a.fmul(37, 34, 30, Ctrl::stall(1));
        a.fadd(41, 28, 29, false, Ctrl::stall(1));
        a.fadd(42, 30, 31, false, Ctrl::stall(1));
        a.ffma(38, 35, 31, 38, Ctrl::alu_stall());
        a.fadd(36, 36, 37, false, Ctrl::stall(1));
        a.fadd(41, 41, 42, false, Ctrl::alu_stall());
        a.fadd(38, 38, 36, false, Ctrl::stall(1));
        a.fadd(40, 40, 41, false, Ctrl::stall(1));

        a.shf_l_imm(32, u_reg, 3, Ctrl::stall(1));
        a.shf_r_u32_imm(33, u_reg, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(34, u_reg, 5, Ctrl::stall(1));
        a.shf_r_u32_imm(35, u_reg, 9, Ctrl::alu_stall());
        a.lop3_imm(32, 32, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(33, 33, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(34, 34, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(35, 35, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall());
        a.ffma(39, 32, 28, 39, Ctrl::stall(1));
        a.fmul(36, 33, 29, Ctrl::stall(1));
        a.fmul(37, 34, 30, Ctrl::stall(4));
        a.ffma(39, 35, 31, 39, Ctrl::stall(1));
        a.fadd(36, 36, 37, false, Ctrl::alu_stall());
        a.fadd(39, 39, 36, false, Ctrl::stall(1));
    }

    // Apply gate & up (d, m) scales (zeroed if out-of-bounds via !P2)!
    a.nop(Ctrl::stall(1).wait_bar(5));
    a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::stall(1));
    a.mov_imm_p(Pred::NotP(2), 52, 0, Ctrl::alu_stall());
    a.shf_l_imm(36, 22, 16, Ctrl::stall(1)); // d_g
    a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1)); // m_g
    a.shf_l_imm(53, 52, 16, Ctrl::stall(1)); // d_u
    a.lop3_imm(54, 52, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // m_u

    // Match gemv_q4g32_bf16_f32 / gemv_q4g32_m rounding bit-for-bit: fold 16*d into -(m + 16*d)!
    a.ffma(37, 36, 12, 37, Ctrl::stall(1)); // m_g + 16 * d_g
    a.ffma(54, 53, 12, 54, Ctrl::alu_stall()); // m_u + 16 * d_u
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::stall(1)); // -(m_g + 16 * d_g)
    a.lop3_imm(54, 54, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall()); // -(m_u + 16 * d_u)
    a.ffma(20, 36, 38, 20, Ctrl::stall(1));
    a.ffma(21, 53, 39, 21, Ctrl::alu_stall());
    a.ffma(20, 37, 40, 20, Ctrl::stall(1));
    a.ffma(21, 54, 40, 21, Ctrl::stall(1));

    // Advance pointers by 1,024 elements (512B qs, 128B dm, 4096B x)
    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(44, 44, 512, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 128, Ctrl::stall(1));
    a.iadd64_imm(46, 46, 128, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 28); // acc_g
    emit_warp_sum_f32(&mut a, 21, 29); // acc_u

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // SiLU(acc_g) * acc_u = (acc_g * rcp(1 + exp(-acc_g))) * acc_u (exact match to swiglu_packed!)
    a.fmul_imm(30, 20, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 30, 30, Ctrl::stall(4).wr(5));
    a.fadd_imm(30, 30, 1.0f32, Ctrl::alu_stall().wait_bar(5));
    a.mufu(MufuOp::Rcp, 30, 30, Ctrl::stall(4).wr(5));
    a.fmul(20, 20, 30, Ctrl::alu_stall().wait_bar(5));
    a.fmul(30, 20, 21, Ctrl::alu_stall());

    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 30, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_q4g32_swiglu_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 32 * 144,
        block_x: 256,
    }
}

// =============================================================================
// Compressed Q8_G32 KV Cache Kernels (3.56x Smaller KV -> 32K..128K Context!)
// =============================================================================

/// Unpack 4 signed `i8` bytes packed in `w_reg` into 4 FP32 registers `dst0..dst0+4`
/// using zero-`I2FP` IEEE-754 mantissa injection (`bias_reg` = `256.0f = 0x4380_0000`).
fn emit_unpack_4i8_to_f32(
    a: &mut Sm120Asm,
    w_reg: u8,
    bias_reg: u8,
    tmp_xor: u8,
    dst0: u8,
    c0: Ctrl,
) {
    a.lop3_imm(tmp_xor, w_reg, 0x8080_8080, RZ, 0x3C, c0);
    a.shf_l_imm(dst0, tmp_xor, 15, Ctrl::stall(1));
    a.shf_l_imm(dst0 + 1, tmp_xor, 7, Ctrl::stall(1));
    a.shf_r_u32_imm(dst0 + 2, tmp_xor, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(dst0 + 3, tmp_xor, 9, Ctrl::stall(3));
    a.lop3_imm(dst0, dst0, 0x007F_8000, bias_reg, 0xEA, Ctrl::stall(1));
    a.lop3_imm(dst0 + 1, dst0 + 1, 0x007F_8000, bias_reg, 0xEA, Ctrl::stall(1));
    a.lop3_imm(dst0 + 2, dst0 + 2, 0x007F_8000, bias_reg, 0xEA, Ctrl::stall(1));
    a.lop3_imm(dst0 + 3, dst0 + 3, 0x007F_8000, bias_reg, 0xEA, Ctrl::stall(3));
    a.fadd_imm(dst0, dst0, -384.0, Ctrl::stall(1));
    a.fadd_imm(dst0 + 1, dst0 + 1, -384.0, Ctrl::stall(1));
    a.fadd_imm(dst0 + 2, dst0 + 2, -384.0, Ctrl::stall(1));
    a.fadd_imm(dst0 + 3, dst0 + 3, -384.0, Ctrl::stall(3));
}

/// Quantize multi-token FP32 K or V heads (`[M, n_kv, 256]`) into compressed `Q8_G32` KV cache:
/// - `p_dst_q[pos_base + t, h, 256]` (`i8`, 256 B/head)
/// - `p_dst_s[pos_base + t, h, 8]`   (`f32` per-32-elem symmetric scale, 32 B/head)
///
/// 3.56x smaller than FP32 KV (`18 KiB/tok` across 8 Qwen3.5 Full-GQA layers -> 128K context in 2.25 GiB!).
/// Launch with `grid = (n_kv, M, 1)`, `block = (32, 1, 1)` (1 warp per `(h, t)`, 8 floats/lane).
/// Params (36 bytes): `[p_src: u64, p_dst_q: u64, p_dst_s: u64, pos_base: u32, n_kv: u32, src_tok_stride: u32]`.
pub fn emit_quantize_kv_q8g32_multi_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_src, R4:5=p_dst_q, R6:7=p_dst_s, R8=pos_base, R9=n_kv, R10=src_tok_stride
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2)); // lane (0..31)
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h (0..n_kv-1)
    a.s2r(13, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t (0..M-1)

    // grp = lane >> 2 (R14, 0..7), sub = lane & 3 (R15, 0..3), P2 = (sub == 0)
    a.shf_r_u32_imm(14, 11, 2, Ctrl::stall(1).wait_bar(2));
    a.lop3_imm(15, 11, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 2, 15, 0, Ctrl::stall(1));

    // p_src += (t * src_tok_stride + h * 256 + lane * 8) * 4
    a.shf_l_imm(24, 12, 8, Ctrl::alu_stall().wait_bar(1)); // h * 256
    a.imad_imm(24, 11, 8, 24, Ctrl::alu_stall()); // + lane * 8
    a.imad(24, 13, 10, 24, Ctrl::alu_stall()); // + t * src_tok_stride
    a.imad_imm(26, 24, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 24, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 26, Ctrl::addr_stall());

    // Load 8 contiguous floats [lane*8..lane*8+8] into R16..23
    a.ldg(MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 16, Ctrl::stall(2).wr(3));

    // dst_head = (pos_base + t) * n_kv + h (R25)
    a.iadd(25, 8, 13, Ctrl::alu_stall());
    a.imad(25, 25, 9, 12, Ctrl::alu_stall());

    // p_dst_q += dst_head * 256 + lane * 8 (64-bit safe!)
    a.imad_imm(26, 25, 256, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 25, 256, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::addr_stall());
    a.shf_l_imm(26, 11, 3, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::addr_stall());

    // p_dst_s += dst_head * 32 + grp * 4 (64-bit safe!)
    a.imad_imm(26, 25, 32, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 25, 32, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 26, Ctrl::addr_stall());
    a.shf_l_imm(26, 14, 2, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 26, Ctrl::addr_stall());

    // Local amax (R24) across R16..23
    a.lop3_imm(24, 16, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(3));
    a.lop3_imm(26, 17, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(27, 18, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(28, 19, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::alu_stall());
    a.fmnmx(24, 24, 26, true, Ctrl::stall(1));
    a.fmnmx(27, 27, 28, true, Ctrl::alu_stall());
    a.fmnmx(24, 24, 27, true, Ctrl::stall(1));
    a.lop3_imm(26, 20, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(27, 21, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(28, 22, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(29, 23, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::alu_stall());
    a.fmnmx(26, 26, 27, true, Ctrl::stall(1));
    a.fmnmx(28, 28, 29, true, Ctrl::alu_stall());
    a.fmnmx(26, 26, 28, true, Ctrl::alu_stall());
    a.fmnmx(24, 24, 26, true, Ctrl::alu_stall());

    // 4-lane subgroup max (xor 1, xor 2) -> exact 32-elem group amax in R24
    for &delta in &[1u8, 2u8] {
        a.shfl_bfly(26, 24, delta, Ctrl::stall(2).wr(4));
        a.fmnmx(24, 24, 26, true, Ctrl::alu_stall().wait_bar(4));
    }

    // scale = amax / 127 (R26), inv_s = (amax > 0) ? rcp(scale) : 0 (R28)
    a.fmul_imm(26, 24, 1.0f32 / 127.0f32, Ctrl::stall(1));
    a.fsetp_imm(CmpOp::Gt, 3, 24, 0.0f32, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 28, 26, Ctrl::stall(2).wr(4));
    a.stg_p(Pred::P(2), MemWidth::B32, 6, 26, desc_ur, 0, Ctrl::stall(1).rd(0));
    a.mov_imm(29, 127.0f32.to_bits(), Ctrl::stall(1));
    a.mov_imm(30, (-127.0f32).to_bits(), Ctrl::stall(1));
    a.sel(28, 28, RZ, 3, false, Ctrl::alu_stall().wait_bar(4));

    // Quantize R16..23 -> exact i8 via clamp([-127, 127]) + 0x4B40_0000 (ZERO F2I!)
    for r in 16..24u8 {
        a.fmul(r, r, 28, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }
    for r in 16..24u8 {
        a.fmnmx(r, r, 29, false, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }
    for r in 16..24u8 {
        a.fmnmx(r, r, 30, true, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }
    for r in 16..24u8 {
        a.fadd_imm(r, r, 12_582_912.0f32, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }
    a.prmt(24, 16, 0x0040, 17, Ctrl::stall(1).wait_bar(0));
    a.prmt(25, 18, 0x0040, 19, Ctrl::stall(1));
    a.prmt(26, 20, 0x0040, 21, Ctrl::stall(1));
    a.prmt(27, 22, 0x0040, 23, Ctrl::alu_stall());
    a.prmt(32, 24, 0x5410, 25, Ctrl::stall(1));
    a.prmt(33, 26, 0x5410, 27, Ctrl::alu_stall());
    a.stg(MemWidth::B64, 4, 32, desc_ur, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "quantize_kv_q8g32_multi_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Multi-token 8-warp Split-K causal GQA FlashDecoding reading compressed `Q8_G32` KV cache
/// (`3.56x` smaller VRAM & bandwidth -> 32K..128K context on RTX 5080!) + fused `sigmoid(gate)`.
///
/// Launch with `grid = (n_heads, M, 1)`, `block = (256, 1, 1)`, `smem = 8320 B`, `barriers = 1`, `regs = 64`.
/// Params (80 bytes):
/// `[p_q: u64, p_kq: u64, p_ks: u64, p_vq: u64, p_vs: u64, p_qk_full: u64, p_o: u64,
///   pos_base: u32, n_kv: u32, gqa_ratio: u32, scale: f32, qk_tok_stride: u32, n_heads: u32]`.
pub fn emit_attention_causal_q8_d256_gated_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // Load KV pointers + Q ptr + dimensions
    a.ldc64(54, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q (prologue only)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_kq
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_ks
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_vq
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_vs
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 64, Ctrl::stall(1).wr(1)); // gqa_ratio
    a.ldc(19, SM120_CBUF0_PARAM_BASE + 68, Ctrl::stall(1).wr(1)); // scale
    a.ldc(56, SM120_CBUF0_PARAM_BASE + 76, Ctrl::stall(1).wr(1)); // n_heads
    a.s2r(13, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (0..255)
    a.s2r(57, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(58, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t_tok

    // seq_len = pos_base + t_tok + 1 (R11), warp = tid >> 5 (R12), lane = tid & 31 (R13)
    a.iadd(11, 11, 58, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.iadd_imm(11, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(12, 13, 5, Ctrl::stall(1)); // warp (0..7)
    a.lop3_imm(13, 13, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane (0..31)

    // kv_h = h / gqa_ratio (R59)
    a.mov_imm(59, 0, Ctrl::stall(1));
    a.mov_reg(38, 57, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 38, 15, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(39, 15, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(39, 39, 1, Ctrl::alu_stall());
    a.iadd(38, 38, 39, Ctrl::stall(1));
    a.iadd_imm(59, 59, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[t_tok, h, lane*8 .. lane*8+8] into R20..27 (2 x LDG.128 at +0, +16)
    a.imad(38, 58, 56, 57, Ctrl::alu_stall()); // t_tok * n_heads + h
    a.shf_l_imm(38, 38, 8, Ctrl::alu_stall()); // * 256
    a.imad_imm(38, 13, 8, 38, Ctrl::alu_stall()); // + lane * 8
    a.imad_imm(40, 38, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(41, 38, 4, RZ, Ctrl::alu_stall());
    a.iadd64(54, 54, 40, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 54, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 24, 54, desc_ur, 16, Ctrl::stall(1).wr(3));

    // Initial KV pointers at s = warp:
    //   head0 = warp * n_kv + kv_h (R38)
    //   p_kq/p_vq += head0 * 256 + lane * 8
    //   p_ks/p_vs += head0 * 32 + (lane >> 2) * 4
    a.imad(38, 12, 14, 59, Ctrl::alu_stall());
    a.shf_l_imm(40, 38, 8, Ctrl::alu_stall()); // head0 * 256
    a.imad_imm(40, 13, 8, 40, Ctrl::alu_stall()); // + lane * 8
    a.mov_imm(41, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 40, Ctrl::stall(1));
    a.iadd64(6, 6, 40, Ctrl::addr_stall());

    a.shf_r_u32_imm(42, 13, 2, Ctrl::stall(1)); // grp = lane >> 2
    a.shf_l_imm(40, 38, 5, Ctrl::alu_stall()); // head0 * 32
    a.imad_imm(40, 42, 4, 40, Ctrl::alu_stall()); // + grp * 4
    a.mov_imm(41, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 40, Ctrl::stall(1));
    a.iadd64(8, 8, 40, Ctrl::addr_stall());

    // Strides for +8 positions: R14:15 = 8*n_kv*256 (n_kv<<11), R16:17 = 8*n_kv*32 (n_kv<<8)
    a.shf_l_imm(16, 14, 8, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.shf_l_imm(14, 14, 11, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.mov_imm(18, 0x4380_0000, Ctrl::stall(1)); // 256.0f bias for zero-I2FP i8 unpack!
    a.fmul_imm(19, 19, std::f32::consts::LOG2_E, Ctrl::stall(1)); // scale * LOG2_E

    for r in 28..36u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(36, (-1.0e30f32).to_bits(), Ctrl::stall(1)); // m
    a.mov_imm(37, 0, Ctrl::stall(1)); // l
    a.mov_reg(10, 12, Ctrl::alu_stall().wait_bar(3)); // s = warp

    // Pre-scale Q[0..8] by scale * LOG2_E
    for r in 20..28u8 {
        a.fmul(r, r, 19, Ctrl::stall(if r == 27 { 6 } else { 1 }));
    }

    // Strided Split-K loop: s = warp, warp + 8, ... < seq_len
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 10, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B64, 38, 2, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0)); // kq (R38:39)
    a.ldg(MemWidth::B32, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0)); // ks (R40)
    a.ldg(MemWidth::B64, 42, 6, desc_ur, 0, Ctrl::stall(1).wr(4).rd(0)); // vq (R42:43)
    a.ldg(MemWidth::B32, 41, 8, desc_ur, 0, Ctrl::stall(2).wr(4).rd(0)); // vs (R41)
    a.iadd_imm(10, 10, 8, Ctrl::stall(1).wait_bar(0));
    a.iadd64(2, 2, 14, Ctrl::stall(1));
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::stall(1));

    // Unpack lo 4 K_q (R38) -> R44..47 & dot with Q[0..4] (R20..23) -> R49..52
    emit_unpack_4i8_to_f32(&mut a, 38, 18, 48, 44, Ctrl::alu_stall().wait_bar(3));
    a.fmul(49, 20, 44, Ctrl::stall(1));
    a.fmul(50, 21, 45, Ctrl::stall(1));
    a.fmul(51, 22, 46, Ctrl::stall(1));
    a.fmul(52, 23, 47, Ctrl::stall(1));
    // Unpack hi 4 K_q (R39) -> R44..47 & FMA with Q[4..8] (R24..27) into R49..52
    emit_unpack_4i8_to_f32(&mut a, 39, 18, 48, 44, Ctrl::alu_stall());
    a.ffma(49, 24, 44, 49, Ctrl::stall(1));
    a.ffma(50, 25, 45, 50, Ctrl::stall(1));
    a.ffma(51, 26, 46, 51, Ctrl::stall(1));
    a.ffma(52, 27, 47, 52, Ctrl::alu_stall());
    a.fadd(49, 49, 50, false, Ctrl::stall(1));
    a.fadd(51, 51, 52, false, Ctrl::alu_stall());
    a.fadd(49, 49, 51, false, Ctrl::alu_stall());
    a.fmul(49, 49, 40, Ctrl::alu_stall()); // scale ONCE by k_s (same 32-elem group for all 8 elems!)
    emit_warp_sum_f32(&mut a, 49, 50);

    // Online softmax: m_new = max(m, score) (R50), alpha = exp2(m - m_new) (R51), p = exp2(score - m_new) (R52)
    a.fmnmx(50, 36, 49, true, Ctrl::alu_stall());
    a.fadd(51, 50, 36, true, Ctrl::stall(1));
    a.fadd(52, 50, 49, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 51, 51, Ctrl::stall(1).wr(3));
    a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(3));
    a.mov_reg(36, 50, Ctrl::stall(1));
    a.ffma(37, 37, 51, 52, Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 51, Ctrl::stall(1));
    }

    // p_v = p * v_s (R52), unpack V_q[0..4] (R42) & V_q[4..8] (R43) and accumulate into acc[0..8]!
    a.fmul(52, 52, 41, Ctrl::alu_stall().wait_bar(4));
    emit_unpack_4i8_to_f32(&mut a, 42, 18, 48, 44, Ctrl::alu_stall());
    for i in 0..4u8 {
        a.ffma(28 + i, 52, 44 + i, 28 + i, Ctrl::stall(1));
    }
    emit_unpack_4i8_to_f32(&mut a, 43, 18, 48, 44, Ctrl::alu_stall());
    for i in 0..4u8 {
        a.ffma(32 + i, 52, 44 + i, 32 + i, Ctrl::stall(if i == 3 { 3 } else { 1 }));
    }
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    // 8-warp Split-K log-sum-exp merge via 8320 B SMEM
    a.shf_l_imm(50, 12, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 13, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 50, 36, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    a.mov_imm(50, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 40, 50, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 44, 50, 16, Ctrl::stall(2).wr(3));
    a.fmnmx(51, 40, 41, true, Ctrl::alu_stall().wait_bar(3));
    a.fmnmx(52, 42, 43, true, Ctrl::alu_stall());
    a.fmnmx(51, 51, 52, true, Ctrl::alu_stall());
    a.fmnmx(52, 44, 45, true, Ctrl::alu_stall());
    a.fmnmx(53, 46, 47, true, Ctrl::alu_stall());
    a.fmnmx(52, 52, 53, true, Ctrl::alu_stall());
    a.fmnmx(51, 51, 52, true, Ctrl::alu_stall()); // m_max

    a.fadd(52, 51, 36, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(3));
    a.fmul(37, 37, 52, Ctrl::alu_stall().wait_bar(3));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 52, Ctrl::stall(1));
    }
    a.shf_l_imm(51, 12, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 13, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 51, 37, 32, Ctrl::stall(1).rd(0));
    a.shf_l_imm(50, 12, 10, Ctrl::alu_stall()); // warp * 1024
    a.imad_imm(50, 13, 32, 50, Ctrl::alu_stall()); // + lane * 32
    a.sts(MemWidth::B128, 50, 28, 128, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B128, 50, 32, 128 + 16, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 12, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Reload p_qk_full (R2:3), p_o (R4:5), qk_tok_stride (R6), n_heads (R7), h (R8), t_tok (R9)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(6, SM120_CBUF0_PARAM_BASE + 72, Ctrl::stall(1).wr(1));
    a.ldc(7, SM120_CBUF0_PARAM_BASE + 76, Ctrl::stall(1).wr(1));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(9, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t_tok

    // Gate ptr: (t_tok * qk_tok_stride + h * 512 + 256 + lane * 8) * 4 -> R2:3
    a.imad_imm(14, 8, 512, RZ, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.iadd_imm(14, 14, 256, Ctrl::alu_stall());
    a.imad_imm(14, 13, 8, 14, Ctrl::alu_stall());
    a.imad(14, 9, 6, 14, Ctrl::alu_stall());
    a.imad_imm(16, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 40, 2, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 44, 2, desc_ur, 16, Ctrl::stall(1).wr(4));

    // O ptr: ((t_tok * n_heads + h) * 256 + lane * 8) * 4 -> R4:5
    a.imad(14, 9, 7, 8, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 8, Ctrl::alu_stall());
    a.imad_imm(14, 13, 8, 14, Ctrl::alu_stall());
    a.imad_imm(16, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());

    // Sum l_scaled[0..8] -> R37 -> inv_l (use R38 as SMEM addr so LDS R48..51 does NOT clobber addr!)
    a.mov_imm(38, 32, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 48, 38, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 52, 38, 16, Ctrl::stall(2).wr(3));
    a.fadd(37, 48, 49, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(56, 50, 51, false, Ctrl::alu_stall());
    a.fadd(37, 37, 56, false, Ctrl::alu_stall());
    a.fadd(57, 52, 53, false, Ctrl::alu_stall());
    a.fadd(58, 54, 55, false, Ctrl::alu_stall());
    a.fadd(57, 57, 58, false, Ctrl::alu_stall());
    a.fadd(37, 37, 57, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 37, 37, Ctrl::stall(4).wr(2));

    // Accumulate warps w = 1..8 into R28..35 (use R38 as SMEM addr!)
    a.shf_l_imm(38, 13, 5, Ctrl::alu_stall()); // lane * 32
    for w in 1..8i32 {
        let base_off = 128 + w * 1024;
        a.lds(MemWidth::B128, 48, 38, base_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B128, 52, 38, base_off + 16, Ctrl::stall(2).wr(3));
        a.nop(Ctrl::stall(1).wait_bar(3));
        for i in 0..8u8 {
            a.fadd(28 + i, 28 + i, 48 + i, false, Ctrl::stall(if i == 7 { 6 } else { 1 }));
        }
    }

    a.nop(Ctrl::stall(1).wait_bar(2).wait_bar(4));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 37, Ctrl::stall(1));
    }
    for i in 0..8u8 {
        a.fmul_imm(40 + i, 40 + i, -std::f32::consts::LOG2_E, Ctrl::stall(if i == 7 { 3 } else { 1 }));
    }
    for i in 0..8u8 {
        a.mufu(MufuOp::Ex2, 40 + i, 40 + i, Ctrl::stall(if i == 7 { 4 } else { 1 }).wr(3));
    }
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fadd_imm(40 + i, 40 + i, 1.0, Ctrl::stall(if i == 7 { 3 } else { 1 }));
    }
    for i in 0..8u8 {
        a.mufu(MufuOp::Rcp, 40 + i, 40 + i, Ctrl::stall(if i == 7 { 4 } else { 1 }).wr(3));
    }
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 40 + i, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 4, 28, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B128, 4, 32, desc_ur, 16, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_q8_d256_gated_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 8320,
        block_x: 256,
    }
}

/// High-throughput SMEM-tiled `Br = 8` causal GQA FlashAttention reading compressed `Q8_G32` KV
/// (`4,608 B` SMEM, 8 queries/CTA, 3.56x less KV VRAM traffic!) + fused `sigmoid(gate)`.
///
/// Launch with `grid = (n_heads, (m_real + 7) / 8, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `barriers = 1`, `regs = 64`.
/// Params (80 bytes):
/// `[p_q: u64, p_kq: u64, p_ks: u64, p_vq: u64, p_vs: u64, p_qk_full: u64, p_o: u64,
///   pos_base: u32, n_kv: u32, gqa_ratio: u32, scale: f32, qk_tok_stride: u32, n_heads | (m_real << 16)]`.
pub fn emit_attention_causal_br8_q8_d256_gated_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(54, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q (prologue only)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_kq
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_ks
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_vq
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_vs
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 64, Ctrl::stall(1).wr(1)); // gqa
    a.ldc(18, SM120_CBUF0_PARAM_BASE + 68, Ctrl::stall(1).wr(1)); // scale
    a.ldc(56, SM120_CBUF0_PARAM_BASE + 76, Ctrl::stall(1).wr(1)); // n_heads | (m_real << 16)
    a.s2r(19, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (0..255)
    a.s2r(57, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(58, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_y

    // warp=R13, lane=R19, n_heads=R59, m_real=R56
    a.shf_r_u32_imm(13, 19, 5, Ctrl::stall(1).wait_bar(2));
    a.lop3_imm(19, 19, 31, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(59, 56, 0xFFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(1)); // n_heads
    a.shf_r_u32_imm(56, 56, 16, Ctrl::alu_stall()); // m_real

    // t_tok = cta_y * 8 + warp (R10), P1 = (t_tok < m_real)
    a.shf_l_imm(10, 58, 3, Ctrl::alu_stall());
    a.iadd_imm(0, 10, 7, Ctrl::stall(1));
    a.iadd(10, 10, 13, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 10, 56, Ctrl::pred_stall());

    // blk_max_seq = pos_base + min(cta_y * 8 + 7, m_real - 1) + 1 (R11)
    a.iadd_imm(58, 56, -1, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 58, 0, Ctrl::pred_stall());
    a.sel(0, 58, 0, 0, false, Ctrl::alu_stall());
    a.iadd(0, 0, 12, Ctrl::alu_stall());
    a.iadd_imm(11, 0, 1, Ctrl::stall(1)); // R11 = blk_max_seq

    // my_seq_len = P1 ? (pos_base + t_tok + 1) : 0 (R12)
    a.iadd(12, 12, 10, Ctrl::alu_stall());
    a.iadd_imm(12, 12, 1, Ctrl::alu_stall());
    a.sel(12, 12, RZ, 1, false, Ctrl::stall(1));

    // P3 = ((lane & 3) == 0) for deduplicated K_s/V_s SMEM stores
    a.lop3_imm(0, 19, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 3, 0, 0, Ctrl::stall(1));

    // kv_h = h / gqa (R0)
    a.mov_imm(0, 0, Ctrl::stall(1));
    a.mov_reg(38, 57, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 38, 15, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(39, 15, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(39, 39, 1, Ctrl::alu_stall());
    a.iadd(38, 38, 39, Ctrl::stall(1));
    a.iadd_imm(0, 0, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[t_tok, h, lane*8 .. lane*8+8] -> R20..27 (predicated on P1)
    a.imad(38, 10, 59, 57, Ctrl::alu_stall());
    a.shf_l_imm(38, 38, 8, Ctrl::alu_stall());
    a.imad_imm(38, 19, 8, 38, Ctrl::alu_stall());
    a.imad_imm(40, 38, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(41, 38, 4, RZ, Ctrl::alu_stall());
    a.iadd64(54, 54, 40, Ctrl::addr_stall());
    a.ldg_p(Pred::P(1), MemWidth::B128, 20, 54, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg_p(Pred::P(1), MemWidth::B128, 24, 54, desc_ur, 16, Ctrl::stall(1).wr(3));

    // Cooperative K/V pointers at s = warp:
    a.imad(38, 13, 14, 0, Ctrl::alu_stall()); // warp * n_kv + kv_h
    a.shf_l_imm(40, 38, 8, Ctrl::alu_stall());
    a.imad_imm(40, 19, 8, 40, Ctrl::alu_stall());
    a.mov_imm(41, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 40, Ctrl::stall(1));
    a.iadd64(6, 6, 40, Ctrl::addr_stall());

    a.shf_r_u32_imm(57, 19, 2, Ctrl::stall(1)); // grp = lane >> 2
    a.shf_l_imm(40, 38, 5, Ctrl::alu_stall());
    a.imad_imm(40, 57, 4, 40, Ctrl::alu_stall());
    a.mov_imm(41, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 40, Ctrl::stall(1));
    a.iadd64(8, 8, 40, Ctrl::addr_stall());

    // Precompute SMEM addresses:
    //   R55 = lane * 8 (smem_rd_q), R54 = warp * 256 + lane * 8 (smem_wr_q)
    //   R57 = grp * 4 (smem_rd_s),  R56 = warp * 32 + grp * 4 (smem_wr_s)
    a.shf_l_imm(55, 19, 3, Ctrl::stall(1));
    a.shf_l_imm(57, 57, 2, Ctrl::alu_stall());
    a.imad_imm(54, 13, 256, 55, Ctrl::stall(1));
    a.imad_imm(56, 13, 32, 57, Ctrl::stall(1));

    // Strides for +8 KV positions: R14:15 = 8*n_kv*256, R16:17 = 8*n_kv*32
    a.shf_l_imm(16, 14, 8, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.shf_l_imm(14, 14, 11, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.fmul_imm(58, 18, std::f32::consts::LOG2_E, Ctrl::stall(1)); // scale * LOG2_E
    a.mov_imm(18, 0x4380_0000, Ctrl::stall(1)); // 256.0f bias

    for r in 28..36u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(36, (-1.0e30f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(37, 0, Ctrl::stall(1));
    a.mov_imm(10, 0, Ctrl::alu_stall().wait_bar(3)); // s_blk = 0

    for r in 20..28u8 {
        a.fmul(r, r, 58, Ctrl::stall(if r == 27 { 6 } else { 1 }));
    }

    // Outer KV tile loop: 8 Q8_G32 KV positions per step in 4,608 B SMEM!
    let l_blk = a.new_label();
    let l_blk_done = a.new_label();
    a.bind_label(l_blk);
    a.isetp(CmpOp::Ge, false, 0, 10, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_blk_done, Ctrl::stall(5));

    a.iadd(52, 10, 13, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 2, 52, 11, Ctrl::pred_stall());
    a.ldg_p(Pred::P(2), MemWidth::B64, 38, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B64, 42, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg_p(Pred::P(2), MemWidth::B32, 41, 8, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.sts_p(Pred::P(2), MemWidth::B64, 54, 38, 0, Ctrl::stall(1).wait_bar(3).rd(0));
    a.sts_p(Pred::P(3), MemWidth::B32, 56, 40, 4096, Ctrl::stall(1).rd(0));
    a.sts_p(Pred::P(2), MemWidth::B64, 54, 42, 2048, Ctrl::stall(1).wait_bar(4).rd(0));
    a.sts_p(Pred::P(3), MemWidth::B32, 56, 41, 4352, Ctrl::stall(2).rd(0));
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(0));
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));

    // Inner loop k = 0..8 over SMEM-staged Q8_G32 KV tile
    let l_tile_end = a.new_label();
    for k in 0..8i32 {
        let q_off = k * 256;
        let s_off = k * 32;
        a.iadd_imm(52, 10, k, Ctrl::alu_stall());
        a.isetp(CmpOp::Ge, false, 0, 52, 12, Ctrl::pred_stall());
        a.bra_p(Pred::P(0), l_tile_end, Ctrl::stall(5));

        a.lds(MemWidth::B64, 38, 55, q_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 40, 57, 4096 + s_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B64, 42, 55, 2048 + q_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B32, 41, 57, 4352 + s_off, Ctrl::stall(2).wr(4));

        emit_unpack_4i8_to_f32(&mut a, 38, 18, 48, 44, Ctrl::alu_stall().wait_bar(3));
        a.fmul(49, 20, 44, Ctrl::stall(1));
        a.fmul(50, 21, 45, Ctrl::stall(1));
        a.fmul(51, 22, 46, Ctrl::stall(1));
        a.fmul(52, 23, 47, Ctrl::stall(1));
        emit_unpack_4i8_to_f32(&mut a, 39, 18, 48, 44, Ctrl::alu_stall());
        a.ffma(49, 24, 44, 49, Ctrl::stall(1));
        a.ffma(50, 25, 45, 50, Ctrl::stall(1));
        a.ffma(51, 26, 46, 51, Ctrl::stall(1));
        a.ffma(52, 27, 47, 52, Ctrl::alu_stall());
        a.fadd(49, 49, 50, false, Ctrl::stall(1));
        a.fadd(51, 51, 52, false, Ctrl::alu_stall());
        a.fadd(49, 49, 51, false, Ctrl::alu_stall());
        a.fmul(49, 49, 40, Ctrl::alu_stall());
        emit_warp_sum_f32(&mut a, 49, 50);

        a.fmnmx(50, 36, 49, true, Ctrl::alu_stall());
        a.fadd(51, 50, 36, true, Ctrl::stall(1));
        a.fadd(52, 50, 49, true, Ctrl::alu_stall());
        a.mufu(MufuOp::Ex2, 51, 51, Ctrl::stall(1).wr(3));
        a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(3));
        a.mov_reg(36, 50, Ctrl::stall(1));
        a.ffma(37, 37, 51, 52, Ctrl::stall(1).wait_bar(3));
        for i in 0..8u8 {
            a.fmul(28 + i, 28 + i, 51, Ctrl::stall(1));
        }

        a.fmul(52, 52, 41, Ctrl::alu_stall().wait_bar(4));
        emit_unpack_4i8_to_f32(&mut a, 42, 18, 48, 44, Ctrl::alu_stall());
        for i in 0..4u8 {
            a.ffma(28 + i, 52, 44 + i, 28 + i, Ctrl::stall(1));
        }
        emit_unpack_4i8_to_f32(&mut a, 43, 18, 48, 44, Ctrl::alu_stall());
        for i in 0..4u8 {
            a.ffma(32 + i, 52, 44 + i, 32 + i, Ctrl::stall(if i == 3 { 2 } else { 1 }));
        }
    }

    a.bind_label(l_tile_end);
    a.iadd_imm(10, 10, 8, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_blk, Ctrl::stall(5));

    a.bind_label(l_blk_done);
    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));

    // Reload p_qk_full (R2:3), p_o (R4:5), qk_tok_stride (R6), n_heads (R7), h (R8), cta_y (R9)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(6, SM120_CBUF0_PARAM_BASE + 72, Ctrl::stall(1).wr(1));
    a.ldc(7, SM120_CBUF0_PARAM_BASE + 76, Ctrl::stall(1).wr(1));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(9, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_y
    a.lop3_imm(7, 7, 0xFFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(1)); // n_heads
    a.shf_l_imm(9, 9, 3, Ctrl::alu_stall().wait_bar(2));
    a.iadd(9, 9, 13, Ctrl::alu_stall()); // t_tok = cta_y * 8 + warp

    // Gate ptr: (t_tok * qk_tok_stride + h * 512 + 256 + lane * 8) * 4 -> R2:3
    a.imad_imm(14, 8, 512, RZ, Ctrl::alu_stall());
    a.iadd_imm(14, 14, 256, Ctrl::alu_stall());
    a.imad_imm(14, 19, 8, 14, Ctrl::alu_stall());
    a.imad(14, 9, 6, 14, Ctrl::alu_stall());
    a.imad_imm(16, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 40, 2, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 44, 2, desc_ur, 16, Ctrl::stall(1).wr(4));

    // O ptr: ((t_tok * n_heads + h) * 256 + lane * 8) * 4 -> R4:5
    a.imad(14, 9, 7, 8, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 8, Ctrl::alu_stall());
    a.imad_imm(14, 19, 8, 14, Ctrl::alu_stall());
    a.imad_imm(16, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());

    a.mufu(MufuOp::Rcp, 37, 37, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3).wait_bar(4));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 37, Ctrl::stall(1));
    }
    for i in 0..8u8 {
        a.fmul_imm(40 + i, 40 + i, -std::f32::consts::LOG2_E, Ctrl::stall(if i == 7 { 3 } else { 1 }));
    }
    for i in 0..8u8 {
        a.mufu(MufuOp::Ex2, 40 + i, 40 + i, Ctrl::stall(if i == 7 { 4 } else { 1 }).wr(3));
    }
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fadd_imm(40 + i, 40 + i, 1.0, Ctrl::stall(if i == 7 { 3 } else { 1 }));
    }
    for i in 0..8u8 {
        a.mufu(MufuOp::Rcp, 40 + i, 40 + i, Ctrl::stall(if i == 7 { 4 } else { 1 }).wr(3));
    }
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 40 + i, Ctrl::stall(if i == 7 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 4, 28, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B128, 4, 32, desc_ur, 16, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_br8_q8_d256_gated_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// List all batched/fused/prefill Blackwell `sm_120a` Qwen3.5 kernels for static SASS auditing.
pub fn all_sm120_qwen35_batched_kernels() -> Vec<GeneratedKernelSm120> {
    vec![
        emit_res_add_rmsnorm_f32_sm120(),
        emit_embed_lookup_q4g32_f32_sm120(),
        emit_swiglu_packed_f32_sm120(),
        emit_conv1d_silu_k4_multi_f32_sm120(),
        emit_deltanet_multi_d128_f32_sm120(),
        emit_deltanet_prep_multi_f32_sm120(),
        emit_deltanet_slim_multi_d128_f32_sm120(),
        emit_rmsnorm_gated_d128_multi_f32_sm120(),
        emit_qwen35_head_norm_rope_d256_multi_sm120(),
        emit_attention_causal_multi_d256_gated_f32_sm120(),
        emit_attention_causal_br8_d256_gated_f32_sm120(),
        emit_quantize_kv_q8g32_multi_sm120(),
        emit_attention_causal_q8_d256_gated_f32_sm120(),
        emit_attention_causal_br8_q8_d256_gated_f32_sm120(),
        emit_argmax_f32_stage1_multi_sm120(),
        emit_argmax_f32_stage2_multi_sm120(),
        emit_gemv_q4g32_m_bf16_f32_sm120(4),
        emit_gemv_q4g32_m_bf16_f32_sm120(8),
        emit_gemv_q5g32_m_bf16_f32_sm120(4),
        emit_gemv_q5g32_m_bf16_f32_sm120(8),
        emit_gemv_q6g16_m_bf16_f32_sm120(4),
        emit_gemv_q6g16_m_bf16_f32_sm120(8),
        emit_gemv_q8g32_m_f32_sm120(4),
        emit_gemv_q8g32_m_f32_sm120(8),
        emit_f32_to_bf16_pad_sm120(),
        emit_f32_to_q8_1_pad_sm120(),
        emit_dequant_q4g32_to_bf16_sm120(),
        emit_dequant_q5g32_to_bf16_sm120(),
        emit_dequant_q6g16_to_bf16_sm120(),
        emit_gemm_m_q4g32_hmma_bf16_sm120(16),
        emit_gemm_m_q5g32_hmma_bf16_sm120(16),
        emit_gemm_m_q6g16_hmma_bf16_sm120(16),
        emit_gemm_m_q4g32_hmma_bf16_sm120(32),
        emit_gemm_m_q5g32_hmma_bf16_sm120(32),
        emit_gemm_m_q6g16_hmma_bf16_sm120(32),
        emit_gemm_128x128_q4g32_hmma_bf16_sm120(),
        emit_gemm_128x128_q5g32_hmma_bf16_sm120(),
        emit_gemm_128x128_q6g16_hmma_bf16_sm120(),
        emit_gemm_64x64_q4g32_hmma_bf16_sm120(),
        emit_gemm_64x64_q5g32_hmma_bf16_sm120(),
        emit_gemm_64x64_q6g16_hmma_bf16_sm120(),
        emit_gemm_64x64x64_q4g32_imma_s8_sm120(),
        emit_gemm_64x64x64_q5g32_imma_s8_sm120(),
        emit_gemm_64x64x64_q6g16_imma_s8_sm120(),
        emit_gemm_64x64x64_q8g32_imma_s8_sm120(),
        emit_gemm_128x64x64_q4g32_imma_s8_sm120(),
        emit_gemm_128x64x64_q5g32_imma_s8_sm120(),
        emit_gemm_128x64x64_q6g16_imma_s8_sm120(),
        emit_gemv_q4g32_swiglu_f32_sm120(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm120::audit_kernel_sm120;

    #[test]
    fn test_all_sm120_qwen35_batched_kernels_pass_static_audit() {
        let ks = all_sm120_qwen35_batched_kernels();
        assert_eq!(ks.len(), 49);
        for k in &ks {
            let r = audit_kernel_sm120(k);
            assert!(r.ok(), "sm_120a audit failed for {}: {:?}", k.name, r.violations);
            assert!(
                (r.max_gpr_used as u32) + 4 <= k.regs,
                "{}: max_gpr=R{} too close to regs={} (Blackwell safety margin requires <= regs-4)",
                k.name,
                r.max_gpr_used,
                k.regs
            );
        }
    }
}
