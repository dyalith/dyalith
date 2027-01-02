//! Pure-Rust Blackwell (`sm_120a`, GB20x) native SASS kernels for:
//! 1. **Dense GQA (`d = 128`) models** (`Qwen2.5`, `Qwen3`, `Llama-3`, `Mistral`):
//!    - `vec_add_bias_multi_f32_sm120` (vectorized `LDG.128`/`STG.128` QKV bias add)
//!    - `head_rope_d128_multi_sm120` (unified optional per-head QK-norm + NeoX / Interleaved RoPE)
//!    - `attention_causal_splitk_d128_f32_sm120` (8-warp Split-K FlashDecoding `d=128`)
//!    - `attention_causal_br8_d128_f32_sm120` (SMEM-tiled `Br=8` FlashAttention `d=128`)
//! 2. **Native `W4A16_NVFP4` (`E2M1x2` + `F8_E4M3` per-16 + `F32` global scale) + `FP8_E4M3` + `BF16` SafeTensors**:
//!    - `embed_lookup_bf16_f32_sm120` (zero-DMA GPU `BF16` token embedding lookup)
//!    - `gemv_bf16_multi_f32_sm120` (multi-token `BF16` GEMV for `in_proj_a`/`in_proj_b`)
//!    - `gemv_nvfp4_e4m3_f32_sm120` (2 KiB `E2M1x2` + 1 KiB `FP8_E4M3` SMEM LUT GDDR7-saturated GEMV)
//!    - `gemv_fp8_e4m3_f32_sm120` (1 KiB `FP8_E4M3` SMEM LUT GDDR7-saturated GEMV)
//!    - `dequant_nvfp4_to_bf16_sm120` (feeds `102 TFLOP/s` `HMMA.16816.BF16` Tensor Core prefill!)
//!    - `dequant_fp8_to_bf16_sm120` (feeds `102 TFLOP/s` `HMMA.16816.BF16` Tensor Core prefill!)
//!
//! Zero CUDA libraries, zero `ptxas`, zero external crates, zero `unsafe`.

use crate::ops_sm120::emit_warp_sum_f32;
use crate::sass_sm120::{
    CmpOp, Ctrl, GeneratedKernelSm120, MemWidth, MufuOp, Pred, SReg, Sm120Asm,
    SM120_CBUF0_PARAM_BASE, RZ,
};

/// Decode a 4-bit `E2M1` (`NVFP4` / `MXFP4`) nibble to exact FP32.
#[inline]
pub fn decode_e2m1_f32(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nibble & 7) as usize];
    if (nibble & 8) != 0 { -v } else { v }
}

/// Decode an 8-bit `F8_E4M3` (OCP E4M3FN) byte to exact FP32 (maps NaN `0x7F`/`0xFF` to `0.0`).
#[inline]
pub fn decode_fp8_e4m3_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 15 && (b & 0x07) == 7 {
        return 0.0;
    }
    if exp == 0 {
        sign * (mant / 8.0) * (1.0 / 64.0)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// Build the static `3,072`-byte GPU LUT shared by all native `NVFP4` & `FP8_E4M3` kernels:
/// - Bytes `[0..2048]`: `256` pairs `(f32_even, f32_odd)` for packed `E2M1x2` bytes (`lo = even`, `hi = odd`)
/// - Bytes `[2048..3072]`: `256` `f32` values for `F8_E4M3` bytes
pub fn build_nvfp4_fp8_lut_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(3072);
    for byte in 0..256u32 {
        let lo = decode_e2m1_f32((byte & 0xF) as u8);
        let hi = decode_e2m1_f32(((byte >> 4) & 0xF) as u8);
        out.extend_from_slice(&lo.to_le_bytes());
        out.extend_from_slice(&hi.to_le_bytes());
    }
    for byte in 0..256u32 {
        let v = decode_fp8_e4m3_f32(byte as u8);
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 3072);
    out
}

// =============================================================================
// Part A: Dense GQA (`d = 128`) Kernels (Qwen2.5, Qwen3, Llama-3, Mistral)
// =============================================================================

/// Multi-token vectorized bias add in-place: `x[t, col] += bias[col]` (`dim` multiple of 4).
///
/// Launch with `grid = (((dim / 4) + 255) / 256, M, 1)`, `block = (256, 1, 1)`, `regs = 32`.
/// Params (20 bytes): `[p_x: u64, p_bias: u64, dim: u32]`.
pub fn emit_vec_add_bias_multi_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_bias
    a.ldc(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // dim
    a.s2r(7, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(9, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t

    // col = (cta_x * 256 + tid) * 4 (R10)
    a.imad_imm(10, 8, 256, 7, Ctrl::alu_stall().wait_bar(2));
    a.shf_l_imm(10, 10, 2, Ctrl::alu_stall().wait_bar(1));
    a.isetp(CmpOp::Ge, false, 0, 10, 6, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // p_bias += col * 4, p_x += (t * dim + col) * 4
    a.shf_l_imm(12, 10, 2, Ctrl::alu_stall());
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 12, Ctrl::stall(1));
    a.imad(14, 9, 6, 10, Ctrl::alu_stall());
    a.imad_imm(12, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::addr_stall());

    a.ldg(MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 20, 4, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.fadd(16, 16, 20, false, Ctrl::stall(1).wait_bar(3).wait_bar(4));
    a.fadd(17, 17, 21, false, Ctrl::stall(1));
    a.fadd(18, 18, 22, false, Ctrl::stall(1));
    a.fadd(19, 19, 23, false, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 2, 16, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "vec_add_bias_multi_f32_sm120".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Unified multi-token `d = 128` per-head optional QK-RMSNorm + full-128 NeoX or Interleaved RoPE,
/// writing directly into `p_dst[(dst_pos_base + t) * dst_tok_stride + h * 128 .. +128]`.
///
/// `flags`:
/// - bit 0 (`1`): apply per-head RMSNorm using `p_norm_w[0..128]` (Qwen3)
/// - bit 1 (`2`): interleaved `(2j, 2j+1)` RoPE pairs (Llama-3 / Mistral GGUF); `0` = NeoX `(j, j+64)` (Qwen2.5 / Qwen3)
///
/// Launch with `grid = (n_heads, M, 1)`, `block = (64, 1, 1)`, `smem = 16 B`, `barriers = 1`, `regs = 44`.
/// Params (64 bytes):
/// `[p_src: u64, p_norm_w: u64, p_cos: u64, p_sin: u64, p_dst: u64,
///   src_tok_stride: u32, dst_tok_stride: u32, pos_base: u32, dst_pos_base: u32, eps: f32, flags: u32]`.
pub fn emit_head_rope_d128_multi_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_src
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_norm_w
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_cos
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_sin
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_dst
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // src_tok_stride
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // dst_tok_stride
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // dst_pos_base
    a.ldc(16, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // eps
    a.ldc(17, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // flags
    a.s2r(18, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (0..63)
    a.s2r(19, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(20, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t

    // P1 = (flags & 1) != 0 (has_qk_norm), P2 = (flags & 2) != 0 (interleaved_rope)
    a.lop3_imm(21, 17, 1, RZ, 0xC0, Ctrl::stall(1).wait_bar(1));
    a.lop3_imm(22, 17, 2, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 1, 21, 0, Ctrl::stall(1));
    a.isetp_imm(CmpOp::Ne, false, 2, 22, 0, Ctrl::alu_stall().wait_bar(2));

    // Pair indices inside head:
    //   NeoX (!P2): idx0 = tid, idx1 = tid + 64
    //   Interleaved (P2): idx0 = tid * 2, idx1 = tid * 2 + 1
    a.shf_l_imm(21, 18, 1, Ctrl::stall(1)); // tid * 2
    a.iadd_imm(22, 18, 64, Ctrl::alu_stall()); // tid + 64
    a.iadd_imm(23, 21, 1, Ctrl::alu_stall()); // tid * 2 + 1
    a.sel(24, 21, 18, 2, false, Ctrl::stall(1)); // R24 = idx0
    a.sel(25, 23, 22, 2, false, Ctrl::alu_stall()); // R25 = idx1

    // src_head_base = t * src_tok_stride + h * 128 (R26)
    a.shf_l_imm(26, 19, 7, Ctrl::alu_stall()); // h * 128
    a.imad(26, 20, 12, 26, Ctrl::alu_stall());
    a.iadd(27, 26, 24, Ctrl::stall(1));
    a.iadd(28, 26, 25, Ctrl::alu_stall());
    a.imad_imm(30, 27, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(31, 27, 4, RZ, Ctrl::alu_stall());
    a.iadd64(30, 2, 30, Ctrl::addr_stall()); // &src[idx0]
    a.imad_imm(32, 28, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(33, 28, 4, RZ, Ctrl::alu_stall());
    a.iadd64(32, 2, 32, Ctrl::addr_stall()); // &src[idx1]

    // Load x0 (R26), x1 (R27) AND cos (R28), sin (R29) concurrently!
    a.ldg(MemWidth::B32, 26, 30, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 27, 32, desc_ur, 0, Ctrl::stall(1).wr(3));

    // cos/sin offset = ((pos_base + t) * 64 + tid) * 4
    a.iadd(21, 14, 20, Ctrl::alu_stall()); // pos
    a.shf_l_imm(21, 21, 6, Ctrl::alu_stall()); // pos * 64
    a.iadd(21, 21, 18, Ctrl::alu_stall()); // + tid
    a.imad_imm(30, 21, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(31, 21, 4, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 30, Ctrl::stall(1));
    a.iadd64(8, 8, 30, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 28, 6, desc_ur, 0, Ctrl::stall(1).wr(4)); // cos
    a.ldg(MemWidth::B32, 29, 8, desc_ur, 0, Ctrl::stall(1).wr(4)); // sin

    // Precompute dst pointers (&dst[idx0] -> R34:35, &dst[idx1] -> R36:37)
    a.iadd(21, 15, 20, Ctrl::alu_stall()); // dst_pos_base + t
    a.shf_l_imm(22, 19, 7, Ctrl::alu_stall()); // h * 128
    a.imad(22, 21, 13, 22, Ctrl::alu_stall());
    a.iadd(21, 22, 24, Ctrl::stall(1));
    a.iadd(22, 22, 25, Ctrl::alu_stall());
    a.imad_imm(34, 21, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(35, 21, 4, RZ, Ctrl::alu_stall());
    a.iadd64(34, 10, 34, Ctrl::addr_stall());
    a.imad_imm(36, 22, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(37, 22, 4, RZ, Ctrl::alu_stall());
    a.iadd64(36, 10, 36, Ctrl::addr_stall());

    // Optional per-head RMSNorm (uniform branch on P1 = has_qk_norm!)
    let l_after_norm = a.new_label();
    a.bra_p(Pred::NotP(1), l_after_norm, Ctrl::stall(5));

    a.fmul(30, 26, 26, Ctrl::alu_stall().wait_bar(3));
    a.ffma(30, 27, 27, 30, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 30, 31);
    a.shf_r_u32_imm(31, 18, 5, Ctrl::stall(1)); // warp (0 or 1)
    a.lop3_imm(32, 18, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane
    a.shf_l_imm(31, 31, 2, Ctrl::stall(1)); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 32, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 31, 30, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.mov_imm(31, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B64, 32, 31, 0, Ctrl::stall(2).wr(5));
    // Load norm weights w[idx0], w[idx1] while LDS finishes
    a.shf_l_imm(20, 24, 2, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(2, 4, 20, Ctrl::addr_stall());
    a.shf_l_imm(20, 25, 2, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 20, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 30, 2, desc_ur, 0, Ctrl::stall(1).wr(3)); // w0
    a.ldg(MemWidth::B32, 31, 4, desc_ur, 0, Ctrl::stall(1).wr(3)); // w1
    a.fadd(32, 32, 33, false, Ctrl::alu_stall().wait_bar(5));
    a.fmul_imm(32, 32, 1.0f32 / 128.0f32, Ctrl::alu_stall());
    a.fadd(32, 32, 16, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 32, 32, Ctrl::stall(4).wr(5));
    a.fmul(26, 26, 32, Ctrl::stall(1).wait_bar(5));
    a.fmul(27, 27, 32, Ctrl::alu_stall());
    a.fmul(26, 26, 30, Ctrl::stall(1).wait_bar(3));
    a.fmul(27, 27, 31, Ctrl::alu_stall());

    a.bind_label(l_after_norm);
    // Apply RoPE: y0 = x0 * cos - x1 * sin, y1 = x0 * sin + x1 * cos
    a.lop3_imm(32, 29, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall().wait_bar(3).wait_bar(4)); // -sin
    a.fmul(30, 26, 28, Ctrl::stall(1)); // x0 * cos
    a.fmul(31, 27, 28, Ctrl::alu_stall()); // x1 * cos
    a.ffma(30, 27, 32, 30, Ctrl::stall(1)); // y0 = x0*cos - x1*sin
    a.ffma(31, 26, 29, 31, Ctrl::alu_stall()); // y1 = x0*sin + x1*cos

    a.stg(MemWidth::B32, 34, 30, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 36, 31, desc_ur, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "head_rope_d128_multi_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 16,
        block_x: 64,
    }
}

/// Multi-token 8-warp Split-K causal GQA FlashDecoding (`d = 128`, non-gated FP32 KV).
///
/// Launch with `grid = (n_heads, M, 1)`, `block = (256, 1, 1)`, `smem = 4224 B`, `barriers = 1`, `regs = 56`.
/// Params (52 bytes):
/// `[p_q: u64, p_k: u64, p_v: u64, p_o: u64, pos_base: u32, n_kv: u32, gqa_ratio: u32, scale: f32, n_heads: u32]`.
pub fn emit_attention_causal_splitk_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_k
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_v
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_o
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // gqa_ratio
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // scale
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // n_heads
    a.s2r(15, SReg::TidX, Ctrl::stall(1).wr(2)); // tid
    a.s2r(16, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(17, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t_tok

    // seq_len = pos_base + t_tok + 1 (R10), warp = tid >> 5 (R18), lane = tid & 31 (R19)
    a.iadd(10, 10, 17, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.iadd_imm(10, 10, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(18, 15, 5, Ctrl::stall(1)); // warp
    a.lop3_imm(19, 15, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane

    // kv_h = h / gqa_ratio (R24)
    a.mov_imm(24, 0, Ctrl::stall(1));
    a.mov_reg(25, 16, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 25, 12, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(26, 12, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(26, 26, 1, Ctrl::alu_stall());
    a.iadd(25, 25, 26, Ctrl::stall(1));
    a.iadd_imm(24, 24, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[t_tok, h, lane*4..+4] -> R20..23 AND advance p_o -> R8:9
    a.imad(25, 17, 14, 16, Ctrl::alu_stall()); // t_tok * n_heads + h
    a.shf_l_imm(25, 25, 7, Ctrl::alu_stall()); // * 128
    a.imad_imm(25, 19, 4, 25, Ctrl::alu_stall()); // + lane * 4
    a.imad_imm(26, 25, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 25, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 26, Ctrl::stall(1));
    a.iadd64(8, 8, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));

    // Initial K/V pointers at s = warp:
    //   off_bytes = ((warp * n_kv + kv_h) * 128 + lane * 4) * 4 = (warp * n_kv + kv_h) * 512 + lane * 16
    a.imad(25, 18, 11, 24, Ctrl::alu_stall());
    a.imad_imm(26, 25, 512, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 25, 512, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::stall(1));
    a.iadd64(6, 6, 26, Ctrl::addr_stall());
    a.shf_l_imm(26, 19, 4, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::stall(1));
    a.iadd64(6, 6, 26, Ctrl::addr_stall());

    // Stride for +8 KV positions: R14:15 = 8 * n_kv * 512 = n_kv << 12
    a.shf_l_imm(14, 11, 12, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.fmul_imm(13, 13, std::f32::consts::LOG2_E, Ctrl::stall(1));

    for r in 28..32u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(32, (-1.0e30f32).to_bits(), Ctrl::stall(1)); // m
    a.mov_imm(33, 0, Ctrl::stall(1)); // l
    a.mov_reg(25, 18, Ctrl::alu_stall().wait_bar(3)); // s = warp

    // Pre-scale Q by scale * LOG2_E
    for r in 20..24u8 {
        a.fmul(r, r, 13, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }

    // Strided Split-K loop: s = warp, warp + 8, ... < seq_len
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 25, 10, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B128, 36, 4, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0)); // K
    a.ldg(MemWidth::B128, 40, 6, desc_ur, 0, Ctrl::stall(2).wr(4).rd(0)); // V
    a.iadd_imm(25, 25, 8, Ctrl::stall(1).wait_bar(0));
    a.iadd64(4, 4, 14, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::stall(1));

    a.fmul(44, 20, 36, Ctrl::stall(1).wait_bar(3));
    a.fmul(45, 21, 37, Ctrl::stall(1));
    a.fmul(46, 22, 38, Ctrl::stall(1));
    a.fmul(47, 23, 39, Ctrl::alu_stall());
    a.fadd(44, 44, 45, false, Ctrl::stall(1));
    a.fadd(46, 46, 47, false, Ctrl::alu_stall());
    a.fadd(44, 44, 46, false, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 44, 45);

    a.fmnmx(45, 32, 44, true, Ctrl::alu_stall()); // m_new
    a.fadd(46, 45, 32, true, Ctrl::stall(1)); // m - m_new
    a.fadd(47, 45, 44, true, Ctrl::alu_stall()); // score - m_new
    a.mufu(MufuOp::Ex2, 46, 46, Ctrl::stall(1).wr(3));
    a.mufu(MufuOp::Ex2, 47, 47, Ctrl::stall(4).wr(3));
    a.mov_reg(32, 45, Ctrl::stall(1));
    a.ffma(33, 33, 46, 47, Ctrl::stall(1).wait_bar(3));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 46, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.nop(Ctrl::stall(1).wait_bar(4));
    for i in 0..4u8 {
        a.ffma(28 + i, 47, 40 + i, 28 + i, Ctrl::stall(if i == 3 { 3 } else { 1 }));
    }
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    // 8-warp log-sum-exp merge via 4224 B SMEM
    a.shf_l_imm(34, 18, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 19, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 34, 32, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    a.mov_imm(34, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 36, 34, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 40, 34, 16, Ctrl::stall(2).wr(3));
    a.fmnmx(44, 36, 37, true, Ctrl::alu_stall().wait_bar(3));
    a.fmnmx(45, 38, 39, true, Ctrl::alu_stall());
    a.fmnmx(44, 44, 45, true, Ctrl::alu_stall());
    a.fmnmx(45, 40, 41, true, Ctrl::alu_stall());
    a.fmnmx(46, 42, 43, true, Ctrl::alu_stall());
    a.fmnmx(45, 45, 46, true, Ctrl::alu_stall());
    a.fmnmx(44, 44, 45, true, Ctrl::alu_stall()); // m_max

    a.fadd(45, 44, 32, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 45, 45, Ctrl::stall(4).wr(3));
    a.fmul(33, 33, 45, Ctrl::alu_stall().wait_bar(3));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 45, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.shf_l_imm(34, 18, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 19, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 34, 33, 32, Ctrl::stall(1).rd(0));
    a.shf_l_imm(35, 18, 9, Ctrl::alu_stall()); // warp * 512
    a.imad_imm(35, 19, 16, 35, Ctrl::alu_stall()); // + lane * 16
    a.sts(MemWidth::B128, 35, 28, 128, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 18, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Warp 0 reduces l_scaled[0..8] and warp accs[1..8] (addr in R34, never overlaps R36..43!)
    a.mov_imm(34, 32, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 36, 34, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 40, 34, 16, Ctrl::stall(2).wr(3));
    a.fadd(33, 36, 37, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(44, 38, 39, false, Ctrl::alu_stall());
    a.fadd(33, 33, 44, false, Ctrl::alu_stall());
    a.fadd(45, 40, 41, false, Ctrl::alu_stall());
    a.fadd(46, 42, 43, false, Ctrl::alu_stall());
    a.fadd(45, 45, 46, false, Ctrl::alu_stall());
    a.fadd(33, 33, 45, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 33, 33, Ctrl::stall(4).wr(2));

    a.shf_l_imm(34, 19, 4, Ctrl::alu_stall()); // lane * 16
    for w in 1..8i32 {
        a.lds(MemWidth::B128, 36, 34, 128 + w * 512, Ctrl::stall(2).wr(3));
        a.nop(Ctrl::stall(1).wait_bar(3));
        for i in 0..4u8 {
            a.fadd(28 + i, 28 + i, 36 + i, false, Ctrl::stall(if i == 3 { 6 } else { 1 }));
        }
    }
    a.nop(Ctrl::stall(1).wait_bar(2));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 33, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 8, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_splitk_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4224,
        block_x: 256,
    }
}

/// SMEM-tiled `Br = 8` causal GQA FlashAttention (`d = 128`, non-gated FP32 KV, 8× KV reuse during prefill!).
///
/// Launch with `grid = (n_heads, (m_real + 7) / 8, 1)`, `block = (256, 1, 1)`, `smem = 8192 B`, `barriers = 1`, `regs = 56`.
/// Params (52 bytes):
/// `[p_q: u64, p_k: u64, p_v: u64, p_o: u64, pos_base: u32, n_kv: u32, gqa_ratio: u32, scale: f32, n_heads | (m_real << 16)]`.
pub fn emit_attention_causal_br8_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_k
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_v
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_o
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // gqa
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // scale
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // n_heads | (m_real << 16)
    a.s2r(15, SReg::TidX, Ctrl::stall(1).wr(2)); // tid
    a.s2r(16, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(17, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_y

    a.shf_r_u32_imm(18, 15, 5, Ctrl::stall(1).wait_bar(2)); // warp (0..7)
    a.lop3_imm(19, 15, 31, RZ, 0xC0, Ctrl::stall(1)); // lane (0..31)
    a.lop3_imm(24, 14, 0xFFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(1)); // n_heads
    a.shf_r_u32_imm(14, 14, 16, Ctrl::alu_stall()); // m_real

    // t_tok = cta_y * 8 + warp (R25), P1 = (t_tok < m_real)
    a.shf_l_imm(25, 17, 3, Ctrl::alu_stall());
    a.iadd_imm(0, 25, 7, Ctrl::stall(1));
    a.iadd(25, 25, 18, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 25, 14, Ctrl::pred_stall());

    // blk_max_seq = pos_base + min(cta_y * 8 + 7, m_real - 1) + 1 (R26)
    a.iadd_imm(27, 14, -1, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 27, 0, Ctrl::pred_stall());
    a.sel(0, 27, 0, 0, false, Ctrl::alu_stall());
    a.iadd(0, 0, 10, Ctrl::alu_stall());
    a.iadd_imm(26, 0, 1, Ctrl::stall(1)); // blk_max_seq

    // my_seq_len = P1 ? (pos_base + t_tok + 1) : 0 (R27)
    a.iadd(27, 10, 25, Ctrl::alu_stall());
    a.iadd_imm(27, 27, 1, Ctrl::alu_stall());
    a.sel(27, 27, RZ, 1, false, Ctrl::stall(1));

    // kv_h = h / gqa (R0)
    a.mov_imm(0, 0, Ctrl::stall(1));
    a.mov_reg(36, 16, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 36, 12, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(37, 12, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(37, 37, 1, Ctrl::alu_stall());
    a.iadd(36, 36, 37, Ctrl::stall(1));
    a.iadd_imm(0, 0, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[t_tok, h, lane*4..+4] -> R20..23 (P1) & advance p_o -> R8:9
    a.imad(36, 25, 24, 16, Ctrl::alu_stall());
    a.shf_l_imm(36, 36, 7, Ctrl::alu_stall());
    a.imad_imm(36, 19, 4, 36, Ctrl::alu_stall());
    a.imad_imm(38, 36, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(39, 36, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 38, Ctrl::stall(1));
    a.iadd64(8, 8, 38, Ctrl::addr_stall());
    a.ldg_p(Pred::P(1), MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));

    // Cooperative K/V pointers at s = warp
    a.imad(36, 18, 11, 0, Ctrl::alu_stall());
    a.imad_imm(38, 36, 512, RZ, Ctrl::stall(1));
    a.imad_hi_imm(39, 36, 512, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());
    a.shf_l_imm(38, 19, 4, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());

    // SMEM addrs: R34 = lane*16 (rd), R35 = warp*512 + lane*16 (wr)
    a.shf_l_imm(34, 19, 4, Ctrl::alu_stall());
    a.imad_imm(35, 18, 512, 34, Ctrl::alu_stall());

    // Stride for +8 KV positions: R14:15 = n_kv << 12
    a.shf_l_imm(14, 11, 12, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.fmul_imm(13, 13, std::f32::consts::LOG2_E, Ctrl::stall(1));

    for r in 28..32u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(32, (-1.0e30f32).to_bits(), Ctrl::stall(1)); // m
    a.mov_imm(33, 0, Ctrl::stall(1)); // l
    a.mov_imm(10, 0, Ctrl::alu_stall().wait_bar(3)); // s_blk = 0

    for r in 20..24u8 {
        a.fmul(r, r, 13, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }

    let l_blk = a.new_label();
    let l_blk_done = a.new_label();
    a.bind_label(l_blk);
    a.isetp(CmpOp::Ge, false, 0, 10, 26, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_blk_done, Ctrl::stall(5));

    a.iadd(44, 10, 18, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 2, 44, 26, Ctrl::pred_stall());
    a.ldg_p(Pred::P(2), MemWidth::B128, 36, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B128, 40, 6, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.sts_p(Pred::P(2), MemWidth::B128, 35, 36, 0, Ctrl::stall(1).wait_bar(3).rd(0));
    a.sts_p(Pred::P(2), MemWidth::B128, 35, 40, 4096, Ctrl::stall(2).wait_bar(4).rd(0));
    a.iadd64(4, 4, 14, Ctrl::stall(1).wait_bar(0));
    a.iadd64(6, 6, 14, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));

    let l_tile_end = a.new_label();
    for k in 0..8i32 {
        let off = k * 512;
        a.iadd_imm(44, 10, k, Ctrl::alu_stall());
        a.isetp(CmpOp::Ge, false, 0, 44, 27, Ctrl::pred_stall());
        a.bra_p(Pred::P(0), l_tile_end, Ctrl::stall(5));

        a.lds(MemWidth::B128, 36, 34, off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B128, 40, 34, 4096 + off, Ctrl::stall(2).wr(4));
        a.fmul(44, 20, 36, Ctrl::stall(1).wait_bar(3));
        a.fmul(45, 21, 37, Ctrl::stall(1));
        a.fmul(46, 22, 38, Ctrl::stall(1));
        a.fmul(47, 23, 39, Ctrl::alu_stall());
        a.fadd(44, 44, 45, false, Ctrl::stall(1));
        a.fadd(46, 46, 47, false, Ctrl::alu_stall());
        a.fadd(44, 44, 46, false, Ctrl::alu_stall());
        emit_warp_sum_f32(&mut a, 44, 45);

        a.fmnmx(45, 32, 44, true, Ctrl::alu_stall());
        a.fadd(46, 45, 32, true, Ctrl::stall(1));
        a.fadd(47, 45, 44, true, Ctrl::alu_stall());
        a.mufu(MufuOp::Ex2, 46, 46, Ctrl::stall(1).wr(3));
        a.mufu(MufuOp::Ex2, 47, 47, Ctrl::stall(4).wr(3));
        a.mov_reg(32, 45, Ctrl::stall(1));
        a.ffma(33, 33, 46, 47, Ctrl::stall(1).wait_bar(3));
        for i in 0..4u8 {
            a.fmul(28 + i, 28 + i, 46, Ctrl::stall(if i == 3 { 6 } else { 1 }));
        }
        a.nop(Ctrl::stall(1).wait_bar(4));
        for i in 0..4u8 {
            a.ffma(28 + i, 47, 40 + i, 28 + i, Ctrl::stall(if i == 3 { 2 } else { 1 }));
        }
    }

    a.bind_label(l_tile_end);
    a.iadd_imm(10, 10, 8, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_blk, Ctrl::stall(5));

    a.bind_label(l_blk_done);
    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));

    a.mufu(MufuOp::Rcp, 33, 33, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 33, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 8, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_br8_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 8192,
        block_x: 256,
    }
}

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

/// Quantize multi-token FP32 K or V heads (`[M, n_kv, 128]`) into compressed `Q8_G32` KV cache:
/// - `p_dst_q[pos_base + t, h, 128]` (`i8`, 128 B/head)
/// - `p_dst_s[pos_base + t, h, 4]`   (`f32` per-32-elem symmetric scale, 16 B/head)
///
/// 3.56x smaller than FP32 KV -> fits 32K+ context for 28-36 layer Dense GQA models in 16 GiB VRAM!
/// Launch with `grid = (n_kv, M, 1)`, `block = (32, 1, 1)` (1 warp per `(h, t)`, 4 floats/lane).
/// Params (36 bytes): `[p_src: u64, p_dst_q: u64, p_dst_s: u64, pos_base: u32, n_kv: u32, src_tok_stride: u32]`.
pub fn emit_quantize_kv_q8g32_d128_multi_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_src
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dst_q
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_dst_s
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // src_tok_stride
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2)); // lane (0..31)
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h (0..n_kv-1)
    a.s2r(13, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t (0..M-1)

    // grp = lane >> 3 (R14, 0..3), sub = lane & 7 (R15, 0..7), P2 = (sub == 0)
    a.shf_r_u32_imm(14, 11, 3, Ctrl::stall(1).wait_bar(2));
    a.lop3_imm(15, 11, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 2, 15, 0, Ctrl::stall(1));

    // p_src += (t * src_tok_stride + h * 128 + lane * 4) * 4
    a.shf_l_imm(24, 12, 7, Ctrl::alu_stall().wait_bar(1)); // h * 128
    a.imad_imm(24, 11, 4, 24, Ctrl::alu_stall()); // + lane * 4
    a.imad(24, 13, 10, 24, Ctrl::alu_stall()); // + t * src_tok_stride
    a.imad_imm(26, 24, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 24, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 26, Ctrl::addr_stall());

    // Load 4 contiguous floats [lane*4..lane*4+4] into R16..19
    a.ldg(MemWidth::B128, 16, 2, desc_ur, 0, Ctrl::stall(2).wait_bar(0).wr(3));

    // dst_head = (pos_base + t) * n_kv + h (R25)
    a.iadd(25, 8, 13, Ctrl::alu_stall());
    a.imad(25, 25, 9, 12, Ctrl::alu_stall());

    // p_dst_q += dst_head * 128 + lane * 4 (64-bit safe)
    a.imad_imm(26, 25, 128, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 25, 128, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::addr_stall());
    a.shf_l_imm(26, 11, 2, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 26, Ctrl::addr_stall());

    // p_dst_s += dst_head * 16 + grp * 4 (64-bit safe)
    a.imad_imm(26, 25, 16, RZ, Ctrl::stall(1));
    a.imad_hi_imm(27, 25, 16, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 26, Ctrl::addr_stall());
    a.shf_l_imm(26, 14, 2, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 26, Ctrl::addr_stall());

    // Local amax (R24) across R16..19
    a.lop3_imm(24, 16, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(3));
    a.lop3_imm(26, 17, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(27, 18, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1));
    a.lop3_imm(28, 19, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::alu_stall());
    a.fmnmx(24, 24, 26, true, Ctrl::stall(1));
    a.fmnmx(27, 27, 28, true, Ctrl::alu_stall());
    a.fmnmx(24, 24, 27, true, Ctrl::alu_stall());

    // 8-lane subgroup max (xor 1, 2, 4) -> exact 32-elem group amax in R24
    for &delta in &[1u8, 2u8, 4u8] {
        a.shfl_bfly(26, 24, delta, Ctrl::stall(2).wr(4));
        a.fmnmx(24, 24, 26, true, Ctrl::alu_stall().wait_bar(4));
    }

    // scale = amax / 127 (R26), inv_s = (amax > 0) ? rcp(scale) : 0 (R28)
    a.fmul_imm(26, 24, 1.0f32 / 127.0f32, Ctrl::alu_stall());
    a.fsetp_imm(CmpOp::Gt, 3, 24, 0.0f32, Ctrl::pred_stall());
    a.mufu(MufuOp::Rcp, 28, 26, Ctrl::stall(2).wr(4));
    a.stg_p(Pred::P(2), MemWidth::B32, 6, 26, desc_ur, 0, Ctrl::stall(1).rd(0));
    a.mov_imm(29, 127.0f32.to_bits(), Ctrl::stall(1));
    a.mov_imm(30, (-127.0f32).to_bits(), Ctrl::alu_stall());
    a.sel(28, 28, RZ, 3, false, Ctrl::alu_stall().wait_bar(4));

    // Quantize R16..19 -> exact i8 via clamp([-127, 127]) + 0x4B40_0000 (ZERO F2I!)
    for r in 16..20u8 {
        a.fmul(r, r, 28, Ctrl::stall(if r == 19 { 6 } else { 1 }));
    }
    for r in 16..20u8 {
        a.fmnmx(r, r, 29, false, Ctrl::stall(if r == 19 { 6 } else { 1 }));
    }
    for r in 16..20u8 {
        a.fmnmx(r, r, 30, true, Ctrl::stall(if r == 19 { 6 } else { 1 }));
    }
    for r in 16..20u8 {
        a.fadd_imm(r, r, 12_582_912.0f32, Ctrl::stall(if r == 19 { 6 } else { 1 }));
    }
    a.prmt(24, 16, 0x0040, 17, Ctrl::stall(1).wait_bar(0));
    a.prmt(25, 18, 0x0040, 19, Ctrl::alu_stall());
    a.prmt(32, 24, 0x5410, 25, Ctrl::alu_stall());
    a.stg(MemWidth::B32, 4, 32, desc_ur, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "quantize_kv_q8g32_d128_multi_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Multi-token 8-warp Split-K causal GQA FlashDecoding (`d = 128`, non-gated `Q8_G32` KV, 3.56x less KV VRAM).
///
/// Launch with `grid = (n_heads, M, 1)`, `block = (256, 1, 1)`, `smem = 4224 B`, `barriers = 1`, `regs = 64`.
/// Params (68 bytes):
/// `[p_q: u64, p_kq: u64, p_ks: u64, p_vq: u64, p_vs: u64, p_o: u64,
///   pos_base: u32, n_kv: u32, gqa_ratio: u32, scale: f32, n_heads: u32]`.
pub fn emit_attention_causal_q8_splitk_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(34, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q (prologue only)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_kq
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_ks
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_vq
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_vs
    a.ldc64(24, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // p_o (preserved!)
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // gqa_ratio
    a.ldc(19, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // scale
    a.ldc(50, SM120_CBUF0_PARAM_BASE + 64, Ctrl::stall(1).wr(1)); // n_heads
    a.s2r(13, SReg::TidX, Ctrl::stall(1).wr(2)); // tid (0..255)
    a.s2r(51, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(52, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t_tok

    // seq_len = pos_base + t_tok + 1 (R11), warp = tid >> 5 (R12), lane = tid & 31 (R13)
    a.iadd(11, 11, 52, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.iadd_imm(11, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(12, 13, 5, Ctrl::stall(1)); // warp
    a.lop3_imm(13, 13, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane

    // kv_h = h / gqa_ratio (R53)
    a.mov_imm(53, 0, Ctrl::stall(1));
    a.mov_reg(38, 51, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 38, 15, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(39, 15, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(39, 39, 1, Ctrl::alu_stall());
    a.iadd(38, 38, 39, Ctrl::stall(1));
    a.iadd_imm(53, 53, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[t_tok, h, lane*4..+4] -> R20..23 AND advance p_o -> R24:25
    a.imad(38, 52, 50, 51, Ctrl::alu_stall()); // t_tok * n_heads + h
    a.shf_l_imm(38, 38, 7, Ctrl::alu_stall()); // * 128
    a.imad_imm(38, 13, 4, 38, Ctrl::alu_stall()); // + lane * 4
    a.imad_imm(40, 38, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(41, 38, 4, RZ, Ctrl::alu_stall());
    a.iadd64(34, 34, 40, Ctrl::stall(1));
    a.iadd64(24, 24, 40, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 34, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));

    // Initial KV pointers at s = warp (64-bit safe!)
    a.imad(38, 12, 14, 53, Ctrl::alu_stall()); // head0 = warp * n_kv + kv_h
    a.imad_imm(40, 38, 128, RZ, Ctrl::stall(1));
    a.imad_hi_imm(41, 38, 128, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 40, Ctrl::stall(1));
    a.iadd64(6, 6, 40, Ctrl::addr_stall());
    a.shf_l_imm(40, 13, 2, Ctrl::alu_stall()); // lane * 4
    a.mov_imm(41, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 40, Ctrl::stall(1));
    a.iadd64(6, 6, 40, Ctrl::addr_stall());

    a.shf_r_u32_imm(42, 13, 3, Ctrl::stall(1)); // grp = lane >> 3
    a.imad_imm(40, 38, 16, RZ, Ctrl::stall(1));
    a.imad_hi_imm(41, 38, 16, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 40, Ctrl::stall(1));
    a.iadd64(8, 8, 40, Ctrl::addr_stall());
    a.shf_l_imm(40, 42, 2, Ctrl::alu_stall()); // grp * 4
    a.mov_imm(41, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 40, Ctrl::stall(1));
    a.iadd64(8, 8, 40, Ctrl::addr_stall());

    // Strides for +8 KV positions: R16:17 = n_kv << 7 (scales), R14:15 = n_kv << 10 (quants)
    a.shf_l_imm(16, 14, 7, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.shf_l_imm(14, 14, 10, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.mov_imm(18, 0x4380_0000, Ctrl::stall(1)); // 256.0f bias
    a.fmul_imm(19, 19, std::f32::consts::LOG2_E, Ctrl::stall(1));

    for r in 28..32u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(32, (-1.0e30f32).to_bits(), Ctrl::stall(1)); // m
    a.mov_imm(33, 0, Ctrl::stall(1)); // l
    a.mov_reg(10, 12, Ctrl::alu_stall().wait_bar(3)); // s = warp

    for r in 20..24u8 {
        a.fmul(r, r, 19, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }

    // Strided Split-K loop: s = warp, warp + 8, ... < seq_len
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 10, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.ldg(MemWidth::B32, 38, 2, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0)); // kq (4 i8)
    a.ldg(MemWidth::B32, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3).rd(0)); // ks (f32)
    a.ldg(MemWidth::B32, 42, 6, desc_ur, 0, Ctrl::stall(1).wr(4).rd(0)); // vq (4 i8)
    a.ldg(MemWidth::B32, 41, 8, desc_ur, 0, Ctrl::stall(2).wr(4).rd(0)); // vs (f32)
    a.iadd_imm(10, 10, 8, Ctrl::stall(1).wait_bar(0));
    a.iadd64(2, 2, 14, Ctrl::stall(1));
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::stall(1));

    emit_unpack_4i8_to_f32(&mut a, 38, 18, 48, 44, Ctrl::alu_stall().wait_bar(3));
    a.fmul(49, 20, 44, Ctrl::stall(1));
    a.fmul(50, 21, 45, Ctrl::stall(1));
    a.fmul(51, 22, 46, Ctrl::stall(1));
    a.fmul(52, 23, 47, Ctrl::alu_stall());
    a.fadd(49, 49, 50, false, Ctrl::stall(1));
    a.fadd(51, 51, 52, false, Ctrl::alu_stall());
    a.fadd(49, 49, 51, false, Ctrl::alu_stall());
    a.fmul(49, 49, 40, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 49, 50);

    a.fmnmx(50, 32, 49, true, Ctrl::alu_stall()); // m_new
    a.fadd(51, 50, 32, true, Ctrl::stall(1));
    a.fadd(52, 50, 49, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 51, 51, Ctrl::stall(1).wr(3));
    a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(3));
    a.mov_reg(32, 50, Ctrl::stall(1));
    a.ffma(33, 33, 51, 52, Ctrl::stall(1).wait_bar(3));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 51, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }

    a.fmul(52, 52, 41, Ctrl::alu_stall().wait_bar(4)); // p * v_s
    emit_unpack_4i8_to_f32(&mut a, 42, 18, 48, 44, Ctrl::alu_stall());
    for i in 0..4u8 {
        a.ffma(28 + i, 52, 44 + i, 28 + i, Ctrl::stall(if i == 3 { 3 } else { 1 }));
    }
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    // 8-warp log-sum-exp merge via 4224 B SMEM (preserves p_o in R24:25!)
    a.shf_l_imm(34, 12, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 13, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 34, 32, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    a.mov_imm(34, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 36, 34, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 40, 34, 16, Ctrl::stall(2).wr(3));
    a.fmnmx(44, 36, 37, true, Ctrl::alu_stall().wait_bar(3));
    a.fmnmx(45, 38, 39, true, Ctrl::alu_stall());
    a.fmnmx(44, 44, 45, true, Ctrl::alu_stall());
    a.fmnmx(45, 40, 41, true, Ctrl::alu_stall());
    a.fmnmx(46, 42, 43, true, Ctrl::alu_stall());
    a.fmnmx(45, 45, 46, true, Ctrl::alu_stall());
    a.fmnmx(44, 44, 45, true, Ctrl::alu_stall()); // m_max

    a.fadd(45, 44, 32, true, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 45, 45, Ctrl::stall(4).wr(3));
    a.fmul(33, 33, 45, Ctrl::alu_stall().wait_bar(3));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 45, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.shf_l_imm(34, 12, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 13, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 34, 33, 32, Ctrl::stall(1).rd(0));
    a.shf_l_imm(35, 12, 9, Ctrl::alu_stall()); // warp * 512
    a.imad_imm(35, 13, 16, 35, Ctrl::alu_stall()); // + lane * 16
    a.sts(MemWidth::B128, 35, 28, 128, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 12, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.mov_imm(34, 32, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 36, 34, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 40, 34, 16, Ctrl::stall(2).wr(3));
    a.fadd(33, 36, 37, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(44, 38, 39, false, Ctrl::alu_stall());
    a.fadd(33, 33, 44, false, Ctrl::alu_stall());
    a.fadd(45, 40, 41, false, Ctrl::alu_stall());
    a.fadd(46, 42, 43, false, Ctrl::alu_stall());
    a.fadd(45, 45, 46, false, Ctrl::alu_stall());
    a.fadd(33, 33, 45, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 33, 33, Ctrl::stall(4).wr(2));

    a.shf_l_imm(34, 13, 4, Ctrl::alu_stall()); // lane * 16
    for w in 1..8i32 {
        a.lds(MemWidth::B128, 36, 34, 128 + w * 512, Ctrl::stall(2).wr(3));
        a.nop(Ctrl::stall(1).wait_bar(3));
        for i in 0..4u8 {
            a.fadd(28 + i, 28 + i, 36 + i, false, Ctrl::stall(if i == 3 { 6 } else { 1 }));
        }
    }
    a.nop(Ctrl::stall(1).wait_bar(2));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 33, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 24, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_q8_splitk_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 4224,
        block_x: 256,
    }
}

/// SMEM-tiled `Br = 8` causal GQA FlashAttention (`d = 128`, non-gated `Q8_G32` KV, `2,304 B` SMEM, 8x KV reuse).
///
/// Launch with `grid = (n_heads, (m_real + 7) / 8, 1)`, `block = (256, 1, 1)`, `smem = 2304 B`, `barriers = 1`, `regs = 64`.
/// Params (68 bytes):
/// `[p_q: u64, p_kq: u64, p_ks: u64, p_vq: u64, p_vs: u64, p_o: u64,
///   pos_base: u32, n_kv: u32, gqa_ratio: u32, scale: f32, n_heads | (m_real << 16)]`.
pub fn emit_attention_causal_q8_br8_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(38, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_q (prologue only)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_kq
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_ks
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_vq
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_vs
    a.ldc64(24, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // p_o (preserved!)
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // pos_base
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // n_kv
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1)); // gqa
    a.ldc(18, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // scale
    a.ldc(50, SM120_CBUF0_PARAM_BASE + 64, Ctrl::stall(1).wr(1)); // n_heads | (m_real << 16)
    a.s2r(19, SReg::TidX, Ctrl::stall(1).wr(2)); // tid
    a.s2r(51, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // h
    a.s2r(52, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // cta_y

    a.shf_r_u32_imm(13, 19, 5, Ctrl::stall(1).wait_bar(2)); // warp (0..7)
    a.lop3_imm(19, 19, 31, RZ, 0xC0, Ctrl::stall(1)); // lane (0..31)
    a.lop3_imm(53, 50, 0xFFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(1)); // n_heads
    a.shf_r_u32_imm(50, 50, 16, Ctrl::alu_stall()); // m_real

    // t_tok = cta_y * 8 + warp (R10), P1 = (t_tok < m_real)
    a.shf_l_imm(10, 52, 3, Ctrl::alu_stall());
    a.iadd_imm(0, 10, 7, Ctrl::stall(1));
    a.iadd(10, 10, 13, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 10, 50, Ctrl::pred_stall());

    // blk_max_seq = pos_base + min(cta_y * 8 + 7, m_real - 1) + 1 (R11)
    a.iadd_imm(52, 50, -1, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 52, 0, Ctrl::pred_stall());
    a.sel(0, 52, 0, 0, false, Ctrl::alu_stall());
    a.iadd(0, 0, 12, Ctrl::alu_stall());
    a.iadd_imm(11, 0, 1, Ctrl::stall(1));

    // my_seq_len = P1 ? (pos_base + t_tok + 1) : 0 (R12)
    a.iadd(12, 12, 10, Ctrl::alu_stall());
    a.iadd_imm(12, 12, 1, Ctrl::alu_stall());
    a.sel(12, 12, RZ, 1, false, Ctrl::stall(1));

    // P3 = ((lane & 7) == 0) for deduplicated K_s/V_s SMEM stores
    a.lop3_imm(0, 19, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 3, 0, 0, Ctrl::stall(1));

    // kv_h = h / gqa (R0)
    a.mov_imm(0, 0, Ctrl::stall(1));
    a.mov_reg(44, 51, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 44, 15, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(45, 15, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(45, 45, 1, Ctrl::alu_stall());
    a.iadd(44, 44, 45, Ctrl::stall(1));
    a.iadd_imm(0, 0, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[t_tok, h, lane*4..+4] -> R20..23 (predicated on P1) AND advance p_o -> R24:25
    a.imad(44, 10, 53, 51, Ctrl::alu_stall());
    a.shf_l_imm(44, 44, 7, Ctrl::alu_stall());
    a.imad_imm(44, 19, 4, 44, Ctrl::alu_stall());
    a.imad_imm(46, 44, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(47, 44, 4, RZ, Ctrl::alu_stall());
    a.iadd64(38, 38, 46, Ctrl::stall(1));
    a.iadd64(24, 24, 46, Ctrl::addr_stall());
    a.ldg_p(Pred::P(1), MemWidth::B128, 20, 38, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));

    // Cooperative K/V pointers at s = warp (64-bit safe!)
    a.imad(44, 13, 14, 0, Ctrl::alu_stall()); // warp * n_kv + kv_h
    a.imad_imm(46, 44, 128, RZ, Ctrl::stall(1));
    a.imad_hi_imm(47, 44, 128, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 46, Ctrl::stall(1));
    a.iadd64(6, 6, 46, Ctrl::addr_stall());
    a.shf_l_imm(46, 19, 2, Ctrl::alu_stall()); // lane * 4
    a.mov_imm(47, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 46, Ctrl::stall(1));
    a.iadd64(6, 6, 46, Ctrl::addr_stall());

    a.shf_r_u32_imm(37, 19, 3, Ctrl::stall(1)); // grp = lane >> 3
    a.imad_imm(46, 44, 16, RZ, Ctrl::stall(1));
    a.imad_hi_imm(47, 44, 16, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 46, Ctrl::stall(1));
    a.iadd64(8, 8, 46, Ctrl::addr_stall());
    a.shf_l_imm(46, 37, 2, Ctrl::alu_stall()); // grp * 4
    a.mov_imm(47, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 46, Ctrl::stall(1));
    a.iadd64(8, 8, 46, Ctrl::addr_stall());

    // SMEM addresses:
    //   R35 = lane * 4 (rd_q),  R34 = warp * 128 + lane * 4 (wr_q)
    //   R37 = grp * 4  (rd_s),  R36 = warp * 16  + grp * 4  (wr_s)
    a.shf_l_imm(35, 19, 2, Ctrl::stall(1));
    a.shf_l_imm(37, 37, 2, Ctrl::alu_stall());
    a.imad_imm(34, 13, 128, 35, Ctrl::stall(1));
    a.imad_imm(36, 13, 16, 37, Ctrl::stall(1));

    // Strides for +8 KV positions: R16:17 = n_kv << 7, R14:15 = n_kv << 10
    a.shf_l_imm(16, 14, 7, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.shf_l_imm(14, 14, 10, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.fmul_imm(52, 18, std::f32::consts::LOG2_E, Ctrl::stall(1)); // scale * LOG2_E
    a.mov_imm(18, 0x4380_0000, Ctrl::stall(1)); // 256.0f bias

    for r in 28..32u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(32, (-1.0e30f32).to_bits(), Ctrl::stall(1)); // m
    a.mov_imm(33, 0, Ctrl::stall(1)); // l
    a.mov_imm(10, 0, Ctrl::alu_stall().wait_bar(3)); // s_blk = 0

    for r in 20..24u8 {
        a.fmul(r, r, 52, Ctrl::stall(if r == 23 { 6 } else { 1 }));
    }

    // Outer KV tile loop: 8 Q8_G32 KV positions per step in 2,304 B SMEM!
    let l_blk = a.new_label();
    let l_blk_done = a.new_label();
    a.bind_label(l_blk);
    a.isetp(CmpOp::Ge, false, 0, 10, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_blk_done, Ctrl::stall(5));

    a.iadd(52, 10, 13, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 2, 52, 11, Ctrl::pred_stall());
    a.ldg_p(Pred::P(2), MemWidth::B32, 38, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 42, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg_p(Pred::P(2), MemWidth::B32, 41, 8, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.sts_p(Pred::P(2), MemWidth::B32, 34, 38, 0, Ctrl::stall(1).wait_bar(3).rd(0));
    a.sts_p(Pred::P(3), MemWidth::B32, 36, 40, 2048, Ctrl::stall(1).rd(0));
    a.sts_p(Pred::P(2), MemWidth::B32, 34, 42, 1024, Ctrl::stall(1).wait_bar(4).rd(0));
    a.sts_p(Pred::P(3), MemWidth::B32, 36, 41, 2176, Ctrl::stall(2).rd(0));
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(0));
    a.iadd64(4, 4, 16, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::stall(1));
    a.iadd64(8, 8, 16, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(6));

    let l_tile_end = a.new_label();
    for k in 0..8i32 {
        let q_off = k * 128;
        let s_off = k * 16;
        a.iadd_imm(52, 10, k, Ctrl::alu_stall());
        a.isetp(CmpOp::Ge, false, 0, 52, 12, Ctrl::pred_stall());
        a.bra_p(Pred::P(0), l_tile_end, Ctrl::stall(5));

        a.lds(MemWidth::B32, 38, 35, q_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 40, 37, 2048 + s_off, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 42, 35, 1024 + q_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B32, 41, 37, 2176 + s_off, Ctrl::stall(2).wr(4));

        emit_unpack_4i8_to_f32(&mut a, 38, 18, 48, 44, Ctrl::alu_stall().wait_bar(3));
        a.fmul(49, 20, 44, Ctrl::stall(1));
        a.fmul(50, 21, 45, Ctrl::stall(1));
        a.fmul(51, 22, 46, Ctrl::stall(1));
        a.fmul(52, 23, 47, Ctrl::alu_stall());
        a.fadd(49, 49, 50, false, Ctrl::stall(1));
        a.fadd(51, 51, 52, false, Ctrl::alu_stall());
        a.fadd(49, 49, 51, false, Ctrl::alu_stall());
        a.fmul(49, 49, 40, Ctrl::alu_stall());
        emit_warp_sum_f32(&mut a, 49, 50);

        a.fmnmx(50, 32, 49, true, Ctrl::alu_stall());
        a.fadd(51, 50, 32, true, Ctrl::stall(1));
        a.fadd(52, 50, 49, true, Ctrl::alu_stall());
        a.mufu(MufuOp::Ex2, 51, 51, Ctrl::stall(1).wr(3));
        a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(3));
        a.mov_reg(32, 50, Ctrl::stall(1));
        a.ffma(33, 33, 51, 52, Ctrl::stall(1).wait_bar(3));
        for i in 0..4u8 {
            a.fmul(28 + i, 28 + i, 51, Ctrl::stall(if i == 3 { 6 } else { 1 }));
        }

        a.fmul(52, 52, 41, Ctrl::alu_stall().wait_bar(4));
        emit_unpack_4i8_to_f32(&mut a, 42, 18, 48, 44, Ctrl::alu_stall());
        for i in 0..4u8 {
            a.ffma(28 + i, 52, 44 + i, 28 + i, Ctrl::stall(if i == 3 { 2 } else { 1 }));
        }
    }

    a.bind_label(l_tile_end);
    a.iadd_imm(10, 10, 8, Ctrl::stall(1));
    a.bar_sync(Ctrl::stall(6));
    a.bra(l_blk, Ctrl::stall(5));

    a.bind_label(l_blk_done);
    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));

    a.mufu(MufuOp::Rcp, 33, 33, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for i in 0..4u8 {
        a.fmul(28 + i, 28 + i, 33, Ctrl::stall(if i == 3 { 6 } else { 1 }));
    }
    a.stg(MemWidth::B128, 24, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_causal_q8_br8_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 2304,
        block_x: 256,
    }
}

// =============================================================================
// Part B: Native W4A16_NVFP4 + FP8_E4M3 + BF16 SafeTensors Kernels
// =============================================================================

/// Zero-DMA GPU `BF16` token embedding lookup (`token_embd[tok_id, 0..H]` -> `out[t, 0..H]` f32).
///
/// Launch with `grid = (M, 1, 1)`, `block = (256, 1, 1)`, `regs = 32`.
/// Params (28 bytes): `[p_emb_bf16: u64, p_toks: u64, p_out: u64, hidden_dim: u32]`.
pub fn emit_embed_lookup_bf16_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_emb_bf16
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_toks
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_out
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // H
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // t

    // Load tok_id = p_toks[t] -> R11
    a.shf_l_imm(12, 10, 2, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(13, 0, Ctrl::alu_stall().wait_bar(1));
    a.iadd64(4, 4, 12, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 11, 4, desc_ur, 0, Ctrl::stall(2).wait_bar(0).wr(3));

    // Advance p_out += t * H * 4
    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall());
    a.imad(12, 10, 14, RZ, Ctrl::stall(1));
    a.imad_hi(13, 10, 14, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 12, Ctrl::addr_stall());

    // Advance p_emb_bf16 += tok_id * H * 2
    a.shf_l_imm(14, 8, 1, Ctrl::alu_stall().wait_bar(3));
    a.imad(12, 11, 14, RZ, Ctrl::stall(1));
    a.imad_hi(13, 11, 14, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::addr_stall());

    // Loop col = tid * 4; while col < H: LDG.64 (4 bf16) -> 4 f32 -> STG.128; col += 1024
    a.shf_l_imm(15, 9, 2, Ctrl::alu_stall());
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 15, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.shf_l_imm(12, 15, 1, Ctrl::alu_stall()); // col * 2
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(16, 2, 12, Ctrl::addr_stall());
    a.ldg(MemWidth::B64, 18, 16, desc_ur, 0, Ctrl::stall(1).wr(3));

    a.shf_l_imm(12, 15, 2, Ctrl::alu_stall()); // col * 4
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(16, 6, 12, Ctrl::addr_stall());
    a.iadd_imm(15, 15, 1024, Ctrl::stall(1));

    a.shf_l_imm(20, 18, 16, Ctrl::stall(1).wait_bar(3));
    a.lop3_imm(21, 18, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1));
    a.shf_l_imm(22, 19, 16, Ctrl::stall(1));
    a.lop3_imm(23, 19, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 16, 20, desc_ur, 0, Ctrl::stall(2));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "embed_lookup_bf16_f32_sm120".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Multi-token `BF16` GEMV (`y[t, n] = sum_k W_bf16[n, k] * x[t, k]`, `K` multiple of 8).
///
/// Launch with `grid = ((N + 7) / 8, M, 1)`, `block = (256, 1, 1)`, `regs = 44`.
/// Params (32 bytes): `[p_w: u64, p_x: u64, p_y: u64, n_rows: u32, k_dim: u32]`.
pub fn emit_gemv_bf16_multi_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_y
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // N
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // K
    a.s2r(10, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t

    a.shf_r_u32_imm(13, 10, 5, Ctrl::stall(1).wait_bar(2)); // warp
    a.lop3_imm(14, 10, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane
    a.imad_imm(15, 11, 8, 13, Ctrl::alu_stall()); // row
    a.isetp(CmpOp::Ge, false, 0, 15, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // p_w += row * K * 2, p_x += t * K * 4, p_y += (t * N + row) * 4
    a.shf_l_imm(16, 9, 1, Ctrl::alu_stall());
    a.imad(18, 15, 16, RZ, Ctrl::stall(1));
    a.imad_hi(19, 15, 16, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    a.shf_l_imm(16, 9, 2, Ctrl::alu_stall());
    a.imad(18, 12, 16, RZ, Ctrl::stall(1));
    a.imad_hi(19, 12, 16, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    a.imad(16, 12, 8, 15, Ctrl::alu_stall());
    a.imad_imm(18, 16, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(19, 16, 4, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    // Loop col = lane * 8; while col < K: LDG.128 (8 bf16) + 2x LDG.128 (8 f32); col += 256
    a.mov_imm(20, 0, Ctrl::stall(1)); // acc
    a.shf_l_imm(17, 14, 3, Ctrl::alu_stall().wait_bar(0));
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 9, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.shf_l_imm(18, 17, 1, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(22, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 17, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 4, 18, Ctrl::addr_stall());

    a.ldg(MemWidth::B128, 28, 22, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 32, 24, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 36, 24, desc_ur, 16, Ctrl::stall(2).wr(4));
    a.iadd_imm(17, 17, 256, Ctrl::stall(1));

    a.shf_l_imm(22, 28, 16, Ctrl::stall(1).wait_bar(3));
    a.lop3_imm(23, 28, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1));
    a.shf_l_imm(24, 29, 16, Ctrl::stall(1));
    a.lop3_imm(25, 29, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall().wait_bar(4));
    a.ffma(20, 22, 32, 20, Ctrl::alu_stall());
    a.ffma(20, 23, 33, 20, Ctrl::alu_stall());
    a.ffma(20, 24, 34, 20, Ctrl::alu_stall());
    a.ffma(20, 25, 35, 20, Ctrl::alu_stall());

    a.shf_l_imm(22, 30, 16, Ctrl::stall(1));
    a.lop3_imm(23, 30, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1));
    a.shf_l_imm(24, 31, 16, Ctrl::stall(1));
    a.lop3_imm(25, 31, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(20, 22, 36, 20, Ctrl::alu_stall());
    a.ffma(20, 23, 37, 20, Ctrl::alu_stall());
    a.ffma(20, 24, 38, 20, Ctrl::alu_stall());
    a.ffma(20, 25, 39, 20, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);
    a.isetp_imm(CmpOp::Eq, false, 0, 14, 0, Ctrl::pred_stall());
    a.stg_p(Pred::P(0), MemWidth::B32, 6, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_bf16_multi_f32_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Helper: cooperatively load the `3,072`-byte `NVFP4 + FP8` LUT (`p_lut` in `r_lut:r_lut+1`, `tid` in `r_tid`)
/// into SMEM `[0..3072]` using 256 threads (`3 x LDG.32` + `3 x STS.32` + `BAR.SYNC`).
fn emit_load_lut_3072_to_smem(a: &mut Sm120Asm, r_lut: u8, r_tid: u8, desc_ur: u8, r_tmp: u8) {
    // Each thread loads bytes at tid*4, tid*4 + 1024, tid*4 + 2048
    a.shf_l_imm(r_tmp, r_tid, 2, Ctrl::alu_stall()); // off = tid * 4 (0..1020)
    a.mov_imm(r_tmp + 1, 0, Ctrl::alu_stall());
    a.iadd64(r_tmp + 2, r_lut, r_tmp, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, r_tmp + 4, r_tmp + 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, r_tmp + 5, r_tmp + 2, desc_ur, 1024, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, r_tmp + 6, r_tmp + 2, desc_ur, 2048, Ctrl::stall(2).wr(3));
    a.sts(MemWidth::B32, r_tmp, r_tmp + 4, 0, Ctrl::stall(1).wait_bar(3).rd(0));
    a.sts(MemWidth::B32, r_tmp, r_tmp + 5, 1024, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B32, r_tmp, r_tmp + 6, 2048, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
}

/// Helper: cooperatively load the `1,024`-byte `FP8_E4M3` LUT (`p_lut_fp8` in `r_lut:r_lut+1`, `tid` in `r_tid`)
/// into SMEM `[0..1024]` using 256 threads (`1 x LDG.32` + `1 x STS.32` + `BAR.SYNC`).
fn emit_load_lut_1024_to_smem(a: &mut Sm120Asm, r_lut: u8, r_tid: u8, desc_ur: u8, r_tmp: u8) {
    a.shf_l_imm(r_tmp, r_tid, 2, Ctrl::alu_stall());
    a.mov_imm(r_tmp + 1, 0, Ctrl::alu_stall());
    a.iadd64(r_tmp + 2, r_lut, r_tmp, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, r_tmp + 4, r_tmp + 2, desc_ur, 0, Ctrl::stall(2).wr(3));
    a.sts(MemWidth::B32, r_tmp, r_tmp + 4, 0, Ctrl::stall(2).wait_bar(3).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
}

/// Native `W4A16_NVFP4` (`E2M1x2` + `F8_E4M3` per-16 scale + `F32` global scale) multi-token GEMV.
/// Reads raw HuggingFace/ModelOpt `SafeTensors` NVFP4 tensors directly with ZERO repacking and 0.0 ULP LUT exactness!
///
/// Launch with `grid = ((N + 7) / 8, M, 1)`, `block = (256, 1, 1)`, `smem = 3072 B`, `barriers = 1`, `regs = 56`.
/// Params (52 bytes):
/// `[p_w: u64, p_s: u64, p_x: u64, p_y: u64, p_lut: u64, n_rows: u32, k_dim: u32, global_scale: f32]`.
pub fn emit_gemv_nvfp4_e4m3_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_s
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_y
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_lut (3072 B)
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // N
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // K
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // global_scale
    a.s2r(15, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(16, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(17, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t

    // Load 3072 B LUT into SMEM BEFORE any thread exits (all 256 threads hit BAR.SYNC!)
    a.nop(Ctrl::stall(1).wait_bar(0).wait_bar(1).wait_bar(2));
    emit_load_lut_3072_to_smem(&mut a, 10, 15, desc_ur, 20);

    a.shf_r_u32_imm(18, 15, 5, Ctrl::stall(1)); // warp
    a.lop3_imm(19, 15, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane
    a.imad_imm(10, 16, 8, 18, Ctrl::alu_stall()); // row
    a.isetp(CmpOp::Ge, false, 0, 10, 12, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Advance row pointers:
    //   p_w += row * (K / 2), p_s += row * (K / 16), p_x += t * K * 4, p_y += (t * N + row) * 4
    a.shf_r_u32_imm(20, 13, 1, Ctrl::alu_stall()); // K / 2
    a.imad(22, 10, 20, RZ, Ctrl::stall(1));
    a.imad_hi(23, 10, 20, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 22, Ctrl::addr_stall());

    a.shf_r_u32_imm(20, 13, 4, Ctrl::alu_stall()); // K / 16
    a.imad(22, 10, 20, RZ, Ctrl::stall(1));
    a.imad_hi(23, 10, 20, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 22, Ctrl::addr_stall());

    a.shf_l_imm(20, 13, 2, Ctrl::alu_stall()); // K * 4
    a.imad(22, 17, 20, RZ, Ctrl::stall(1));
    a.imad_hi(23, 17, 20, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 22, Ctrl::addr_stall());

    a.imad(20, 17, 12, 10, Ctrl::alu_stall());
    a.imad_imm(22, 20, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(23, 20, 4, RZ, Ctrl::alu_stall());
    a.iadd64(8, 8, 22, Ctrl::addr_stall());

    // Main K-loop: each lane handles 16 elements (1 NVFP4 scale group) per step -> stride 512!
    a.mov_imm(11, 0, Ctrl::stall(1)); // acc (R11)
    a.shf_l_imm(15, 19, 4, Ctrl::alu_stall()); // col = lane * 16 (R15)
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 15, 13, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Addresses: p_w + col/2 (R20:21), p_s + col/16 (R22:23), p_x + col*4 (R24:25)
    a.shf_r_u32_imm(20, 15, 1, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(20, 2, 20, Ctrl::addr_stall());

    a.shf_r_u32_imm(22, 15, 4, Ctrl::stall(1));
    a.mov_imm(23, 0, Ctrl::alu_stall());
    a.iadd64(22, 4, 22, Ctrl::addr_stall());
    a.lop3_imm(28, 22, 3, RZ, 0xC0, Ctrl::stall(1)); // byte_lane = p_s_cur & 3
    a.lop3_imm(22, 22, 0xFFFF_FFFC, RZ, 0xC0, Ctrl::alu_stall()); // 4-byte aligned p_s_cur

    a.shf_l_imm(24, 15, 2, Ctrl::stall(1));
    a.mov_imm(25, 0, Ctrl::alu_stall());
    a.iadd64(24, 6, 24, Ctrl::addr_stall());

    a.ldg(MemWidth::B64, 26, 20, desc_ur, 0, Ctrl::stall(1).wr(3)); // R26:27 = 8 packed E2M1x2 bytes
    a.ldg(MemWidth::B32, 29, 22, desc_ur, 0, Ctrl::stall(1).wr(3)); // R29 = 4-byte aligned FP8_E4M3 scales word
    a.ldg(MemWidth::B128, 32, 24, desc_ur, 0, Ctrl::stall(1).wr(4)); // x[0..4]
    a.ldg(MemWidth::B128, 36, 24, desc_ur, 16, Ctrl::stall(1).wr(4)); // x[4..8]
    a.ldg(MemWidth::B128, 40, 24, desc_ur, 32, Ctrl::stall(1).wr(5)); // x[8..12]
    a.ldg(MemWidth::B128, 44, 24, desc_ur, 48, Ctrl::stall(2).wr(5)); // x[12..16]
    a.iadd_imm(15, 15, 512, Ctrl::stall(1));

    // Extract scale byte (byte_lane in R28) from R29 using proven B32 + SEL, decode via SMEM[2048 + s_byte * 4]
    a.lop3_imm(30, 28, 2, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 1, 30, 0, Ctrl::pred_stall()); // P1 = (byte_lane & 2) != 0
    a.lop3_imm(30, 28, 1, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 2, 30, 0, Ctrl::pred_stall()); // P2 = (byte_lane & 1) != 0
    a.shf_r_u32_imm(30, 29, 16, Ctrl::alu_stall().wait_bar(3));
    a.sel(28, 30, 29, 1, false, Ctrl::alu_stall());
    a.shf_r_u32_imm(30, 28, 8, Ctrl::alu_stall());
    a.sel(28, 30, 28, 2, false, Ctrl::alu_stall());
    a.lop3_imm(28, 28, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(28, 28, 2, Ctrl::alu_stall());
    a.lds(MemWidth::B32, 29, 28, 2048, Ctrl::stall(1).wr(3));

    // Extract 8 packed bytes -> 8 SMEM offsets (byte * 8) -> 8 x LDS.64 -> dot16 (R30)!
    a.mov_imm(30, 0, Ctrl::stall(1));
    a.nop(Ctrl::stall(1).wait_bar(4));
    for word_idx in 0..2usize {
        let wreg = 26 + word_idx as u8;
        if word_idx == 1 {
            a.nop(Ctrl::stall(1).wait_bar(5));
        }
        for b in 0..4usize {
            let x_base = 32 + (word_idx * 8 + b * 2) as u8;
            if b == 0 {
                a.lop3_imm(20, wreg, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
            } else {
                a.shf_r_u32_imm(20, wreg, (b * 8) as u32, Ctrl::alu_stall());
                a.lop3_imm(20, 20, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
            }
            a.shf_l_imm(20, 20, 3, Ctrl::alu_stall()); // byte * 8
            a.lds(MemWidth::B64, 48, 20, 0, Ctrl::stall(2).wr(4)); // R48=w_even, R49=w_odd
            a.ffma(30, 48, x_base, 30, Ctrl::alu_stall().wait_bar(4));
            a.ffma(30, 49, x_base + 1, 30, Ctrl::alu_stall());
        }
    }
    a.ffma(11, 30, 29, 11, Ctrl::alu_stall().wait_bar(3));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 11, 20);
    a.fmul(11, 11, 14, Ctrl::alu_stall()); // * global_scale (weight_scale_2)
    a.isetp_imm(CmpOp::Eq, false, 0, 19, 0, Ctrl::pred_stall());
    a.stg_p(Pred::P(0), MemWidth::B32, 8, 11, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_nvfp4_e4m3_f32_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 3072,
        block_x: 256,
    }
}

/// Native `FP8_E4M3` + `F32` tensor-scale multi-token GEMV.
/// Reads raw SafeTensors `F8_E4M3` weight matrices directly with 0.0 ULP LUT exactness!
///
/// Launch with `grid = ((N + 7) / 8, M, 1)`, `block = (256, 1, 1)`, `smem = 1024 B`, `barriers = 1`, `regs = 48`.
/// Params (44 bytes):
/// `[p_w: u64, p_x: u64, p_y: u64, p_lut_fp8: u64, n_rows: u32, k_dim: u32, weight_scale: f32]`.
pub fn emit_gemv_fp8_e4m3_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_y
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_lut_fp8 (1024 B)
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // N
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // weight_scale
    a.s2r(13, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(14, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(15, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // t

    a.nop(Ctrl::stall(1).wait_bar(0).wait_bar(1).wait_bar(2));
    emit_load_lut_1024_to_smem(&mut a, 8, 13, desc_ur, 20);

    a.shf_r_u32_imm(16, 13, 5, Ctrl::stall(1)); // warp
    a.lop3_imm(17, 13, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane
    a.imad_imm(18, 14, 8, 16, Ctrl::alu_stall()); // row
    a.isetp(CmpOp::Ge, false, 0, 18, 10, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // p_w += row * K, p_x += t * K * 4, p_y += (t * N + row) * 4
    a.imad(20, 18, 11, RZ, Ctrl::stall(1));
    a.imad_hi(21, 18, 11, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 20, Ctrl::addr_stall());

    a.shf_l_imm(19, 11, 2, Ctrl::alu_stall());
    a.imad(20, 15, 19, RZ, Ctrl::stall(1));
    a.imad_hi(21, 15, 19, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 20, Ctrl::addr_stall());

    a.imad(19, 15, 10, 18, Ctrl::alu_stall());
    a.imad_imm(20, 19, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(21, 19, 4, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 20, Ctrl::addr_stall());

    // Loop col = lane * 8; while col < K: LDG.64 (8 fp8) + 2x LDG.128 (8 f32); col += 256
    a.mov_imm(8, 0, Ctrl::stall(1)); // acc
    a.shf_l_imm(9, 17, 3, Ctrl::alu_stall()); // col
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 9, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.mov_reg(20, 9, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(20, 2, 20, Ctrl::addr_stall());

    a.shf_l_imm(22, 9, 2, Ctrl::stall(1));
    a.mov_imm(23, 0, Ctrl::alu_stall());
    a.iadd64(22, 4, 22, Ctrl::addr_stall());

    a.ldg(MemWidth::B64, 24, 20, desc_ur, 0, Ctrl::stall(1).wr(3)); // 8 FP8 bytes in R24:25
    a.ldg(MemWidth::B128, 28, 22, desc_ur, 0, Ctrl::stall(1).wr(4)); // x[0..4]
    a.ldg(MemWidth::B128, 32, 22, desc_ur, 16, Ctrl::stall(2).wr(4)); // x[4..8]
    a.iadd_imm(9, 9, 256, Ctrl::stall(1));

    a.nop(Ctrl::stall(1).wait_bar(3).wait_bar(4));
    for word_idx in 0..2usize {
        let wreg = 24 + word_idx as u8;
        // Extract all 4 byte offsets (byte * 4) into R36..39, then 4 pipelined LDS.32 -> R40..43!
        a.lop3_imm(36, wreg, 0xFF, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(37, wreg, 8, Ctrl::stall(1));
        a.shf_r_u32_imm(38, wreg, 16, Ctrl::stall(1));
        a.shf_r_u32_imm(39, wreg, 24, Ctrl::alu_stall());
        a.shf_l_imm(36, 36, 2, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0xFF, RZ, 0xC0, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0xFF, RZ, 0xC0, Ctrl::stall(1));
        a.shf_l_imm(39, 39, 2, Ctrl::alu_stall());
        a.shf_l_imm(37, 37, 2, Ctrl::stall(1));
        a.shf_l_imm(38, 38, 2, Ctrl::alu_stall());

        a.lds(MemWidth::B32, 40, 36, 0, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 41, 37, 0, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 42, 38, 0, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 43, 39, 0, Ctrl::stall(2).wr(3));
        let xb = 28 + (word_idx * 4) as u8;
        a.ffma(8, 40, xb, 8, Ctrl::alu_stall().wait_bar(3));
        a.ffma(8, 41, xb + 1, 8, Ctrl::alu_stall());
        a.ffma(8, 42, xb + 2, 8, Ctrl::alu_stall());
        a.ffma(8, 43, xb + 3, 8, Ctrl::alu_stall());
    }
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 8, 20);
    a.fmul(8, 8, 12, Ctrl::alu_stall()); // * weight_scale
    a.isetp_imm(CmpOp::Eq, false, 0, 17, 0, Ctrl::pred_stall());
    a.stg_p(Pred::P(0), MemWidth::B32, 6, 8, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_fp8_e4m3_f32_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 256,
    }
}

/// Dequantize native `W4A16_NVFP4` (`[N, K/2]` E2M1x2 + `[N, K/16]` FP8_E4M3 + `global_scale`) -> `[N, K]` `BF16`
/// to feed `102.7 TFLOP/s` `gemm_128x128_sm120(HmmaBf16)` during Tensor Core prefill!
///
/// Launch with `grid = (((K / 16) + 255) / 256, (N + 3) / 4, 1)`, `block = (256, 1, 1)`, `smem = 3072 B`, `barriers = 1`, `regs = 56`.
/// Params (44 bytes): `[p_w: u64, p_s: u64, p_out_bf16: u64, p_lut: u64, n_rows: u32, k_dim: u32, global_scale: f32]`.
pub fn emit_dequant_nvfp4_to_bf16_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_s
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_out_bf16
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_lut
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // N
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // global_scale
    a.s2r(13, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(14, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(15, SReg::CtaIdY, Ctrl::stall(2).wr(2));

    a.nop(Ctrl::stall(1).wait_bar(0).wait_bar(1).wait_bar(2));
    emit_load_lut_3072_to_smem(&mut a, 8, 13, desc_ur, 20);

    // grp = cta_x * 256 + tid (R16), col = grp * 16 (R17)
    a.imad_imm(16, 14, 256, 13, Ctrl::alu_stall());
    a.shf_l_imm(17, 16, 4, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Loop r_idx = 0..4 (row = cta_y * 4 + r_idx)
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall()); // row = cta_y * 4
    a.mov_imm(19, 4, Ctrl::stall(1)); // rem_rows = 4
    let l_row = a.new_label();
    a.bind_label(l_row);
    a.isetp(CmpOp::Ge, false, 0, 18, 10, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // w_off = row * (K/2) + grp * 8, s_off = row * (K/16) + grp, out_off = (row * K + col) * 2
    a.shf_r_u32_imm(20, 11, 1, Ctrl::alu_stall());
    a.imad(22, 18, 20, RZ, Ctrl::stall(1));
    a.imad_hi(23, 18, 20, RZ, Ctrl::alu_stall());
    a.iadd64(22, 2, 22, Ctrl::addr_stall());
    a.shf_l_imm(20, 16, 3, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(22, 22, 20, Ctrl::addr_stall()); // p_w_cur

    a.shf_r_u32_imm(20, 11, 4, Ctrl::alu_stall());
    a.imad(24, 18, 20, RZ, Ctrl::stall(1));
    a.imad_hi(25, 18, 20, RZ, Ctrl::alu_stall());
    a.iadd64(24, 4, 24, Ctrl::addr_stall());
    a.mov_reg(20, 16, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(24, 24, 20, Ctrl::addr_stall()); // p_s_cur
    a.lop3_imm(32, 24, 3, RZ, 0xC0, Ctrl::stall(1)); // byte_lane = p_s_cur & 3
    a.lop3_imm(24, 24, 0xFFFF_FFFC, RZ, 0xC0, Ctrl::alu_stall()); // 4-byte aligned p_s_cur

    a.imad(26, 18, 11, 17, Ctrl::alu_stall());
    a.imad_imm(28, 26, 2, RZ, Ctrl::stall(1));
    a.imad_hi_imm(29, 26, 2, RZ, Ctrl::alu_stall());
    a.iadd64(28, 6, 28, Ctrl::addr_stall()); // p_out_cur

    a.ldg(MemWidth::B64, 30, 22, desc_ur, 0, Ctrl::stall(1).wr(3)); // 8 packed bytes in R30:31
    a.ldg(MemWidth::B32, 33, 24, desc_ur, 0, Ctrl::stall(2).wr(3)); // 4-byte aligned FP8 scale word

    a.lop3_imm(34, 32, 2, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 1, 34, 0, Ctrl::pred_stall());
    a.lop3_imm(34, 32, 1, RZ, 0xC0, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 2, 34, 0, Ctrl::pred_stall());
    a.shf_r_u32_imm(34, 33, 16, Ctrl::alu_stall().wait_bar(3));
    a.sel(32, 34, 33, 1, false, Ctrl::alu_stall());
    a.shf_r_u32_imm(34, 32, 8, Ctrl::alu_stall());
    a.sel(32, 34, 32, 2, false, Ctrl::alu_stall());
    a.lop3_imm(32, 32, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(32, 32, 2, Ctrl::alu_stall());
    a.lds(MemWidth::B32, 33, 32, 2048, Ctrl::stall(2).wr(3));
    a.fmul(33, 33, 12, Ctrl::alu_stall().wait_bar(3)); // eff_scale = e4m3(s) * global_scale

    // Decode 8 packed bytes -> 8 packed BF16x2 u32s in R40..47 -> 2 x STG.128!
    for word_idx in 0..2usize {
        let wreg = 30 + word_idx as u8;
        for b in 0..4usize {
            let dst_bf16 = 40 + (word_idx * 4 + b) as u8;
            if b == 0 {
                a.lop3_imm(20, wreg, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
            } else {
                a.shf_r_u32_imm(20, wreg, (b * 8) as u32, Ctrl::alu_stall());
                a.lop3_imm(20, 20, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
            }
            a.shf_l_imm(20, 20, 3, Ctrl::alu_stall());
            a.lds(MemWidth::B64, 34, 20, 0, Ctrl::stall(2).wr(4)); // R34=w0, R35=w1
            a.fmul(34, 34, 33, Ctrl::stall(1).wait_bar(4));
            a.fmul(35, 35, 33, Ctrl::alu_stall());
            a.f2fp_bf16_pack(dst_bf16, 35, 34, Ctrl::alu_stall());
        }
    }
    a.stg(MemWidth::B128, 28, 40, desc_ur, 0, Ctrl::stall(1).rd(0));
    a.stg(MemWidth::B128, 28, 44, desc_ur, 16, Ctrl::stall(2).rd(0));

    a.iadd_imm(18, 18, 1, Ctrl::stall(1));
    a.iadd_imm(19, 19, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 19, 0, Ctrl::pred_stall().wait_bar(0));
    a.bra_p(Pred::P(0), l_row, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "dequant_nvfp4_to_bf16_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 3072,
        block_x: 256,
    }
}

/// Dequantize native `FP8_E4M3` (`[N, K]` + `weight_scale`) -> `[N, K]` `BF16`
/// to feed `102.7 TFLOP/s` `gemm_128x128_sm120(HmmaBf16)` during Tensor Core prefill!
///
/// Launch with `grid = (((K / 8) + 255) / 256, (N + 3) / 4, 1)`, `block = (256, 1, 1)`, `smem = 1024 B`, `barriers = 1`, `regs = 48`.
/// Params (36 bytes): `[p_w: u64, p_out_bf16: u64, p_lut_fp8: u64, n_rows: u32, k_dim: u32, weight_scale: f32]`.
pub fn emit_dequant_fp8_to_bf16_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_out_bf16
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_lut_fp8
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // N
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // K
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // weight_scale
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdY, Ctrl::stall(2).wr(2));

    a.nop(Ctrl::stall(1).wait_bar(0).wait_bar(1).wait_bar(2));
    emit_load_lut_1024_to_smem(&mut a, 6, 11, desc_ur, 20);

    // col = (cta_x * 256 + tid) * 8 (R14)
    a.imad_imm(14, 12, 256, 11, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 3, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 14, 9, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(15, 13, 2, Ctrl::alu_stall()); // row = cta_y * 4
    a.mov_imm(16, 4, Ctrl::stall(1)); // rem_rows
    let l_row = a.new_label();
    a.bind_label(l_row);
    a.isetp(CmpOp::Ge, false, 0, 15, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // w_off = row * K + col, out_off = (row * K + col) * 2
    a.imad(20, 15, 9, 14, Ctrl::alu_stall());
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(22, 2, 20, Ctrl::addr_stall());
    a.imad_imm(24, 20, 2, RZ, Ctrl::stall(1));
    a.imad_hi_imm(25, 20, 2, RZ, Ctrl::alu_stall());
    a.iadd64(24, 4, 24, Ctrl::addr_stall());

    a.ldg(MemWidth::B64, 26, 22, desc_ur, 0, Ctrl::stall(2).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for word_idx in 0..2usize {
        let wreg = 26 + word_idx as u8;
        let out_b = 36 + (word_idx * 2) as u8;
        a.lop3_imm(28, wreg, 0xFF, RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32_imm(29, wreg, 8, Ctrl::stall(1));
        a.shf_r_u32_imm(30, wreg, 16, Ctrl::stall(1));
        a.shf_r_u32_imm(31, wreg, 24, Ctrl::alu_stall());
        a.shf_l_imm(28, 28, 2, Ctrl::stall(1));
        a.lop3_imm(29, 29, 0xFF, RZ, 0xC0, Ctrl::stall(1));
        a.lop3_imm(30, 30, 0xFF, RZ, 0xC0, Ctrl::stall(1));
        a.shf_l_imm(31, 31, 2, Ctrl::alu_stall());
        a.shf_l_imm(29, 29, 2, Ctrl::stall(1));
        a.shf_l_imm(30, 30, 2, Ctrl::alu_stall());

        a.lds(MemWidth::B32, 32, 28, 0, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 33, 29, 0, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 34, 30, 0, Ctrl::stall(1).wr(3));
        a.lds(MemWidth::B32, 35, 31, 0, Ctrl::stall(2).wr(3));
        a.fmul(32, 32, 10, Ctrl::stall(1).wait_bar(3));
        a.fmul(33, 33, 10, Ctrl::stall(1));
        a.fmul(34, 34, 10, Ctrl::stall(1));
        a.fmul(35, 35, 10, Ctrl::alu_stall());
        a.f2fp_bf16_pack(out_b, 33, 32, Ctrl::stall(1));
        a.f2fp_bf16_pack(out_b + 1, 35, 34, Ctrl::alu_stall());
    }
    a.stg(MemWidth::B128, 24, 36, desc_ur, 0, Ctrl::stall(2).rd(0));

    a.iadd_imm(15, 15, 1, Ctrl::stall(1));
    a.iadd_imm(16, 16, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 16, 0, Ctrl::pred_stall().wait_bar(0));
    a.bra_p(Pred::P(0), l_row, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "dequant_fp8_to_bf16_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 256,
    }
}

/// Hardware `F2FP.SATFINITE.{E2M1,E4M3}` FP32 -> native `NVFP4` (`E2M1x2` + per-16 `UE4M3` block scale)
/// padded activation quantizer feeding Blackwell's `429.6 TFLOP/s` `OMMA.SF.16864.UE4M3.4X` Tensor Cores!
///
/// Each thread quantizes 64 consecutive floats (4 × 16-element NVFP4 scale groups) into:
/// - `32 B` packed `E2M1x2` (`2 × STG.E.128`, coalesced)
/// - `4 B` packed `UE4M3` scales (`1 × STG.E.32`, zero `STG.U8`!)
/// Rows `m_real..M_pad` are zero-padded. `K % 64 == 0`.
///
/// Launch with `grid = (((K / 64) + 255) / 256, M_pad, 1)`, `block = (256, 1, 1)`, `smem = 1024 B`, `barriers = 1`, `regs = 56`.
/// Params (44 bytes): `[p_src: u64, p_dst_e2m1: u64, p_dst_s: u64, p_lut_fp8: u64, m_real: u32, k_dim: u32, a_pre_scale: f32]`.
pub fn emit_f32_to_nvfp4_pad_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_src
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dst_e2m1
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_dst_s
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_lut_fp8 (1024 B)
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // m_real
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // K
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // a_pre_scale
    a.s2r(13, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(14, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(15, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // row

    // Load 1024 B FP8_E4M3 -> f32 LUT into SMEM BEFORE any thread exits!
    a.nop(Ctrl::stall(1).wait_bar(0).wait_bar(1).wait_bar(2));
    emit_load_lut_1024_to_smem(&mut a, 8, 13, desc_ur, 20);

    // blk64 = cta_x * 256 + tid (R16), col = blk64 * 64 (R17)
    a.imad_imm(16, 14, 256, 13, Ctrl::alu_stall());
    a.shf_l_imm(17, 16, 6, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Advance p_dst_e2m1 += row * (K/2) + blk64 * 32
    a.shf_r_u32_imm(18, 11, 1, Ctrl::alu_stall());
    a.imad(20, 15, 18, RZ, Ctrl::stall(1));
    a.imad_hi(21, 15, 18, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 20, Ctrl::addr_stall());
    a.shf_l_imm(20, 16, 5, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 20, Ctrl::addr_stall());

    // Advance p_dst_s += row * (K/16) + blk64 * 4
    a.shf_r_u32_imm(18, 11, 4, Ctrl::alu_stall());
    a.imad(20, 15, 18, RZ, Ctrl::stall(1));
    a.imad_hi(21, 15, 18, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 20, Ctrl::addr_stall());
    a.shf_l_imm(20, 16, 2, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 20, Ctrl::addr_stall());

    let l_zero = a.new_label();
    let l_store = a.new_label();
    a.isetp(CmpOp::Ge, false, 0, 15, 10, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_zero, Ctrl::stall(5));

    // Advance p_src += (row * K + col) * 4
    a.imad(18, 15, 11, 17, Ctrl::alu_stall());
    a.imad_imm(20, 18, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(21, 18, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 20, Ctrl::addr_stall());

    // R8 = a_pre_scale / 6.0, R19 = packed 4 x UE4M3 scale bytes
    a.fmul_imm(8, 12, 1.0f32 / 6.0f32, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::stall(1));

    for g in 0..4usize {
        let src_off = (g as i32) * 64;
        let w_lo = 40 + (g * 2) as u8;
        let w_hi = w_lo + 1;
        a.ldg(MemWidth::B128, 24, 2, desc_ur, src_off, Ctrl::stall(1).wr(3));
        a.ldg(MemWidth::B128, 28, 2, desc_ur, src_off + 16, Ctrl::stall(1).wr(3));
        a.ldg(MemWidth::B128, 32, 2, desc_ur, src_off + 32, Ctrl::stall(1).wr(3));
        a.ldg(MemWidth::B128, 36, 2, desc_ur, src_off + 48, Ctrl::stall(2).wr(3));

        // Compute amax across 16 elements (R24..R39) -> R48
        a.lop3_imm(48, 24, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::stall(1).wait_bar(3));
        for r in 25..40u8 {
            a.lop3_imm(49, r, 0x7FFF_FFFF, RZ, 0xC0, Ctrl::alu_stall());
            a.fmnmx(48, 48, 49, true, Ctrl::alu_stall());
        }
        // s_raw = amax_16 * (a_pre_scale / 6.0) -> UE4M3 byte in R49
        a.fmul(48, 48, 8, Ctrl::alu_stall());
        a.f2fp_e4m3_pack_merge(49, RZ, 48, RZ, Ctrl::alu_stall());
        a.lop3_imm(49, 49, 0x7F, RZ, 0xC0, Ctrl::alu_stall()); // unsigned E4M3 (0x00..0x7E)
        if g == 0 {
            a.mov_reg(19, 49, Ctrl::stall(1));
        } else {
            a.shf_l_imm(50, 49, (g * 8) as u32, Ctrl::alu_stall());
            a.lop3(19, 19, 50, RZ, 0xFC, Ctrl::stall(1));
        }
        // Look up exact s_q = decode_e4m3(R49) from SMEM[R49 * 4] -> inv_s = (s_byte != 0) ? (a_pre_scale / s_q) : 0
        a.shf_l_imm(50, 49, 2, Ctrl::alu_stall());
        a.lds(MemWidth::B32, 51, 50, 0, Ctrl::stall(2).wr(3));
        a.isetp_imm(CmpOp::Ne, false, 1, 49, 0, Ctrl::pred_stall());
        a.mufu(MufuOp::Rcp, 48, 51, Ctrl::stall(4).wait_bar(3).wr(3));
        a.fmul(48, 48, 12, Ctrl::alu_stall().wait_bar(3));
        a.sel(48, 48, RZ, 1, false, Ctrl::alu_stall());

        // Scale all 16 floats & hardware-pack into 2 x u32 E2M1x8 words!
        for r in 24..40u8 {
            a.fmul(r, r, 48, Ctrl::stall(if r == 39 { 4 } else { 1 }));
        }
        a.f2fp_e2m1_pack_merge(w_lo, 31, 30, RZ, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_lo, 29, 28, w_lo, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_lo, 27, 26, w_lo, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_lo, 25, 24, w_lo, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_hi, 39, 38, RZ, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_hi, 37, 36, w_hi, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_hi, 35, 34, w_hi, Ctrl::alu_stall());
        a.f2fp_e2m1_pack_merge(w_hi, 33, 32, w_hi, Ctrl::alu_stall());
    }
    a.bra(l_store, Ctrl::stall(5));

    a.bind_label(l_zero);
    for r in 40..48u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(19, 0, Ctrl::alu_stall());

    a.bind_label(l_store);
    a.stg(MemWidth::B128, 4, 40, desc_ur, 0, Ctrl::stall(1));
    a.stg(MemWidth::B128, 4, 44, desc_ur, 16, Ctrl::stall(1));
    a.stg(MemWidth::B32, 6, 19, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "f32_to_nvfp4_pad_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 256,
    }
}

/// Hardware `F2FP.SATFINITE.E4M3` FP32 -> `FP8_E4M3` padded activation quantizer (ZERO LUT!)
/// feeding Blackwell's `205+ TFLOP/s` `QMMA.16832.F32.E4M3.E4M3` FP8 Tensor Cores!
///
/// Each thread converts 8 floats -> 8 FP8 bytes (`STG.E.64`). Rows `m_real..M_pad` are zero-padded. `K % 8 == 0`.
/// Launch with `grid = (((K / 8) + 255) / 256, M_pad, 1)`, `block = (256, 1, 1)`, `smem = 0`, `barriers = 0`, `regs = 36`.
/// Params (28 bytes): `[p_src: u64, p_dst_fp8: u64, m_real: u32, k_dim: u32, a_pre_scale: f32]`.
pub fn emit_f32_to_fp8_e4m3_pad_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_src
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_dst_fp8
    a.ldc(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // m_real
    a.ldc(7, SM120_CBUF0_PARAM_BASE + 20, Ctrl::stall(1).wr(1)); // K
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // a_pre_scale
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdY, Ctrl::stall(2).wr(2)); // row

    a.imad_imm(12, 10, 256, 9, Ctrl::alu_stall().wait_bar(2)); // col8
    a.shf_r_u32_imm(13, 7, 3, Ctrl::alu_stall().wait_bar(1)); // K / 8
    a.isetp(CmpOp::Ge, false, 0, 12, 13, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.shf_l_imm(14, 12, 3, Ctrl::alu_stall()); // col = col8 * 8
    a.imad(14, 11, 7, 14, Ctrl::alu_stall()); // elem_idx = row * K + col
    a.mov_reg(16, 14, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall()); // p_dst_fp8 + elem_idx

    let l_zero = a.new_label();
    let l_store = a.new_label();
    a.isetp(CmpOp::Ge, false, 0, 11, 6, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_zero, Ctrl::stall(5));

    a.imad_imm(16, 14, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(17, 14, 4, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 16, Ctrl::stall(2).wr(3));
    for r in 20..28u8 {
        let mut c = Ctrl::stall(if r == 27 { 4 } else { 1 });
        if r == 20 {
            c = c.wait_bar(3);
        }
        a.fmul(r, r, 8, c);
    }
    a.f2fp_e4m3_pack_merge(28, 23, 22, RZ, Ctrl::alu_stall());
    a.f2fp_e4m3_pack_merge(28, 21, 20, 28, Ctrl::alu_stall());
    a.f2fp_e4m3_pack_merge(29, 27, 26, RZ, Ctrl::alu_stall());
    a.f2fp_e4m3_pack_merge(29, 25, 24, 29, Ctrl::alu_stall());
    a.bra(l_store, Ctrl::stall(5));

    a.bind_label(l_zero);
    a.mov_imm(28, 0, Ctrl::stall(1));
    a.mov_imm(29, 0, Ctrl::alu_stall().wait_bar(0));

    a.bind_label(l_store);
    a.stg(MemWidth::B64, 4, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "f32_to_fp8_e4m3_pad_sm120".into(),
        code: a.finish(),
        regs: 36,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused single-launch `M = 1` native `W4A16_NVFP4` `gate || up + SiLU * up` GEMV!
///
/// Reads input vector `x[K]` ONCE and executes both `mlp.gate_proj` and `mlp.up_proj` (vertically
/// concatenated `[gate (inter); up (inter)]` with zero extra VRAM!) plus `SiLU(gate * gs_gate) * (up * gs_up)`
/// in registers, eliminating 64 kernel launches per decode token across a 32-layer model!
///
/// Launch with `grid = ((inter + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 3072 B`, `barriers = 1`, `regs = 56`.
/// Params (56 bytes): `[p_w_gu: u64, p_s_gu: u64, p_x: u64, p_y: u64, p_lut: u64, inter: u32, k_dim: u32, gs_gate: f32, gs_up: f32]`.
pub fn emit_gemv_nvfp4_swiglu_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w_gu
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_s_gu
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(12, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // p_y
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // temp p_lut (3072 B)
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // inter
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // K
    a.ldc(16, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // gs_gate
    a.ldc(17, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // gs_up
    a.s2r(18, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(19, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // Cooperatively load 3072 B LUT into SMEM BEFORE any thread exits!
    a.nop(Ctrl::stall(1).wait_bar(0).wait_bar(1).wait_bar(2));
    emit_load_lut_3072_to_smem(&mut a, 6, 18, desc_ur, 20);

    // warp = tid >> 5 (R20), lane = tid & 31 (R19 -> save cta_x first!), row = cta_x * 8 + warp (R22)
    a.shf_r_u32_imm(20, 18, 5, Ctrl::alu_stall());
    a.imad_imm(22, 19, 8, 20, Ctrl::alu_stall()); // row
    a.lop3_imm(19, 18, 31, RZ, 0xC0, Ctrl::alu_stall()); // R19 = lane (0..31)
    a.isetp(CmpOp::Ge, false, 0, 22, 14, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Output pointer: p_y += row * 4 (R12:13)
    a.imad_imm(20, 22, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(21, 22, 4, RZ, Ctrl::alu_stall());
    a.iadd64(12, 12, 20, Ctrl::addr_stall());

    // Compute p_w_up (R6:7) = p_w_gu + (row + inter) * (K/2), p_w_gate (R2:3) = p_w_gu + row * (K/2)
    a.iadd(23, 22, 14, Ctrl::alu_stall()); // row + inter
    a.shf_r_u32_imm(18, 15, 1, Ctrl::alu_stall()); // K / 2
    a.imad(20, 23, 18, RZ, Ctrl::stall(1));
    a.imad_hi(21, 23, 18, RZ, Ctrl::alu_stall());
    a.iadd64(6, 2, 20, Ctrl::addr_stall()); // R6:7 = p_w_up
    a.imad(20, 22, 18, RZ, Ctrl::stall(1));
    a.imad_hi(21, 22, 18, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 20, Ctrl::addr_stall()); // R2:3 = p_w_gate

    // Compute p_s_up (R8:9) = p_s_gu + (row + inter) * (K/16), p_s_gate (R4:5) = p_s_gu + row * (K/16)
    a.shf_r_u32_imm(18, 15, 4, Ctrl::alu_stall()); // K / 16
    a.imad(20, 23, 18, RZ, Ctrl::stall(1));
    a.imad_hi(21, 23, 18, RZ, Ctrl::alu_stall());
    a.iadd64(8, 4, 20, Ctrl::addr_stall()); // R8:9 = p_s_up
    a.imad(20, 22, 18, RZ, Ctrl::stall(1));
    a.imad_hi(21, 22, 18, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 20, Ctrl::addr_stall()); // R4:5 = p_s_gate

    // Now R14 is free! Use R14 = acc_gate, R50 = acc_up, R18 = col = lane * 16
    a.mov_imm(14, 0, Ctrl::stall(1)); // acc_gate
    a.mov_imm(50, 0, Ctrl::stall(1)); // acc_up
    a.shf_l_imm(18, 19, 4, Ctrl::alu_stall()); // col = lane * 16

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 18, 15, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Load x[col..col+16] ONCE into R32..47!
    a.shf_l_imm(24, 18, 2, Ctrl::stall(1));
    a.mov_imm(25, 0, Ctrl::alu_stall());
    a.iadd64(24, 10, 24, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 32, 24, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 36, 24, desc_ur, 16, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 40, 24, desc_ur, 32, Ctrl::stall(1).wr(5));
    a.ldg(MemWidth::B128, 44, 24, desc_ur, 48, Ctrl::stall(2).wr(5));

    // Helper closure: evaluate one NVFP4 projection (`pw_base`, `ps_base`) against `x` in R32..47 -> `acc_reg`!
    let emit_half = |a: &mut Sm120Asm, pw_base: u8, ps_base: u8, acc_reg: u8, wait_x: bool| {
        a.shf_r_u32_imm(20, 18, 1, Ctrl::stall(1));
        a.mov_imm(21, 0, Ctrl::alu_stall());
        a.iadd64(20, pw_base, 20, Ctrl::addr_stall());

        a.shf_r_u32_imm(22, 18, 4, Ctrl::stall(1));
        a.mov_imm(23, 0, Ctrl::alu_stall());
        a.iadd64(22, ps_base, 22, Ctrl::addr_stall());
        a.lop3_imm(28, 22, 3, RZ, 0xC0, Ctrl::stall(1)); // byte_lane
        a.lop3_imm(22, 22, 0xFFFF_FFFC, RZ, 0xC0, Ctrl::alu_stall()); // aligned

        a.ldg(MemWidth::B64, 26, 20, desc_ur, 0, Ctrl::stall(1).wr(3));
        a.ldg(MemWidth::B32, 29, 22, desc_ur, 0, Ctrl::stall(2).wr(3));

        a.lop3_imm(30, 28, 2, RZ, 0xC0, Ctrl::alu_stall());
        a.isetp_imm(CmpOp::Ne, false, 1, 30, 0, Ctrl::pred_stall());
        a.lop3_imm(30, 28, 1, RZ, 0xC0, Ctrl::alu_stall());
        a.isetp_imm(CmpOp::Ne, false, 2, 30, 0, Ctrl::pred_stall());
        a.shf_r_u32_imm(30, 29, 16, Ctrl::alu_stall().wait_bar(3));
        a.sel(28, 30, 29, 1, false, Ctrl::alu_stall());
        a.shf_r_u32_imm(30, 28, 8, Ctrl::alu_stall());
        a.sel(28, 30, 28, 2, false, Ctrl::alu_stall());
        a.lop3_imm(28, 28, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
        a.shf_l_imm(28, 28, 2, Ctrl::alu_stall());
        a.lds(MemWidth::B32, 29, 28, 2048, Ctrl::stall(1).wr(3));

        a.mov_imm(30, 0, Ctrl::stall(1));
        if wait_x {
            a.nop(Ctrl::stall(1).wait_bar(4));
        }
        for word_idx in 0..2usize {
            let wreg = 26 + word_idx as u8;
            if wait_x && word_idx == 1 {
                a.nop(Ctrl::stall(1).wait_bar(5));
            }
            for b in 0..4usize {
                let x_base = 32 + (word_idx * 8 + b * 2) as u8;
                if b == 0 {
                    a.lop3_imm(20, wreg, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
                } else {
                    a.shf_r_u32_imm(20, wreg, (b * 8) as u32, Ctrl::alu_stall());
                    a.lop3_imm(20, 20, 0xFF, RZ, 0xC0, Ctrl::alu_stall());
                }
                a.shf_l_imm(20, 20, 3, Ctrl::alu_stall());
                a.lds(MemWidth::B64, 48, 20, 0, Ctrl::stall(2).wr(4));
                a.ffma(30, 48, x_base, 30, Ctrl::alu_stall().wait_bar(4));
                a.ffma(30, 49, x_base + 1, 30, Ctrl::alu_stall());
            }
        }
        a.ffma(acc_reg, 30, 29, acc_reg, Ctrl::alu_stall().wait_bar(3));
    };

    emit_half(&mut a, 2, 4, 14, true); // gate -> R14 (waits x bar 4 & 5)
    emit_half(&mut a, 6, 8, 50, false); // up   -> R50 (x already in R32..47!)
    a.iadd_imm(18, 18, 512, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 14, 20);
    emit_warp_sum_f32(&mut a, 50, 20);
    a.fmul(14, 14, 16, Ctrl::stall(1)); // g = acc_gate * gs_gate
    a.fmul(50, 50, 17, Ctrl::alu_stall()); // u = acc_up * gs_up
    // SiLU(g) * u = (g / (1 + 2^(-g * log2(e)))) * u
    a.fmul_imm(20, 14, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 20, 20, Ctrl::stall(4).wr(3));
    a.fadd_imm(20, 20, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 20, 20, Ctrl::stall(4).wr(3));
    a.fmul(14, 14, 20, Ctrl::alu_stall().wait_bar(3));
    a.fmul(14, 14, 50, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 19, 0, Ctrl::pred_stall());
    a.stg_p(Pred::P(0), MemWidth::B32, 12, 14, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_nvfp4_swiglu_f32_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 3072,
        block_x: 256,
    }
}

/// List all 16 native-model (`Dense GQA` + `Q8_G32` `d=128` KV + `NVFP4`/`FP8`/`BF16` + hardware `F2FP` quantizers & fused SwiGLU) `sm_120a` kernels for static SASS auditing.
pub fn all_sm120_native_model_kernels() -> Vec<GeneratedKernelSm120> {
    vec![
        emit_vec_add_bias_multi_f32_sm120(),
        emit_head_rope_d128_multi_sm120(),
        emit_attention_causal_splitk_d128_f32_sm120(),
        emit_attention_causal_br8_d128_f32_sm120(),
        emit_quantize_kv_q8g32_d128_multi_sm120(),
        emit_attention_causal_q8_splitk_d128_f32_sm120(),
        emit_attention_causal_q8_br8_d128_f32_sm120(),
        emit_embed_lookup_bf16_f32_sm120(),
        emit_gemv_bf16_multi_f32_sm120(),
        emit_gemv_nvfp4_e4m3_f32_sm120(),
        emit_gemv_nvfp4_swiglu_f32_sm120(),
        emit_gemv_fp8_e4m3_f32_sm120(),
        emit_dequant_nvfp4_to_bf16_sm120(),
        emit_dequant_fp8_to_bf16_sm120(),
        emit_f32_to_nvfp4_pad_sm120(),
        emit_f32_to_fp8_e4m3_pad_sm120(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm120::audit_kernel_sm120;

    #[test]
    fn test_all_sm120_native_model_kernels_pass_static_audit() {
        let ks = all_sm120_native_model_kernels();
        assert_eq!(ks.len(), 16);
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

    #[test]
    fn test_nvfp4_and_fp8_lut_exact_values() {
        let lut = build_nvfp4_fp8_lut_bytes();
        assert_eq!(lut.len(), 3072);
        // Byte 0x75 = lo=5 (+3.0), hi=7 (+6.0); Byte 0xF9 = lo=9 (-0.5), hi=15 (-6.0)
        let f_at = |off: usize| f32::from_le_bytes(lut[off..off + 4].try_into().unwrap());
        assert_eq!(f_at(0x75 * 8), 3.0);
        assert_eq!(f_at(0x75 * 8 + 4), 6.0);
        assert_eq!(f_at(0xF9 * 8), -0.5);
        assert_eq!(f_at(0xF9 * 8 + 4), -6.0);
        // FP8_E4M3: 0x38 = +1.0, 0x7E = +448.0, 0xB8 = -1.0, 0x01 = 2^-9, 0x7F = NaN->0.0
        assert_eq!(f_at(2048 + 0x38 * 4), 1.0);
        assert_eq!(f_at(2048 + 0x7E * 4), 448.0);
        assert_eq!(f_at(2048 + 0xB8 * 4), -1.0);
        assert_eq!(f_at(2048 + 0x01 * 4), 1.0 / 512.0);
        assert_eq!(f_at(2048 + 0x7F * 4), 0.0);
    }
}
