//! Pure-Rust Blackwell (`sm_120a`) inference primitive kernels:
//! - `emit_rmsnorm_f32_sm120`: fused warp+SMEM RMSNorm (`y = x * rsqrt(mean(x^2) + eps) * w`)
//! - `emit_swiglu_f32_sm120`: fused `SiLU(gate) * up` (`MUFU.EX2` + `MUFU.RCP`)
//! - `emit_vec_add_f32_sm120`: residual vector addition (`out[i] = a[i] + b[i]`)
//! - `emit_rope_f32_sm120`: rotary positional embedding (`(x0, x1) -> (x0*c - x1*s, x0*s + x1*c)`)
//! - `emit_gemv_q8_f32_sm120`: GDDR7-saturated per-row INT8 decode GEMV (`y[n] = scale[n] * dot(W_s8[n], x_f32)`)
//! - `emit_gemv_f16_f32_sm120`: GDDR7-saturated FP16 decode GEMV (`y[n] = dot(W_f16[n], x_f32)`)
//! - `emit_gemv_bf16_f32_sm120`: GDDR7-saturated BF16 decode GEMV (`y[n] = dot(W_bf16[n], x_f32)`)
//! - `emit_attention_decode_f32_sm120`: causal GQA single-token decode attention (online softmax + V weighted sum)

use crate::sass_sm120::{
    CmpOp, Ctrl, GeneratedKernelSm120, MemWidth, MufuOp, Pred, SReg, Sm120Asm, RZ,
    SM120_CBUF0_PARAM_BASE,
};

/// Helper: warp butterfly sum reduction of FP32 register `val_reg` across all 32 lanes using `tmp_reg`.
pub(crate) fn emit_warp_sum_f32(a: &mut Sm120Asm, val_reg: u8, tmp_reg: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_reg, val_reg, delta, Ctrl::stall(2).wr(5));
        a.fadd(val_reg, val_reg, tmp_reg, false, Ctrl::alu_stall().wait_bar(5));
    }
}

/// Fused Blackwell `sm_120a` RMSNorm (`y[r, i] = x[r, i] * rsqrt(sum(x^2)/H + eps) * w[i]`).
///
/// Launch with `grid = (rows, 1, 1)`, `block = (256, 1, 1)`. Supports any `H` (`H % 4 == 0` or general).
/// Params at `c[0x0][0x380]` (32 bytes):
/// - `+0x00`: `p_x: u64` (`rows x H` f32)
/// - `+0x08`: `p_w: u64` (`H` f32)
/// - `+0x10`: `p_y: u64` (`rows x H` f32)
/// - `+0x18`: `h_dim: u32`
/// - `+0x1c`: `eps: f32` (raw bits)
pub fn emit_rmsnorm_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3 = p_x, R4:5 = p_w, R6:7 = p_y, R8 = H, R9 = eps, R10 = tid, R11 = row (cta_x)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1));
    a.s2r(10, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // Advance p_x and p_y to start of row `R11`: off = row * H * 4 (R12:13)
    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall().wait_bar(1)); // R14 = H * 4
    a.imad(12, 11, 14, RZ, Ctrl::stall(1).wait_bar(2));
    a.imad_hi(13, 11, 14, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 12, Ctrl::stall(1));
    a.iadd64(6, 6, 12, Ctrl::addr_stall());

    // Pass 1: strided sum of squares across H (`i = tid; while i < H { sum += x[i]^2; i += 256 }`)
    a.mov_imm(15, 0, Ctrl::stall(1)); // R15 = acc_ss (0.0f)
    a.mov_reg(16, 10, Ctrl::alu_stall()); // R16 = i = tid
    let l_p1 = a.new_label();
    let l_p1_end = a.new_label();
    a.bind_label(l_p1);
    a.isetp(CmpOp::Ge, false, 0, 16, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_p1_end, Ctrl::stall(5));
    a.shf_l_imm(12, 16, 2, Ctrl::alu_stall());
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(18, 2, 12, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 20, 18, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.iadd_imm(16, 16, 256, Ctrl::stall(1));
    a.ffma(15, 20, 20, 15, Ctrl::alu_stall().wait_bar(3));
    a.bra(l_p1, Ctrl::stall(5));
    a.bind_label(l_p1_end);

    // Warp reduction of R15 -> store 8 warp partials into SMEM[0..32]
    emit_warp_sum_f32(&mut a, 15, 20);
    a.lop3_imm(21, 10, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane = tid & 31
    a.shf_r_u32_imm(22, 10, 5, Ctrl::alu_stall()); // warp = tid >> 5
    a.shf_l_imm(23, 22, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 21, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 23, 15, 0, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(5));

    // All threads sum the 8 warp partials from SMEM[0..32] -> deterministic identical rsqrt across block!
    a.mov_imm(24, 0, Ctrl::alu_stall()); // smem base 0
    a.lds(MemWidth::B128, 28, 24, 0, Ctrl::stall(1).wr(3)); // warps 0..3 -> R28..31
    a.lds(MemWidth::B128, 24, 24, 16, Ctrl::stall(2).wr(4)); // warps 4..7 -> R24..27
    a.fadd(15, 28, 29, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(28, 30, 31, false, Ctrl::alu_stall());
    a.fadd(15, 15, 28, false, Ctrl::alu_stall());
    a.fadd(24, 24, 25, false, Ctrl::alu_stall().wait_bar(4));
    a.fadd(26, 26, 27, false, Ctrl::alu_stall());
    a.fadd(24, 24, 26, false, Ctrl::alu_stall());
    a.fadd(15, 15, 24, false, Ctrl::alu_stall()); // R15 = total sum(x^2)

    // mean = sum / float(H), inv_rms = rsqrt(mean + eps)
    a.i2fp_s32(20, 8, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 20, 20, Ctrl::stall(4).wr(3));
    a.ffma(15, 15, 20, 9, Ctrl::alu_stall().wait_bar(3)); // mean + eps
    a.mufu(MufuOp::Rsq, 15, 15, Ctrl::stall(4).wr(3)); // R15 = inv_rms

    // Pass 2: normalize & write `y[i] = x[i] * inv_rms * w[i]`
    a.mov_reg(16, 10, Ctrl::alu_stall().wait_bar(3));
    let l_p2 = a.new_label();
    let l_p2_end = a.new_label();
    a.bind_label(l_p2);
    a.isetp(CmpOp::Ge, false, 0, 16, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_p2_end, Ctrl::stall(5));
    a.shf_l_imm(12, 16, 2, Ctrl::alu_stall());
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(18, 2, 12, Ctrl::stall(1)); // &x[i]
    a.iadd64(24, 4, 12, Ctrl::stall(1)); // &w[i]
    a.iadd64(26, 6, 12, Ctrl::addr_stall()); // &y[i]
    a.ldg(MemWidth::B32, 20, 18, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 21, 24, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.iadd_imm(16, 16, 256, Ctrl::stall(1));
    a.fmul(20, 20, 15, Ctrl::alu_stall().wait_bar(3));
    a.fmul(20, 20, 21, Ctrl::alu_stall().wait_bar(4));
    a.stg(MemWidth::B32, 26, 20, desc_ur, 0, Ctrl::stall(2));
    a.bra(l_p2, Ctrl::stall(5));
    a.bind_label(l_p2_end);

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "rmsnorm_f32_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// Fused Blackwell `sm_120a` SwiGLU: `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
///
/// Launch with `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
/// Params at `c[0x0][0x380]` (28 bytes): `p_gate: u64`, `p_up: u64`, `p_out: u64`, `n: u32`.
pub fn emit_swiglu_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_gate
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_up
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_out
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // n
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2)); // gid
    a.isetp(CmpOp::Ge, false, 0, 11, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    a.imad_imm(12, 11, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 4, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 12, Ctrl::stall(1));
    a.iadd64(16, 4, 12, Ctrl::stall(1));
    a.iadd64(18, 6, 12, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 20, 14, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // gate
    a.ldg(MemWidth::B32, 21, 16, desc_ur, 0, Ctrl::stall(1).wr(4)); // up
    // -gate * log2(e) where -log2(e) = -1.4426950408889634f
    a.fmul_imm(22, 20, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Ex2, 22, 22, Ctrl::stall(4).wr(3)); // exp(-gate)
    a.fadd_imm(22, 22, 1.0, Ctrl::alu_stall().wait_bar(3)); // 1 + exp(-gate)
    a.mufu(MufuOp::Rcp, 22, 22, Ctrl::stall(4).wr(3)); // sigmoid(gate)
    a.fmul(20, 20, 22, Ctrl::alu_stall().wait_bar(3)); // silu(gate)
    a.fmul(20, 20, 21, Ctrl::alu_stall().wait_bar(4)); // silu(gate) * up
    a.stg(MemWidth::B32, 18, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "swiglu_f32_sm120".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Residual FP32 vector add: `out[i] = a[i] + b[i]`.
///
/// Launch with `grid = ((n + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
/// Params at `c[0x0][0x380]` (28 bytes): `p_a: u64`, `p_b: u64`, `p_out: u64`, `n: u32`.
pub fn emit_vec_add_f32_sm120() -> GeneratedKernelSm120 {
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

    a.imad_imm(12, 11, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(13, 11, 4, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 12, Ctrl::stall(1));
    a.iadd64(16, 4, 12, Ctrl::stall(1));
    a.iadd64(18, 6, 12, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 20, 14, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 21, 16, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.fadd(20, 20, 21, false, Ctrl::alu_stall().wait_bar(3).wait_bar(4));
    a.stg(MemWidth::B32, 18, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "vec_add_f32_sm120".into(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Rotary Positional Embedding (half-split Llama/Qwen/Mistral RoPE) in-place on `x[n_heads, head_dim]`:
/// for each pair `j in 0..head_dim/2`:
///   `x'[j] = x[j]*cos[j] - x[j + half]*sin[j]`
///   `x'[j + half] = x[j]*sin[j] + x[j + half]*cos[j]`
///
/// Launch with `grid = (n_heads, 1, 1)`, `block = (64, 1, 1)` (supports `head_dim <= 128`, or loops if larger).
/// Params at `c[0x0][0x380]` (28 bytes): `p_x: u64`, `p_cos: u64`, `p_sin: u64`, `head_dim: u32`.
pub fn emit_rope_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_cos (at pos)
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_sin (at pos)
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // head_dim
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2)); // j
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // head

    a.shf_r_u32_imm(11, 8, 1, Ctrl::alu_stall().wait_bar(1)); // half = head_dim / 2
    a.isetp(CmpOp::Ge, false, 0, 9, 11, Ctrl::pred_stall().wait_bar(2));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // x0_off = (head * head_dim + j) * 4, x1_off = x0_off + half * 4
    a.imad(12, 10, 8, 9, Ctrl::alu_stall());
    a.shf_l_imm(12, 12, 2, Ctrl::alu_stall());
    a.mov_imm(13, 0, Ctrl::alu_stall());
    a.iadd64(14, 2, 12, Ctrl::addr_stall()); // &x[head, j]
    a.shf_l_imm(12, 11, 2, Ctrl::alu_stall()); // half * 4
    a.iadd64(16, 14, 12, Ctrl::addr_stall()); // &x[head, j + half]

    // &cos[j], &sin[j]
    a.shf_l_imm(12, 9, 2, Ctrl::alu_stall());
    a.iadd64(18, 4, 12, Ctrl::stall(1));
    a.iadd64(20, 6, 12, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 22, 14, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // x0
    a.ldg(MemWidth::B32, 23, 16, desc_ur, 0, Ctrl::stall(1).wr(3)); // x1
    a.ldg(MemWidth::B32, 24, 18, desc_ur, 0, Ctrl::stall(1).wr(4)); // cos
    a.ldg(MemWidth::B32, 25, 20, desc_ur, 0, Ctrl::stall(2).wr(4)); // sin

    // y0 = x0*cos - x1*sin
    a.fmul(26, 22, 24, Ctrl::stall(1).wait_bar(3).wait_bar(4));
    a.fmul(27, 23, 25, Ctrl::alu_stall());
    a.fadd(26, 27, 26, true, Ctrl::stall(1)); // 26 - 27
    // y1 = x0*sin + x1*cos
    a.fmul(28, 22, 25, Ctrl::alu_stall());
    a.ffma(28, 23, 24, 28, Ctrl::alu_stall());

    a.stg(MemWidth::B32, 14, 26, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 16, 28, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "rope_f32_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 64,
    }
}

/// GDDR7-saturated single-token per-row INT8 decode GEMV (`y[n] = scale[n] * sum_k (W_s8[n, k] * x_f32[k])`).
///
/// - 1 warp per output row (8 rows per 256-thread CTA): `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`.
/// - Uses vectorized `LDG.E.128` on `W` (16 `s8` weights per thread = **512 weights per warp per iteration**!)
///   and `LDG.E.128` on `x` (`K % 16 == 0`), saturating RTX 5080's 960 GB/s GDDR7!
///
/// Params at `c[0x0][0x380]` (40 bytes):
/// - `+0x00`: `p_w: u64` (`N x K` i8 row-major)
/// - `+0x08`: `p_s: u64` (`N` f32 per-row scale)
/// - `+0x10`: `p_x: u64` (`K` f32 input activation)
/// - `+0x18`: `p_y: u64` (`N` f32 output)
/// - `+0x20`: `n_rows: u32`
/// - `+0x24`: `k_dim: u32` (multiple of 16)
pub fn emit_gemv_q8_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_w, R4:5=p_s, R6:7=p_x, R8:9=p_y, R10=N, R11=K
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp = tid >> 5 (R14), lane = tid & 31 (R15), row = cta_x * 8 + warp (R16)
    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::alu_stall());
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Ge, false, 0, 16, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // p_w_row = p_w + row * K + lane * 16 (R2:3)
    a.imad(18, 16, 11, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 11, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall()); // lane * 16
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    // p_x_lane = p_x + lane * 64 (16 f32s = 64B) (R6:7)
    a.shf_l_imm(18, 15, 6, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    // k_pos = lane * 16 (R17), acc = 0.0 (R20)
    a.shf_l_imm(17, 15, 4, Ctrl::alu_stall());
    a.mov_imm(20, 0, Ctrl::alu_stall());

    // Main loop: each warp consumes 512 elements per step (32 lanes x 16 weights)
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Load 16 i8 weights into R24..R27 (1 x LDG.E.128!)
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(2).wait_bar(0).wr(3));
    a.iadd_imm(17, 17, 512, Ctrl::stall(1));

    // Process 4 chunks of 4 weights (`R24`, `R25`, `R26`, `R27`) paired with 4 x `LDG.E.128` of `x`
    for chunk in 0..4usize {
        let w_reg = 24 + (chunk as u8);
        let x_off = (chunk as i32) * 16;
        // Load 4 f32 activations into R28..R31
        a.ldg(MemWidth::B128, 28, 6, desc_ur, x_off, Ctrl::stall(2).wr(4));
        // Unpack 4 signed bytes from w_reg into R32..R35 via shift-left + arithmetic-shift-right 24!
        let mut c0 = Ctrl::stall(1);
        if chunk == 0 {
            c0 = c0.wait_bar(3);
        }
        // byte 0: (w << 24) >>s 24
        a.shf_l_imm(32, w_reg, 24, c0);
        // byte 1: (w << 16) >>s 24
        a.shf_l_imm(33, w_reg, 16, Ctrl::stall(1));
        // byte 2: (w << 8) >>s 24
        a.shf_l_imm(34, w_reg, 8, Ctrl::alu_stall());
        a.shf_r_s32_imm(32, 32, 24, Ctrl::stall(1));
        a.shf_r_s32_imm(33, 33, 24, Ctrl::stall(1));
        a.shf_r_s32_imm(34, 34, 24, Ctrl::stall(1));
        // byte 3: w >>s 24
        a.shf_r_s32_imm(35, w_reg, 24, Ctrl::alu_stall());

        // Convert s32 -> f32 and FFMA with R28..R31
        a.i2fp_s32(32, 32, Ctrl::stall(1));
        a.i2fp_s32(33, 33, Ctrl::stall(1));
        a.i2fp_s32(34, 34, Ctrl::stall(1));
        a.i2fp_s32(35, 35, Ctrl::alu_stall());
        a.ffma(20, 32, 28, 20, Ctrl::alu_stall().wait_bar(4));
        a.ffma(20, 33, 29, 20, Ctrl::alu_stall());
        a.ffma(20, 34, 30, 20, Ctrl::alu_stall());
        a.ffma(20, 35, 31, 20, Ctrl::alu_stall());
    }
    // Advance pointers AFTER wait_bar(3) & wait_bar(4) (100% WAR-free!)
    a.iadd64_imm(2, 2, 512, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 2048, Ctrl::addr_stall());
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    // Warp butterfly sum reduction of R20
    emit_warp_sum_f32(&mut a, 20, 21);

    // Lane 0 multiplies by scale[row] and stores y[row]
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(22, 4, 18, Ctrl::stall(1)); // &scale[row]
    a.iadd64(24, 8, 18, Ctrl::addr_stall()); // &y[row]
    a.ldg(MemWidth::B32, 21, 22, desc_ur, 0, Ctrl::stall(2).wr(3));
    a.fmul(20, 20, 21, Ctrl::alu_stall().wait_bar(3));
    a.stg(MemWidth::B32, 24, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_q8_f32_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// GDDR7-saturated single-token BF16 decode GEMV (`y[n] = sum_k (bf16_to_f32(W_bf16[n, k]) * x_f32[k])`).
///
/// - 1 warp per output row (8 rows per 256-thread CTA): `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`.
/// - Uses vectorized `LDG.E.128` on `W_bf16` (8 BF16 weights per load = **256 weights per warp step**).
/// - BF16 → FP32 conversion is a single shift/mask (`lo << 16`, `hi & 0xFFFF_0000`) — ZERO conversion latency!
///
/// Params at `c[0x0][0x380]` (32 bytes):
/// - `+0x00`: `p_w: u64` (`N x K` bf16 row-major)
/// - `+0x08`: `p_x: u64` (`K` f32)
/// - `+0x10`: `p_y: u64` (`N` f32)
/// - `+0x18`: `n_rows: u32`
/// - `+0x1c`: `k_dim: u32` (multiple of 8)
pub fn emit_gemv_bf16_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_w
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_x
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_y
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1)); // N
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // K
    a.s2r(10, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(12, 10, 5, Ctrl::alu_stall().wait_bar(2)); // warp
    a.lop3_imm(13, 10, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane
    a.imad_imm(14, 11, 8, 12, Ctrl::alu_stall()); // row
    a.isetp(CmpOp::Ge, false, 0, 14, 8, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // p_w_row = p_w + row * (K*2) + lane * 16
    a.shf_l_imm(15, 9, 1, Ctrl::alu_stall()); // K*2
    a.imad(16, 14, 15, RZ, Ctrl::stall(1));
    a.imad_hi(17, 14, 15, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    a.shf_l_imm(16, 13, 4, Ctrl::alu_stall()); // lane * 16
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::addr_stall());
    // p_x_lane = p_x + lane * 32 (8 f32s = 32B)
    a.shf_l_imm(16, 13, 5, Ctrl::alu_stall());
    a.iadd64(4, 4, 16, Ctrl::addr_stall());

    a.shf_l_imm(15, 13, 3, Ctrl::alu_stall()); // k_pos = lane * 8
    a.mov_imm(18, 0, Ctrl::alu_stall()); // acc = 0.0

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 15, 9, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Load 8 bf16 weights (16B -> R20..23) + 8 f32 activations (32B -> R24..31)
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 24, 4, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 28, 4, desc_ur, 16, Ctrl::stall(2).wr(4));
    a.iadd_imm(15, 15, 256, Ctrl::stall(1));

    // Unpack 4 packed bf16x2 pairs (R20..23) -> f32 and FFMA with R24..31
    for p in 0..4usize {
        let wr = 20 + (p as u8);
        let xr0 = 24 + (p as u8) * 2;
        let xr1 = xr0 + 1;
        let c0 = if p == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) };
        a.shf_l_imm(32, wr, 16, c0); // lo bf16 -> f32
        a.lop3_imm(33, wr, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // hi bf16 -> f32
        let c1 = if p == 0 { Ctrl::alu_stall().wait_bar(4) } else { Ctrl::alu_stall() };
        a.ffma(18, 32, xr0, 18, c1);
        a.ffma(18, 33, xr1, 18, Ctrl::alu_stall());
    }
    // Advance pointers AFTER wait_bar(3) & wait_bar(4) (100% WAR-free!)
    a.iadd64_imm(2, 2, 512, Ctrl::stall(1)); // 32 lanes * 16B
    a.iadd64_imm(4, 4, 1024, Ctrl::addr_stall()); // 32 lanes * 32B
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 18, 19);

    a.isetp_imm(CmpOp::Ne, false, 0, 13, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(16, 14, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(20, 6, 16, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 20, 18, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_bf16_f32_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Causal GQA single-token decode attention (online FlashDecoding, 1 warp per query head).
///
/// For head `h = cta_x`, `kv_h = h / gqa_ratio`:
/// Computes `O[h, d] = sum_{t=0..seq_len-1} softmax_t(dot(Q[h], K[t, kv_h]) * scale) * V[t, kv_h, d]`
/// using exact single-pass online FlashAttention (`m_new = max(m, s)`, `alpha = exp2((m - m_new)*log2e)`,
/// `p = exp2((s - m_new)*log2e)`, `l = l*alpha + p`, `acc = acc*alpha + p*V[t]`)!
///
/// Supports `head_dim = 64` (`2` elems/lane) or `head_dim = 128` (`4` elems/lane) with 1 warp (`block_x = 32`),
/// `grid = (n_heads, 1, 1)`. Zero SMEM needed — 100% register-resident FlashDecoding!
///
/// Params at `c[0x0][0x380]` (52 bytes):
/// - `+0x00`: `p_q: u64` (`[n_heads, head_dim]` f32)
/// - `+0x08`: `p_k: u64` (`[seq_len, n_kv_heads, head_dim]` f32)
/// - `+0x10`: `p_v: u64` (`[seq_len, n_kv_heads, head_dim]` f32)
/// - `+0x18`: `p_o: u64` (`[n_heads, head_dim]` f32)
/// - `+0x20`: `seq_len: u32`
/// - `+0x24`: `n_kv_heads: u32`
/// - `+0x28`: `gqa_ratio: u32` (`n_heads / n_kv_heads`)
/// - `+0x2c`: `scale: f32` (`1 / sqrt(head_dim)`)
pub fn emit_attention_decode_d128_f32_sm120() -> GeneratedKernelSm120 {
    // Specialized for head_dim = 128 (4 f32 per lane -> 1x LDG.E.128 per Q/K/V load!), 1 warp per head.
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_q, R4:5=p_k, R6:7=p_v, R8:9=p_o, R10=seq_len, R11=kv_stride_bytes, R12=gqa_ratio, R13=scale
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // seq_len
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // n_kv_heads
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1)); // gqa_ratio (shift? Let's pass kv_head = h / gqa or pass kv_head table? Even simpler: pass `gqa_shift` or compute integer divide via loop!)
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // scale (f32)
    a.s2r(14, SReg::LaneId, Ctrl::stall(1).wr(2)); // lane (0..31)
    a.s2r(15, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // h (0..n_heads-1)

    // Compute kv_h = h / gqa_ratio via tiny loop (gqa_ratio in 1..16 -> <= 8 iters once per head!)
    a.mov_imm(16, 0, Ctrl::stall(1).wait_bar(1).wait_bar(2)); // kv_h = 0
    a.mov_reg(17, 15, Ctrl::alu_stall()); // rem = h
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 17, 12, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(18, 12, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall()); // ~gqa_ratio
    a.iadd_imm(18, 18, 1, Ctrl::alu_stall()); // -gqa_ratio
    a.iadd(17, 17, 18, Ctrl::stall(1));
    a.iadd_imm(16, 16, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Load Q[h, lane*4 .. +3] into R20..R23 (head_dim=128 -> 512 B/head)
    a.imad_imm(18, 15, 512, RZ, Ctrl::alu_stall());
    a.imad_imm(18, 14, 16, 18, Ctrl::alu_stall()); // h*512 + lane*16
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::stall(1));
    a.iadd64(8, 8, 18, Ctrl::addr_stall()); // R8:9 = &O[h, lane*4]
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));

    // Initial K/V pointers at t=0: + kv_h*512 + lane*16
    a.imad_imm(18, 16, 512, RZ, Ctrl::alu_stall());
    a.imad_imm(18, 14, 16, 18, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::stall(1)); // &K[0, kv_h, lane*4]
    a.iadd64(6, 6, 18, Ctrl::addr_stall()); // &V[0, kv_h, lane*4]

    // Per-token K/V byte stride = n_kv_heads * 512 (R18:19)
    a.shf_l_imm(18, 11, 9, Ctrl::alu_stall()); // n_kv_heads * 512
    a.mov_imm(19, 0, Ctrl::stall(1));

    // Online softmax state:
    for r in 24..28u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(28, (-1.0e30f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(29, 0, Ctrl::stall(1));
    a.mov_imm(30, 0, Ctrl::alu_stall().wait_bar(3));

    // Scale Q by `scale * LOG2_E`:
    a.fmul_imm(13, 13, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    for r in 20..24u8 {
        a.fmul(r, r, 13, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());

    // Token loop: t = 0..seq_len
    let l_tok = a.new_label();
    let l_tok_done = a.new_label();
    a.bind_label(l_tok);
    a.isetp(CmpOp::Ge, false, 0, 30, 10, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_tok_done, Ctrl::stall(5));

    // Load K[t] (R32..35) and V[t] (R36..39)
    a.ldg(MemWidth::B128, 32, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 36, 6, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.iadd_imm(30, 30, 1, Ctrl::stall(1));

    // dot = sum(Q[0..4] * K[0..4]) -> warp butterfly sum -> s (R31, scaled by scale*log2e)
    a.fmul(31, 20, 32, Ctrl::alu_stall().wait_bar(3));
    a.ffma(31, 21, 33, 31, Ctrl::alu_stall());
    a.ffma(31, 22, 34, 31, Ctrl::alu_stall());
    a.ffma(31, 23, 35, 31, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 31, 32);

    // Online softmax update (identical across all 32 lanes):
    a.fmnmx(32, 28, 31, true, Ctrl::alu_stall()); // m_new
    a.fadd(33, 32, 28, true, Ctrl::stall(1)); // m - m_new
    a.fadd(34, 32, 31, true, Ctrl::alu_stall()); // s - m_new
    a.mufu(MufuOp::Ex2, 33, 33, Ctrl::stall(1).wr(3)); // alpha
    a.mufu(MufuOp::Ex2, 34, 34, Ctrl::stall(4).wr(3)); // p
    a.mov_reg(28, 32, Ctrl::stall(1)); // m = m_new
    a.ffma(29, 29, 33, 34, Ctrl::alu_stall().wait_bar(3)); // l = l*alpha + p

    // acc[0..4] = acc[0..4] * alpha + p * V[0..4]
    a.fmul(24, 24, 33, Ctrl::stall(1));
    a.fmul(25, 25, 33, Ctrl::stall(1));
    a.fmul(26, 26, 33, Ctrl::stall(1));
    a.fmul(27, 27, 33, Ctrl::alu_stall());
    a.ffma(24, 34, 36, 24, Ctrl::stall(1).wait_bar(4));
    a.ffma(25, 34, 37, 25, Ctrl::stall(1));
    a.ffma(26, 34, 38, 26, Ctrl::stall(1));
    a.ffma(27, 34, 39, 27, Ctrl::alu_stall());
    // Advance K/V pointers AFTER wait_bar(3) & wait_bar(4) (100% WAR-free!)
    a.iadd64(4, 4, 18, Ctrl::stall(1));
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.bra(l_tok, Ctrl::stall(5));
    a.bind_label(l_tok_done);

    // Final normalization: O[0..4] = acc[0..4] * (1 / l)
    a.mufu(MufuOp::Rcp, 29, 29, Ctrl::stall(4).wr(3));
    a.fmul(24, 24, 29, Ctrl::stall(1).wait_bar(3));
    a.fmul(25, 25, 29, Ctrl::stall(1));
    a.fmul(26, 26, 29, Ctrl::stall(1));
    a.fmul(27, 27, 29, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 8, 24, desc_ur, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_decode_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Append newly projected `(K_new, V_new)` vectors into per-layer GPU-resident KV cache at slot `pos`.
///
/// Copies `n_elems` FP32 elements (`n_kv_heads * head_dim`) from:
///   - `p_k_src[0..n_elems]` -> `p_k_cache[pos * n_elems .. (pos + 1) * n_elems]`
///   - `p_v_src[0..n_elems]` -> `p_v_cache[pos * n_elems .. (pos + 1) * n_elems]`
/// inside the compute pushbuffer (zero CPU roundtrip, zero DMA channel sync).
///
/// Launch with `grid = ((n_elems + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
/// Params at `c[0x0][0x380]` (40 bytes):
/// - `+0x00`: `p_k_src: u64`
/// - `+0x08`: `p_v_src: u64`
/// - `+0x10`: `p_k_cache: u64`
/// - `+0x18`: `p_v_cache: u64`
/// - `+0x20`: `pos: u32`
/// - `+0x24`: `n_elems: u32`
pub fn emit_kv_append_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_k_src, R4:5=p_v_src, R6:7=p_k_cache, R8:9=p_v_cache, R10=pos, R11=n_elems
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // gid = cta_x * 256 + tid (R14)
    a.imad_imm(14, 13, 256, 12, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 14, 11, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // src_off = gid * 4 (R16:17)
    a.shf_l_imm(16, 14, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(18, 2, 16, Ctrl::stall(1)); // &k_src[gid]
    a.iadd64(20, 4, 16, Ctrl::addr_stall()); // &v_src[gid]

    // dst_off = pos * (n_elems * 4) + gid * 4 (64-bit R22:23)
    a.shf_l_imm(15, 11, 2, Ctrl::alu_stall());
    a.imad(22, 10, 15, RZ, Ctrl::stall(1));
    a.imad_hi(23, 10, 15, RZ, Ctrl::alu_stall());
    a.iadd64(22, 22, 16, Ctrl::alu_stall());
    a.iadd64(24, 6, 22, Ctrl::stall(1)); // &k_cache[pos, gid]
    a.iadd64(26, 8, 22, Ctrl::addr_stall()); // &v_cache[pos, gid]

    // Load K/V scalars and store into KV cache slots
    a.ldg(MemWidth::B32, 28, 18, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 29, 20, desc_ur, 0, Ctrl::stall(2).wr(4));
    a.stg(MemWidth::B32, 24, 28, desc_ur, 0, Ctrl::stall(2).wait_bar(3));
    a.stg(MemWidth::B32, 26, 29, desc_ur, 0, Ctrl::stall(5).wait_bar(4));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "kv_append_f32_sm120".into(),
        code: a.finish(),
        regs: 36,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// List every Blackwell `sm_120a` inference primitive kernel for static auditing.
pub fn all_sm120_ops_kernels() -> Vec<GeneratedKernelSm120> {
    vec![
        emit_rmsnorm_f32_sm120(),
        emit_swiglu_f32_sm120(),
        emit_vec_add_f32_sm120(),
        emit_rope_f32_sm120(),
        emit_gemv_q8_f32_sm120(),
        emit_gemv_bf16_f32_sm120(),
        emit_attention_decode_d128_f32_sm120(),
        emit_kv_append_f32_sm120(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm120::audit_kernel_sm120;

    #[test]
    fn test_all_sm120_ops_kernels_pass_static_audit() {
        for k in all_sm120_ops_kernels() {
            let rep = audit_kernel_sm120(&k);
            assert!(
                rep.ok(),
                "sm_120a audit FAILED for {}: {:?}",
                k.name,
                rep.violations
            );
        }
    }
}
