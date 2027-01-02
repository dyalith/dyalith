//! Pure-Rust Blackwell (`sm_120a`) kernels for hybrid **Qwen3.5** (Gated DeltaNet + Gated GQA)
//! and GGML-native quantized decode (`Q4_G32_BF16`, `Q8_G32_F32`):
//! - `emit_gemv_q4g32_bf16_f32_sm120`: 16B-coalesced 4-bit block-32 decode GEMV (1,024 weights/warp/step)
//! - `emit_gemv_q8g32_f32_sm120`: 16B-coalesced 8-bit block-32 decode GEMV (1,024 weights/warp/step)
//! - `emit_conv1d_silu_k4_f32_sm120`: causal 4-tap Conv1D + state update + SiLU
//! - `emit_deltanet_step_d128_f32_sm120`: fused decay/beta + register L2-norm + rank-1 state update + output dot
//! - `emit_rmsnorm_gated_d128_f32_sm120`: per-head `RMSNorm(o[h], w, eps) * SiLU(z[h])`
//! - `emit_qwen35_head_norm_rope_d256_sm120`: per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim=64`)
//! - `emit_attention_decode_d256_gated_f32_sm120`: register-resident `d=256` FlashDecoding + fused `sigmoid(gate)`
//! - `emit_argmax_f32_stage1_sm120` & `emit_argmax_f32_stage2_sm120`: 2-stage GPU argmax (`248K -> 1 u32`)

use crate::sass_sm120::{
    CmpOp, Ctrl, GeneratedKernelSm120, MemWidth, MufuOp, Pred, SReg, Sm120Asm, RZ,
    SM120_CBUF0_PARAM_BASE,
};

fn emit_warp_sum_f32(a: &mut Sm120Asm, val_reg: u8, tmp_reg: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_reg, val_reg, delta, Ctrl::stall(2).wr(5));
        a.fadd(val_reg, val_reg, tmp_reg, false, Ctrl::alu_stall().wait_bar(5));
    }
}

/// Warp butterfly argmax over `(val_reg, idx_reg)` using `(tmp_v, tmp_i)` and `P0`.
fn emit_warp_argmax_f32(a: &mut Sm120Asm, val_reg: u8, idx_reg: u8, tmp_v: u8, tmp_i: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_v, val_reg, delta, Ctrl::stall(1).wr(5));
        a.shfl_bfly(tmp_i, idx_reg, delta, Ctrl::stall(2).wr(5));
        a.fsetp(CmpOp::Gt, 0, tmp_v, val_reg, Ctrl::pred_stall().wait_bar(5));
        a.mov_reg_p(Pred::P(0), val_reg, tmp_v, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), idx_reg, tmp_i, Ctrl::alu_stall());
    }
}

/// GDDR7-saturated 4-bit group-32 decode GEMV (`Q4_G32_BF16`, lossless repack of GGML `Q4_K`).
///
/// Layout:
/// - `p_qs`: `[N, K / 2]` bytes — each 32-element group `g` is 16 contiguous bytes (`2*p` in low nibble, `2*p+1` in high nibble).
/// - `p_dm`: `[N, K / 32]` `u32` — `(f32_to_bf16(d) as u32) | ((f32_to_bf16(m) as u32) << 16)`.
/// - Computes `y[n] = sum_g (d_g * sum_j(nib[j] * x[32g+j]) - m_g * sum_j(x[32g+j]))`.
/// - 1 warp/row, 8 rows/CTA: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 4608 B`, `K % 32 == 0`.
/// - Cooperatively caches each 1,024-element `x` tile in 144B-padded SMEM (0 bank conflicts on `STS.128`/`LDS.128`),
///   eliminating 32-way L1 replay on `x` so `qs`+`dm` saturate GDDR7!
///
/// Params at `c[0x0][0x380]` (40 bytes):
/// - `+0x00`: `p_qs: u64`, `+0x08`: `p_dm: u64`, `+0x10`: `p_x: u64`, `+0x18`: `p_y: u64`,
/// - `+0x20`: `n_rows: u32`, `+0x24`: `k_dim: u32`.
pub fn emit_gemv_q4g32_bf16_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qs, R4:5=p_dm, R6:7=p_x, R8:9=p_y, R10=N (-> g_tid), R11=K (-> ng)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R14, lane=R15, row=R16; P1 = (row < N); safe_row = min(row, N-1) (R22) so all 8 warps hit BAR.SYNC!
    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1)); // P1 = (row < N)
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall()); // N - 1
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall()); // R22 = safe_row

    // Cooperative x-tile metadata: R10 = tid >> 3 (group 0..31), R14 = (tid>>3)*144 + (tid&7)*16, R43 = lane * 144
    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall()); // (tid & 7) * 16
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1)); // smem_store_off
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall()); // smem_load_off = lane * 144

    // p_x_coop = p_x + tid * 16 (R6:7)
    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    // ng = K >> 5 (R11), row_qs_bytes = K >> 1 (R17)
    a.shf_r_u32_imm(17, 11, 1, Ctrl::stall(1));
    a.shf_r_u32_imm(11, 11, 5, Ctrl::alu_stall()); // R11 = ng = K / 32

    // p_qs += safe_row * (K/2) + lane * 16
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall()); // lane * 16
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    // p_dm += (safe_row * ng + lane) * 4
    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall()); // ng * 4
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall()); // lane * 4
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    // g_base = 0 (R17), acc = 0.0 (R20), R12 = 16.0f (0x4180_0000); wait for UR_desc (bar 0) once here!
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4180_0000, Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // 1. Issue cooperative LDG.128 of x[g_base*32 .. +1024] (100% coalesced across 256 threads)
    //    AND overlap per-warp LDG.128(qs) + LDG.32(dm) from GDDR7 during SMEM fill + BAR.SYNC!
    a.iadd(36, 17, 10, Ctrl::stall(1)); // g_base + (tid >> 3)
    a.iadd(37, 17, 15, Ctrl::alu_stall()); // g_base + lane
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1)); // P0 = x load in bounds
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall()); // P2 = qs/dm load in bounds
    a.ldg_p(Pred::P(0), MemWidth::B128, 28, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 4, desc_ur, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));
    // 4-way pipelined accumulators (max R43, regs=48): dot_q in (R21,R13,R18,R19), sum_x in (R23,R40,R41,R42)
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.mov_imm(13, 0, Ctrl::stall(1));
    a.mov_imm(18, 0, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::stall(1));
    a.mov_imm(23, 0, Ctrl::stall(1));
    a.mov_imm(40, 0, Ctrl::stall(1));
    a.mov_imm(41, 0, Ctrl::stall(1));
    a.mov_imm(42, 0, Ctrl::alu_stall().wait_bar(4));
    a.sts_p(Pred::P(0), MemWidth::B128, 14, 28, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    // BAR.SYNC.DEFER_BLOCKING allows 1 instruction before blocking; NOP guarantees block completes before LDS.128!
    a.nop(Ctrl::stall(6));

    // 2. Process 4 words (R24..R27) with ZERO-bank-conflict LDS.128 from SMEM + zero-I2FP IEEE-754 unpack!
    for w in 0..4usize {
        let qreg = 24 + (w as u8);
        let smem_off = (w as i32) * 32;
        a.lds(MemWidth::B128, 28, 43, smem_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B128, 32, 43, smem_off + 16, Ctrl::stall(2).wr(4));

        // Low 4 nibbles (bits 0..15 -> bits 22..19) -> R36..39 = 16.0f + nib[0..4]
        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) };
        a.shf_l_imm(36, qreg, 19, c0);
        a.shf_l_imm(37, qreg, 15, Ctrl::stall(1));
        a.shf_l_imm(38, qreg, 11, Ctrl::stall(1));
        a.shf_l_imm(39, qreg, 7, Ctrl::alu_stall());
        a.lop3_imm(36, 36, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 39, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall());
        a.ffma(21, 36, 28, 21, Ctrl::stall(1).wait_bar(4));
        a.ffma(13, 37, 29, 13, Ctrl::stall(1));
        a.ffma(18, 38, 30, 18, Ctrl::stall(1));
        a.ffma(19, 39, 31, 19, Ctrl::stall(1));
        a.fadd(23, 23, 28, false, Ctrl::stall(1));
        a.fadd(40, 40, 29, false, Ctrl::stall(1));
        a.fadd(41, 41, 30, false, Ctrl::stall(1));
        a.fadd(42, 42, 31, false, Ctrl::stall(1));

        // High 4 nibbles (bits 16..31 -> bits 22..19) -> R36..39 = 16.0f + nib[4..8]
        a.shf_l_imm(36, qreg, 3, Ctrl::stall(1));
        a.shf_r_u32_imm(37, qreg, 1, Ctrl::stall(1));
        a.shf_r_u32_imm(38, qreg, 5, Ctrl::stall(1));
        a.shf_r_u32_imm(39, qreg, 9, Ctrl::alu_stall());
        a.lop3_imm(36, 36, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0x0078_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 39, 0x0078_0000, 12, 0xEA, Ctrl::alu_stall());
        a.ffma(21, 36, 32, 21, Ctrl::stall(1));
        a.ffma(13, 37, 33, 13, Ctrl::stall(1));
        a.ffma(18, 38, 34, 18, Ctrl::stall(1));
        a.ffma(19, 39, 35, 19, Ctrl::stall(1));
        a.fadd(23, 23, 32, false, Ctrl::stall(1));
        a.fadd(40, 40, 33, false, Ctrl::stall(1));
        a.fadd(41, 41, 34, false, Ctrl::stall(1));
        a.fadd(42, 42, 35, false, if w == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
    }

    // Reduce 4-way dot_q -> R21 and sum_x -> R23
    a.fadd(21, 21, 13, false, Ctrl::stall(1));
    a.fadd(18, 18, 19, false, Ctrl::stall(1));
    a.fadd(23, 23, 40, false, Ctrl::stall(1));
    a.fadd(41, 41, 42, false, Ctrl::alu_stall());
    a.fadd(21, 21, 18, false, Ctrl::stall(1));
    a.fadd(23, 23, 41, false, Ctrl::alu_stall().wait_bar(5));

    // Zero R22 if !P2 (handles partial K % 1024 != 0 tail with zero branch divergence!)
    a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::alu_stall());
    // Unpack d = R22 << 16, m = R22 & 0xFFFF_0000; fold 16.0f nibble bias into -(m + 16*d)!
    a.shf_l_imm(36, 22, 16, Ctrl::stall(1));
    a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(37, 36, 12, 37, Ctrl::alu_stall()); // m + 16.0f * d
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall()); // -(m + 16.0f * d)
    a.ffma(20, 36, 21, 20, Ctrl::alu_stall());
    a.ffma(20, 37, 23, 20, Ctrl::alu_stall());

    // Advance pointers after all loads finished, then BAR.SYNC before next SMEM overwrite!
    a.iadd64_imm(2, 2, 512, Ctrl::stall(1)); // 32 lanes * 16B
    a.iadd64_imm(4, 4, 128, Ctrl::stall(1)); // 32 lanes * 4B
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall()); // 256 threads * 16B
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_q4g32_bf16_f32_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// GDDR7-saturated 5-bit group-32 decode GEMV (`Q5_G32_BF16`, 100% lossless repack of GGML `Q5_K`).
///
/// Layout (`24 B / 32 weights = 0.75 B/param`, 33% smaller than `Q8_G32`):
/// - `p_qs`: `[N, K / 2]` bytes — low 4 bits per weight (16B/group, `LDG.E.128` contiguous).
/// - `p_aux`: `[N, K / 32]` `u64` — `lo32 = packed bf16(d, m)`, `hi32 = 32-bit qh mask` (8B/group, `LDG.E.64`).
/// - Cooperatively caches each 1,024-element `x` tile in 144B-padded SMEM (0 bank conflicts) and unpacks
///   5-bit integers directly into `32.0f + q_u5` via zero-`I2FP` IEEE-754 `SHF + LOP3`.
///
/// Params at `c[0x0][0x380]` (40 bytes): `[p_qs: u64, p_aux: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemv_q5g32_bf16_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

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

    // Cooperative SMEM metadata: R10 = tid >> 3, R14 = (tid>>3)*144 + (tid&7)*16, R43 = lane * 144
    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall());
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1));
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall());

    // p_x_coop = p_x + tid * 16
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

    // p_aux += (safe_row * ng + lane) * 8
    a.shf_l_imm(17, 11, 3, Ctrl::alu_stall()); // ng * 8
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 3, Ctrl::alu_stall()); // lane * 8
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    // g_base = 0 (R17), acc = 0.0 (R20), R12 = 32.0f (0x4200_0000 IEEE-754 5-bit bias!)
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4200_0000, Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    a.ldg_p(Pred::P(0), MemWidth::B128, 28, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3)); // qs
    a.ldg_p(Pred::P(2), MemWidth::B64, 44, 4, desc_ur, 0, Ctrl::stall(2).wr(5)); // R44=dm, R45=qh
    a.iadd_imm(17, 17, 32, Ctrl::stall(1));
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.mov_imm(13, 0, Ctrl::stall(1));
    a.mov_imm(18, 0, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::stall(1));
    a.mov_imm(23, 0, Ctrl::stall(1));
    a.mov_imm(40, 0, Ctrl::stall(1));
    a.mov_imm(41, 0, Ctrl::stall(1));
    a.mov_imm(42, 0, Ctrl::alu_stall().wait_bar(4));
    a.sts_p(Pred::P(0), MemWidth::B128, 14, 28, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // Unpack 4 words (32 x 5-bit weights) -> 32.0f + q_u5 (bits 21..18 = lo4, bit 22 = hi1)
    for w in 0..4usize {
        let qreg = 24 + (w as u8);
        let smem_off = (w as i32) * 32;
        a.lds(MemWidth::B128, 28, 43, smem_off, Ctrl::stall(1).wr(4));
        a.lds(MemWidth::B128, 32, 43, smem_off + 16, Ctrl::stall(2).wr(4));

        // Low 4 weights (bits 0..15 of qreg, bits w*8 + 0..4 of R45)
        let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3).wait_bar(5) } else { Ctrl::stall(1) };
        a.shf_l_imm(36, qreg, 18, c0);
        a.shf_l_imm(37, qreg, 14, Ctrl::stall(1));
        a.shf_l_imm(38, qreg, 10, Ctrl::stall(1));
        a.shf_l_imm(39, qreg, 6, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + k) as u32;
            let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            if bit <= 22 {
                a.shf_l_imm(46 + k as u8, 45, 22 - bit, ctrl);
            } else {
                a.shf_r_u32_imm(46 + k as u8, 45, bit - 22, ctrl);
            }
        }
        a.lop3_imm(36, 36, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 39, 0x003C_0000, 12, 0xEA, Ctrl::alu_stall());
        a.lop3_imm(36, 46, 0x0040_0000, 36, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 47, 0x0040_0000, 37, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 48, 0x0040_0000, 38, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 49, 0x0040_0000, 39, 0xEA, Ctrl::alu_stall());
        a.ffma(21, 36, 28, 21, Ctrl::stall(1).wait_bar(4));
        a.ffma(13, 37, 29, 13, Ctrl::stall(1));
        a.ffma(18, 38, 30, 18, Ctrl::stall(1));
        a.ffma(19, 39, 31, 19, Ctrl::stall(1));
        a.fadd(23, 23, 28, false, Ctrl::stall(1));
        a.fadd(40, 40, 29, false, Ctrl::stall(1));
        a.fadd(41, 41, 30, false, Ctrl::stall(1));
        a.fadd(42, 42, 31, false, Ctrl::stall(1));

        // High 4 weights (bits 16..31 of qreg, bits w*8 + 4..8 of R45)
        a.shf_l_imm(36, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(37, qreg, 2, Ctrl::stall(1));
        a.shf_r_u32_imm(38, qreg, 6, Ctrl::stall(1));
        a.shf_r_u32_imm(39, qreg, 10, Ctrl::stall(1));
        for k in 0..4usize {
            let bit = (w * 8 + 4 + k) as u32;
            let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
            if bit <= 22 {
                a.shf_l_imm(46 + k as u8, 45, 22 - bit, ctrl);
            } else {
                a.shf_r_u32_imm(46 + k as u8, 45, bit - 22, ctrl);
            }
        }
        a.lop3_imm(36, 36, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 37, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 38, 0x003C_0000, 12, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 39, 0x003C_0000, 12, 0xEA, Ctrl::alu_stall());
        a.lop3_imm(36, 46, 0x0040_0000, 36, 0xEA, Ctrl::stall(1));
        a.lop3_imm(37, 47, 0x0040_0000, 37, 0xEA, Ctrl::stall(1));
        a.lop3_imm(38, 48, 0x0040_0000, 38, 0xEA, Ctrl::stall(1));
        a.lop3_imm(39, 49, 0x0040_0000, 39, 0xEA, Ctrl::alu_stall());
        a.ffma(21, 36, 32, 21, Ctrl::stall(1));
        a.ffma(13, 37, 33, 13, Ctrl::stall(1));
        a.ffma(18, 38, 34, 18, Ctrl::stall(1));
        a.ffma(19, 39, 35, 19, Ctrl::stall(1));
        a.fadd(23, 23, 32, false, Ctrl::stall(1));
        a.fadd(40, 40, 33, false, Ctrl::stall(1));
        a.fadd(41, 41, 34, false, Ctrl::stall(1));
        a.fadd(42, 42, 35, false, if w == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
    }

    a.fadd(21, 21, 13, false, Ctrl::stall(1));
    a.fadd(18, 18, 19, false, Ctrl::stall(1));
    a.fadd(23, 23, 40, false, Ctrl::stall(1));
    a.fadd(41, 41, 42, false, Ctrl::alu_stall());
    a.fadd(21, 21, 18, false, Ctrl::stall(1));
    a.fadd(23, 23, 41, false, Ctrl::alu_stall());

    a.mov_imm_p(Pred::NotP(2), 44, 0, Ctrl::alu_stall());
    // Unpack d = R44 << 16, m = R44 & 0xFFFF_0000; fold 32.0f bias (R12) into -(m + 32*d)!
    a.shf_l_imm(36, 44, 16, Ctrl::stall(1));
    a.lop3_imm(37, 44, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall());
    a.ffma(37, 36, 12, 37, Ctrl::alu_stall());
    a.lop3_imm(37, 37, 0x8000_0000, RZ, 0x3C, Ctrl::alu_stall());
    a.ffma(20, 36, 21, 20, Ctrl::alu_stall());
    a.ffma(20, 37, 23, 20, Ctrl::alu_stall());

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1)); // 32 lanes * 16B
    a.iadd64_imm(4, 4, 256, Ctrl::stall(1)); // 32 lanes * 8B
    a.iadd64_imm(6, 6, 4096, Ctrl::addr_stall()); // 256 threads * 16B
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_q5g32_bf16_f32_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// GDDR7-saturated 6-bit per-16-scale decode GEMV (`Q6_G16_BF16`, 100% lossless repack of GGML `Q6_K`).
///
/// Layout (`28 B / 32 weights = 0.875 B/param`, 22% smaller than `Q8_G32` with exact per-16 scales):
/// - `p_qs`: `[N, K / 2]` bytes — low 4 bits of `q_u6 = q_s6 + 32` (`16 B / 32 weights`, `LDG.E.128`).
/// - `p_qh`: `[N, K / 32]` `u64` — high 2 bits per element (`8 B / 32 weights`, `LDG.E.64`).
/// - `p_sc`: `[N, K / 32]` `u32` — `bf16(s0) | (bf16(s1) << 16)` (`4 B / 32 weights`, `LDG.E.32`).
/// - Unpacks 6-bit weights directly into `64.0f + q_u6 = 96.0f + q_s6` via zero-`I2FP` IEEE-754 `SHF + LOP3`.
///
/// Params at `c[0x0][0x380]` (48 bytes):
/// `[p_qs: u64, p_qh: u64, p_sc: u64, p_x: u64, p_y: u64, N: u32, K: u32]`.
pub fn emit_gemv_q6g16_bf16_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qs, R4:5=p_qh, R6:7=p_sc, R8:9=p_x, R50:51=p_y, R10=N (-> g_tid), R11=K (-> ng)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(50, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R14, lane=R15, row=R16; P1 = (row < N); safe_row = min(row, N-1) (R22)
    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 1, 16, 10, Ctrl::pred_stall().wait_bar(1));
    a.iadd_imm(22, 10, -1, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 22, 16, Ctrl::alu_stall());

    // Cooperative SMEM metadata: R10 = tid >> 3, R14 = (tid>>3)*144 + (tid&7)*16, R43 = lane * 144
    a.shf_r_u32_imm(10, 12, 3, Ctrl::stall(1));
    a.lop3_imm(14, 12, 7, RZ, 0xC0, Ctrl::alu_stall());
    a.shf_l_imm(14, 14, 4, Ctrl::alu_stall());
    a.imad_imm(14, 10, 144, 14, Ctrl::stall(1));
    a.imad_imm(43, 15, 144, RZ, Ctrl::alu_stall());

    // p_x_coop = p_x + tid * 16 (R8:9)
    a.shf_l_imm(18, 12, 4, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(8, 8, 18, Ctrl::addr_stall());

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

    // p_qh += (safe_row * ng + lane) * 8
    a.shf_l_imm(17, 11, 3, Ctrl::alu_stall()); // ng * 8
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 3, Ctrl::alu_stall()); // lane * 8
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    // p_sc += (safe_row * ng + lane) * 4
    a.shf_l_imm(17, 11, 2, Ctrl::alu_stall()); // ng * 4
    a.imad(18, 22, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 22, 17, RZ, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 2, Ctrl::alu_stall()); // lane * 4
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    // g_base = 0 (R17), acc = 0.0 (R20), R12 = 64.0f (0x4280_0000 IEEE-754 6-bit bias!)
    a.mov_imm(17, 0, Ctrl::stall(1));
    a.mov_imm(20, 0, Ctrl::stall(1));
    a.mov_imm(12, 0x4280_0000, Ctrl::alu_stall().wait_bar(0));

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    a.iadd(36, 17, 10, Ctrl::stall(1));
    a.iadd(37, 17, 15, Ctrl::alu_stall());
    a.isetp(CmpOp::Lt, false, 0, 36, 11, Ctrl::stall(1));
    a.isetp(CmpOp::Lt, false, 2, 37, 11, Ctrl::pred_stall());
    a.ldg_p(Pred::P(0), MemWidth::B128, 28, 8, desc_ur, 0, Ctrl::stall(1).wr(4)); // x
    a.ldg_p(Pred::P(2), MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wr(3)); // qs
    a.ldg_p(Pred::P(2), MemWidth::B64, 44, 4, desc_ur, 0, Ctrl::stall(1).wr(3)); // qh (R44=lo16, R45=hi16)
    a.ldg_p(Pred::P(2), MemWidth::B32, 22, 6, desc_ur, 0, Ctrl::stall(2).wr(5)); // sc (bf16 s0, s1)
    a.iadd_imm(17, 17, 32, Ctrl::alu_stall().wait_bar(4));
    a.sts_p(Pred::P(0), MemWidth::B128, 14, 28, 0, Ctrl::stall(2).rd(0));
    a.nop(Ctrl::stall(1).wait_bar(0));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));

    // Two 16-element sub-blocks (half16=0 uses R44 + s0, half16=1 uses R45 + s1)
    for half16 in 0..2usize {
        let qh_reg = 44 + (half16 as u8);
        a.mov_imm(21, 0, Ctrl::stall(1));
        a.mov_imm(13, 0, Ctrl::stall(1));
        a.mov_imm(18, 0, Ctrl::stall(1));
        a.mov_imm(19, 0, Ctrl::stall(1));
        a.mov_imm(23, 0, Ctrl::stall(1));
        a.mov_imm(40, 0, Ctrl::stall(1));
        a.mov_imm(41, 0, Ctrl::stall(1));
        a.mov_imm(42, 0, Ctrl::alu_stall());

        for sub in 0..2usize {
            let w = half16 * 2 + sub;
            let qreg = 24 + (w as u8);
            let smem_off = (w as i32) * 32;
            a.lds(MemWidth::B128, 28, 43, smem_off, Ctrl::stall(1).wr(4));
            a.lds(MemWidth::B128, 32, 43, smem_off + 16, Ctrl::stall(2).wr(4));

            // Low 4 weights -> 64.0f + q_u6 = 96.0f + q_s6 (lo4 -> bits 20..17, hi2 -> bits 22..21)
            let c0 = if w == 0 { Ctrl::stall(1).wait_bar(3) } else { Ctrl::stall(1) };
            a.shf_l_imm(36, qreg, 17, c0);
            a.shf_l_imm(37, qreg, 13, Ctrl::stall(1));
            a.shf_l_imm(38, qreg, 9, Ctrl::stall(1));
            a.shf_l_imm(39, qreg, 5, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + k * 2) as u32;
                let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
                if bit <= 21 {
                    a.shf_l_imm(46 + k as u8, qh_reg, 21 - bit, ctrl);
                } else {
                    a.shf_r_u32_imm(46 + k as u8, qh_reg, bit - 21, ctrl);
                }
            }
            a.lop3_imm(36, 36, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            a.lop3_imm(37, 37, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            a.lop3_imm(38, 38, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            a.lop3_imm(39, 39, 0x001E_0000, 12, 0xEA, Ctrl::alu_stall());
            a.lop3_imm(36, 46, 0x0060_0000, 36, 0xEA, Ctrl::stall(1));
            a.lop3_imm(37, 47, 0x0060_0000, 37, 0xEA, Ctrl::stall(1));
            a.lop3_imm(38, 48, 0x0060_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(39, 49, 0x0060_0000, 39, 0xEA, Ctrl::alu_stall());
            a.ffma(21, 36, 28, 21, Ctrl::stall(1).wait_bar(4));
            a.ffma(13, 37, 29, 13, Ctrl::stall(1));
            a.ffma(18, 38, 30, 18, Ctrl::stall(1));
            a.ffma(19, 39, 31, 19, Ctrl::stall(1));
            a.fadd(23, 23, 28, false, Ctrl::stall(1));
            a.fadd(40, 40, 29, false, Ctrl::stall(1));
            a.fadd(41, 41, 30, false, Ctrl::stall(1));
            a.fadd(42, 42, 31, false, Ctrl::stall(1));

            // High 4 weights -> 64.0f + q_u6 = 96.0f + q_s6
            a.shf_l_imm(36, qreg, 1, Ctrl::stall(1));
            a.shf_r_u32_imm(37, qreg, 3, Ctrl::stall(1));
            a.shf_r_u32_imm(38, qreg, 7, Ctrl::stall(1));
            a.shf_r_u32_imm(39, qreg, 11, Ctrl::stall(1));
            for k in 0..4usize {
                let bit = (sub * 16 + (4 + k) * 2) as u32;
                let ctrl = if k == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
                if bit <= 21 {
                    a.shf_l_imm(46 + k as u8, qh_reg, 21 - bit, ctrl);
                } else {
                    a.shf_r_u32_imm(46 + k as u8, qh_reg, bit - 21, ctrl);
                }
            }
            a.lop3_imm(36, 36, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            a.lop3_imm(37, 37, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            a.lop3_imm(38, 38, 0x001E_0000, 12, 0xEA, Ctrl::stall(1));
            a.lop3_imm(39, 39, 0x001E_0000, 12, 0xEA, Ctrl::alu_stall());
            a.lop3_imm(36, 46, 0x0060_0000, 36, 0xEA, Ctrl::stall(1));
            a.lop3_imm(37, 47, 0x0060_0000, 37, 0xEA, Ctrl::stall(1));
            a.lop3_imm(38, 48, 0x0060_0000, 38, 0xEA, Ctrl::stall(1));
            a.lop3_imm(39, 49, 0x0060_0000, 39, 0xEA, Ctrl::alu_stall());
            a.ffma(21, 36, 32, 21, Ctrl::stall(1));
            a.ffma(13, 37, 33, 13, Ctrl::stall(1));
            a.ffma(18, 38, 34, 18, Ctrl::stall(1));
            a.ffma(19, 39, 35, 19, Ctrl::stall(1));
            a.fadd(23, 23, 32, false, Ctrl::stall(1));
            a.fadd(40, 40, 33, false, Ctrl::stall(1));
            a.fadd(41, 41, 34, false, Ctrl::stall(1));
            a.fadd(42, 42, 35, false, if sub == 1 { Ctrl::alu_stall() } else { Ctrl::stall(1) });
        }

        a.fadd(21, 21, 13, false, Ctrl::stall(1));
        a.fadd(18, 18, 19, false, Ctrl::stall(1));
        a.fadd(23, 23, 40, false, Ctrl::stall(1));
        a.fadd(41, 41, 42, false, Ctrl::alu_stall());
        a.fadd(21, 21, 18, false, Ctrl::stall(1));
        let c_red = if half16 == 0 { Ctrl::alu_stall().wait_bar(5) } else { Ctrl::alu_stall() };
        a.fadd(23, 23, 41, false, c_red);

        if half16 == 0 {
            a.mov_imm_p(Pred::NotP(2), 22, 0, Ctrl::alu_stall());
            a.shf_l_imm(37, 22, 16, Ctrl::stall(1)); // s0
        } else {
            a.lop3_imm(37, 22, 0xFFFF_0000, RZ, 0xC0, Ctrl::stall(1)); // s1
        }
        // dot_s6 = dot_shifted - 96.0f * sum_x; acc += s * dot_s6
        a.fmul_imm(36, 23, -96.0, Ctrl::alu_stall());
        a.fadd(21, 21, 36, false, Ctrl::alu_stall());
        a.ffma(20, 37, 21, 20, Ctrl::alu_stall());
    }

    a.iadd64_imm(2, 2, 512, Ctrl::stall(1)); // 32 lanes * 16B
    a.iadd64_imm(4, 4, 256, Ctrl::stall(1)); // 32 lanes * 8B
    a.iadd64_imm(6, 6, 128, Ctrl::stall(1)); // 32 lanes * 4B
    a.iadd64_imm(8, 8, 4096, Ctrl::addr_stall()); // 256 threads * 16B
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(6));
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    let l_exit = a.new_label();
    a.bra_p(Pred::NotP(1), l_exit, Ctrl::stall(5));
    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 50, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_q6g16_bf16_f32_sm120".into(),
        code: a.finish(),
        regs: 56,
        barriers: 1,
        smem_bytes: 4608,
        block_x: 256,
    }
}

/// GDDR7-saturated 8-bit group-32 decode GEMV (`Q8_G32_F32`, exact lossless container for `Q5_K`/`Q6_K`/`Q8_0`).
///
/// Layout:
/// - `p_qs`: `[N, K]` signed `i8` row-major (32 bytes per group).
/// - `p_s`: `[N, K / 32]` `f32` per-group scales.
/// - 1 warp/row, 8 rows/CTA: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `K % 32 == 0`.
///
/// Params at `c[0x0][0x380]` (40 bytes):
/// - `+0x00`: `p_qs: u64`, `+0x08`: `p_s: u64`, `+0x10`: `p_x: u64`, `+0x18`: `p_y: u64`,
/// - `+0x20`: `n_rows: u32`, `+0x24`: `k_dim: u32`.
pub fn emit_gemv_q8g32_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qs, R4:5=p_s, R6:7=p_x, R8:9=p_y, R10=N, R11=K
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(11, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1));
    a.s2r(12, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    a.shf_r_u32_imm(14, 12, 5, Ctrl::alu_stall().wait_bar(2)); // warp
    a.lop3_imm(15, 12, 31, RZ, 0xC0, Ctrl::alu_stall()); // lane
    a.imad_imm(16, 13, 8, 14, Ctrl::alu_stall()); // row
    a.isetp(CmpOp::Ge, false, 0, 16, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // 100% coalesced 16 weights/lane (512 weights = 16 groups per warp step)!
    // p_qs += row * K + lane * 16 (512 B contiguous per warp LDG.E.128!)
    a.imad(18, 16, 11, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 11, RZ, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());
    a.shf_l_imm(18, 15, 4, Ctrl::alu_stall()); // lane * 16
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 18, Ctrl::addr_stall());

    // ng = K >> 5 (R17); p_s += (row * ng + (lane >> 1)) * 4 (64 B contiguous per warp!)
    a.shf_r_u32_imm(17, 11, 5, Ctrl::alu_stall());
    a.shf_l_imm(17, 17, 2, Ctrl::alu_stall()); // ng * 4
    a.imad(18, 16, 17, RZ, Ctrl::stall(1));
    a.imad_hi(19, 16, 17, RZ, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());
    a.shf_r_u32_imm(18, 15, 1, Ctrl::alu_stall()); // lane >> 1 (0..15)
    a.shf_l_imm(18, 18, 2, Ctrl::alu_stall()); // (lane >> 1) * 4
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 18, Ctrl::addr_stall());

    // p_x += lane * 64 (16 f32s = 64 B)
    a.shf_l_imm(18, 15, 6, Ctrl::alu_stall());
    a.iadd64(6, 6, 18, Ctrl::addr_stall());

    a.shf_l_imm(17, 15, 4, Ctrl::stall(1)); // k_pos = lane * 16
    a.mov_imm(20, 0, Ctrl::stall(1)); // acc = 0.0
    a.mov_imm(40, 0x4380_0000, Ctrl::alu_stall()); // 256.0f IEEE-754 u8 unpack bias

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 0, 17, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_done, Ctrl::stall(5));

    // Load 16 i8 weights (16B contiguous -> R24..27) and group scale f32 -> R22
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 22, 4, desc_ur, 0, Ctrl::stall(2).wr(5));
    a.iadd_imm(17, 17, 512, Ctrl::stall(1));
    // 4-way pipelined accumulators: R21, R36, R37, R38
    a.mov_imm(21, 0, Ctrl::stall(1));
    a.mov_imm(36, 0, Ctrl::stall(1));
    a.mov_imm(37, 0, Ctrl::stall(1));
    a.mov_imm(38, 0, Ctrl::alu_stall());

    // 4 chunks of 4 weights (16 total), zero-I2FP bit-exact i8->f32 via `(u8 << s & 0x007F_8000 | 256.0f) - 384.0f`!
    for chunk in 0..4usize {
        let w_reg = 24 + (chunk as u8);
        let x_off = (chunk as i32) * 16;
        a.ldg(MemWidth::B128, 28, 6, desc_ur, x_off, Ctrl::stall(2).wr(4));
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
        a.ffma(21, 32, 28, 21, Ctrl::stall(1).wait_bar(4));
        a.ffma(36, 33, 29, 36, Ctrl::stall(1));
        a.ffma(37, 34, 30, 37, Ctrl::stall(1));
        let c_last = if chunk == 3 { Ctrl::alu_stall() } else { Ctrl::stall(1) };
        a.ffma(38, 35, 31, 38, c_last);
    }
    a.fadd(21, 21, 36, false, Ctrl::stall(1));
    a.fadd(37, 37, 38, false, Ctrl::alu_stall());
    a.fadd(21, 21, 37, false, Ctrl::alu_stall());
    a.ffma(20, 22, 21, 20, Ctrl::alu_stall().wait_bar(5));

    // Advance pointers after all loads completed (WAR-free!)
    a.iadd64_imm(2, 2, 512, Ctrl::stall(1)); // 32 lanes * 16B
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1)); // 16 groups * 4B
    a.iadd64_imm(6, 6, 2048, Ctrl::addr_stall()); // 32 lanes * 64B
    a.bra(l_loop, Ctrl::stall(5));

    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 20, 21);

    a.isetp_imm(CmpOp::Ne, false, 0, 15, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(18, 16, 2, Ctrl::alu_stall());
    a.mov_imm(19, 0, Ctrl::alu_stall());
    a.iadd64(24, 8, 18, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 24, 20, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "gemv_q8g32_f32_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Causal 4-tap depthwise Conv1D + in-place rolling state shift + SiLU activation for Qwen3.5 DeltaNet.
///
/// - `p_state`: `[3, C]` f32 (`s0` = oldest `t-3`, `s1` = `t-2`, `s2` = `t-1`).
/// - `p_w`: `[C, 4]` f32 (`w[c*4 + 0..4]` matching GGML `ssm_conv1d.weight` shape `(4, 8192)`!).
/// - Computes `y = s0*w0 + s1*w1 + s2*w2 + in*w3`, shifts `(s0,s1,s2) <- (s1,s2,in)`, writes `out[c] = SiLU(y)`.
/// - Launch with `grid = ((C + 255) / 256, 1, 1)`, `block = (256, 1, 1)`.
///
/// Params at `c[0x0][0x380]` (36 bytes): `[p_in: u64, p_state: u64, p_w: u64, p_out: u64, c_dim: u32]`.
pub fn emit_conv1d_silu_k4_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_in, R4:5=p_state, R6:7=p_w, R8:9=p_out, R10=C
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // c = cta_x * 256 + tid (R13)
    a.imad_imm(13, 12, 256, 11, Ctrl::alu_stall().wait_bar(2));
    a.isetp(CmpOp::Ge, false, 0, 13, 10, Ctrl::pred_stall().wait_bar(1));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // Byte offsets: c_off = c * 4 (R14:15), c_stride = C * 4 (R16:17)
    a.shf_l_imm(14, 13, 2, Ctrl::stall(1));
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.shf_l_imm(16, 10, 2, Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::alu_stall());

    a.iadd64(2, 2, 14, Ctrl::stall(1)); // &in[c]
    a.iadd64(8, 8, 14, Ctrl::stall(1)); // &out[c]
    a.iadd64(4, 4, 14, Ctrl::alu_stall()); // &s0[c]
    a.iadd64(18, 4, 16, Ctrl::alu_stall()); // &s1[c]
    a.iadd64(20, 18, 16, Ctrl::stall(1)); // &s2[c]
    // &w[c*4] = p_w + c * 16
    a.shf_l_imm(14, 13, 4, Ctrl::alu_stall());
    a.iadd64(6, 6, 14, Ctrl::addr_stall());

    a.ldg(MemWidth::B32, 22, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // cur
    a.ldg(MemWidth::B32, 23, 4, desc_ur, 0, Ctrl::stall(1).wr(3)); // s0
    a.ldg(MemWidth::B32, 24, 18, desc_ur, 0, Ctrl::stall(1).wr(3)); // s1
    a.ldg(MemWidth::B32, 25, 20, desc_ur, 0, Ctrl::stall(1).wr(3)); // s2
    a.ldg(MemWidth::B128, 28, 6, desc_ur, 0, Ctrl::stall(2).wr(4)); // w0..w3

    // Shift state in-place: s0 <- s1, s1 <- s2, s2 <- cur
    a.stg(MemWidth::B32, 4, 24, desc_ur, 0, Ctrl::stall(1).wait_bar(3));
    a.stg(MemWidth::B32, 18, 25, desc_ur, 0, Ctrl::stall(1));
    a.stg(MemWidth::B32, 20, 22, desc_ur, 0, Ctrl::stall(1));

    // y = s0*w0 + s1*w1 + s2*w2 + cur*w3
    a.fmul(26, 23, 28, Ctrl::alu_stall().wait_bar(4));
    a.ffma(26, 24, 29, 26, Ctrl::alu_stall());
    a.ffma(26, 25, 30, 26, Ctrl::alu_stall());
    a.ffma(26, 22, 31, 26, Ctrl::alu_stall());

    // SiLU(y) = y / (1 + exp2(-y * LOG2_E))
    a.fmul_imm(27, 26, -std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 27, 27, Ctrl::stall(4).wr(3));
    a.fadd_imm(27, 27, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 27, 27, Ctrl::stall(4).wr(3));
    a.fmul(26, 26, 27, Ctrl::alu_stall().wait_bar(3));
    a.stg(MemWidth::B32, 8, 26, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "conv1d_silu_k4_f32_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused Blackwell `sm_120a` Gated DeltaNet single-token recurrence (`H_v = 32, H_k = 16, S = 128`).
///
/// Each warp owns one row `(h, j)` (`h in 0..32`, `j in 0..128`, `kh = h & 15`), holding `M[h, j, 0..128]`
/// entirely in 4 FP32 registers per lane (`32 * 4 = 128`).
/// - L2-normalizes `q[kh]` (scaled by `1 / sqrt(128)`) and `k[kh]` in registers matching `ggml_l2_norm`.
/// - Computes `decay = exp(softplus(alpha[h] + dt_bias[h]) * ssm_a[h])` and `beta = sigmoid(beta[h])`.
/// - Decays `M`, computes `sk = dot(M, k)`, `d = (v[h, j] - sk) * beta`, updates `M += k * d` in-place,
///   and writes `out[h, j] = dot(M, q)`.
///
/// Launch with `grid = (512, 1, 1)` (`4,096` warps = `32 * 128`), `block = (256, 1, 1)`.
///
/// Params at `c[0x0][0x380]` (60 bytes):
/// - `+0x00`: `p_qkv_conv: u64` (`[Q: 2048, K: 2048, V: 4096]` f32)
/// - `+0x08`: `p_alpha: u64` (`[32]` f32)
/// - `+0x10`: `p_beta: u64` (`[32]` f32)
/// - `+0x18`: `p_dt_bias: u64` (`[32]` f32)
/// - `+0x20`: `p_ssm_a: u64` (`[32]` f32)
/// - `+0x28`: `p_state: u64` (`[32, 128, 128]` f32)
/// - `+0x30`: `p_out: u64` (`[32, 128]` f32)
/// - `+0x38`: `eps_sq: f32` (`eps * eps`, e.g. `1e-12f32`)
pub fn emit_deltanet_step_d128_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qkv, R4:5=p_alpha, R6:7=p_beta, R8:9=p_dt_bias, R10:11=p_ssm_a, R12:13=p_state, R14:15=p_out, R16=eps_sq
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc64(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc64(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(16, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1));
    a.s2r(17, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(18, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // warp=R19, lane=R20, row=cta_x*8+warp (R21), h=row>>7 (R22), j=row&127 (R23), kh=h&15 (R24)
    a.shf_r_u32_imm(19, 17, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(20, 17, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(21, 18, 8, 19, Ctrl::alu_stall());
    a.shf_r_u32_imm(22, 21, 7, Ctrl::stall(1)); // h (0..31)
    a.lop3_imm(23, 21, 127, RZ, 0xC0, Ctrl::stall(1)); // j (0..127)
    a.lop3_imm(24, 22, 15, RZ, 0xC0, Ctrl::alu_stall()); // kh = h % 16

    // Load Q[kh, lane*4..+3] -> R28..31, K[kh, lane*4..+3] -> R32..35
    // q_off = kh * 512 + lane * 16 (R26:27)
    a.shf_l_imm(26, 24, 9, Ctrl::alu_stall());
    a.imad_imm(26, 20, 16, 26, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(36, 2, 26, Ctrl::addr_stall().wait_bar(1)); // &Q[kh, lane*4]
    a.ldg(MemWidth::B128, 28, 36, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 32, 36, desc_ur, 2048 * 4, Ctrl::stall(1).wr(3)); // K at +8192B

    // Load V[h, j] -> R38 (at p_qkv + 4096*4 + row*4) using dedicated R54:55 so R36:37 stays immutable during Q/K LDG!
    a.shf_l_imm(26, 21, 2, Ctrl::alu_stall()); // row * 4
    a.iadd64(54, 2, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 38, 54, desc_ur, 4096 * 4, Ctrl::stall(1).wr(4)); // v_j

    // Load alpha[h] -> R39, beta[h] -> R40, dt_bias[h] -> R41, ssm_a[h] -> R42
    a.shf_l_imm(26, 22, 2, Ctrl::alu_stall()); // h * 4
    a.iadd64(4, 4, 26, Ctrl::stall(1));
    a.iadd64(6, 6, 26, Ctrl::stall(1));
    a.iadd64(8, 8, 26, Ctrl::stall(1));
    a.iadd64(10, 10, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 39, 4, desc_ur, 0, Ctrl::stall(1).wr(4)); // alpha_h
    a.ldg(MemWidth::B32, 40, 6, desc_ur, 0, Ctrl::stall(1).wr(4)); // beta_h
    a.ldg(MemWidth::B32, 41, 8, desc_ur, 0, Ctrl::stall(1).wr(4)); // dt_h
    a.ldg(MemWidth::B32, 42, 10, desc_ur, 0, Ctrl::stall(1).wr(4)); // a_h

    // Compute &M[h, j, lane*4] = p_state + row * 512 + lane * 16 (R12:13) and load M[0..4] -> R44..47 on bar(2)
    // (bar(2) is independent of emit_warp_sum_f32's bar(5), letting M load fully overlap with L2-norm/beta/softplus!)
    a.shf_l_imm(26, 21, 9, Ctrl::alu_stall()); // row * 512 (<= 4096 * 512 = 2 MiB, fits u32!)
    a.imad_imm(26, 20, 16, 26, Ctrl::alu_stall());
    a.iadd64(12, 12, 26, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 44, 12, desc_ur, 0, Ctrl::stall(2).wr(2));

    // L2-norm Q (R28..31) & scale by 1 / sqrt(128) = 0.0883883476
    a.fmul(48, 28, 28, Ctrl::alu_stall().wait_bar(3));
    a.ffma(48, 29, 29, 48, Ctrl::alu_stall());
    a.ffma(48, 30, 30, 48, Ctrl::alu_stall());
    a.ffma(48, 31, 31, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fmnmx(48, 48, 16, true, Ctrl::alu_stall()); // max(ss_q, eps^2)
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
    a.fmnmx(48, 48, 16, true, Ctrl::alu_stall()); // max(ss_k, eps^2)
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for r in 32..36u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    // Compute beta_sig (R40) = 1 / (1 + exp2(-beta_h * LOG2_E))
    a.fmul_imm(49, 40, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Ex2, 49, 49, Ctrl::stall(4).wr(3));
    a.fadd_imm(49, 49, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 40, 49, Ctrl::stall(4).wr(3)); // R40 = beta_sig

    // Compute decay (R49) = exp2(softplus(alpha_h + dt_h) * a_h * LOG2_E)
    // softplus(x) = x > 20 ? x : log2(1 + exp2(min(x, 20) * LOG2_E)) * LN_2
    a.fadd(50, 39, 41, false, Ctrl::alu_stall()); // x = alpha_h + dt_h
    a.mov_imm(51, 20.0f32.to_bits(), Ctrl::alu_stall());
    a.fmnmx(52, 50, 51, false, Ctrl::alu_stall()); // x_clamped = min(x, 20.0)
    a.fmul_imm(52, 52, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 52, 52, Ctrl::stall(4).wr(4));
    a.fadd_imm(52, 52, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Lg2, 52, 52, Ctrl::stall(4).wr(4));
    a.fmul_imm(52, 52, std::f32::consts::LN_2, Ctrl::alu_stall().wait_bar(4)); // softplus_small
    a.fsetp_imm(CmpOp::Gt, 0, 50, 20.0, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 52, 50, Ctrl::alu_stall()); // R52 = softplus(x)
    a.fmul(52, 52, 42, Ctrl::alu_stall()); // g = softplus(x) * ssm_a[h]
    a.fmul_imm(52, 52, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 49, 52, Ctrl::stall(4).wr(4)); // R49 = decay

    // 1. Decay state M[0..4] *= decay
    a.fmul(44, 44, 49, Ctrl::stall(1).wait_bar(4).wait_bar(2));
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
    a.fadd(50, 50, 38, true, Ctrl::alu_stall().wait_bar(3)); // v_j - sk
    a.fmul(50, 50, 40, Ctrl::alu_stall()); // d

    // 4. M[0..4] += k[0..4] * d and store updated state back to VRAM
    a.ffma(44, 32, 50, 44, Ctrl::stall(1));
    a.ffma(45, 33, 50, 45, Ctrl::stall(1));
    a.ffma(46, 34, 50, 46, Ctrl::stall(1));
    a.ffma(47, 35, 50, 47, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 12, 44, desc_ur, 0, Ctrl::stall(2));

    // 5. o = warp_sum(M * q)
    a.fmul(50, 44, 28, Ctrl::alu_stall());
    a.ffma(50, 45, 29, 50, Ctrl::alu_stall());
    a.ffma(50, 46, 30, 50, Ctrl::alu_stall());
    a.ffma(50, 47, 31, 50, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 50, 51);

    // Lane 0 stores out[h * 128 + j]
    a.isetp_imm(CmpOp::Ne, false, 0, 20, 0, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(26, 21, 2, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(14, 14, 26, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 14, 50, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "deltanet_step_d128_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused per-head gated RMSNorm for Qwen3.5 DeltaNet (`d = 128`):
/// `out[h, d] = (in[h, d] * rsqrt(mean(in[h]^2) + eps) * w[d]) * SiLU(z[h, d])`.
///
/// Launch with `grid = (32, 1, 1)`, `block = (128, 1, 1)` (`4` warps/CTA, 16 B SMEM).
/// Params at `c[0x0][0x380]` (36 bytes): `[p_in: u64, p_w: u64, p_z: u64, p_out: u64, eps: f32]`.
pub fn emit_rmsnorm_gated_d128_f32_sm120() -> GeneratedKernelSm120 {
    let desc_ur = 4u8;
    let mut b = Sm120Asm::new();
    b.emit_prologue(desc_ur);
    b.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    b.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    b.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    b.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    b.ldc(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    b.s2r(11, SReg::TidX, Ctrl::stall(1).wr(2));
    b.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    b.imad_imm(14, 12, 128, 11, Ctrl::alu_stall().wait_bar(2));
    b.shf_l_imm(14, 14, 2, Ctrl::stall(1));
    b.mov_imm(15, 0, Ctrl::stall(1));
    b.shf_l_imm(16, 11, 2, Ctrl::stall(1));
    b.mov_imm(17, 0, Ctrl::alu_stall());
    b.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    b.iadd64(4, 4, 16, Ctrl::stall(1));
    b.iadd64(6, 6, 14, Ctrl::stall(1));
    b.iadd64(8, 8, 14, Ctrl::addr_stall());

    b.ldg(MemWidth::B32, 18, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // x
    b.ldg(MemWidth::B32, 19, 4, desc_ur, 0, Ctrl::stall(1).wr(4)); // w
    b.ldg(MemWidth::B32, 20, 6, desc_ur, 0, Ctrl::stall(2).wr(4)); // z

    b.fmul(21, 18, 18, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut b, 21, 22);
    b.lop3_imm(22, 11, 31, RZ, 0xC0, Ctrl::stall(1));
    b.shf_r_u32_imm(23, 11, 5, Ctrl::alu_stall());
    b.shf_l_imm(23, 23, 2, Ctrl::alu_stall());
    b.isetp_imm(CmpOp::Eq, false, 0, 22, 0, Ctrl::pred_stall());
    b.sts_p(Pred::P(0), MemWidth::B32, 23, 21, 0, Ctrl::stall(2));
    b.bar_sync(Ctrl::stall(5));

    b.mov_imm(23, 0, Ctrl::alu_stall());
    b.lds(MemWidth::B128, 24, 23, 0, Ctrl::stall(2).wr(3));
    b.fadd(21, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    b.fadd(24, 26, 27, false, Ctrl::alu_stall());
    b.fadd(21, 21, 24, false, Ctrl::alu_stall());
    b.mov_imm(22, (1.0f32 / 128.0f32).to_bits(), Ctrl::alu_stall());
    b.ffma(21, 21, 22, 10, Ctrl::alu_stall()); // mean + eps
    b.mufu(MufuOp::Rsq, 21, 21, Ctrl::stall(4).wr(3)); // inv_rms

    // SiLU(z) = z / (1 + exp2(-z * LOG2_E))
    b.fmul_imm(22, 20, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    b.mufu(MufuOp::Ex2, 22, 22, Ctrl::stall(4).wr(4));
    b.fadd_imm(22, 22, 1.0, Ctrl::alu_stall().wait_bar(4));
    b.mufu(MufuOp::Rcp, 22, 22, Ctrl::stall(4).wr(4));
    b.fmul(20, 20, 22, Ctrl::alu_stall().wait_bar(4)); // silu(z)

    // out = (x * inv_rms * w) * silu(z)
    b.fmul(18, 18, 21, Ctrl::alu_stall().wait_bar(3));
    b.fmul(18, 18, 19, Ctrl::alu_stall());
    b.fmul(18, 18, 20, Ctrl::alu_stall());
    b.stg(MemWidth::B32, 8, 18, desc_ur, 0, Ctrl::stall(5));

    b.exit(Ctrl::stall(5));
    b.bra_self();

    GeneratedKernelSm120 {
        name: "rmsnorm_gated_d128_f32_sm120".into(),
        code: b.finish(),
        regs: 36,
        barriers: 1,
        smem_bytes: 256,
        block_x: 128,
    }
}

/// Fused per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim = 64`, dims `64..256` passthrough)
/// for Qwen3.5 full GQA layers.
///
/// - Reads `src[h * src_stride_elems + d]` (`src_stride_elems = 512` for interleaved Q+Gate, `256` for K).
/// - Writes normalized & partially rotated `dst[h * 256 + d]` (can write directly into `k_cache[pos]`!).
/// - Launch with `grid = (n_heads, 1, 1)`, `block = (256, 1, 1)`, `smem = 1280 B`.
///
/// Params at `c[0x0][0x380]` (48 bytes):
/// - `+0x00`: `p_src: u64`, `+0x08`: `p_w: u64` (`[256]`), `+0x10`: `p_cos: u64` (`[32]`),
/// - `+0x18`: `p_sin: u64` (`[32]`), `+0x20`: `p_dst: u64`,
/// - `+0x28`: `src_stride_elems: u32`, `+0x2c`: `eps: f32`.
pub fn emit_qwen35_head_norm_rope_d256_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_src, R4:5=p_w, R6:7=p_cos, R8:9=p_sin, R10:11=p_dst, R12=src_stride, R13=eps
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.s2r(14, SReg::TidX, Ctrl::stall(1).wr(2)); // d (0..255)
    a.s2r(15, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // h

    // Load x = src[h * src_stride + d] and w = w[d]
    a.imad(16, 15, 12, 14, Ctrl::alu_stall().wait_bar(1).wait_bar(2));
    a.shf_l_imm(16, 16, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 16, Ctrl::alu_stall());
    a.shf_l_imm(16, 14, 2, Ctrl::alu_stall()); // d * 4
    a.iadd64(4, 4, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 18, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // x
    a.ldg(MemWidth::B32, 19, 4, desc_ur, 0, Ctrl::stall(2).wr(4)); // w

    // Warp + 8-warp SMEM reduction at smem[1024..1056]
    a.fmul(20, 18, 18, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut a, 20, 21);
    a.lop3_imm(21, 14, 31, RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32_imm(22, 14, 5, Ctrl::alu_stall()); // warp (0..7)
    a.shf_l_imm(22, 22, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 21, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 20, 1024, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(5));

    a.mov_imm(22, 1024, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3));
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(2).wr(3));
    a.fadd(20, 24, 25, false, Ctrl::alu_stall().wait_bar(3));
    a.fadd(24, 26, 27, false, Ctrl::alu_stall());
    a.fadd(20, 20, 24, false, Ctrl::alu_stall());
    a.fadd(28, 28, 29, false, Ctrl::alu_stall());
    a.fadd(30, 30, 31, false, Ctrl::alu_stall());
    a.fadd(28, 28, 30, false, Ctrl::alu_stall());
    a.fadd(20, 20, 28, false, Ctrl::alu_stall()); // sum(x^2)
    a.mov_imm(21, (1.0f32 / 256.0f32).to_bits(), Ctrl::alu_stall());
    a.ffma(20, 20, 21, 13, Ctrl::alu_stall()); // mean + eps
    a.mufu(MufuOp::Rsq, 20, 20, Ctrl::stall(4).wr(3)); // inv_rms

    // y_norm = x * inv_rms * w -> store dims 0..64 into SMEM[0..256] for RoPE pair exchange!
    a.fmul(18, 18, 20, Ctrl::alu_stall().wait_bar(3));
    a.fmul(18, 18, 19, Ctrl::alu_stall().wait_bar(4)); // R18 = y_norm
    a.shf_l_imm(22, 14, 2, Ctrl::alu_stall()); // d * 4
    a.isetp_imm(CmpOp::Lt, false, 0, 14, 64, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 22, 18, 0, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(5));

    // Only dims 0..64 apply NeoX RoPE (half = 32):
    // j = d & 31; partner = d ^ 32; load cos[j], sin[j], x_partner = smem[partner * 4]
    let l_store = a.new_label();
    a.isetp_imm(CmpOp::Ge, false, 0, 14, 64, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_store, Ctrl::stall(5));

    a.lop3_imm(23, 14, 31, RZ, 0xC0, Ctrl::stall(1)); // j = d & 31
    a.lop3_imm(24, 14, 32, RZ, 0x3C, Ctrl::alu_stall()); // partner = d ^ 32
    a.shf_l_imm(24, 24, 2, Ctrl::alu_stall()); // partner * 4
    a.lds(MemWidth::B32, 25, 24, 0, Ctrl::stall(2).wr(3)); // x_partner

    a.shf_l_imm(16, 23, 2, Ctrl::alu_stall()); // j * 4
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(6, 6, 16, Ctrl::stall(1)); // &cos[j]
    a.iadd64(8, 8, 16, Ctrl::addr_stall()); // &sin[j]
    a.ldg(MemWidth::B32, 26, 6, desc_ur, 0, Ctrl::stall(1).wr(4)); // cos
    a.ldg(MemWidth::B32, 27, 8, desc_ur, 0, Ctrl::stall(2).wr(4)); // sin

    // If d < 32: out = y_norm * cos - x_partner * sin
    // If d >= 32: out = x_partner * sin + y_norm * cos
    a.fmul(28, 18, 26, Ctrl::alu_stall().wait_bar(4)); // y_norm * cos
    a.fmul(29, 25, 27, Ctrl::alu_stall().wait_bar(3)); // x_partner * sin
    a.fadd(30, 29, 28, true, Ctrl::stall(1)); // y_norm*cos - x_partner*sin (d < 32)
    a.fadd(31, 28, 29, false, Ctrl::alu_stall()); // y_norm*cos + x_partner*sin (d >= 32)
    a.isetp_imm(CmpOp::Lt, false, 0, 14, 32, Ctrl::pred_stall());
    a.mov_reg_p(Pred::P(0), 18, 30, Ctrl::stall(1));
    a.mov_reg_p(Pred::NotP(0), 18, 31, Ctrl::alu_stall());

    a.bind_label(l_store);
    // Write dst[h * 256 + d] = R18
    a.imad_imm(16, 15, 256, 14, Ctrl::alu_stall());
    a.shf_l_imm(16, 16, 2, Ctrl::alu_stall());
    a.mov_imm(17, 0, Ctrl::alu_stall());
    a.iadd64(10, 10, 16, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 10, 18, desc_ur, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "qwen35_head_norm_rope_d256_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 256,
    }
}

/// Register-resident causal GQA FlashDecoding (`head_dim = 256`, 8 f32s/lane = `2 x LDG.E.128`)
/// with fused Qwen3.5 sigmoid output gating `O[h, d] *= sigmoid(q_full[h * 512 + 256 + d])`.
///
/// Launch with `grid = (n_heads, 1, 1)`, `block = (32, 1, 1)` (1 warp per head, 0 SMEM).
///
/// Params at `c[0x0][0x380]` (56 bytes):
/// - `+0x00`: `p_q: u64` (`[n_heads, 256]`)
/// - `+0x08`: `p_k_cache: u64` (`[seq_len, n_kv_heads, 256]`)
/// - `+0x10`: `p_v_cache: u64` (`[seq_len, n_kv_heads, 256]`)
/// - `+0x18`: `p_q_full: u64` (`[n_heads, 512]`, gate at `+256`)
/// - `+0x20`: `p_o: u64` (`[n_heads, 256]`)
/// - `+0x28`: `seq_len: u32`, `+0x2c`: `n_kv_heads: u32`, `+0x30`: `gqa_ratio: u32`, `+0x34`: `scale: f32`.
pub fn emit_attention_decode_d256_gated_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_q, R4:5=p_k, R6:7=p_v, R8:9=p_q_full, R10:11=p_o, R12=seq_len, R13=n_kv, R14=gqa, R15=scale
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc(13, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1));
    a.ldc(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(15, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1));
    a.s2r(16, SReg::LaneId, Ctrl::stall(1).wr(2)); // lane (0..31)
    a.s2r(17, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // h (0..n_heads-1)

    // kv_h = h / gqa_ratio (R18)
    a.mov_imm(18, 0, Ctrl::stall(1).wait_bar(1).wait_bar(2));
    a.mov_reg(19, 17, Ctrl::alu_stall());
    let l_div = a.new_label();
    let l_div_done = a.new_label();
    a.bind_label(l_div);
    a.isetp(CmpOp::Lt, false, 0, 19, 14, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_div_done, Ctrl::stall(5));
    a.lop3_imm(38, 14, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(38, 38, 1, Ctrl::alu_stall());
    a.iadd(19, 19, 38, Ctrl::stall(1));
    a.iadd_imm(18, 18, 1, Ctrl::alu_stall());
    a.bra(l_div, Ctrl::stall(5));
    a.bind_label(l_div_done);

    // Each lane owns 8 elements: `lane*4 .. +3` (lo) and `128 + lane*4 .. +3` (hi) -> 512B apart!
    // Q / O byte offset: h * 1024 + lane * 16 (R38:39)
    a.shf_l_imm(38, 17, 10, Ctrl::alu_stall()); // h * 1024
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 38, Ctrl::stall(1));
    a.iadd64(10, 10, 38, Ctrl::addr_stall()); // &O[h, lane*4]
    a.ldg(MemWidth::B128, 20, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // Q[0..4]
    a.ldg(MemWidth::B128, 24, 2, desc_ur, 512, Ctrl::stall(1).wr(3)); // Q[4..8] (+128 f32s)

    // Gate pointer: p_q_full + h * 2048 + 1024 + lane * 16 (R8:9)
    a.shf_l_imm(38, 17, 11, Ctrl::alu_stall()); // h * 2048
    a.iadd_imm(38, 38, 1024, Ctrl::alu_stall()); // + 256 f32s
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.iadd64(8, 8, 38, Ctrl::addr_stall());

    // Initial K/V pointers at t=0: kv_h * 1024 + lane * 16
    a.shf_l_imm(38, 18, 10, Ctrl::alu_stall());
    a.imad_imm(38, 16, 16, 38, Ctrl::alu_stall());
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());

    // Per-token K/V byte stride = n_kv_heads * 1024 (R38:39)
    a.shf_l_imm(38, 13, 10, Ctrl::alu_stall());
    a.mov_imm(39, 0, Ctrl::stall(1));

    // Online softmax state: acc[0..8] = R28..35, m = R36, l = R37, t = R19
    for r in 28..36u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }
    a.mov_imm(36, (-1.0e30f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(37, 0, Ctrl::stall(1));
    a.mov_imm(19, 0, Ctrl::alu_stall().wait_bar(3));

    // Scale Q by `scale * LOG2_E`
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

    // Load K[0..8] -> R40..47 and V[0..8] -> R48..55
    a.ldg(MemWidth::B128, 40, 4, desc_ur, 0, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 44, 4, desc_ur, 512, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B128, 48, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 52, 6, desc_ur, 512, Ctrl::stall(2).wr(4));
    a.iadd_imm(19, 19, 1, Ctrl::stall(1));

    // dot = sum(Q[0..8] * K[0..8]) -> warp sum -> s (R56)
    a.fmul(56, 20, 40, Ctrl::alu_stall().wait_bar(3));
    for i in 1..8u8 {
        a.ffma(56, 20 + i, 40 + i, 56, Ctrl::alu_stall());
    }
    emit_warp_sum_f32(&mut a, 56, 57);

    // Online softmax update
    a.fmnmx(57, 36, 56, true, Ctrl::alu_stall()); // m_new
    a.fadd(58, 57, 36, true, Ctrl::stall(1)); // m - m_new
    a.fadd(59, 57, 56, true, Ctrl::alu_stall()); // s - m_new
    a.mufu(MufuOp::Ex2, 58, 58, Ctrl::stall(1).wr(3)); // alpha
    a.mufu(MufuOp::Ex2, 59, 59, Ctrl::stall(4).wr(3)); // p
    a.mov_reg(36, 57, Ctrl::stall(1)); // m = m_new
    a.ffma(37, 37, 58, 59, Ctrl::alu_stall().wait_bar(3)); // l = l*alpha + p

    // acc[0..8] = acc[0..8] * alpha + p * V[0..8]
    for i in 0..8u8 {
        a.fmul(28 + i, 28 + i, 58, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall().wait_bar(4));
    for i in 0..8u8 {
        a.ffma(28 + i, 59, 48 + i, 28 + i, Ctrl::stall(1));
    }
    a.nop(Ctrl::alu_stall());
    // Advance K/V pointers AFTER all loads completed (WAR-free!)
    a.iadd64(4, 4, 38, Ctrl::stall(1));
    a.iadd64(6, 6, 38, Ctrl::addr_stall());
    a.bra(l_tok, Ctrl::stall(5));

    a.bind_label(l_tok_done);
    // Load gate[0..8] -> R40..47 while normalizing by 1/l!
    a.ldg(MemWidth::B128, 40, 8, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B128, 44, 8, desc_ur, 512, Ctrl::stall(1).wr(4));
    a.mufu(MufuOp::Rcp, 37, 37, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3).wait_bar(4));

    // O[i] = (acc[i] * inv_l) * sigmoid(gate[i])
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

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "attention_decode_d256_gated_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// GPU Argmax Stage 1: reduces `p_logits[0..n]` across `256` CTAs into `256` `(val, idx)` pairs.
///
/// Launch with `grid = (256, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`.
/// Params at `c[0x0][0x380]` (28 bytes): `[p_logits: u64, p_pval: u64, p_pidx: u64, n: u32]`.
pub fn emit_argmax_f32_stage1_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_logits, R4:5=p_pval, R6:7=p_pidx, R8=n
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    // i = cta_x * 256 + tid (R11), best_v = -1e38 (R12), best_i = 0 (R13)
    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(12, (-1.0e38f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(13, 0, Ctrl::alu_stall().wait_bar(1));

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

    // Warp argmax -> 8 warp winners stored in SMEM[0..32] (vals) and SMEM[32..64] (idxs)
    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall()); // warp
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall()); // warp * 4
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(5));

    // Thread 0 reduces the 8 warp winners and writes partial_val[cta_x], partial_idx[cta_x]
    let l_exit = a.new_label();
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.mov_imm(22, 0, Ctrl::alu_stall());
    a.lds(MemWidth::B128, 24, 22, 0, Ctrl::stall(1).wr(3)); // vals 0..3
    a.lds(MemWidth::B128, 28, 22, 16, Ctrl::stall(1).wr(3)); // vals 4..7
    a.lds(MemWidth::B128, 32, 22, 32, Ctrl::stall(1).wr(4)); // idxs 0..3
    a.lds(MemWidth::B128, 36, 22, 48, Ctrl::stall(2).wr(4)); // idxs 4..7
    a.mov_reg(12, 24, Ctrl::stall(1).wait_bar(3));
    a.mov_reg(13, 32, Ctrl::alu_stall().wait_bar(4));
    for w in 1..8u8 {
        a.fsetp(CmpOp::Gt, 0, 24 + w, 12, Ctrl::pred_stall());
        a.mov_reg_p(Pred::P(0), 12, 24 + w, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(0), 13, 32 + w, Ctrl::alu_stall());
    }
    a.shf_l_imm(14, 10, 2, Ctrl::alu_stall()); // cta_x * 4
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 14, Ctrl::stall(1));
    a.iadd64(6, 6, 14, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 4, 12, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 6, 13, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "argmax_f32_stage1_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// GPU Argmax Stage 2: reduces `256` `(val, idx)` partial winners into a single `u32` token ID.
///
/// Launch with `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`.
/// Params at `c[0x0][0x380]` (24 bytes): `[p_pval: u64, p_pidx: u64, p_out_id: u64]`.
pub fn emit_argmax_f32_stage2_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_pval
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_pidx
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_out_id
    a.s2r(9, SReg::TidX, Ctrl::stall(2).wr(2));

    a.shf_l_imm(14, 9, 2, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    a.iadd64(4, 4, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 12, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // val
    a.ldg(MemWidth::B32, 13, 4, desc_ur, 0, Ctrl::stall(2).wr(3)); // idx
    a.nop(Ctrl::stall(1).wait_bar(3));

    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(5));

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
        name: "argmax_f32_stage2_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// Parameterized fused Blackwell `sm_120a` Gated DeltaNet single-token recurrence (`S = 128`, ANY `H_k_local`, `H_v_local`).
///
/// Exact 68-byte parameter ABI parity with Volta `emit_deltanet_step_d128_f32_sm70`:
/// - `+0x00`: `p_qkv_conv: u64` (`[Q: H_k_local*128, K: H_k_local*128, V: H_v_local*128]` f32)
/// - `+0x08`: `p_alpha: u64`, `+0x10`: `p_beta: u64`, `+0x18`: `p_dt_bias: u64`, `+0x20`: `p_ssm_a: u64`
/// - `+0x28`: `p_state: u64`, `+0x30`: `p_out: u64`
/// - `+0x38`: `eps: f32` (uses exact `llama.cpp` `build_gdn_l2_norm`: `rsqrt(sum(x^2) + eps)`)
/// - `+0x3c`: `h_k_local: u32`, `+0x40`: `h_v_local: u32`.
///
/// Launch with `grid = ((H_v_local * 128 + 7) / 8, 1, 1)`, `block = (256, 1, 1)`.
pub fn emit_deltanet_step_d128_param_f32_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3=p_qkv, R4:5=p_alpha, R6:7=p_beta, R8:9=p_dt_bias, R10:11=p_ssm_a,
    // R12:13=p_state, R14:15=p_out, R16=eps, R56=h_k_local, R57=h_v_local
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(8, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.ldc64(12, SM120_CBUF0_PARAM_BASE + 40, Ctrl::stall(1).wr(1));
    a.ldc64(14, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1));
    a.ldc(16, SM120_CBUF0_PARAM_BASE + 56, Ctrl::stall(1).wr(1));
    a.ldc(56, SM120_CBUF0_PARAM_BASE + 60, Ctrl::stall(1).wr(1)); // h_k_local
    a.ldc(57, SM120_CBUF0_PARAM_BASE + 64, Ctrl::stall(1).wr(1)); // h_v_local
    a.s2r(17, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(18, SReg::CtaIdX, Ctrl::stall(2).wr(2));

    let l_exit = a.new_label();
    // warp=R19, lane=R20, row=cta_x*8+warp (R21); exit if row >= h_v_local * 128
    a.shf_r_u32_imm(19, 17, 5, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(20, 17, 31, RZ, 0xC0, Ctrl::stall(1));
    a.imad_imm(21, 18, 8, 19, Ctrl::alu_stall());
    a.shf_l_imm(57, 57, 7, Ctrl::alu_stall().wait_bar(1)); // h_v_local * 128
    a.isetp(CmpOp::Ge, false, 0, 21, 57, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // h = row >> 7 (R22), kh = h % h_k_local (R24) via subtraction loop
    a.shf_r_u32_imm(22, 21, 7, Ctrl::stall(1));
    a.mov_reg(24, 22, Ctrl::alu_stall());
    a.lop3_imm(58, 56, 0xFFFF_FFFF, RZ, 0x3C, Ctrl::alu_stall());
    a.iadd_imm(58, 58, 1, Ctrl::alu_stall()); // -h_k_local
    let l_mod = a.new_label();
    let l_mod_done = a.new_label();
    a.bind_label(l_mod);
    a.isetp(CmpOp::Lt, false, 0, 24, 56, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_mod_done, Ctrl::stall(5));
    a.iadd(24, 24, 58, Ctrl::alu_stall());
    a.bra(l_mod, Ctrl::stall(5));
    a.bind_label(l_mod_done);

    // &Q[kh, lane*4] = p_qkv + kh * 512 + lane * 16 (R36:37)
    // &K[kh, lane*4] = &Q + h_k_local * 512 (R26:27)
    a.shf_l_imm(26, 24, 9, Ctrl::alu_stall());
    a.imad_imm(26, 20, 16, 26, Ctrl::alu_stall());
    a.mov_imm(27, 0, Ctrl::alu_stall());
    a.iadd64(36, 2, 26, Ctrl::addr_stall());
    a.shf_l_imm(58, 56, 9, Ctrl::alu_stall()); // h_k_local * 512 bytes
    a.mov_imm(59, 0, Ctrl::alu_stall());
    a.iadd64(26, 36, 58, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 28, 36, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B128, 32, 26, desc_ur, 0, Ctrl::stall(1).wr(3));

    // &V[h, j] = p_qkv + (h_k_local * 256 + row) * 4 (R54:55)
    a.shf_l_imm(58, 56, 8, Ctrl::alu_stall()); // h_k_local * 256
    a.iadd(58, 58, 21, Ctrl::alu_stall());
    a.shf_l_imm(58, 58, 2, Ctrl::alu_stall());
    a.mov_imm(59, 0, Ctrl::alu_stall());
    a.iadd64(54, 2, 58, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 38, 54, desc_ur, 0, Ctrl::stall(1).wr(4)); // v_j

    // Load alpha[h], beta[h], dt_bias[h], ssm_a[h]
    a.shf_l_imm(58, 22, 2, Ctrl::alu_stall()); // h * 4
    a.mov_imm(59, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 58, Ctrl::stall(1));
    a.iadd64(6, 6, 58, Ctrl::stall(1));
    a.iadd64(8, 8, 58, Ctrl::stall(1));
    a.iadd64(10, 10, 58, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 39, 4, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 40, 6, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 41, 8, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 42, 10, desc_ur, 0, Ctrl::stall(1).wr(4));

    // &M[h, j, lane*4] = p_state + row * 512 + lane * 16 (R12:13)
    a.shf_l_imm(58, 21, 9, Ctrl::alu_stall());
    a.imad_imm(58, 20, 16, 58, Ctrl::alu_stall());
    a.mov_imm(59, 0, Ctrl::alu_stall());
    a.iadd64(12, 12, 58, Ctrl::addr_stall());
    a.ldg(MemWidth::B128, 44, 12, desc_ur, 0, Ctrl::stall(2).wr(2));

    // L2-norm Q: rsqrt(sum(q^2) + eps) * (1 / sqrt(128))
    a.fmul(48, 28, 28, Ctrl::alu_stall().wait_bar(3));
    a.ffma(48, 29, 29, 48, Ctrl::alu_stall());
    a.ffma(48, 30, 30, 48, Ctrl::alu_stall());
    a.ffma(48, 31, 31, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fadd(48, 48, 16, false, Ctrl::alu_stall()); // sum(q^2) + eps
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.fmul_imm(48, 48, 1.0f32 / 128.0f32.sqrt(), Ctrl::alu_stall().wait_bar(3));
    for r in 28..32u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    // L2-norm K: rsqrt(sum(k^2) + eps)
    a.fmul(48, 32, 32, Ctrl::alu_stall());
    a.ffma(48, 33, 33, 48, Ctrl::alu_stall());
    a.ffma(48, 34, 34, 48, Ctrl::alu_stall());
    a.ffma(48, 35, 35, 48, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 48, 49);
    a.fadd(48, 48, 16, false, Ctrl::alu_stall()); // sum(k^2) + eps
    a.mufu(MufuOp::Rsq, 48, 48, Ctrl::stall(4).wr(3));
    a.nop(Ctrl::stall(1).wait_bar(3));
    for r in 32..36u8 {
        a.fmul(r, r, 48, Ctrl::stall(1));
    }

    // beta_sig = sigmoid(beta[h])
    a.fmul_imm(49, 40, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Ex2, 49, 49, Ctrl::stall(4).wr(3));
    a.fadd_imm(49, 49, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 40, 49, Ctrl::stall(4).wr(3));

    // decay = exp2(softplus(alpha_h + dt_h) * a_h * LOG2_E)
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

    // 1. Decay state M[0..4] *= decay
    a.fmul(44, 44, 49, Ctrl::stall(1).wait_bar(4).wait_bar(2));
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

    // 4. M[0..4] += k[0..4] * d and store updated state
    a.ffma(44, 32, 50, 44, Ctrl::stall(1));
    a.ffma(45, 33, 50, 45, Ctrl::stall(1));
    a.ffma(46, 34, 50, 46, Ctrl::stall(1));
    a.ffma(47, 35, 50, 47, Ctrl::alu_stall());
    a.stg(MemWidth::B128, 12, 44, desc_ur, 0, Ctrl::stall(2));

    // 5. o = warp_sum(M * q)
    a.fmul(50, 44, 28, Ctrl::alu_stall());
    a.ffma(50, 45, 29, 50, Ctrl::alu_stall());
    a.ffma(50, 46, 30, 50, Ctrl::alu_stall());
    a.ffma(50, 47, 31, 50, Ctrl::alu_stall());
    emit_warp_sum_f32(&mut a, 50, 51);

    // Lane 0 stores out[row]
    a.isetp_imm(CmpOp::Ne, false, 0, 20, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));
    a.shf_l_imm(58, 21, 2, Ctrl::alu_stall());
    a.mov_imm(59, 0, Ctrl::alu_stall());
    a.iadd64(14, 14, 58, Ctrl::addr_stall());
    a.stg(MemWidth::B32, 14, 50, desc_ur, 0, Ctrl::stall(5));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "deltanet_step_d128_param_f32_sm120".into(),
        code: a.finish(),
        regs: 64,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// GPU Argmax Stage 2 (vocab-parallel variant): writes `[best_idx: u32, best_val: f32]` (`8 B`) at `p_out_id_val`.
///
/// Launch with `grid = (1, 1, 1)`, `block = (256, 1, 1)`, `smem = 256 B`.
/// Params at `c[0x0][0x380]` (24 bytes): `[p_pval: u64, p_pidx: u64, p_out_id_val: u64]`.
pub fn emit_argmax_f32_stage2_val_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(6, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(9, SReg::TidX, Ctrl::stall(2).wr(2));

    a.shf_l_imm(14, 9, 2, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(15, 0, Ctrl::alu_stall());
    a.iadd64(2, 2, 14, Ctrl::stall(1).wait_bar(1));
    a.iadd64(4, 4, 14, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 12, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3)); // val
    a.ldg(MemWidth::B32, 13, 4, desc_ur, 0, Ctrl::stall(2).wr(3)); // idx
    a.nop(Ctrl::stall(1).wait_bar(3));

    emit_warp_argmax_f32(&mut a, 12, 13, 18, 19);
    a.lop3_imm(20, 9, 31, RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32_imm(21, 9, 5, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 2, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Eq, false, 0, 20, 0, Ctrl::pred_stall());
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 12, 0, Ctrl::stall(1));
    a.sts_p(Pred::P(0), MemWidth::B32, 21, 13, 32, Ctrl::stall(2));
    a.bar_sync(Ctrl::stall(5));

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
    a.stg(MemWidth::B32, 6, 13, desc_ur, 0, Ctrl::stall(2)); // +0: best_idx
    a.stg(MemWidth::B32, 6, 12, desc_ur, 4, Ctrl::stall(5)); // +4: best_val

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "argmax_f32_stage2_val_sm120".into(),
        code: a.finish(),
        regs: 44,
        barriers: 1,
        smem_bytes: 256,
        block_x: 256,
    }
}

/// List every Blackwell `sm_120a` Qwen3.5 hybrid DeltaNet/GQA kernel for static auditing.
pub fn all_sm120_qwen35_kernels() -> Vec<GeneratedKernelSm120> {
    let mut ks = vec![
        emit_gemv_q4g32_bf16_f32_sm120(),
        emit_gemv_q5g32_bf16_f32_sm120(),
        emit_gemv_q6g16_bf16_f32_sm120(),
        emit_gemv_q8g32_f32_sm120(),
        emit_conv1d_silu_k4_f32_sm120(),
        emit_deltanet_step_d128_f32_sm120(),
        emit_deltanet_step_d128_param_f32_sm120(),
        emit_rmsnorm_gated_d128_f32_sm120(),
        emit_qwen35_head_norm_rope_d256_sm120(),
        emit_attention_decode_d256_gated_f32_sm120(),
        emit_argmax_f32_stage1_sm120(),
        emit_argmax_f32_stage2_sm120(),
        emit_argmax_f32_stage2_val_sm120(),
    ];
    ks.extend(crate::qwen35_batched_sm120::all_sm120_qwen35_batched_kernels());
    ks.extend(crate::native_models_sm120::all_sm120_native_model_kernels());
    ks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm120::audit_kernel_sm120;

    #[test]
    fn test_all_sm120_qwen35_kernels_pass_static_audit() {
        for k in all_sm120_qwen35_kernels() {
            let rep = audit_kernel_sm120(&k);
            assert!(
                rep.ok(),
                "sm_120a Qwen3.5 audit FAILED for {}: {:?}",
                k.name,
                rep.violations
            );
        }
    }
}
