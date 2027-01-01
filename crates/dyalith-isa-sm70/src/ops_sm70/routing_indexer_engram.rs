use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};
use super::{emit_add_u64_imm, emit_add_u64_reg};

/// Fused DeepSeek-V4.1-Flash MoE Router (`sqrtsoftplus` + selection bias + top-K + renorm * `route_scale`).
///
/// Exact match to `DeepSeek-V4.1-Flash/inference/model.py:Gate.forward` (supports any `E <= 512`, `top_k <= 8`).
/// Runs in 1 single warp (`block = 32`, `grid = (M, 1, 1)`, `smem = 4224 B`, ZERO barriers, ZERO host sync!).
///
/// Param buffer (`c[0][0x160..0x190]`, 48 bytes):
///   `0x160`: logits_ptr (`[M, E]` FP32)
///   `0x168`: bias_ptr (`[E]` FP32)
///   `0x170`: out_eids (`[M, top_k]` u32)
///   `0x178`: out_rw (`[M, top_k]` f32)
///   `0x180`: E (`u32`, <= 512, e.g. 384 or 128)
///   `0x184`: top_k (`u32`, <= 8, e.g. 6 or 3)
///   `0x188`: inv_gate_temp (`f32`, e.g. 1.0)
///   `0x18C`: route_scale (`f32`, e.g. 1.5)
pub fn emit_moe_gate_topk_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PG_LOGITS: u16 = 0x160;
    const PG_BIAS: u16 = 0x168;
    const PG_EIDS: u16 = 0x170;
    const PG_RW: u16 = 0x178;
    const PG_E: u16 = 0x180;
    const PG_TOPK: u16 = 0x184;
    const PG_INV_T: u16 = 0x188;
    const PG_RSCALE: u16 = 0x18C;

    const R_LANE: u8 = 0;
    const R_M: u8 = 1;
    const R_E: u8 = 2;
    const R_TOPK: u8 = 3;
    const R_IDX: u8 = 4;
    const R_K: u8 = 5;
    const R_VAL: u8 = 6;
    const R_BIAS: u8 = 7;
    const R_BEST_V: u8 = 8;
    const R_BEST_I: u8 = 9;
    const R_OTHER_V: u8 = 10;
    const R_OTHER_I: u8 = 11;
    const R_WSUM: u8 = 12;
    const R_LOG2E: u8 = 13;
    const R_LN2: u8 = 14;
    const R_ONE: u8 = 15;
    const R_TWENTY: u8 = 16;
    const R_PLOG: u8 = 18; // 18..19
    const R_PBIAS: u8 = 20; // 20..21
    const R_POUT: u8 = 22; // 22..23
    const R_T0: u8 = 24;
    const R_T1: u8 = 25;
    const R_T2: u8 = 26;
    const R_T3: u8 = 27;

    // SMEM layout (`4224 B`):
    //   0x0000..0x0800 (2048 B): raw_score[0..512] (unbiased sqrtsoftplus)
    //   0x0800..0x1000 (2048 B): sel_score[0..512] (score + bias, masked to -inf as picked)
    //   0x1000..0x1040 (  64 B): picked_w[0..16]
    const SMEM_SEL: i32 = 2048;
    const SMEM_W: i32 = 4096;

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_M, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_E, Src::Cbuf(0, PG_E), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, PG_TOPK), Ctrl::stall(1));
    a.mov(R_LOG2E, Src::Imm(0x3FB8_AA3Bu32), Ctrl::stall(1)); // log2(e)
    a.mov(R_LN2, Src::Imm(0x3F31_7218u32), Ctrl::stall(1)); // ln(2)
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1)); // 1.0
    a.mov(R_TWENTY, Src::Imm(20.0f32.to_bits()), Ctrl::stall(1));
    a.mov(R_WSUM, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // Pass 1: Compute score = sqrt(softplus(logits[m, idx] * inv_temp)) & sel = score + bias[idx]
    a.mov(R_IDX, Src::Reg(R_LANE), Ctrl::stall(6));
    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_E), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.imad(R_T0, R_M, Src::Reg(R_E), Src::Reg(R_IDX), false, Ctrl::stall(6));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PLOG, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PG_LOGITS), false, Ctrl::stall(1));
        a.imad_wide(R_PBIAS, R_IDX, Src::Reg(R_T1), Src::Cbuf(0, PG_BIAS), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_VAL, R_PLOG, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B32, R_BIAS, R_PBIAS, 0, Ctrl::stall(5).with_wr(1));

        // z = logits * inv_gate_temp
        a.fmul(R_VAL, R_VAL, Src::Cbuf(0, PG_INV_T), Ctrl::stall(6).with_wait(1 << 0));
        // softplus(z): if z > 20 -> z, else ln(2) * lg2(1 + exp2(z * log2(e)))
        a.fsetp(1, FloatCmp::OrdGt, R_VAL, Src::Reg(R_TWENTY), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.fmul(R_T0, R_VAL, Src::Reg(R_LOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(2));
        a.fadd(R_T0, R_T0, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_lg2(R_T0, R_T0, Ctrl::stall(5).with_wr(2));
        a.fmul(R_T0, R_T0, Src::Reg(R_LN2), Ctrl::stall(6).with_wait(1 << 2));
        a.fsel(R_T0, R_VAL, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(6));
        a.mufu_sqrt(R_VAL, R_T0, Ctrl::stall(5).with_wr(2)); // score = sqrt(softplus(z))

        a.fadd(R_T0, R_VAL, Src::Reg(R_BIAS), Ctrl::stall(6).with_wait(0b110)); // sel = score + bias
        a.shf_l(R_T1, R_IDX, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T1, R_VAL, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T1, R_T0, SMEM_SEL, Ctrl::stall(5).with_rd(4));
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
    });
    a.iadd3(R_IDX, R_IDX, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    // Uniform loop exit: loop while lane 0's idx < E
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(2, IntCmp::Lt, false, R_T0, Src::Reg(R_E), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(2), lbl_p1, Ctrl::stall(5));

    // Pass 2: Extract top_k experts via warp-wide deterministic argmax (tie-break smaller index!)
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_tk = a.label();
    a.bind(lbl_tk);

    a.mov(R_BEST_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1)); // -inf
    a.mov(R_BEST_I, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_IDX, Src::Reg(R_LANE), Ctrl::stall(6));

    let lbl_scan = a.label();
    a.bind(lbl_scan);
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_E), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.shf_l(R_T0, R_IDX, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_VAL, R_T0, SMEM_SEL, Ctrl::stall(5).with_wr(0));
        a.fsetp(1, FloatCmp::OrdGt, R_VAL, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
        a.fsel(R_BEST_V, R_VAL, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_BEST_I, R_IDX, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(6));
    });
    a.iadd3(R_IDX, R_IDX, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shfl_idx(R_T0, R_IDX, 0, Ctrl::stall(5).with_wr(0));
    a.isetp(2, IntCmp::Lt, false, R_T0, Src::Reg(R_E), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.bra(Pred::p(2), lbl_scan, Ctrl::stall(5));

    // Warp-wide argmax across 32 lanes (all 32 lanes stay converged!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_OTHER_V, R_BEST_V, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_OTHER_I, R_BEST_I, delta, Ctrl::stall(5).with_wr(1));
        // take_other = (other_v > best_v) || ((other_v == best_v) && (other_i < best_i))
        a.fsetp(1, FloatCmp::OrdGt, R_OTHER_V, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(0b11));
        a.fsetp(2, FloatCmp::OrdEq, R_OTHER_V, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.isetp(2, IntCmp::Lt, false, R_OTHER_I, Src::Reg(R_BEST_I), Pred::p(2), PredOp::And, Ctrl::stall(13));
        // Combine P1 | P2: update on P1, then update on P2 (both give exact same winner!)
        a.fsel(R_BEST_V, R_OTHER_V, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_BEST_I, R_OTHER_I, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_BEST_V, R_OTHER_V, Src::Reg(R_BEST_V), Pred::p(2), Ctrl::stall(1));
        a.sel(R_BEST_I, R_OTHER_I, Src::Reg(R_BEST_I), Pred::p(2), Ctrl::stall(6));
    }

    // Lane 0 masks winner in SMEM, stores eid, fetches unbiased weight into SMEM_W[k], accumulates w_sum!
    a.isetp(3, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.shf_l(R_T0, R_BEST_I, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lds(MemSize::B32, R_VAL, R_T0, 0, Ctrl::stall(1).with_wr(0)); // unbiased score[best_i]
        a.mov(R_T1, Src::Imm(0xFF80_0000u32), Ctrl::stall(6));
        a.sts(MemSize::B32, R_T0, R_T1, SMEM_SEL, Ctrl::stall(1).with_rd(4)); // mask winner to -inf

        a.shf_l(R_T2, R_K, Src::Imm(2), RZ, Ctrl::stall(6));
        a.sts(MemSize::B32, R_T2, R_VAL, SMEM_W, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
        a.fadd(R_WSUM, R_WSUM, Src::Reg(R_VAL), Ctrl::stall(6));

        // Store out_eids[m * top_k + k] = best_i
        a.imad(R_T3, R_M, Src::Reg(R_TOPK), Src::Reg(R_K), false, Ctrl::stall(6));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_POUT, R_T3, Src::Reg(R_T1), Src::Cbuf(0, PG_EIDS), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_POUT, R_BEST_I, 0, Ctrl::stall(5).with_rd(3));
        a.nop(Ctrl::stall(1).with_wait((1 << 3) | (1 << 4)));
    });

    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_K, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), lbl_tk, Ctrl::stall(5));

    // Pass 3: Normalize weights w[k] = (w[k] / (w_sum + 1e-20)) * route_scale (or * route_scale if top_k == 1)
    a.isetp(3, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(3), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(1.0e-20f32.to_bits()), Ctrl::stall(6));
    a.fadd(R_T0, R_WSUM, Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_rcp(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Gt, false, R_TOPK, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.fsel(R_T0, R_T0, Src::Reg(R_ONE), Pred::p(1), Ctrl::stall(6));
    a.fmul(R_T0, R_T0, Src::Cbuf(0, PG_RSCALE), Ctrl::stall(6)); // final multiplier

    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_norm = a.label();
    a.bind(lbl_norm);
    a.shf_l(R_T1, R_K, Src::Imm(2), RZ, Ctrl::stall(6));
    a.lds(MemSize::B32, R_VAL, R_T1, SMEM_W, Ctrl::stall(5).with_wr(0));
    a.fmul(R_VAL, R_VAL, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    a.imad(R_T2, R_M, Src::Reg(R_TOPK), Src::Reg(R_K), false, Ctrl::stall(6));
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_POUT, R_T2, Src::Reg(R_T3), Src::Cbuf(0, PG_RW), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_POUT, R_VAL, 0, Ctrl::stall(5).with_rd(3));
    a.nop(Ctrl::stall(1).with_wait(1 << 3));
    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_K, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), lbl_norm, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_moe_gate_topk_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 4224,
        block_x: 32,
    }
}

/// DeepSeek-V4.1-Flash Indexer Scoring (`index_head_dim = 128`, `H_local` heads = 8 at TP=4 or 32 at TP=1):
/// `scores[m, t] = sum_{h=0..H_loc-1} max(0.0, dot(Q[m, h, 0..128], K[t, 0..128])) * W[m, h]`.
///
/// - `block = 256` (`8` warps = `8` compressed positions `t`/CTA; 32 lanes × 4 FP16 dims = 128 exact!)
/// - `grid = ((compress_len + 7) / 8, M, 1)`, `smem = 0`, `regs = 32`.
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: Q_ptr (`[M, H_loc, 128]` FP16)
///   `0x168`: K_ptr (`[compress_len, 128]` FP16)
///   `0x170`: W_ptr (`[M, H_loc]` FP32, already pre-scaled by `softmax_scale * n_heads^-0.5`)
///   `0x178`: S_out (`[M, compress_len]` FP32)
///   `0x180`: H_loc (u32, e.g. 8 or 32)
///   `0x184`: compress_len (u32)
pub fn emit_indexer_score_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PI_Q: u16 = 0x160;
    const PI_K: u16 = 0x168;
    const PI_W: u16 = 0x170;
    const PI_S: u16 = 0x178;
    const PI_H: u16 = 0x180;
    const PI_LEN: u16 = 0x184;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_M: u8 = 2;
    const R_LANE: u8 = 3;
    const R_T_POS: u8 = 4; // compressed position t = bx*8 + wid
    const R_HLOC: u8 = 5;
    const R_H: u8 = 6;
    const R_ACC: u8 = 7;
    const R_K0: u8 = 8; // 8..9 (LDG.E.64 = 4 FP16 = 2 FP16x2!)
    const R_Q0: u8 = 10; // 10..11
    const R_PK: u8 = 12; // 12..13
    const R_PQ: u8 = 14; // 14..15
    const R_PW: u8 = 16; // 16..17
    const R_WVAL: u8 = 18;
    const R_DOT: u8 = 19;
    const R_T0: u8 = 20;
    const R_T1: u8 = 21;
    const R_T2: u8 = 22;
    const R_T3: u8 = 23;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_HLOC, Src::Cbuf(0, PI_H), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // wid 0..7
    a.lea(R_T_POS, R_BX, Src::Reg(R_T0), 3, None, Ctrl::stall(6)); // t = bx*8 + wid

    // Warp-uniform bounds check: t < compress_len
    a.isetp(0, IntCmp::Lt, false, R_T_POS, Src::Cbuf(0, PI_LEN), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Load K[t, lane*4..+4] ONCE (`LDG.E.64` = 8 bytes; 128 FP16 = 256 bytes/row)
    a.mov(R_T0, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_PK, R_T_POS, Src::Reg(R_T0), Src::Cbuf(0, PI_K), false, Ctrl::stall(6));
    a.shf_l(R_T1, R_LANE, Src::Imm(3), RZ, Ctrl::stall(6)); // lane * 8 bytes
    emit_add_u64_reg(&mut a, R_PK, R_PK, R_T1, 1);
    a.ldg_e_const(MemSize::B64, R_K0, R_PK, 0, Ctrl::stall(1).with_wr(0));

    // Base Q_ptr = Q + (m * H_loc) * 256 + lane * 8; W_ptr = W + (m * H_loc) * 4
    a.imad(R_T2, R_M, Src::Reg(R_HLOC), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad_wide(R_PQ, R_T2, Src::Reg(R_T0), Src::Cbuf(0, PI_Q), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PQ, R_PQ, R_T1, 1);
    a.mov(R_T3, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PW, R_T2, Src::Reg(R_T3), Src::Cbuf(0, PI_W), false, Ctrl::stall(6));

    a.nop(Ctrl::stall(1).with_wait(1 << 0)); // K[t] ready!

    a.mov(R_H, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_h = a.label();
    a.bind(lbl_h);

    a.ldg_e_const(MemSize::B64, R_Q0, R_PQ, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B32, R_WVAL, R_PW, 0, Ctrl::stall(5).with_wr(2));

    // 4-dim FP16x2 dot -> FP32
    a.hmul2(R_T0, R_Q0, R_K0, Ctrl::stall(1).with_wait(1 << 1));
    a.hmul2(R_T1, R_Q0 + 1, R_K0 + 1, Ctrl::stall(6));
    a.hadd2_f32_from_f16(R_T2, R_T0, false, Ctrl::stall(1));
    a.hadd2_f32_from_f16(R_T3, R_T0, true, Ctrl::stall(1));
    a.hadd2_f32_from_f16(R_DOT, R_T1, false, Ctrl::stall(1));
    a.hadd2_f32_from_f16(R_T0, R_T1, true, Ctrl::stall(8));
    a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(1));
    a.fadd(R_DOT, R_DOT, Src::Reg(R_T0), Ctrl::stall(6));
    a.fadd(R_DOT, R_DOT, Src::Reg(R_T2), Ctrl::stall(6));

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_DOT, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_DOT, R_DOT, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }
    // relu(dot) * W[m, h]
    a.fmnmx(R_DOT, R_DOT, Src::Reg(RZ), true, Ctrl::stall(6).with_wait(1 << 2));
    a.ffma(R_ACC, R_DOT, Src::Reg(R_WVAL), Src::Reg(R_ACC), Ctrl::stall(6));

    // Advance Q_ptr (+256 B) and W_ptr (+4 B) AFTER both LDGs completed!
    emit_add_u64_imm(&mut a, R_PQ, 256, 1);
    emit_add_u64_imm(&mut a, R_PW, 4, 1);
    a.iadd3(R_H, R_H, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_H, Src::Reg(R_HLOC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_h, Ctrl::stall(5));

    // Lane 0 stores S_out[m * compress_len + t]
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(2), |a| {
        a.imad(R_T0, R_M, Src::Cbuf(0, PI_LEN), Src::Reg(R_T_POS), false, Ctrl::stall(6));
        a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
        a.imad_wide(R_PK, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PI_S), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PK, R_ACC, 0, Ctrl::stall(5));
    });

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_indexer_score_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Compressor ratio-2 softmax pooling (`head_dim = 512`):
/// `out[d] = w0 * kv0[d] + (1 - w0) * kv1[d]` where `w0 = sigmoid(s0[d] - s1[d])` (exact 2-element softmax!).
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes): `kv0, kv1, s0, s1, out` (all `[512]` FP32).
/// Launch: `block = 256`, `grid = (2, n_pairs, 1)` (`n_pairs = 1` for single pair, or batched `n_pairs` contiguous pairs!).
pub fn emit_compress_pool2_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_IDX: u8 = 2;
    const R_KV0: u8 = 3;
    const R_KV1: u8 = 4;
    const R_S0: u8 = 5;
    const R_S1: u8 = 6;
    const R_BY: u8 = 7;
    const R_P0: u8 = 8; // 8..9
    const R_P1: u8 = 10; // 10..11
    const R_P2: u8 = 12; // 12..13
    const R_P3: u8 = 14; // 14..15
    const R_PO: u8 = 16; // 16..17
    const R_T0: u8 = 18;
    const R_T1: u8 = 19;
    const R_NLOG2E: u8 = 20;
    const R_ONE: u8 = 21;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(R_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    // Batched stride: inputs advance by `2 * 512 = 1024` floats/pair, output by `512` floats/pair (`by == 0` -> unchanged!).
    a.lea(R_T1, R_BY, Src::Reg(R_IDX), 10, None, Ctrl::stall(1));
    a.lea(R_IDX, R_BY, Src::Reg(R_IDX), 9, None, Ctrl::stall(1));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_P0, R_T1, Src::Reg(R_T0), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_P1, R_T1, Src::Reg(R_T0), Src::Cbuf(0, 0x168), false, Ctrl::stall(1));
    a.imad_wide(R_P2, R_T1, Src::Reg(R_T0), Src::Cbuf(0, 0x170), false, Ctrl::stall(1));
    a.imad_wide(R_P3, R_T1, Src::Reg(R_T0), Src::Cbuf(0, 0x178), false, Ctrl::stall(1));
    a.imad_wide(R_PO, R_IDX, Src::Reg(R_T0), Src::Cbuf(0, 0x180), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_KV0, R_P0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_KV1, R_P1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S0, R_P2, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_S1, R_P3, 0, Ctrl::stall(5).with_wr(0));

    // w0 = 1 / (1 + exp(-(s0 - s1))); out = kv1 + w0 * (kv0 - kv1)
    a.fsub(R_T0, R_S0, R_S1, Ctrl::stall(6).with_wait(1 << 0));
    a.fmul(R_T0, R_T0, Src::Reg(R_NLOG2E), Ctrl::stall(6));
    a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(1));
    a.fadd(R_T0, R_T0, Src::Reg(R_ONE), Ctrl::stall(6).with_wait(1 << 1));
    a.mufu_rcp(R_T0, R_T0, Ctrl::stall(5).with_wr(1)); // w0
    a.fsub(R_T1, R_KV0, R_KV1, Ctrl::stall(6));
    a.ffma(R_T1, R_T0, Src::Reg(R_T1), Src::Reg(R_KV1), Ctrl::stall(6).with_wait(1 << 1));
    a.stg_e(MemSize::B32, R_PO, R_T1, 0, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_compress_pool2_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// DeepSeek-V4.1-Flash Engram Gated Residual Update (`hc_mult = 4`, `D = 5120`, exact match to `model.py:Engram.forward`):
/// For each `(m, c)` (`c ∈ 0..3`):
///   `rstd = rsqrt(mean(h^2) + eps) * rsqrt(mean(key^2) + eps)`
///   `dot  = sum_d(h[d] * q_w[c, d] * k_w[c, d] * key[d]) * rstd * D^-0.5`
///   `gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`
///   `h[m, c, d] += gate * value[m, d]`
///
/// Param buffer (`c[0][0x160..0x19C]`, 60 bytes):
///   `0x160`: H_ptr (`[M, 4, D]` FP32, updated in-place!)
///   `0x168`: KV_ptr (`[M, 5, D]` FP32 — first `4*D` is key, last `D` is value!)
///   `0x170`: QW_ptr (`[4, D]` BF16)
///   `0x178`: KW_ptr (`[4, D]` BF16)
///   `0x180`: D (u32 = 5120)
///   `0x184`: inv_D (f32 = 1/5120)
///   `0x188`: inv_sqrt_D (f32 = 5120^-0.5)
///   `0x18C`: eps (f32 = 1e-20)
///   `0x190`: clamp_val (f32 = 1e-6)
/// Launch: `block = 256` (`8` warps), `grid = (4, M, 1)` (`bx = c ∈ 0..3`, `by = m`), `smem = 96 B`.
pub fn emit_engram_gate_add_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PE_H: u16 = 0x160;
    const PE_KV: u16 = 0x168;
    const PE_QW: u16 = 0x170;
    const PE_KW: u16 = 0x178;
    const PE_D: u16 = 0x180;
    const PE_INVD: u16 = 0x184;
    const PE_ISQRTD: u16 = 0x188;
    const PE_EPS: u16 = 0x18C;
    const PE_CLAMP: u16 = 0x190;

    const R_TID: u8 = 0;
    const R_C: u8 = 1; // bx = 0..3
    const R_M: u8 = 2; // by = m
    const R_LANE: u8 = 3;
    const R_WID: u8 = 4;
    const R_D: u8 = 5;
    const R_IDX: u8 = 6;
    const R_SH: u8 = 7;
    const R_SK: u8 = 8;
    const R_SDOT: u8 = 9;
    const R_GATE: u8 = 10;
    const R_PH: u8 = 12; // 12..13
    const R_PK: u8 = 14; // 14..15
    const R_PQW: u8 = 16; // 16..17
    const R_PKW: u8 = 18; // 18..19
    const R_PV: u8 = 20; // 20..21
    const R_HV: u8 = 22;
    const R_KV: u8 = 23;
    const R_QW: u8 = 24;
    const R_KW: u8 = 25;
    const R_T0: u8 = 26;
    const R_T1: u8 = 27;
    const R_T2: u8 = 28;
    const R_T3: u8 = 29;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_C, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_M, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_D, Src::Cbuf(0, PE_D), Ctrl::stall(1));
    a.mov(R_SH, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SK, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SDOT, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b111));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // Base pointers for (m, c):
    // H: (m*4 + c)*D + tid; KV_key: (m*5 + c)*D + tid; QW/KW: c*D + tid
    a.shf_l(R_T0, R_M, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Reg(R_C), Src::Reg(RZ), None, Ctrl::stall(6)); // m*4 + c
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PH, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PE_H), false, Ctrl::stall(1));

    a.imad(R_T0, R_M, Src::Imm(5), Src::Reg(R_C), false, Ctrl::stall(6)); // m*5 + c
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_PK, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PE_KV), false, Ctrl::stall(1));

    a.imad(R_T0, R_C, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T2, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_PQW, R_T0, Src::Reg(R_T2), Src::Cbuf(0, PE_QW), false, Ctrl::stall(1));
    a.imad_wide(R_PKW, R_T0, Src::Reg(R_T2), Src::Cbuf(0, PE_KW), false, Ctrl::stall(6));

    // Pass 1: accumulate sum(h^2), sum(k^2), sum(h * qw * kw * k)
    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_p1 = a.label();
    a.bind(lbl_p1);
    a.ldg_e(MemSize::B32, R_HV, R_PH, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_KV, R_PK, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B16, R_QW, R_PQW, 0, Ctrl::stall(1).with_wr(1));
    a.ldg_e_const(MemSize::B16, R_KW, R_PKW, 0, Ctrl::stall(5).with_wr(1));

    a.ffma(R_SH, R_HV, Src::Reg(R_HV), Src::Reg(R_SH), Ctrl::stall(1).with_wait(1 << 0));
    a.ffma(R_SK, R_KV, Src::Reg(R_KV), Src::Reg(R_SK), Ctrl::stall(1));
    a.shf_l(R_QW, R_QW, Src::Imm(16), RZ, Ctrl::stall(1).with_wait(1 << 1));
    a.shf_l(R_KW, R_KW, Src::Imm(16), RZ, Ctrl::stall(6));
    a.fmul(R_T0, R_HV, Src::Reg(R_KV), Ctrl::stall(1));
    a.fmul(R_T1, R_QW, Src::Reg(R_KW), Ctrl::stall(6));
    a.ffma(R_SDOT, R_T0, Src::Reg(R_T1), Src::Reg(R_SDOT), Ctrl::stall(6));

    emit_add_u64_imm(&mut a, R_PH, 1024, 1);
    emit_add_u64_imm(&mut a, R_PK, 1024, 1);
    emit_add_u64_imm(&mut a, R_PQW, 512, 1);
    emit_add_u64_imm(&mut a, R_PKW, 512, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p1, Ctrl::stall(5));

    // Warp reduce R_SH, R_SK, R_SDOT -> SMEM [0..32], [32..64], [64..96]
    for reg in [R_SH, R_SK, R_SDOT] {
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, reg, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(reg, reg, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.sts(MemSize::B32, R_T0, R_SH, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_SK, 32, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_SDOT, 64, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // All threads sum the 8 warp partials from SMEM
    for &(dst, base) in &[(R_SH, 0i32), (R_SK, 32), (R_SDOT, 64)] {
        a.lds(MemSize::B32, dst, RZ, base, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T0, RZ, base + 4, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T1, RZ, base + 8, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T2, RZ, base + 12, Ctrl::stall(5).with_wr(0));
        a.fadd(dst, dst, Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_T1, R_T1, Src::Reg(R_T2), Ctrl::stall(6));
        a.fadd(dst, dst, Src::Reg(R_T1), Ctrl::stall(1));
        a.lds(MemSize::B32, R_T0, RZ, base + 16, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T1, RZ, base + 20, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T2, RZ, base + 24, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_T3, RZ, base + 28, Ctrl::stall(5).with_wr(0));
        a.fadd(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 0));
        a.fadd(R_T2, R_T2, Src::Reg(R_T3), Ctrl::stall(6));
        a.fadd(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
        a.fadd(dst, dst, Src::Reg(R_T0), Ctrl::stall(6));
    }

    // dot = sdot * rsqrt(sh*invD + eps) * rsqrt(sk*invD + eps) * inv_sqrt_D
    a.mov(R_T0, Src::Cbuf(0, PE_EPS), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, PE_EPS), Ctrl::stall(6));
    a.ffma(R_T0, R_SH, Src::Cbuf(0, PE_INVD), Src::Reg(R_T0), Ctrl::stall(1));
    a.ffma(R_T1, R_SK, Src::Cbuf(0, PE_INVD), Src::Reg(R_T1), Ctrl::stall(6));
    a.mufu_rsq(R_T0, R_T0, Ctrl::stall(1).with_wr(0));
    a.mufu_rsq(R_T1, R_T1, Ctrl::stall(5).with_wr(1));
    a.fmul(R_T0, R_T0, Src::Reg(R_T1), Ctrl::stall(6).with_wait(0b11));
    a.fmul(R_T0, R_T0, Src::Cbuf(0, PE_ISQRTD), Ctrl::stall(6));
    a.fmul(R_SDOT, R_SDOT, Src::Reg(R_T0), Ctrl::stall(6)); // normalized dot

    // signed sqrt: copysign(sqrt(max(|dot|, clamp)), dot)
    a.lop3(R_T1, R_SDOT, Src::Imm(0x8000_0000u32), RZ, 0xC0, Ctrl::stall(1)); // sign bit
    a.lop3(R_T0, R_SDOT, Src::Imm(0x7FFF_FFFFu32), RZ, 0xC0, Ctrl::stall(6)); // |dot|
    a.fmnmx(R_T0, R_T0, Src::Cbuf(0, PE_CLAMP), true, Ctrl::stall(6)); // max(|dot|, 1e-6)
    a.mufu_sqrt(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
    a.lop3(R_T0, R_T0, Src::Reg(R_T1), RZ, 0xFC, Ctrl::stall(6).with_wait(1 << 0)); // copysign
    // gate = sigmoid(R_T0) = 1 / (1 + exp2(-R_T0 * log2(e)))
    a.mov(R_T2, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(6)); // -log2(e)
    a.fmul(R_T0, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    a.mufu_ex2(R_T0, R_T0, Ctrl::stall(5).with_wr(0));
    a.mov(R_T3, Src::Imm(0x3F80_0000u32), Ctrl::stall(6)); // 1.0
    a.fadd(R_T0, R_T0, Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 0));
    a.mufu_rcp(R_GATE, R_T0, Ctrl::stall(5).with_wr(0));

    // Pass 2: H[m, c, d] += gate * KV[m, 4, d]
    a.shf_l(R_T0, R_M, Src::Imm(2), RZ, Ctrl::stall(6).with_wait(1 << 0));
    a.iadd3(R_T0, R_T0, Src::Reg(R_C), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PH, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PE_H), false, Ctrl::stall(1));

    a.mov(R_T2, Src::Imm(5), Ctrl::stall(6));
    a.imad(R_T0, R_M, Src::Reg(R_T2), Src::Imm(4), false, Ctrl::stall(6)); // m*5 + 4 (value slice!)
    a.imad(R_T0, R_T0, Src::Reg(R_D), Src::Reg(R_TID), false, Ctrl::stall(6));
    a.imad_wide(R_PV, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PE_KV), false, Ctrl::stall(6));

    a.mov(R_IDX, Src::Reg(R_TID), Ctrl::stall(6));
    let lbl_p2 = a.label();
    a.bind(lbl_p2);
    a.ldg_e(MemSize::B32, R_HV, R_PH, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B32, R_KV, R_PV, 0, Ctrl::stall(5).with_wr(0));
    a.ffma(R_HV, R_GATE, Src::Reg(R_KV), Src::Reg(R_HV), Ctrl::stall(6).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_PH, R_HV, 0, Ctrl::stall(5).with_rd(2));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    emit_add_u64_imm(&mut a, R_PH, 1024, 1);
    emit_add_u64_imm(&mut a, R_PV, 1024, 1);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_D), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_p2, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_engram_gate_add_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 96,
        block_x: 256,
    }
}

/// Parallel row-wise `top-2 argmax` for `[M, V]` FP32 logits -> `[M, 4]` `(top1_val_bits, top1_idx, top2_val_bits, top2_idx)`!
/// Writes ONLY `16 * M` bytes directly into coherent pinned sysmem (`0` D2H DMA, `0` CPU scan over 32,320 logits!)
/// AND yields exact zero-DMA `top1 - top2` logit margin PLUS exact `top2_idx` for lossless Speculative Tree branching!
/// Deterministic tie-breaking (lowest index wins on equal values, matching CPU `if v > best_v`).
/// Param buffer (`c[0][0x160..0x178]`, 24 bytes): `logits_ptr (u64), out_ptr (u64), V (u32), row_stride_elems (u32)`.
/// Launch: `block = 256` (`8` warps), `grid = (M, 1, 1)`, `smem = 128 B`, `barriers = 1`.
pub fn emit_argmax_rows_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PA_LOGITS: u16 = 0x160;
    const PA_OUT: u16 = 0x168;
    const PA_V: u16 = 0x170;
    const PA_STRIDE: u16 = 0x174;

    const R_TID: u8 = 0;
    const R_ROW: u8 = 1;
    const R_LANE: u8 = 2;
    const R_WID: u8 = 3;
    const R_BEST_V: u8 = 4; // R4..R7 4-aligned quad for STG.E.128: [best_v, best_i, sec_v, sec_i]!
    const R_BEST_I: u8 = 5;
    const R_SEC_V: u8 = 6;
    const R_SEC_I: u8 = 7;
    const R_IDX: u8 = 8;
    const R_V: u8 = 9;
    const R_VAL: u8 = 10;
    const R_PV: u8 = 11;
    const R_PI: u8 = 12;
    const R_PS: u8 = 13;
    const R_PTR: u8 = 14; // 14..15
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;
    const R_T2: u8 = 18;
    const R_PSI: u8 = 19;
    const R_T3: u8 = 20;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_ROW, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_V, Src::Cbuf(0, PA_V), Ctrl::stall(1));
    a.mov(R_BEST_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1)); // -inf
    a.mov(R_BEST_I, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SEC_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1)); // -inf
    a.mov(R_SEC_I, Src::Reg(RZ), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // Fast 4-wide (`LDG.E.128`, 1024 floats/step) top-2 scan across `[0 .. v_vec4)` when row stride is 16B-aligned,
    // plus exact scalar loop tail for `V & 3` (or unaligned odd strides).
    // IMPORTANT (Volta sm_70 ITS): ALL loop branches MUST be 100% warp-uniform (`n_iters` identical across all 32 lanes)
    // so lanes NEVER diverge before `SHFL.BFLY`; out-of-bounds lanes keep `-inf` and are branchless no-ops!
    a.lop3(R_T2, R_V, Src::Imm(0xFFFF_FFFCu32), RZ, 0xC0, Ctrl::stall(1)); // V & !3
    a.mov(R_T0, Src::Cbuf(0, PA_STRIDE), Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_T2, R_T2, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6)); // v_vec4 = (stride % 4 == 0) ? (V & !3) : 0
    a.shf_l(R_IDX, R_TID, Src::Imm(2), RZ, Ctrl::stall(6)); // idx = tid * 4
    a.imad(R_T0, R_ROW, Src::Cbuf(0, PA_STRIDE), Src::Reg(R_IDX), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PA_LOGITS), false, Ctrl::stall(6));

    // Reuse 4-aligned R24..R27 for LDG.E.128, R28 = R_I_CUR, R29 = uniform loop counter R_ITERS!
    const R_V0: u8 = 24;
    const R_I_CUR: u8 = 28;
    const R_ITERS: u8 = 29;

    // Warp-uniform trip count: n_iters = (v_vec4 + 1023) >> 10
    a.iadd3(R_ITERS, R_T2, Src::Imm(1023), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(10), R_ITERS, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, false, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_tail = a.label();
    a.bra(Pred::not_p(0), lbl_tail, Ctrl::stall(5));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_T2), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    for k in 0u8..4u8 {
        a.mov(R_V0 + k, Src::Imm(0xFF80_0000u32), Ctrl::stall(if k == 3 { 12 } else { 1 }));
    }
    a.guarded(Pred::p(0), |a| {
        a.ldg_e(MemSize::B128, R_V0, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(5));
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    for lane_k in 0u8..4u8 {
        if lane_k == 0 {
            a.mov(R_I_CUR, Src::Reg(R_IDX), Ctrl::stall(1));
        } else {
            a.iadd3(R_I_CUR, R_IDX, Src::Imm(lane_k as u32), Src::Reg(RZ), None, Ctrl::stall(1));
        }
        a.fsetp(1, FloatCmp::OrdGt, R_V0 + lane_k, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.fsetp(2, FloatCmp::OrdGt, R_V0 + lane_k, Src::Reg(R_SEC_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.fsel(R_T0, R_V0 + lane_k, Src::Reg(R_SEC_V), Pred::p(2), Ctrl::stall(1));
        a.sel(R_T1, R_I_CUR, Src::Reg(R_SEC_I), Pred::p(2), Ctrl::stall(6));
        a.fsel(R_SEC_V, R_BEST_V, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(1));
        a.sel(R_SEC_I, R_BEST_I, Src::Reg(R_T1), Pred::p(1), Ctrl::stall(1));
        a.fsel(R_BEST_V, R_V0 + lane_k, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_BEST_I, R_I_CUR, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(6));
    }
    emit_add_u64_imm(&mut a, R_PTR, 4096, 2);
    a.iadd3(R_IDX, R_IDX, Src::Imm(1024), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, false, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    a.bind(lbl_tail);
    // Warp-uniform scalar tail loop for `V % 4 != 0` (or unaligned odd strides):
    // Since `R_T2` is either `0` or `V & !3`, `V - R_T2 = (R_T2 == 0) ? V : (V & 3)`!
    a.lop3(R_T0, R_V, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.isetp(0, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_ITERS, R_V, Src::Reg(R_T0), Pred::p(0), Ctrl::stall(6));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(255), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(8), R_ITERS, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, false, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after = a.label();
    a.bra(Pred::not_p(0), lbl_after, Ctrl::stall(5));

    a.iadd3(R_IDX, R_T2, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Cbuf(0, PA_STRIDE), Src::Reg(R_IDX), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PA_LOGITS), false, Ctrl::stall(6));
    let lbl_tail_loop = a.label();
    a.bind(lbl_tail_loop);
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Reg(R_V), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_VAL, Src::Imm(0xFF80_0000u32), Ctrl::stall(12));
    a.guarded(Pred::p(0), |a| {
        a.ldg_e(MemSize::B32, R_VAL, R_PTR, 0, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(5));
    a.fsetp(1, FloatCmp::OrdGt, R_VAL, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
    a.fsetp(2, FloatCmp::OrdGt, R_VAL, Src::Reg(R_SEC_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_T0, R_VAL, Src::Reg(R_SEC_V), Pred::p(2), Ctrl::stall(1));
    a.sel(R_T1, R_IDX, Src::Reg(R_SEC_I), Pred::p(2), Ctrl::stall(6));
    a.fsel(R_SEC_V, R_BEST_V, Src::Reg(R_T0), Pred::p(1), Ctrl::stall(1));
    a.sel(R_SEC_I, R_BEST_I, Src::Reg(R_T1), Pred::p(1), Ctrl::stall(1));
    a.fsel(R_BEST_V, R_VAL, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
    a.sel(R_BEST_I, R_IDX, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(6));
    emit_add_u64_imm(&mut a, R_PTR, 1024, 2);
    a.iadd3(R_IDX, R_IDX, Src::Imm(256), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, false, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_tail_loop, Ctrl::stall(5));

    a.bind(lbl_after);
    // Volta sm_70 ITS: re-converge all lanes/warps before SHFL.BFLY for arbitrary V.
    a.bar_sync(Ctrl::stall(5));

    // Deterministic disjoint top-2 warp butterfly reduce (32 -> 1) tracking BOTH (best_v, best_i) AND (sec_v, sec_i):
    //   peer_wins = (pv > bv) || (pv == bv && pi < bi)
    //   cand_a = peer_wins ? (bv, bi) : (pv, pi)
    //   cand_b = peer_wins ? (ps, psi) : (sv, si)
    //   new_best = peer_wins ? (pv, pi) : (bv, bi)
    //   new_sec  = better(cand_a, cand_b)
    let emit_top2_merge = |a: &mut Sm70Asm, delta: u8| {
        a.shfl_bfly(R_PV, R_BEST_V, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_PI, R_BEST_I, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_PS, R_SEC_V, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_PSI, R_SEC_I, delta, Ctrl::stall(5).with_wr(0));
        a.fsetp(1, FloatCmp::OrdGt, R_PV, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
        a.fsetp(2, FloatCmp::OrdEq, R_PV, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Lt, false, R_PI, Src::Reg(R_BEST_I), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.fsel(R_T0, R_BEST_V, Src::Reg(R_PV), Pred::p(1), Ctrl::stall(1));
        a.sel(R_T1, R_BEST_I, Src::Reg(R_PI), Pred::p(1), Ctrl::stall(1));
        a.fsel(R_T2, R_PS, Src::Reg(R_SEC_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_T3, R_PSI, Src::Reg(R_SEC_I), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_T0, R_BEST_V, Src::Reg(R_T0), Pred::p(3), Ctrl::stall(1));
        a.sel(R_T1, R_BEST_I, Src::Reg(R_T1), Pred::p(3), Ctrl::stall(1));
        a.fsel(R_T2, R_PS, Src::Reg(R_T2), Pred::p(3), Ctrl::stall(1));
        a.sel(R_T3, R_PSI, Src::Reg(R_T3), Pred::p(3), Ctrl::stall(6));
        a.fsel(R_BEST_V, R_PV, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_BEST_I, R_PI, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_BEST_V, R_PV, Src::Reg(R_BEST_V), Pred::p(3), Ctrl::stall(1));
        a.sel(R_BEST_I, R_PI, Src::Reg(R_BEST_I), Pred::p(3), Ctrl::stall(6));
        a.fsetp(1, FloatCmp::OrdGt, R_T0, Src::Reg(R_T2), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.fsetp(2, FloatCmp::OrdEq, R_T0, Src::Reg(R_T2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Lt, false, R_T1, Src::Reg(R_T3), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.fsel(R_SEC_V, R_T0, Src::Reg(R_T2), Pred::p(1), Ctrl::stall(1));
        a.sel(R_SEC_I, R_T1, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_SEC_V, R_T0, Src::Reg(R_SEC_V), Pred::p(3), Ctrl::stall(1));
        a.sel(R_SEC_I, R_T1, Src::Reg(R_SEC_I), Pred::p(3), Ctrl::stall(6));
    };

    for delta in [16u8, 8, 4, 2, 1] {
        emit_top2_merge(&mut a, delta);
    }

    // Store 8 warp winners to SMEM (`0..32` vals, `32..64` idxs, `64..96` sec_vals, `96..128` sec_idxs)
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_BEST_V, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_BEST_I, 32, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_SEC_V, 64, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_SEC_I, 96, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Warp 0 reduces the 8 warp winners and writes 16 bytes (best_v, best_i, sec_v, sec_i) to out_ptr[row]
    a.isetp(0, IntCmp::Eq, false, R_WID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_BEST_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_BEST_I, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SEC_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_SEC_I, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.lds(MemSize::B32, R_BEST_V, R_T0, 0, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_BEST_I, R_T0, 32, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_SEC_V, R_T0, 64, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_SEC_I, R_T0, 96, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    for delta in [4u8, 2, 1] {
        emit_top2_merge(&mut a, delta);
    }

    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTR, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, PA_OUT), false, Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PTR, R_BEST_V, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_argmax_rows_f32_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 1,
        smem_bytes: 128,
        block_x: 256,
    }
}

/// Fused 2×-ILP `DSpark` Markov Head GEMV (`K = 256`, BF16 `[V, 256]` × FP16 `[256]`) + Logit Add + Per-CTA Top-2 Argmax!
/// Replaces 3 sequential GPU launches (`copy_f32_vec4` + 8,080-CTA `bf16_gemv_m1` + 1-CTA serial `argmax_f32`)
/// and 2 WFI barriers per draft token with ONE single 160-CTA (`block = 256`, 8 warps) HBM2-saturated kernel:
/// - Every thread loads its 8 FP16 elements of `X[lane*8..lane*8+8]` ONCE into `R_XF0..R_XF7` (0 X loads in loop!)
/// - Loops 2 rows/iter per warp with exact `bf16_gemv_m1` PRMT + 4-way FMA + SHFL.BFLY order (`max_err = 0.00e0`!)
/// - Adds `logits[row]` without writing `head_logits` back to VRAM, tracks exact top-2 `(best_v, best_i, sec_v, sec_i)`
///   with lowest-index tie-break, reduces 8 warps in 128 B SMEM, and writes `16 B` (`STG.E.128`) to `out_ptr + cta * 16`!
///
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: x_f16_ptr (u64, `[256]` FP16 — L2 VRAM or coherent sysmem!)
///   `0x168`: w_bf16_ptr (u64, `[V, 256]` BF16)
///   `0x170`: logits_ptr (u64, `[V]` FP32, read-only!)
///   `0x178`: out_ptr (u64, `[G_CTA, 4]` u32 -> `(best_v, best_i, sec_v, sec_i)` per CTA!)
///   `0x180`: v_rows (u32, e.g. `32320`)
///   `0x184`: row_stride (u32, `G_CTA * 8`, e.g. `1280`)
/// Launch: `block = 256` (`8` warps), `grid = (G_CTA, 1, 1)`, `smem = 128 B`, `barriers = 1`, `regs = 64`.
pub fn emit_markov_gemv_top2_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const PM_X: u16 = 0x160;
    const PM_W: u16 = 0x168;
    const PM_LOGITS: u16 = 0x170;
    const PM_OUT: u16 = 0x178;
    const PM_V: u16 = 0x180;
    const PM_STRIDE: u16 = 0x184;

    const R_W0: u8 = 0;       // R0..R3   (4-aligned LDG.E.128 row 0)
    const R_W10: u8 = 4;      // R4..R7   (4-aligned LDG.E.128 row 1)
    const R_XF0: u8 = 8;      // R8..R15  (8 FP32 unpacked X[lane*8..+8], resident across entire loop!)
    const R_WF0: u8 = 16;     // R16..R23 (8 FP32 unpacked BF16 weights)
    const R_BEST_V: u8 = 24;  // R24..R27 (4-aligned quad for STG.E.128: [best_v, best_i, sec_v, sec_i]!)
    const R_BEST_I: u8 = 25;
    const R_SEC_V: u8 = 26;
    const R_SEC_I: u8 = 27;
    const R_WPTR0: u8 = 28;   // 28..29
    const R_WPTR1: u8 = 30;   // 30..31
    const R_LPTR0: u8 = 32;   // 32..33
    const R_LPTR1: u8 = 34;   // 34..35
    const R_ROW0: u8 = 36;
    const R_ROW1: u8 = 37;
    const R_V: u8 = 38;
    const R_STRIDE: u8 = 39;
    const R_ACC0: u8 = 40;
    const R_ACC1: u8 = 41;
    const R_L0: u8 = 42;
    const R_L1: u8 = 43;
    const R_T0: u8 = 44;
    const R_T1: u8 = 45;
    const R_T2: u8 = 46;
    const R_T3: u8 = 47;
    const R_PV: u8 = 48;
    const R_PI: u8 = 49;
    const R_PS: u8 = 50;
    const R_PSI: u8 = 51;
    const R_TID: u8 = 52;
    const R_CTA: u8 = 53;
    const R_LANE: u8 = 54;
    const R_WID: u8 = 55;
    const R_WSTEP: u8 = 56;
    const R_LSTEP: u8 = 57;
    const R_RSTEP2: u8 = 58;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_V, Src::Cbuf(0, PM_V), Ctrl::stall(1));
    a.mov(R_STRIDE, Src::Cbuf(0, PM_STRIDE), Ctrl::stall(1));
    a.mov(R_BEST_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_BEST_I, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SEC_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_SEC_I, Src::Reg(RZ), Ctrl::stall(1));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(6));

    // Load X_f16[lane*8 .. lane*8+8] ONCE -> unpack to R_XF0..R_XF7!
    a.shf_l(R_T0, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6)); // lane * 16 bytes
    a.mov(R_WPTR0, Src::Cbuf(0, PM_X), Ctrl::stall(1));
    a.mov(R_WPTR0 + 1, Src::Cbuf(0, PM_X + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR0, R_WPTR0, R_T0, 1);
    a.ldg_e_const(MemSize::B128, R_W0, R_WPTR0, 0, Ctrl::stall(5).with_wr(0));

    // Compute row0 = cta*8 + wid, row1 = row0 + stride, pointer bases & 2-row byte steps in parallel with X load!
    a.lea(R_ROW0, R_CTA, Src::Reg(R_WID), 3, None, Ctrl::stall(6)); // cta * 8 + wid
    a.iadd3(R_ROW1, R_ROW0, Src::Reg(R_STRIDE), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_RSTEP2, R_STRIDE, Src::Imm(1), RZ, Ctrl::stall(1));   // 2 * stride
    a.shf_l(R_WSTEP, R_STRIDE, Src::Imm(10), RZ, Ctrl::stall(1));   // 2 * stride * 512 bytes
    a.shf_l(R_LSTEP, R_STRIDE, Src::Imm(3), RZ, Ctrl::stall(1));    // 2 * stride * 4 bytes

    a.mov(R_T1, Src::Imm(512), Ctrl::stall(1));
    a.mov(R_T2, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_WPTR0, R_ROW0, Src::Reg(R_T1), Src::Cbuf(0, PM_W), false, Ctrl::stall(1));
    a.imad_wide(R_WPTR1, R_ROW1, Src::Reg(R_T1), Src::Cbuf(0, PM_W), false, Ctrl::stall(1));
    a.imad_wide(R_LPTR0, R_ROW0, Src::Reg(R_T2), Src::Cbuf(0, PM_LOGITS), false, Ctrl::stall(1));
    a.imad_wide(R_LPTR1, R_ROW1, Src::Reg(R_T2), Src::Cbuf(0, PM_LOGITS), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_WPTR0, R_WPTR0, R_T0, 1);
    emit_add_u64_reg(&mut a, R_WPTR1, R_WPTR1, R_T0, 1);

    // Wait for X_f16 load & unpack into R_XF0..R_XF7 ONCE!
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    for i in 0u8..4u8 {
        a.hadd2_f32_from_f16(R_XF0 + i * 2, R_W0 + i, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(R_XF0 + i * 2 + 1, R_W0 + i, true, Ctrl::stall(if i == 3 { 8 } else { 1 }));
    }

    // 2×-ILP warp-uniform row loop (`R_ROW0 < R_V`):
    a.isetp(0, IntCmp::Lt, false, R_ROW0, Src::Reg(R_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_after = a.label();
    a.bra(Pred::not_p(0), lbl_after, Ctrl::stall(5));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.isetp(1, IntCmp::Lt, false, R_ROW1, Src::Reg(R_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    // Fire BOTH rows' W[row, lane*8..+8] + logits[row] loads in parallel!
    a.ldg_e_const(MemSize::B128, R_W0, R_WPTR0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_L0, R_LPTR0, 0, Ctrl::stall(1).with_wr(0));
    a.guarded(Pred::p(1), |a| {
        a.ldg_e_const(MemSize::B128, R_W10, R_WPTR1, 0, Ctrl::stall(1).with_wr(1));
        a.ldg_e_const(MemSize::B32, R_L1, R_LPTR1, 0, Ctrl::stall(5).with_wr(1));
    });
    // Ensure >= 5 cycles after Row 0 wr(0) even when P1 is false!
    a.nop(Ctrl::stall(5));

    // Unpack & dot Row 0 (exact same PRMT + 4-way FMA tree order as `bf16_gemv_m1`!)
    a.nop(Ctrl::stall(1).with_wait(1 << 0));
    for i in 0u8..4u8 {
        a.prmt(R_WF0 + i * 2, R_W0 + i, Src::Imm(0x1044), RZ, Ctrl::stall(1));
        a.prmt(R_WF0 + i * 2 + 1, R_W0 + i, Src::Imm(0x3244), RZ, Ctrl::stall(if i == 3 { 4 } else { 1 }));
    }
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
    a.fadd(R_ACC0, R_T0, Src::Reg(R_T2), Ctrl::stall(1));

    // Unpack & dot Row 1 (if P1; else R_ACC1 = 0 so SHFL.BFLY never touches NaN!)
    a.mov(R_ACC1, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(1), |a| {
        a.nop(Ctrl::stall(1).with_wait(1 << 1));
        for i in 0u8..4u8 {
            a.prmt(R_WF0 + i * 2, R_W10 + i, Src::Imm(0x1044), RZ, Ctrl::stall(1));
            a.prmt(R_WF0 + i * 2 + 1, R_W10 + i, Src::Imm(0x3244), RZ, Ctrl::stall(if i == 3 { 4 } else { 1 }));
        }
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
        a.fadd(R_ACC1, R_T0, Src::Reg(R_T2), Ctrl::stall(6));
    });

    // Interleaved 2-row warp butterfly reduction (hides SHFL latency 2×!)
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_ACC0, delta, Ctrl::stall(1).with_wr(2));
        a.shfl_bfly(R_T1, R_ACC1, delta, Ctrl::stall(5).with_wr(2));
        a.fadd(R_ACC0, R_ACC0, Src::Reg(R_T0), Ctrl::stall(1).with_wait(1 << 2));
        a.fadd(R_ACC1, R_ACC1, Src::Reg(R_T1), Ctrl::stall(6));
    }

    // Add head_logits[row] (`beta = 1.0`)
    a.fadd(R_ACC0, R_ACC0, Src::Reg(R_L0), Ctrl::stall(1));
    a.guarded(Pred::p(1), |a| {
        a.fadd(R_ACC1, R_ACC1, Src::Reg(R_L1), Ctrl::stall(6));
    });

    // Branchless top-2 update for Row 0 (strictly increasing row -> lowest index wins ties!)
    a.fsetp(2, FloatCmp::OrdGt, R_ACC0, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdGt, R_ACC0, Src::Reg(R_SEC_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.fsel(R_T0, R_ACC0, Src::Reg(R_SEC_V), Pred::p(3), Ctrl::stall(1));
    a.sel(R_T1, R_ROW0, Src::Reg(R_SEC_I), Pred::p(3), Ctrl::stall(6));
    a.fsel(R_SEC_V, R_BEST_V, Src::Reg(R_T0), Pred::p(2), Ctrl::stall(1));
    a.sel(R_SEC_I, R_BEST_I, Src::Reg(R_T1), Pred::p(2), Ctrl::stall(1));
    a.fsel(R_BEST_V, R_ACC0, Src::Reg(R_BEST_V), Pred::p(2), Ctrl::stall(1));
    a.sel(R_BEST_I, R_ROW0, Src::Reg(R_BEST_I), Pred::p(2), Ctrl::stall(6));

    // Branchless top-2 update for Row 1 (predicated by P1: exact no-op when R_ROW1 >= V!)
    a.fsetp(2, FloatCmp::OrdGt, R_ACC1, Src::Reg(R_BEST_V), Pred::p(1), PredOp::And, Ctrl::stall(1));
    a.fsetp(3, FloatCmp::OrdGt, R_ACC1, Src::Reg(R_SEC_V), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.fsel(R_T0, R_ACC1, Src::Reg(R_SEC_V), Pred::p(3), Ctrl::stall(1));
    a.sel(R_T1, R_ROW1, Src::Reg(R_SEC_I), Pred::p(3), Ctrl::stall(6));
    a.fsel(R_SEC_V, R_BEST_V, Src::Reg(R_T0), Pred::p(2), Ctrl::stall(1));
    a.sel(R_SEC_I, R_BEST_I, Src::Reg(R_T1), Pred::p(2), Ctrl::stall(1));
    a.fsel(R_BEST_V, R_ACC1, Src::Reg(R_BEST_V), Pred::p(2), Ctrl::stall(1));
    a.sel(R_BEST_I, R_ROW1, Src::Reg(R_BEST_I), Pred::p(2), Ctrl::stall(6));

    // Advance pointers by 2 * row_stride
    emit_add_u64_reg(&mut a, R_WPTR0, R_WPTR0, R_WSTEP, 1);
    emit_add_u64_reg(&mut a, R_WPTR1, R_WPTR1, R_WSTEP, 1);
    emit_add_u64_reg(&mut a, R_LPTR0, R_LPTR0, R_LSTEP, 1);
    emit_add_u64_reg(&mut a, R_LPTR1, R_LPTR1, R_LSTEP, 1);
    a.iadd3(R_ROW0, R_ROW0, Src::Reg(R_RSTEP2), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ROW1, R_ROW1, Src::Reg(R_RSTEP2), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_ROW0, Src::Reg(R_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    a.bind(lbl_after);
    // Lane 0 of each warp (0..7) writes its warp's top-2 to SMEM (`128 B` total)
    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_WID, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.sts(MemSize::B32, R_T0, R_BEST_V, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_BEST_I, 32, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_SEC_V, 64, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B32, R_T0, R_SEC_I, 96, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Warp 0 reduces the 8 warp winners -> STG.E.128 to out_ptr + cta * 16
    a.isetp(0, IntCmp::Eq, false, R_WID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_BEST_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_BEST_I, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_SEC_V, Src::Imm(0xFF80_0000u32), Ctrl::stall(1));
    a.mov(R_SEC_I, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_LANE, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_T0, R_LANE, Src::Imm(2), RZ, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.lds(MemSize::B32, R_BEST_V, R_T0, 0, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_BEST_I, R_T0, 32, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_SEC_V, R_T0, 64, Ctrl::stall(1).with_wr(0));
        a.lds(MemSize::B32, R_SEC_I, R_T0, 96, Ctrl::stall(5).with_wr(0));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 0));

    for delta in [4u8, 2, 1] {
        a.shfl_bfly(R_PV, R_BEST_V, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_PI, R_BEST_I, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_PS, R_SEC_V, delta, Ctrl::stall(1).with_wr(0));
        a.shfl_bfly(R_PSI, R_SEC_I, delta, Ctrl::stall(5).with_wr(0));
        a.fsetp(1, FloatCmp::OrdGt, R_PV, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
        a.fsetp(2, FloatCmp::OrdEq, R_PV, Src::Reg(R_BEST_V), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Lt, false, R_PI, Src::Reg(R_BEST_I), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.fsel(R_T0, R_BEST_V, Src::Reg(R_PV), Pred::p(1), Ctrl::stall(1));
        a.sel(R_T1, R_BEST_I, Src::Reg(R_PI), Pred::p(1), Ctrl::stall(1));
        a.fsel(R_T2, R_PS, Src::Reg(R_SEC_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_T3, R_PSI, Src::Reg(R_SEC_I), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_T0, R_BEST_V, Src::Reg(R_T0), Pred::p(3), Ctrl::stall(1));
        a.sel(R_T1, R_BEST_I, Src::Reg(R_T1), Pred::p(3), Ctrl::stall(1));
        a.fsel(R_T2, R_PS, Src::Reg(R_T2), Pred::p(3), Ctrl::stall(1));
        a.sel(R_T3, R_PSI, Src::Reg(R_T3), Pred::p(3), Ctrl::stall(6));
        a.fsel(R_BEST_V, R_PV, Src::Reg(R_BEST_V), Pred::p(1), Ctrl::stall(1));
        a.sel(R_BEST_I, R_PI, Src::Reg(R_BEST_I), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_BEST_V, R_PV, Src::Reg(R_BEST_V), Pred::p(3), Ctrl::stall(1));
        a.sel(R_BEST_I, R_PI, Src::Reg(R_BEST_I), Pred::p(3), Ctrl::stall(6));
        a.fsetp(1, FloatCmp::OrdGt, R_T0, Src::Reg(R_T2), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.fsetp(2, FloatCmp::OrdEq, R_T0, Src::Reg(R_T2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.isetp(3, IntCmp::Lt, false, R_T1, Src::Reg(R_T3), Pred::p(2), PredOp::And, Ctrl::stall(13));
        a.fsel(R_SEC_V, R_T0, Src::Reg(R_T2), Pred::p(1), Ctrl::stall(1));
        a.sel(R_SEC_I, R_T1, Src::Reg(R_T3), Pred::p(1), Ctrl::stall(6));
        a.fsel(R_SEC_V, R_T0, Src::Reg(R_SEC_V), Pred::p(3), Ctrl::stall(1));
        a.sel(R_SEC_I, R_T1, Src::Reg(R_SEC_I), Pred::p(3), Ctrl::stall(6));
    }

    a.isetp(0, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));
    a.mov(R_T0, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_WPTR0, R_CTA, Src::Reg(R_T0), Src::Cbuf(0, PM_OUT), false, Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_WPTR0, R_BEST_V, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_markov_gemv_top2_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 128,
        block_x: 256,
    }
}
