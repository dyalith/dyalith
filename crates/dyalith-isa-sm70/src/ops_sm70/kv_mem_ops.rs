use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_TID_X,
};
use super::emit_add_u64_reg;

/// Zero-sync GPU scatter of `M` rotated KV vectors (`[M, 512]` FP16) into a power-of-2 sliding-window ring buffer!
/// Eliminates `40` mid-layer `cmd.exec()` CPU-GPU syncs + `40` DMA doorbells per `M>1` forward pass!
/// Param buffer (`c[0][0x160..0x178]`, 24 bytes): `src_kv_f16 (u64), win_kv_base (u64), start_pos (u32), ring_mask (u32)`.
/// Launch: `block = 256` (`4 B/thread` = 1024 B/CTA), `grid = (M, 1, 1)`, `smem = 0`, `regs = 16`.
pub fn emit_kv_scatter_ring_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_MI: u8 = 1;
    const R_SLOT: u8 = 2;
    const R_VAL: u8 = 3;
    const R_PSRC: u8 = 4; // 4..5
    const R_PDST: u8 = 6; // 6..7
    const R_T0: u8 = 8;
    const R_T1: u8 = 9;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_MI, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    a.iadd3(R_T0, R_MI, Src::Cbuf(0, 0x170), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(0b11));
    a.lop3(R_SLOT, R_T0, Src::Cbuf(0, 0x174), RZ, 0xC0, Ctrl::stall(6)); // (start_pos + mi) & ring_mask (1023 or 255!)

    // src_off = mi * 1024 + tid * 4 = (mi * 256 + tid) * 4; dst_off = (slot * 256 + tid) * 4
    a.lea(R_T0, R_MI, Src::Reg(R_TID), 8, None, Ctrl::stall(1));
    a.lea(R_T1, R_SLOT, Src::Reg(R_TID), 8, None, Ctrl::stall(6));
    a.mov(R_SLOT, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PSRC, R_T0, Src::Reg(R_SLOT), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_PDST, R_T1, Src::Reg(R_SLOT), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_VAL, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    a.stg_e(MemSize::B32, R_PDST, R_VAL, 0, Ctrl::stall(5).with_wait(1 << 0));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_kv_scatter_ring_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Coalesced reduction of per-token routed MoE partial outputs `moe_y_tmp[mi * top_k + k, d]` into `y_inout[mi, d]`:
///   `y_inout[mi, d] += sum_{k = 0 .. k_loc[mi] - 1} moe_y_tmp[(mi * top_k + k) * N + d]`
/// Used after grouped indirect `moe_dn_indirect` so every unique expert reads `W2` ONCE with ZERO atomics!
/// Param buffer (`c[0][0x160..0x180]`, 32 bytes):
///   `0x160`: y_inout (`u64`, `[M, N]` FP32)
///   `0x168`: moe_y_tmp (`u64`, `[M * top_k, N]` FP32)
///   `0x170`: k_loc_ptr (`u64`, `[M]` u32)
///   `0x178`: N (`u32`, multiple of 256)
///   `0x17C`: top_k (`u32`)
/// Launch: `block = 256`, `grid = (N / 256, M, 1)`, `smem = 0`, `regs = 24`.
pub fn emit_moe_reduce_add_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PR_Y: u16 = 0x160;
    const PR_TMP: u16 = 0x168;
    const PR_KLOC: u16 = 0x170;
    const PR_N: u16 = 0x178;
    const PR_TOPK: u16 = 0x17C;

    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_MI: u8 = 2;
    const R_D: u8 = 3;
    const R_KLOC: u8 = 4;
    const R_K: u8 = 5;
    const R_N: u8 = 6;
    const R_TOPK: u8 = 7;
    const R_ACC: u8 = 8;
    const R_VAL: u8 = 9;
    const R_PY: u8 = 10; // 10..11
    const R_PTMP: u8 = 12; // 12..13
    const R_T0: u8 = 14;
    const R_T1: u8 = 15;
    const R_STRIDE: u8 = 16;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_MI, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_N, Src::Cbuf(0, PR_N), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, PR_TOPK), Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(1));

    a.lea(R_D, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.imad_wide(R_PTMP, R_MI, Src::Reg(R_T1), Src::Cbuf(0, PR_KLOC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_KLOC, R_PTMP, 0, Ctrl::stall(5).with_wr(0));

    a.isetp(0, IntCmp::Eq, false, R_KLOC, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_done = a.label();
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    // PY = y_inout + (mi * N + d) * 4; load acc = y_inout[...]
    a.imad(R_T0, R_MI, Src::Reg(R_N), Src::Reg(R_D), false, Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PR_Y), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_ACC, R_PY, 0, Ctrl::stall(1).with_wr(1));

    // PTMP = moe_y_tmp + ((mi * top_k) * N + d) * 4; stride = N * 4
    a.imad(R_T0, R_MI, Src::Reg(R_TOPK), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_N), Src::Reg(R_D), false, Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PR_TMP), false, Ctrl::stall(1));
    a.shf_l(R_STRIDE, R_N, Src::Imm(2), RZ, Ctrl::stall(1));
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(5));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.ldg_e(MemSize::B32, R_VAL, R_PTMP, 0, Ctrl::stall(5).with_wr(2).with_rd(3));
    a.fadd(R_ACC, R_ACC, Src::Reg(R_VAL), Ctrl::stall(6).with_wait((1 << 2) | (1 << 3)));
    emit_add_u64_reg(&mut a, R_PTMP, R_PTMP, R_STRIDE, 1);
    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_K, Src::Reg(R_KLOC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_moe_reduce_add_f32_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Fused Vectorized `LDG.E.128` MoE Reduce + `BF16` Pack Directly to `ar_out_va`:
///   `dst_bf16[mi, d] = bf16(sub_f32[mi, d] + sum_{k=0..k_loc[mi]-1} moe_y_tmp[mi*top_k + k, d])`
/// Eliminates 40 `f32_to_bf16_pack` kernel launches + 40 WFI barriers/step AND reads 4× wider (`LDG.E.128`)!
/// Works even when `k_loc[mi] == 0` (still packs `sub_f32` directly into `dst_bf16`!).
/// Param buffer (`c[0][0x160..0x188]`, 40 bytes):
///   `0x160`: sub_f32 (`u64`), `0x168`: moe_y_tmp (`u64`), `0x170`: k_loc_ptr (`u64`),
///   `0x178`: dst_bf16 (`u64`), `0x180`: N_vec4 (`u32` = N / 4), `0x184`: top_k (`u32`).
/// Launch: `block = 256`, `grid = ((N_vec4 + 255) / 256, M, 1)`, `smem = 0`, `regs = 32`.
pub fn emit_moe_reduce_add_bf16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PR_SUB: u16 = 0x160;
    const PR_TMP: u16 = 0x168;
    const PR_KLOC: u16 = 0x170;
    const PR_DST: u16 = 0x178;
    const PR_NVEC4: u16 = 0x180;
    const PR_TOPK: u16 = 0x184;

    const R_ACC: u8 = 0;    // 0..3 (4-aligned LDG.E.128)
    const R_V: u8 = 4;      // 4..7 (4-aligned LDG.E.128)
    const R_P: u8 = 8;      // 8..9 (2-aligned STG.E.64)
    const R_PY: u8 = 10;    // 10..11
    const R_PTMP: u8 = 12;  // 12..13
    const R_PDST: u8 = 14;  // 14..15
    const R_TID: u8 = 16;
    const R_BX: u8 = 17;
    const R_MI: u8 = 18;
    const R_COL4: u8 = 19;
    const R_KLOC: u8 = 20;
    const R_K: u8 = 21;
    const R_NVEC4: u8 = 22;
    const R_TOPK: u8 = 23;
    const R_STRIDE: u8 = 24;
    const R_T0: u8 = 25;
    const R_T1: u8 = 26;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_MI, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_NVEC4, Src::Cbuf(0, PR_NVEC4), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, PR_TOPK), Ctrl::stall(1));
    a.lea(R_COL4, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL4, Src::Reg(R_NVEC4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Load k_loc[mi] and sub_f32[mi, col4]
    a.mov(R_T1, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_MI, Src::Reg(R_T1), Src::Cbuf(0, PR_KLOC), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B32, R_KLOC, R_PTMP, 0, Ctrl::stall(1).with_wr(0));

    a.imad(R_T0, R_MI, Src::Reg(R_NVEC4), Src::Reg(R_COL4), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PY, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PR_SUB), false, Ctrl::stall(1));
    a.mov(R_T1, Src::Imm(8), Ctrl::stall(6));
    a.imad_wide(R_PDST, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PR_DST), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_ACC, R_PY, 0, Ctrl::stall(5).with_wr(1));

    a.isetp(0, IntCmp::Eq, false, R_KLOC, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_pack = a.label();
    a.bra(Pred::p(0), lbl_pack, Ctrl::stall(5));

    // PTMP = moe_y_tmp + ((mi * top_k) * N_vec4 + col4) * 16; stride = N_vec4 * 16
    a.imad(R_T0, R_MI, Src::Reg(R_TOPK), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_T0, R_T0, Src::Reg(R_NVEC4), Src::Reg(R_COL4), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(16), Ctrl::stall(6));
    a.imad_wide(R_PTMP, R_T0, Src::Reg(R_T1), Src::Cbuf(0, PR_TMP), false, Ctrl::stall(1));
    a.shf_l(R_STRIDE, R_NVEC4, Src::Imm(4), RZ, Ctrl::stall(1));
    a.mov(R_K, Src::Reg(RZ), Ctrl::stall(5));
    a.nop(Ctrl::stall(1).with_wait(1 << 1));

    let lbl_loop = a.label();
    a.bind(lbl_loop);
    a.ldg_e(MemSize::B128, R_V, R_PTMP, 0, Ctrl::stall(5).with_wr(2).with_rd(3));
    a.fadd(R_ACC,     R_ACC,     Src::Reg(R_V),     Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
    a.fadd(R_ACC + 1, R_ACC + 1, Src::Reg(R_V + 1), Ctrl::stall(1));
    a.fadd(R_ACC + 2, R_ACC + 2, Src::Reg(R_V + 2), Ctrl::stall(1));
    a.fadd(R_ACC + 3, R_ACC + 3, Src::Reg(R_V + 3), Ctrl::stall(1));
    emit_add_u64_reg(&mut a, R_PTMP, R_PTMP, R_STRIDE, 1);
    a.iadd3(R_K, R_K, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_K, Src::Reg(R_KLOC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(1), lbl_loop, Ctrl::stall(5));

    a.bind(lbl_pack);
    a.iadd3(R_ACC,     R_ACC,     Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 1));
    a.iadd3(R_ACC + 1, R_ACC + 1, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ACC + 2, R_ACC + 2, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ACC + 3, R_ACC + 3, Src::Imm(0x7FFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.prmt(R_P,     R_ACC,     Src::Imm(0x7632), R_ACC + 1, Ctrl::stall(1));
    a.prmt(R_P + 1, R_ACC + 2, Src::Imm(0x7632), R_ACC + 3, Ctrl::stall(6));
    a.stg_e(MemSize::B64, R_PDST, R_P, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_moe_reduce_add_bf16_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Zero-sync 2D strided GPU copy (`rows x cols_u32` u32 words) for `M=64` HMMA `wo_a` group pack/unpack
/// and `DSpark` target layer `main_hid_f32` capture (eliminates 3 mid-layer CPU-GPU syncs/step!).
/// Param buffer (`c[0][0x160..0x17C]`, 28 bytes):
///   `src (u64), dst (u64), src_stride_u32 (u32), dst_stride_u32 (u32), cols_u32 (u32)`.
/// Launch: `block = 256`, `grid = ((cols_u32 + 255) / 256, rows, 1)`, `smem = 0`, `regs = 16`.
pub fn emit_copy_2d_u32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_ROW: u8 = 2;
    const R_COL: u8 = 3;
    const R_VAL: u8 = 4;
    const R_PSRC: u8 = 6; // 6..7
    const R_PDST: u8 = 8; // 8..9
    const R_T0: u8 = 10;
    const R_T1: u8 = 11;
    const R_FOUR: u8 = 12;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_FOUR, Src::Imm(4), Ctrl::stall(1));
    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Cbuf(0, 0x178), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Cbuf(0, 0x170), Ctrl::stall(1));
    a.mov(R_T1, Src::Cbuf(0, 0x174), Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_T0), Src::Reg(R_COL), false, Ctrl::stall(1));
    a.imad(R_T1, R_ROW, Src::Reg(R_T1), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PSRC, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_PDST, R_T1, Src::Reg(R_FOUR), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));

    a.ldg_e(MemSize::B32, R_VAL, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    a.stg_e(MemSize::B32, R_PDST, R_VAL, 0, Ctrl::stall(5).with_wait(1 << 0));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_copy_2d_u32_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Coalesced 128-bit (`vec4`) VRAM -> coherent sysmem copy kernel pushed directly at the tail of `CmdList`:
/// eliminates `80` separate `VOLTA_DMA_COPY_A (0xC3B5)` doorbells + `80` `wait_sem` polls per decode step (`~1.2-1.6 ms/step`!).
/// Uses `STG.E.128.SYS` (`strong.sys`) so CPU AllReduce sees 100% globally coherent PCIe writes upon compute completion!
/// Param buffer (`c[0][0x160..0x174]`, 20 bytes): `src (u64), dst (u64), count_vec4 (u32)`.
/// Launch: `block = 256`, `grid = ((count_vec4 + 255) / 256, 1, 1)`, `smem = 0`, `regs = 16`.
pub fn emit_copy_f32_vec4_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V: u8 = 0; // R0..R3 (LDG.E.128, 4-aligned!)
    const R_TID: u8 = 4;
    const R_BX: u8 = 5;
    const R_IDX: u8 = 6;
    const R_SIXTEEN: u8 = 7;
    const R_PSRC: u8 = 8; // 8..9
    const R_PDST: u8 = 10; // 10..11

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_SIXTEEN, Src::Imm(16), Ctrl::stall(1));
    a.lea(R_IDX, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.imad_wide(R_PSRC, R_IDX, Src::Reg(R_SIXTEEN), Src::Cbuf(0, 0x160), false, Ctrl::stall(1));
    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_SIXTEEN), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_V, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
    a.stg_e(MemSize::B128, R_PDST, R_V, 0, Ctrl::stall(5).with_wait(1 << 0));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_copy_f32_vec4_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Coalesced GPU row gather + zero-padding for Expert-Grouped `HMMA.884` Super-Chunk Prefill:
///   `dst_f16[row, 0..K] = (row < n_valid) ? src_f16[tok_idx[row], 0..K] : 0`
/// Param buffer (`c[0][0x160..0x180]`, 32 bytes):
///   `src (u64), dst (u64), tok_idx (u64, [n_valid] u32), k_vec8 (u32 = K/8), n_valid (u32)`.
/// Launch: `block = 256`, `grid = ((k_vec8 + 255) / 256, pad_rows, 1)`, `smem = 0`, `regs = 24`.
pub fn emit_gather_rows_f16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_V: u8 = 0; // 0..3 (128-bit = 8 FP16!)
    const R_TID: u8 = 4;
    const R_BX: u8 = 5;
    const R_ROW: u8 = 6;
    const R_COL: u8 = 7;
    const R_TOK: u8 = 8;
    const R_KVEC: u8 = 9;
    const R_SIXTEEN: u8 = 10;
    const R_PSRC: u8 = 12; // 12..13
    const R_PDST: u8 = 14; // 14..15
    const R_T0: u8 = 16;
    const R_FOUR: u8 = 17;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_KVEC, Src::Cbuf(0, 0x178), Ctrl::stall(1));
    a.mov(R_SIXTEEN, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_FOUR, Src::Imm(4), Ctrl::stall(1));
    a.cs2r_zero64(R_V, Ctrl::stall(1));
    a.cs2r_zero64(R_V + 2, Ctrl::stall(1));

    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Reg(R_KVEC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Cbuf(0, 0x17C), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.imad_wide(R_PSRC, R_ROW, Src::Reg(R_FOUR), Src::Cbuf(0, 0x170), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_TOK, R_PSRC, 0, Ctrl::stall(5).with_wr(0));
        a.imad(R_T0, R_TOK, Src::Reg(R_KVEC), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 0));
        a.imad_wide(R_PSRC, R_T0, Src::Reg(R_SIXTEEN), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B128, R_V, R_PSRC, 0, Ctrl::stall(5).with_wr(1));
    });

    a.imad(R_T0, R_ROW, Src::Reg(R_KVEC), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PDST, R_T0, Src::Reg(R_SIXTEEN), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PDST, R_V, 0, Ctrl::stall(5).with_wait(1 << 1));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gather_rows_f16_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Coalesced GPU weighted scatter-add (`dst_f32[tok_idx[row], d] += rw[row] * src_f32[row, d]`) for
/// Expert-Grouped `HMMA.884` Super-Chunk Prefill (zero atomics since each token appears at most once per expert!).
/// Param buffer (`c[0][0x160..0x184]`, 36 bytes):
///   `src (u64), dst (u64), tok_idx (u64), rw (u64), n_vec4 (u32 = N/4)`.
/// Launch: `block = 256`, `grid = ((n_vec4 + 255) / 256, n_valid, 1)`, `smem = 0`, `regs = 24`.
pub fn emit_scatter_add_weighted_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_SRC: u8 = 0; // 0..3 (LDG.E.128)
    const R_DST: u8 = 4; // 4..7 (LDG.E.128)
    const R_TID: u8 = 8;
    const R_BX: u8 = 9;
    const R_ROW: u8 = 10;
    const R_COL: u8 = 11;
    const R_TOK: u8 = 12;
    const R_RW: u8 = 13;
    const R_NVEC: u8 = 14;
    const R_SIXTEEN: u8 = 15;
    const R_PSRC: u8 = 16; // 16..17
    const R_PDST: u8 = 18; // 18..19
    const R_T0: u8 = 20;
    const R_FOUR: u8 = 21;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_ROW, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_NVEC, Src::Cbuf(0, 0x180), Ctrl::stall(1));
    a.mov(R_SIXTEEN, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_FOUR, Src::Imm(4), Ctrl::stall(1));

    a.lea(R_COL, R_BX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b111));
    a.isetp(0, IntCmp::Lt, false, R_COL, Src::Reg(R_NVEC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Load tok_idx[row] & rw[row], wait for SB0 BEFORE reusing R_PSRC/R_PDST (Volta LSU WAR safety!)
    a.imad_wide(R_PSRC, R_ROW, Src::Reg(R_FOUR), Src::Cbuf(0, 0x170), false, Ctrl::stall(1));
    a.imad_wide(R_PDST, R_ROW, Src::Reg(R_FOUR), Src::Cbuf(0, 0x178), false, Ctrl::stall(6));
    a.ldg_e_const(MemSize::B32, R_TOK, R_PSRC, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B32, R_RW, R_PDST, 0, Ctrl::stall(5).with_wr(0));

    a.imad(R_T0, R_ROW, Src::Reg(R_NVEC), Src::Reg(R_COL), false, Ctrl::stall(6).with_wait(1 << 0));
    a.imad_wide(R_PSRC, R_T0, Src::Reg(R_SIXTEEN), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_SRC, R_PSRC, 0, Ctrl::stall(1).with_wr(1));

    a.imad(R_T0, R_TOK, Src::Reg(R_NVEC), Src::Reg(R_COL), false, Ctrl::stall(6));
    a.imad_wide(R_PDST, R_T0, Src::Reg(R_SIXTEEN), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
    a.ldg_e(MemSize::B128, R_DST, R_PDST, 0, Ctrl::stall(5).with_wr(2));

    a.ffma(R_DST, R_SRC, Src::Reg(R_RW), Src::Reg(R_DST), Ctrl::stall(1).with_wait((1 << 1) | (1 << 2)));
    a.ffma(R_DST + 1, R_SRC + 1, Src::Reg(R_RW), Src::Reg(R_DST + 1), Ctrl::stall(1));
    a.ffma(R_DST + 2, R_SRC + 2, Src::Reg(R_RW), Src::Reg(R_DST + 2), Ctrl::stall(1));
    a.ffma(R_DST + 3, R_SRC + 3, Src::Reg(R_RW), Src::Reg(R_DST + 3), Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PDST, R_DST, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_scatter_add_weighted_f32_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Exact 64-slot block-max reducer for the `4M` GPU Indexer (`~15 µs` at `1M` local slots!):
/// Computes `blk_max[mi, b] = max_{t in b*64 .. min((b+1)*64, n_slots)} scores[mi, t]`!
/// Guarantees 100.0000% exact top-512 recall (by Pigeonhole Principle!) with only `64 KiB` D2H at `4M`!
/// Param buffer (`c[0][0x160..0x178]`, 24 bytes): `scores_f32 (u64), blk_max_f32 (u64), n_slots (u32), n_blocks (u32)`.
/// Launch: `block = 256` (`8` warps = `8` 64-slot blocks/CTA), `grid = ((n_blocks + 7) / 8, M, 1)`, `smem = 0`, `regs = 24`.
pub fn emit_block_max_64_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const R_TID: u8 = 0;
    const R_BX: u8 = 1;
    const R_MI: u8 = 2;
    const R_LANE: u8 = 3;
    const R_BLK: u8 = 4;
    const R_IDX0: u8 = 5;
    const R_IDX1: u8 = 6;
    const R_V0: u8 = 7;
    const R_V1: u8 = 8;
    const R_NINF: u8 = 9;
    const R_FOUR: u8 = 10;
    const R_PTR: u8 = 12; // 12..13
    const R_PTR2: u8 = 14; // 14..15
    const R_T0: u8 = 16;
    const R_T1: u8 = 17;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_MI, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_NINF, Src::Imm(0xFF80_0000u32), Ctrl::stall(1)); // -inf
    a.mov(R_FOUR, Src::Imm(4), Ctrl::stall(1));

    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_TID, Ctrl::stall(6)); // wid 0..7
    a.lea(R_BLK, R_BX, Src::Reg(R_T0), 3, None, Ctrl::stall(6)); // bx*8 + wid
    a.isetp(0, IntCmp::Lt, false, R_BLK, Src::Cbuf(0, 0x174), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Each lane loads 2 slots: blk*64 + lane and blk*64 + 32 + lane
    a.lea(R_IDX0, R_BLK, Src::Reg(R_LANE), 6, None, Ctrl::stall(6));
    a.iadd3(R_IDX1, R_IDX0, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(1, IntCmp::Lt, false, R_IDX0, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(2, IntCmp::Lt, false, R_IDX1, Src::Cbuf(0, 0x170), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.mov(R_V0, Src::Reg(R_NINF), Ctrl::stall(1));
    a.mov(R_V1, Src::Reg(R_NINF), Ctrl::stall(1));
    a.imad(R_T0, R_MI, Src::Cbuf(0, 0x170), Src::Reg(R_IDX0), false, Ctrl::stall(6));
    a.imad_wide(R_PTR, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, 0x160), false, Ctrl::stall(6));
    a.guarded(Pred::p(1), |a| {
        a.ldg_e(MemSize::B32, R_V0, R_PTR, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(2), |a| {
        a.ldg_e(MemSize::B32, R_V1, R_PTR, 128, Ctrl::stall(5).with_wr(1));
    });
    a.fmnmx(R_V0, R_V0, Src::Reg(R_V1), true, Ctrl::stall(6).with_wait(0b11));

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T1, R_V0, delta, Ctrl::stall(5).with_wr(0));
        a.fmnmx(R_V0, R_V0, Src::Reg(R_T1), true, Ctrl::stall(6).with_wait(1 << 0));
    }

    a.isetp(3, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(3), |a| {
        a.imad(R_T0, R_MI, Src::Cbuf(0, 0x174), Src::Reg(R_BLK), false, Ctrl::stall(6));
        a.imad_wide(R_PTR2, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, 0x168), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_PTR2, R_V0, 0, Ctrl::stall(5));
    });

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_block_max_64_f32_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}
