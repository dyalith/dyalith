use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_GLOBALTIMERLO, SR_TID_X,
};
use super::emit_add_u64_reg;

// ============================================================================
// PR #26 Pillar 3B: On-GPU `Gate T[epoch mod 2]` Fixed-Grid Route Packers
// ============================================================================

/// Fixed-offset descriptor layout inside `sc.slot_eids_rw` for Pillar 3B `use_exact_moe` (`M <= 6`, `top_k = 6`).
pub const GPU_ROUTE_EXACT_OFF_G1: usize = 0;      // 36 * 256 = 9,216 B
pub const GPU_ROUTE_EXACT_OFF_G2: usize = 9_216;  // 18 * 256 = 4,608 B
pub const GPU_ROUTE_EXACT_OFF_G4: usize = 13_824; // 12 * 256 = 3,072 B
pub const GPU_ROUTE_EXACT_OFF_ALL: usize = 16_896; // 36 * 256 = 9,216 B
pub const GPU_ROUTE_EXACT_OFF_SW: usize = 26_112; // 36 * 16  = 576 B
pub const GPU_ROUTE_EXACT_OFF_DN: usize = 26_688; // 36 * 16  = 576 B
pub const GPU_ROUTE_EXACT_OFF_KL: usize = 27_264; // 16 * 4   = 64 B

/// Fixed-offset descriptor layout inside `sc.slot_eids_rw` for Pillar 3B `IQ2_XXS` (`M <= 6`, `top_k = 6`).
pub const GPU_ROUTE_IQ2_M1_OFF_EIDS: usize = 0;
pub const GPU_ROUTE_IQ2_M1_OFF_RW: usize = 256;
pub const GPU_ROUTE_IQ2_M1_OFF_KL: usize = 512;
pub const GPU_ROUTE_IQ2_OFF_IND1: usize = 0;      // 16 * 128 = 2,048 B
pub const GPU_ROUTE_IQ2_OFF_IND2: usize = 2_048;  //  8 * 128 = 1,024 B
pub const GPU_ROUTE_IQ2_OFF_HMMA: usize = 3_072;  // 20 * 256 = 5,120 B
pub const GPU_ROUTE_IQ2_OFF_KL: usize = 8_192;    // 16 * 4   = 64 B

/// PR #26 Pillar 3B On-GPU Route Packer for Native `MXFP4` (`use_exact_moe`, `M ∈ 1..=6`, `top_k <= 6`):
/// - Reads `eids_in[0..M*top_k]` & `rw_in[0..M*top_k]` from VRAM, mirrors them in 1 coalesced burst to
///   `eids_sys_out` / `rw_sys_out`, looks up `T[epoch][layer_id][eid]` in VRAM, and packs ALL fixed-offset
///   `EXMOE-IDP4A` (`G1/G2/G4`), `W2-HMMA` (`ALL`), `SwiGLU`, `DnReduce`, and `k_loc` descriptors directly
///   in VRAM (`sc.slot_eids_rw`) in `~1.5–2.5 µs` — eliminating ALL 40 Gate flushes/step!
/// Param buffer (`c[0][0x160..0x198]`, 56 bytes):
///   `eids_in (u64), rw_in (u64), slot_tbl (u64), pack_out (u64), eids_sys_out (u64), rw_sys_out (u64), M (u32), top_k (u32)`.
/// Launch: `block = 32`, `grid = (1, 1, 1)`, `smem = 1024`, `regs = 48`.
pub fn emit_gpu_route_pack_exact_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_EIDS_IN: u16 = 0x160;
    const P_RW_IN: u16 = 0x168;
    const P_TBL: u16 = 0x170;
    const P_PACK: u16 = 0x178;
    const P_EIDS_SYS: u16 = 0x180;
    const P_RW_SYS: u16 = 0x188;
    const P_M: u16 = 0x190;
    const P_TOPK: u16 = 0x194;

    const R_VEC4: u8 = 0;    // 0..3 (4-aligned STG.E.128)
    const R_PAIR: u8 = 4;    // 4..5 (2-aligned STG.E.64)
    const R_PTR: u8 = 6;     // 6..7
    const R_PTR2: u8 = 8;    // 8..9
    const R_PTR3: u8 = 10;   // 10..11
    const R_LANE: u8 = 12;
    const R_M: u8 = 13;
    const R_TOPK: u8 = 14;
    const R_NTOT: u8 = 15;
    const R_MI: u8 = 16;
    const R_J: u8 = 17;
    const R_KL: u8 = 18;
    const R_NDST: u8 = 19;
    const R_DS: u8 = 20;
    const R_DS2: u8 = 21;
    const R_MYSLOT: u8 = 22;
    const R_CNT: u8 = 23;
    const R_POS: u8 = 24;
    const R_REM: u8 = 25;
    const R_TAKE: u8 = 26;
    const R_GI1: u8 = 27;
    const R_GI2: u8 = 28;
    const R_GI4: u8 = 29;
    const R_GIALL: u8 = 30;
    const R_DOFF: u8 = 31;
    const R_AOFF: u8 = 32;
    const R_R: u8 = 33;
    const R_T0: u8 = 34;
    const R_T1: u8 = 35;
    const R_T2: u8 = 36;
    const R_T3: u8 = 37;
    const R_U32MAX: u8 = 38;
    const R_FOUR: u8 = 39;
    const R_SIXTEEN: u8 = 40;
    const R_256: u8 = 41;

    const SM_SLOT: i32 = 0;
    const SM_RW: i32 = 160;
    const SM_OSLOT: i32 = 320;
    const SM_OTOK: i32 = 480;
    const SM_ODONE: i32 = 640;
    const SM_GTOK: i32 = 800;
    const SM_GDST: i32 = 864;

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.mov(R_M, Src::Cbuf(0, P_M), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P_TOPK), Ctrl::stall(1));
    a.mov(R_U32MAX, Src::Imm(0xFFFF_FFFF), Ctrl::stall(1));
    a.mov(R_FOUR, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_SIXTEEN, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_256, Src::Imm(256), Ctrl::stall(6));
    a.imad(R_NTOT, R_M, Src::Reg(R_TOPK), Src::Reg(RZ), false, Ctrl::stall(6).with_wait(1 << 0));

    // Step 1: All 32 lanes clear 102 descriptor headers (G1:36, G2:18, G4:12, ALL:36) + 36 sw_entries!
    a.mov(R_PAIR, Src::Reg(R_U32MAX), Ctrl::stall(1));
    a.mov(R_PAIR + 1, Src::Reg(RZ), Ctrl::stall(6));
    for base in [0u32, 32, 64, 96] {
        if base == 0 {
            a.mov(R_T0, Src::Reg(R_LANE), Ctrl::stall(6));
        } else {
            a.iadd3(R_T0, R_LANE, Src::Imm(base), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
        }
        a.isetp(0, IntCmp::Lt, false, R_T0, Src::Imm(102), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(R_PTR, R_T0, Src::Reg(R_256), Src::Cbuf(0, P_PACK), false, Ctrl::stall(8));
            a.stg_e(MemSize::B64, R_PTR, R_PAIR, 0, Ctrl::stall(1).with_rd(4));
            a.stg_e(MemSize::B32, R_PTR, RZ, 200, Ctrl::stall(5).with_rd(4));
        });
    }
    for base in [0u32, 32] {
        if base == 0 {
            a.mov(R_T0, Src::Reg(R_LANE), Ctrl::stall(6).with_wait(1 << 4));
        } else {
            a.iadd3(R_T0, R_LANE, Src::Imm(base), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
        }
        a.isetp(0, IntCmp::Lt, false, R_T0, Src::Imm(36), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.shf_l(R_T1, R_T0, Src::Imm(4), RZ, Ctrl::stall(6));
            a.iadd3(R_T1, R_T1, Src::Imm(GPU_ROUTE_EXACT_OFF_SW as u32), Src::Reg(RZ), None, Ctrl::stall(6));
            a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
            a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
            emit_add_u64_reg(a, R_PTR, R_PTR, R_T1, 1);
            a.stg_e(MemSize::B32, R_PTR, R_U32MAX, 0, Ctrl::stall(5).with_rd(4));
        });
    }

    // Step 2: All 32 lanes load eids/rw, mirror to coherent sysmem, lookup T_layer[eid], and stage to SMEM!
    for base in [0u32, 32] {
        if base == 0 {
            a.mov(R_T0, Src::Reg(R_LANE), Ctrl::stall(6).with_wait(1 << 4));
        } else {
            a.iadd3(R_T0, R_LANE, Src::Imm(base), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
        }
        a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NTOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(R_PTR, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_EIDS_IN), false, Ctrl::stall(1));
            a.imad_wide(R_PTR2, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_RW_IN), false, Ctrl::stall(8));
            a.ldg_e(MemSize::B32, R_T1, R_PTR, 0, Ctrl::stall(1).with_wr(0).with_rd(3));  // eid
            a.ldg_e(MemSize::B32, R_T2, R_PTR2, 0, Ctrl::stall(5).with_wr(1).with_rd(3)); // rw
            a.imad_wide(R_PTR, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_EIDS_SYS), false, Ctrl::stall(1).with_wait(1 << 3));
            a.imad_wide(R_PTR2, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_RW_SYS), false, Ctrl::stall(8));
            a.stg_e(MemSize::B32, R_PTR, R_T1, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
            a.stg_e(MemSize::B32, R_PTR2, R_T2, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
            a.imad_wide(R_PTR3, R_T1, Src::Reg(R_FOUR), Src::Cbuf(0, P_TBL), false, Ctrl::stall(8));
            a.ldg_e(MemSize::B32, R_T3, R_PTR3, 0, Ctrl::stall(5).with_wr(2).with_rd(3)); // slot (mutable T[epoch]!)
            a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(8).with_wait(1 << 3));
            a.sts(MemSize::B32, R_T0, R_T3, SM_SLOT, Ctrl::stall(1).with_wait(1 << 2).with_rd(4));
            a.sts(MemSize::B32, R_T0, R_T2, SM_RW,   Ctrl::stall(5).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Step 3: Lane 0 packs sw_entries, dn_entries, k_loc, and grouped G1/G2/G4/ALL descriptors!
    let lbl_exit = a.label();
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    a.mov(R_NDST, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MI, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_mi = a.label();
    let lbl_mi_done = a.label();
    a.bind(lbl_mi);
    a.isetp(0, IntCmp::Ge, false, R_MI, Src::Reg(R_M), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_mi_done, Ctrl::stall(5));

    a.mov(R_KL, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_j = a.label();
    let lbl_j_done = a.label();
    a.bind(lbl_j);
    a.isetp(0, IntCmp::Ge, false, R_J, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_j_done, Ctrl::stall(5));

    a.imad(R_T0, R_MI, Src::Reg(R_TOPK), Src::Reg(R_J), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_SLOT, Ctrl::stall(1).with_wr(0)); // slot
    a.lds(MemSize::B32, R_T2, R_T0, SM_RW,   Ctrl::stall(5).with_wr(0)); // rw
    a.isetp(1, IntCmp::Eq, false, R_T1, Src::Reg(R_U32MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_j_next = a.label();
    a.bra(Pred::p(1), lbl_j_next, Ctrl::stall(5));

    // Write sw_entries[next_dst] = [slot, mi, next_dst, 0]
    a.mov(R_VEC4,     Src::Reg(R_T1),   Ctrl::stall(1));
    a.mov(R_VEC4 + 1, Src::Reg(R_MI),   Ctrl::stall(1));
    a.mov(R_VEC4 + 2, Src::Reg(R_NDST), Ctrl::stall(1));
    a.mov(R_VEC4 + 3, Src::Reg(RZ),     Ctrl::stall(6));
    a.shf_l(R_T3, R_NDST, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Imm(GPU_ROUTE_EXACT_OFF_SW as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T3, 2);
    a.stg_e(MemSize::B128, R_PTR, R_VEC4, 0, Ctrl::stall(5).with_rd(4));

    // Write dn_entries[mi * top_k + kl] = [slot, next_dst, rw, 0]
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.mov(R_VEC4,     Src::Reg(R_T1),   Ctrl::stall(1));
    a.mov(R_VEC4 + 1, Src::Reg(R_NDST), Ctrl::stall(1));
    a.mov(R_VEC4 + 2, Src::Reg(R_T2),   Ctrl::stall(1));
    a.mov(R_VEC4 + 3, Src::Reg(RZ),     Ctrl::stall(6));
    a.imad(R_T3, R_MI, Src::Reg(R_TOPK), Src::Reg(R_KL), false, Ctrl::stall(6));
    a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Imm(GPU_ROUTE_EXACT_OFF_DN as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T3, 2);
    a.stg_e(MemSize::B128, R_PTR, R_VEC4, 0, Ctrl::stall(5).with_rd(4));

    // Save SM_OSLOT[next_dst], SM_OTOK[next_dst], SM_ODONE[next_dst] = 0
    a.shf_l(R_T3, R_NDST, Src::Imm(2), RZ, Ctrl::stall(8).with_wait(1 << 4));
    a.sts(MemSize::B32, R_T3, R_T1, SM_OSLOT, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T3, R_MI, SM_OTOK,  Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T3, RZ,   SM_ODONE, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_NDST, R_NDST, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_KL,   R_KL,   Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));

    a.bind(lbl_j_next);
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_j, Ctrl::stall(5));

    a.bind(lbl_j_done);
    a.shf_l(R_T3, R_MI, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Imm(GPU_ROUTE_EXACT_OFF_KL as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T3, 2);
    a.stg_e(MemSize::B32, R_PTR, R_KL, 0, Ctrl::stall(1).with_rd(4));
    a.iadd3(R_MI, R_MI, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_mi, Ctrl::stall(5));

    a.bind(lbl_mi_done);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Group occurrences `0..R_NDST` by matching `slot_id` into G1/G2/G4 AND ALL!
    a.mov(R_GI1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GI2, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GI4, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GIALL, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_DS, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_ds = a.label();
    a.bind(lbl_ds);
    a.isetp(0, IntCmp::Ge, false, R_DS, Src::Reg(R_NDST), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    a.shf_l(R_T0, R_DS, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_ODONE, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_MYSLOT, R_T0, SM_OSLOT, Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Ne, false, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_ds_next = a.label();
    a.bra(Pred::p(1), lbl_ds_next, Ctrl::stall(5));

    a.mov(R_CNT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_DS2, Src::Reg(R_DS), Ctrl::stall(6));
    let lbl_ds2 = a.label();
    let lbl_ds2_done = a.label();
    a.bind(lbl_ds2);
    a.isetp(0, IntCmp::Ge, false, R_DS2, Src::Reg(R_NDST), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_ds2_done, Ctrl::stall(5));
    a.shf_l(R_T0, R_DS2, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_ODONE, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_OSLOT, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, R_T0, SM_OTOK,  Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Eq, false, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.isetp(1, IntCmp::Eq, false, R_T2, Src::Reg(R_MYSLOT), Pred::p(1), PredOp::And, Ctrl::stall(13));
    let lbl_ds2_skip = a.label();
    a.bra(Pred::not_p(1), lbl_ds2_skip, Ctrl::stall(5));
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
    a.sts(MemSize::B32, R_T0, R_T1, SM_ODONE, Ctrl::stall(1).with_rd(4));
    a.shf_l(R_T2, R_CNT, Src::Imm(2), RZ, Ctrl::stall(8));
    a.sts(MemSize::B32, R_T2, R_T3,  SM_GTOK, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T2, R_DS2, SM_GDST, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_CNT, R_CNT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.bind(lbl_ds2_skip);
    a.iadd3(R_DS2, R_DS2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_ds2, Ctrl::stall(5));

    a.bind(lbl_ds2_done);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.mov(R_POS, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_REM, Src::Reg(R_CNT), Ctrl::stall(6));

    let lbl_chunk = a.label();
    a.bind(lbl_chunk);
    a.isetp(0, IntCmp::Eq, false, R_REM, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_ds_next, Ctrl::stall(5));

    // take = min(rem, 4) (matches `if rem >= 3 { min(rem, 4) } else { rem }` for all rem >= 1!)
    a.isetp(1, IntCmp::Gt, false, R_REM, Src::Reg(R_FOUR), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_TAKE, R_FOUR, Src::Reg(R_REM), Pred::p(1), Ctrl::stall(6));

    // Select bucket offset (G1 / G2 / G4) + increment bucket counter
    let lbl_chk2 = a.label();
    let lbl_chk4 = a.label();
    let lbl_have_off = a.label();
    a.isetp(1, IntCmp::Eq, false, R_TAKE, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_chk2, Ctrl::stall(5));
    a.shf_l(R_DOFF, R_GI1, Src::Imm(8), RZ, Ctrl::stall(1));
    a.iadd3(R_GI1, R_GI1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_have_off, Ctrl::stall(5));

    a.bind(lbl_chk2);
    a.isetp(1, IntCmp::Eq, false, R_TAKE, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_chk4, Ctrl::stall(5));
    a.shf_l(R_DOFF, R_GI2, Src::Imm(8), RZ, Ctrl::stall(6));
    a.iadd3(R_DOFF, R_DOFF, Src::Imm(GPU_ROUTE_EXACT_OFF_G2 as u32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_GI2, R_GI2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_have_off, Ctrl::stall(5));

    a.bind(lbl_chk4);
    a.shf_l(R_DOFF, R_GI4, Src::Imm(8), RZ, Ctrl::stall(6));
    a.iadd3(R_DOFF, R_DOFF, Src::Imm(GPU_ROUTE_EXACT_OFF_G4 as u32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_GI4, R_GI4, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));

    a.bind(lbl_have_off);
    a.shf_l(R_AOFF, R_GIALL, Src::Imm(8), RZ, Ctrl::stall(6));
    a.iadd3(R_AOFF, R_AOFF, Src::Imm(GPU_ROUTE_EXACT_OFF_ALL as u32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_GIALL, R_GIALL, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));

    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR2, R_PTR, R_AOFF, 2);
    emit_add_u64_reg(&mut a, R_PTR,  R_PTR, R_DOFF, 2);
    a.mov(R_PAIR, Src::Reg(R_MYSLOT), Ctrl::stall(1));
    a.mov(R_PAIR + 1, Src::Reg(R_TAKE), Ctrl::stall(6));
    a.stg_e(MemSize::B64, R_PTR,  R_PAIR, 0, Ctrl::stall(1).with_rd(4));
    a.stg_e(MemSize::B64, R_PTR2, R_PAIR, 0, Ctrl::stall(1).with_rd(4));

    a.mov(R_R, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_r = a.label();
    let lbl_r_done = a.label();
    a.bind(lbl_r);
    a.isetp(0, IntCmp::Ge, false, R_R, Src::Reg(R_TAKE), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_r_done, Ctrl::stall(5));
    a.iadd3(R_T0, R_POS, Src::Reg(R_R), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_GTOK, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_GDST, Ctrl::stall(5).with_wr(0));
    a.shf_l(R_T3, R_R, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR3, R_PTR, R_T3, 2);
    a.stg_e(MemSize::B32, R_PTR3, R_T1, 8,  Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR3, R_T2, 72, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    emit_add_u64_reg(&mut a, R_PTR3, R_PTR2, R_T3, 2);
    a.stg_e(MemSize::B32, R_PTR3, R_T1, 8,  Ctrl::stall(1).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR3, R_T2, 72, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_R, R_R, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.bra(Pred::TRUE, lbl_r, Ctrl::stall(5));

    a.bind(lbl_r_done);
    a.iadd3(R_POS, R_POS, Src::Reg(R_TAKE), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_T0, R_TAKE, Src::Reg(R_U32MAX), RZ, 0x3C, Ctrl::stall(6)); // ~take
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6)); // -take
    a.iadd3(R_REM, R_REM, Src::Reg(R_T0), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_chunk, Ctrl::stall(5));

    a.bind(lbl_ds_next);
    a.iadd3(R_DS, R_DS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_ds, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gpu_route_pack_exact_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 1024,
        block_x: 32,
    }
}

/// PR #26 Pillar 3B On-GPU Route Packer for `IQ2_XXS` (`Q2` `Maya-S`, `M ∈ 1..=6`, `top_k <= 6`):
/// - `M == 1`: packs `slot_eids[0..6]` (unused = `u32::MAX`) at `+0`, `slot_rw[0..6]` at `+256`, `k_loc` at `+512`.
/// - `M ∈ 2..=6`: packs fixed-offset `IND1` (cap 16, `+0`), `IND2` (cap 8, `+2048`), `HMMA` (cap 20, `+3072`),
///   and `k_loc[0..M]` (`+8192`) directly in VRAM `sc.slot_eids_rw`, plus coherent sysmem mirror of `eids/rw`!
/// Identical 56-byte param ABI to `emit_gpu_route_pack_exact_sm70`.
/// Launch: `block = 32`, `grid = (1, 1, 1)`, `smem = 1280`, `regs = 48`.
pub fn emit_gpu_route_pack_iq2_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_EIDS_IN: u16 = 0x160;
    const P_RW_IN: u16 = 0x168;
    const P_TBL: u16 = 0x170;
    const P_PACK: u16 = 0x178;
    const P_EIDS_SYS: u16 = 0x180;
    const P_RW_SYS: u16 = 0x188;
    const P_M: u16 = 0x190;
    const P_TOPK: u16 = 0x194;

    const R_PAIR: u8 = 0;    // 0..1 (2-aligned STG.E.64)
    const R_PTR: u8 = 2;     // 2..3
    const R_PTR2: u8 = 4;    // 4..5
    const R_PTR3: u8 = 6;    // 6..7
    const R_LANE: u8 = 8;
    const R_M: u8 = 9;
    const R_TOPK: u8 = 10;
    const R_NTOT: u8 = 11;
    const R_MI: u8 = 12;
    const R_J: u8 = 13;
    const R_KL: u8 = 14;
    const R_NDST: u8 = 15;
    const R_DS: u8 = 16;
    const R_DS2: u8 = 17;
    const R_MYSLOT: u8 = 18;
    const R_CNT: u8 = 19;
    const R_GI1: u8 = 20;
    const R_GI2: u8 = 21;
    const R_GH: u8 = 22;
    const R_DOFF: u8 = 23;
    const R_R: u8 = 24;
    const R_T0: u8 = 25;
    const R_T1: u8 = 26;
    const R_T2: u8 = 27;
    const R_T3: u8 = 28;
    const R_T4: u8 = 29;
    const R_U32MAX: u8 = 30;
    const R_FOUR: u8 = 31;
    const R_128: u8 = 32;
    const R_256: u8 = 33;

    const SM_SLOT: i32 = 0;
    const SM_RW: i32 = 160;
    const SM_OSLOT: i32 = 320;
    const SM_OTOK: i32 = 480;
    const SM_ODST: i32 = 640;
    const SM_ORW: i32 = 800;
    const SM_ODONE: i32 = 960;
    const SM_GTOK: i32 = 1120;
    const SM_GDST: i32 = 1152;
    const SM_GRW: i32 = 1184;

    a.shfl_war();
    a.s2r(R_LANE, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.mov(R_M, Src::Cbuf(0, P_M), Ctrl::stall(1));
    a.mov(R_TOPK, Src::Cbuf(0, P_TOPK), Ctrl::stall(1));
    a.mov(R_U32MAX, Src::Imm(0xFFFF_FFFF), Ctrl::stall(1));
    a.mov(R_FOUR, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_128, Src::Imm(128), Ctrl::stall(1));
    a.mov(R_256, Src::Imm(256), Ctrl::stall(6));
    a.imad(R_NTOT, R_M, Src::Reg(R_TOPK), Src::Reg(RZ), false, Ctrl::stall(6).with_wait(1 << 0));

    // Step 1: All 32 lanes load eids/rw, mirror to sysmem, lookup T_layer[eid], stage to SMEM!
    for base in [0u32, 32] {
        if base == 0 {
            a.mov(R_T0, Src::Reg(R_LANE), Ctrl::stall(6));
        } else {
            a.iadd3(R_T0, R_LANE, Src::Imm(base), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
        }
        a.isetp(0, IntCmp::Lt, false, R_T0, Src::Reg(R_NTOT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(0), |a| {
            a.imad_wide(R_PTR,  R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_EIDS_IN), false, Ctrl::stall(1));
            a.imad_wide(R_PTR2, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_RW_IN),   false, Ctrl::stall(8));
            a.ldg_e(MemSize::B32, R_T1, R_PTR,  0, Ctrl::stall(1).with_wr(0).with_rd(3));
            a.ldg_e(MemSize::B32, R_T2, R_PTR2, 0, Ctrl::stall(5).with_wr(1).with_rd(3));
            a.imad_wide(R_PTR,  R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_EIDS_SYS), false, Ctrl::stall(1).with_wait(1 << 3));
            a.imad_wide(R_PTR2, R_T0, Src::Reg(R_FOUR), Src::Cbuf(0, P_RW_SYS),   false, Ctrl::stall(8));
            a.stg_e(MemSize::B32, R_PTR,  R_T1, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
            a.stg_e(MemSize::B32, R_PTR2, R_T2, 0, Ctrl::stall(1).with_wait(1 << 1).with_rd(4));
            a.imad_wide(R_PTR3, R_T1, Src::Reg(R_FOUR), Src::Cbuf(0, P_TBL), false, Ctrl::stall(8));
            a.ldg_e(MemSize::B32, R_T3, R_PTR3, 0, Ctrl::stall(5).with_wr(2).with_rd(3)); // mutable T[epoch]!
            a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(8).with_wait(1 << 3));
            a.sts(MemSize::B32, R_T0, R_T3, SM_SLOT, Ctrl::stall(1).with_wait(1 << 2).with_rd(4));
            a.sts(MemSize::B32, R_T0, R_T2, SM_RW,   Ctrl::stall(5).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Step 2: Parallel clear of fixed headers (M==1: 6 u32 eids; M>1: 24 ind128 + 20 hmma256)!
    a.isetp(2, IntCmp::Eq, false, R_M, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_clr_mgt1 = a.label();
    let lbl_clr_done = a.label();
    a.bra(Pred::not_p(2), lbl_clr_mgt1, Ctrl::stall(5));
    a.isetp(0, IntCmp::Lt, false, R_LANE, Src::Imm(6), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.imad_wide(R_PTR, R_LANE, Src::Reg(R_FOUR), Src::Cbuf(0, P_PACK), false, Ctrl::stall(8));
        a.stg_e(MemSize::B32, R_PTR, R_U32MAX, 0, Ctrl::stall(5).with_rd(4));
    });
    a.bra(Pred::TRUE, lbl_clr_done, Ctrl::stall(5));

    a.bind(lbl_clr_mgt1);
    a.mov(R_PAIR, Src::Reg(R_U32MAX), Ctrl::stall(1));
    a.mov(R_PAIR + 1, Src::Reg(RZ), Ctrl::stall(6));
    // Clear 24 IND descriptors (16 IND1 + 8 IND2, stride 128 B)
    a.isetp(0, IntCmp::Lt, false, R_LANE, Src::Imm(24), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.imad_wide(R_PTR, R_LANE, Src::Reg(R_128), Src::Cbuf(0, P_PACK), false, Ctrl::stall(8));
        a.stg_e(MemSize::B32, R_PTR, R_U32MAX, 0, Ctrl::stall(5).with_rd(4));
    });
    // Clear 20 HMMA descriptors at `+3072`, stride 256 B (`[u32::MAX, 0]`)
    a.isetp(0, IntCmp::Lt, false, R_LANE, Src::Imm(20), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 4));
    a.guarded(Pred::p(0), |a| {
        a.shf_l(R_T0, R_LANE, Src::Imm(8), RZ, Ctrl::stall(6));
        a.iadd3(R_T0, R_T0, Src::Imm(GPU_ROUTE_IQ2_OFF_HMMA as u32), Src::Reg(RZ), None, Ctrl::stall(6));
        a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
        a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
        emit_add_u64_reg(a, R_PTR, R_PTR, R_T0, 1);
        a.stg_e(MemSize::B64, R_PTR, R_PAIR, 0, Ctrl::stall(5).with_rd(4));
    });

    a.bind(lbl_clr_done);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    // Step 3: Lane 0 packs!
    let lbl_exit = a.label();
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    let lbl_pack_mgt1 = a.label();
    a.bra(Pred::not_p(2), lbl_pack_mgt1, Ctrl::stall(5));

    // --- M == 1 fast pack: `slot_eids[0..kl]` (+0), `slot_rw[0..kl]` (+256), `k_loc` (+512) ---
    a.mov(R_KL, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_m1 = a.label();
    let lbl_m1_done = a.label();
    a.bind(lbl_m1);
    a.isetp(0, IntCmp::Ge, false, R_J, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_m1_done, Ctrl::stall(5));
    a.shf_l(R_T0, R_J, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_SLOT, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_RW,   Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Eq, false, R_T1, Src::Reg(R_U32MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_m1_skip = a.label();
    a.bra(Pred::p(1), lbl_m1_skip, Ctrl::stall(5));
    a.imad_wide(R_PTR, R_KL, Src::Reg(R_FOUR), Src::Cbuf(0, P_PACK), false, Ctrl::stall(8));
    a.stg_e(MemSize::B32, R_PTR, R_T1, 0,   Ctrl::stall(1).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR, R_T2, 256, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_KL, R_KL, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.bind(lbl_m1_skip);
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_m1, Ctrl::stall(5));

    a.bind(lbl_m1_done);
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PTR, R_KL, GPU_ROUTE_IQ2_M1_OFF_KL as i32, Ctrl::stall(5).with_rd(4));
    a.bra(Pred::TRUE, lbl_exit, Ctrl::stall(5));

    // --- M >= 2 pack: collect occurrences + write k_loc[0..M] + group into IND1/IND2/HMMA ---
    a.bind(lbl_pack_mgt1);
    a.mov(R_NDST, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_MI, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_mi = a.label();
    let lbl_mi_done = a.label();
    a.bind(lbl_mi);
    a.isetp(0, IntCmp::Ge, false, R_MI, Src::Reg(R_M), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_mi_done, Ctrl::stall(5));
    a.mov(R_KL, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_j = a.label();
    let lbl_j_done = a.label();
    a.bind(lbl_j);
    a.isetp(0, IntCmp::Ge, false, R_J, Src::Reg(R_TOPK), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_j_done, Ctrl::stall(5));
    a.imad(R_T0, R_MI, Src::Reg(R_TOPK), Src::Reg(R_J), false, Ctrl::stall(6));
    a.shf_l(R_T0, R_T0, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_SLOT, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_RW,   Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Eq, false, R_T1, Src::Reg(R_U32MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_j_next = a.label();
    a.bra(Pred::p(1), lbl_j_next, Ctrl::stall(5));
    a.imad(R_T3, R_MI, Src::Reg(R_TOPK), Src::Reg(R_KL), false, Ctrl::stall(6)); // dst_slot = mi*top_k + kl
    a.shf_l(R_T4, R_NDST, Src::Imm(2), RZ, Ctrl::stall(8));
    a.sts(MemSize::B32, R_T4, R_T1, SM_OSLOT, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T4, R_MI, SM_OTOK,  Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T4, R_T3, SM_ODST,  Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T4, R_T2, SM_ORW,   Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T4, RZ,   SM_ODONE, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_NDST, R_NDST, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1).with_wait(1 << 4));
    a.iadd3(R_KL,   R_KL,   Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bind(lbl_j_next);
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_j, Ctrl::stall(5));

    a.bind(lbl_j_done);
    a.shf_l(R_T3, R_MI, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Imm(GPU_ROUTE_IQ2_OFF_KL as u32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_T3, 2);
    a.stg_e(MemSize::B32, R_PTR, R_KL, 0, Ctrl::stall(1).with_rd(4));
    a.iadd3(R_MI, R_MI, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_mi, Ctrl::stall(5));

    a.bind(lbl_mi_done);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Group `0..R_NDST` by matching `slot_id` into IND1 (16), IND2 (8), or HMMA (20)!
    a.mov(R_GI1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GI2, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_GH,  Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_DS,  Src::Reg(RZ), Ctrl::stall(6));
    let lbl_ds = a.label();
    a.bind(lbl_ds);
    a.isetp(0, IntCmp::Ge, false, R_DS, Src::Reg(R_NDST), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));
    a.shf_l(R_T0, R_DS, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_ODONE, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_MYSLOT, R_T0, SM_OSLOT, Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Ne, false, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_ds_next = a.label();
    a.bra(Pred::p(1), lbl_ds_next, Ctrl::stall(5));

    a.mov(R_CNT, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_DS2, Src::Reg(R_DS), Ctrl::stall(6));
    let lbl_ds2 = a.label();
    let lbl_ds2_done = a.label();
    a.bind(lbl_ds2);
    a.isetp(0, IntCmp::Ge, false, R_DS2, Src::Reg(R_NDST), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_ds2_done, Ctrl::stall(5));
    a.shf_l(R_T0, R_DS2, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_ODONE, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_OSLOT, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, R_T0, SM_OTOK,  Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T4, R_T0, SM_ODST,  Ctrl::stall(5).with_wr(0));
    a.isetp(1, IntCmp::Eq, false, R_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    a.isetp(1, IntCmp::Eq, false, R_T2, Src::Reg(R_MYSLOT), Pred::p(1), PredOp::And, Ctrl::stall(13));
    let lbl_ds2_skip = a.label();
    a.bra(Pred::not_p(1), lbl_ds2_skip, Ctrl::stall(5));
    a.lds(MemSize::B32, R_T2, R_T0, SM_ORW, Ctrl::stall(5).with_wr(1));
    a.mov(R_T1, Src::Imm(1), Ctrl::stall(6));
    a.sts(MemSize::B32, R_T0, R_T1, SM_ODONE, Ctrl::stall(5).with_rd(4));
    a.shf_l(R_T0, R_CNT, Src::Imm(2), RZ, Ctrl::stall(8).with_wait(1 << 4));
    a.sts(MemSize::B32, R_T0, R_T3, SM_GTOK, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T0, R_T4, SM_GDST, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B32, R_T0, R_T2, SM_GRW,  Ctrl::stall(5).with_wait(1 << 1).with_rd(4));
    a.iadd3(R_CNT, R_CNT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.bind(lbl_ds2_skip);
    a.iadd3(R_DS2, R_DS2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_ds2, Ctrl::stall(5));

    a.bind(lbl_ds2_done);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));

    // Route group: `cnt==1 && gi1<16` -> IND1, `cnt==2 && gi2<8` -> IND2, else -> HMMA!
    let lbl_try_ind2 = a.label();
    let lbl_do_hmma = a.label();
    let lbl_write_ind = a.label();
    a.isetp(1, IntCmp::Eq, false, R_CNT, Src::Imm(1), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Lt, false, R_GI1, Src::Imm(16), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_try_ind2, Ctrl::stall(5));
    a.shf_l(R_DOFF, R_GI1, Src::Imm(7), RZ, Ctrl::stall(1));
    a.iadd3(R_GI1, R_GI1, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_write_ind, Ctrl::stall(5));

    a.bind(lbl_try_ind2);
    a.isetp(1, IntCmp::Eq, false, R_CNT, Src::Imm(2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Lt, false, R_GI2, Src::Imm(8), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(1), lbl_do_hmma, Ctrl::stall(5));
    a.shf_l(R_DOFF, R_GI2, Src::Imm(7), RZ, Ctrl::stall(6));
    a.iadd3(R_DOFF, R_DOFF, Src::Imm(GPU_ROUTE_IQ2_OFF_IND2 as u32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_GI2, R_GI2, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));

    // Write 128B IND descriptor (`slot_id` +0, `tok[r]` +4+4r, `dst[r]` +28+4r, `rw[r]` +52+4r)
    a.bind(lbl_write_ind);
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_DOFF, 2);
    a.stg_e(MemSize::B32, R_PTR, R_MYSLOT, 0, Ctrl::stall(1).with_rd(4));
    a.mov(R_R, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_ri = a.label();
    a.bind(lbl_ri);
    a.isetp(0, IntCmp::Ge, false, R_R, Src::Reg(R_CNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_ds_next, Ctrl::stall(5));
    a.shf_l(R_T0, R_R, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_GTOK, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_GDST, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, R_T0, SM_GRW,  Ctrl::stall(5).with_wr(0));
    emit_add_u64_reg(&mut a, R_PTR2, R_PTR, R_T0, 2);
    a.stg_e(MemSize::B32, R_PTR2, R_T1, 4,  Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR2, R_T2, 28, Ctrl::stall(1).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR2, R_T3, 52, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_R, R_R, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.bra(Pred::TRUE, lbl_ri, Ctrl::stall(5));

    // Write 256B HMMA descriptor (`[slot_id, cnt]` +0, `tok[r]` +8+4r, `dst[r]` +72+4r, `rw[r]` +136+4r)
    a.bind(lbl_do_hmma);
    a.shf_l(R_DOFF, R_GH, Src::Imm(8), RZ, Ctrl::stall(6));
    a.iadd3(R_DOFF, R_DOFF, Src::Imm(GPU_ROUTE_IQ2_OFF_HMMA as u32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_GH, R_GH, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_PACK), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_PACK + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_PTR, R_PTR, R_DOFF, 2);
    a.mov(R_PAIR, Src::Reg(R_MYSLOT), Ctrl::stall(1));
    a.mov(R_PAIR + 1, Src::Reg(R_CNT), Ctrl::stall(6));
    a.stg_e(MemSize::B64, R_PTR, R_PAIR, 0, Ctrl::stall(5).with_rd(4));
    a.mov(R_R, Src::Reg(RZ), Ctrl::stall(6).with_wait(1 << 4));
    let lbl_rh = a.label();
    a.bind(lbl_rh);
    a.isetp(0, IntCmp::Ge, false, R_R, Src::Reg(R_CNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_ds_next, Ctrl::stall(5));
    a.shf_l(R_T0, R_R, Src::Imm(2), RZ, Ctrl::stall(8));
    a.lds(MemSize::B32, R_T1, R_T0, SM_GTOK, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T2, R_T0, SM_GDST, Ctrl::stall(1).with_wr(0));
    a.lds(MemSize::B32, R_T3, R_T0, SM_GRW,  Ctrl::stall(5).with_wr(0));
    emit_add_u64_reg(&mut a, R_PTR2, R_PTR, R_T0, 2);
    a.stg_e(MemSize::B32, R_PTR2, R_T1, 8,   Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR2, R_T2, 72,  Ctrl::stall(1).with_rd(4));
    a.stg_e(MemSize::B32, R_PTR2, R_T3, 136, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_R, R_R, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 4));
    a.bra(Pred::TRUE, lbl_rh, Ctrl::stall(5));

    a.bind(lbl_ds_next);
    a.iadd3(R_DS, R_DS, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_ds, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gpu_route_pack_iq2_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 1280,
        block_x: 32,
    }
}

/// PR #36 Pillar 1: Pure-Rust Volta `sm_70` Bit-Exact Pairwise-Tree FP32 4-Input Sum!
/// Computes `(s0 + s1) + (s2 + s3)` using `LDG.E.128.SYS` -> `STG.E.128.SYS` (`4 × FP32`/thread),
/// **100% BIT-FOR-BIT IDENTICAL** (`0 ULP`) to CPU pairwise `sum4_f32`!
/// Param buffer (`c[0][0x160..0x18C]`, 44 bytes):
///   `0x160: dst_va (u64)`, `0x168: src0_va (u64)`, `0x170: src1_va (u64)`,
///   `0x178: src2_va (u64)`, `0x180: src3_va (u64)`, `0x188: n_vec4 (u32 = n_f32 / 4)`.
/// Launch: `block = 256`, `grid = ((n_vec4 + 255) / 256, 1, 1)`, `regs = 32`, `smem = 0`.
pub fn emit_gpu_ar_f32_reduce4_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const PR_DST: u16 = 0x160;
    const PR_S0: u16 = 0x168;
    const PR_S1: u16 = 0x170;
    const PR_S2: u16 = 0x178;
    const PR_S3: u16 = 0x180;
    const PR_NVEC4: u16 = 0x188;

    const R_A0: u8 = 0;    // R0..R3   (4-aligned LDG/STG.E.128)
    const R_B0: u8 = 4;    // R4..R7   (4-aligned LDG.E.128)
    const R_C0: u8 = 8;    // R8..R11  (4-aligned LDG.E.128)
    const R_PDST: u8 = 12; // 12..13
    const R_PS0: u8 = 14;  // 14..15
    const R_PS1: u8 = 16;  // 16..17
    const R_PS2: u8 = 18;  // 18..19
    const R_PS3: u8 = 20;  // 20..21
    const R_TID: u8 = 22;
    const R_IDX: u8 = 23;
    const R_16: u8 = 24;   // peak GPR = R24 <= 29 (regs=32, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_IDX, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_16, Src::Imm(16), Ctrl::stall(6));
    a.lea(R_IDX, R_IDX, Src::Reg(R_TID), 8, None, Ctrl::stall(6).with_wait(0b11));
    a.isetp(0, IntCmp::Lt, false, R_IDX, Src::Cbuf(0, PR_NVEC4), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    a.imad_wide(R_PDST, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_DST), false, Ctrl::stall(1));
    a.imad_wide(R_PS0, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S0), false, Ctrl::stall(1));
    a.imad_wide(R_PS1, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S1), false, Ctrl::stall(1));
    a.imad_wide(R_PS2, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S2), false, Ctrl::stall(1));
    a.imad_wide(R_PS3, R_IDX, Src::Reg(R_16), Src::Cbuf(0, PR_S3), false, Ctrl::stall(6));

    // Overlap loads: (s0, s1) on bar 0, s3 on bar 1
    a.ldg_e(MemSize::B128, R_A0, R_PS0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_B0, R_PS1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e(MemSize::B128, R_C0, R_PS3, 0, Ctrl::stall(5).with_wr(1));

    // A = s0 + s1
    for j in 0u8..4u8 {
        let w = if j == 0 { 1 << 0 } else { 0 };
        a.fadd(R_A0 + j, R_A0 + j, Src::Reg(R_B0 + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
    }
    // Load s2 into B0 on bar 2
    a.ldg_e(MemSize::B128, R_B0, R_PS2, 0, Ctrl::stall(5).with_wr(2));
    // B = s2 + s3
    for j in 0u8..4u8 {
        let w = if j == 0 { (1 << 1) | (1 << 2) } else { 0 };
        a.fadd(R_B0 + j, R_B0 + j, Src::Reg(R_C0 + j), Ctrl::stall(if j == 3 { 6 } else { 1 }).with_wait(w));
    }
    // A = (s0 + s1) + (s2 + s3)
    for j in 0u8..4u8 {
        a.fadd(R_A0 + j, R_A0 + j, Src::Reg(R_B0 + j), Ctrl::stall(if j == 3 { 6 } else { 1 }));
    }
    a.stg_e(MemSize::B128, R_PDST, R_A0, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gpu_ar_f32_reduce4_sm70".to_string(),
        code: a.finish(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// PR #36 Pillar 3: Volta `%globaltimer` (`SR_GLOBALTIMERLO = 0x52`) Entry/Exit Stamp Kernel!
/// Measures exact hardware inter-kernel front-end launch gaps (`t_enter[i+1] - t_exit[i]` in ns)
/// to quantify `SEND_PCAS + WFI` vs `DoubleBufferedPushbuf + DEPENDENT_QMD` directly on GV100 silicon!
/// Param buffer (`c[0][0x160..0x16C]`, 12 bytes):
///   `0x160: out_va (u64, 16-byte aligned [t_enter: u64, t_exit: u64])`,
///   `0x168: work_iters (u32, optional dependent ALU delay loop; 0 = pure launch-gap probe)`.
/// Launch: `block = 32`, `grid = (1, 1, 1)`, `regs = 16`, `smem = 0`.
pub fn emit_globaltimer_stamp_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_OUT_LO: u16 = 0x160;
    const P_OUT_HI: u16 = 0x164;
    const P_ITERS: u16 = 0x168;

    const R_TID: u8 = 0;
    const R_ITERS: u8 = 1;
    const R_PTR: u8 = 2;  // 2..3 (even 64-bit addr)
    const R_T0: u8 = 4;   // 4..5 (even, 4-aligned start of [t_enter, t_exit] STG.E.128!)
    const R_T1: u8 = 6;   // 6..7 (even)
    const R_ACC: u8 = 8;  // peak GPR = R8 <= 13 (regs=16, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_done = a.label();
    a.bra(Pred::not_p(0), lbl_done, Ctrl::stall(5));

    // Entry %globaltimer timestamp (nanoseconds, 64-bit)
    a.cs2r_64(R_T0, SR_GLOBALTIMERLO, Ctrl::stall(6));
    a.mov(R_PTR, Src::Cbuf(0, P_OUT_LO), Ctrl::stall(1));
    a.mov(R_PTR + 1, Src::Cbuf(0, P_OUT_HI), Ctrl::stall(1));
    a.mov(R_ITERS, Src::Cbuf(0, P_ITERS), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(6));

    let lbl_loop = a.label();
    let lbl_after = a.label();
    a.isetp(0, IntCmp::Eq, false, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_after, Ctrl::stall(5));
    a.bind(lbl_loop);
    a.iadd3(R_ACC, R_ACC, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(4));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ne, false, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));
    a.bind(lbl_after);

    // Exit %globaltimer timestamp
    a.cs2r_64(R_T1, SR_GLOBALTIMERLO, Ctrl::stall(6));
    a.stg_e(MemSize::B128, R_PTR, R_T0, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_globaltimer_stamp_sm70".to_string(),
        code: a.finish(),
        regs: 16,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// PR #36 Pillar 1: Bounded On-GPU `%globaltimer` Watchdog Semaphore Poll Kernel!
/// Polls `LDG.E.32.SYS [sem_va]` until circular `(cur - target) as i32 >= 0` or `elapsed_ns >= timeout_ns`,
/// storing `0` (OK) or `1` (TIMEOUT) to `[status_va]` (`STG.E.32.SYS`) so no diagnostic or fallback wait can hang!
/// Param buffer (`c[0][0x160..0x180]`, 32 bytes):
///   `0x160: sem_va (u64)`, `0x168: status_va (u64)`, `0x170: target (u32)`,
///   `0x174: _pad (u32)`, `0x178: timeout_ns (u64)`.
/// Launch: `block = 32`, `grid = (1, 1, 1)`, `regs = 24`, `smem = 0`.
pub fn emit_gpu_ar_sem_poll_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();
    const P_SEM_LO: u16 = 0x160;
    const P_SEM_HI: u16 = 0x164;
    const P_STAT_LO: u16 = 0x168;
    const P_STAT_HI: u16 = 0x16C;
    const P_TGT: u16 = 0x170;
    const P_TO_LO: u16 = 0x178;
    const P_TO_HI: u16 = 0x17C;

    const R_TID: u8 = 0;
    const R_NTGT: u8 = 1;  // -target (for circular cur + (-target) >= 0)
    const R_PSEM: u8 = 2;  // 2..3
    const R_PSTAT: u8 = 4; // 4..5
    const R_T0: u8 = 6;    // 6..7 (negated -t0 for 64-bit elapsed = t1 + (-t0)!)
    const R_T1: u8 = 8;    // 8..9
    const R_ELAP: u8 = 10; // 10..11
    const R_CUR: u8 = 12;
    const R_DIFF: u8 = 13;
    const R_TO_LO: u8 = 14;
    const R_TO_HI: u8 = 15;
    const R_RES: u8 = 16;  // peak GPR = R16 <= 21 (regs=24, Volta top-2 reserved!)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(5).with_wr(0));
    a.isetp(0, IntCmp::Eq, false, R_TID, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 0));
    let lbl_exit = a.label();
    a.bra(Pred::not_p(0), lbl_exit, Ctrl::stall(5));

    a.mov(R_PSEM, Src::Cbuf(0, P_SEM_LO), Ctrl::stall(1));
    a.mov(R_PSEM + 1, Src::Cbuf(0, P_SEM_HI), Ctrl::stall(1));
    a.mov(R_PSTAT, Src::Cbuf(0, P_STAT_LO), Ctrl::stall(1));
    a.mov(R_PSTAT + 1, Src::Cbuf(0, P_STAT_HI), Ctrl::stall(1));
    a.mov(R_TO_LO, Src::Cbuf(0, P_TO_LO), Ctrl::stall(1));
    a.mov(R_TO_HI, Src::Cbuf(0, P_TO_HI), Ctrl::stall(1));
    a.mov(R_NTGT, Src::Cbuf(0, P_TGT), Ctrl::stall(6));
    // R_NTGT = -target = (~target) + 1
    a.lop3(R_NTGT, R_NTGT, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_NTGT, R_NTGT, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(1));
    // Read start timer and precompute -t0 in R_T0[0..2]
    a.cs2r_64(R_T0, SR_GLOBALTIMERLO, Ctrl::stall(6));
    a.lop3(R_T0, R_T0, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(1));
    a.lop3(R_T0 + 1, R_T0 + 1, Src::Reg(RZ), RZ, 0x0F, Ctrl::stall(6));
    a.iadd3(R_T0, R_T0, Src::Imm(1), Src::Reg(RZ), Some(0), Ctrl::stall(6));
    a.iadd3_x(R_T0 + 1, R_T0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(0), Ctrl::stall(6));

    let lbl_poll = a.label();
    let lbl_store = a.label();
    a.bind(lbl_poll);
    a.ldg_e(MemSize::B32, R_CUR, R_PSEM, 0, Ctrl::stall(5).with_wr(0));
    a.iadd3(R_DIFF, R_CUR, Src::Reg(R_NTGT), Src::Reg(RZ), None, Ctrl::stall(6).with_wait(1 << 0));
    a.isetp(0, IntCmp::Ge, true, R_DIFF, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.mov(R_RES, Src::Reg(RZ), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));

    // Check %globaltimer watchdog: elapsed = t1 + (-t0) >= timeout_ns
    a.cs2r_64(R_T1, SR_GLOBALTIMERLO, Ctrl::stall(6));
    a.iadd3(R_ELAP, R_T1, Src::Reg(R_T0), Src::Reg(RZ), Some(1), Ctrl::stall(6));
    a.iadd3_x(R_ELAP + 1, R_T1 + 1, Src::Reg(R_T0 + 1), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    // elapsed >= timeout <=> (elap_hi > to_hi) || (elap_hi == to_hi && elap_lo >= to_lo)
    a.isetp(0, IntCmp::Gt, false, R_ELAP + 1, Src::Reg(R_TO_HI), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Eq, false, R_ELAP + 1, Src::Reg(R_TO_HI), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.isetp(1, IntCmp::Ge, false, R_ELAP, Src::Reg(R_TO_LO), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.isetp(0, IntCmp::Ne, false, RZ, Src::Reg(RZ), Pred::p(0), PredOp::Or, Ctrl::stall(1)); // noop keep P0
    // Combine P0 = P0 | P1 via SEL into R_RES
    a.mov(R_RES, Src::Imm(1), Ctrl::stall(1));
    a.bra(Pred::p(0), lbl_store, Ctrl::stall(5));
    a.bra(Pred::p(1), lbl_store, Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_poll, Ctrl::stall(5));

    a.bind(lbl_store);
    a.stg_e(MemSize::B32, R_PSTAT, R_RES, 0, Ctrl::stall(5));

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_gpu_ar_sem_poll_sm70".to_string(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}
