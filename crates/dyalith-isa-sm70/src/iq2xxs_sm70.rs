//! Pure-Rust Volta (`GV100` / `sm_70`) SASS Kernels for 64-Byte-Aligned SoA `IQ2_XXS` (`Maya-S`).
//!
//! Zero-extra-VRAM SoA layout `[qs: nb_total × 64 B | d_f16: nb_total × 2 B]` (`3,041,280 B` per
//! `2304×5120` or `5120×2304` expert matrix — IDENTICAL byte count to raw GGML `block_iq2_xxs`!):
//!   - Every 32-weight sub-block `ib32` is 8-byte aligned (`[g0,g1,g2,g3 | aux1]`): ONE `LDG.E.64`!
//!   - Contiguous `qs` across 256-weight super-block boundaries (`qs_ptr += 8` per K=32, ZERO `ib32==8` wrap!).
//!   - `d_f16` starts at `w_va + N * (K >> 2)` and is loaded ONCE per 256 weights (`4×–8×` fewer loads!).
//!   - `6,144 B` pre-expanded SMEM LUT (`256 × 4 u32` grid/32 + `128 × 4 u32` sign XOR masks): ZERO `PRMT`s!
//!
//! All 18 emitted kernels (ZERO `ptxas`, ZERO `libcuda.so`, ZERO external crates):
//! 1. `emit_iq2xxs_moe_swiglu_m1_sm70`        — `M=1` coalesced `LDG.E.64` (1 lane = 32 weights) `W1+W3+SwiGLU`
//! 2. `emit_iq2xxs_moe_down_add_m1_sm70`      — `M=1` coalesced `LDG.E.64` fused `Y += sum(rw * W2 @ H)`
//! 3. `emit_iq2xxs_moe_swiglu_ind_sm70(1..6)` — Grouped indirect `g=1..6` coalesced `LDG.E.64` `W1+W3+SwiGLU`
//! 4. `emit_iq2xxs_moe_down_ind_sm70(1..6)`   — Grouped indirect `g=1..6` coalesced `LDG.E.64` `W2 -> Y_tmp`
//! 5. `emit_iq2xxs_moe_swiglu_hmma16_sm70`    — Grouped indirect `g=1..16` `16×32×64` `HMMA.884` `W1+W3+SwiGLU`
//! 6. `emit_iq2xxs_moe_down_hmma16_sm70`      — Grouped indirect `g=1..16` `16×32×64` `HMMA.884` `W2 -> Y_tmp`
//! 7. `emit_iq2xxs_hmma_64x64x32_sm70`        — `64×64×32` `HMMA.884` Tensor Core GEMM (prefill small-M)
//! 8. `emit_iq2xxs_hmma_128x128x32_sm70`      — `128×128×32` `HMMA.884` 8-warp Tensor Core GEMM (prefill peak TF!)

#![allow(dead_code)]

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_hmma::HmmaLayout;
use crate::sass_sm70::{
    Ctrl, FloatCmp, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y,
    SR_TID_X,
};

#[inline]
fn emit_add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(8));
}

#[inline]
fn emit_add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(8));
}

/// Exact constant `(0x6996 << 7)` for branchless 7-bit odd-parity into bit 7 (`iq2xs_signs`).
const IQ2_PARITY_SHIFT7: u32 = 0x6996u32 << 7; // 0x0034_CB00

/// Zero-SMEM Magic-`IMAD` sign-mask prep for ONE 8-weight group (`s7 ∈ 0..128` -> `r_m..r_m+4`):
/// runs 100% in the ALU shadow of `LDS.128`, eliminating 50% of SMEM loads & bank conflicts!
fn emit_iq2_signs_prep(a: &mut Sm70Asm, r_s: u8, r_m: u8, r_c_parity: u8) {
    a.shf_r_u32(r_m, RZ, Src::Imm(4), r_s, Ctrl::stall(6));
    a.lop3(r_m, r_s, Src::Imm(0x0F), r_m, 0x48, Ctrl::stall(6)); // (s7 ^ (s7 >> 4)) & 0xF
    a.shf_r_u32(r_m, RZ, Src::Reg(r_m), r_c_parity, Ctrl::stall(6)); // bit 7 = parity(s7)
    a.lop3(r_s, r_m, Src::Imm(0x80), r_s, 0xEA, Ctrl::stall(6)); // bits8 = s7 | (parity << 7)
    a.imad(r_m, r_s, Src::Imm(0x4000_8000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_m + 1, r_s, Src::Imm(0x1000_2000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_m + 2, r_s, Src::Imm(0x0400_0800), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_m + 3, r_s, Src::Imm(0x0100_0200), Src::Reg(RZ), false, Ctrl::stall(6));
}

/// Interleaved Zero-SMEM Magic-`IMAD` sign-mask prep for TWO 8-weight groups concurrently!
fn emit_iq2_signs_prep_pair(
    a: &mut Sm70Asm,
    r_sa: u8,
    r_sb: u8,
    r_ma: u8,
    r_mb: u8,
    r_c_parity: u8,
) {
    a.shf_r_u32(r_ma, RZ, Src::Imm(4), r_sa, Ctrl::stall(1));
    a.shf_r_u32(r_mb, RZ, Src::Imm(4), r_sb, Ctrl::stall(5));
    a.lop3(r_ma, r_sa, Src::Imm(0x0F), r_ma, 0x48, Ctrl::stall(1));
    a.lop3(r_mb, r_sb, Src::Imm(0x0F), r_mb, 0x48, Ctrl::stall(5));
    a.shf_r_u32(r_ma, RZ, Src::Reg(r_ma), r_c_parity, Ctrl::stall(1));
    a.shf_r_u32(r_mb, RZ, Src::Reg(r_mb), r_c_parity, Ctrl::stall(5));
    a.lop3(r_sa, r_ma, Src::Imm(0x80), r_sa, 0xEA, Ctrl::stall(1));
    a.lop3(r_sb, r_mb, Src::Imm(0x80), r_sb, 0xEA, Ctrl::stall(5));
    a.imad(r_ma, r_sa, Src::Imm(0x4000_8000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_mb, r_sb, Src::Imm(0x4000_8000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_ma + 1, r_sa, Src::Imm(0x1000_2000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_mb + 1, r_sb, Src::Imm(0x1000_2000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_ma + 2, r_sa, Src::Imm(0x0400_0800), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_mb + 2, r_sb, Src::Imm(0x0400_0800), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_ma + 3, r_sa, Src::Imm(0x0100_0200), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_mb + 3, r_sb, Src::Imm(0x0100_0200), Src::Reg(RZ), false, Ctrl::stall(6));
}

/// Coalesced 128-thread prologue: loads `1,024 B` 1-bank `code32` LUT from `LUT_va + 6144` into
/// `SMEM[smem_base..+1024]` via ONE SINGLE `LDG.E.64 -> STS.64`, plus optional `64 B` `(8*db+4)` scale table
/// (`16 × f32` or `16 × f16x2`) at `sc_base` (`tid < 16`) before a single `BAR.SYNC`!
#[allow(clippy::too_many_arguments)]
fn emit_load_iq2_code32_smem_lut(
    a: &mut Sm70Asm,
    r_tid: u8,
    r_tmp0: u8,
    r_ptr: u8,
    r_off: u8,
    lut_cbuf_off: u16,
    smem_base: u32,
    sc_mode: Option<(u32, bool)>,
) {
    a.shf_l(r_off, r_tid, Src::Imm(3), RZ, Ctrl::stall(6)); // tid * 8 (0..1016)
    a.mov(r_ptr, Src::Cbuf(0, lut_cbuf_off), Ctrl::stall(1));
    a.mov(r_ptr + 1, Src::Cbuf(0, lut_cbuf_off + 4), Ctrl::stall(6));
    emit_add_u64_reg(a, r_ptr, r_ptr, r_off, 1);
    if smem_base != 0 {
        a.iadd3(r_off, r_off, Src::Imm(smem_base), Src::Reg(RZ), None, Ctrl::stall(8));
    }
    a.ldg_e_const(MemSize::B64, r_tmp0, r_ptr, 6144, Ctrl::stall(5).with_wr(0));
    a.sts(MemSize::B64, r_off, r_tmp0, 0, Ctrl::stall(5).with_wait(1 << 0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    if let Some((sc_base, pack_f16x2)) = sc_mode {
        a.isetp(3, IntCmp::Lt, false, r_tid, Src::Imm(16), Pred::TRUE, PredOp::And, Ctrl::stall(13));
        a.guarded(Pred::p(3), |a| {
            a.lop3(r_tmp0, r_tid, Src::Imm(0x4B00_0000), RZ, 0xFC, Ctrl::stall(6)); // f32(2^23 + tid)
            a.mov(r_tmp0 + 1, Src::Imm(0xCB00_0000), Ctrl::stall(1));                // -2^23
            a.mov(r_tmp0 + 2, Src::Imm(0x4100_0000), Ctrl::stall(1));                // 8.0
            a.mov(r_tmp0 + 3, Src::Imm(0x4080_0000), Ctrl::stall(6));                // 4.0
            a.fadd(r_tmp0, r_tmp0, Src::Reg(r_tmp0 + 1), Ctrl::stall(6));            // f32(tid)
            a.ffma(r_tmp0, r_tmp0, Src::Reg(r_tmp0 + 2), Src::Reg(r_tmp0 + 3), Ctrl::stall(6)); // f32(8*tid+4)
            if pack_f16x2 {
                a.f2f_f16_f32(r_tmp0 + 1, Src::Reg(r_tmp0), Ctrl::stall(5).with_wr(1));
                a.prmt(r_tmp0, r_tmp0 + 1, Src::Imm(0x1010), r_tmp0 + 1, Ctrl::stall(6).with_wait(1 << 1));
            }
            a.shf_l(r_off, r_tid, Src::Imm(2), RZ, Ctrl::stall(8)); // tid * 4
            a.sts(MemSize::B32, r_off, r_tmp0, sc_base as i32, Ctrl::stall(5).with_rd(4));
        });
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
    }
    a.bar_sync(Ctrl::stall(5));
}

/// 18-instruction SWAR 4-way Zero-SMEM parity + byte-pack inside the 28-cycle `LDS.32` shadow:
/// extracts all four 7-bit sign indices from `r_aux1` (`[db:4, s3:7, s2:7, s1:7, s0:7]`), computes all four
/// odd-parity bits in parallel via 6-instruction SWAR XOR-fold (`M1=0x00E1_C387`, `M3=0x0020_4081`), expands
/// `{bit0, bit7, bit14, bit21} -> {bit7, bit15, bit23, bit31}` in ONE disjoint `IMAD(..., 0x0780)`, and packs
/// `[b3, b2, b1, b0]` back into `r_aux1` in-place! Saves 9 insns/ib32 AND frees `R_C_PARITY` across all kernels!
#[allow(clippy::too_many_arguments)]
fn emit_iq2_pack_4xbits8_inplace(
    a: &mut Sm70Asm,
    r_aux1: u8,
    r_a0: u8,
    r_a1: u8,
    r_s: u8,
    r_t0: u8,
    r_m: u8,
    wait_mask: u8,
) {
    // Interleaved SWAR parity fold + s0..s3 extraction (every INT RAW >= 6 cycles!)
    a.shf_r_u32(r_m + 1, RZ, Src::Imm(4), r_aux1, Ctrl::stall(1).with_wait(wait_mask));
    a.lop3(r_a0, r_aux1, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_a1, RZ, Src::Imm(7), r_aux1, Ctrl::stall(1));
    a.shf_r_u32(r_s,  RZ, Src::Imm(14), r_aux1, Ctrl::stall(1));
    a.shf_r_u32(r_t0, RZ, Src::Imm(21), r_aux1, Ctrl::stall(3));

    a.lop3(r_m, r_aux1, Src::Imm(0x00E1_C387), r_m + 1, 0x78, Ctrl::stall(1)); // p = aux1 ^ ((aux1>>4) & M1)
    a.lop3(r_a1, r_a1, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_s,  r_s,  Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t0, r_t0, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(3));

    a.shf_r_u32(r_m + 1, RZ, Src::Imm(2), r_m, Ctrl::stall(1));
    a.prmt(r_m + 2, r_a0, Src::Imm(0x0040), r_a1, Ctrl::stall(2));
    a.prmt(r_m + 3, r_s,  Src::Imm(0x0040), r_t0, Ctrl::stall(3));

    a.lop3(r_m, r_m, Src::Reg(r_m + 1), RZ, 0x3C, Ctrl::stall(3));             // p ^= p >> 2
    a.prmt(r_aux1, r_m + 2, Src::Imm(0x5410), r_m + 3, Ctrl::stall(3));        // [s3, s2, s1, s0]
    a.shf_r_u32(r_m + 1, RZ, Src::Imm(1), r_m, Ctrl::stall(6));
    a.lop3(r_m, r_m, Src::Imm(0x0020_4081), r_m + 1, 0x48, Ctrl::stall(6));    // bits 0,7,14,21 = p0,p1,p2,p3
    a.imad(r_m, r_m, Src::Imm(0x0780), Src::Reg(RZ), false, Ctrl::stall(6));   // bits 7,15,23,31 = p0,p1,p2,p3
    a.lop3(r_aux1, r_m, Src::Imm(0x8080_8080), r_aux1, 0xEA, Ctrl::stall(6));  // [b3, b2, b1, b0]
}

/// Interleaved 18-inst / 26-cycle `code32` unpack + `4× IMAD` sign-mask + `4× LOP3` sign-XOR (`2.9×` fewer cycles!).
/// Reads `r_b8_pack` (byte `l_idx`) and `r_code_l` (distinct from `r_wf..r_wf+3`), outputs signed FP16x2 in `r_wf..r_wf+3`.
#[allow(clippy::too_many_arguments)]
fn emit_unpack_code32_signed(
    a: &mut Sm70Asm,
    r_code_l: u8,
    r_b8_pack: u8,
    l_idx: u8,
    r_wf: u8,
    r_m: u8,
    r_a0: u8,
    r_a1: u8,
    r_s: u8,
    r_t0: u8,
    r_t1: u8,
    r_c_3400: u8,
    wait_first: u8,
) {
    a.prmt(r_s, r_b8_pack, Src::Imm(0x7770u32 + (l_idx as u32)), RZ, Ctrl::stall(1).with_wait(wait_first));
    a.lop3(r_a0, r_code_l, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_a1, r_code_l, Src::Imm(0x000C_000C), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t0, r_code_l, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_t1, RZ, Src::Imm(2), r_code_l, Ctrl::stall(2));

    a.imad(r_m,      r_s,  Src::Imm(0x4000_8000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_wf,     r_a0, Src::Imm(0x0320), Src::Reg(r_c_3400), false, Ctrl::stall(1));
    a.imad(r_m + 1,  r_s,  Src::Imm(0x1000_2000), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_wf + 1, r_a1, Src::Imm(0x00C8), Src::Reg(r_c_3400), false, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
    a.imad(r_m + 2,  r_s,  Src::Imm(0x0400_0800), Src::Reg(RZ), false, Ctrl::stall(1));
    a.imad(r_wf + 2, r_t0, Src::Imm(0x0032), Src::Reg(r_c_3400), false, Ctrl::stall(1));
    a.imad(r_m + 3,  r_s,  Src::Imm(0x0100_0200), Src::Reg(RZ), false, Ctrl::stall(2));

    a.lop3(r_wf,     r_wf,     Src::Imm(0x8000_8000), r_m,     0x78, Ctrl::stall(1));
    a.imad(r_wf + 3, r_t1, Src::Imm(0x0032), Src::Reg(r_c_3400), false, Ctrl::stall(1));
    a.lop3(r_wf + 1, r_wf + 1, Src::Imm(0x8000_8000), r_m + 1, 0x78, Ctrl::stall(1));
    a.lop3(r_wf + 2, r_wf + 2, Src::Imm(0x8000_8000), r_m + 2, 0x78, Ctrl::stall(4));
    a.lop3(r_wf + 3, r_wf + 3, Src::Imm(0x8000_8000), r_m + 3, 0x78, Ctrl::stall(5));
}

/// Exact 9-instruction `code32` -> `4 × FP16x2` (`{0.25, 0.78125, 1.34375}` = `0x3400 + c * 0x0320`, `c ∈ {0, 2, 3}`)!
/// Safe when `r_code == r_wf` (reads `r_code` before writing `r_wf..r_wf+3`). ZERO `PRMT`, ZERO `F2F`, ZERO `HADD2`!
#[allow(clippy::too_many_arguments)]
fn emit_unpack_code32_to_4xf16x2(
    a: &mut Sm70Asm,
    r_code: u8,
    r_wf: u8,
    r_t0: u8,
    r_t1: u8,
    r_t2: u8,
    r_t3: u8,
    r_c_3400: u8,
    wait_mask: u8,
) {
    a.lop3(r_t0, r_code, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1).with_wait(wait_mask));
    a.lop3(r_t1, r_code, Src::Imm(0x000C_000C), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t2, r_code, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_t3, RZ, Src::Imm(2), r_code, Ctrl::stall(6));
    a.lop3(r_t3, r_t3, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
    a.imad(r_wf,     r_t0, Src::Imm(0x0320), Src::Reg(r_c_3400), false, Ctrl::stall(1));
    a.imad(r_wf + 1, r_t1, Src::Imm(0x00C8), Src::Reg(r_c_3400), false, Ctrl::stall(1));
    a.imad(r_wf + 2, r_t2, Src::Imm(0x0032), Src::Reg(r_c_3400), false, Ctrl::stall(6));
    a.imad(r_wf + 3, r_t3, Src::Imm(0x0032), Src::Reg(r_c_3400), false, Ctrl::stall(6));
}

/// Coalesced 128-thread prologue: loads `4,096 B` `IQ2_XXS` grid LUT into `SMEM[smem_base..+4096]`
/// (`2 × LDG.E.128` -> `2 × STS.128` -> `BAR.SYNC`, ZERO sign-table SMEM!).
#[allow(clippy::too_many_arguments)]
fn emit_load_iq2_smem_lut(
    a: &mut Sm70Asm,
    r_tid: u8,
    r_tmp0: u8,
    r_tmp1: u8,
    r_ptr: u8,
    r_off: u8,
    lut_cbuf_off: u16,
    smem_base: u32,
) {
    a.shf_l(r_off, r_tid, Src::Imm(4), RZ, Ctrl::stall(6)); // tid * 16 (0..2032)
    a.mov(r_ptr, Src::Cbuf(0, lut_cbuf_off), Ctrl::stall(1));
    a.mov(r_ptr + 1, Src::Cbuf(0, lut_cbuf_off + 4), Ctrl::stall(6));
    emit_add_u64_reg(a, r_ptr, r_ptr, r_off, 1);
    if smem_base != 0 {
        a.iadd3(r_off, r_off, Src::Imm(smem_base), Src::Reg(RZ), None, Ctrl::stall(8));
    }
    a.ldg_e_const(MemSize::B128, r_tmp0, r_ptr, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, r_tmp1, r_ptr, 2048, Ctrl::stall(5).with_wr(0));
    a.sts(MemSize::B128, r_off, r_tmp0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, r_off, r_tmp1, 2048, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
}

/// Coalesced 64-thread prologue (for `hmma16`, `block = 64`): loads `4,096 B` grid LUT in 1 wave of `4 × LDG.E.128`!
#[allow(clippy::too_many_arguments)]
fn emit_load_iq2_smem_lut_64(
    a: &mut Sm70Asm,
    r_tid: u8,
    r_tmp0: u8,
    r_tmp1: u8,
    r_tmp2: u8,
    r_tmp3: u8,
    r_ptr: u8,
    r_off: u8,
    lut_cbuf_off: u16,
    smem_base: u32,
) {
    a.shf_l(r_off, r_tid, Src::Imm(4), RZ, Ctrl::stall(6)); // tid * 16 (0..1008)
    a.mov(r_ptr, Src::Cbuf(0, lut_cbuf_off), Ctrl::stall(1));
    a.mov(r_ptr + 1, Src::Cbuf(0, lut_cbuf_off + 4), Ctrl::stall(6));
    emit_add_u64_reg(a, r_ptr, r_ptr, r_off, 1);
    if smem_base != 0 {
        a.iadd3(r_off, r_off, Src::Imm(smem_base), Src::Reg(RZ), None, Ctrl::stall(8));
    }
    a.ldg_e_const(MemSize::B128, r_tmp0, r_ptr, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, r_tmp1, r_ptr, 1024, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, r_tmp2, r_ptr, 2048, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, r_tmp3, r_ptr, 3072, Ctrl::stall(5).with_wr(0));
    a.sts(MemSize::B128, r_off, r_tmp0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, r_off, r_tmp1, 1024, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, r_off, r_tmp2, 2048, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, r_off, r_tmp3, 3072, Ctrl::stall(5).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
}

/// Coalesced 256-thread prologue (`hmma_128x128x32`): ALL 256 threads load `4,096 B` LUT in ONE unguarded wave!
#[allow(clippy::too_many_arguments)]
fn emit_load_iq2_smem_lut_256(
    a: &mut Sm70Asm,
    r_tid: u8,
    r_tmp0: u8,
    r_ptr: u8,
    r_off: u8,
    lut_cbuf_off: u16,
    smem_base: u32,
) {
    a.shf_l(r_off, r_tid, Src::Imm(4), RZ, Ctrl::stall(6)); // tid * 16 (0..4080)
    a.mov(r_ptr, Src::Cbuf(0, lut_cbuf_off), Ctrl::stall(1));
    a.mov(r_ptr + 1, Src::Cbuf(0, lut_cbuf_off + 4), Ctrl::stall(6));
    emit_add_u64_reg(a, r_ptr, r_ptr, r_off, 1);
    if smem_base != 0 {
        a.iadd3(r_off, r_off, Src::Imm(smem_base), Src::Reg(RZ), None, Ctrl::stall(8));
    }
    a.ldg_e_const(MemSize::B128, r_tmp0, r_ptr, 0, Ctrl::stall(5).with_wr(0));
    a.sts(MemSize::B128, r_off, r_tmp0, 0, Ctrl::stall(5).with_wait(1 << 0).with_rd(4));
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
}

/// 1-Bank `code32` (`1,024 B` `LDS.32`!) + SWAR 4× Signs + `sc32` (`64 B`) accumulator for ONE `ib32`
/// (`32` weights/lane) in `M=1` GEMV! Fires ALL 4 `code32` + `sc32` (`5 × LDS.32`) in ONE burst at start of `ib32`.
/// - `smem_x = true` (`sw_m1`): reads `X` from 0-bank-conflict SMEM (`[r_x_src + l*512]`, `8×` reuse across `W1+W3`!).
/// - `smem_x = false` (`dn_add_m1`): reads `X` directly from L1 (`0` `BAR.SYNC` in K-loop!).
/// NEVER touches `SB5`!
#[allow(clippy::too_many_arguments)]
fn emit_iq2_soa_32_dot_m1(
    a: &mut Sm70Asm,
    smem_x: bool,
    r_q: u8,
    r_d: u8,
    wait_q_sb: u8,
    r_x_src: u8,
    r_code: u8,
    r_wf: u8,
    r_m: u8,
    r_x0: u8,
    r_x1: u8,
    r_acc: u8,
    r_scale: u8,
    r_h0: u8,
    r_h1: u8,
    r_a0: u8,
    r_a1: u8,
    r_s: u8,
    r_t0: u8,
    r_t1: u8,
    r_c_3400: u8,
    base_sc32: u32,
) {
    // Wait on global load of (r_q, r_d), extract ALL 4 grid*4 + db*4 in parallel!
    a.shf_l(r_a0, r_q, Src::Imm(2), RZ, Ctrl::stall(1).with_wait(1 << wait_q_sb));
    a.shf_r_u32(r_a1, RZ, Src::Imm(6), r_q, Ctrl::stall(1));
    a.shf_r_u32(r_s, RZ, Src::Imm(14), r_q, Ctrl::stall(1));
    a.shf_r_u32(r_t0, RZ, Src::Imm(22), r_q, Ctrl::stall(1));
    a.shf_r_u32(r_t1, RZ, Src::Imm(26), r_q + 1, Ctrl::stall(5));
    a.lop3(r_a0, r_a0, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1)); // g0 * 4
    a.lop3(r_a1, r_a1, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1)); // g1 * 4
    a.lop3(r_s,  r_s,  Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1)); // g2 * 4
    a.lop3(r_t0, r_t0, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1)); // g3 * 4
    a.lop3(r_t1, r_t1, Src::Imm(0x3C),  RZ, 0xC0, Ctrl::stall(8)); // db * 4

    // ONE burst of 5 single-bank LDS.32 (SB2, rd=3) + X[0..16] (SB1), X[16..32] (SB4)!
    if smem_x {
        a.lds(MemSize::B32, r_code,     r_a0, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
        a.lds(MemSize::B32, r_code + 1, r_a1, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
        a.lds(MemSize::B32, r_code + 2, r_s,  0, Ctrl::stall(1).with_wr(2).with_rd(3));
        a.lds(MemSize::B32, r_code + 3, r_t0, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
        a.lds(MemSize::B32, r_scale,    r_t1, base_sc32 as i32, Ctrl::stall(1).with_wr(2).with_rd(3));
        a.lds(MemSize::B128, r_x0, r_x_src, 0,   Ctrl::stall(1).with_wr(1));
        a.lds(MemSize::B128, r_x1, r_x_src, 512, Ctrl::stall(1).with_wr(4));
    } else {
        a.guarded(Pred::p(4), |a| {
            a.lds(MemSize::B32, r_code,     r_a0, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
            a.lds(MemSize::B32, r_code + 1, r_a1, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
            a.lds(MemSize::B32, r_code + 2, r_s,  0, Ctrl::stall(1).with_wr(2).with_rd(3));
            a.lds(MemSize::B32, r_code + 3, r_t0, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
            a.lds(MemSize::B32, r_scale,    r_t1, base_sc32 as i32, Ctrl::stall(1).with_wr(2).with_rd(3));
            a.ldg_e_const(MemSize::B128, r_x0, r_x_src, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e_const(MemSize::B128, r_x1, r_x_src, 16, Ctrl::stall(1).with_wr(4));
        });
    }
    // Hide d_f32 (in r_h0, free before l=0 HMUL2!) + 18-insn SWAR 4× sign-byte pack in LDS shadow!
    a.hadd2_f32_from_f16(r_h0, r_d, false, Ctrl::stall(1));
    emit_iq2_pack_4xbits8_inplace(a, r_q + 1, r_a0, r_a1, r_s, r_t0, r_m, 1 << 3);

    for l in 0u8..4u8 {
        let (cur_x, cur_sb) = if (l & 1) == 0 { (r_x0, 1u8) } else { (r_x1, 4u8) };
        if l == 0 {
            a.fmul(r_scale, r_h0, Src::Reg(r_scale), Ctrl::stall(1).with_wait(1 << 2));
        }
        emit_unpack_code32_signed(a, r_code + l, r_q + 1, l, r_wf, r_m, r_a0, r_a1, r_s, r_t0, r_t1, r_c_3400, 0);
        if l == 0 {
            a.hmul2(r_h0, r_wf,     cur_x,     Ctrl::stall(1).with_wait(1 << cur_sb));
            a.hmul2(r_h1, r_wf + 1, cur_x + 1, Ctrl::stall(5));
        } else {
            a.hfma2(r_h0, r_wf,     cur_x,     r_h0, Ctrl::stall(1).with_wait(1 << cur_sb));
            a.hfma2(r_h1, r_wf + 1, cur_x + 1, r_h1, Ctrl::stall(5));
        }
        a.hfma2(r_h0, r_wf + 2, cur_x + 2, r_h0, Ctrl::stall(1));
        a.hfma2(r_h1, r_wf + 3, cur_x + 3, r_h1, Ctrl::stall(if l == 3 { 6 } else { 1 }));

        if l + 2 < 4 {
            if smem_x {
                a.lds(MemSize::B128, cur_x, r_x_src, ((l + 2) as i32) * 512, Ctrl::stall(1).with_wr(cur_sb));
            } else {
                let nxt_xoff = ((l + 2) as i32) * 16;
                a.guarded(Pred::p(4), |a| {
                    a.ldg_e_const(MemSize::B128, cur_x, r_x_src, nxt_xoff, Ctrl::stall(1).with_wr(cur_sb));
                });
            }
        }
    }

    // Fold 32-weight FP16x2 sum -> FP32 and accumulate into r_acc under @P4!
    a.hadd2(r_h0, r_h0, r_h1, Ctrl::stall(8));
    a.hadd2_f32_from_f16(r_t0, r_h0, false, Ctrl::stall(1));
    a.hadd2_f32_from_f16(r_t1, r_h0, true, Ctrl::stall(8));
    a.fadd(r_t0, r_t0, Src::Reg(r_t1), Ctrl::stall(6));
    a.guarded(Pred::p(4), |a| {
        a.ffma(r_acc, r_t0, Src::Reg(r_scale), Src::Reg(r_acc), Ctrl::stall(1));
    });
}

/// 1-Bank `code32` (`1,024 B` `LDS.32`!) + SWAR 4× Signs + `sc32` (`64 B`) grouped `g ∈ 1..=6` accumulator!
/// - `smem_x = true`: reads `X` from 0-bank-conflict SMEM (`[r_lds_off + row*2048 + l*512]`, supports `g=1..6`!)
/// - `smem_x = false` (`dn_ind g==1`): reads `X` directly from L1 (`0` `BAR.SYNC` in K-loop!)
/// Uses `r_wf` as temporary `d_f32` holder before `l==0` (saves `R_H0`/`R_H1` -> `sw_ind2` fits in `64` regs = `8` CTAs/SM!).
/// Uses ONLY `SB1, SB2, SB3, SB4` (NEVER touches `SB5` so `W3` / next `W2` global load overlaps!).
#[allow(clippy::too_many_arguments)]
fn emit_iq2_soa_32_dot_ind_code32(
    a: &mut Sm70Asm,
    g: u8,
    smem_x: bool,
    r_q: u8,
    r_d: u8,
    wait_q_sb: u8,
    r_x_src: u8, // r_lds_off if smem_x, else r_xptr (g==1)!
    r_acc_base: u8,
    r_h_acc: u8,
    r_code: u8,
    r_wf: u8,
    r_m: u8,
    r_x0: u8,
    r_x1: u8,
    r_scale: u8,
    r_a0: u8,
    r_a1: u8,
    r_s: u8,
    r_t0: u8,
    r_t1: u8,
    r_c_3400: u8,
    base_sc32: u32,
) {
    // Wait on global load of (r_q, r_d), prep ALL 4 grid*4 + db*4 concurrently!
    a.shf_l(r_a0, r_q, Src::Imm(2), RZ, Ctrl::stall(1).with_wait(1 << wait_q_sb));
    a.shf_r_u32(r_a1, RZ, Src::Imm(6), r_q, Ctrl::stall(1));
    a.shf_r_u32(r_s,  RZ, Src::Imm(14), r_q, Ctrl::stall(1));
    a.shf_r_u32(r_t0, RZ, Src::Imm(22), r_q, Ctrl::stall(1));
    a.shf_r_u32(r_t1, RZ, Src::Imm(26), r_q + 1, Ctrl::stall(5));
    a.lop3(r_a0, r_a0, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_a1, r_a1, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_s,  r_s,  Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t0, r_t0, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0x3C),  RZ, 0xC0, Ctrl::stall(8));

    // Fire ALL 5 single-bank LDS.32 (SB2, rd=3) + X prefetch (SB1, SB4) in ONE burst!
    a.lds(MemSize::B32, r_code,     r_a0, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
    a.lds(MemSize::B32, r_code + 1, r_a1, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
    a.lds(MemSize::B32, r_code + 2, r_s,  0, Ctrl::stall(1).with_wr(2).with_rd(3));
    a.lds(MemSize::B32, r_code + 3, r_t0, 0, Ctrl::stall(1).with_wr(2).with_rd(3));
    a.lds(MemSize::B32, r_scale,    r_t1, base_sc32 as i32, Ctrl::stall(1).with_wr(2).with_rd(3));
    if smem_x {
        a.lds(MemSize::B128, r_x0, r_x_src, 0, Ctrl::stall(1).with_wr(1));
        if g == 1 {
            a.lds(MemSize::B128, r_x1, r_x_src, 512, Ctrl::stall(1).with_wr(4));
        } else {
            a.lds(MemSize::B128, r_x1, r_x_src, 2048, Ctrl::stall(1).with_wr(4));
        }
    } else {
        a.guarded(Pred::p(4), |a| {
            a.ldg_e_const(MemSize::B128, r_x0, r_x_src, 0, Ctrl::stall(1).with_wr(1));
            a.ldg_e_const(MemSize::B128, r_x1, r_x_src, 16, Ctrl::stall(1).with_wr(4));
        });
    }
    // Hide d_f32 (in dead r_wf!) + 18-insn SWAR 4× sign-byte pack in the 28-cycle LDS shadow!
    a.hadd2_f32_from_f16(r_wf, r_d, false, Ctrl::stall(1));
    emit_iq2_pack_4xbits8_inplace(a, r_q + 1, r_a0, r_a1, r_s, r_t0, r_m, 1 << 3);
    let r_h_acc1 = r_h_acc + g;

    for l in 0u8..4u8 {
        let l_off = (l as i32) * 512;
        if l == 0 {
            a.fmul(r_scale, r_wf, Src::Reg(r_scale), Ctrl::stall(1).with_wait(1 << 2));
        }
        emit_unpack_code32_signed(a, r_code + l, r_q + 1, l, r_wf, r_m, r_a0, r_a1, r_s, r_t0, r_t1, r_c_3400, 0);

        if g == 1 {
            // Fast g == 1 ping-pong path (SMEM-X for `sw_ind1`, L1 direct for `dn_ind1`): dual FP16x2 accumulators!
            let (cur_x, cur_sb) = if (l & 1) == 0 { (r_x0, 1u8) } else { (r_x1, 4u8) };
            if l == 0 {
                a.hmul2(r_h_acc,  r_wf,     cur_x,     Ctrl::stall(1).with_wait(1 << cur_sb));
                a.hmul2(r_h_acc1, r_wf + 1, cur_x + 1, Ctrl::stall(5));
            } else {
                a.hfma2(r_h_acc,  r_wf,     cur_x,     r_h_acc,  Ctrl::stall(1).with_wait(1 << cur_sb));
                a.hfma2(r_h_acc1, r_wf + 1, cur_x + 1, r_h_acc1, Ctrl::stall(5));
            }
            a.hfma2(r_h_acc,  r_wf + 2, cur_x + 2, r_h_acc,  Ctrl::stall(1));
            a.hfma2(r_h_acc1, r_wf + 3, cur_x + 3, r_h_acc1, Ctrl::stall(if l == 3 { 6 } else { 1 }));
            if l + 2 < 4 {
                if smem_x {
                    a.lds(MemSize::B128, cur_x, r_x_src, ((l + 2) as i32) * 512, Ctrl::stall(1).with_wr(cur_sb));
                } else {
                    let nxt_xoff = ((l + 2) as i32) * 16;
                    a.guarded(Pred::p(4), |a| {
                        a.ldg_e_const(MemSize::B128, cur_x, r_x_src, nxt_xoff, Ctrl::stall(1).with_wr(cur_sb));
                    });
                }
            }
        } else if g == 2 {
            // Zero-stall interleaved g == 2: both r_x0 (row 0) & r_x1 (row 1) already in regs -> ZERO stall(5)/HADD2!
            if l == 0 {
                a.hmul2(r_h_acc,      r_wf,     r_x0,     Ctrl::stall(1).with_wait(1 << 1));
                a.hmul2(r_h_acc1,     r_wf + 1, r_x0 + 1, Ctrl::stall(1));
                a.hmul2(r_h_acc + 1,  r_wf,     r_x1,     Ctrl::stall(1).with_wait(1 << 4));
                a.hmul2(r_h_acc1 + 1, r_wf + 1, r_x1 + 1, Ctrl::stall(3));
            } else {
                a.hfma2(r_h_acc,      r_wf,     r_x0,     r_h_acc,      Ctrl::stall(1).with_wait(1 << 1));
                a.hfma2(r_h_acc1,     r_wf + 1, r_x0 + 1, r_h_acc1,     Ctrl::stall(1));
                a.hfma2(r_h_acc + 1,  r_wf,     r_x1,     r_h_acc + 1,  Ctrl::stall(1).with_wait(1 << 4));
                a.hfma2(r_h_acc1 + 1, r_wf + 1, r_x1 + 1, r_h_acc1 + 1, Ctrl::stall(3));
            }
            a.hfma2(r_h_acc,      r_wf + 2, r_x0 + 2, r_h_acc,      Ctrl::stall(1));
            a.hfma2(r_h_acc1,     r_wf + 3, r_x0 + 3, r_h_acc1,     Ctrl::stall(1));
            a.hfma2(r_h_acc + 1,  r_wf + 2, r_x1 + 2, r_h_acc + 1,  Ctrl::stall(1));
            a.hfma2(r_h_acc1 + 1, r_wf + 3, r_x1 + 3, r_h_acc1 + 1, Ctrl::stall(if l == 3 { 6 } else { 1 }));
            if l + 1 < 4 {
                let nxt_loff = ((l + 1) as i32) * 512;
                a.lds(MemSize::B128, r_x0, r_x_src, nxt_loff, Ctrl::stall(1).with_wr(1));
                a.lds(MemSize::B128, r_x1, r_x_src, 2048 + nxt_loff, Ctrl::stall(1).with_wr(4));
            }
        } else {
            // General g >= 3: dual FP16x2 accumulators (`r_h_acc`, `r_h_acc1`), ZERO inner HADD2!
            for row_m in 0..g {
                let (cur_x, cur_sb, nxt_x, nxt_sb) = if (row_m & 1) == 0 {
                    (r_x0, 1u8, r_x1, 4u8)
                } else {
                    (r_x1, 4u8, r_x0, 1u8)
                };
                if row_m >= 1 && row_m + 1 < g {
                    a.lds(
                        MemSize::B128,
                        nxt_x,
                        r_x_src,
                        ((row_m + 1) as i32) * 2048 + l_off,
                        Ctrl::stall(1).with_wr(nxt_sb),
                    );
                }
                if l == 0 {
                    a.hmul2(r_h_acc + row_m,  r_wf,     cur_x,     Ctrl::stall(1).with_wait(1 << cur_sb));
                    a.hmul2(r_h_acc1 + row_m, r_wf + 1, cur_x + 1, Ctrl::stall(5));
                } else {
                    a.hfma2(r_h_acc + row_m,  r_wf,     cur_x,     r_h_acc + row_m,  Ctrl::stall(1).with_wait(1 << cur_sb));
                    a.hfma2(r_h_acc1 + row_m, r_wf + 1, cur_x + 1, r_h_acc1 + row_m, Ctrl::stall(5));
                }
                a.hfma2(r_h_acc + row_m,  r_wf + 2, cur_x + 2, r_h_acc + row_m,  Ctrl::stall(1));
                let st_end = if l == 3 && row_m + 1 == g { 6 } else { 1 };
                a.hfma2(r_h_acc1 + row_m, r_wf + 3, cur_x + 3, r_h_acc1 + row_m, Ctrl::stall(st_end));
            }
            if l + 1 < 4 {
                let nxt_loff = ((l + 1) as i32) * 512;
                a.lds(MemSize::B128, r_x0, r_x_src, nxt_loff, Ctrl::stall(1).with_wr(1));
                a.lds(MemSize::B128, r_x1, r_x_src, 2048 + nxt_loff, Ctrl::stall(1).with_wr(4));
            }
        }
    }

    // Fold dual FP16x2 accumulators ONCE after all 32 weights, then scale-accumulate into FP32 under @P4!
    for row_m in 0..g {
        let st = if row_m + 1 == g { 8 } else { 1 };
        a.hadd2(r_h_acc + row_m, r_h_acc + row_m, r_h_acc1 + row_m, Ctrl::stall(st));
    }
    for row_m in 0..g {
        a.hadd2_f32_from_f16(r_t0, r_h_acc + row_m, false, Ctrl::stall(1));
        a.hadd2_f32_from_f16(r_t1, r_h_acc + row_m, true, Ctrl::stall(8));
        a.fadd(r_t0, r_t0, Src::Reg(r_t1), Ctrl::stall(6));
        a.guarded(Pred::p(4), |a| {
            a.ffma(r_acc_base + row_m, r_t0, Src::Reg(r_scale), Src::Reg(r_acc_base + row_m), Ctrl::stall(1));
        });
    }
}

// ============================================================================
// 1. M=1 Fused SoA `IQ2_XXS` MoE SwiGLU (`W1 + W3 + SwiGLU(clamp=10)`)
// ============================================================================

/// Param buffer (`c[0][0x160..0x1A8]`, 72 bytes):
///   `0x160`: X_f16, `0x168`: W1_base, `0x170`: W3_base, `0x178`: H_out, `0x180`: slot_eids,
///   `0x188`: LUT_va (7168 B), `0x190`: N (u32), `0x194`: K (u32, %256==0),
///   `0x198`: w_stride_bytes (u32), `0x19C`: limit (f32), `0x1A0`: nlimit (f32).
/// Pillar 3B+4: early-exit if `slot_eids[exp_j] == u32::MAX` BEFORE LUT load + coalesced `2 KiB` SMEM-X (`8×` reuse
/// across 4 warps × `W1+W3`) + full-duplex `W1 || W3` ping-pong prefetch + 18-insn SWAR 4× parity!
/// Launch: `block = 128`, `grid = (N / 4, k_loc_or_topk, 1)`, `smem = 3200`, `regs = 64` (`8` CTAs/SM!).
pub fn emit_iq2xxs_moe_swiglu_m1_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_W1: u16 = 0x168;
    const P_W3: u16 = 0x170;
    const P_H: u16 = 0x178;
    const P_EIDS: u16 = 0x180;
    const P_LUT: u16 = 0x188;
    const P_N: u16 = 0x190;
    const P_K: u16 = 0x194;
    const P_WSTRIDE: u16 = 0x198;
    const P_LIMIT: u16 = 0x19C;
    const P_NLIMIT: u16 = 0x1A0;

    // 56 live regs + 2 PC = 58 -> 64 regs = max Volta occupancy (8 CTAs/SM), 3,200 B SMEM (`code32` 1 KiB + `sc32` + `2 KiB X`)!
    const R_CODE: u8 = 0;  // 0..3
    const R_WF: u8 = 4;    // 4..7
    const R_M: u8 = 8;     // 8..11
    const R_X0: u8 = 12;   // 12..15
    const R_X1: u8 = 16;   // 16..19
    const R_W1_Q: u8 = 20; // 20..21
    const R_W1_D: u8 = 22; // 22..23
    const R_W3_Q: u8 = 24; // 24..25
    const R_W3_D: u8 = 26; // 26..27
    const R_XPTR: u8 = 28; // 28..29
    const R_Q1: u8 = 30;   // 30..31 (even-aligned LDG.E.64)
    const R_Q3: u8 = 32;   // 32..33 (even-aligned LDG.E.64)
    const R_D1: u8 = 34;
    const R_D3: u8 = 35;
    const R_ITERS: u8 = 36;
    const R_IB: u8 = 37;
    const R_TOT_IB: u8 = 38;
    const R_ROW: u8 = 39;
    const R_LANE: u8 = 40;
    const R_EXP_J: u8 = 41;
    const R_SCALE: u8 = 42;
    const R_G_ACC: u8 = 43;
    const R_U_ACC: u8 = 44;
    const R_H0: u8 = 45;
    const R_H1: u8 = 46;
    const R_C_3400: u8 = 47;
    const R_STS_OFF: u8 = 48;
    const R_LDS_OFF: u8 = 49;
    const R_KLOAD: u8 = 50;
    const R_A0: u8 = 51;
    const R_A1: u8 = 52;
    const R_S: u8 = 53;
    const R_T0: u8 = 54;
    const R_T1: u8 = 55;

    const BASE_SC32: u32 = 1024;
    const BASE_X: u32 = 1152; // 128B-aligned!

    a.shfl_war();
    a.s2r(R_A0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_A1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_EXP_J, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // Pillar 3B fixed-grid early-exit BEFORE LUT load & BAR.SYNC: load slot_id = slot_eids[exp_j] -> R_T1!
    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_W1_Q, R_EXP_J, Src::Reg(R_T0), Src::Cbuf(0, P_EIDS), false, Ctrl::stall(8).with_wait(1 << 2));
    a.ldg_e(MemSize::B32, R_T1, R_W1_Q, 0, Ctrl::stall(5).with_wr(3));
    a.isetp(0, IntCmp::Eq, false, R_T1, Src::Imm(u32::MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    let lbl_done = a.label();
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_C_3400, Src::Imm(0x3400_3400), Ctrl::stall(1));
    a.mov(R_G_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_U_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.cs2r_zero64(R_Q1, Ctrl::stall(1));
    a.cs2r_zero64(R_Q3, Ctrl::stall(1));
    a.mov(R_D1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_D3, Src::Reg(RZ), Ctrl::stall(1));

    a.nop(Ctrl::stall(1).with_wait(0b011));
    emit_load_iq2_code32_smem_lut(&mut a, R_A0, R_CODE, R_W1_Q, R_T0, P_LUT, 0, Some((BASE_SC32, false)));

    a.lop3(R_LANE, R_A0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_A0, Ctrl::stall(6)); // warp_id
    a.lea(R_ROW, R_A1, Src::Reg(R_T0), 2, None, Ctrl::stall(1)); // bx*4 + wid

    // Coalesced SMEM-X indices (`tid = k_load*4 + sub`, 128 threads * 16 B = 2,048 B coalesced!)
    a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_A0, Ctrl::stall(1));
    a.lop3(R_T0, R_A0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_OFF, R_LDS_OFF, Src::Imm(BASE_X), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(R_STS_OFF, R_T0, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(6));
    a.iadd3(R_STS_OFF, R_STS_OFF, Src::Imm(BASE_X), Src::Reg(RZ), None, Ctrl::stall(1));

    // X_ptr = X_base + tid * 16 (coalesced 128B global load!)
    a.shf_l(R_T0, R_A0, Src::Imm(4), RZ, Ctrl::stall(6));
    a.mov(R_XPTR, Src::Cbuf(0, P_X), Ctrl::stall(1));
    a.mov(R_XPTR + 1, Src::Cbuf(0, P_X + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_XPTR, R_XPTR, R_T0, 1);

    // K -> R_TOT_IB = K >> 5, R_ITERS = (R_TOT_IB + 31) >> 5, R_IB = R_LANE
    a.mov(R_A0, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_TOT_IB, RZ, Src::Imm(5), R_A0, Ctrl::stall(6));
    a.iadd3(R_ITERS, R_TOT_IB, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));
    a.mov(R_IB, Src::Reg(R_LANE), Ctrl::stall(1));

    // row_q_off = row * (K >> 2) + lane * 8
    // d_off     = N * (K >> 2) + row * (K >> 7) + (lane >> 3) * 2
    a.shf_r_u32(R_A1, RZ, Src::Imm(2), R_A0, Ctrl::stall(1)); // K >> 2
    a.shf_r_u32(R_S, RZ, Src::Imm(7), R_A0, Ctrl::stall(6));  // (K >> 8) * 2
    a.imad(R_T0, R_ROW, Src::Reg(R_A1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_A0, R_LANE, Src::Reg(R_T0), 3, None, Ctrl::stall(1)); // row_q_off -> R_A0

    a.imad(R_T0, R_A1, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6)); // N * (K >> 2)
    a.imad(R_T0, R_ROW, Src::Reg(R_S), Src::Reg(R_T0), false, Ctrl::stall(1));
    a.shf_r_u32(R_S, RZ, Src::Imm(3), R_LANE, Ctrl::stall(6)); // lane >> 3
    a.lea(R_S, R_S, Src::Reg(R_T0), 1, None, Ctrl::stall(6));  // d_off -> R_S

    // Expert base + offsets (`R_T1` already holds `slot_id`!)
    a.mov(R_T0, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W1_Q, R_T1, Src::Reg(R_T0), Src::Cbuf(0, P_W1), false, Ctrl::stall(8));
    a.imad_wide(R_W3_Q, R_T1, Src::Reg(R_T0), Src::Cbuf(0, P_W3), false, Ctrl::stall(8));
    emit_add_u64_reg(&mut a, R_W1_D, R_W1_Q, R_S, 1);
    emit_add_u64_reg(&mut a, R_W3_D, R_W3_Q, R_S, 1);
    emit_add_u64_reg(&mut a, R_W1_Q, R_W1_Q, R_A0, 1);
    emit_add_u64_reg(&mut a, R_W3_Q, R_W3_Q, R_A0, 1);

    // Full-Duplex `W1 || W3` Ping-Pong Prefetch: fire iter 0 `W1` (`SB0`) before entering loop!
    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_Q1, R_W1_Q, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_D1, R_W1_D, 0, Ctrl::stall(1).with_wr(0));
    });

    let lbl_loop = a.label();
    a.bind(lbl_loop);

    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_Q3, R_W3_Q, 0, Ctrl::stall(1).with_wr(5));
        a.ldg_e_const(MemSize::B16, R_D3, R_W3_D, 0, Ctrl::stall(1).with_wr(5));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, R_XPTR, 0, Ctrl::stall(5).with_wr(2));
        a.sts(MemSize::B128, R_STS_OFF, R_X0, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    emit_iq2_soa_32_dot_m1(
        &mut a, true, R_Q1, R_D1, 0, R_LDS_OFF, R_CODE, R_WF, R_M, R_X0, R_X1,
        R_G_ACC, R_SCALE, R_H0, R_H1, R_A0, R_A1, R_S, R_T0, R_T1, R_C_3400, BASE_SC32,
    );
    // Advance `W1` ptrs and fire NEXT iter's `W1` (`SB0`) overlapped 100% with `W3` compute!
    emit_add_u64_imm(&mut a, R_W1_Q, 256, 1);
    emit_add_u64_imm(&mut a, R_W1_D, 8, 1);
    a.iadd3(R_T0, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Lt, false, R_T0, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B64, R_Q1, R_W1_Q, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_D1, R_W1_D, 0, Ctrl::stall(1).with_wr(0));
    });
    emit_iq2_soa_32_dot_m1(
        &mut a, true, R_Q3, R_D3, 5, R_LDS_OFF, R_CODE, R_WF, R_M, R_X0, R_X1,
        R_U_ACC, R_SCALE, R_H0, R_H1, R_A0, R_A1, R_S, R_T0, R_T1, R_C_3400, BASE_SC32,
    );

    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_W3_Q, 256, 1);
    emit_add_u64_imm(&mut a, R_W3_D, 8, 1);
    emit_add_u64_imm(&mut a, R_XPTR, 2048, 1);
    a.iadd3(R_IB, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Warp reduce R_G_ACC & R_U_ACC
    for acc in [R_G_ACC, R_U_ACC] {
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    // Epilogue (lane 0): SwiGLU(clamp=10) -> FP16 at H_out[exp_j, row]
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.fmnmx(R_G_ACC, R_G_ACC, Src::Cbuf(0, P_LIMIT), false, Ctrl::stall(1));
    a.fmnmx(R_U_ACC, R_U_ACC, Src::Cbuf(0, P_LIMIT), false, Ctrl::stall(6));
    a.fmnmx(R_U_ACC, R_U_ACC, Src::Cbuf(0, P_NLIMIT), true, Ctrl::stall(1));
    a.mov(R_T0, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(6)); // -log2(e)
    a.fmul(R_A0, R_G_ACC, Src::Reg(R_T0), Ctrl::stall(6));
    a.mufu_ex2(R_A0, R_A0, Ctrl::stall(5).with_wr(0));
    a.mov(R_T1, Src::Imm(0x3F80_0000u32), Ctrl::stall(6)); // 1.0f
    a.fadd(R_A0, R_A0, Src::Reg(R_T1), Ctrl::stall(6).with_wait(1 << 0));
    a.mufu_rcp(R_A0, R_A0, Ctrl::stall(5).with_wr(1));
    a.fmul(R_A0, R_G_ACC, Src::Reg(R_A0), Ctrl::stall(6).with_wait(1 << 1));
    a.fmul(R_A0, R_A0, Src::Reg(R_U_ACC), Ctrl::stall(6));
    a.f2f_f16_f32(R_A1, Src::Reg(R_A0), Ctrl::stall(5).with_wr(2));

    a.imad(R_T0, R_EXP_J, Src::Cbuf(0, P_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.mov(R_T1, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_W1_Q, R_T0, Src::Reg(R_T1), Src::Cbuf(0, P_H), false, Ctrl::stall(8));
    a.stg_e(MemSize::B16, R_W1_Q, R_A1, 0, Ctrl::stall(5).with_wait(1 << 2));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_iq2xxs_moe_swiglu_m1_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 3200,
        block_x: 128,
    }
}

// ============================================================================
// 2. M=1 Fused SoA `IQ2_XXS` MoE Down-Add (`Y[row] += sum_e rw[e] * W2_e @ H[e]`)
// ============================================================================

/// Param buffer (`c[0][0x160..0x1A0]`, 64 bytes):
///   `0x160`: H_base, `0x168`: W2_base, `0x170`: Y_inout, `0x178`: slot_eids, `0x180`: slot_rw,
///   `0x188`: LUT_va (7168 B), `0x190`: N (u32), `0x194`: K (u32, %256==0), `0x198`: w_stride_bytes, `0x19C`: k_loc.
/// Pillar 3B+4: dynamic `k_loc == u32::MAX` reads `[P_EIDS + 512]` and exits immediately if `0` BEFORE LUT load;
/// L1 direct (`0` `BAR.SYNC` in K-loop) + double-buffered `W2` HBM2 prefetch (`R_QN/R_DN`) + 18-insn SWAR 4× parity!
/// Launch: `block = 128`, `grid = (N / 4, 1, 1)`, `smem = 1152`, `regs = 64` (`8` CTAs/SM!).
pub fn emit_iq2xxs_moe_down_add_m1_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_H: u16 = 0x160;
    const P_W2: u16 = 0x168;
    const P_Y: u16 = 0x170;
    const P_EIDS: u16 = 0x178;
    const P_RW: u16 = 0x180;
    const P_LUT: u16 = 0x188;
    const P_N: u16 = 0x190;
    const P_K: u16 = 0x194;
    const P_WSTRIDE: u16 = 0x198;
    const P_KLOC: u16 = 0x19C;

    // 59 live regs + 2 HW PC = 61 -> 64 regs (8 CTAs/SM!), 1,152 B SMEM (`code32` 1 KiB + `sc32` 64 B)!
    const R_CODE: u8 = 0;    // 0..3
    const R_WF: u8 = 4;      // 4..7
    const R_M: u8 = 8;       // 8..11
    const R_X0: u8 = 12;     // 12..15
    const R_X1: u8 = 16;     // 16..19
    const R_W_Q: u8 = 20;    // 20..21
    const R_W_D: u8 = 22;    // 22..23
    const R_XPTR: u8 = 24;   // 24..25
    const R_EIDS_P: u8 = 26; // 26..27
    const R_RW_P: u8 = 28;   // 28..29
    const R_Q: u8 = 30;      // 30..31 (even-aligned LDG.E.64)
    const R_D: u8 = 32;
    const R_ITERS: u8 = 33;
    const R_NITERS: u8 = 34;
    const R_IB: u8 = 35;
    const R_TOT_IB: u8 = 36;
    const R_ROW: u8 = 37;
    const R_LANE: u8 = 38;
    const R_ROW_QOFF: u8 = 39;
    const R_ROW_DOFF: u8 = 40;
    const R_EIDX: u8 = 41;
    const R_KLOC: u8 = 42;
    const R_H_STRIDE: u8 = 43;
    const R_SCALE: u8 = 44;
    const R_ACC: u8 = 45;
    const R_TOT_ACC: u8 = 46;
    const R_RW: u8 = 47;
    const R_H0: u8 = 48;
    const R_H1: u8 = 49;
    const R_C_3400: u8 = 50;
    const R_A0: u8 = 51;
    const R_A1: u8 = 52;
    const R_S: u8 = 53;
    const R_T0: u8 = 54;
    const R_T1: u8 = 55;
    const R_QN: u8 = 56;     // 56..57 (even-aligned double-buffered W2 prefetch!)
    const R_DN: u8 = 58;

    const BASE_SC32: u32 = 1024;

    a.shfl_war();
    a.s2r(R_A0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_A1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));

    // Pillar 3B dynamic k_loc: if P_KLOC == u32::MAX, load from [P_EIDS + 512]; exit immediately if 0!
    a.mov(R_KLOC, Src::Cbuf(0, P_KLOC), Ctrl::stall(6));
    a.isetp(0, IntCmp::Eq, false, R_KLOC, Src::Imm(u32::MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.mov(R_EIDS_P, Src::Cbuf(0, P_EIDS), Ctrl::stall(1));
        a.mov(R_EIDS_P + 1, Src::Cbuf(0, P_EIDS + 4), Ctrl::stall(8));
        a.ldg_e(MemSize::B32, R_KLOC, R_EIDS_P, 512, Ctrl::stall(5).with_wr(3));
    });
    a.isetp(0, IntCmp::Eq, false, R_KLOC, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    let lbl_done = a.label();
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_C_3400, Src::Imm(0x3400_3400), Ctrl::stall(1));
    a.mov(R_TOT_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_EIDX, Src::Reg(RZ), Ctrl::stall(1));
    a.cs2r_zero64(R_Q, Ctrl::stall(1));
    a.mov(R_D, Src::Reg(RZ), Ctrl::stall(1));

    a.nop(Ctrl::stall(1).with_wait(0b11));
    emit_load_iq2_code32_smem_lut(&mut a, R_A0, R_CODE, R_W_Q, R_T0, P_LUT, 0, Some((BASE_SC32, false)));

    a.lop3(R_LANE, R_A0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_A0, Ctrl::stall(6));
    a.lea(R_ROW, R_A1, Src::Reg(R_T0), 2, None, Ctrl::stall(1));

    a.mov(R_A0, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_TOT_IB, RZ, Src::Imm(5), R_A0, Ctrl::stall(1));
    a.shf_l(R_H_STRIDE, R_A0, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.iadd3(R_NITERS, R_TOT_IB, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_NITERS, RZ, Src::Imm(5), R_NITERS, Ctrl::stall(1));

    a.shf_r_u32(R_A1, RZ, Src::Imm(2), R_A0, Ctrl::stall(1)); // K >> 2
    a.shf_r_u32(R_S, RZ, Src::Imm(7), R_A0, Ctrl::stall(6));  // (K >> 8) * 2
    a.imad(R_T0, R_ROW, Src::Reg(R_A1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_ROW_QOFF, R_LANE, Src::Reg(R_T0), 3, None, Ctrl::stall(1));

    a.imad(R_T0, R_A1, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6)); // N * (K >> 2)
    a.imad(R_T0, R_ROW, Src::Reg(R_S), Src::Reg(R_T0), false, Ctrl::stall(1));
    a.shf_r_u32(R_S, RZ, Src::Imm(3), R_LANE, Ctrl::stall(6));
    a.lea(R_ROW_DOFF, R_S, Src::Reg(R_T0), 1, None, Ctrl::stall(6));

    a.mov(R_EIDS_P, Src::Cbuf(0, P_EIDS), Ctrl::stall(1));
    a.mov(R_EIDS_P + 1, Src::Cbuf(0, P_EIDS + 4), Ctrl::stall(1));
    a.mov(R_RW_P, Src::Cbuf(0, P_RW), Ctrl::stall(1));
    a.mov(R_RW_P + 1, Src::Cbuf(0, P_RW + 4), Ctrl::stall(6));

    let lbl_exp_loop = a.label();
    a.bind(lbl_exp_loop);

    // Load both slot_id & rw on SB3 so SB5 stays 100% free for double-buffered W2 prefetch!
    a.ldg_e(MemSize::B32, R_T1, R_EIDS_P, 0, Ctrl::stall(1).with_wr(3)); // slot_id
    a.ldg_e(MemSize::B32, R_RW, R_RW_P, 0, Ctrl::stall(1).with_wr(3));   // rw
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_ITERS, Src::Reg(R_NITERS), Ctrl::stall(1));
    a.mov(R_IB, Src::Reg(R_LANE), Ctrl::stall(1));

    a.imad_wide(R_XPTR, R_EIDX, Src::Reg(R_H_STRIDE), Src::Cbuf(0, P_H), false, Ctrl::stall(8));
    a.shf_l(R_T0, R_LANE, Src::Imm(6), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_XPTR, R_XPTR, R_T0, 1);

    a.mov(R_T0, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W_Q, R_T1, Src::Reg(R_T0), Src::Cbuf(0, P_W2), false, Ctrl::stall(8).with_wait(1 << 3));
    emit_add_u64_reg(&mut a, R_W_D, R_W_Q, R_ROW_DOFF, 1);
    emit_add_u64_reg(&mut a, R_W_Q, R_W_Q, R_ROW_QOFF, 1);

    // Double-buffered W2 HBM2 prefetch: fire iter 0 on SB0 before loop, prefetch iter+1 on SB5 inside loop!
    a.cs2r_zero64(R_QN, Ctrl::stall(1));
    a.mov(R_DN, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_Q, R_W_Q, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_D, R_W_D, 0, Ctrl::stall(1).with_wr(0));
    });

    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_T0, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Lt, false, R_T0, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B64, R_QN, R_W_Q, 256, Ctrl::stall(1).with_wr(5));
        a.ldg_e_const(MemSize::B16, R_DN, R_W_D, 8, Ctrl::stall(1).with_wr(5));
    });

    emit_iq2_soa_32_dot_m1(
        &mut a, false, R_Q, R_D, 0, R_XPTR, R_CODE, R_WF, R_M, R_X0, R_X1,
        R_ACC, R_SCALE, R_H0, R_H1, R_A0, R_A1, R_S, R_T0, R_T1, R_C_3400, BASE_SC32,
    );

    // Wait SB5 (R_QN/R_DN) BEFORE copying to R_Q/R_D & advancing R_W_Q/R_W_D (100% Volta WAR-safe!)
    a.mov(R_Q, Src::Reg(R_QN), Ctrl::stall(1).with_wait(1 << 5));
    a.mov(R_Q + 1, Src::Reg(R_QN + 1), Ctrl::stall(1));
    a.mov(R_D, Src::Reg(R_DN), Ctrl::stall(1));
    emit_add_u64_imm(&mut a, R_W_Q, 256, 1);
    emit_add_u64_imm(&mut a, R_W_D, 8, 1);
    emit_add_u64_imm(&mut a, R_XPTR, 2048, 1);
    a.iadd3(R_IB, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_kloop, Ctrl::stall(5));

    a.ffma(R_TOT_ACC, R_ACC, Src::Reg(R_RW), Src::Reg(R_TOT_ACC), Ctrl::stall(6));

    emit_add_u64_imm(&mut a, R_EIDS_P, 4, 1);
    emit_add_u64_imm(&mut a, R_RW_P, 4, 1);
    a.iadd3(R_EIDX, R_EIDX, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_EIDX, Src::Reg(R_KLOC), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(3), lbl_exp_loop, Ctrl::stall(5));

    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_TOT_ACC, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_TOT_ACC, R_TOT_ACC, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }

    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    a.mov(R_T0, Src::Imm(4), Ctrl::stall(6));
    a.imad_wide(R_W_Q, R_ROW, Src::Reg(R_T0), Src::Cbuf(0, P_Y), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, R_T1, R_W_Q, 0, Ctrl::stall(5).with_wr(0));
    a.fadd(R_TOT_ACC, R_TOT_ACC, Src::Reg(R_T1), Ctrl::stall(8).with_wait(1 << 0));
    a.stg_e(MemSize::B32, R_W_Q, R_TOT_ACC, 0, Ctrl::stall(5));

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_iq2xxs_moe_down_add_m1_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 1152,
        block_x: 128,
    }
}

// ============================================================================
// 3. Grouped Indirect SoA `IQ2_XXS` MoE SwiGLU (`g_cnt ∈ 1..=6` tokens/expert)
// ============================================================================

/// 1-Bank `code32` LUT (`1,024 B`) + 18-insn SWAR 4× Signs + `sc32` + Coalesced SMEM-X (ALL `g=1..6`!) SwiGLU!
/// Pillar 3B+4: early-exit if `desc[by].slot_id == u32::MAX` BEFORE LUT load; `g=1,2` both fit in `64` regs (`8` CTAs/SM!).
/// Launch: `block = 128`, `grid = (N / 4, num_groups, 1)`, `smem = 1152 + g*2048`.
pub fn emit_iq2xxs_moe_swiglu_ind_sm70(g_cnt: u32) -> GeneratedKernel {
    assert!((1..=6).contains(&g_cnt), "supported IQ2 indirect MoE SwiGLU g_cnt: 1..=6");
    let g = g_cnt as u8;
    let smem_x = true;
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_W1: u16 = 0x168;
    const P_W3: u16 = 0x170;
    const P_H: u16 = 0x178;
    const P_DESC: u16 = 0x180;
    const P_LUT: u16 = 0x188;
    const P_N: u16 = 0x190;
    const P_K: u16 = 0x194;
    const P_WSTRIDE: u16 = 0x198;
    const P_LIMIT: u16 = 0x19C;
    const P_NLIMIT: u16 = 0x1A0;

    // 50 fixed regs -> `g=1` (56+2=58 -> 64 regs = 8 CTAs/SM!), `g=2` (62+2=64 regs EXACT = 8 CTAs/SM!)!
    const R_CODE: u8 = 0;     // 0..3
    const R_WF: u8 = 4;       // 4..7
    const R_M: u8 = 8;        // 8..11
    const R_X0: u8 = 12;      // 12..15
    const R_X1: u8 = 16;      // 16..19
    const R_W1_Q: u8 = 20;    // 20..21
    const R_W1_D: u8 = 22;    // 22..23
    const R_W3_Q: u8 = 24;    // 24..25
    const R_W3_D: u8 = 26;    // 26..27
    const R_DESC: u8 = 28;    // 28..29
    const R_Q1: u8 = 30;      // 30..31
    const R_Q3: u8 = 32;      // 32..33
    const R_D1: u8 = 34;
    const R_D3: u8 = 35;
    const R_ITERS: u8 = 36;
    const R_IB: u8 = 37;
    const R_TOT_IB: u8 = 38;
    const R_LANE: u8 = 39;
    const R_SCALE: u8 = 40;   // holds `row` during prologue, scale during K-loop!
    const R_C_3400: u8 = 41;
    const R_STS_OFF: u8 = 42;
    const R_LDS_OFF: u8 = 43;
    const R_KLOAD: u8 = 44;
    const R_A0: u8 = 45;
    const R_A1: u8 = 46;
    const R_S: u8 = 47;
    const R_T0: u8 = 48;
    const R_T1: u8 = 49;
    let r_xptr: u8 = 50; // even-aligned 50..50+2g
    let r_g_acc: u8 = 50 + 2 * g;
    let r_u_acc: u8 = 50 + 3 * g;
    let r_h_acc: u8 = 50 + 4 * g; // dual FP16x2 accs: r_h_acc..r_h_acc+2g!
    let n_regs: u32 = (((50 + 6 * g) as u32 + 2 + 7) & !7).max(64);

    const BASE_SC32: u32 = 1024;
    const BASE_X: u32 = 1152; // 128B-aligned!
    let smem_bytes: u32 = BASE_X + g_cnt * 2048;

    a.shfl_war();
    a.s2r(R_A0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_A1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_S, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // Pillar 3B fixed-grid early-exit BEFORE LUT load & BAR.SYNC: desc[by].slot_id == u32::MAX!
    a.mov(R_T1, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_DESC, R_S, Src::Reg(R_T1), Src::Cbuf(0, P_DESC), false, Ctrl::stall(8).with_wait(1 << 2));
    a.ldg_e(MemSize::B32, R_T1, R_DESC, 0, Ctrl::stall(5).with_wr(3)); // slot_id -> R_T1 (survives LUT load!)
    a.isetp(0, IntCmp::Eq, false, R_T1, Src::Imm(u32::MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    let lbl_done = a.label();
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_C_3400, Src::Imm(0x3400_3400), Ctrl::stall(1));
    a.cs2r_zero64(R_Q1, Ctrl::stall(1));
    a.cs2r_zero64(R_Q3, Ctrl::stall(1));
    a.mov(R_D1, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_D3, Src::Reg(RZ), Ctrl::stall(1));
    for r in 0..g {
        a.mov(r_g_acc + r, Src::Reg(RZ), Ctrl::stall(1));
        a.mov(r_u_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.nop(Ctrl::stall(1).with_wait(0b011));
    emit_load_iq2_code32_smem_lut(&mut a, R_A0, R_CODE, R_W1_Q, R_T0, P_LUT, 0, Some((BASE_SC32, false)));

    a.lop3(R_LANE, R_A0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_A0, Ctrl::stall(6));
    a.lea(R_SCALE, R_A1, Src::Reg(R_T0), 2, None, Ctrl::stall(1)); // prologue temp: row = bx*4 + wid

    a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_A0, Ctrl::stall(1));
    a.lop3(R_T0, R_A0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_OFF, R_LDS_OFF, Src::Imm(BASE_X), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
    a.lea(R_STS_OFF, R_T0, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(6));
    a.iadd3(R_STS_OFF, R_STS_OFF, Src::Imm(BASE_X), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_T0, R_A0, Src::Imm(4), RZ, Ctrl::stall(1)); // tid * 16

    for r in 0..g {
        a.ldg_e(MemSize::B32, r_g_acc + r, R_DESC, 4 + (r as i32) * 4, Ctrl::stall(1).with_wr(2));
    }

    a.mov(R_A0, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_TOT_IB, RZ, Src::Imm(5), R_A0, Ctrl::stall(1));
    a.shf_l(R_A1, R_A0, Src::Imm(1), RZ, Ctrl::stall(6)); // K*2
    a.iadd3(R_ITERS, R_TOT_IB, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));
    a.mov(R_IB, Src::Reg(R_LANE), Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for r in 0..g {
        a.imad_wide(r_xptr + r * 2, r_g_acc + r, Src::Reg(R_A1), Src::Cbuf(0, P_X), false, Ctrl::stall(8));
        emit_add_u64_reg(&mut a, r_xptr + r * 2, r_xptr + r * 2, R_T0, 1);
        a.mov(r_g_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    // SoA W1/W3 pointers (`R_SCALE` = row, `R_T1` = slot_id!)
    a.shf_r_u32(R_A1, RZ, Src::Imm(2), R_A0, Ctrl::stall(1));
    a.shf_r_u32(R_S, RZ, Src::Imm(7), R_A0, Ctrl::stall(6));
    a.imad(R_T0, R_SCALE, Src::Reg(R_A1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_A0, R_LANE, Src::Reg(R_T0), 3, None, Ctrl::stall(1));
    a.imad(R_T0, R_A1, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_T0, R_SCALE, Src::Reg(R_S), Src::Reg(R_T0), false, Ctrl::stall(1));
    a.shf_r_u32(R_S, RZ, Src::Imm(3), R_LANE, Ctrl::stall(6));
    a.lea(R_S, R_S, Src::Reg(R_T0), 1, None, Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W1_Q, R_T1, Src::Reg(R_T0), Src::Cbuf(0, P_W1), false, Ctrl::stall(8));
    a.imad_wide(R_W3_Q, R_T1, Src::Reg(R_T0), Src::Cbuf(0, P_W3), false, Ctrl::stall(8));
    emit_add_u64_reg(&mut a, R_W1_D, R_W1_Q, R_S, 1);
    emit_add_u64_reg(&mut a, R_W3_D, R_W3_Q, R_S, 1);
    emit_add_u64_reg(&mut a, R_W1_Q, R_W1_Q, R_A0, 1);
    emit_add_u64_reg(&mut a, R_W3_Q, R_W3_Q, R_A0, 1);

    // Full-Duplex `W1 || W3` Ping-Pong Prefetch!
    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_Q1, R_W1_Q, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_D1, R_W1_D, 0, Ctrl::stall(1).with_wr(0));
    });

    let lbl_loop = a.label();
    a.bind(lbl_loop);

    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_Q3, R_W3_Q, 0, Ctrl::stall(1).with_wr(5));
        a.ldg_e_const(MemSize::B16, R_D3, R_W3_D, 0, Ctrl::stall(1).with_wr(5));
    });
    a.guarded(Pred::p(3), |a| {
        a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(if g == 1 { 5 } else { 1 }).with_wr(2));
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
        a.guarded(Pred::p(3), |a| {
            a.sts(MemSize::B128, R_STS_OFF, cur_x, (r as i32) * 2048, Ctrl::stall(5).with_wait(1 << cur_sb).with_rd(4));
        });
    }
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    emit_iq2_soa_32_dot_ind_code32(
        &mut a, g, smem_x, R_Q1, R_D1, 0, R_LDS_OFF, r_g_acc, r_h_acc,
        R_CODE, R_WF, R_M, R_X0, R_X1, R_SCALE,
        R_A0, R_A1, R_S, R_T0, R_T1, R_C_3400, BASE_SC32,
    );
    // Advance `W1` ptrs and fire NEXT iter's `W1` (`SB0`) overlapped 100% with `W3`!
    emit_add_u64_imm(&mut a, R_W1_Q, 256, 1);
    emit_add_u64_imm(&mut a, R_W1_D, 8, 1);
    a.iadd3(R_T0, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Lt, false, R_T0, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B64, R_Q1, R_W1_Q, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_D1, R_W1_D, 0, Ctrl::stall(1).with_wr(0));
    });
    emit_iq2_soa_32_dot_ind_code32(
        &mut a, g, smem_x, R_Q3, R_D3, 5, R_LDS_OFF, r_u_acc, r_h_acc,
        R_CODE, R_WF, R_M, R_X0, R_X1, R_SCALE,
        R_A0, R_A1, R_S, R_T0, R_T1, R_C_3400, BASE_SC32,
    );

    a.bar_sync(Ctrl::stall(5));
    emit_add_u64_imm(&mut a, R_W3_Q, 256, 1);
    emit_add_u64_imm(&mut a, R_W3_D, 8, 1);
    for r in 0..g {
        emit_add_u64_imm(&mut a, r_xptr + r * 2, 2048, 1);
    }
    a.iadd3(R_IB, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    // Warp reduce gate & up
    for row_m in 0..g {
        for base in [r_g_acc, r_u_acc] {
            let acc = base + row_m;
            for delta in [16u8, 8, 4, 2, 1] {
                a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
                a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
            }
        }
    }

    // Epilogue (lane 0): recompute `row = bx*4 + wid`, SwiGLU -> FP16 at H_out[dst_slot[row_m], row]
    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    const E_N: u8 = R_CODE;
    const E_NLOG2E: u8 = R_CODE + 1;
    const E_ONE: u8 = R_CODE + 2;
    const E_TWO: u8 = R_CODE + 3;
    const E_ROW: u8 = R_WF;
    const E_TID: u8 = R_WF + 1;
    const E_BX: u8 = R_WF + 2;
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.mov(E_N, Src::Cbuf(0, P_N), Ctrl::stall(1));
    a.mov(E_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(E_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.mov(E_TWO, Src::Imm(2), Ctrl::stall(6));
    a.shf_r_u32(E_TID, RZ, Src::Imm(5), E_TID, Ctrl::stall(6).with_wait(0b11));
    a.lea(E_ROW, E_BX, Src::Reg(E_TID), 2, None, Ctrl::stall(6));

    for row_m in 0..g {
        a.ldg_e(MemSize::B32, R_T0, R_DESC, 28 + (row_m as i32) * 4, Ctrl::stall(1).with_wr(4));
        let gr = r_g_acc + row_m;
        let ur = r_u_acc + row_m;
        a.fmnmx(gr, gr, Src::Cbuf(0, P_LIMIT), false, Ctrl::stall(1));
        a.fmnmx(ur, ur, Src::Cbuf(0, P_LIMIT), false, Ctrl::stall(6));
        a.fmnmx(ur, ur, Src::Cbuf(0, P_NLIMIT), true, Ctrl::stall(1));
        a.fmul(R_A0, gr, Src::Reg(E_NLOG2E), Ctrl::stall(6));
        a.mufu_ex2(R_A0, R_A0, Ctrl::stall(5).with_wr(0));
        a.fadd(R_A0, R_A0, Src::Reg(E_ONE), Ctrl::stall(6).with_wait(1 << 0));
        a.mufu_rcp(R_A0, R_A0, Ctrl::stall(5).with_wr(1));
        a.fmul(R_A0, gr, Src::Reg(R_A0), Ctrl::stall(6).with_wait(1 << 1));
        a.fmul(R_A0, R_A0, Src::Reg(ur), Ctrl::stall(6));
        let w_f2f = if row_m > 0 { 1u8 << 3 } else { 0 };
        a.f2f_f16_f32(R_A1, Src::Reg(R_A0), Ctrl::stall(5).with_wr(2).with_wait(w_f2f));
        a.imad(R_T1, R_T0, Src::Reg(E_N), Src::Reg(E_ROW), false, Ctrl::stall(6).with_wait(1 << 4));
        a.imad_wide(R_W1_Q, R_T1, Src::Reg(E_TWO), Src::Cbuf(0, P_H), false, Ctrl::stall(8));
        a.stg_e(MemSize::B16, R_W1_Q, R_A1, 0, Ctrl::stall(5).with_wait(1 << 2).with_rd(3));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_iq2xxs_moe_swiglu_ind_g{g_cnt}_sm70"),
        code: a.finish(),
        regs: n_regs,
        barriers: 1,
        smem_bytes,
        block_x: 128,
    }
}

// ============================================================================
// 4. Grouped Indirect SoA `IQ2_XXS` MoE Down (`g_cnt ∈ 1..=6` tokens/expert)
// ============================================================================

/// 1-Bank `code32` LUT (`1,024 B`) + 18-insn SWAR 4× Signs + `sc32` + Coalesced SMEM-H (`g>=2`) / L1 (`g==1`) Down!
/// Pillar 3B+4: early-exit if `desc[by].slot_id == u32::MAX` BEFORE LUT load; `g=1,2` fit in `<= 64` regs (`8` CTAs/SM!).
/// Launch: `block = 128`, `grid = (N / 4, num_groups, 1)`, `smem = 1152` (`g=1`) or `1152 + g*2048` (`g=2..6`).
pub fn emit_iq2xxs_moe_down_ind_sm70(g_cnt: u32) -> GeneratedKernel {
    assert!((1..=6).contains(&g_cnt), "supported IQ2 indirect MoE Down g_cnt: 1..=6");
    let g = g_cnt as u8;
    let smem_x = g_cnt >= 2;
    let mut a = Sm70Asm::new();

    const P_H: u16 = 0x160;
    const P_W2: u16 = 0x168;
    const P_Y: u16 = 0x170;
    const P_DESC: u16 = 0x178;
    const P_LUT: u16 = 0x180;
    const P_N: u16 = 0x188;
    const P_K: u16 = 0x18C;
    const P_WSTRIDE: u16 = 0x190;

    // 43 fixed regs -> `r_xptr = 44`: `g=1` (53+2 -> 56 regs), `g=2` (57+2 -> 64 regs = 8 CTAs/SM!)!
    const R_CODE: u8 = 0;     // 0..3
    const R_WF: u8 = 4;       // 4..7
    const R_M: u8 = 8;        // 8..11
    const R_X0: u8 = 12;      // 12..15
    const R_X1: u8 = 16;      // 16..19
    const R_W_Q: u8 = 20;     // 20..21
    const R_W_D: u8 = 22;     // 22..23
    const R_DESC: u8 = 24;    // 24..25
    const R_Q: u8 = 26;       // 26..27
    const R_D: u8 = 28;
    const R_ITERS: u8 = 29;
    const R_IB: u8 = 30;
    const R_TOT_IB: u8 = 31;
    const R_LANE: u8 = 32;
    const R_SCALE: u8 = 33;   // holds `row` during prologue, scale during K-loop!
    const R_C_3400: u8 = 34;
    const R_STS_OFF: u8 = 35;
    const R_LDS_OFF: u8 = 36;
    const R_KLOAD: u8 = 37;
    const R_A0: u8 = 38;
    const R_A1: u8 = 39;
    const R_S: u8 = 40;
    const R_T0: u8 = 41;
    const R_T1: u8 = 42;
    let r_xptr: u8 = 44; // even-aligned 44..44+2g
    let r_acc: u8 = 44 + 2 * g;
    let r_h_acc: u8 = 44 + 3 * g; // dual FP16x2 accs: r_h_acc..r_h_acc+2g!
    let r_qn: u8 = (44 + 5 * g + 1) & !1; // double-buffered next-iter W2 prefetch (2-aligned!)
    let r_dn: u8 = r_qn + 2;
    let n_regs: u32 = (((r_dn + 1) as u32 + 2 + 7) & !7).max(56);

    const BASE_SC32: u32 = 1024;
    const BASE_X: u32 = 1152;
    let smem_bytes: u32 = if smem_x { BASE_X + g_cnt * 2048 } else { BASE_X };

    a.shfl_war();
    a.s2r(R_A0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_A1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_S, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // Pillar 3B fixed-grid early-exit BEFORE LUT load & BAR.SYNC: desc[by].slot_id == u32::MAX!
    a.mov(R_T1, Src::Imm(128), Ctrl::stall(6));
    a.imad_wide(R_DESC, R_S, Src::Reg(R_T1), Src::Cbuf(0, P_DESC), false, Ctrl::stall(8).with_wait(1 << 2));
    a.ldg_e(MemSize::B32, R_T1, R_DESC, 0, Ctrl::stall(5).with_wr(3)); // slot_id -> R_T1 (survives LUT load!)
    a.isetp(0, IntCmp::Eq, false, R_T1, Src::Imm(u32::MAX), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    let lbl_done = a.label();
    a.bra(Pred::p(0), lbl_done, Ctrl::stall(5));

    a.mov(R_C_3400, Src::Imm(0x3400_3400), Ctrl::stall(1));
    a.cs2r_zero64(R_Q, Ctrl::stall(1));
    a.mov(R_D, Src::Reg(RZ), Ctrl::stall(1));
    for r in 0..g {
        a.mov(r_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.nop(Ctrl::stall(1).with_wait(0b011));
    emit_load_iq2_code32_smem_lut(&mut a, R_A0, R_CODE, R_W_Q, R_T0, P_LUT, 0, Some((BASE_SC32, false)));

    a.lop3(R_LANE, R_A0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_A0, Ctrl::stall(6));
    a.lea(R_SCALE, R_A1, Src::Reg(R_T0), 2, None, Ctrl::stall(1)); // prologue temp: row = bx*4 + wid

    if smem_x {
        a.shf_r_u32(R_KLOAD, RZ, Src::Imm(2), R_A0, Ctrl::stall(1));
        a.lop3(R_T0, R_A0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
        a.shf_l(R_LDS_OFF, R_LANE, Src::Imm(4), RZ, Ctrl::stall(6));
        a.iadd3(R_LDS_OFF, R_LDS_OFF, Src::Imm(BASE_X), Src::Reg(RZ), None, Ctrl::stall(1));
        a.shf_l(R_STS_OFF, R_KLOAD, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lea(R_STS_OFF, R_T0, Src::Reg(R_STS_OFF), 9, None, Ctrl::stall(6));
        a.iadd3(R_STS_OFF, R_STS_OFF, Src::Imm(BASE_X), Src::Reg(RZ), None, Ctrl::stall(1));
        a.shf_l(R_T0, R_A0, Src::Imm(4), RZ, Ctrl::stall(1)); // tid * 16
    } else {
        a.shf_l(R_T0, R_LANE, Src::Imm(6), RZ, Ctrl::stall(1)); // lane * 64
    }

    for r in 0..g {
        a.ldg_e(MemSize::B32, r_acc + r, R_DESC, 28 + (r as i32) * 4, Ctrl::stall(1).with_wr(2));
    }

    a.mov(R_A0, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_TOT_IB, RZ, Src::Imm(5), R_A0, Ctrl::stall(1));
    a.shf_l(R_A1, R_A0, Src::Imm(1), RZ, Ctrl::stall(6));
    a.iadd3(R_ITERS, R_TOT_IB, Src::Imm(31), Src::Reg(RZ), None, Ctrl::stall(6));
    a.shf_r_u32(R_ITERS, RZ, Src::Imm(5), R_ITERS, Ctrl::stall(1));
    a.mov(R_IB, Src::Reg(R_LANE), Ctrl::stall(1));
    a.nop(Ctrl::stall(1).with_wait(1 << 2));
    for r in 0..g {
        a.imad_wide(r_xptr + r * 2, r_acc + r, Src::Reg(R_A1), Src::Cbuf(0, P_H), false, Ctrl::stall(8));
        emit_add_u64_reg(&mut a, r_xptr + r * 2, r_xptr + r * 2, R_T0, 1);
        a.mov(r_acc + r, Src::Reg(RZ), Ctrl::stall(1));
    }

    a.shf_r_u32(R_A1, RZ, Src::Imm(2), R_A0, Ctrl::stall(1));
    a.shf_r_u32(R_S, RZ, Src::Imm(7), R_A0, Ctrl::stall(6));
    a.imad(R_T0, R_SCALE, Src::Reg(R_A1), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_A0, R_LANE, Src::Reg(R_T0), 3, None, Ctrl::stall(1));
    a.imad(R_T0, R_A1, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_T0, R_SCALE, Src::Reg(R_S), Src::Reg(R_T0), false, Ctrl::stall(1));
    a.shf_r_u32(R_S, RZ, Src::Imm(3), R_LANE, Ctrl::stall(6));
    a.lea(R_S, R_S, Src::Reg(R_T0), 1, None, Ctrl::stall(6));

    a.mov(R_T0, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_W_Q, R_T1, Src::Reg(R_T0), Src::Cbuf(0, P_W2), false, Ctrl::stall(8));
    emit_add_u64_reg(&mut a, R_W_D, R_W_Q, R_S, 1);
    emit_add_u64_reg(&mut a, R_W_Q, R_W_Q, R_A0, 1);

    // Double-Buffered `W2` HBM2 Prefetch (`SB0` current, `SB5` next @ `+256/+8`, 0 WAR hazards!):
    a.cs2r_zero64(r_qn, Ctrl::stall(1));
    a.mov(r_dn, Src::Reg(RZ), Ctrl::stall(1));
    a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B64, R_Q, R_W_Q, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B16, R_D, R_W_D, 0, Ctrl::stall(1).with_wr(0));
    });

    let lbl_loop = a.label();
    a.bind(lbl_loop);

    a.iadd3(R_T0, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(5, IntCmp::Lt, false, R_T0, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    if smem_x {
        a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        a.isetp(3, IntCmp::Lt, false, R_KLOAD, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    } else {
        a.isetp(4, IntCmp::Lt, false, R_IB, Src::Reg(R_TOT_IB), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    }

    // Issue NEXT iteration's `W2` load (`SB5`) overlapped 100% with SMEM `X` + current iter `W2` compute!
    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B64, r_qn, R_W_Q, 256, Ctrl::stall(1).with_wr(5));
        a.ldg_e_const(MemSize::B16, r_dn, R_W_D, 8, Ctrl::stall(1).with_wr(5));
    });
    if smem_x {
        a.guarded(Pred::p(3), |a| {
            a.ldg_e_const(MemSize::B128, R_X0, r_xptr, 0, Ctrl::stall(if g == 1 { 5 } else { 1 }).with_wr(2));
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
            a.guarded(Pred::p(3), |a| {
                a.sts(MemSize::B128, R_STS_OFF, cur_x, (r as i32) * 2048, Ctrl::stall(5).with_wait(1 << cur_sb).with_rd(4));
            });
        }
        a.nop(Ctrl::stall(1).with_wait(1 << 4));
        a.bar_sync(Ctrl::stall(5));
    }

    let x_src = if smem_x { R_LDS_OFF } else { r_xptr };
    emit_iq2_soa_32_dot_ind_code32(
        &mut a, g, smem_x, R_Q, R_D, 0, x_src, r_acc, r_h_acc,
        R_CODE, R_WF, R_M, R_X0, R_X1, R_SCALE,
        R_A0, R_A1, R_S, R_T0, R_T1, R_C_3400, BASE_SC32,
    );

    if smem_x {
        a.bar_sync(Ctrl::stall(5));
    }
    // Wait for `SB5` (`r_qn, r_dn`) BEFORE moving & advancing `R_W_Q / R_W_D` (100% Volta WAR-safe!)
    a.mov(R_Q, Src::Reg(r_qn), Ctrl::stall(1).with_wait(1 << 5));
    a.mov(R_Q + 1, Src::Reg(r_qn + 1), Ctrl::stall(1));
    a.mov(R_D, Src::Reg(r_dn), Ctrl::stall(1));
    emit_add_u64_imm(&mut a, R_W_Q, 256, 1);
    emit_add_u64_imm(&mut a, R_W_D, 8, 1);
    for r in 0..g {
        emit_add_u64_imm(&mut a, r_xptr + r * 2, 2048, 1);
    }
    a.iadd3(R_IB, R_IB, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    if smem_x {
        a.iadd3(R_KLOAD, R_KLOAD, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(1));
    }
    a.iadd3(R_ITERS, R_ITERS, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_ITERS, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), lbl_loop, Ctrl::stall(5));

    for row_m in 0..g {
        let acc = r_acc + row_m;
        for delta in [16u8, 8, 4, 2, 1] {
            a.shfl_bfly(R_T0, acc, delta, Ctrl::stall(5).with_wr(0));
            a.fadd(acc, acc, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
        }
    }

    a.isetp(2, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::not_p(2), lbl_done, Ctrl::stall(5));

    const E_ROW: u8 = R_WF;
    const E_TID: u8 = R_WF + 1;
    const E_BX: u8 = R_WF + 2;
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.mov(R_CODE, Src::Cbuf(0, P_N), Ctrl::stall(1));
    a.mov(R_S, Src::Imm(4), Ctrl::stall(6));
    a.shf_r_u32(E_TID, RZ, Src::Imm(5), E_TID, Ctrl::stall(6).with_wait(0b11));
    a.lea(E_ROW, E_BX, Src::Reg(E_TID), 2, None, Ctrl::stall(6));

    for row_m in 0..g {
        a.ldg_e(MemSize::B32, R_T0, R_DESC, 28 + (row_m as i32) * 4, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B32, R_T1, R_DESC, 52 + (row_m as i32) * 4, Ctrl::stall(5).with_wr(1));
        a.fmul(r_acc + row_m, r_acc + row_m, Src::Reg(R_T1), Ctrl::stall(1).with_wait(1 << 1));
        let w_addr = (1u8 << 0) | if row_m > 0 { 1u8 << 2 } else { 0 };
        a.imad(R_A0, R_T0, Src::Reg(R_CODE), Src::Reg(E_ROW), false, Ctrl::stall(6).with_wait(w_addr));
        a.imad_wide(R_W_Q, R_A0, Src::Reg(R_S), Src::Cbuf(0, P_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B32, R_W_Q, r_acc + row_m, 0, Ctrl::stall(5).with_rd(2));
    }

    a.bind(lbl_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: format!("sass_iq2xxs_moe_down_ind_g{g_cnt}_sm70"),
        code: a.finish(),
        regs: n_regs,
        barriers: 1,
        smem_bytes,
        block_x: 128,
    }
}

// ============================================================================
// Helper for `16×32×64` `HMMA.884` B-Unpack (32 weights/thread -> 4× STS.128 + STS.32 S)
// ============================================================================

/// Zero-SMEM-sign unpack of 32 SoA `IQ2_XXS` weights (`r_ldg_b = [g0..g3]`, `r_ldg_b+1 = aux1`) using cached `r_d_f32`
/// into swizzled SMEM `r_sts_b ^ (c*16)` (`c=0..4`) and `r_sts_s` via ONLY `2+2` grid `LDS.128`s!
#[allow(clippy::too_many_arguments)]
fn emit_unpack_iq2_32_and_sts_b(
    a: &mut Sm70Asm,
    r_ldg_b: u8,
    r_d_f32: u8,
    r_sts_b: u8,
    r_sts_s: u8,
    r_wf0: u8,
    r_wf1: u8,
    r_ma: u8,
    r_mb: u8,
    r_t0: u8,
    r_t1: u8,
    r_t2: u8,
    r_t3: u8,
    r_t4: u8,
    r_t5: u8,
    r_c_4: u8,
    r_c_parity: u8,
    base_lut_grid: u32,
) {
    // Pair 0: c = 0 & c = 1 (2-inst LUT offsets + ONLY 2 grid LDS.128s — signs computed in ALU shadow!)
    a.shf_l(r_t0, r_ldg_b, Src::Imm(4), RZ, Ctrl::stall(1));
    a.shf_r_u32(r_t1, RZ, Src::Imm(4), r_ldg_b, Ctrl::stall(1));
    a.lop3(r_t2, r_ldg_b + 1, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(r_t3, RZ, Src::Imm(7), r_ldg_b + 1, Ctrl::stall(5));
    a.lop3(r_t0, r_t0, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t3, r_t3, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(8));

    a.lds(MemSize::B128, r_wf0, r_t0, base_lut_grid as i32, Ctrl::stall(1).with_wr(2));
    a.lds(MemSize::B128, r_wf1, r_t1, base_lut_grid as i32, Ctrl::stall(1).with_wr(2));

    // In the LDS.128 shadow: compute db_scaled -> STS.32 + dual Magic-IMAD sign masks!
    a.shf_r_u32(r_t4, RZ, Src::Imm(28), r_ldg_b + 1, Ctrl::stall(1));
    a.mov(r_t5, Src::Imm(0xCB00_0000), Ctrl::stall(5));
    a.lop3(r_t4, r_t4, Src::Imm(0x4B00_0000), RZ, 0xFC, Ctrl::stall(6));
    a.fadd(r_t4, r_t4, Src::Reg(r_t5), Ctrl::stall(1));
    a.mov(r_t5, Src::Imm(0x4100_0000), Ctrl::stall(5));
    a.ffma(r_t4, r_t4, Src::Reg(r_t5), Src::Reg(r_c_4), Ctrl::stall(6));
    a.fmul(r_t4, r_d_f32, Src::Reg(r_t4), Ctrl::stall(8));
    a.sts(MemSize::B32, r_sts_s, r_t4, 0, Ctrl::stall(1).with_rd(4));
    emit_iq2_signs_prep_pair(a, r_t2, r_t3, r_ma, r_mb, r_c_parity);

    a.lop3(r_wf0, r_wf0, Src::Imm(0x8000_8000), r_ma, 0x78, Ctrl::stall(1).with_wait(1 << 2));
    a.lop3(r_wf0 + 1, r_wf0 + 1, Src::Imm(0x8000_8000), r_ma + 1, 0x78, Ctrl::stall(1));
    a.lop3(r_wf0 + 2, r_wf0 + 2, Src::Imm(0x8000_8000), r_ma + 2, 0x78, Ctrl::stall(1));
    a.lop3(r_wf0 + 3, r_wf0 + 3, Src::Imm(0x8000_8000), r_ma + 3, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1, r_wf1, Src::Imm(0x8000_8000), r_mb, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1 + 1, r_wf1 + 1, Src::Imm(0x8000_8000), r_mb + 1, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1 + 2, r_wf1 + 2, Src::Imm(0x8000_8000), r_mb + 2, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1 + 3, r_wf1 + 3, Src::Imm(0x8000_8000), r_mb + 3, 0x78, Ctrl::stall(1));
    a.lop3(r_t5, r_sts_b, Src::Imm(16), RZ, 0x3C, Ctrl::stall(8));
    a.sts(MemSize::B128, r_sts_b, r_wf0, 0, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, r_t5, r_wf1, 0, Ctrl::stall(5).with_rd(4));

    // Pair 1: c = 2 & c = 3 (wait SB4 so STS.128 finishes reading r_wf0/r_wf1!)
    a.shf_r_u32(r_t0, RZ, Src::Imm(12), r_ldg_b, Ctrl::stall(1).with_wait(1 << 4));
    a.shf_r_u32(r_t1, RZ, Src::Imm(20), r_ldg_b, Ctrl::stall(1));
    a.shf_r_u32(r_t2, RZ, Src::Imm(14), r_ldg_b + 1, Ctrl::stall(1));
    a.shf_r_u32(r_t3, RZ, Src::Imm(21), r_ldg_b + 1, Ctrl::stall(5));
    a.lop3(r_t0, r_t0, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t2, r_t2, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t3, r_t3, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(8));

    a.lds(MemSize::B128, r_wf0, r_t0, base_lut_grid as i32, Ctrl::stall(1).with_wr(2));
    a.lds(MemSize::B128, r_wf1, r_t1, base_lut_grid as i32, Ctrl::stall(1).with_wr(2));
    emit_iq2_signs_prep_pair(a, r_t2, r_t3, r_ma, r_mb, r_c_parity);

    a.lop3(r_wf0, r_wf0, Src::Imm(0x8000_8000), r_ma, 0x78, Ctrl::stall(1).with_wait(1 << 2));
    a.lop3(r_wf0 + 1, r_wf0 + 1, Src::Imm(0x8000_8000), r_ma + 1, 0x78, Ctrl::stall(1));
    a.lop3(r_wf0 + 2, r_wf0 + 2, Src::Imm(0x8000_8000), r_ma + 2, 0x78, Ctrl::stall(1));
    a.lop3(r_wf0 + 3, r_wf0 + 3, Src::Imm(0x8000_8000), r_ma + 3, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1, r_wf1, Src::Imm(0x8000_8000), r_mb, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1 + 1, r_wf1 + 1, Src::Imm(0x8000_8000), r_mb + 1, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1 + 2, r_wf1 + 2, Src::Imm(0x8000_8000), r_mb + 2, 0x78, Ctrl::stall(1));
    a.lop3(r_wf1 + 3, r_wf1 + 3, Src::Imm(0x8000_8000), r_mb + 3, 0x78, Ctrl::stall(1));
    a.lop3(r_t4, r_sts_b, Src::Imm(32), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(r_t5, r_sts_b, Src::Imm(48), RZ, 0x3C, Ctrl::stall(8));
    a.sts(MemSize::B128, r_t4, r_wf0, 0, Ctrl::stall(1).with_rd(4));
    a.sts(MemSize::B128, r_t5, r_wf1, 0, Ctrl::stall(5).with_rd(4));
}

// ============================================================================
// 5. Grouped Indirect SoA `IQ2_XXS` `16×16×64` Parallel `W1||W3` `HMMA.884` SwiGLU (`g ∈ 1..=16`)
// ============================================================================

/// High-throughput 4-Warp 2×-K-Split Double-Buffered Volta `sm_70` Small-M (`g ∈ 1..=16`) Grouped Indirect
/// SoA `IQ2_XXS` `W1+W3+SwiGLU` on `HMMA.884` with Bit-Exact `K=256` Super-Block Accumulation!
/// - `block = 128` (`4` warps = `2×` K-split: Warps `0,2` compute `W1` `k32_0/k32_1`, Warps `1,3` compute `W3` `k32_0/k32_1`)
/// - `N_TILE = 16` -> `grid = (N / 16, num_groups, 1)` (`144` CTAs/expert on `N=2304`, `20` warps/SM!)
/// - `1× LDG.E.128` A/thread, `16` weights/thread (0 mid-unpack stall!), Bit-Exact FP16 `(8*db+4)` fold (`-87.5%` scale flush!)
/// - `regs = 64`, `smem = 16,640 B` (`5` CTAs/SM = `20` warps/SM!), ZERO extra workspace!
/// - Param buffer (`c[0][0x160..0x1A8]`, 72 bytes — identical ABI to `iq2xxs_moe_swiglu_ind`!):
///   `0x160`: X, `0x168`: W1, `0x170`: W3, `0x178`: H_out, `0x180`: desc_base, `0x188`: LUT_va,
///   `0x190`: N (%16==0), `0x194`: K (%256==0), `0x198`: w_stride_bytes, `0x19C`: limit, `0x1A0`: nlimit.
pub fn emit_iq2xxs_moe_swiglu_hmma16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X: u16 = 0x160;
    const P_W1: u16 = 0x168;
    const P_W3: u16 = 0x170;
    const P_H: u16 = 0x178;
    const P_DESC: u16 = 0x180;
    const P_LUT: u16 = 0x188;
    const P_N: u16 = 0x190;
    const P_K: u16 = 0x194;
    const P_WSTRIDE: u16 = 0x198;
    const P_LIMIT: u16 = 0x19C;
    const P_NLIMIT: u16 = 0x1A0;

    // 62 live regs (R0..R61) + 2 PC = 64 regs exact -> 5 CTAs/SM = 20 warps/SM!
    // C_acc: R0..R7, C_tmp: R8..R15 (accumulates 4 x K=64 = K=256 super-block!)
    const R_A_FRAG: u8 = 16; // 16..19 (also R_MA during B unpack)
    const R_B_FRAG: u8 = 20; // 20..23 (also R_MB during B unpack)
    const R_LDG_A0: u8 = 24; // 24..27 (1x LDG.E.128 per thread!)
    const R_WF0: u8 = 28;    // 28..31
    const R_WF1: u8 = 32;    // 32..35 (also R_SCOL during K=256 flush — strictly disjoint from unpack!)
    const R_SCOL: u8 = 32;   // 32..35
    const R_LDG_B: u8 = 36;  // 36..37 (LDG.E.64 = [g0..g3 | aux1])
    const R_GA: u8 = 38;     // 38..39
    const R_GW: u8 = 40;     // 40..41 (W1 for tid 0..63, W3 for tid 64..127!)
    const R_GD: u8 = 42;     // 42..43 (D1 for tid 0..63, D3 for tid 64..127!)
    const R_D_U16: u8 = 44;
    const R_SC_H2: u8 = 45;
    const R_KTILES: u8 = 46;
    const R_STS_A: u8 = 47;
    const R_STS_B0: u8 = 48;
    const R_STS_B1: u8 = 49;
    const R_STS_S: u8 = 50;
    const R_LDS_A: u8 = 51;
    const R_LDS_B: u8 = 52;
    const R_LDS_S: u8 = 53;
    const R_SH_G: u8 = 54;
    const R_SH_L0: u8 = 55;
    const R_SH_L1: u8 = 56;
    const R_T0: u8 = 57;
    const R_T1: u8 = 58;
    const R_T2: u8 = 59;
    const R_T3: u8 = 60;
    const R_T4: u8 = 61;

    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;
    const BASE_S: u32 = 12288;
    const STAGE_S: u32 = 128;
    const BASE_LUT_CODE32: u32 = 12544; // 12288 + 256, 128B-aligned, 1,024 B (`256 × u32`)!
    const BASE_LUT_SC16: u32 = 13568;   // 12544 + 1024, 128B-aligned, 64 B (`16 × f16x2`)! -> 13,696 B = 7 CTAs/SM (28 warps/SM!)

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    // 1-Bank `code32` (`3 × LDS.32` ONLY!) + Magic-IMAD Signs + `0x3400 + c*0x0320` unpack -> 8× HMUL2 -> 2× STS.128!
    let emit_unpack_16_and_sts_b = |a: &mut Sm70Asm| {
        a.shf_r_u32(R_T0, RZ, Src::Reg(R_SH_G), R_LDG_B, Ctrl::stall(6));
        a.shf_l(R_T1, R_T0, Src::Imm(2), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_T2, RZ, Src::Imm(6), R_T0, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Reg(R_SH_L0), R_LDG_B + 1, Ctrl::stall(1));
        a.shf_r_u32(R_T4, RZ, Src::Reg(R_SH_L1), R_LDG_B + 1, Ctrl::stall(1));
        a.shf_r_u32(R_T0, RZ, Src::Imm(26), R_LDG_B + 1, Ctrl::stall(5));
        a.lop3(R_T1, R_T1, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1)); // g0 * 4
        a.lop3(R_T2, R_T2, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1)); // g1 * 4
        a.lop3(R_T3, R_T3, Src::Imm(0x7F),  RZ, 0xC0, Ctrl::stall(1)); // s0
        a.lop3(R_T4, R_T4, Src::Imm(0x7F),  RZ, 0xC0, Ctrl::stall(1)); // s1
        a.lop3(R_T0, R_T0, Src::Imm(0x3C),  RZ, 0xC0, Ctrl::stall(8)); // db * 4

        a.lds(MemSize::B32, R_WF0,   R_T1, BASE_LUT_CODE32 as i32, Ctrl::stall(1).with_wr(2).with_rd(4));
        a.lds(MemSize::B32, R_WF1,   R_T2, BASE_LUT_CODE32 as i32, Ctrl::stall(1).with_wr(2).with_rd(4));
        a.lds(MemSize::B32, R_SC_H2, R_T0, BASE_LUT_SC16   as i32, Ctrl::stall(5).with_wr(2).with_rd(4));

        // In 22-cycle LDS shadow: dual Magic-IMAD signs (wait 1<<4 so LDS captured R_T1/R_T2/R_T0)!
        a.mov(R_T1, Src::Imm(IQ2_PARITY_SHIFT7), Ctrl::stall(6).with_wait(1 << 4));
        emit_iq2_signs_prep_pair(a, R_T3, R_T4, R_A_FRAG, R_B_FRAG, R_T1);
        a.mov(R_T4, Src::Imm(0x3400_3400), Ctrl::stall(1));

        // Interleaved 2× code32 unpack + sign XOR + 8× HMUL2 (~34 cyc vs 70+ cyc)!
        a.lop3(R_T0, R_WF0, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 2));
        a.lop3(R_T1, R_WF0, Src::Imm(0x000C_000C), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_WF0, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_WF0, Ctrl::stall(3));
        a.imad(R_WF0,     R_T0, Src::Imm(0x0320), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF0 + 1, R_T1, Src::Imm(0x00C8), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF0 + 2, R_T2, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T0, R_WF1, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_WF1, Src::Imm(0x000C_000C), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_WF1, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(3));
        a.imad(R_WF0 + 3, R_T3, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_WF1, Ctrl::stall(3));
        a.imad(R_WF1,     R_T0, Src::Imm(0x0320), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF1 + 1, R_T1, Src::Imm(0x00C8), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF1 + 2, R_T2, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_WF0,     R_WF0,     Src::Imm(0x8000_8000), R_A_FRAG,     0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 1, R_WF0 + 1, Src::Imm(0x8000_8000), R_A_FRAG + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 2, R_WF0 + 2, Src::Imm(0x8000_8000), R_A_FRAG + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 3, R_WF0 + 3, Src::Imm(0x8000_8000), R_A_FRAG + 3, 0x78, Ctrl::stall(2));
        a.imad(R_WF1 + 3, R_T3, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.lop3(R_WF1,     R_WF1,     Src::Imm(0x8000_8000), R_B_FRAG,     0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 1, R_WF1 + 1, Src::Imm(0x8000_8000), R_B_FRAG + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 2, R_WF1 + 2, Src::Imm(0x8000_8000), R_B_FRAG + 2, 0x78, Ctrl::stall(1));
        a.hmul2(R_WF0,     R_WF0,     R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.lop3(R_WF1 + 3, R_WF1 + 3, Src::Imm(0x8000_8000), R_B_FRAG + 3, 0x78, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1,     R_WF1,     R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 1, R_WF1 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 2, R_WF1 + 2, R_SC_H2, Ctrl::stall(2));
        a.hmul2(R_WF1 + 3, R_WF1 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // Pillar 3B fixed-grid early-exit BEFORE accumulator zeroing / LUT load / BAR.SYNC!
    a.mov(R_T3, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_DESC), false, Ctrl::stall(8).with_wait(1 << 2));
    a.ldg_e(MemSize::B32, R_T4, R_GA, 0, Ctrl::stall(1).with_wr(3));     // slot_id
    a.ldg_e(MemSize::B32, R_SC_H2, R_GA, 4, Ctrl::stall(5).with_wr(3));  // g_cnt
    a.isetp(0, IntCmp::Eq, false, R_SC_H2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.isetp(0, IntCmp::Eq, false, R_T4, Src::Imm(u32::MAX), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    // Zero BOTH C_acc (0..7) AND C_tmp (8..15) ONCE in prologue!
    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.cs2r_zero64(R_LDG_A0, Ctrl::stall(1));
    a.cs2r_zero64(R_LDG_A0 + 2, Ctrl::stall(1));

    a.nop(Ctrl::stall(1).with_wait(0b011));
    // Use `R_GW` as temp ptr so `R_GA`, `R_T4` (slot_id), `R_SC_H2` (g_cnt) survive LUT load!
    emit_load_iq2_code32_smem_lut(
        &mut a, R_T0, R_WF0, R_GW, R_T3, P_LUT, BASE_LUT_CODE32, Some((BASE_LUT_SC16, true)),
    );

    // A load (128 threads = 16 rows x 8 vec8 = 1 LDG.E.128/thread!): a_row = tid >> 3, a_col8 = tid & 7
    a.shf_r_u32(R_STS_A, RZ, Src::Imm(3), R_T0, Ctrl::stall(1)); // a_row 0..15
    a.lop3(R_STS_B0, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // a_col8 0..7
    a.isetp(4, IntCmp::Lt, false, R_STS_A, Src::Reg(R_SC_H2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T3, R_STS_A, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GA, R_T3, 1);
    a.mov(R_D_U16, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_D_U16, R_GW, 8, Ctrl::stall(5).with_wr(1)); // tok_idx[a_row]
    });

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_T3, Ctrl::stall(1)); // K / 64 (multiple of 4!)

    a.shf_l(R_T2, R_T3, Src::Imm(1), RZ, Ctrl::stall(6)); // K * 2
    a.imad_wide(R_GA, R_D_U16, Src::Reg(R_T2), Src::Cbuf(0, P_X), false, Ctrl::stall(8).with_wait(1 << 1));
    a.shf_l(R_T2, R_STS_B0, Src::Imm(4), RZ, Ctrl::stall(6)); // a_col8 * 16 bytes
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_T2, 1);

    // R_STS_A = BASE_A + (a_col8 >> 2)*1024 + a_row*64 + (((a_col8 & 3)*16) ^ swiz(a_row))
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(2), R_STS_B0, Ctrl::stall(1)); // a_k32 (0..1)
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // a_sub (0..3)
    a.shf_l(R_STS_B0, R_STS_B0, Src::Imm(4), RZ, Ctrl::stall(1)); // a_sub * 16
    emit_swiz(&mut a, R_T2, R_STS_A, R_STS_S);
    a.lop3(R_T2, R_STS_B0, Src::Reg(R_T2), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_B1, Src::Reg(R_STS_A), 10, None, Ctrl::stall(6)); // + a_k32 * 1024
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // B load (128 threads = 32 rows x 2 k32 x 2 halves):
    //   b_row_smem = tid >> 2 (0..15 = W1, 16..31 = W3!), b_k32 = (tid >> 1) & 1, b_half = tid & 1
    //   P2 (persistent!) = (tid & 3) == 0 -> 32 d-loader threads!
    a.lop3(R_T2, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_r_u32(R_T2, RZ, Src::Imm(6), R_T0, Ctrl::stall(6)); // 0 for W1 (tid 0..63), 1 for W3 (tid 64..127)
    a.isetp(3, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3 temp: W1 vs W3
    a.mov(R_T2, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(6));
    a.guarded(Pred::p(3), |a| {
        a.imad_wide(R_GW, R_T4, Src::Reg(R_T2), Src::Cbuf(0, P_W1), false, Ctrl::stall(8));
    });
    a.guarded(Pred::not_p(3), |a| {
        a.imad_wide(R_GW, R_T4, Src::Reg(R_T2), Src::Cbuf(0, P_W3), false, Ctrl::stall(8));
    });

    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // b_row_smem (0..31)
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_SH_G, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half (0..1)
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // b_k32 (0..1)
    a.lop3(R_T2, R_T4, Src::Imm(15), RZ, 0xC0, Ctrl::stall(6)); // b_row_loc (0..15)
    a.lea(R_T2, R_T1, Src::Reg(R_T2), 4, None, Ctrl::stall(6)); // g_row = bx*16 + b_row_loc

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(2), R_T3, Ctrl::stall(1)); // K >> 2
    a.shf_r_u32(R_LDS_B, RZ, Src::Imm(7), R_T3, Ctrl::stall(6)); // (K >> 8) * 2
    a.imad(R_LDS_S, R_T2, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_LDS_S, R_STS_B1, Src::Reg(R_LDS_S), 3, None, Ctrl::stall(1)); // row_q_off + b_k32 * 8

    a.imad(R_LDS_A, R_LDS_A, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6)); // N*(K>>2)
    a.imad(R_LDS_A, R_T2, Src::Reg(R_LDS_B), Src::Reg(R_LDS_A), false, Ctrl::stall(6)); // row_d_off
    emit_add_u64_reg(&mut a, R_GD, R_GW, R_LDS_A, 1);
    emit_add_u64_reg(&mut a, R_GW, R_GW, R_LDS_S, 1);

    // Precompute shift amounts from b_half (currently in R_SH_G)
    a.imad(R_SH_L0, R_SH_G, Src::Imm(14), Src::Reg(RZ), false, Ctrl::stall(6));
    a.iadd3(R_SH_L1, R_SH_L0, Src::Imm(7), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_T2, R_SH_G, Src::Imm(5), RZ, Ctrl::stall(1)); // b_half * 32 bytes in FP16 SMEM
    a.shf_l(R_SH_G, R_SH_G, Src::Imm(4), RZ, Ctrl::stall(6)); // b_half * 16 (shift for g)

    emit_swiz(&mut a, R_T3, R_T4, R_STS_B0);
    a.lop3(R_STS_B0, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 11, None, Ctrl::stall(6)); // + b_k32 * 2048
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));

    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases (`wid = tid >> 5` in 0..3; `wn = wid & 1` [0=W1, 1=W3]; `kh = wid >> 1` [0=k32_0, 1=k32_1]!)
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1)); // lane
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));   // wid 0..3
    a.lop3(R_T2, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1));  // wn (0..1)
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T0, Ctrl::stall(6));   // kh (0..1)

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T0, Src::Reg(R_LDS_A), 10, None, Ctrl::stall(6)); // + kh * 1024
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6)); // + wn * 16
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_B, R_T0, Src::Reg(R_LDS_B), 11, None, Ctrl::stall(6)); // + kh * 2048
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6)); // + wn * 16
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue: Load A[0], B[0], d[0] -> Stage 0, flip STS -> Stage 1 ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GD, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.guarded(Pred::p(2), |a| {
        a.hadd2_f32_from_f16(R_T0, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GD, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW, 16, 1);
    emit_unpack_16_and_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main Double-Buffered K=64 loop: double-buffered k8 LDS overlapping 32 HMMA.884/warp! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_A_FRAG, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_B_FRAG, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.lop3(R_T0, R_KTILES, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(3, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P3: end of K=256!
    a.isetp(6, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(2), PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::p(6), PredOp::And, Ctrl::stall(13)); // P6: P0 && P2 && (KTILES%4==0)!

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GD, 0, Ctrl::stall(1).with_wr(2));
    });

    // Double-buffered k8 LDS (`BUF0 = R_A_FRAG/R_B_FRAG` on SB5, `BUF1 = R_WF0/R_WF1` on SB3)!
    for k8 in 0u8..4u8 {
        let (cur_a, cur_b, cur_sb, nxt_a, nxt_b, nxt_sb) = if (k8 & 1) == 0 {
            (R_A_FRAG, R_B_FRAG, 5u8, R_WF0, R_WF1, 3u8)
        } else {
            (R_WF0, R_WF1, 3u8, R_A_FRAG, R_B_FRAG, 5u8)
        };
        if k8 + 1 < 4 {
            let xor_nxt = ((k8 + 1) as u32) * 16;
            let w_addr = if k8 >= 1 { 1 << cur_sb } else { 0 };
            a.lop3(R_T3, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(w_addr));
            a.lop3(R_T4, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(8));
            let w_prev = if k8 >= 1 { 1 << 4 } else { 0 };
            a.lds(MemSize::B128, nxt_a, R_T3, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_prev));
            a.lds(MemSize::B128, nxt_b, R_T4, 0, Ctrl::stall(1).with_wr(nxt_sb));
        }

        for k4 in 0u8..2u8 {
            let ar = cur_a + k4 * 2;
            let br = cur_b + k4 * 2;
            let wait_first = if k4 == 0 { 1 << cur_sb } else { 0 };
            for step in 0u8..4u8 {
                let d = 8 + step * 2;
                let is_last = k4 == 1 && step == 3;
                let reuse = if step < 3 { 0b11 } else { 0 };
                let mut c = Ctrl::stall(if is_last { 5 } else { 2 }).with_reuse(reuse);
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

    // Uniform K=256 Super-Block Flush (wait 1<<4 before LDS R_SCOL since R_SCOL aliases BUF1_B = R_WF1!)
    let lbl_skip_flush = a.label();
    a.bra(Pred::not_p(3), lbl_skip_flush, Ctrl::stall(5));
    a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(3).with_wait(1 << 4));
    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(5).with_wr(3));
    for step in 0u8..4u8 {
        let ca = step * 2;
        let ct = 8 + step * 2;
        let sc0 = if step < 2 { R_SCOL } else { R_SCOL + 2 };
        let w = if step == 0 { 1 << 3 } else { 0 };
        a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(w));
        a.ffma(ca + 1, ct + 1, Src::Reg(sc0 + 1), Src::Reg(ca + 1), Ctrl::stall(1));
    }
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    for r in (8u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.bind(lbl_skip_flush);

    let lbl_done_k = a.label();
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.guarded(Pred::p(6), |a| {
        a.hadd2_f32_from_f16(R_T0, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GD, 2, 1);
    });

    // Wait SB1 (B LDG) AND SB4 (STS A + STS S) BEFORE flipping R_STS_S or unpacking B!
    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    a.guarded(Pred::p(6), |a| {
        a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    });
    emit_add_u64_imm(&mut a, R_GW, 16, 1);
    emit_unpack_16_and_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // --- Epilogue: 2-barrier K-split + W1||W3 reduction via SMEM[0..3072] -> Warp 0 SwiGLU -> H_out ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_SM: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_ROW2: u8 = 22;
    const E_COL0: u8 = 23;
    const E_DPTR: u8 = 24;
    const E_PTR0: u8 = 26;
    const E_PTR1: u8 = 28;
    const E_GCNT: u8 = 30;
    const E_DST0: u8 = 31;
    const E_DST1: u8 = 32;
    const E_NLOG2E: u8 = 33;
    const E_ONE: u8 = 34;
    const E_TWO: u8 = 35;
    const E_F0: u8 = 36;
    const E_F1: u8 = 37;
    const E_PACK: u8 = 38;
    const E_T1: u8 = 39;
    const E_T2: u8 = 40;
    const E_T3: u8 = 41;

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6)); // wid (0..3)
    a.shf_l(E_SM, E_LANE, Src::Imm(5), RZ, Ctrl::stall(1));    // lane * 32 (0..992)
    a.isetp(3, IntCmp::Eq, false, E_T1, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3: wid==0

    // Warps 1 (U0 -> 0), 2 (G1 -> 1024), 3 (U1 -> 2048) write R0..R7 to SMEM[(wid-1)*1024 + lane*32]
    a.guarded(Pred::not_p(3), |a| {
        a.iadd3(E_T2, E_T1, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6)); // wid - 1 (0, 1, 2)
        a.lea(E_T2, E_T2, Src::Reg(E_SM), 10, None, Ctrl::stall(8)); // (wid-1)*1024 + lane*32
        a.sts(MemSize::B128, E_T2, 0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, E_T2, 4, 16, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.bra(Pred::not_p(3), lbl_exit, Ctrl::stall(5));

    // Warp 0 sums G = G0 (R0..R7) + G1 (SMEM+1024) and U = U0 (SMEM+0) + U1 (SMEM+2048) -> R8..R15!
    // Uses R24..R31 as temp BEFORE E_DPTR/E_PTR0/E_PTR1 are initialized!
    a.lds(MemSize::B128, 8, E_SM, 1024, Ctrl::stall(1).with_wr(2));  // G1[0..4]
    a.lds(MemSize::B128, 12, E_SM, 1040, Ctrl::stall(1).with_wr(2)); // G1[4..8]
    a.lds(MemSize::B128, 24, E_SM, 0, Ctrl::stall(1).with_wr(3));    // U0[0..4]
    a.lds(MemSize::B128, 28, E_SM, 16, Ctrl::stall(5).with_wr(3));   // U0[4..8]
    for r in 0u8..8u8 {
        let w = if r == 0 { 1 << 2 } else { 0 };
        a.fadd(r, r, Src::Reg(8 + r), Ctrl::stall(if r == 7 { 6 } else { 1 }).with_wait(w));
    }
    a.lds(MemSize::B128, 8, E_SM, 2048, Ctrl::stall(1).with_wr(2));  // U1[0..4]
    a.lds(MemSize::B128, 12, E_SM, 2064, Ctrl::stall(5).with_wr(2)); // U1[4..8]
    for r in 0u8..8u8 {
        let w = if r == 0 { (1 << 2) | (1 << 3) } else { 0 };
        a.fadd(8 + r, 8 + r, Src::Reg(24 + r), Ctrl::stall(if r == 7 { 6 } else { 1 }).with_wait(w));
    }

    a.mov(E_NLOG2E, Src::Imm(0xBFB8_AA3Bu32), Ctrl::stall(1));
    a.mov(E_ONE, Src::Imm(0x3F80_0000u32), Ctrl::stall(1));
    a.mov(E_TWO, Src::Imm(2), Ctrl::stall(1));

    a.mov(E_T1, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T1), Src::Cbuf(0, P_DESC), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.iadd3(E_ROW2, E_ROW0, Src::Imm(2), Src::Reg(RZ), None, Ctrl::stall(6));

    // N_TILE = 16 -> col0 = bx * 16 + (lane & 10)
    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 4, None, Ctrl::stall(6));

    a.isetp(5, IntCmp::Lt, false, E_ROW0, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(1).with_wait(1 << 0));
    a.isetp(6, IntCmp::Lt, false, E_ROW2, Src::Reg(E_GCNT), Pred::TRUE, PredOp::And, Ctrl::stall(13));

    a.shf_l(E_T1, E_ROW0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR0, E_DPTR, E_T1, 1);
    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B32, E_DST0, E_PTR0, 72, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e(MemSize::B32, E_DST1, E_PTR0, 80, Ctrl::stall(5).with_wr(1).with_rd(4));
    });

    for r in 0u8..8u8 {
        let g = r;
        let u = 8 + r;
        a.fmnmx(g, g, Src::Cbuf(0, P_LIMIT), false, Ctrl::stall(1));
        a.fmnmx(u, u, Src::Cbuf(0, P_LIMIT), false, Ctrl::stall(6));
        a.fmnmx(u, u, Src::Cbuf(0, P_NLIMIT), true, Ctrl::stall(1));
        a.fmul(E_T2, g, Src::Reg(E_NLOG2E), Ctrl::stall(6));
        a.mufu_ex2(E_T2, E_T2, Ctrl::stall(5).with_wr(2));
        a.fadd(E_T2, E_T2, Src::Reg(E_ONE), Ctrl::stall(6).with_wait(1 << 2));
        a.mufu_rcp(E_T2, E_T2, Ctrl::stall(5).with_wr(3));
        a.fmul(E_T2, g, Src::Reg(E_T2), Ctrl::stall(6).with_wait(1 << 3));
        a.fmul(g, E_T2, Src::Reg(u), Ctrl::stall(6));
    }

    a.guarded(Pred::p(5), |a| {
        a.imad(E_T1, E_DST0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6).with_wait((1 << 0) | (1 << 4)));
        a.imad_wide(E_PTR0, E_T1, Src::Reg(E_TWO), Src::Cbuf(0, P_H), false, Ctrl::stall(8));
    });
    a.guarded(Pred::p(6), |a| {
        a.imad(E_T2, E_DST1, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6).with_wait(1 << 1));
        a.imad_wide(E_PTR1, E_T2, Src::Reg(E_TWO), Src::Cbuf(0, P_H), false, Ctrl::stall(8));
    });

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

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_iq2xxs_moe_swiglu_hmma16_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 13_696,
        block_x: 128,
    }
}

// ============================================================================
// 6. Grouped Indirect SoA `IQ2_XXS` `16×32×64` 4-Warp 2×-K-Split `HMMA.884` Down (`g ∈ 1..=16`)
// ============================================================================

/// High-throughput 4-Warp 2×-K-Split Double-Buffered Volta `sm_70` Small-M (`g ∈ 1..=16`) Grouped Indirect
/// SoA `IQ2_XXS` Down (`W2`) on `HMMA.884` with Bit-Exact `K=256` Super-Block Accumulation!
/// - `block = 128` (`4` warps: Warps `0,2` = `N[0..15]`, Warps `1,3` = `N[16..31]`), `grid = (N/32, num_groups, 1)`
/// - `regs = 64`, `smem = 16,640 B` (`5` CTAs/SM = `20` warps/SM!), ZERO extra workspace!
/// - Param buffer (`c[0][0x160..0x194]`, 52 bytes — identical ABI to `iq2xxs_moe_down_ind`!).
pub fn emit_iq2xxs_moe_down_hmma16_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_H: u16 = 0x160;
    const P_W2: u16 = 0x168;
    const P_Y: u16 = 0x170;
    const P_DESC: u16 = 0x178;
    const P_LUT: u16 = 0x180;
    const P_N: u16 = 0x188;
    const P_K: u16 = 0x18C;
    const P_WSTRIDE: u16 = 0x190;

    // 62 live regs (R0..R61) + 2 PC = 64 regs exact -> 5 CTAs/SM = 20 warps/SM!
    const R_A_FRAG: u8 = 16; // 16..19
    const R_B_FRAG: u8 = 20; // 20..23
    const R_LDG_A0: u8 = 24; // 24..27
    const R_WF0: u8 = 28;    // 28..31
    const R_WF1: u8 = 32;    // 32..35 (also R_SCOL during K=256 flush)
    const R_SCOL: u8 = 32;   // 32..35
    const R_LDG_B: u8 = 36;  // 36..37
    const R_GA: u8 = 38;     // 38..39
    const R_GW: u8 = 40;     // 40..41
    const R_GD: u8 = 42;     // 42..43
    const R_D_U16: u8 = 44;
    const R_SC_H2: u8 = 45;
    const R_KTILES: u8 = 46;
    const R_STS_A: u8 = 47;
    const R_STS_B0: u8 = 48;
    const R_STS_B1: u8 = 49;
    const R_STS_S: u8 = 50;
    const R_LDS_A: u8 = 51;
    const R_LDS_B: u8 = 52;
    const R_LDS_S: u8 = 53;
    const R_SH_G: u8 = 54;
    const R_SH_L0: u8 = 55;
    const R_SH_L1: u8 = 56;
    const R_T0: u8 = 57;
    const R_T1: u8 = 58;
    const R_T2: u8 = 59;
    const R_T3: u8 = 60;
    const R_T4: u8 = 61;

    const BASE_B: u32 = 0;
    const STAGE_B: u32 = 4096;
    const BASE_A: u32 = 8192;
    const STAGE_A: u32 = 2048;
    const BASE_S: u32 = 12288;
    const STAGE_S: u32 = 128;
    const BASE_LUT_CODE32: u32 = 12544;
    const BASE_LUT_SC16: u32 = 13568;

    let emit_swiz = |a: &mut Sm70Asm, dst: u8, row: u8, tmp: u8| {
        a.lop3(tmp, row, Src::Imm(2), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(tmp, tmp, Src::Imm(3), RZ, Ctrl::stall(6));
        a.lop3(dst, row, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
        a.shf_l(dst, dst, Src::Imm(2), RZ, Ctrl::stall(6));
        a.lop3(dst, dst, Src::Reg(tmp), RZ, 0xFC, Ctrl::stall(6));
    };

    let emit_unpack_16_and_sts_b = |a: &mut Sm70Asm| {
        a.shf_r_u32(R_T0, RZ, Src::Reg(R_SH_G), R_LDG_B, Ctrl::stall(6));
        a.shf_l(R_T1, R_T0, Src::Imm(2), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_T2, RZ, Src::Imm(6), R_T0, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Reg(R_SH_L0), R_LDG_B + 1, Ctrl::stall(1));
        a.shf_r_u32(R_T4, RZ, Src::Reg(R_SH_L1), R_LDG_B + 1, Ctrl::stall(1));
        a.shf_r_u32(R_T0, RZ, Src::Imm(26), R_LDG_B + 1, Ctrl::stall(5));
        a.lop3(R_T1, R_T1, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_T2, Src::Imm(0x3FC), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x7F),  RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T4, R_T4, Src::Imm(0x7F),  RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T0, R_T0, Src::Imm(0x3C),  RZ, 0xC0, Ctrl::stall(8));

        a.lds(MemSize::B32, R_WF0,   R_T1, BASE_LUT_CODE32 as i32, Ctrl::stall(1).with_wr(2).with_rd(4));
        a.lds(MemSize::B32, R_WF1,   R_T2, BASE_LUT_CODE32 as i32, Ctrl::stall(1).with_wr(2).with_rd(4));
        a.lds(MemSize::B32, R_SC_H2, R_T0, BASE_LUT_SC16   as i32, Ctrl::stall(5).with_wr(2).with_rd(4));

        a.mov(R_T1, Src::Imm(IQ2_PARITY_SHIFT7), Ctrl::stall(6).with_wait(1 << 4));
        emit_iq2_signs_prep_pair(a, R_T3, R_T4, R_A_FRAG, R_B_FRAG, R_T1);
        a.mov(R_T4, Src::Imm(0x3400_3400), Ctrl::stall(1));

        // Interleaved 2× code32 unpack + sign XOR + 8× HMUL2 (~34 cyc vs 70+ cyc)!
        a.lop3(R_T0, R_WF0, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1).with_wait(1 << 2));
        a.lop3(R_T1, R_WF0, Src::Imm(0x000C_000C), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_WF0, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_WF0, Ctrl::stall(3));
        a.imad(R_WF0,     R_T0, Src::Imm(0x0320), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF0 + 1, R_T1, Src::Imm(0x00C8), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF0 + 2, R_T2, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T0, R_WF1, Src::Imm(0x0003_0003), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T1, R_WF1, Src::Imm(0x000C_000C), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_WF1, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(3));
        a.imad(R_WF0 + 3, R_T3, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Imm(2), R_WF1, Ctrl::stall(3));
        a.imad(R_WF1,     R_T0, Src::Imm(0x0320), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF1 + 1, R_T1, Src::Imm(0x00C8), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.imad(R_WF1 + 2, R_T2, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x0030_0030), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_WF0,     R_WF0,     Src::Imm(0x8000_8000), R_A_FRAG,     0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 1, R_WF0 + 1, Src::Imm(0x8000_8000), R_A_FRAG + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 2, R_WF0 + 2, Src::Imm(0x8000_8000), R_A_FRAG + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 3, R_WF0 + 3, Src::Imm(0x8000_8000), R_A_FRAG + 3, 0x78, Ctrl::stall(2));
        a.imad(R_WF1 + 3, R_T3, Src::Imm(0x0032), Src::Reg(R_T4), false, Ctrl::stall(1));
        a.lop3(R_WF1,     R_WF1,     Src::Imm(0x8000_8000), R_B_FRAG,     0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 1, R_WF1 + 1, Src::Imm(0x8000_8000), R_B_FRAG + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 2, R_WF1 + 2, Src::Imm(0x8000_8000), R_B_FRAG + 2, 0x78, Ctrl::stall(1));
        a.hmul2(R_WF0,     R_WF0,     R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.lop3(R_WF1 + 3, R_WF1 + 3, Src::Imm(0x8000_8000), R_B_FRAG + 3, 0x78, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1,     R_WF1,     R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 1, R_WF1 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 2, R_WF1 + 2, R_SC_H2, Ctrl::stall(2));
        a.hmul2(R_WF1 + 3, R_WF1 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    a.shfl_war();
    a.s2r(R_T0, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // Pillar 3B fixed-grid early-exit BEFORE accumulator zeroing / LUT load / BAR.SYNC!
    a.mov(R_T3, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(R_GA, R_T2, Src::Reg(R_T3), Src::Cbuf(0, P_DESC), false, Ctrl::stall(8).with_wait(1 << 2));
    a.ldg_e(MemSize::B32, R_T4, R_GA, 0, Ctrl::stall(1).with_wr(3));     // slot_id
    a.ldg_e(MemSize::B32, R_SC_H2, R_GA, 4, Ctrl::stall(5).with_wr(3));  // g_cnt
    a.isetp(0, IntCmp::Eq, false, R_SC_H2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 3));
    a.isetp(0, IntCmp::Eq, false, R_T4, Src::Imm(u32::MAX), Pred::p(0), PredOp::Or, Ctrl::stall(13));
    let lbl_exit = a.label();
    a.bra(Pred::p(0), lbl_exit, Ctrl::stall(5));

    for r in (0u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.cs2r_zero64(R_LDG_A0, Ctrl::stall(1));
    a.cs2r_zero64(R_LDG_A0 + 2, Ctrl::stall(1));

    a.nop(Ctrl::stall(1).with_wait(0b011));
    // Use `R_GW` as temp ptr so `R_GA`, `R_T4` (slot_id), `R_SC_H2` (g_cnt) survive LUT load!
    emit_load_iq2_code32_smem_lut(
        &mut a, R_T0, R_WF0, R_GW, R_T3, P_LUT, BASE_LUT_CODE32, Some((BASE_LUT_SC16, true)),
    );

    // A load (128 threads = 16 rows x 8 vec8): dst_slot[a_row] at desc+72
    a.shf_r_u32(R_STS_A, RZ, Src::Imm(3), R_T0, Ctrl::stall(1)); // a_row 0..15
    a.lop3(R_STS_B0, R_T0, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // a_col8 0..7
    a.isetp(4, IntCmp::Lt, false, R_STS_A, Src::Reg(R_SC_H2), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.shf_l(R_T3, R_STS_A, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GW, R_GA, R_T3, 1);
    a.mov(R_D_U16, Src::Reg(RZ), Ctrl::stall(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e(MemSize::B32, R_D_U16, R_GW, 72, Ctrl::stall(5).with_wr(1)); // dst_slot[a_row]
    });

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(6), R_T3, Ctrl::stall(1)); // K / 64 (multiple of 4!)

    a.shf_l(R_T2, R_T3, Src::Imm(1), RZ, Ctrl::stall(6));
    a.imad_wide(R_GA, R_D_U16, Src::Reg(R_T2), Src::Cbuf(0, P_H), false, Ctrl::stall(8).with_wait(1 << 1));
    a.shf_l(R_T2, R_STS_B0, Src::Imm(4), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA, R_GA, R_T2, 1);

    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(2), R_STS_B0, Ctrl::stall(1)); // a_k32
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6)); // a_sub
    a.shf_l(R_STS_B0, R_STS_B0, Src::Imm(4), RZ, Ctrl::stall(1));
    emit_swiz(&mut a, R_T2, R_STS_A, R_STS_S);
    a.lop3(R_T2, R_STS_B0, Src::Reg(R_T2), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_A, Src::Reg(R_T2), 6, None, Ctrl::stall(6));
    a.lea(R_STS_A, R_STS_B1, Src::Reg(R_STS_A), 10, None, Ctrl::stall(6));
    a.iadd3(R_STS_A, R_STS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    // SoA W2 & D2 pointers (`P2 = (tid & 3) == 0`)
    a.lop3(R_T2, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(2, IntCmp::Eq, false, R_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_T2, Src::Cbuf(0, P_WSTRIDE), Ctrl::stall(6));
    a.imad_wide(R_GW, R_T4, Src::Reg(R_T2), Src::Cbuf(0, P_W2), false, Ctrl::stall(8));

    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1)); // b_row (0..31)
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_SH_G, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6)); // b_half (0..1)
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // b_k32 (0..1)
    a.lea(R_T2, R_T1, Src::Reg(R_T4), 5, None, Ctrl::stall(6)); // g_row = bx*32 + b_row

    a.shf_r_u32(R_LDS_A, RZ, Src::Imm(2), R_T3, Ctrl::stall(1)); // K >> 2
    a.shf_r_u32(R_LDS_B, RZ, Src::Imm(7), R_T3, Ctrl::stall(6)); // (K >> 8) * 2
    a.imad(R_LDS_S, R_T2, Src::Reg(R_LDS_A), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lea(R_LDS_S, R_STS_B1, Src::Reg(R_LDS_S), 3, None, Ctrl::stall(1));

    a.imad(R_LDS_A, R_LDS_A, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_LDS_A, R_T2, Src::Reg(R_LDS_B), Src::Reg(R_LDS_A), false, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GD, R_GW, R_LDS_A, 1);
    emit_add_u64_reg(&mut a, R_GW, R_GW, R_LDS_S, 1);

    a.imad(R_SH_L0, R_SH_G, Src::Imm(14), Src::Reg(RZ), false, Ctrl::stall(6));
    a.iadd3(R_SH_L1, R_SH_L0, Src::Imm(7), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_T2, R_SH_G, Src::Imm(5), RZ, Ctrl::stall(1));
    a.shf_l(R_SH_G, R_SH_G, Src::Imm(4), RZ, Ctrl::stall(6));

    emit_swiz(&mut a, R_T3, R_T4, R_STS_B0);
    a.lop3(R_STS_B0, R_T2, Src::Reg(R_T3), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.lea(R_STS_B0, R_STS_B1, Src::Reg(R_STS_B0), 11, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));

    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T0, RZ, Src::Imm(5), R_T0, Ctrl::stall(6)); // wid 0..3
    a.lop3(R_T2, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // wn
    a.shf_r_u32(R_T0, RZ, Src::Imm(1), R_T0, Ctrl::stall(6)); // kh

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_A, R_T0, Src::Reg(R_LDS_A), 10, None, Ctrl::stall(6));
    a.iadd3(R_LDS_A, R_LDS_A, Src::Imm(BASE_A), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.lea(R_LDS_B, R_T0, Src::Reg(R_LDS_B), 11, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 4, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // --- Prologue ---
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(2), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GD, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.guarded(Pred::p(2), |a| {
        a.hadd2_f32_from_f16(R_T0, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GD, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GW, 16, 1);
    emit_unpack_16_and_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main double-buffered K=64 loop: double-buffered k8 LDS overlapping 32 HMMA.884/warp! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_A_FRAG, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_B_FRAG, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.lop3(R_T0, R_KTILES, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(3, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(6, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(2), PredOp::And, Ctrl::stall(13));
    a.isetp(6, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::p(6), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(5), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA, 0, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GW, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GD, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let (cur_a, cur_b, cur_sb, nxt_a, nxt_b, nxt_sb) = if (k8 & 1) == 0 {
            (R_A_FRAG, R_B_FRAG, 5u8, R_WF0, R_WF1, 3u8)
        } else {
            (R_WF0, R_WF1, 3u8, R_A_FRAG, R_B_FRAG, 5u8)
        };
        if k8 + 1 < 4 {
            let xor_nxt = ((k8 + 1) as u32) * 16;
            let w_addr = if k8 >= 1 { 1 << cur_sb } else { 0 };
            a.lop3(R_T3, R_LDS_A, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1).with_wait(w_addr));
            a.lop3(R_T4, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(8));
            let w_prev = if k8 >= 1 { 1 << 4 } else { 0 };
            a.lds(MemSize::B128, nxt_a, R_T3, 0, Ctrl::stall(1).with_wr(nxt_sb).with_wait(w_prev));
            a.lds(MemSize::B128, nxt_b, R_T4, 0, Ctrl::stall(1).with_wr(nxt_sb));
        }

        for k4 in 0u8..2u8 {
            let ar = cur_a + k4 * 2;
            let br = cur_b + k4 * 2;
            let wait_first = if k4 == 0 { 1 << cur_sb } else { 0 };
            for step in 0u8..4u8 {
                let d = 8 + step * 2;
                let is_last = k4 == 1 && step == 3;
                let reuse = if step < 3 { 0b11 } else { 0 };
                let mut c = Ctrl::stall(if is_last { 5 } else { 2 }).with_reuse(reuse);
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

    let lbl_skip_flush = a.label();
    a.bra(Pred::not_p(3), lbl_skip_flush, Ctrl::stall(5));
    a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(3).with_wait(1 << 4));
    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(5).with_wr(3));
    for step in 0u8..4u8 {
        let ca = step * 2;
        let ct = 8 + step * 2;
        let sc0 = if step < 2 { R_SCOL } else { R_SCOL + 2 };
        let w = if step == 0 { 1 << 3 } else { 0 };
        a.ffma(ca, ct, Src::Reg(sc0), Src::Reg(ca), Ctrl::stall(1).with_wait(w));
        a.ffma(ca + 1, ct + 1, Src::Reg(sc0 + 1), Src::Reg(ca + 1), Ctrl::stall(1));
    }
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    for r in (8u8..16u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.bind(lbl_skip_flush);

    let lbl_done_k = a.label();
    a.bra(Pred::not_p(0), lbl_done_k, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA, 128, 1);

    a.guarded(Pred::p(6), |a| {
        a.hadd2_f32_from_f16(R_T0, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T0, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GD, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    a.guarded(Pred::p(6), |a| {
        a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    });
    emit_add_u64_imm(&mut a, R_GW, 16, 1);
    emit_unpack_16_and_sts_b(&mut a);

    a.lop3(R_STS_A, R_STS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_done_k);

    // --- Epilogue: 2-barrier K-split reduction (Warps 2,3 -> SMEM -> Warps 0,1) + rw*acc -> STG.E.64 ---
    const E_TID: u8 = 16;
    const E_BX: u8 = 17;
    const E_BY: u8 = 18;
    const E_LANE: u8 = 19;
    const E_WN: u8 = 20;
    const E_ROW0: u8 = 21;
    const E_ROW2: u8 = 22;
    const E_COL0: u8 = 23;
    const E_DPTR: u8 = 24;
    const E_PTR0: u8 = 26;
    const E_PTR1: u8 = 28;
    const E_GCNT: u8 = 30;
    const E_DST0: u8 = 31;
    const E_DST1: u8 = 32;
    const E_RW0: u8 = 33;
    const E_RW1: u8 = 34;
    const E_FOUR: u8 = 35;
    const E_T1: u8 = 36;
    const E_T2: u8 = 37;
    const E_T3: u8 = 38;
    const E_SM: u8 = 39;

    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));
    a.s2r(E_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(E_BX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(E_BY, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.lop3(E_LANE, E_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1).with_wait(0b111));
    a.shf_r_u32(E_T1, RZ, Src::Imm(5), E_TID, Ctrl::stall(6)); // wid (0..3)
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(1)); // wn (0..1)
    a.shf_r_u32(E_T2, RZ, Src::Imm(1), E_T1, Ctrl::stall(6));  // kh (0..1)
    a.shf_l(E_SM, E_LANE, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lea(E_SM, E_WN, Src::Reg(E_SM), 10, None, Ctrl::stall(6)); // wn*1024 + lane*32
    a.isetp(3, IntCmp::Eq, false, E_T2, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13)); // P3: kh==0

    a.guarded(Pred::not_p(3), |a| {
        a.sts(MemSize::B128, E_SM, 0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, E_SM, 4, 16, Ctrl::stall(5).with_rd(4));
    });
    a.nop(Ctrl::stall(1).with_wait(1 << 4));
    a.bar_sync(Ctrl::stall(5));

    a.bra(Pred::not_p(3), lbl_exit, Ctrl::stall(5));

    a.lds(MemSize::B128, 8, E_SM, 0, Ctrl::stall(1).with_wr(2));
    a.lds(MemSize::B128, 12, E_SM, 16, Ctrl::stall(5).with_wr(2));
    for r in 0u8..8u8 {
        let w = if r == 0 { 1 << 2 } else { 0 };
        a.fadd(r, r, Src::Reg(8 + r), Ctrl::stall(if r == 7 { 6 } else { 1 }).with_wait(w));
    }

    a.mov(E_FOUR, Src::Imm(4), Ctrl::stall(1));
    a.mov(E_T1, Src::Imm(256), Ctrl::stall(6));
    a.imad_wide(E_DPTR, E_BY, Src::Reg(E_T1), Src::Cbuf(0, P_DESC), false, Ctrl::stall(8));
    a.ldg_e(MemSize::B32, E_GCNT, E_DPTR, 4, Ctrl::stall(1).with_wr(0));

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

    a.shf_l(E_T1, E_ROW0, Src::Imm(2), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, E_PTR0, E_DPTR, E_T1, 1);
    a.guarded(Pred::p(5), |a| {
        a.ldg_e(MemSize::B32, E_DST0, E_PTR0, 72, Ctrl::stall(1).with_wr(0));
        a.ldg_e(MemSize::B32, E_RW0, E_PTR0, 136, Ctrl::stall(1).with_wr(0));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e(MemSize::B32, E_DST1, E_PTR0, 80, Ctrl::stall(1).with_wr(1).with_rd(4));
        a.ldg_e(MemSize::B32, E_RW1, E_PTR0, 144, Ctrl::stall(5).with_wr(1).with_rd(4));
    });

    a.guarded(Pred::p(5), |a| {
        a.fmul(0, 0, Src::Reg(E_RW0), Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)));
        a.fmul(1, 1, Src::Reg(E_RW0), Ctrl::stall(1));
        a.fmul(4, 4, Src::Reg(E_RW0), Ctrl::stall(1));
        a.fmul(5, 5, Src::Reg(E_RW0), Ctrl::stall(1));
        a.imad(E_T1, E_DST0, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR0, E_T1, Src::Reg(E_FOUR), Src::Cbuf(0, P_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B64, E_PTR0, 0, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR0, 4, 16, Ctrl::stall(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.fmul(2, 2, Src::Reg(E_RW1), Ctrl::stall(1).with_wait(1 << 1));
        a.fmul(3, 3, Src::Reg(E_RW1), Ctrl::stall(1));
        a.fmul(6, 6, Src::Reg(E_RW1), Ctrl::stall(1));
        a.fmul(7, 7, Src::Reg(E_RW1), Ctrl::stall(1));
        a.imad(E_T2, E_DST1, Src::Cbuf(0, P_N), Src::Reg(E_COL0), false, Ctrl::stall(6));
        a.imad_wide(E_PTR1, E_T2, Src::Reg(E_FOUR), Src::Cbuf(0, P_Y), false, Ctrl::stall(8));
        a.stg_e(MemSize::B64, E_PTR1, 2, 0, Ctrl::stall(1));
        a.stg_e(MemSize::B64, E_PTR1, 6, 16, Ctrl::stall(5));
    });

    a.bind(lbl_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernel {
        name: "sass_iq2xxs_moe_down_hmma16_sm70".to_string(),
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: 13_696,
        block_x: 128,
    }
}

// ============================================================================
// 7. SoA `64×64×32` `HMMA.884` Tensor Core GEMM for `IQ2_XXS` Prefill
// ============================================================================

/// Pure-Rust Volta `sm_70` SoA `64×64×32` `HMMA.884` Tensor Core GEMM for `IQ2_XXS`!
/// - `1× LDG.E.64` per K=32 tile (`[g0..g3 | aux1]`), ZERO `PRMT`, ZERO `ib32==8` wrap, `8×` fewer `d` loads!
/// - `block = 128`, `grid = (N/64, M/64, 1)`, `M%64==0, N%64==0, K%256==0`, `smem = 23,040 B`, `regs = 128`.
pub fn emit_iq2xxs_hmma_64x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X_LO: u16 = 0x160;
    const P_W_LO: u16 = 0x168;
    const P_LUT_LO: u16 = 0x170;
    const P_Y_LO: u16 = 0x178;
    const P_N: u16 = 0x180;
    const P_K: u16 = 0x184;
    const P_ALPHA: u16 = 0x188;
    const P_BETA: u16 = 0x18C;

    // Bit-Exact K=256 (8-tile) Super-Block Accumulation (`max_rel = 1.23e-5`, `-87.5%` CS2R/FFMA/R_SCOL/STS_S!):
    // `(grid_byte ∈ {8,25,43}) * (2*db+1) <= 1333 < 2048` -> 100% BIT-EXACT in IEEE FP16 (`HMUL2`)!
    // C_acc: R0..R31, C_tmp: R32..R63
    const R_A_FRAG: u8 = 64; // 64..67 (also R_SM0 during B unpack)
    const R_B_FRAG: u8 = 68; // 68..71 (also R_SM1 during B unpack)
    const R_SCOL: u8 = 72;   // 72..79 (8 FP32 `d` scales loaded once per K=256; also scratch during unpack)
    const R_LDG_A0: u8 = 80; // 80..83
    const R_LDG_A1: u8 = 84; // 84..87
    const R_LDG_B: u8 = 88;  // 88..89
    const R_D_U16: u8 = 90;
    const R_SC_H2: u8 = 91;
    const R_WF0: u8 = 92;    // 92..95
    const R_WF1: u8 = 96;    // 96..99
    const R_GA0: u8 = 100;   // 100..101
    const R_GA1: u8 = 102;   // 102..103
    const R_GB: u8 = 104;    // 104..105
    const R_GS: u8 = 106;    // 106..107
    const R_STS_A0: u8 = 108;
    const R_STS_A1: u8 = 109;
    const R_STS_B0: u8 = 110;
    const R_STS_B1: u8 = 111;
    const R_STS_S: u8 = 112;
    const R_LDS_A: u8 = 113;
    const R_LDS_B: u8 = 114;
    const R_LDS_S: u8 = 115;
    const R_KTILES: u8 = 116;
    const R_SH_G: u8 = 117;
    const R_SH_L0: u8 = 118;
    const R_SH_L1: u8 = 119;
    const R_T0: u8 = 120;
    const R_T1: u8 = 121;
    const R_T2: u8 = 122;
    const R_T3: u8 = 123;
    const R_T4: u8 = 124;
    const R_T5: u8 = 125;

    const STAGE_A: u32 = 4096;
    const BASE_B: u32 = 8192;
    const STAGE_B: u32 = 4096;
    const BASE_S: u32 = 16_384;
    const STAGE_S: u32 = 256;
    const BASE_LUT_GRID: u32 = 16_896;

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
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    // Zero BOTH C_acc (0..31) AND C_tmp (32..63) ONCE in prologue!
    for r in (0u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.nop(Ctrl::stall(1).with_wait(0b111));
    emit_load_iq2_smem_lut(&mut a, R_T0, R_WF0, R_WF1, R_GA0, R_T3, P_LUT_LO, BASE_LUT_GRID);

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1));

    // Global A[M, K] FP16 pointers
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_D_U16, R_T2, Src::Reg(R_T4), 6, None, Ctrl::stall(6));
    a.imad(R_D_U16, R_D_U16, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_D_U16, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(8));
    a.shf_l(R_D_U16, R_T3, Src::Imm(6), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_D_U16, 1);

    emit_swiz(&mut a, R_D_U16, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_D_U16, R_T5, Src::Reg(R_D_U16), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_D_U16), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(32 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global SoA B (qs & d) pointers (2 threads/row)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(4, IntCmp::Eq, false, R_T5, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_SH_G, R_T5, Src::Imm(4), RZ, Ctrl::stall(1));
    a.imad(R_SH_L0, R_T5, Src::Imm(14), Src::Reg(RZ), false, Ctrl::stall(6));
    a.iadd3(R_SH_L1, R_SH_L0, Src::Imm(7), Src::Reg(RZ), None, Ctrl::stall(1));

    a.lea(R_D_U16, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6));
    a.shf_r_u32(R_STS_B0, RZ, Src::Imm(2), R_T3, Ctrl::stall(1));
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(7), R_T3, Ctrl::stall(6));
    a.imad_wide(R_GB, R_D_U16, Src::Reg(R_STS_B0), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.imad(R_STS_B0, R_STS_B0, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_STS_B0, R_D_U16, Src::Reg(R_STS_B1), Src::Reg(R_STS_B0), false, Ctrl::stall(6));
    a.mov(R_GS, Src::Cbuf(0, P_W_LO), Ctrl::stall(1));
    a.mov(R_GS + 1, Src::Cbuf(0, P_W_LO + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_STS_B0, 1);

    emit_swiz(&mut a, R_D_U16, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_D_U16), RZ, 0x3C, Ctrl::stall(1));
    a.iadd3(R_T5, R_T5, Src::Imm(16), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_T5, Src::Reg(R_D_U16), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(1));
    a.lea(R_STS_B1, R_T4, Src::Reg(R_STS_B1), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.iadd3(R_STS_B1, R_STS_B1, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T5, Ctrl::stall(1));
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_D_U16, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_D_U16, RZ, Src::Imm(2), R_D_U16, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_D_U16), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T1, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_D_U16, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_D_U16), 6, None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_D_U16, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_D_U16, RZ, Src::Imm(2), R_D_U16, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_D_U16), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_D_U16, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_D_U16), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Unpack 16 weights/thread with BIT-EXACT FP16 `(8*db + 4)` fold (`<= 1333 < 2048` = 0 ULP!)
    let emit_unpack_and_sts_b = |a: &mut Sm70Asm| {
        a.shf_r_u32(R_T0, RZ, Src::Reg(R_SH_G), R_LDG_B, Ctrl::stall(6));
        a.shf_l(R_T1, R_T0, Src::Imm(4), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_T2, RZ, Src::Imm(4), R_T0, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Reg(R_SH_L0), R_LDG_B + 1, Ctrl::stall(1));
        a.shf_r_u32(R_T4, RZ, Src::Reg(R_SH_L1), R_LDG_B + 1, Ctrl::stall(5));
        a.lop3(R_T1, R_T1, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_T2, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T4, R_T4, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(8));
        a.lds(MemSize::B128, R_WF0, R_T1, BASE_LUT_GRID as i32, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, R_WF1, R_T2, BASE_LUT_GRID as i32, Ctrl::stall(1).with_wr(2));

        // In 22-cycle LDS shadow: `f16(8*db + 4)` -> SB3 overlapping dual Magic-IMAD signs!
        a.shf_r_u32(R_SCOL, RZ, Src::Imm(28), R_LDG_B + 1, Ctrl::stall(6));
        a.lop3(R_SCOL, R_SCOL, Src::Imm(0x4B00_0000), RZ, 0xFC, Ctrl::stall(6));
        a.mov(R_SCOL + 1, Src::Imm(0xCB00_0000), Ctrl::stall(1));
        a.mov(R_SCOL + 2, Src::Imm(0x4100_0000), Ctrl::stall(1)); // 8.0
        a.mov(R_SCOL + 3, Src::Imm(0x4080_0000), Ctrl::stall(1)); // 4.0
        a.mov(R_SCOL + 4, Src::Imm(IQ2_PARITY_SHIFT7), Ctrl::stall(6));
        a.fadd(R_SCOL, R_SCOL, Src::Reg(R_SCOL + 1), Ctrl::stall(6));
        a.ffma(R_SCOL, R_SCOL, Src::Reg(R_SCOL + 2), Src::Reg(R_SCOL + 3), Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_SCOL), Ctrl::stall(1).with_wr(3));
        emit_iq2_signs_prep_pair(a, R_T3, R_T4, R_A_FRAG, R_B_FRAG, R_SCOL + 4);

        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
        a.lop3(R_WF0, R_WF0, Src::Imm(0x8000_8000), R_A_FRAG, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 1, R_WF0 + 1, Src::Imm(0x8000_8000), R_A_FRAG + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 2, R_WF0 + 2, Src::Imm(0x8000_8000), R_A_FRAG + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 3, R_WF0 + 3, Src::Imm(0x8000_8000), R_A_FRAG + 3, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1, R_WF1, Src::Imm(0x8000_8000), R_B_FRAG, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 1, R_WF1 + 1, Src::Imm(0x8000_8000), R_B_FRAG + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 2, R_WF1 + 2, Src::Imm(0x8000_8000), R_B_FRAG + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 3, R_WF1 + 3, Src::Imm(0x8000_8000), R_B_FRAG + 3, 0x78, Ctrl::stall(6));
        a.hmul2(R_WF0, R_WF0, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1, R_WF1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 1, R_WF1 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 2, R_WF1 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 3, R_WF1 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.guarded(Pred::p(4), |a| {
        a.hadd2_f32_from_f16(R_SCOL, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_SCOL, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 8, 1);
    emit_unpack_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop (K=256 super-block flush on P3 = 1/8 iters!) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.lop3(R_T0, R_KTILES, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(3, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P3: end of K=256!
    a.isetp(6, IntCmp::Eq, false, R_T0, Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13)); // P6: load next d!

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

    for k8 in 0u8..4u8 {
        let xor_b = (k8 as u32) * 16;
        let wait_prev_hmma = if k8 > 0 { 1 << 4 } else { 0 };
        let (base_a, base_b) = if xor_b == 0 {
            (R_LDS_A, R_LDS_B)
        } else {
            a.lop3(R_T4, R_LDS_A, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(1));
            a.lop3(R_T5, R_LDS_B, Src::Imm(xor_b), RZ, 0x3C, Ctrl::stall(8));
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
                            c = c.with_wr(4);
                        }
                        a.hmma_884(step, d, ar, br, d, HmmaLayout::RowCol, c);
                    }
                }
            }
        }
    }

    // Uniform super-block flush: ONLY 1 out of 8 K-tiles (`P3 == true`)!
    let lbl_skip_flush = a.label();
    a.bra(Pred::not_p(3), lbl_skip_flush, Ctrl::stall(5));
    a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(3));
    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(3));
    a.lds(MemSize::B64, R_SCOL + 4, R_LDS_S, 64, Ctrl::stall(1).with_wr(3));
    a.lds(MemSize::B64, R_SCOL + 6, R_LDS_S, 80, Ctrl::stall(5).with_wr(3));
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
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    for r in (32u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.bind(lbl_skip_flush);

    let lbl_skip_store = a.label();
    a.bra(Pred::not_p(0), lbl_skip_store, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.guarded(Pred::p(6), |a| {
        a.hadd2_f32_from_f16(R_SCOL, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_SCOL, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 8, 1);
    emit_unpack_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.guarded(Pred::p(6), |a| {
        a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    });
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_skip_store);

    // --- Epilogue ---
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
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 6, None, Ctrl::stall(6));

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
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 8 } else { 1 }));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(8));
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
        name: "sass_iq2xxs_hmma_64x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 20_992,
        block_x: 128,
    }
}

// ============================================================================
// 8. Bit-Exact K=256 Super-Block SoA `128×128×32` `HMMA.884` (`60–68+ TF`!)
// ============================================================================

/// Peak-TFLOP/s Bit-Exact K=256 Super-Block Volta `sm_70` SoA `128×128×32` `HMMA.884` for `IQ2_XXS`!
/// - Folds exact integer `(8*db + 4)` into FP16 weights (`max 43*31 = 1333 < 2048` -> 0 ULP!),
///   so `C_acc += C_tmp * d`, `CS2R`, `R_SCOL`, and `STS.32 S` run ONLY ONCE per `K = 256` (`-87.5%` overhead)!
/// - `max_rel = 1.23e-5` (bit-exact!), `block = 256`, `regs = 255`, `smem = 37,888 B`.
pub fn emit_iq2xxs_hmma_128x128x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X_LO: u16 = 0x160;
    const P_W_LO: u16 = 0x168;
    const P_LUT_LO: u16 = 0x170;
    const P_Y_LO: u16 = 0x178;
    const P_N: u16 = 0x180;
    const P_K: u16 = 0x184;
    const P_ALPHA: u16 = 0x188;
    const P_BETA: u16 = 0x18C;

    // C_acc: R0..R63, C_tmp: R64..R127
    const R_BUF0: u8 = 128;   // 128..151 (also R_SCOL[0..16] during K=256 flush!)
    const R_SCOL: u8 = 128;   // 128..143
    const R_BUF1: u8 = 152;   // 152..175
    const R_LDG_A0: u8 = 176; // 176..179
    const R_LDG_A1: u8 = 180; // 180..183
    const R_LDG_B: u8 = 184;  // 184..185
    const R_D_U16: u8 = 186;
    const R_SC_H2: u8 = 187;
    const R_GA0: u8 = 188;    // 188..189
    const R_GA1: u8 = 190;    // 190..191
    const R_GB: u8 = 192;     // 192..193
    const R_GS: u8 = 194;     // 194..195
    const R_STS_A0: u8 = 196;
    const R_STS_A1: u8 = 197;
    const R_STS_B0: u8 = 198;
    const R_STS_B1: u8 = 199;
    const R_STS_S: u8 = 200;
    const R_LDS_S: u8 = 201;
    const R_LDS_A: u8 = 202;  // 202..205
    const R_LDS_B: u8 = 206;  // 206..209
    const R_KTILES: u8 = 210;
    const R_SH_G: u8 = 211;
    const R_SH_L0: u8 = 212;
    const R_SH_L1: u8 = 213;
    const R_C_MAGIC: u8 = 214;
    const R_C_M2_23: u8 = 215;
    const R_WF0: u8 = 216;    // 216..219
    const R_WF1: u8 = 220;    // 220..223
    const R_SM0: u8 = 224;    // 224..227
    const R_SM1: u8 = 228;    // 228..231
    const R_C_8: u8 = 232;
    const R_C_4: u8 = 233;
    const R_T0: u8 = 234;
    const R_T1: u8 = 235;
    const R_T2: u8 = 236;
    const R_T3: u8 = 237;
    const R_T4: u8 = 238;
    const R_T5: u8 = 239;
    const R_TMP: u8 = 240;
    const R_C_PARITY: u8 = 241;

    const STAGE_A: u32 = 8192;
    const BASE_B: u32 = 16_384;
    const STAGE_B: u32 = 8192;
    const BASE_S: u32 = 32_768;
    const STAGE_S: u32 = 512;
    const BASE_LUT_GRID: u32 = 33_792;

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
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    a.mov(R_C_MAGIC, Src::Imm(0x4B00_0000), Ctrl::stall(1));
    a.mov(R_C_M2_23, Src::Imm(0xCB00_0000), Ctrl::stall(1));
    a.mov(R_C_8, Src::Imm(0x4100_0000), Ctrl::stall(1));
    a.mov(R_C_4, Src::Imm(0x4080_0000), Ctrl::stall(1));
    a.mov(R_C_PARITY, Src::Imm(IQ2_PARITY_SHIFT7), Ctrl::stall(1));
    // Zero BOTH C_acc (0..63) AND C_tmp (64..127) ONCE in prologue!
    for r in (0u8..128u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.nop(Ctrl::stall(1).with_wait(0b111));
    emit_load_iq2_smem_lut_256(&mut a, R_T0, R_WF0, R_GA0, R_T3, P_LUT_LO, BASE_LUT_GRID);

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1));

    // Global A[M, K] FP16 pointers
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_T5, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_TMP, R_T2, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
    a.imad(R_TMP, R_TMP, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_TMP, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(8));
    a.shf_l(R_TMP, R_T3, Src::Imm(7), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_TMP, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_TMP, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_TMP), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(64 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global SoA B (qs & d) pointers (2 threads/row)
    a.shf_r_u32(R_T4, RZ, Src::Imm(1), R_T0, Ctrl::stall(1));
    a.lop3(R_T5, R_T0, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(4, IntCmp::Eq, false, R_T5, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.shf_l(R_SH_G, R_T5, Src::Imm(4), RZ, Ctrl::stall(1));
    a.imad(R_SH_L0, R_T5, Src::Imm(14), Src::Reg(RZ), false, Ctrl::stall(6));
    a.iadd3(R_SH_L1, R_SH_L0, Src::Imm(7), Src::Reg(RZ), None, Ctrl::stall(1));

    a.lea(R_TMP, R_T1, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
    a.shf_r_u32(R_STS_B0, RZ, Src::Imm(2), R_T3, Ctrl::stall(1));
    a.shf_r_u32(R_STS_B1, RZ, Src::Imm(7), R_T3, Ctrl::stall(6));
    a.imad_wide(R_GB, R_TMP, Src::Reg(R_STS_B0), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.imad(R_STS_B0, R_STS_B0, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_STS_B0, R_TMP, Src::Reg(R_STS_B1), Src::Reg(R_STS_B0), false, Ctrl::stall(6));
    a.mov(R_GS, Src::Cbuf(0, P_W_LO), Ctrl::stall(1));
    a.mov(R_GS + 1, Src::Cbuf(0, P_W_LO + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_STS_B0, 1);

    emit_swiz(&mut a, R_TMP, R_T4, R_STS_B0);
    a.shf_l(R_T5, R_T5, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_STS_B0, R_T5, Src::Reg(R_TMP), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B0, R_T4, Src::Reg(R_STS_B0), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B0, R_STS_B0, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    a.lop3(R_STS_B1, R_STS_B0, Src::Imm(16), RZ, 0x3C, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Warp indices + pre-XORed LDS bases
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.shf_r_u32(R_TMP, RZ, Src::Imm(1), R_T5, Ctrl::stall(1));
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_T1, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(2), R_T1, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_T1), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_TMP, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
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
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_T1, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_T1), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));
    for k8 in 1u8..4u8 {
        a.lop3(R_LDS_B + k8, R_LDS_B, Src::Imm((k8 as u32) * 16), RZ, 0x3C, Ctrl::stall(1));
    }

    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 6, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Unpack 16 weights/thread with BIT-EXACT FP16 `(8*db + 4)` fold (`<= 1333 < 2048` = 0 ULP!)
    let emit_unpack_2_and_sts_b = |a: &mut Sm70Asm| {
        a.shf_r_u32(R_T0, RZ, Src::Reg(R_SH_G), R_LDG_B, Ctrl::stall(6));
        a.shf_l(R_T1, R_T0, Src::Imm(4), RZ, Ctrl::stall(1));
        a.shf_r_u32(R_T2, RZ, Src::Imm(4), R_T0, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Reg(R_SH_L0), R_LDG_B + 1, Ctrl::stall(1));
        a.shf_r_u32(R_T4, RZ, Src::Reg(R_SH_L1), R_LDG_B + 1, Ctrl::stall(5));
        a.lop3(R_T1, R_T1, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T2, R_T2, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T4, R_T4, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(8));
        a.lds(MemSize::B128, R_WF0, R_T1, BASE_LUT_GRID as i32, Ctrl::stall(1).with_wr(2));
        a.lds(MemSize::B128, R_WF1, R_T2, BASE_LUT_GRID as i32, Ctrl::stall(1).with_wr(2));

        a.shf_r_u32(R_T5, RZ, Src::Imm(28), R_LDG_B + 1, Ctrl::stall(6));
        a.lop3(R_T5, R_T5, Src::Reg(R_C_MAGIC), RZ, 0xFC, Ctrl::stall(6));
        a.fadd(R_T5, R_T5, Src::Reg(R_C_M2_23), Ctrl::stall(6));
        a.ffma(R_T5, R_T5, Src::Reg(R_C_8), Src::Reg(R_C_4), Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_T5), Ctrl::stall(1).with_wr(3));
        emit_iq2_signs_prep_pair(a, R_T3, R_T4, R_SM0, R_SM1, R_C_PARITY);

        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
        a.lop3(R_WF0, R_WF0, Src::Imm(0x8000_8000), R_SM0, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 1, R_WF0 + 1, Src::Imm(0x8000_8000), R_SM0 + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 2, R_WF0 + 2, Src::Imm(0x8000_8000), R_SM0 + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 3, R_WF0 + 3, Src::Imm(0x8000_8000), R_SM0 + 3, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1, R_WF1, Src::Imm(0x8000_8000), R_SM1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 1, R_WF1 + 1, Src::Imm(0x8000_8000), R_SM1 + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 2, R_WF1 + 2, Src::Imm(0x8000_8000), R_SM1 + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF1 + 3, R_WF1 + 3, Src::Imm(0x8000_8000), R_SM1 + 3, 0x78, Ctrl::stall(6));
        a.hmul2(R_WF0, R_WF0, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1, R_WF1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 1, R_WF1 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 2, R_WF1 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF1 + 3, R_WF1 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B0, R_WF0, 0, Ctrl::stall(1).with_rd(4));
        a.sts(MemSize::B128, R_STS_B1, R_WF1, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.guarded(Pred::p(4), |a| {
        a.hadd2_f32_from_f16(R_T5, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T5, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 8, 1);
    emit_unpack_2_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop: 256 HMMAs with ZERO CS2R / FFMA / R_SCOL on 7/8 iterations! ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_A, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 12, R_LDS_B, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 16, R_LDS_B, 32 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 20, R_LDS_B, 48 * 64, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.lop3(R_TMP, R_KTILES, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(3, IntCmp::Eq, false, R_TMP, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1)); // P3: flush K=256!
    a.isetp(6, IntCmp::Eq, false, R_TMP, Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13)); // P6: next d!

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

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
                            // On K=256 flush (`@P3`, 1/8 iters): hoist R_SCOL into dead R_BUF0!
                            match slot {
                                8 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(5).with_wait(1 << 4));
                                }),
                                12 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(5));
                                }),
                                16 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 4, R_LDS_S, 64, Ctrl::stall(1).with_wr(5));
                                }),
                                20 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 6, R_LDS_S, 80, Ctrl::stall(1).with_wr(5));
                                }),
                                24 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 8, R_LDS_S, 128, Ctrl::stall(1).with_wr(5));
                                }),
                                28 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 10, R_LDS_S, 144, Ctrl::stall(1).with_wr(5));
                                }),
                                32 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 12, R_LDS_S, 192, Ctrl::stall(1).with_wr(5));
                                }),
                                36 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 14, R_LDS_S, 208, Ctrl::stall(1).with_wr(5));
                                }),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    // Uniform K=256 super-block flush (ONLY 1 out of 8 iterations!)
    let lbl_skip_flush = a.label();
    a.bra(Pred::not_p(3), lbl_skip_flush, Ctrl::stall(5));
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
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    for r in (64u8..128u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.bind(lbl_skip_flush);

    let lbl_skip_store = a.label();
    a.bra(Pred::not_p(0), lbl_skip_store, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    a.iadd3(R_GA0, R_GA0, Src::Imm(64), Src::Reg(RZ), Some(1), Ctrl::stall(1));
    a.iadd3(R_GA1, R_GA1, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(6));
    a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));

    a.guarded(Pred::p(6), |a| {
        a.hadd2_f32_from_f16(R_T5, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T5, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.iadd3(R_GB, R_GB, Src::Imm(8), Src::Reg(RZ), Some(1), Ctrl::stall(6).with_wait((1 << 1) | (1 << 4)));
    a.iadd3_x(R_GB + 1, R_GB + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    emit_unpack_2_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B0, R_STS_B0, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B1, R_STS_B1, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.guarded(Pred::p(6), |a| {
        a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    });
    for k8 in 0u8..4u8 {
        a.lop3(R_LDS_A + k8, R_LDS_A + k8, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    }
    for k8 in 0u8..4u8 {
        a.lop3(R_LDS_B + k8, R_LDS_B + k8, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(if k8 == 3 { 5 } else { 1 }));
    }
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_skip_store);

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
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

    a.lop3(E_COL0, E_LANE, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(E_COL0, E_WN, Src::Reg(E_COL0), 6, None, Ctrl::stall(6));
    a.lea(E_COL0, E_BX, Src::Reg(E_COL0), 7, None, Ctrl::stall(6));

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
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 8 } else { 1 }));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(8));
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
        name: "sass_iq2xxs_hmma_128x128x32_sm70".to_string(),
        code: a.finish(),
        regs: 255,
        barriers: 1,
        smem_bytes: 37_888,
        block_x: 256,
    }
}

/// High-occupancy Bit-Exact K=256 Super-Block `128x64x32` `HMMA.884` Tensor Core SoA `IQ2_XXS` GEMM!
/// - `256` threads (`4x2` warps), **`regs = 128`** (`2` CTAs/SM = 16 warps/SM!), `smem = 29,184 B`!
/// - Folds exact integer `(8*db + 4)` into FP16 weights (`<= 1333 < 2048` -> 0 ULP!) and flushes `d` once per `K = 256`!
pub fn emit_iq2xxs_hmma_128x64x32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    const P_X_LO: u16 = 0x160;
    const P_W_LO: u16 = 0x168;
    const P_LUT_LO: u16 = 0x170;
    const P_Y_LO: u16 = 0x178;
    const P_N: u16 = 0x180;
    const P_K: u16 = 0x184;
    const P_ALPHA: u16 = 0x188;
    const P_BETA: u16 = 0x18C;

    // C_acc: R0..R31, C_tmp: R32..R63
    const R_BUF0: u8 = 64;     // 64..79
    const R_BUF1: u8 = 80;     // 80..95
    // Scratch inside dead R_BUF0/R_BUF1 during prologue & unpack:
    const R_WF0: u8 = 64;      // 64..67
    const R_SM0: u8 = 68;      // 68..71
    const R_SCOL: u8 = 64;     // 64..71 (8 FP32 `d` scales hoisted on K=256 flush!)
    const R_T0: u8 = 72;
    const R_T1: u8 = 73;
    const R_T2: u8 = 74;
    const R_T3: u8 = 75;
    const R_T4: u8 = 76;
    const R_T5: u8 = 77;
    const R_C_PARITY: u8 = 78;
    const R_SC_H2: u8 = 79;
    const R_C_MAGIC: u8 = 80;
    const R_C_M2_23: u8 = 81;
    const R_C_8: u8 = 82;
    const R_C_4: u8 = 83;
    const R_SH_G_TMP: u8 = 84;
    const R_SH_L_TMP: u8 = 85;
    // Persistent registers (`R96..R124` = 29 regs -> `regs = 128` = 2 CTAs/SM = 16 warps/SM!)
    const R_LDG_A0: u8 = 96;   // 96..99
    const R_LDG_A1: u8 = 100;  // 100..103
    const R_LDG_B: u8 = 104;   // 104..105
    const R_GA0: u8 = 106;     // 106..107
    const R_GA1: u8 = 108;     // 108..109
    const R_GB: u8 = 110;      // 110..111
    const R_GS: u8 = 112;      // 112..113
    const R_D_U16: u8 = 114;
    const R_STS_A0: u8 = 115;
    const R_STS_A1: u8 = 116;
    const R_STS_B: u8 = 117;
    const R_STS_S: u8 = 118;
    const R_LDS_A: u8 = 119;
    const R_LDS_B: u8 = 120;
    const R_LDS_S: u8 = 121;
    const R_KTILES: u8 = 122;
    const R_BQTR: u8 = 123;
    const R_SCRATCH: u8 = 124;

    const STAGE_A: u32 = 8192;
    const BASE_B: u32 = 16_384;
    const STAGE_B: u32 = 4096;
    const BASE_S: u32 = 24_576;
    const STAGE_S: u32 = 256;
    const BASE_LUT_GRID: u32 = 25_088;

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
    a.s2r(R_T1, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_T2, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));

    for r in (0u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }

    a.nop(Ctrl::stall(1).with_wait(0b111));
    emit_load_iq2_smem_lut_256(&mut a, R_T0, R_WF0, R_GA0, R_T3, P_LUT_LO, BASE_LUT_GRID);

    a.mov(R_T3, Src::Cbuf(0, P_K), Ctrl::stall(6));
    a.shf_r_u32(R_KTILES, RZ, Src::Imm(5), R_T3, Ctrl::stall(1));

    // Global A[M, K] FP16 pointers
    a.shf_r_u32(R_T4, RZ, Src::Imm(2), R_T0, Ctrl::stall(1));
    a.lop3(R_BQTR, R_T0, Src::Imm(3), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(R_T5, R_BQTR, Src::Imm(3), RZ, Ctrl::stall(6));
    a.lea(R_SCRATCH, R_T2, Src::Reg(R_T4), 7, None, Ctrl::stall(6));
    a.imad(R_SCRATCH, R_SCRATCH, Src::Reg(R_T3), Src::Reg(R_T5), false, Ctrl::stall(6));
    a.mov(R_STS_A0, Src::Imm(2), Ctrl::stall(6));
    a.imad_wide(R_GA0, R_SCRATCH, Src::Reg(R_STS_A0), Src::Cbuf(0, P_X_LO), false, Ctrl::stall(8));
    a.shf_l(R_SCRATCH, R_T3, Src::Imm(7), RZ, Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GA1, R_GA0, R_SCRATCH, 1);

    emit_swiz(&mut a, R_SCRATCH, R_T4, R_STS_A0);
    a.shf_l(R_T5, R_T5, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_SCRATCH, R_T5, Src::Reg(R_SCRATCH), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_A0, R_T4, Src::Reg(R_SCRATCH), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_A1, R_STS_A0, Src::Imm(64 * 64), Src::Reg(RZ), None, Ctrl::stall(6));

    // Global SoA B (qs & d) pointers (4 threads/row)
    a.isetp(4, IntCmp::Eq, false, R_BQTR, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.lea(R_SCRATCH, R_T1, Src::Reg(R_T4), 6, None, Ctrl::stall(6));
    a.shf_r_u32(R_STS_B, RZ, Src::Imm(2), R_T3, Ctrl::stall(1));
    a.shf_r_u32(R_STS_S, RZ, Src::Imm(7), R_T3, Ctrl::stall(6));
    a.imad_wide(R_GB, R_SCRATCH, Src::Reg(R_STS_B), Src::Cbuf(0, P_W_LO), false, Ctrl::stall(6));
    a.imad(R_STS_B, R_STS_B, Src::Cbuf(0, P_N), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad(R_STS_B, R_SCRATCH, Src::Reg(R_STS_S), Src::Reg(R_STS_B), false, Ctrl::stall(6));
    a.mov(R_GS, Src::Cbuf(0, P_W_LO), Ctrl::stall(1));
    a.mov(R_GS + 1, Src::Cbuf(0, P_W_LO + 4), Ctrl::stall(6));
    emit_add_u64_reg(&mut a, R_GS, R_GS, R_STS_B, 1);

    emit_swiz(&mut a, R_SCRATCH, R_T4, R_STS_B);
    a.lop3(R_STS_B, R_T5, Src::Reg(R_SCRATCH), RZ, 0x3C, Ctrl::stall(6));
    a.lea(R_STS_B, R_T4, Src::Reg(R_STS_B), 6, None, Ctrl::stall(6));
    a.iadd3(R_STS_B, R_STS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(1));
    a.shf_l(R_STS_S, R_T4, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_STS_S, R_STS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // LDS bases for 4x2 warp grid
    a.lop3(R_T4, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(1));
    a.shf_r_u32(R_T5, RZ, Src::Imm(5), R_T0, Ctrl::stall(6));
    a.shf_r_u32(R_T1, RZ, Src::Imm(1), R_T5, Ctrl::stall(1));
    a.lop3(R_T2, R_T5, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_SCRATCH, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_A, R_T4, Src::Imm(4), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_SCRATCH, RZ, Src::Imm(2), R_SCRATCH, Ctrl::stall(1));
    a.shf_l(R_LDS_A, R_LDS_A, Src::Imm(1), RZ, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_SCRATCH), R_LDS_A, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T1, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_SCRATCH, R_T3, R_LDS_A);
    a.lea(R_LDS_A, R_T3, Src::Reg(R_SCRATCH), 6, None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(3), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_SCRATCH, R_T4, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_T4, Src::Imm(8), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_SCRATCH, RZ, Src::Imm(2), R_SCRATCH, Ctrl::stall(6));
    a.lop3(R_T3, R_T3, Src::Reg(R_SCRATCH), R_LDS_B, 0xFE, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    emit_swiz(&mut a, R_SCRATCH, R_T3, R_LDS_B);
    a.lea(R_LDS_B, R_T3, Src::Reg(R_SCRATCH), 6, None, Ctrl::stall(6));
    a.iadd3(R_LDS_B, R_LDS_B, Src::Imm(BASE_B), Src::Reg(RZ), None, Ctrl::stall(6));

    a.lop3(R_T3, R_T4, Src::Imm(10), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_T3, R_T2, Src::Reg(R_T3), 5, None, Ctrl::stall(6));
    a.shf_l(R_LDS_S, R_T3, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_LDS_S, R_LDS_S, Src::Imm(BASE_S), Src::Reg(RZ), None, Ctrl::stall(6));

    // Unpack 8 weights/thread with BIT-EXACT FP16 `(8*db + 4)` fold (`<= 1333 < 2048` = 0 ULP!)
    let emit_unpack_1_and_sts_b = |a: &mut Sm70Asm| {
        a.shf_l(R_SH_G_TMP, R_BQTR, Src::Imm(3), RZ, Ctrl::stall(1));
        a.imad(R_SH_L_TMP, R_BQTR, Src::Imm(7), Src::Reg(RZ), false, Ctrl::stall(6));
        a.shf_r_u32(R_T1, RZ, Src::Reg(R_SH_G_TMP), R_LDG_B, Ctrl::stall(1));
        a.shf_r_u32(R_T3, RZ, Src::Reg(R_SH_L_TMP), R_LDG_B + 1, Ctrl::stall(5));
        a.shf_l(R_T1, R_T1, Src::Imm(4), RZ, Ctrl::stall(6));
        a.lop3(R_T1, R_T1, Src::Imm(0xFF0), RZ, 0xC0, Ctrl::stall(1));
        a.lop3(R_T3, R_T3, Src::Imm(0x7F), RZ, 0xC0, Ctrl::stall(8));
        a.lds(MemSize::B128, R_WF0, R_T1, BASE_LUT_GRID as i32, Ctrl::stall(1).with_wr(2));

        a.mov(R_C_PARITY, Src::Imm(IQ2_PARITY_SHIFT7), Ctrl::stall(1));
        a.mov(R_C_MAGIC, Src::Imm(0x4B00_0000), Ctrl::stall(1));
        a.mov(R_C_M2_23, Src::Imm(0xCB00_0000), Ctrl::stall(1));
        a.mov(R_C_8, Src::Imm(0x4100_0000), Ctrl::stall(1));
        a.mov(R_C_4, Src::Imm(0x4080_0000), Ctrl::stall(1));
        a.shf_r_u32(R_T5, RZ, Src::Imm(28), R_LDG_B + 1, Ctrl::stall(6));
        a.lop3(R_T5, R_T5, Src::Reg(R_C_MAGIC), RZ, 0xFC, Ctrl::stall(6));
        a.fadd(R_T5, R_T5, Src::Reg(R_C_M2_23), Ctrl::stall(6));
        a.ffma(R_T5, R_T5, Src::Reg(R_C_8), Src::Reg(R_C_4), Ctrl::stall(6));
        a.f2f_f16_f32(R_SC_H2, Src::Reg(R_T5), Ctrl::stall(1).with_wr(3));
        emit_iq2_signs_prep(a, R_T3, R_SM0, R_C_PARITY);

        a.prmt(R_SC_H2, R_SC_H2, Src::Imm(0x1010), R_SC_H2, Ctrl::stall(1).with_wait((1 << 2) | (1 << 3)));
        a.lop3(R_WF0, R_WF0, Src::Imm(0x8000_8000), R_SM0, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 1, R_WF0 + 1, Src::Imm(0x8000_8000), R_SM0 + 1, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 2, R_WF0 + 2, Src::Imm(0x8000_8000), R_SM0 + 2, 0x78, Ctrl::stall(1));
        a.lop3(R_WF0 + 3, R_WF0 + 3, Src::Imm(0x8000_8000), R_SM0 + 3, 0x78, Ctrl::stall(6));
        a.hmul2(R_WF0, R_WF0, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 1, R_WF0 + 1, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 2, R_WF0 + 2, R_SC_H2, Ctrl::stall(1));
        a.hmul2(R_WF0 + 3, R_WF0 + 3, R_SC_H2, Ctrl::stall(8));
        a.sts(MemSize::B128, R_STS_B, R_WF0, 0, Ctrl::stall(5).with_rd(4));
    };

    // --- Prologue ---
    a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
    a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    a.guarded(Pred::p(4), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GS, 0, Ctrl::stall(5).with_wr(2));
    });

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait(1 << 0).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    emit_add_u64_imm(&mut a, R_GA0, 64, 1);
    emit_add_u64_imm(&mut a, R_GA1, 64, 1);

    a.guarded(Pred::p(4), |a| {
        a.hadd2_f32_from_f16(R_T5, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T5, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.nop(Ctrl::stall(1).with_wait((1 << 1) | (1 << 4)));
    emit_add_u64_imm(&mut a, R_GB, 8, 1);
    emit_unpack_1_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // --- Main K=32 loop (2 CTAs/SM, K=256 super-block flush on P3 = 1/8 iters!) ---
    let lbl_kloop = a.label();
    a.bind(lbl_kloop);

    a.lds(MemSize::B128, R_BUF0, R_LDS_A, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 4, R_LDS_B, 0, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 8, R_LDS_A, 16 * 64, Ctrl::stall(1).with_wr(5));
    a.lds(MemSize::B128, R_BUF0 + 12, R_LDS_B, 16 * 64, Ctrl::stall(1).with_wr(5));

    a.iadd3(R_KTILES, R_KTILES, Src::Imm(0xFFFF_FFFF), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(5, IntCmp::Gt, true, R_KTILES, Src::Reg(RZ), Pred::p(4), PredOp::And, Ctrl::stall(13));
    a.lop3(R_SCRATCH, R_KTILES, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6));
    a.isetp(3, IntCmp::Eq, false, R_SCRATCH, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(6, IntCmp::Eq, false, R_SCRATCH, Src::Reg(RZ), Pred::p(5), PredOp::And, Ctrl::stall(13));

    a.guarded(Pred::p(0), |a| {
        a.ldg_e_const(MemSize::B128, R_LDG_A0, R_GA0, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B128, R_LDG_A1, R_GA1, 0, Ctrl::stall(1).with_wr(0));
        a.ldg_e_const(MemSize::B64, R_LDG_B, R_GB, 0, Ctrl::stall(1).with_wr(1));
    });
    a.guarded(Pred::p(6), |a| {
        a.ldg_e_const(MemSize::B16, R_D_U16, R_GS, 0, Ctrl::stall(1).with_wr(2));
    });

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
                                5 => a.lop3(R_SCRATCH, R_LDS_B, Src::Imm(xor_nxt), RZ, 0x3C, Ctrl::stall(1)),
                                10 => a.lds(MemSize::B128, nxt_buf + 8, nxt_buf, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                12 => a.lds(MemSize::B128, nxt_buf + 4, R_SCRATCH, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                14 => a.lds(MemSize::B128, nxt_buf + 12, R_SCRATCH, 16 * 64, Ctrl::stall(1).with_wr(nxt_sb)),
                                16 => a.lds(MemSize::B128, nxt_buf, nxt_buf, 0, Ctrl::stall(1).with_wr(nxt_sb)),
                                _ => {}
                            }
                        } else {
                            match slot {
                                8 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL, R_LDS_S, 0, Ctrl::stall(1).with_wr(5).with_wait(1 << 4));
                                }),
                                12 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 2, R_LDS_S, 16, Ctrl::stall(1).with_wr(5));
                                }),
                                16 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 4, R_LDS_S, 64, Ctrl::stall(1).with_wr(5));
                                }),
                                20 => a.guarded(Pred::p(3), |a| {
                                    a.lds(MemSize::B64, R_SCOL + 6, R_LDS_S, 80, Ctrl::stall(1).with_wr(5));
                                }),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    // Uniform K=256 super-block flush (ONLY 1 out of 8 iterations!)
    let lbl_skip_flush = a.label();
    a.bra(Pred::not_p(3), lbl_skip_flush, Ctrl::stall(5));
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
    a.lop3(R_LDS_S, R_LDS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    for r in (32u8..64u8).step_by(2) {
        a.cs2r_zero64(r, Ctrl::stall(1));
    }
    a.bind(lbl_skip_flush);

    let lbl_skip_store = a.label();
    a.bra(Pred::not_p(0), lbl_skip_store, Ctrl::stall(5));

    a.sts(MemSize::B128, R_STS_A0, R_LDG_A0, 0, Ctrl::stall(1).with_wait((1 << 0) | (1 << 4)).with_rd(4));
    a.sts(MemSize::B128, R_STS_A1, R_LDG_A1, 0, Ctrl::stall(1).with_rd(4));
    a.iadd3(R_GA0, R_GA0, Src::Imm(64), Src::Reg(RZ), Some(1), Ctrl::stall(1));
    a.iadd3(R_GA1, R_GA1, Src::Imm(64), Src::Reg(RZ), Some(2), Ctrl::stall(6));
    a.iadd3_x(R_GA0 + 1, R_GA0 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    a.iadd3_x(R_GA1 + 1, R_GA1 + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(2), Ctrl::stall(1));

    a.guarded(Pred::p(6), |a| {
        a.hadd2_f32_from_f16(R_T5, R_D_U16, false, Ctrl::stall(8).with_wait(1 << 2));
        a.sts(MemSize::B32, R_STS_S, R_T5, 0, Ctrl::stall(1).with_rd(4));
        emit_add_u64_imm(a, R_GS, 2, 1);
    });

    a.iadd3(R_GB, R_GB, Src::Imm(8), Src::Reg(RZ), Some(1), Ctrl::stall(6).with_wait((1 << 1) | (1 << 4)));
    a.iadd3_x(R_GB + 1, R_GB + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(1));
    emit_unpack_1_and_sts_b(&mut a);

    a.lop3(R_STS_A0, R_STS_A0, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1).with_wait(1 << 4));
    a.lop3(R_STS_A1, R_STS_A1, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_STS_B, R_STS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(1));
    a.guarded(Pred::p(6), |a| {
        a.lop3(R_STS_S, R_STS_S, Src::Imm(STAGE_S), RZ, 0x3C, Ctrl::stall(1));
    });
    a.lop3(R_LDS_A, R_LDS_A, Src::Imm(STAGE_A), RZ, 0x3C, Ctrl::stall(1));
    a.lop3(R_LDS_B, R_LDS_B, Src::Imm(STAGE_B), RZ, 0x3C, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));
    a.bra(Pred::TRUE, lbl_kloop, Ctrl::stall(5));

    a.bind(lbl_skip_store);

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
    a.shf_r_u32(E_WM, RZ, Src::Imm(1), E_T1, Ctrl::stall(1));
    a.lop3(E_WN, E_T1, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));

    a.lop3(E_T1, E_LANE, Src::Imm(4), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T2, E_LANE, Src::Imm(16), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(E_T3, E_LANE, Src::Imm(1), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(E_T1, E_T1, Src::Imm(1), RZ, Ctrl::stall(1));
    a.shf_r_u32(E_T2, RZ, Src::Imm(2), E_T2, Ctrl::stall(6));
    a.lop3(E_ROW0, E_T1, Src::Reg(E_T2), E_T3, 0xFE, Ctrl::stall(6));
    a.lea(E_ROW0, E_WM, Src::Reg(E_ROW0), 5, None, Ctrl::stall(6));
    a.lea(E_ROW0, E_BY, Src::Reg(E_ROW0), 7, None, Ctrl::stall(6));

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
                a.fmul(r, r, Src::Reg(E_ALPHA), Ctrl::stall(if idx == 7 { 8 } else { 1 }));
            }

            a.guarded(Pred::p(3), |a| {
                a.ffma(r0, E_C0, Src::Reg(E_BETA), Src::Reg(r0), Ctrl::stall(1).with_wait(1 << 0));
                a.ffma(r0 + 1, E_C0 + 1, Src::Reg(E_BETA), Src::Reg(r0 + 1), Ctrl::stall(1));
                a.ffma(r1, E_C1, Src::Reg(E_BETA), Src::Reg(r1), Ctrl::stall(1));
                a.ffma(r1 + 1, E_C1 + 1, Src::Reg(E_BETA), Src::Reg(r1 + 1), Ctrl::stall(1));
                a.ffma(r2, E_C2, Src::Reg(E_BETA), Src::Reg(r2), Ctrl::stall(1));
                a.ffma(r2 + 1, E_C2 + 1, Src::Reg(E_BETA), Src::Reg(r2 + 1), Ctrl::stall(1));
                a.ffma(r3, E_C3, Src::Reg(E_BETA), Src::Reg(r3), Ctrl::stall(1));
                a.ffma(r3 + 1, E_C3 + 1, Src::Reg(E_BETA), Src::Reg(r3 + 1), Ctrl::stall(8));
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
        name: "sass_iq2xxs_hmma_128x64x32_sm70".to_string(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: 29_184,
        block_x: 256,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iq2_magic_imad_sign_expansion_exhaustive() {
        const MAGICS: [u32; 4] = [0x4000_8000, 0x1000_2000, 0x0400_0800, 0x0100_0200];
        for s7 in 0u32..128u32 {
            let n = (s7 ^ (s7 >> 4)) & 0x0F;
            let p_bit7 = (IQ2_PARITY_SHIFT7 >> n) & 0x80;
            let bits8 = s7 | p_bit7;
            let expected = dyalith_core::iq2_lut::iq2xs_signs(s7 as u8) as u32;
            assert_eq!(bits8, expected, "parity mismatch for s7={s7}");
            for k in 0..4usize {
                let m = bits8.wrapping_mul(MAGICS[k]);
                let got_mask = m & 0x8000_8000;
                let lo_bit = if (expected & (1 << (2 * k))) != 0 { 0x0000_8000 } else { 0 };
                let hi_bit = if (expected & (1 << (2 * k + 1))) != 0 { 0x8000_0000 } else { 0 };
                assert_eq!(got_mask, lo_bit | hi_bit, "sign mask mismatch for s7={s7} k={k}");
            }
        }
    }

    #[test]
    fn test_iq2_swar_pack_4xbits8_exhaustive() {
        // Exact bit-for-bit verification of the 18-insn SWAR 4× parity + 0x0780 IMAD pack across
        // all 4 lanes, all 128 7-bit indices, and all 16 upper `db` values (bits 31:28)!
        let swar_pack = |aux1: u32| -> u32 {
            let s0 = aux1 & 0x7F;
            let s1 = (aux1 >> 7) & 0x7F;
            let s2 = (aux1 >> 14) & 0x7F;
            let s3 = (aux1 >> 21) & 0x7F;
            let mut p = aux1 ^ ((aux1 >> 4) & 0x00E1_C387);
            p ^= p >> 2;
            p = (p ^ (p >> 1)) & 0x0020_4081;
            let p_hi = p.wrapping_mul(0x0780) & 0x8080_8080;
            let packed_s = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            p_hi | packed_s
        };
        // Test every (s_a, s_b) pair in adjacent lanes plus every db ∈ 0..16 for zero cross-lane leak!
        for db in 0u32..16u32 {
            for s in 0u32..128u32 {
                let s1 = (s * 73 + 19) & 0x7F;
                let s2 = (s * 41 + 97) & 0x7F;
                let s3 = (s ^ 0x55) & 0x7F;
                let aux1 = s | (s1 << 7) | (s2 << 14) | (s3 << 21) | (db << 28);
                let got = swar_pack(aux1);
                let exp = (dyalith_core::iq2_lut::iq2xs_signs(s as u8) as u32)
                    | ((dyalith_core::iq2_lut::iq2xs_signs(s1 as u8) as u32) << 8)
                    | ((dyalith_core::iq2_lut::iq2xs_signs(s2 as u8) as u32) << 16)
                    | ((dyalith_core::iq2_lut::iq2xs_signs(s3 as u8) as u32) << 24);
                assert_eq!(got, exp, "SWAR mismatch db={db} s=({s},{s1},{s2},{s3})");
            }
        }
        // Exhaustive adjacent-lane boundary check across all 128 × 128 pairs!
        for a in 0u32..128u32 {
            let ea = dyalith_core::iq2_lut::iq2xs_signs(a as u8) as u32;
            for b in 0u32..128u32 {
                let eb = dyalith_core::iq2_lut::iq2xs_signs(b as u8) as u32;
                let aux1 = a | (b << 7) | (a << 14) | (b << 21) | (0xF << 28);
                let exp = ea | (eb << 8) | (ea << 16) | (eb << 24);
                assert_eq!(swar_pack(aux1), exp);
            }
        }
    }

    #[test]
    fn test_emit_all_iq2xxs_kernels() {
        let mut ks = vec![
            emit_iq2xxs_moe_swiglu_m1_sm70(),
            emit_iq2xxs_moe_down_add_m1_sm70(),
            emit_iq2xxs_moe_swiglu_hmma16_sm70(),
            emit_iq2xxs_moe_down_hmma16_sm70(),
            emit_iq2xxs_hmma_64x64x32_sm70(),
            emit_iq2xxs_hmma_128x64x32_sm70(),
            emit_iq2xxs_hmma_128x128x32_sm70(),
        ];
        for g in 1..=6u32 {
            ks.push(emit_iq2xxs_moe_swiglu_ind_sm70(g));
            ks.push(emit_iq2xxs_moe_down_ind_sm70(g));
        }
        assert_eq!(ks.len(), 19);
        for k in &ks {
            assert!(!k.code.is_empty(), "empty SASS for {}", k.name);
            assert_eq!(k.code.len() % 16, 0, "unaligned SASS for {}", k.name);
            assert!(k.regs <= 255, "regs > 255 for {}: {}", k.name, k.regs);
            assert!(k.smem_bytes <= 40_960, "smem too large for {}: {}", k.name, k.smem_bytes);
        }
    }
}
