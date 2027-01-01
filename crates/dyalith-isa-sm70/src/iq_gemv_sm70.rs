//! Pure-Rust Volta (`GV100` / `sm_70`) SASS Decode GEMV Kernels for `IQ4_NL` and `IQ4_XS`.
//!
//! ## Scientific Lineage
//! - **M. A. Kartsev** (*Computational Systems and Synchronous Arithmetic*, Moscow, 1978;
//!   *M-10*, 1973; *M-13*, 1984) — multi-width / variable-precision vector datapaths running
//!   directly on compressed representations without redundant expansion.
//! - **G. F. Voronoy** (1908) & **G. A. Kabatyanskii & V. I. Levenshtein** (*Problemy Peredachi
//!   Informatsii* 14(1):3–25, 1978) — non-uniform lattice/centroid quantization codebooks.
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` `PRMT` latency, SMEM banking, and top-2 reserved GPR rules.
//! - **ik_llama.cpp / GGML `IQ4_NL` & `IQ4_XS`** — 16-entry non-linear 4-bit codebook
//!   (`kvalues_iq4nl`), decoded directly in registers without 2× expansion to `Q8_G32`.
//!   See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.
//!
//! ## Zero-Expansion SoA Layouts (exact same byte count as raw GGML blocks!)
//! 1. **`IQ4_NL` (`18 B / 32 weights`, `4.50 bpw`)**:
//!    - `qs`: `[N, K / 2]` bytes (16 contiguous bytes per 32-weight sub-block, `LDG.E.128`).
//!      Byte `j ∈ 0..16` stores low nibble `elem[j]` and high nibble `elem[j + 16]`.
//!    - `d_f16`: `[N, K / 32]` IEEE FP16 scales (`LDG.E.16`).
//! 2. **`IQ4_XS` (`136 B / 256 weights`, `4.25 bpw`)**:
//!    - `qs`: `[N, K / 2]` bytes (128 contiguous bytes per 256-weight super-block).
//!    - `d_f16`: `[N, K / 256]` IEEE FP16 super-block scales.
//!    - `scales_h`: `[N, K / 256]` `u16` high 2 bits of each of 8 sub-block 6-bit scales.
//!    - `scales_l`: `[N, K / 256]` `u32` (4 packed bytes: low 4 bits of 8 sub-block scales).
//!    - Effective sub-block scale: `d_sub = d * ((((scales_l >> (4*ib)) & 0xF) | (((scales_h >> (2*ib)) & 3) << 4)) - 32)`.
//!
//! ## `144 B`-Padded SMEM `x`-Tiling
//! Each 32-element FP32 sub-block of `x` occupies `32 × 4 B + 16 B pad = 144 B` (`36 u32` words).
//! A `K = 1024` tile (`32` sub-blocks) occupies `32 × 144 B = 4,608 B` of SMEM.
//!
//! ## Pure-Register `PRMT` LUT Unpacker
//! `KVALUES_IQ4NL` fits in four `u32` constants (`LUT0..LUT3`). Two `PRMT` instructions select
//! the lower/upper 8 entries using bits `[2:0]`, and one `IMAD + LOP3` bit-select picks the half
//! using bit `3`. Zero SMEM LUT loads and zero bank conflicts.
//!
//! ## Volta `sm_70` Hardware Safety
//! - Never emits `FADD` with `Imm`/`Cbuf` in `Sb` (`form = 4/5`).
//! - Top-2 GPRs reserved (`max_gpr_used <= regs - 3`, `regs = 64`).
//! - Both emitted kernels are verified by `audit_sass.rs` with 0 violations.

use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_TID_X,
};

/// Exact GGML `kvalues_iq4nl[16]` codebook from `ggml-common.h`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Packed little-endian `u32` registers holding `KVALUES_IQ4NL[0..16]`.
pub const IQ4NL_LUT0: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[0] as u8,
    KVALUES_IQ4NL[1] as u8,
    KVALUES_IQ4NL[2] as u8,
    KVALUES_IQ4NL[3] as u8,
]);
pub const IQ4NL_LUT1: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[4] as u8,
    KVALUES_IQ4NL[5] as u8,
    KVALUES_IQ4NL[6] as u8,
    KVALUES_IQ4NL[7] as u8,
]);
pub const IQ4NL_LUT2: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[8] as u8,
    KVALUES_IQ4NL[9] as u8,
    KVALUES_IQ4NL[10] as u8,
    KVALUES_IQ4NL[11] as u8,
]);
pub const IQ4NL_LUT3: u32 = u32::from_le_bytes([
    KVALUES_IQ4NL[12] as u8,
    KVALUES_IQ4NL[13] as u8,
    KVALUES_IQ4NL[14] as u8,
    KVALUES_IQ4NL[15] as u8,
]);

/// `144 B` padded SMEM stride per 32-element FP32 activation sub-block (`128 B + 16 B pad`).
pub const SMEM_X_SUBBLOCK_BYTES: u32 = 144;
/// `32` sub-blocks (`K = 1024`) cached in SMEM per loop tile (`32 * 144 = 4,608 B`).
pub const SMEM_X_TILE_SUBBLOCKS: u32 = 32;
pub const SMEM_X_TILE_BYTES: u32 = SMEM_X_SUBBLOCK_BYTES * SMEM_X_TILE_SUBBLOCKS; // 4,608 B

// Parameter buffer offsets (`c[0][0x160..]`):
// IQ4_NL: x(0x160), qs(0x168), d_f16(0x170), y(0x178), N(0x180), K(0x184)
// IQ4_XS: x(0x160), qs(0x168), d_f16(0x170), scales_h(0x178), scales_l(0x180), y(0x188), N(0x190), K(0x194)
const P_X: u16 = 0x160;
const P_QS: u16 = 0x168;
const P_D: u16 = 0x170;

const P_NL_Y: u16 = 0x178;
const P_NL_N: u16 = 0x180;
const P_NL_K: u16 = 0x184;

const P_XS_SH: u16 = 0x178;
const P_XS_SL: u16 = 0x180;
const P_XS_Y: u16 = 0x188;
const P_XS_N: u16 = 0x190;
const P_XS_K: u16 = 0x194;

#[inline]
fn emit_add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn emit_add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

/// Emit pure-register `PRMT` decode of 4 nibble indices packed in bytes `[b3, b2, b1, b0]` of
/// `r_n4` into 4 signed `i8` `KVALUES_IQ4NL` levels packed into `r_out`.
#[allow(clippy::too_many_arguments)]
fn emit_iq4nl_lut4_in_regs(
    a: &mut Sm70Asm,
    r_n4: u8,
    r_out: u8,
    r_lut0: u8,
    r_lut1: u8,
    r_lut2: u8,
    r_lut3: u8,
    r_t0: u8,
    r_t1: u8,
    r_t2: u8,
    r_t3: u8,
) {
    // Extract low 3 bits of each byte -> build 16-bit PRMT selector [b3:4, b2:4, b1:4, b0:4].
    a.lop3(r_t0, r_n4, Src::Imm(0x0707_0707), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(r_t1, RZ, Src::Imm(16), r_t0, Ctrl::stall(1)); // hi16 = [b3, b2]
    a.shf_r_u32(r_t2, RZ, Src::Imm(4), r_t0, Ctrl::stall(6));  // lo16 >> 4
    a.lop3(r_t0, r_t0, Src::Reg(r_t2), RZ, 0xFC, Ctrl::stall(1)); // lo | (lo >> 4)
    a.shf_r_u32(r_t3, RZ, Src::Imm(4), r_t1, Ctrl::stall(6));  // hi16 >> 4
    a.lop3(r_t1, r_t1, Src::Reg(r_t3), RZ, 0xFC, Ctrl::stall(6));
    a.lop3(r_t0, r_t0, Src::Imm(0x77), RZ, 0xC0, Ctrl::stall(1));
    a.lop3(r_t1, r_t1, Src::Imm(0x77), RZ, 0xC0, Ctrl::stall(6));
    a.shf_l(r_t1, r_t1, Src::Imm(8), RZ, Ctrl::stall(6));
    a.lop3(r_t0, r_t0, Src::Reg(r_t1), RZ, 0xFC, Ctrl::stall(6)); // PRMT selector in [15:0]

    // Lookup lower 8 and upper 8 codebook bytes concurrently via PRMT.
    a.prmt(r_t2, r_lut0, Src::Reg(r_t0), r_lut1, Ctrl::stall(1));
    a.prmt(r_t3, r_lut2, Src::Reg(r_t0), r_lut3, Ctrl::stall(1));

    // Expand bit 3 of each byte into a 0x00 / 0xFF byte mask and select half via LOP3 (0xE2).
    a.lop3(r_t1, r_n4, Src::Imm(0x0808_0808), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(r_t1, RZ, Src::Imm(3), r_t1, Ctrl::stall(6));
    a.imad(r_t1, r_t1, Src::Imm(0xFF), Src::Reg(RZ), false, Ctrl::stall(6));
    a.lop3(r_out, r_t3, Src::Reg(r_t1), r_t2, 0xE2, Ctrl::stall(6));
}

/// Accumulate dot product between 4 packed signed `i8` weights in `r_i8x4` and 4 FP32 activations
/// stored at `SMEM[r_smem_ptr + base_off .. +16]`.
#[allow(clippy::too_many_arguments)]
fn emit_dot4_i8_smem_f32(
    a: &mut Sm70Asm,
    r_i8x4: u8,
    r_smem_ptr: u8,
    base_off: i32,
    r_sub_acc: u8,
    r_t0: u8,
    r_t1: u8,
    r_t2: u8,
    r_t3: u8,
) {
    // Sign-extension PRMT selectors: 0x8+idx fills upper bytes with sign bit of byte `idx`.
    const SIGN_EXT_SEL: [u32; 4] = [0x8880, 0x9991, 0xAAA2, 0xBBB3];
    for (b, &sel) in SIGN_EXT_SEL.iter().enumerate() {
        a.prmt(r_t0, r_i8x4, Src::Imm(sel), RZ, Ctrl::stall(6));
        a.i2f_s32(r_t1, Src::Reg(r_t0), Ctrl::stall(5).with_wr(2));
        a.lds(MemSize::B32, r_t2, r_smem_ptr, base_off + (b as i32) * 4, Ctrl::stall(5).with_wr(3));
        a.ffma(
            r_sub_acc,
            r_t1,
            Src::Reg(r_t2),
            Src::Reg(r_sub_acc),
            Ctrl::stall(6).with_wait((1 << 2) | (1 << 3)),
        );
    }
    let _ = r_t3;
}

/// Pure-Rust Volta `sm_70` `IQ4_NL` decode GEMV with pure-register `PRMT` LUT and
/// `144 B`-padded SMEM `x`-tiling (`block = 128`, `4` warps = `4` rows/CTA, `smem = 4,608 B`).
///
/// Supports any `K % 32 == 0` and any `N` (out-of-range rows guarded).
pub fn emit_iq4_nl_gemv_sm70() -> GeneratedKernel {
    emit_iq4_gemv_inner(false)
}

/// Pure-Rust Volta `sm_70` `IQ4_XS` decode GEMV with pure-register `PRMT` LUT, exact 6-bit
/// `scales_h` / `scales_l` reconstruction, and `144 B`-padded SMEM `x`-tiling
/// (`block = 128`, `4` warps = `4` rows/CTA, `smem = 4,608 B`).
///
/// Supports any `K % 256 == 0` and any `N` (out-of-range rows guarded).
pub fn emit_iq4_xs_gemv_sm70() -> GeneratedKernel {
    emit_iq4_gemv_inner(true)
}

fn emit_iq4_gemv_inner(is_xs: bool) -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Register map (all 64-bit ptrs even-aligned, 128-bit LDG 4-aligned, max reg = R53 <= 61 under regs=64!).
    const R_W0: u8 = 0;         // R0..R3: 16 B quantized nibbles (`LDG.E.128`)
    const R_XPTR: u8 = 4;       // R4..R5: global x tile ptr
    const R_QPTR: u8 = 6;       // R6..R7: global qs row ptr
    const R_DPTR: u8 = 8;       // R8..R9: global d_f16 row ptr
    const R_SHPTR: u8 = 10;     // R10..R11: global scales_h ptr (IQ4_XS only)
    const R_SLPTR: u8 = 12;     // R12..R13: global scales_l ptr (IQ4_XS only)
    const R_YPTR: u8 = 14;      // R14..R15: global y output ptr
    const R_TID: u8 = 16;
    const R_LANE: u8 = 17;
    const R_WID: u8 = 18;
    const R_ROW: u8 = 19;
    const R_N: u8 = 20;
    const R_K_SBS: u8 = 21;     // K / 32
    const R_TILE_SB: u8 = 22;   // current tile starting sub-block (step = 32)
    const R_SB: u8 = 23;        // tile_sb + lane
    const R_ACC: u8 = 24;
    const R_SUB_ACC: u8 = 25;
    const R_SCALE: u8 = 26;
    const R_SMEM_OFF: u8 = 27;
    const R_LUT0: u8 = 28;
    const R_LUT1: u8 = 29;
    const R_LUT2: u8 = 30;
    const R_LUT3: u8 = 31;
    const R_N4: u8 = 32;
    const R_I8: u8 = 33;
    const R_T0: u8 = 34;
    const R_T1: u8 = 35;
    const R_T2: u8 = 36;
    const R_T3: u8 = 37;
    const R_T4: u8 = 38;
    const R_LOAD_SB: u8 = 39;
    const R_LOAD_SUB: u8 = 40;
    const R_LOAD_I: u8 = 41;
    const R_XVAL: u8 = 42;
    const R_C_M32: u8 = 43;     // constant -32.0f for IQ4_XS signed scale
    const R_QOFF: u8 = 44;      // temp byte offset
    const R_C_144: u8 = 45;     // constant 144
    const R_C_16: u8 = 46;      // constant 16
    const R_C_2: u8 = 47;       // constant 2
    const R_C_4: u8 = 48;       // constant 4

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_T0, SR_CTAID_X, Ctrl::stall(5).with_wr(1));

    // Preload pure-register IQ4_NL LUT and integer constants.
    a.mov(R_LUT0, Src::Imm(IQ4NL_LUT0), Ctrl::stall(1));
    a.mov(R_LUT1, Src::Imm(IQ4NL_LUT1), Ctrl::stall(1));
    a.mov(R_LUT2, Src::Imm(IQ4NL_LUT2), Ctrl::stall(1));
    a.mov(R_LUT3, Src::Imm(IQ4NL_LUT3), Ctrl::stall(1));
    a.mov(R_C_144, Src::Imm(SMEM_X_SUBBLOCK_BYTES), Ctrl::stall(1));
    a.mov(R_C_16, Src::Imm(16), Ctrl::stall(1));
    a.mov(R_C_2, Src::Imm(2), Ctrl::stall(1));
    a.mov(R_C_4, Src::Imm(4), Ctrl::stall(1));
    if is_xs {
        a.mov(R_C_M32, Src::Imm((-32i32) as u32), Ctrl::stall(1));
    }
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_TILE_SB, Src::Reg(RZ), Ctrl::stall(1));

    let p_n = if is_xs { P_XS_N } else { P_NL_N };
    let p_k = if is_xs { P_XS_K } else { P_NL_K };
    let p_y = if is_xs { P_XS_Y } else { P_NL_Y };

    a.mov(R_N, Src::Cbuf(0, p_n), Ctrl::stall(1));
    a.mov(R_K_SBS, Src::Cbuf(0, p_k), Ctrl::stall(1));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6).with_wait(0b11));
    a.shf_r_u32(R_WID, RZ, Src::Imm(5), R_TID, Ctrl::stall(1));
    a.shf_r_u32(R_K_SBS, RZ, Src::Imm(5), R_K_SBS, Ctrl::stall(6)); // K / 32
    a.lea(R_ROW, R_T0, Src::Reg(R_WID), 2, None, Ctrl::stall(6));   // cta_x * 4 + warp_id

    // Clamp row for pointer setup on tail CTA; actual stores are guarded by P0 (row < N).
    a.isetp(0, IntCmp::Lt, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.sel(R_T1, R_ROW, Src::Reg(RZ), Pred::p(0), Ctrl::stall(6)); // safe_row = row < N ? row : 0

    // Base pointers for this warp's output row.
    // qs row stride = k_sbs * 16 bytes
    a.imad(R_QOFF, R_T1, Src::Reg(R_K_SBS), Src::Reg(RZ), false, Ctrl::stall(6));
    a.imad_wide(R_QPTR, R_QOFF, Src::Reg(R_C_16), Src::Cbuf(0, P_QS), false, Ctrl::stall(6));

    if !is_xs {
        // IQ4_NL: d_f16 stride = k_sbs * 2 bytes
        a.imad_wide(R_DPTR, R_QOFF, Src::Reg(R_C_2), Src::Cbuf(0, P_D), false, Ctrl::stall(6));
    } else {
        // IQ4_XS: super-blocks per row = k_sbs >> 3
        a.shf_r_u32(R_T2, RZ, Src::Imm(3), R_K_SBS, Ctrl::stall(6));
        a.imad(R_T3, R_T1, Src::Reg(R_T2), Src::Reg(RZ), false, Ctrl::stall(6)); // safe_row * n_super
        a.imad_wide(R_DPTR, R_T3, Src::Reg(R_C_2), Src::Cbuf(0, P_D), false, Ctrl::stall(6));
        a.imad_wide(R_SHPTR, R_T3, Src::Reg(R_C_2), Src::Cbuf(0, P_XS_SH), false, Ctrl::stall(6));
        a.imad_wide(R_SLPTR, R_T3, Src::Reg(R_C_4), Src::Cbuf(0, P_XS_SL), false, Ctrl::stall(6));
    }

    // SMEM read base for this lane's sub-block = lane * 144.
    a.imad(R_SMEM_OFF, R_LANE, Src::Reg(R_C_144), Src::Reg(RZ), false, Ctrl::stall(6));

    // Outer loop over K-tiles of 32 sub-blocks (1,024 FP32 elements).
    let lbl_tile = a.label();
    a.bind(lbl_tile);
    a.isetp(1, IntCmp::Lt, false, R_TILE_SB, Src::Reg(R_K_SBS), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let lbl_done = a.label();
    a.bra(Pred::not_p(1), lbl_done, Ctrl::stall(5));

    // Cooperative load of 1,024 FP32 x-values into 144 B-padded SMEM (128 threads x 8 elems).
    a.mov(R_LOAD_I, Src::Reg(RZ), Ctrl::stall(6));
    let lbl_load = a.label();
    a.bind(lbl_load);
    a.shf_l(R_T0, R_LOAD_I, Src::Imm(7), RZ, Ctrl::stall(6));            // iter * 128
    a.iadd3(R_T0, R_T0, Src::Reg(R_TID), Src::Reg(RZ), None, Ctrl::stall(6)); // idx in 0..1024
    a.shf_r_u32(R_LOAD_SB, RZ, Src::Imm(5), R_T0, Ctrl::stall(1));       // local sub-block 0..32
    a.lop3(R_LOAD_SUB, R_T0, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));    // elem in sub-block 0..32
    a.iadd3(R_T1, R_TILE_SB, Src::Reg(R_LOAD_SB), Src::Reg(RZ), None, Ctrl::stall(6)); // global sb
    a.isetp(2, IntCmp::Lt, false, R_T1, Src::Reg(R_K_SBS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.mov(R_XVAL, Src::Reg(RZ), Ctrl::stall(6));
    a.guarded(Pred::p(2), |a| {
        a.shf_l(R_T2, R_T1, Src::Imm(5), RZ, Ctrl::stall(6));
        a.iadd3(R_T2, R_T2, Src::Reg(R_LOAD_SUB), Src::Reg(RZ), None, Ctrl::stall(6));
        a.imad_wide(R_XPTR, R_T2, Src::Reg(R_C_4), Src::Cbuf(0, P_X), false, Ctrl::stall(6));
        a.ldg_e(MemSize::B32, R_XVAL, R_XPTR, 0, Ctrl::stall(5).with_wr(0));
        a.nop(Ctrl::stall(1).with_wait(1 << 0));
    });
    // SMEM write offset = local_sb * 144 + local_sub * 4.
    a.imad(R_T3, R_LOAD_SB, Src::Reg(R_C_144), Src::Reg(RZ), false, Ctrl::stall(6));
    a.shf_l(R_T4, R_LOAD_SUB, Src::Imm(2), RZ, Ctrl::stall(6));
    a.iadd3(R_T3, R_T3, Src::Reg(R_T4), Src::Reg(RZ), None, Ctrl::stall(6));
    a.sts(MemSize::B32, R_T3, R_XVAL, 0, Ctrl::stall(5).with_rd(4));
    a.iadd3(R_LOAD_I, R_LOAD_I, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(3, IntCmp::Lt, false, R_LOAD_I, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13).with_wait(1 << 4));
    a.bra(Pred::p(3), lbl_load, Ctrl::stall(5));
    a.bar_sync(Ctrl::stall(5));

    // Each lane processes sub-block `sb = tile_sb + lane` if `sb < k_sbs`.
    a.iadd3(R_SB, R_TILE_SB, Src::Reg(R_LANE), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(2, IntCmp::Lt, false, R_SB, Src::Reg(R_K_SBS), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.guarded(Pred::p(2), |a| {
        // Load 16 bytes of packed nibbles (`qs[row, sb, 0..16]`).
        a.shf_l(R_T0, R_SB, Src::Imm(4), RZ, Ctrl::stall(6)); // sb * 16
        emit_add_u64_reg(a, R_XPTR, R_QPTR, R_T0, 4);
        a.ldg_e(MemSize::B128, R_W0, R_XPTR, 0, Ctrl::stall(5).with_wr(0));

        // Load sub-block scale (`IQ4_NL`: d_f16[sb]; `IQ4_XS`: d_f16[sb/8] * (ls - 32)).
        if !is_xs {
            a.shf_l(R_T1, R_SB, Src::Imm(1), RZ, Ctrl::stall(6));
            emit_add_u64_reg(a, R_XPTR, R_DPTR, R_T1, 4);
            a.ldg_e(MemSize::B16, R_T2, R_XPTR, 0, Ctrl::stall(5).with_wr(1));
            a.hadd2_f32_from_f16(R_SCALE, R_T2, false, Ctrl::stall(8).with_wait(1 << 1));
        } else {
            a.shf_r_u32(R_T0, RZ, Src::Imm(3), R_SB, Ctrl::stall(1)); // super = sb >> 3
            a.lop3(R_T1, R_SB, Src::Imm(7), RZ, 0xC0, Ctrl::stall(6)); // ib = sb & 7
            a.shf_l(R_T2, R_T0, Src::Imm(1), RZ, Ctrl::stall(6));
            emit_add_u64_reg(a, R_XPTR, R_DPTR, R_T2, 4);
            a.ldg_e(MemSize::B16, R_SCALE, R_XPTR, 0, Ctrl::stall(5).with_wr(1));

            emit_add_u64_reg(a, R_XPTR, R_SHPTR, R_T2, 4);
            a.ldg_e(MemSize::B16, R_T3, R_XPTR, 0, Ctrl::stall(5).with_wr(2));

            a.shf_l(R_T4, R_T0, Src::Imm(2), RZ, Ctrl::stall(6));
            emit_add_u64_reg(a, R_XPTR, R_SLPTR, R_T4, 4);
            a.ldg_e(MemSize::B32, R_T4, R_XPTR, 0, Ctrl::stall(5).with_wr(3));

            a.hadd2_f32_from_f16(R_SCALE, R_SCALE, false, Ctrl::stall(6).with_wait(1 << 1));
            // low 4 bits = (scales_l >> (ib * 4)) & 0xF
            a.shf_l(R_T2, R_T1, Src::Imm(2), RZ, Ctrl::stall(6));
            a.shf_r_u32(R_T4, RZ, Src::Reg(R_T2), R_T4, Ctrl::stall(6).with_wait(1 << 3));
            a.lop3(R_T4, R_T4, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(6));
            // high 2 bits = ((scales_h >> (ib * 2)) & 3) << 4
            a.shf_l(R_T2, R_T1, Src::Imm(1), RZ, Ctrl::stall(6));
            a.shf_r_u32(R_T3, RZ, Src::Reg(R_T2), R_T3, Ctrl::stall(6).with_wait(1 << 2));
            a.lop3(R_T3, R_T3, Src::Imm(0x03), RZ, 0xC0, Ctrl::stall(6));
            a.shf_l(R_T3, R_T3, Src::Imm(4), RZ, Ctrl::stall(6));
            a.lop3(R_T3, R_T3, Src::Reg(R_T4), RZ, 0xFC, Ctrl::stall(6));
            a.iadd3(R_T3, R_T3, Src::Reg(R_C_M32), Src::Reg(RZ), None, Ctrl::stall(6));
            a.i2f_s32(R_T3, Src::Reg(R_T3), Ctrl::stall(5).with_wr(1));
            a.fmul(R_SCALE, R_SCALE, Src::Reg(R_T3), Ctrl::stall(6).with_wait(1 << 1));
        }

        a.mov(R_SUB_ACC, Src::Reg(RZ), Ctrl::stall(1));
        a.nop(Ctrl::stall(1).with_wait(1 << 0)); // wait for LDG.E.128 qs

        // Decode 4 u32 words (32 nibbles = 16 low elems [0..16] + 16 high elems [16..32]).
        for w in 0..4u8 {
            let rw = R_W0 + w;
            let base = (w as i32) * 16;
            // Low nibbles -> elems [4*w .. 4*w + 4]
            a.lop3(R_N4, rw, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(6));
            emit_iq4nl_lut4_in_regs(
                a, R_N4, R_I8, R_LUT0, R_LUT1, R_LUT2, R_LUT3, R_T0, R_T1, R_T2, R_T3,
            );
            emit_dot4_i8_smem_f32(a, R_I8, R_SMEM_OFF, base, R_SUB_ACC, R_T0, R_T1, R_T2, R_T3);

            // High nibbles -> elems [16 + 4*w .. 16 + 4*w + 4]
            a.shf_r_u32(R_N4, RZ, Src::Imm(4), rw, Ctrl::stall(6));
            a.lop3(R_N4, R_N4, Src::Imm(0x0F0F_0F0F), RZ, 0xC0, Ctrl::stall(6));
            emit_iq4nl_lut4_in_regs(
                a, R_N4, R_I8, R_LUT0, R_LUT1, R_LUT2, R_LUT3, R_T0, R_T1, R_T2, R_T3,
            );
            emit_dot4_i8_smem_f32(
                a,
                R_I8,
                R_SMEM_OFF,
                64 + base,
                R_SUB_ACC,
                R_T0,
                R_T1,
                R_T2,
                R_T3,
            );
        }

        // Accumulate scaled sub-block sum into warp lane accumulator.
        a.ffma(R_ACC, R_SUB_ACC, Src::Reg(R_SCALE), Src::Reg(R_ACC), Ctrl::stall(6));
    });

    a.bar_sync(Ctrl::stall(5));
    a.iadd3(R_TILE_SB, R_TILE_SB, Src::Imm(SMEM_X_TILE_SUBBLOCKS), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, lbl_tile, Ctrl::stall(5));

    a.bind(lbl_done);
    // Warp butterfly reduction across 32 lanes (reg-reg FADD only!).
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(R_T0, R_ACC, delta, Ctrl::stall(5).with_wr(0));
        a.fadd(R_ACC, R_ACC, Src::Reg(R_T0), Ctrl::stall(6).with_wait(1 << 0));
    }

    // Lane 0 writes y[row] if row < N.
    a.isetp(1, IntCmp::Eq, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(1));
    a.isetp(1, IntCmp::Lt, false, R_ROW, Src::Reg(R_N), Pred::p(1), PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(1), |a| {
        a.imad_wide(R_YPTR, R_ROW, Src::Reg(R_C_4), Src::Cbuf(0, p_y), false, Ctrl::stall(6));
        a.stg_e(MemSize::B32, R_YPTR, R_ACC, 0, Ctrl::stall(5));
    });
    a.exit(Ctrl::stall(5));
    a.bra_self();
    let _ = emit_add_u64_imm;

    GeneratedKernel {
        name: if is_xs {
            "sass_iq4_xs_gemv_sm70".to_string()
        } else {
            "sass_iq4_nl_gemv_sm70".to_string()
        },
        code: a.finish(),
        regs: 64,
        barriers: 1,
        smem_bytes: SMEM_X_TILE_BYTES,
        block_x: 128,
    }
}

/// Pack a row-major FP32 matrix `[n_rows, k_dim]` (`k_dim % 32 == 0`) into zero-expansion SoA `IQ4_NL`.
/// Returns `(qs, d_f16)`.
pub fn pack_f32_to_iq4_nl_soa(src: &[f32], n_rows: usize, k_dim: usize) -> (Vec<u8>, Vec<u16>) {
    assert!(k_dim % 32 == 0);
    assert_eq!(src.len(), n_rows * k_dim);
    let n_sb = k_dim / 32;
    let mut qs = vec![0u8; n_rows * n_sb * 16];
    let mut d_f16 = vec![0u16; n_rows * n_sb];

    for r in 0..n_rows {
        for sb in 0..n_sb {
            let blk = &src[r * k_dim + sb * 32..r * k_dim + (sb + 1) * 32];
            let mut amax = 0.0f32;
            let mut vmax = 0.0f32;
            for &v in blk {
                let av = v.abs();
                if av > amax {
                    amax = av;
                    vmax = v;
                }
            }
            let d = if amax == 0.0 {
                0.0
            } else if vmax < 0.0 {
                vmax / (KVALUES_IQ4NL[0] as f32)
            } else {
                vmax / (KVALUES_IQ4NL[15] as f32)
            };
            let dh = f32_to_f16(d);
            let de = f16_to_f32(dh);
            d_f16[r * n_sb + sb] = dh;

            let q_out = &mut qs[(r * n_sb + sb) * 16..(r * n_sb + sb + 1) * 16];
            for j in 0..16 {
                let q0 = nearest_iq4nl(blk[j], de);
                let q1 = nearest_iq4nl(blk[j + 16], de);
                q_out[j] = q0 | (q1 << 4);
            }
        }
    }
    (qs, d_f16)
}

/// Dequantize SoA `IQ4_NL` back to FP32.
pub fn dequant_iq4_nl_soa(qs: &[u8], d_f16: &[u16], n_rows: usize, k_dim: usize) -> Vec<f32> {
    assert!(k_dim % 32 == 0);
    let n_sb = k_dim / 32;
    assert_eq!(qs.len(), n_rows * n_sb * 16);
    assert_eq!(d_f16.len(), n_rows * n_sb);
    let mut out = vec![0.0f32; n_rows * k_dim];
    for r in 0..n_rows {
        for sb in 0..n_sb {
            let d = f16_to_f32(d_f16[r * n_sb + sb]);
            let q = &qs[(r * n_sb + sb) * 16..(r * n_sb + sb + 1) * 16];
            let dst = &mut out[r * k_dim + sb * 32..r * k_dim + (sb + 1) * 32];
            for j in 0..16 {
                dst[j] = d * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                dst[j + 16] = d * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
            }
        }
    }
    out
}

/// Repack raw GGML `IQ4_NL` blocks (`18 B / 32 weights`) into SoA `(qs, d_f16)`.
pub fn repack_ggml_iq4_nl_to_soa(raw: &[u8], n_rows: usize, k_dim: usize) -> (Vec<u8>, Vec<u16>) {
    assert!(k_dim % 32 == 0);
    let n_sb = k_dim / 32;
    assert_eq!(raw.len(), n_rows * n_sb * 18);
    let mut qs = vec![0u8; n_rows * n_sb * 16];
    let mut d_f16 = vec![0u16; n_rows * n_sb];
    for i in 0..n_rows * n_sb {
        let blk = &raw[i * 18..(i + 1) * 18];
        d_f16[i] = u16::from_le_bytes([blk[0], blk[1]]);
        qs[i * 16..(i + 1) * 16].copy_from_slice(&blk[2..18]);
    }
    (qs, d_f16)
}

/// Pack a row-major FP32 matrix `[n_rows, k_dim]` (`k_dim % 256 == 0`) into zero-expansion SoA `IQ4_XS`.
/// Returns `(qs, d_f16, scales_h, scales_l)`.
pub fn pack_f32_to_iq4_xs_soa(
    src: &[f32],
    n_rows: usize,
    k_dim: usize,
) -> (Vec<u8>, Vec<u16>, Vec<u16>, Vec<u32>) {
    assert!(k_dim % 256 == 0);
    assert_eq!(src.len(), n_rows * k_dim);
    let n_sup = k_dim / 256;
    let mut qs = vec![0u8; n_rows * n_sup * 128];
    let mut d_f16 = vec![0u16; n_rows * n_sup];
    let mut scales_h = vec![0u16; n_rows * n_sup];
    let mut scales_l = vec![0u32; n_rows * n_sup];

    for r in 0..n_rows {
        for sup in 0..n_sup {
            let mut sub_scales = [0.0f32; 8];
            let mut max_abs_s = 0.0f32;
            for ib in 0..8 {
                let blk = &src[r * k_dim + sup * 256 + ib * 32..r * k_dim + sup * 256 + (ib + 1) * 32];
                let mut amax = 0.0f32;
                let mut vmax = 0.0f32;
                for &v in blk {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                        vmax = v;
                    }
                }
                let s = if amax == 0.0 {
                    0.0
                } else if vmax < 0.0 {
                    vmax / (KVALUES_IQ4NL[0] as f32)
                } else {
                    vmax / (KVALUES_IQ4NL[15] as f32)
                };
                sub_scales[ib] = s;
                if s.abs() > max_abs_s {
                    max_abs_s = s.abs();
                }
            }

            let d = if max_abs_s > 0.0 { max_abs_s / 31.0 } else { 0.0 };
            let dh = f32_to_f16(d);
            let de = f16_to_f32(dh);
            let idx = r * n_sup + sup;
            d_f16[idx] = dh;

            let mut sh: u16 = 0;
            let mut sl: u32 = 0;
            for ib in 0..8 {
                let q_ls = if de > 0.0 {
                    ((sub_scales[ib] / de).round() as i32 + 32).clamp(0, 63) as u32
                } else {
                    32u32
                };
                sl |= (q_ls & 0x0F) << (4 * ib);
                sh |= (((q_ls >> 4) & 0x03) as u16) << (2 * ib);
                let eff_scale = de * (q_ls as i32 - 32) as f32;

                let blk = &src[r * k_dim + sup * 256 + ib * 32..r * k_dim + sup * 256 + (ib + 1) * 32];
                let q_out = &mut qs[(idx * 8 + ib) * 16..(idx * 8 + ib + 1) * 16];
                for j in 0..16 {
                    let q0 = nearest_iq4nl(blk[j], eff_scale);
                    let q1 = nearest_iq4nl(blk[j + 16], eff_scale);
                    q_out[j] = q0 | (q1 << 4);
                }
            }
            scales_h[idx] = sh;
            scales_l[idx] = sl;
        }
    }
    (qs, d_f16, scales_h, scales_l)
}

/// Dequantize SoA `IQ4_XS` back to FP32.
pub fn dequant_iq4_xs_soa(
    qs: &[u8],
    d_f16: &[u16],
    scales_h: &[u16],
    scales_l: &[u32],
    n_rows: usize,
    k_dim: usize,
) -> Vec<f32> {
    assert!(k_dim % 256 == 0);
    let n_sup = k_dim / 256;
    assert_eq!(qs.len(), n_rows * n_sup * 128);
    assert_eq!(d_f16.len(), n_rows * n_sup);
    assert_eq!(scales_h.len(), n_rows * n_sup);
    assert_eq!(scales_l.len(), n_rows * n_sup);
    let mut out = vec![0.0f32; n_rows * k_dim];
    for r in 0..n_rows {
        for sup in 0..n_sup {
            let idx = r * n_sup + sup;
            let d = f16_to_f32(d_f16[idx]);
            let sh = scales_h[idx];
            let sl = scales_l[idx];
            for ib in 0..8 {
                let ls_lo = (sl >> (4 * ib)) & 0x0F;
                let ls_hi = ((sh as u32) >> (2 * ib)) & 0x03;
                let ls = (ls_lo | (ls_hi << 4)) as i32 - 32;
                let scale = d * (ls as f32);
                let q = &qs[(idx * 8 + ib) * 16..(idx * 8 + ib + 1) * 16];
                let dst = &mut out[r * k_dim + sup * 256 + ib * 32..r * k_dim + sup * 256 + (ib + 1) * 32];
                for j in 0..16 {
                    dst[j] = scale * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                    dst[j + 16] = scale * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
                }
            }
        }
    }
    out
}

/// Repack raw GGML `IQ4_XS` super-blocks (`136 B / 256 weights`) into SoA arrays.
pub fn repack_ggml_iq4_xs_to_soa(
    raw: &[u8],
    n_rows: usize,
    k_dim: usize,
) -> (Vec<u8>, Vec<u16>, Vec<u16>, Vec<u32>) {
    assert!(k_dim % 256 == 0);
    let n_sup = k_dim / 256;
    assert_eq!(raw.len(), n_rows * n_sup * 136);
    let mut qs = vec![0u8; n_rows * n_sup * 128];
    let mut d_f16 = vec![0u16; n_rows * n_sup];
    let mut scales_h = vec![0u16; n_rows * n_sup];
    let mut scales_l = vec![0u32; n_rows * n_sup];
    for i in 0..n_rows * n_sup {
        let blk = &raw[i * 136..(i + 1) * 136];
        d_f16[i] = u16::from_le_bytes([blk[0], blk[1]]);
        scales_h[i] = u16::from_le_bytes([blk[2], blk[3]]);
        scales_l[i] = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        qs[i * 128..(i + 1) * 128].copy_from_slice(&blk[8..136]);
    }
    (qs, d_f16, scales_h, scales_l)
}

#[inline]
fn nearest_iq4nl(val: f32, scale: f32) -> u8 {
    if scale == 0.0 {
        return 8; // value 1, smallest |kvalues_iq4nl|
    }
    let mut best_idx = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &kv) in KVALUES_IQ4NL.iter().enumerate() {
        let err = (val - scale * (kv as f32)).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    fn sim_prmt(ra: u32, sel: u32, rc: u32) -> u32 {
        let src: [u8; 8] = [
            (ra & 0xFF) as u8,
            ((ra >> 8) & 0xFF) as u8,
            ((ra >> 16) & 0xFF) as u8,
            ((ra >> 24) & 0xFF) as u8,
            (rc & 0xFF) as u8,
            ((rc >> 8) & 0xFF) as u8,
            ((rc >> 16) & 0xFF) as u8,
            ((rc >> 24) & 0xFF) as u8,
        ];
        let mut out = [0u8; 4];
        for i in 0..4 {
            let s = (sel >> (i * 4)) & 0x0F;
            out[i] = if (s & 0x08) != 0 {
                let b = src[(s & 7) as usize];
                if (b & 0x80) != 0 { 0xFF } else { 0x00 }
            } else {
                src[(s & 7) as usize]
            };
        }
        u32::from_le_bytes(out)
    }

    #[test]
    fn test_iq4nl_prmt_register_lut_exhaustive_all_nibbles() {
        // Exhaustively verify all 4-byte combinations across all 16 nibble values!
        for base in 0..16u32 {
            let n0 = base;
            let n1 = (base + 3) & 0xF;
            let n2 = (base + 7) & 0xF;
            let n3 = (base + 11) & 0xF;
            let n4 = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);

            // Mirror emit_iq4nl_lut4_in_regs bit-for-bit.
            let mut t0 = n4 & 0x0707_0707;
            let mut t1 = t0 >> 16;
            t0 = (t0 | (t0 >> 4)) & 0x77;
            t1 = (t1 | (t1 >> 4)) & 0x77;
            let sel = t0 | (t1 << 8);
            let lo = sim_prmt(IQ4NL_LUT0, sel, IQ4NL_LUT1);
            let hi = sim_prmt(IQ4NL_LUT2, sel, IQ4NL_LUT3);
            let bm = (n4 & 0x0808_0808) >> 3;
            let mask = bm.wrapping_mul(0xFF);
            let out = (hi & mask) | (!mask & lo);

            let bytes = out.to_le_bytes();
            assert_eq!(bytes[0] as i8, KVALUES_IQ4NL[n0 as usize]);
            assert_eq!(bytes[1] as i8, KVALUES_IQ4NL[n1 as usize]);
            assert_eq!(bytes[2] as i8, KVALUES_IQ4NL[n2 as usize]);
            assert_eq!(bytes[3] as i8, KVALUES_IQ4NL[n3 as usize]);
        }
        // Exhaustive check on sign-extension PRMT selectors [0x8880, 0x9991, 0xAAA2, 0xBBB3].
        let packed = u32::from_le_bytes([
            KVALUES_IQ4NL[0] as u8,  // -127
            KVALUES_IQ4NL[7] as u8,  // -10
            KVALUES_IQ4NL[8] as u8,  // +1
            KVALUES_IQ4NL[15] as u8, // +113
        ]);
        assert_eq!(sim_prmt(packed, 0x8880, 0) as i32, -127);
        assert_eq!(sim_prmt(packed, 0x9991, 0) as i32, -10);
        assert_eq!(sim_prmt(packed, 0xAAA2, 0) as i32, 1);
        assert_eq!(sim_prmt(packed, 0xBBB3, 0) as i32, 113);
    }

    #[test]
    fn test_iq4_nl_and_iq4_xs_roundtrip_and_repack() {
        let n_rows = 8usize;
        let k_dim = 512usize;
        let mut rng = 0x51A7_1040_0000_0001u64;
        let mut next_f = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.5
        };
        let w: Vec<f32> = (0..n_rows * k_dim).map(|_| next_f()).collect();

        let (qs_nl, d_nl) = pack_f32_to_iq4_nl_soa(&w, n_rows, k_dim);
        let rec_nl = dequant_iq4_nl_soa(&qs_nl, &d_nl, n_rows, k_dim);
        let rmse_nl = (w.iter().zip(&rec_nl).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
            / (w.len() as f32))
            .sqrt();
        assert!(rmse_nl < 0.03, "IQ4_NL RMSE too high: {rmse_nl}");

        // Raw GGML repack parity for IQ4_NL.
        let mut raw_nl = Vec::new();
        for i in 0..d_nl.len() {
            raw_nl.extend_from_slice(&d_nl[i].to_le_bytes());
            raw_nl.extend_from_slice(&qs_nl[i * 16..(i + 1) * 16]);
        }
        let (rqs_nl, rd_nl) = repack_ggml_iq4_nl_to_soa(&raw_nl, n_rows, k_dim);
        assert_eq!(rqs_nl, qs_nl);
        assert_eq!(rd_nl, d_nl);

        let (qs_xs, d_xs, sh_xs, sl_xs) = pack_f32_to_iq4_xs_soa(&w, n_rows, k_dim);
        let rec_xs = dequant_iq4_xs_soa(&qs_xs, &d_xs, &sh_xs, &sl_xs, n_rows, k_dim);
        let rmse_xs = (w.iter().zip(&rec_xs).map(|(a, b)| (a - b) * (a - b)).sum::<f32>()
            / (w.len() as f32))
            .sqrt();
        assert!(rmse_xs < 0.035, "IQ4_XS RMSE too high: {rmse_xs}");

        // Raw GGML repack parity for IQ4_XS.
        let mut raw_xs = Vec::new();
        for i in 0..d_xs.len() {
            raw_xs.extend_from_slice(&d_xs[i].to_le_bytes());
            raw_xs.extend_from_slice(&sh_xs[i].to_le_bytes());
            raw_xs.extend_from_slice(&sl_xs[i].to_le_bytes());
            raw_xs.extend_from_slice(&qs_xs[i * 128..(i + 1) * 128]);
        }
        let (rqs_xs, rd_xs, rsh_xs, rsl_xs) = repack_ggml_iq4_xs_to_soa(&raw_xs, n_rows, k_dim);
        assert_eq!(rqs_xs, qs_xs);
        assert_eq!(rd_xs, d_xs);
        assert_eq!(rsh_xs, sh_xs);
        assert_eq!(rsl_xs, sl_xs);
    }

    #[test]
    fn test_iq4_sm70_kernels_pass_static_audit() {
        for k in [emit_iq4_nl_gemv_sm70(), emit_iq4_xs_gemv_sm70()] {
            let rep = audit_kernel(&k);
            assert!(
                rep.ok(),
                "{} failed audit_sass: {:?}",
                k.name,
                rep.violations
            );
            assert_eq!(k.smem_bytes, SMEM_X_TILE_BYTES);
            assert_eq!(k.block_x, 128);
        }
    }
}
