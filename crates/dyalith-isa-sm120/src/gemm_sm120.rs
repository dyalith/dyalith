//! Pure-Rust Blackwell (`sm_120a`, GB20x) Tensor Core GEMM & diagnostic kernels.
//!
//! Includes:
//! - `emit_smoke_write_tid_sm120`: bare-metal `QmdV05_00` + `cbuf0[0x380]` + `STG.E` sanity kernel
//! - `emit_imma_16x8x32_s8_sm120`: single-tile `IMMA.16832.S8.S8` (`0 ULP` exact)
//! - `emit_imma_gemm_128x128x64_s8_sm120`: high-throughput double-buffered `128x128x64`
//!   `IMMA.16832.S8.S8` Tensor Core GEMM (`0 ULP` exact, 128 regs = 2 CTAs/SM, 0 bank conflicts)
//! - `emit_hmma_gemm_128x128x32_f16_sm120`: high-throughput double-buffered `128x128x32`
//!   `HMMA.16816.F32` (FP16) & `HMMA.16816.F32.BF16` (BF16) Tensor Core GEMM
//! - `emit_omma_16x8x64_mxfp4_sm120`: single-tile native Blackwell `OMMA.SF.16864.F32.E2M1.E2M1.E8`
//! - `emit_omma_gemm_128x128x128_mxfp4_sm120`: high-throughput double-buffered `128x128x128`
//!   native block-scaled MXFP4 Tensor Core GEMM (`OMMA.SF.16864.F32.E2M1.E2M1.E8`)

use crate::sass_sm120::{
    CmpOp, Ctrl, GeneratedKernelSm120, MemWidth, Pred, SReg, Sm120Asm, RZ, SM120_CBUF0_PARAM_BASE,
};

/// Bare-metal Blackwell smoke kernel: writes `out[gid] = gid * 100 + blockIdx.x` for `gid < n`.
///
/// Params at `c[0x0][0x380]`:
/// - `+0x00`: `p_out: u64`
/// - `+0x08`: `n: u32`
pub fn emit_smoke_write_tid_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // R2:3 = p_out, R4 = n
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(2));
    a.s2r(5, SReg::TidX, Ctrl::stall(1).wr(3));
    a.s2r(6, SReg::CtaIdX, Ctrl::stall(2).wr(4));

    // R7 = blockIdx.x * 256 + tid.x
    a.imad_imm(7, 6, 256, 5, Ctrl::alu_stall().wait_bar(3).wait_bar(4));
    // P0 = (gid >= n)
    a.isetp(CmpOp::Ge, false, 0, 7, 4, Ctrl::pred_stall().wait_bar(2));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(0), l_exit, Ctrl::stall(5));

    // R8 = gid * 100 + blockIdx.x
    a.imad_imm(8, 7, 100, 6, Ctrl::alu_stall());
    // R10:11 = p_out + gid * 4
    a.imad_imm(10, 7, 4, RZ, Ctrl::stall(1));
    a.imad_hi_imm(11, 7, 4, RZ, Ctrl::alu_stall());
    a.iadd64(10, 10, 2, Ctrl::addr_stall().wait_bar(1));
    // STG.E desc[UR4][R10.64], R8
    a.stg(MemWidth::B32, 10, 8, desc_ur, 0, Ctrl::stall(5).wait_bar(0));

    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "smoke_write_tid_sm120".into(),
        code: a.finish(),
        regs: 24,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// Single-tile 16x8x32 exact integer Tensor Core kernel (`IMMA.16832.S8.S8`, **0 ULP**).
///
/// Computes `C[16, 8] (i32) = A[16, 32] (i8 row-major) * B_T[8, 32]^T (i8 row-major)`.
/// Launch with `grid=(1,1,1), block=(32,1,1)`.
///
/// Params at `c[0x0][0x380]`:
/// - `+0x00`: `p_a: u64`
/// - `+0x08`: `p_b: u64`
/// - `+0x10`: `p_c: u64`
pub fn emit_imma_16x8x32_s8_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // Load pointers: R2:3=p_a, R16:17=p_b, R18:19=p_c
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(16, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(18, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.s2r(20, SReg::LaneId, Ctrl::stall(2).wr(2));

    // g = lane >> 2 (R21), t = lane & 3 (R22)
    a.shf_r_u32_imm(21, 20, 2, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(22, 20, 3, RZ, 0xC0, Ctrl::alu_stall()); // A & B

    // off_ab = g * 32 + t * 4 (R23)
    a.shf_l_imm(23, 21, 5, Ctrl::alu_stall());
    a.imad_imm(23, 22, 4, 23, Ctrl::alu_stall());

    // A ptrs: R24:25 = p_a + off_ab
    a.mov_imm(25, 0, Ctrl::stall(1));
    a.mov_reg(24, 23, Ctrl::alu_stall());
    a.iadd64(24, 24, 2, Ctrl::addr_stall().wait_bar(1));

    // Load A fragment into R4..R7 (4-reg aligned):
    //   R4=(g, k=0..15), R5=(g+8, k=0..15), R6=(g, k=16..31), R7=(g+8, k=16..31)
    a.ldg(MemWidth::B32, 4, 24, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 5, 24, desc_ur, 8 * 32, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 6, 24, desc_ur, 16, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 7, 24, desc_ur, 8 * 32 + 16, Ctrl::stall(1).wr(3));

    // B ptr: R26:27 = p_b + off_ab
    a.mov_imm(27, 0, Ctrl::stall(1));
    a.mov_reg(26, 23, Ctrl::alu_stall());
    a.iadd64(26, 26, 16, Ctrl::addr_stall());

    // Load B fragment into R8..R9 (2-reg aligned):
    //   R8=(n=g, k=0..15), R9=(n=g, k=16..31)
    a.ldg(MemWidth::B32, 8, 26, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 9, 26, desc_ur, 16, Ctrl::stall(2).wr(4));

    // Wait for A & B loads, execute IMMA.16832.S8.S8 R12, R4.ROW, R8.COL, RZ
    a.imma_16832_s8(12, 4, 8, RZ, Ctrl::stall(11).wait_bar(3).wait_bar(4));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    // C ptr: R28:29 = p_c + g * 32 + t * 8 (each row is 8 * 4B = 32B)
    a.shf_l_imm(28, 21, 5, Ctrl::alu_stall());
    a.imad_imm(28, 22, 8, 28, Ctrl::alu_stall());
    a.mov_imm(29, 0, Ctrl::alu_stall());
    a.iadd64(28, 28, 18, Ctrl::addr_stall());

    // Store (R12, R13) at row g and (R14, R15) at row g+8
    a.stg(MemWidth::B64, 28, 12, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B64, 28, 14, desc_ur, 8 * 32, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "imma_16x8x32_s8_sm120".into(),
        code: a.finish(),
        regs: 40,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Single-tile 16x8x64 native consumer Blackwell MXFP4 Tensor Core kernel
/// (`OMMA.SF.16864.F32.E2M1.E2M1.E8` with `ue8m0` per-32-element block scales).
///
/// Each thread loads its 4-reg `A` fragment (`16 B = 32 e2m1` nibbles from `p_a[16x32B]`),
/// 2-reg `B` fragment (`8 B = 16 e2m1` nibbles from `p_b[8x32B]`), and per-lane `u32` scale
/// words `scale_a[lane]` and `scale_b[lane]` from `p_sa[32]` / `p_sb[32]`, executes
/// `OMMA.SF.16864.F32.E2M1.E2M1.E8`, and writes `C[16, 8] (f32)`.
///
/// Params at `c[0x0][0x380]`:
/// - `+0x00`: `p_a: u64` (`16 x 32` bytes packed e2m1)
/// - `+0x08`: `p_b: u64` (`8 x 32` bytes packed e2m1)
/// - `+0x10`: `p_sa: u64` (`32 x u32` per-lane packed ue8m0 scales for A)
/// - `+0x18`: `p_sb: u64` (`32 x u32` per-lane packed ue8m0 scales for B)
/// - `+0x20`: `p_c: u64` (`16 x 8` f32 row-major)
pub fn emit_omma_16x8x64_mxfp4_sm120() -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // Pointers: R2:3=p_a, R16:17=p_b, R18:19=p_sa, R20:21=p_sb, R22:23=p_c
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1));
    a.ldc64(16, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1));
    a.ldc64(18, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1));
    a.ldc64(20, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(1).wr(1));
    a.ldc64(22, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1));
    a.s2r(24, SReg::LaneId, Ctrl::stall(2).wr(2));

    // g = lane >> 2 (R25), t = lane & 3 (R26)
    a.shf_r_u32_imm(25, 24, 2, Ctrl::alu_stall().wait_bar(2));
    a.lop3_imm(26, 24, 3, RZ, 0xC0, Ctrl::alu_stall());

    // off_ab = g * 32 + t * 4 (R27)
    a.shf_l_imm(27, 25, 5, Ctrl::alu_stall());
    a.imad_imm(27, 26, 4, 27, Ctrl::alu_stall());

    // Load A fragment into R4..R7 using dedicated addr pair R28:29 (no WAR hazard!)
    a.mov_reg(28, 27, Ctrl::stall(1));
    a.mov_imm(29, 0, Ctrl::alu_stall());
    a.iadd64(28, 28, 2, Ctrl::addr_stall().wait_bar(1));
    a.ldg(MemWidth::B32, 4, 28, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(3));
    a.ldg(MemWidth::B32, 5, 28, desc_ur, 8 * 32, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 6, 28, desc_ur, 16, Ctrl::stall(1).wr(3));
    a.ldg(MemWidth::B32, 7, 28, desc_ur, 8 * 32 + 16, Ctrl::stall(1).wr(3));

    // Load B fragment into R8..R9 using dedicated addr pair R30:31
    a.mov_reg(30, 27, Ctrl::stall(1));
    a.mov_imm(31, 0, Ctrl::alu_stall());
    a.iadd64(30, 30, 16, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 8, 30, desc_ur, 0, Ctrl::stall(1).wr(4));
    a.ldg(MemWidth::B32, 9, 30, desc_ur, 16, Ctrl::stall(1).wr(4));

    // Load scale_a[lane] into R10 (addr R32:33), scale_b[lane] into R11 (addr R34:35)
    a.shf_l_imm(32, 24, 2, Ctrl::alu_stall());
    a.mov_imm(33, 0, Ctrl::alu_stall());
    a.iadd64(34, 32, 20, Ctrl::stall(1));
    a.iadd64(32, 32, 18, Ctrl::addr_stall());
    a.ldg(MemWidth::B32, 10, 32, desc_ur, 0, Ctrl::stall(1).wr(5));
    a.ldg(MemWidth::B32, 11, 34, desc_ur, 0, Ctrl::stall(2).wr(5));

    // Execute OMMA.SF.16864.F32.E2M1.E2M1.E8 R12, R4, R8, RZ, R10, R11, URZ
    a.omma_sf_16864_mxfp4(12, 4, 8, RZ, 10, 11, Ctrl::stall(11).wait_bar(3).wait_bar(4).wait_bar(5));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    // Store C[16, 8] f32: row g at g*32 + t*8, row g+8 at (g+8)*32 + t*8
    a.shf_l_imm(28, 25, 5, Ctrl::alu_stall());
    a.imad_imm(28, 26, 8, 28, Ctrl::alu_stall());
    a.mov_imm(29, 0, Ctrl::alu_stall());
    a.iadd64(28, 28, 22, Ctrl::addr_stall());
    a.stg(MemWidth::B64, 28, 12, desc_ur, 0, Ctrl::stall(2));
    a.stg(MemWidth::B64, 28, 14, desc_ur, 8 * 32, Ctrl::stall(5));

    a.exit(Ctrl::stall(5));
    a.bra_self();

    GeneratedKernelSm120 {
        name: "omma_16x8x64_mxfp4_sm120".into(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    }
}

/// Tensor Core MMA kernel mode for the unified 128x128 double-buffered sm_120a GEMM generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sm120GemmKind {
    /// Exact `s8 x s8 -> s32` (`IMMA.16832.S8.S8`, `K_tile = 64` elems = 64 B, **0 ULP exact**).
    ImmaS8,
    /// `f16 x f16 + f32 -> f32` (`HMMA.16816.F32`, `K_tile = 32` elems = 64 B).
    HmmaF16,
    /// `bf16 x bf16 + f32 -> f32` (`HMMA.16816.F32.BF16`, `K_tile = 32` elems = 64 B).
    HmmaBf16,
    /// `QMMA.16832.F32.E4M3.E4M3`: `128x128x64` native FP8 Tensor Core GEMM (`f32` accum * `alpha` at `+0x24`).
    QmmaFp8E4M3,
}

/// High-throughput double-buffered software-pipelined 128x128 Tensor Core GEMM for Blackwell `sm_120a`.
///
/// Architecture & occupancy:
/// - **CTA tile:** `128 x 128` output, `64 B` K-tile (`K=64` for `IMMA.S8`, `K=32` for `HMMA.F16/BF16`)
/// - **Threads:** `256` (8 warps = `2 x 4` warp grid; each warp computes `64 x 32` = `4 x 4 = 16` MMA tiles)
/// - **Registers:** `128` (`R0..R127`, `reserved_top_gprs = 0`) → **2 CTAs/SM = 16 warps/SM** on GB20x
/// - **Shared memory:** `32 KiB` double-buffered (`2 x (8 KiB A + 8 KiB B)`) with XOR-swizzled
///   16-byte chunks (**0 bank conflicts** on both `STS.128` and `LDS`!)
/// - **Software pipelining:** 4x `LDG.E.128` next-tile global prefetches overlap 32 Tensor Core MMA
///   instructions per K-tile iteration!
///
/// Params at `c[0x0][0x380]` (36 bytes):
/// - `+0x00`: `p_a: u64` (`M x K_bytes`, row-major)
/// - `+0x08`: `p_b: u64` (`N x K_bytes`, row-major i.e. `B^T`)
/// - `+0x10`: `p_c: u64` (`M x N` `i32` or `f32`, row-major)
/// - `+0x18`: `m: u32` (multiple of 128)
/// - `+0x1c`: `n: u32` (multiple of 128)
/// - `+0x20`: `k_bytes: u32` (row stride in bytes of A and B; multiple of 64! For S8 = `K`, for F16/BF16 = `K * 2`)
pub fn emit_gemm_128x128_sm120(kind: Sm120GemmKind) -> GeneratedKernelSm120 {
    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // Register allocation (128 regs total: R0..R123 -> 2 CTAs/SM = 16 warps/SM on GB203!):
    //   R0       : scratch
    //   R1       : SP (from prologue)
    //   R2:3     : p_a_cur (64-bit pointer for this thread's row in A)
    //   R4:5     : p_b_cur (64-bit pointer for this thread's row in B)
    //   R6:7     : p_b_cur2 (= p_b_cur + 64 * k_bytes; temp scratch earlier in prologue)
    //   R8       : k_bytes (row stride in bytes of A/B)
    //   R9       : k_iters_rem (number of K-tiles remaining)
    //   R10      : smem_wr_base (0 or 16384 for double buffer)
    //   R11      : smem_rd_base (0 or 16384 for double buffer)
    //   R12      : smem_wr_a0 (thread's swizzled write offset in A tile, 0..4095; a1=+4096, b0=+8192, b1=+12288)
    //   R13      : temp c16 in prologue
    //   R14:15   : p_a_cur2 (= p_a_cur + 64 * k_bytes)
    //   R16      : smem_rd_a_base (warp_m * 64 * 64 + g * 64)
    //   R17      : smem_rd_b_base (8192 + warp_n * 32 * 64 + g * 64)
    //   R18..R21 : col_swz_k0, k0_hi, k1, k1_hi
    //   R22      : tid
    //   R23      : warp_m (0..1)
    //   R24      : warp_n (0..3)
    //   R25      : g = lane >> 2 (0..7)
    //   R26      : t = lane & 3 (0..3)
    //   R27      : scratch
    //   R28..R91 : 16 MMA accumulator tiles (4x4, each 4 regs: acc[mi][ni] = R(28 + (mi*4+ni)*4))
    //   R92..R99 : 4 B fragments (b[ni] = R(92 + ni*2))
    //   R100..107: 2 A fragments (a_even = R100..103, a_odd = R104..107)
    //   R108..123: 4 x LDG.E.128 prefetch registers (pf_a0=108, pf_a1=112, pf_b0=116, pf_b1=120)

    // 1. Zero all 64 accumulators (R28..R91) while loading params & S2Rs
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_a
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_b
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // k_bytes
    a.s2r(22, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // cta_n

    for r in 28..92u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }

    // 2. Compute thread coordinates for global loads & SMEM writes
    //    r_ld = tid >> 2 (0..63), c16 = tid & 3 (0..3)
    a.shf_r_u32_imm(12, 22, 2, Ctrl::stall(1).wait_bar(2)); // R12 = r_ld (0..63)
    a.lop3_imm(13, 22, 3, RZ, 0xC0, Ctrl::alu_stall()); // R13 = c16 (0..3)

    // Global A pointer for this thread:
    //   row_a = cta_m * 128 + r_ld
    //   p_a_cur = p_a + row_a * k_bytes + c16 * 16
    a.imad_imm(14, 0, 128, 12, Ctrl::alu_stall()); // R14 = row_a
    a.imad(6, 14, 8, RZ, Ctrl::stall(1).wait_bar(1));
    a.imad_hi(7, 14, 8, RZ, Ctrl::alu_stall());
    a.iadd64(2, 6, 2, Ctrl::addr_stall());
    a.shf_l_imm(15, 13, 4, Ctrl::alu_stall()); // R15 = c16 * 16
    a.mov_imm(7, 0, Ctrl::stall(1));
    a.mov_reg(6, 15, Ctrl::alu_stall());
    a.iadd64(2, 6, 2, Ctrl::addr_stall()); // R2:3 = p_a_cur (row_a)

    // Global B pointer for this thread:
    //   row_b = cta_n * 128 + r_ld
    //   p_b_cur = p_b + row_b * k_bytes + c16 * 16
    a.imad_imm(14, 27, 128, 12, Ctrl::alu_stall()); // R14 = row_b
    a.imad(6, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi(7, 14, 8, RZ, Ctrl::alu_stall());
    a.iadd64(4, 6, 4, Ctrl::addr_stall());
    a.mov_imm(7, 0, Ctrl::stall(1));
    a.mov_reg(6, 15, Ctrl::alu_stall());
    a.iadd64(4, 6, 4, Ctrl::addr_stall()); // R4:5 = p_b_cur (row_b)

    // SMEM write offset with XOR bank-conflict-free swizzle (uses R0 scratch):
    //   swz_c16 = c16 ^ ((r_ld >> 1) & 3)
    //   smem_wr_a0 = r_ld * 64 + swz_c16 * 16  (a1=+4096, b0=+8192, b1=+12288 via STS imm offset!)
    a.shf_r_u32_imm(0, 12, 1, Ctrl::alu_stall()); // r_ld >> 1
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall()); // (r_ld >> 1) & 3
    a.lop3(0, 13, 0, RZ, 0x3C, Ctrl::alu_stall()); // swz_c16 = c16 ^ ((r_ld >> 1) & 3)
    a.shf_l_imm(12, 12, 6, Ctrl::alu_stall()); // r_ld * 64
    a.imad_imm(12, 0, 16, 12, Ctrl::alu_stall()); // R12 = smem_wr_a0 (0..4095)

    // Compute p_a_cur2 = p_a_cur + 64 * k_bytes (R14:15) and p_b_cur2 = p_b_cur + 64 * k_bytes (R6:7)
    a.imad_imm(6, 8, 64, RZ, Ctrl::stall(1));
    a.imad_hi_imm(7, 8, 64, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 6, Ctrl::addr_stall()); // R14:15 = p_a_cur2
    a.iadd64(6, 4, 6, Ctrl::addr_stall()); // R6:7 = p_b_cur2

    // 3. Compute warp & lane coordinates for SMEM reads + MMA
    //    warp_id = tid >> 5 (R0), warp_m = warp_id >> 2 (R23), warp_n = warp_id & 3 (R24)
    //    lane = tid & 31 (R27), g = lane >> 2 (R25), t = lane & 3 (R26)
    a.shf_r_u32_imm(0, 22, 5, Ctrl::alu_stall());
    a.shf_r_u32_imm(23, 0, 2, Ctrl::stall(1)); // R23 = warp_m (0..1)
    a.lop3_imm(24, 0, 3, RZ, 0xC0, Ctrl::stall(1)); // R24 = warp_n (0..3)
    a.lop3_imm(27, 22, 31, RZ, 0xC0, Ctrl::alu_stall()); // R27 = lane (0..31)
    a.shf_r_u32_imm(25, 27, 2, Ctrl::stall(1)); // R25 = g (0..7)
    a.lop3_imm(26, 27, 3, RZ, 0xC0, Ctrl::alu_stall()); // R26 = t (0..3)

    // SMEM read row bases (64 bytes per row):
    //   R16 = warp_m * 4096 + g * 64
    //   R17 = 8192 + warp_n * 2048 + g * 64
    a.shf_l_imm(0, 25, 6, Ctrl::alu_stall()); // g * 64
    a.imad_imm(16, 23, 4096, 0, Ctrl::stall(1)); // R16 = smem_rd_a_base
    a.imad_imm(17, 24, 2048, 0, Ctrl::alu_stall());
    a.iadd_imm(17, 17, 8192, Ctrl::alu_stall()); // R17 = smem_rd_b_base

    // Precompute the 4 swizzled column offsets for this lane's `g` and `t`:
    a.shf_r_u32_imm(0, 25, 1, Ctrl::alu_stall());
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall()); // R0 = swz = (g >> 1) & 3
    a.shf_l_imm(27, 26, 2, Ctrl::alu_stall()); // R27 = t * 4
    // c16 = 0 -> R18
    a.shf_l_imm(18, 0, 4, Ctrl::alu_stall());
    a.iadd(18, 18, 27, Ctrl::stall(1));
    // c16 = 1 -> R19
    a.lop3_imm(19, 0, 1, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(19, 19, 4, Ctrl::alu_stall());
    a.iadd(19, 19, 27, Ctrl::stall(1));
    // c16 = 2 -> R20
    a.lop3_imm(20, 0, 2, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(20, 20, 4, Ctrl::alu_stall());
    a.iadd(20, 20, 27, Ctrl::stall(1));
    // c16 = 3 -> R21
    a.lop3_imm(21, 0, 3, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(21, 21, 4, Ctrl::alu_stall());
    a.iadd(21, 21, 27, Ctrl::alu_stall());

    // k_iters = k_bytes >> 6 (R9)
    a.shf_r_u32_imm(9, 8, 6, Ctrl::alu_stall());
    a.mov_imm(10, 0, Ctrl::stall(1)); // smem_wr_base = 0
    a.mov_imm(11, 0, Ctrl::stall(1)); // smem_rd_base = 0

    // 4. PROLOGUE: Load first K-tile (tile 0) directly into SMEM buffer 0
    a.ldg(MemWidth::B128, 108, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(1));
    a.ldg(MemWidth::B128, 112, 14, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg(MemWidth::B128, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2));
    a.ldg(MemWidth::B128, 120, 6, desc_ur, 0, Ctrl::stall(2).wr(2));
    // Store tile 0 to SMEM buffer 0 (rd(0) guarantees STS read R108..123 before loop LDGs reuse them!)
    a.sts(MemWidth::B128, 12, 108, 0, Ctrl::stall(1).wait_bar(1).rd(0));
    a.sts(MemWidth::B128, 12, 112, 4096, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B128, 12, 116, 8192, Ctrl::stall(1).wait_bar(2).rd(0));
    a.sts(MemWidth::B128, 12, 120, 12288, Ctrl::stall(2).rd(0));
    // Advance global pointers by 64 bytes for tile 1 (100% WAR-free after wait_bar 1 & 2!)
    a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 64, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(5));

    // Toggle write base to buffer 1 (16384), decrement remaining K-tiles
    a.mov_imm(10, 16384, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());

    // Helper closure to emit the 32 Tensor Core MMAs for ONE 64-byte K-tile from `smem_rd_base` (R11)!
    let emit_k64_mmas = |a: &mut Sm120Asm| {
        for ksub in 0..2usize {
            let (col_lo, col_hi) = if ksub == 0 { (18u8, 19u8) } else { (20u8, 21u8) };

            // Precompute SMEM read addr for B (`R0 = smem_rd_base + smem_rd_b_base + col_lo`, `R27 = ... + col_hi`)
            a.iadd3(0, 11, 17, col_lo, Ctrl::stall(1).wait_bar(0));
            a.iadd3(27, 11, 17, col_hi, Ctrl::alu_stall());
            // Load all 4 B-tiles (`b[0..4]` -> R92..R99, 8 rows = 512B stride between N-tiles).
            for ni in 0..4usize {
                let b_reg = 92 + (ni as u8) * 2;
                let n_off = (ni as i32) * 512;
                let c_lo = if ni == 3 { Ctrl::stall(1).rd(0) } else { Ctrl::stall(1) };
                let c_hi = if ni == 3 { Ctrl::stall(2).wr(3).rd(0) } else { Ctrl::stall(1) };
                a.lds(MemWidth::B32, b_reg, 0, n_off, c_lo);
                a.lds(MemWidth::B32, b_reg + 1, 27, n_off, c_hi);
            }

            // Precompute SMEM read addr for A (wait_bar(0) guarantees B-LDS finished reading R0/R27!)
            a.iadd3(0, 11, 16, col_lo, Ctrl::stall(1).wait_bar(0));
            a.iadd3(27, 11, 16, col_hi, Ctrl::alu_stall());

            // Double-buffer A fragments across mi=0..4 (`a_buf0 = R100..103`, `a_buf1 = R104..107`):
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

                // Fire 4 back-to-back Tensor Core MMAs for row-tile `mi`, cols `ni = 0..4`!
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
                    match kind {
                        Sm120GemmKind::ImmaS8 => a.imma_16832_s8(acc, a_cur, b_reg, acc, c),
                        Sm120GemmKind::HmmaF16 => a.hmma_16816_f32(acc, a_cur, b_reg, acc, c),
                        Sm120GemmKind::HmmaBf16 => a.hmma_16816_f32_bf16(acc, a_cur, b_reg, acc, c),
                        Sm120GemmKind::QmmaFp8E4M3 => a.qmma_16832_fp8_e4m3(acc, a_cur, b_reg, acc, c),
                    }
                }
            }
        }
    };

    // 5. MAIN SOFTWARE-PIPELINED K-LOOP (runs while k_iters_rem > 0)
    let l_loop = a.new_label();
    let l_epilogue_k = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_epilogue_k, Ctrl::stall(5));

    a.bind_label(l_loop);
    // Issue 4x LDG.E.128 prefetch for next K-tile into R108..R123 (bar 1 & 2)
    a.ldg(MemWidth::B128, 108, 2, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg(MemWidth::B128, 112, 14, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg(MemWidth::B128, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2));
    a.ldg(MemWidth::B128, 120, 6, desc_ur, 0, Ctrl::stall(2).wr(2));

    // Execute 32 Tensor Core MMAs on current SMEM buffer (`smem_rd_base` = R11) while LDGs fly!
    emit_k64_mmas(&mut a);

    // Wait for prefetched LDGs and store into opposite SMEM buffer using single base R0 + imm offsets!
    a.iadd(0, 12, 10, Ctrl::alu_stall().wait_bar(0));
    a.sts(MemWidth::B128, 0, 108, 0, Ctrl::stall(1).wait_bar(1).rd(0));
    a.sts(MemWidth::B128, 0, 112, 4096, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B128, 0, 116, 8192, Ctrl::stall(1).wait_bar(2).rd(0));
    a.sts(MemWidth::B128, 0, 120, 12288, Ctrl::stall(2).rd(0));
    // Advance global pointers AFTER wait_bar(1) & wait_bar(2) and wait_bar(0) for STS read completion!
    a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1));
    a.iadd64_imm(6, 6, 64, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(5));

    // Flip double-buffer bases (`^= 16384`), decrement k_iters_rem, loop if > 0
    a.lop3_imm(10, 10, 16384, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(11, 11, 16384, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    // 6. FINAL K-TILE DRAIN (execute 32 MMAs on the last buffered tile in `smem_rd_base`)
    a.bind_label(l_epilogue_k);
    emit_k64_mmas(&mut a);
    // Wait for final MMA pipeline latency (33 cycles) before storing accumulators
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    // 7. EPILOGUE: Store 4x4 accumulator tiles (64x32 per warp -> 128x128 per CTA) to C[M, N] (4B/elem)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(1)); // p_c
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 28, Ctrl::stall(1).wr(1)); // N
    if kind == Sm120GemmKind::QmmaFp8E4M3 {
        a.ldc(15, SM120_CBUF0_PARAM_BASE + 36, Ctrl::stall(1).wr(1)); // alpha: f32
    }
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // cta_n

    // c_row_base = cta_m * 128 + warp_m * 64 + g (R12)
    a.imad_imm(12, 0, 128, 25, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(12, 23, 64, 12, Ctrl::alu_stall());
    // c_col_base = cta_n * 128 + warp_n * 32 + t * 2 (R13)
    a.imad_imm(13, 27, 128, RZ, Ctrl::alu_stall());
    a.imad_imm(13, 24, 32, 13, Ctrl::alu_stall());
    a.imad_imm(13, 26, 2, 13, Ctrl::alu_stall());

    // row_stride_bytes = N * 4 (R14), stride_8rows_64 = (N * 32) in R6:7
    a.shf_l_imm(14, 8, 2, Ctrl::alu_stall().wait_bar(1)); // N * 4
    if kind == Sm120GemmKind::QmmaFp8E4M3 {
        for r in 28..92u8 {
            a.fmul(r, r, 15, Ctrl::stall(if r == 91 { 4 } else { 1 }));
        }
    }
    a.imad_imm(6, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi_imm(7, 14, 8, RZ, Ctrl::alu_stall()); // R6:7 = 8 * N * 4 bytes

    // p_c_base = p_c + (c_row_base * N + c_col_base) * 4 (R4:5)
    a.imad(10, 12, 14, RZ, Ctrl::stall(1));
    a.imad_hi(11, 12, 14, RZ, Ctrl::alu_stall());
    a.iadd64(4, 10, 2, Ctrl::addr_stall()); // p_c + c_row_base * row_stride
    a.shf_l_imm(10, 13, 2, Ctrl::alu_stall()); // c_col_base * 4
    a.mov_imm(11, 0, Ctrl::alu_stall());
    a.iadd64(4, 4, 10, Ctrl::addr_stall()); // R4:5 = p_c[c_row_base, c_col_base]

    // Store all 4 M-tiles (each M-tile has 2 row-halves: row0 = mi*16, row1 = mi*16 + 8).
    for mi in 0..4usize {
        a.iadd64(10, 4, 6, Ctrl::addr_stall());
        for ni in 0..4usize {
            let acc = 28 + ((mi * 4 + ni) as u8) * 4;
            let col_off = (ni as i32) * 32; // 8 f32/i32 elements = 32 bytes
            a.stg(MemWidth::B64, 4, acc, desc_ur, col_off, Ctrl::stall(2).rd(0));
            a.stg(MemWidth::B64, 10, acc + 2, desc_ur, col_off, Ctrl::stall(2).rd(1));
        }
        if mi + 1 < 4 {
            a.iadd64(4, 10, 6, Ctrl::addr_stall().wait_bar(0).wait_bar(1));
        }
    }

    a.exit(Ctrl::stall(5));
    a.bra_self();

    let name = match kind {
        Sm120GemmKind::ImmaS8 => "imma_gemm_128x128x64_s8_sm120",
        Sm120GemmKind::HmmaF16 => "hmma_gemm_128x128x32_f16_sm120",
        Sm120GemmKind::HmmaBf16 => "hmma_gemm_128x128x32_bf16_sm120",
        Sm120GemmKind::QmmaFp8E4M3 => "qmma_gemm_128x128x64_fp8_sm120",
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

/// High-throughput double-buffered 128x128x128 native Blackwell MXFP4 Tensor Core GEMM
/// (`OMMA.SF.16864.F32.E2M1.E2M1.E8` with per-32-element `ue8m0` block scales).
///
/// Computes `C[M, N] (f32) = (A_e2m1[M, K/2] * S_a[M, K/32]) * (B_e2m1[N, K/2] * S_b[N, K/32])^T`.
/// - `M % 128 == 0`, `N % 128 == 0`, `K % 128 == 0` (`k_bytes = K / 2`, multiple of 64 B).
/// - Scale buffers `p_sa[M, K/32]` (`u8` `ue8m0` row-major, row stride = `K/32` = `k_bytes/16`, multiple of 4 B)
///   and `p_sb[N, K/32]` (`u8` `ue8m0` row-major).
/// - Each 64-byte K-tile holds **128 E2M1 elements** = **4 scale blocks of 32 elements** (`4` bytes per row = `1 u32`!).
/// - `OMMA.SF.16864` executes **128x128x128** per K-tile iteration in just **32 OMMA instructions**
///   (**2x the FLOP/instruction of IMMA.16832 and 4x HMMA.16816**!).
///
/// Params at `c[0x0][0x380]` (52 bytes):
/// - `+0x00`: `p_a: u64` (`M x (K/2)` packed e2m1)
/// - `+0x08`: `p_b: u64` (`N x (K/2)` packed e2m1)
/// - `+0x10`: `p_sa: u64` (`M x (K/32)` ue8m0 scales)
/// - `+0x18`: `p_sb: u64` (`N x (K/32)` ue8m0 scales)
/// - `+0x20`: `p_c: u64` (`M x N` f32)
/// - `+0x28`: `m: u32`
/// - `+0x2c`: `n: u32`
/// - `+0x30`: `k_bytes: u32` (`= K / 2`, multiple of 64)
pub fn emit_omma_gemm_128x128x128_mxfp4_sm120() -> GeneratedKernelSm120 {
    emit_omma_gemm_128x128x128_impl(false)
}

/// High-throughput double-buffered 128x128x128 native Blackwell **NVFP4 (`W4A4_NVFP4`)** Tensor Core GEMM
/// (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` with per-16-element `UE4M3` block scales + `alpha: f32`).
///
/// Computes `C[M, N] (f32) = alpha * (A_e2m1[M, K/2] * S_a_ue4m3[M, K/16]) * (B_e2m1[N, K/2] * S_b_ue4m3[N, K/16])^T`
/// directly on **unmodified** HuggingFace / ModelOpt `W4A16_NVFP4` weights (`weight` + `weight_scale`),
/// eliminating BF16 weight dequantization and unlocking Blackwell's `~400+ TFLOP/s` FP4 Tensor Cores!
///
/// Params at `c[0x0][0x380]` (56 bytes):
/// - `+0x00`: `p_a: u64` (`M x (K/2)` packed e2m1)
/// - `+0x08`: `p_b: u64` (`N x (K/2)` packed e2m1)
/// - `+0x10`: `p_sa: u64` (`M x (K/16)` `ue4m3` scales)
/// - `+0x18`: `p_sb: u64` (`N x (K/16)` `ue4m3` scales)
/// - `+0x20`: `p_c: u64` (`M x N` f32)
/// - `+0x28`: `m: u32` (multiple of 128)
/// - `+0x2c`: `n: u32` (multiple of 128)
/// - `+0x30`: `k_bytes: u32` (`= K / 2`, multiple of 64 -> `K` multiple of 128)
/// - `+0x34`: `alpha: f32` (`= weight_scale_2 / a_pre_scale`)
pub fn emit_omma_gemm_128x128x128_nvfp4_sm120() -> GeneratedKernelSm120 {
    emit_omma_gemm_128x128x128_impl(true)
}

fn emit_omma_gemm_128x128x128_impl(is_nvfp4: bool) -> GeneratedKernelSm120 {
    // Shared memory layout (double-buffered):
    //   MXFP4 (`is_nvfp4 = false`): stage_stride = 0x4400 (17,408 B; 2 stages = 34,816 B)
    //     +0x4000..0x4200 (512 B): S_a [128 x 4 B], +0x4200..0x4400 (512 B): S_b [128 x 4 B]
    //   NVFP4 (`is_nvfp4 = true`) : stage_stride = 0x4800 (18,432 B; 2 stages = 36,864 B)
    //     +0x4000..0x4400 (1024 B): S_a [128 x 8 B], +0x4400..0x4800 (1024 B): S_b [128 x 8 B]
    let stage_stride: i32 = if is_nvfp4 { 0x4800 } else { 0x4400 };
    let scale_width = if is_nvfp4 { MemWidth::B64 } else { MemWidth::B32 };
    let scale_bytes_per_tile: i32 = if is_nvfp4 { 8 } else { 4 };

    let mut a = Sm120Asm::new();
    let desc_ur = 4u8;
    a.emit_prologue(desc_ur);

    // Registers (128 regs total: R0..R123 -> 2 CTAs/SM = 16 warps/SM on GB203!):
    //   R0       : scratch (cta_m in prologue)
    //   R1       : SP
    //   R2:3     : p_a_cur (row_a)
    //   R4:5     : p_b_cur (row_b)
    //   R6:7     : p_s_cur (scale ptr: threads 0..127 -> S_a, threads 128..255 -> S_b)
    //   R8       : k_bytes in prologue -> then warp_m (0..1)
    //   R9       : k_iters_rem (= k_bytes / 64)
    //   R10      : smem_wr_base (0 or 0x4400)
    //   R11      : smem_rd_base (0 or 0x4400)
    //   R12      : smem_wr_a0 (a1=+4096, b0=+8192, b1=+12288 via STS imm offset!)
    //   R13      : smem_wr_s (0x4000 + tid * 4)
    //   R14:15   : p_a_cur2 (row_a + 64)
    //   R16      : smem_rd_a_base
    //   R17      : smem_rd_b_base
    //   R18..R21 : col_swz_k0, k0_hi, k1, k1_hi
    //   R22:23   : p_b_cur2 (row_b + 64; R22 holds tid earlier in prologue)
    //   R24      : warp_n (0..3)
    //   R25      : g (0..7)
    //   R26      : t (0..3)
    //   R27      : scratch (cta_n in prologue)
    //   R28..R91 : 16 FP32 accumulators (4x4 tiles x 4 regs)
    //   R92..R99 : 4 B-frags (2 regs each)
    //   R100..103: 1 A-frag (4 regs)
    //   R104..107: 4 B-scale regs (one u16 per N-tile ni=0..4)
    //   R108..123: 4 x LDG.E.128 prefetch buffer (max_gpr = 123 <= 125!)

    // 1. Load params & zero 64 FP32 accumulators (R28..R91)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE, Ctrl::stall(1).wr(1)); // p_a
    a.ldc64(4, SM120_CBUF0_PARAM_BASE + 8, Ctrl::stall(1).wr(1)); // p_b
    a.ldc(8, SM120_CBUF0_PARAM_BASE + 48, Ctrl::stall(1).wr(1)); // k_bytes
    a.s2r(22, SReg::TidX, Ctrl::stall(1).wr(2));
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(1).wr(2)); // cta_n

    for r in 28..92u8 {
        a.mov_imm(r, 0, Ctrl::stall(1));
    }

    // 2. Global A/B pointers
    a.shf_r_u32_imm(12, 22, 2, Ctrl::stall(1).wait_bar(2)); // r_ld = tid >> 2 (0..63)
    a.lop3_imm(13, 22, 3, RZ, 0xC0, Ctrl::alu_stall()); // c16 = tid & 3 (0..3)

    // p_a_cur (R2:3)
    a.imad_imm(14, 0, 128, 12, Ctrl::alu_stall());
    a.imad(6, 14, 8, RZ, Ctrl::stall(1).wait_bar(1));
    a.imad_hi(7, 14, 8, RZ, Ctrl::alu_stall());
    a.iadd64(2, 6, 2, Ctrl::addr_stall());
    a.shf_l_imm(15, 13, 4, Ctrl::alu_stall());
    a.mov_imm(7, 0, Ctrl::stall(1));
    a.mov_reg(6, 15, Ctrl::alu_stall());
    a.iadd64(2, 6, 2, Ctrl::addr_stall());

    // p_b_cur (R4:5)
    a.imad_imm(14, 27, 128, 12, Ctrl::alu_stall());
    a.imad(6, 14, 8, RZ, Ctrl::stall(1));
    a.imad_hi(7, 14, 8, RZ, Ctrl::alu_stall());
    a.iadd64(4, 6, 4, Ctrl::addr_stall());
    a.mov_imm(7, 0, Ctrl::stall(1));
    a.mov_reg(6, 15, Ctrl::alu_stall());
    a.iadd64(4, 6, 4, Ctrl::addr_stall());

    // 2b. Scale pointer R6:7:
    //     Threads 0..127 -> S_a[cta_m*128 + tid], Threads 128..255 -> S_b[cta_n*128 + (tid-128)]
    a.ldc64(10, SM120_CBUF0_PARAM_BASE + 16, Ctrl::stall(1).wr(3)); // p_sa
    a.ldc64(16, SM120_CBUF0_PARAM_BASE + 24, Ctrl::stall(2).wr(3)); // p_sb
    a.isetp_imm(CmpOp::Ge, false, 1, 22, 128, Ctrl::pred_stall()); // P1 = (tid >= 128)
    a.lop3_imm(14, 22, 127, RZ, 0xC0, Ctrl::alu_stall()); // local_s_row = tid & 127
    a.mov_reg(15, 0, Ctrl::alu_stall()); // default cta_m
    a.mov_reg_p(Pred::P(1), 15, 27, Ctrl::alu_stall()); // P1 ? cta_n : cta_m
    a.imad_imm(14, 15, 128, 14, Ctrl::alu_stall()); // global_s_row
    a.shf_r_u32_imm(15, 8, if is_nvfp4 { 3 } else { 4 }, Ctrl::alu_stall()); // scale_stride = K/16 (nvfp4) or K/32 (mxfp4)
    a.imad(6, 14, 15, RZ, Ctrl::stall(1));
    a.imad_hi(7, 14, 15, RZ, Ctrl::alu_stall());
    a.mov_reg_p(Pred::P(1), 10, 16, Ctrl::stall(1).wait_bar(3));
    a.mov_reg_p(Pred::P(1), 11, 17, Ctrl::alu_stall());
    a.iadd64(6, 6, 10, Ctrl::addr_stall()); // R6:7 = scale pointer for this thread!

    // SMEM write offset for A/B (swizzled -> R12) and scales (0x4000 + tid*{4,8} -> R13)
    a.shf_r_u32_imm(0, 12, 1, Ctrl::alu_stall());
    a.lop3_imm(0, 0, 3, RZ, 0xC0, Ctrl::alu_stall());
    a.lop3(0, 13, 0, RZ, 0x3C, Ctrl::alu_stall());
    a.shf_l_imm(12, 12, 6, Ctrl::alu_stall());
    a.imad_imm(12, 0, 16, 12, Ctrl::alu_stall()); // R12 = smem_wr_a0
    a.shf_l_imm(13, 22, if is_nvfp4 { 3 } else { 2 }, Ctrl::alu_stall());
    a.iadd_imm(13, 13, 0x4000, Ctrl::alu_stall()); // R13 = smem_wr_s

    // Warp / lane coords (temp warp_m in R18 before R8 is freed!)
    a.shf_r_u32_imm(0, 22, 5, Ctrl::alu_stall());
    a.shf_r_u32_imm(18, 0, 2, Ctrl::stall(1)); // R18 = temp warp_m (0..1)
    a.lop3_imm(24, 0, 3, RZ, 0xC0, Ctrl::stall(1)); // R24 = warp_n (0..3)
    a.lop3_imm(27, 22, 31, RZ, 0xC0, Ctrl::alu_stall()); // R27 = lane (0..31)
    a.shf_r_u32_imm(25, 27, 2, Ctrl::stall(1)); // R25 = g (0..7)
    a.lop3_imm(26, 27, 3, RZ, 0xC0, Ctrl::alu_stall()); // R26 = t (0..3)

    // Now R22 is free -> compute p_a_cur2 (R14:15) and p_b_cur2 (R22:23) = + 64 * k_bytes!
    a.imad_imm(10, 8, 64, RZ, Ctrl::stall(1));
    a.imad_hi_imm(11, 8, 64, RZ, Ctrl::alu_stall());
    a.iadd64(14, 2, 10, Ctrl::stall(1)); // R14:15 = p_a_cur2
    a.iadd64(22, 4, 10, Ctrl::addr_stall()); // R22:23 = p_b_cur2

    // k_iters = k_bytes >> 6 (R9), then move warp_m into R8!
    a.shf_r_u32_imm(9, 8, 6, Ctrl::alu_stall());
    a.mov_reg(8, 18, Ctrl::alu_stall()); // R8 = warp_m (0..1)

    // SMEM read row bases for A/B
    a.shf_l_imm(0, 25, 6, Ctrl::alu_stall());
    a.imad_imm(16, 8, 4096, 0, Ctrl::stall(1));
    a.imad_imm(17, 24, 2048, 0, Ctrl::alu_stall());
    a.iadd_imm(17, 17, 8192, Ctrl::alu_stall());

    // Precompute swizzled column offsets R18..R21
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

    a.mov_imm(10, 0, Ctrl::stall(1)); // smem_wr_base = 0
    a.mov_imm(11, 0, Ctrl::stall(1)); // smem_rd_base = 0

    // 3. PROLOGUE: Load tile 0 (A, B, S_a/S_b) into SMEM stage 0
    a.ldg(MemWidth::B128, 108, 2, desc_ur, 0, Ctrl::stall(1).wait_bar(0).wr(1));
    a.ldg(MemWidth::B128, 112, 14, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg(MemWidth::B128, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2));
    a.ldg(MemWidth::B128, 120, 22, desc_ur, 0, Ctrl::stall(1).wr(2));
    a.ldg(scale_width, 104, 6, desc_ur, 0, Ctrl::stall(2).wr(3)); // 4 ue8m0 or 8 ue4m3 scales

    a.sts(MemWidth::B128, 12, 108, 0, Ctrl::stall(1).wait_bar(1).rd(0));
    a.sts(MemWidth::B128, 12, 112, 4096, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B128, 12, 116, 8192, Ctrl::stall(1).wait_bar(2).rd(0));
    a.sts(MemWidth::B128, 12, 120, 12288, Ctrl::stall(1).rd(0));
    a.sts(scale_width, 13, 104, 0, Ctrl::stall(2).wait_bar(3).rd(0));
    a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1));
    a.iadd64_imm(22, 22, 64, Ctrl::stall(1));
    a.iadd64_imm(6, 6, scale_bytes_per_tile, Ctrl::addr_stall()); // +4 or +8 scale bytes per K=128 tile
    a.bar_sync(Ctrl::stall(5));

    a.mov_imm(10, stage_stride as u32, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());

    // Helper: emit 32 OMMA.SF.16864 instructions for one K=128 (64B) tile!
    let emit_k128_ommas = |a: &mut Sm120Asm| {
        for ksub in 0..2usize {
            let (col_lo, col_hi) = if ksub == 0 { (18u8, 19u8) } else { (20u8, 21u8) };
            let kb_off = (ksub as i32) * if is_nvfp4 { 4 } else { 2 };

            // Load 4 B-fragments (`R92..R99`, tag last LDS with wr(3) and rd(0)!)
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

            // Load 4 B-scales into R104..R107
            if is_nvfp4 {
                a.shf_l_imm(0, 25, 3, Ctrl::alu_stall().wait_bar(0)); // g * 8
                a.imad_imm(0, 24, 256, 0, Ctrl::alu_stall()); // warp_n * 256 + g * 8
                a.iadd(0, 0, 11, Ctrl::alu_stall());
                for ni in 0..4usize {
                    let c_s = if ni == 3 { Ctrl::stall(2).wr(4).rd(0) } else { Ctrl::stall(1) };
                    a.lds(MemWidth::B32, 104 + (ni as u8), 0, 0x4400 + (ni as i32) * 64 + kb_off, c_s);
                }
            } else {
                a.shf_l_imm(0, 25, 2, Ctrl::alu_stall().wait_bar(0)); // g*4
                a.imad_imm(0, 24, 128, 0, Ctrl::alu_stall()); // warp_n*128 + g*4
                a.iadd(0, 0, 11, Ctrl::alu_stall()); // + smem_rd_base
                for ni in 0..4usize {
                    let c_s = if ni == 3 { Ctrl::stall(2).wr(4).rd(0) } else { Ctrl::stall(1) };
                    a.lds(MemWidth::U16, 104 + (ni as u8), 0, 0x4200 + (ni as i32) * 32 + kb_off, c_s);
                }
            }

            for mi in 0..4usize {
                let m_off = (mi as i32) * 1024;
                // Load A-frag into R100..R103 (wait_bar(0) ensures prior LDS done with R0/R27!)
                a.iadd3(0, 11, 16, col_lo, Ctrl::stall(1).wait_bar(0));
                a.iadd3(27, 11, 16, col_hi, Ctrl::alu_stall());
                a.lds(MemWidth::B32, 100, 0, m_off, Ctrl::stall(1));
                a.lds(MemWidth::B32, 101, 0, m_off + 512, Ctrl::stall(1).rd(0));
                a.lds(MemWidth::B32, 102, 27, m_off, Ctrl::stall(1));
                a.lds(MemWidth::B32, 103, 27, m_off + 512, Ctrl::stall(2).wr(5).rd(0));

                // Load A-scale at row = warp_m(R8)*64 + mi*16 + g + 8*(t&1) directly into R0!
                a.lop3_imm(0, 26, 1, RZ, 0xC0, Ctrl::alu_stall().wait_bar(0)); // t & 1
                if is_nvfp4 {
                    a.shf_l_imm(0, 0, 6, Ctrl::alu_stall()); // (t & 1) * 64
                    a.imad_imm(0, 25, 8, 0, Ctrl::alu_stall()); // g*8 + (t&1)*64
                    a.imad_imm(0, 8, 512, 0, Ctrl::alu_stall()); // warp_m*512 + ...
                    a.iadd(0, 0, 11, Ctrl::alu_stall());
                    let sa_off = 0x4000 + (mi as i32) * 128 + kb_off;
                    a.lds(MemWidth::B32, 0, 0, sa_off, Ctrl::stall(2).wr(0));
                } else {
                    a.shf_l_imm(0, 0, 5, Ctrl::alu_stall()); // (t & 1) * 32
                    a.imad_imm(0, 25, 4, 0, Ctrl::alu_stall()); // g*4 + (t&1)*32
                    a.imad_imm(0, 8, 256, 0, Ctrl::alu_stall()); // warp_m*256 + ...
                    a.iadd(0, 0, 11, Ctrl::alu_stall());
                    let sa_off = 0x4000 + (mi as i32) * 64 + kb_off;
                    a.lds(MemWidth::U16, 0, 0, sa_off, Ctrl::stall(2).wr(0));
                }

                // Fire 4 back-to-back OMMA.SF.16864 instructions!
                for ni in 0..4usize {
                    let acc = 28 + ((mi * 4 + ni) as u8) * 4;
                    let b_reg = 92 + (ni as u8) * 2;
                    let sb_reg = 104 + (ni as u8);
                    let mut c = Ctrl::stall(if ni == 3 { 2 } else { 1 });
                    if ni == 0 {
                        c = c.wait_bar(5).wait_bar(0);
                        if mi == 0 {
                            c = c.wait_bar(3).wait_bar(4);
                        }
                    }
                    if is_nvfp4 {
                        a.omma_sf_16864_nvfp4(acc, 100, b_reg, acc, 0, sb_reg, c);
                    } else {
                        a.omma_sf_16864_mxfp4(acc, 100, b_reg, acc, 0, sb_reg, c);
                    }
                }
            }
        }
    };

    // 4. MAIN SOFTWARE-PIPELINED K-LOOP
    let l_loop = a.new_label();
    let l_epilogue_k = a.new_label();
    a.isetp_imm(CmpOp::Eq, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_epilogue_k, Ctrl::stall(5));

    a.bind_label(l_loop);
    a.ldg(MemWidth::B128, 108, 2, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg(MemWidth::B128, 112, 14, desc_ur, 0, Ctrl::stall(1).wr(1));
    a.ldg(MemWidth::B128, 116, 4, desc_ur, 0, Ctrl::stall(1).wr(2));
    a.ldg(MemWidth::B128, 120, 22, desc_ur, 0, Ctrl::stall(2).wr(2));

    emit_k128_ommas(&mut a);

    // Load next tile's scale word (R104 / R104:105) and store prefetched A/B/S into opposite SMEM stage
    a.ldg(scale_width, 104, 6, desc_ur, 0, Ctrl::stall(2).wr(3));
    a.iadd(0, 12, 10, Ctrl::stall(1).wait_bar(0));
    a.iadd(27, 13, 10, Ctrl::alu_stall());
    a.sts(MemWidth::B128, 0, 108, 0, Ctrl::stall(1).wait_bar(1).rd(0));
    a.sts(MemWidth::B128, 0, 112, 4096, Ctrl::stall(1).rd(0));
    a.sts(MemWidth::B128, 0, 116, 8192, Ctrl::stall(1).wait_bar(2).rd(0));
    a.sts(MemWidth::B128, 0, 120, 12288, Ctrl::stall(1).rd(0));
    a.sts(scale_width, 27, 104, 0, Ctrl::stall(2).wait_bar(3).rd(0));
    // Advance pointers AFTER wait_bar(1..3) and wait_bar(0) for STS read completion!
    a.iadd64_imm(2, 2, 64, Ctrl::stall(1).wait_bar(0));
    a.iadd64_imm(14, 14, 64, Ctrl::stall(1));
    a.iadd64_imm(4, 4, 64, Ctrl::stall(1));
    a.iadd64_imm(22, 22, 64, Ctrl::stall(1));
    a.iadd64_imm(6, 6, scale_bytes_per_tile, Ctrl::addr_stall());
    a.bar_sync(Ctrl::stall(5));

    // Flip stage bases (`^= stage_stride`), decrement k_iters_rem
    a.lop3_imm(10, 10, stage_stride as u32, RZ, 0x3C, Ctrl::stall(1));
    a.lop3_imm(11, 11, stage_stride as u32, RZ, 0x3C, Ctrl::stall(1));
    a.iadd_imm(9, 9, -1, Ctrl::alu_stall());
    a.isetp_imm(CmpOp::Ne, false, 0, 9, 0, Ctrl::pred_stall());
    a.bra_p(Pred::P(0), l_loop, Ctrl::stall(5));

    // 5. FINAL K-TILE DRAIN
    a.bind_label(l_epilogue_k);
    emit_k128_ommas(&mut a);
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));
    a.nop(Ctrl::stall(11));

    // 6. EPILOGUE: Store C[M, N] f32 (`p_c` at +0x20, `N` at +0x2c -> R9; warp_m is in R8!)
    a.ldc64(2, SM120_CBUF0_PARAM_BASE + 32, Ctrl::stall(1).wr(1)); // p_c
    a.ldc(9, SM120_CBUF0_PARAM_BASE + 44, Ctrl::stall(1).wr(1)); // N
    if is_nvfp4 {
        a.ldc(15, SM120_CBUF0_PARAM_BASE + 52, Ctrl::stall(1).wr(1)); // alpha: f32
    }
    a.s2r(0, SReg::CtaIdY, Ctrl::stall(1).wr(2)); // cta_m
    a.s2r(27, SReg::CtaIdX, Ctrl::stall(2).wr(2)); // cta_n

    a.imad_imm(12, 0, 128, 25, Ctrl::alu_stall().wait_bar(2));
    a.imad_imm(12, 8, 64, 12, Ctrl::alu_stall()); // warp_m is in R8
    a.imad_imm(13, 27, 128, RZ, Ctrl::alu_stall());
    a.imad_imm(13, 24, 32, 13, Ctrl::alu_stall());
    a.imad_imm(13, 26, 2, 13, Ctrl::alu_stall());

    a.shf_l_imm(14, 9, 2, Ctrl::alu_stall().wait_bar(1)); // N * 4
    if is_nvfp4 {
        for r in 28..92u8 {
            a.fmul(r, r, 15, Ctrl::stall(if r == 91 { 4 } else { 1 }));
        }
    }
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

    GeneratedKernelSm120 {
        name: if is_nvfp4 {
            "omma_gemm_128x128x128_nvfp4_sm120"
        } else {
            "omma_gemm_128x128x128_mxfp4_sm120"
        }
        .into(),
        code: a.finish(),
        regs: 128,
        barriers: 1,
        smem_bytes: (stage_stride * 2) as u32,
        block_x: 256,
    }
}

/// Decode a 4-bit IEEE MXFP4 (`E2M1`) nibble to exact `f32`:
/// magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, sign bit = bit 3.
#[inline]
pub fn decode_e2m1(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nibble & 7) as usize];
    if (nibble & 8) != 0 { -v } else { v }
}

/// Decode an 8-bit `UE8M0` power-of-two block scale (`2^(e - 127)`, `0xFF` = NaN).
#[inline]
pub fn decode_ue8m0(exp: u8) -> f32 {
    if exp == 0xFF {
        return f32::NAN;
    }
    f32::from_bits((exp as u32) << 23)
}

/// List every Blackwell `sm_120a` GEMM & diagnostic kernel for static auditing (`--audit-sass-sm120`).
pub fn all_sm120_gemm_kernels() -> Vec<GeneratedKernelSm120> {
    vec![
        emit_smoke_write_tid_sm120(),
        emit_imma_16x8x32_s8_sm120(),
        emit_omma_16x8x64_mxfp4_sm120(),
        emit_gemm_128x128_sm120(Sm120GemmKind::ImmaS8),
        emit_gemm_128x128_sm120(Sm120GemmKind::HmmaF16),
        emit_gemm_128x128_sm120(Sm120GemmKind::HmmaBf16),
        emit_gemm_128x128_sm120(Sm120GemmKind::QmmaFp8E4M3),
        emit_omma_gemm_128x128x128_mxfp4_sm120(),
        emit_omma_gemm_128x128x128_nvfp4_sm120(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm120::audit_kernel_sm120;

    #[test]
    fn test_all_sm120_gemm_kernels_pass_static_audit() {
        for k in all_sm120_gemm_kernels() {
            let rep = audit_kernel_sm120(&k);
            assert!(
                rep.ok(),
                "sm_120a audit FAILED for {}: {:?}",
                k.name,
                rep.violations
            );
        }
        let imma = audit_kernel_sm120(&emit_gemm_128x128_sm120(Sm120GemmKind::ImmaS8));
        assert_eq!(imma.imma_count, 64); // 32 in main loop + 32 in drain
        let omma = audit_kernel_sm120(&emit_omma_gemm_128x128x128_mxfp4_sm120());
        assert_eq!(omma.omma_count, 64); // 32 in main loop + 32 in drain
        let nvfp4 = audit_kernel_sm120(&emit_omma_gemm_128x128x128_nvfp4_sm120());
        assert_eq!(nvfp4.omma_count, 64);
        let qmma = audit_kernel_sm120(&emit_gemm_128x128_sm120(Sm120GemmKind::QmmaFp8E4M3));
        assert_eq!(qmma.qmma_count, 64);
        let hmma = audit_kernel_sm120(&emit_gemm_128x128_sm120(Sm120GemmKind::HmmaF16));
        assert_eq!(hmma.hmma_count, 64);
    }
}
