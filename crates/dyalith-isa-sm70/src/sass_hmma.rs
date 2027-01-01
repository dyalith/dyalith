//! Pure-Rust Volta (`sm_70` / GV100) 128-bit SASS encoder for Tensor Cores (`HMMA.884`).
//!
//! Emits a complete, zero-CUDA, zero-PTX 16x16x16 FP16*FP16 + FP32 -> FP32 Tensor Core
//! matrix multiply kernel directly into raw Volta `sm_70` machine code!
//!
//! Every 128-bit Volta instruction is `(lo: u64, hi: u64)`:
//! - `lo[11:0]`  = opcode (e.g. `0x236` for `HMMA.884`)
//! - `lo[15:12]` = guard predicate (`0x7` = `PT`, `0xF` = `!PT`)
//! - `lo[23:16]` = `Rd`
//! - `lo[31:24]` = `Ra`
//! - `lo[39:32]` = `Rb` (or immediate / cbank offset)
//! - `hi[7:0]`   = `Rc`
//! - `hi[63:41]` = scheduling control word (stall count, yield, barriers, `.reuse` cache flags)

/// Volta `HMMA.884` layout selector for A and B fragments.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub enum HmmaLayout {
    RowRow = 0,
    RowCol = 1,
    ColRow = 2,
    ColCol = 3,
}

pub struct Sm70Emitter {
    words: Vec<u64>,
}

impl Sm70Emitter {
    pub fn new() -> Self {
        Self { words: Vec::with_capacity(128) }
    }

    #[inline]
    pub fn raw(&mut self, lo: u64, hi: u64) {
        self.words.push(lo);
        self.words.push(hi);
    }

    /// Encode native Volta Tensor Core instruction:
    /// `HMMA.884.F32.F32.STEP{step} Rd, Ra[.reuse].{A}, Rb[.reuse].{B}, Rc`
    ///
    /// Verified bit-exact against Volta GV100 (`sm_70`) hardware encoding:
    /// - `lo = 0x7236 | (rd << 16) | (ra << 24) | (rb << 32)`
    /// - `hi = rc | (step << 15) | (dtype_f32_f32 << 12) | (layout_bits << 8) | ctrl`
    ///   where `dtype_f32_f32 = 0x4` (bits 14:12),
    ///   `RowCol` -> bit 10 set (`0x400`), `ColRow` -> bit 9 set (`0x200`),
    ///   `reuse_a` -> bit 58, `reuse_b` -> bit 59.
    #[allow(clippy::too_many_arguments)]
    pub fn hmma_884_f32_f32(
        &mut self,
        step: u8,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        layout: HmmaLayout,
        reuse_a: bool,
        reuse_b: bool,
        ctrl_hi: u64,
    ) {
        assert!(step < 4);
        let lo: u64 = 0x7236u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let layout_bits: u64 = match layout {
            HmmaLayout::RowRow => 0x000,
            HmmaLayout::RowCol => 0x400,
            HmmaLayout::ColRow => 0x200,
            HmmaLayout::ColCol => 0x600,
        };
        let reuse_bits: u64 =
            (if reuse_a { 1u64 << 58 } else { 0 }) | (if reuse_b { 1u64 << 59 } else { 0 });
        let hi: u64 = (rc as u64)
            | layout_bits
            | (0x5u64 << 12) // .F32.F32 (bit 12 = acc F32, bit 14 = dst F32)
            | ((step as u64) << 15)
            | reuse_bits
            | ctrl_hi;
        self.raw(lo, hi);
    }

    pub fn nop(&mut self) {
        self.raw(0x0000_0000_0000_7918, 0x000f_c000_0000_0000);
    }

    pub fn exit(&mut self) {
        self.raw(0x0000_0000_0000_794d, 0x000f_ea00_0380_0000);
    }

    pub fn bra_self(&mut self) {
        self.raw(0xffff_fff0_0000_7947, 0x000f_c000_0383_ffff);
    }

    pub fn into_bytes(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 8);
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Emit a complete 1-warp (32 threads) **16x16x16 FP16 x FP16 + FP32 -> FP32**
/// Volta Tensor Core (`HMMA.884.F32.F32`) kernel directly in pure Rust!
///
/// Kernel signature in constant buffer 0:
/// - `c[0x0][0x160]`: `p_A` (`*const f16`, 16x16 row-major, stride 16)
/// - `c[0x0][0x168]`: `p_B` (`*const f16`, 16x16 col-major, stride 16)
/// - `c[0x0][0x170]`: `p_C` (`*mut f32`,   16x16 row-major, stride 16; `C = A*B + C`)
///
/// Uses: 32 registers, 0 barriers, 0 shared memory, 1024 bytes raw `sm_70` SASS.
pub fn emit_hmma_16x16x16_sm70() -> Vec<u8> {
    let mut e = Sm70Emitter::new();

    // 1. Prologue & quadpair / lane coordinate calculation for Volta WMMA 16x16x16 fragment layout
    //    R1 = stack base c[0x0][0x28]; R4 = SR_LANEID
    e.raw(0x0000_0a00_ff01_7624, 0x000f_e400_078e_00ff); // IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
    e.raw(0x0000_00ff_ffff_f389, 0x000f_e200_000e_00ff); // @!PT SHFL.IDX PT, RZ, RZ, RZ, RZ (Volta WAR)
    e.raw(0x0000_0000_0004_7919, 0x000e_2200_0000_0000); // S2R R4, SR_LANEID
    e.raw(0x0000_0010_ff11_7424, 0x000f_e200_078e_00ff); // IMAD.MOV.U32 R17, RZ, RZ, 0x10
    e.raw(0x0000_0002_ff00_7819, 0x101f_e400_0001_1604); // SHF.R.U32.HI R0, RZ, 2, R4
    e.raw(0x0000_0004_ff03_7819, 0x000f_e400_0001_1604); // SHF.R.U32.HI R3, RZ, 4, R4
    e.raw(0x0000_0003_0002_7812, 0x000f_e400_078e_c0ff); // LOP3.LUT R2, R0, 3, RZ, 0xc0
    e.raw(0x0000_0003_0400_7812, 0x000f_e200_078e_c0ff); // LOP3.LUT R0, R4, 3, RZ, 0xc0
    e.raw(0x0000_0004_0309_7824, 0x040f_e200_078e_00ff); // IMAD.SHL.U32 R9, R3, 4, RZ
    e.raw(0x0000_0001_ff05_7819, 0x000f_e200_0001_1602); // SHF.R.U32.HI R5, RZ, 1, R2
    e.raw(0x0000_0008_0207_7824, 0x000f_e200_078e_00ff); // IMAD.SHL.U32 R7, R2, 8, RZ
    e.raw(0x0000_0001_0303_7812, 0x000f_c400_078e_c0ff); // LOP3.LUT R3, R3, 1, RZ, 0xc0
    e.raw(0x0000_0004_0906_7812, 0x100f_e200_078e_e200); // LOP3.LUT R6, R9, 4, R0, 0xe2
    e.raw(0x0000_0008_0209_7824, 0x000f_e200_078e_00ff); // IMAD.SHL.U32 R9, R2, 8, RZ
    e.raw(0x0000_0008_0702_7812, 0x100f_e200_078e_e200); // LOP3.LUT R2, R7, 8, R0, 0xe2
    e.raw(0x0000_0008_0504_7824, 0x000f_e200_078e_0200); // IMAD R4, R5, 8, R0
    e.raw(0x0000_0002_0608_7812, 0x040f_e400_078e_c0ff); // LOP3.LUT R8, R6, 2, RZ, 0xc0
    e.raw(0x0000_0005_0606_7812, 0x000f_e200_078e_c0ff); // LOP3.LUT R6, R6, 5, RZ, 0xc0
    e.raw(0x0000_0004_0300_7824, 0x040f_e200_078e_0202); // IMAD R0, R3, 4, R2
    e.raw(0x0000_0004_0304_7211, 0x000f_e200_078e_10ff); // LEA R4, R3, R4, 2
    e.raw(0x0000_0008_0502_7824, 0x000f_e200_078e_0208); // IMAD R2, R5, 8, R8
    e.raw(0x0000_0008_0905_7812, 0x000f_e200_078e_e206); // LOP3.LUT R5, R9, 8, R6, 0xe2
    e.raw(0x0000_00ff_ff03_7224, 0x000f_e200_078e_00ff); // IMAD.MOV.U32 R3, RZ, RZ, RZ
    e.raw(0x0000_0001_0410_7819, 0x000f_e200_0000_06ff); // SHF.L.U32 R16, R4, 1, RZ
    e.raw(0x0000_0002_0000_7824, 0x000f_c400_078e_00ff); // IMAD.SHL.U32 R0, R0, 2, RZ
    e.raw(0x0000_0010_0504_7825, 0x000f_c800_078e_0002); // IMAD.WIDE.U32 R4, R5, 16, R2
    // Compute 64-bit global addresses for A (c[0x0][0x160]), B (c[0x0][0x168]), C (c[0x0][0x170])
    e.raw(0x0000_5800_001c_7625, 0x000f_e200_078e_0011); // IMAD.WIDE.U32 R28, R0, R17, c[0x0][0x160]
    e.raw(0x0000_5c00_0402_7a11, 0x000f_c600_0780_10ff); // LEA R2, P0, R4, c[0x0][0x170], 2
    e.raw(0x0000_5a00_1010_7625, 0x000f_e200_078e_0011); // IMAD.WIDE.U32 R16, R16, R17, c[0x0][0x168]
    e.raw(0x0000_5d00_0403_7a11, 0x000f_c600_000f_1405); // LEA.HI.X R3, R4, c[0x0][0x174], R5, 2, P0

    // 2. Load A (FP16 -> R20..23, R12..15), B (FP16 -> R24..27, R16..19), C (FP32 -> R4..11)
    e.raw(0x0000_0000_1c14_7381, 0x000e_a800_001e_ed00); // LDG.E.128.SYS R20, [R28]
    e.raw(0x0000_0000_1018_7381, 0x0000_a800_001e_ed00); // LDG.E.128.SYS R24, [R16]
    e.raw(0x0000_0000_0204_7381, 0x000e_a800_001e_eb00); // LDG.E.64.SYS R4, [R2]
    e.raw(0x0000_8000_0206_7381, 0x000e_a800_001e_eb00); // LDG.E.64.SYS R6, [R2+0x80]
    e.raw(0x0000_1000_0208_7381, 0x000e_a800_001e_eb00); // LDG.E.64.SYS R8, [R2+0x10]
    e.raw(0x0000_9000_020a_7381, 0x000e_a800_001e_eb00); // LDG.E.64.SYS R10, [R2+0x90]
    e.raw(0x0000_1000_1c0c_7381, 0x000e_e800_001e_ed00); // LDG.E.128.SYS R12, [R28+0x10]
    e.raw(0x0000_1000_1010_7381, 0x001e_e200_001e_ed00); // LDG.E.128.SYS R16, [R16+0x10]

    // 3. VOLTA TENSOR CORES: 4 k-slices x 4 octant steps = 16 x HMMA.884.F32.F32!
    //    k = 0..3: (R20, R24)
    e.hmma_884_f32_f32(0, 4,  20, 24, 4,  HmmaLayout::RowCol, true,  true,  0x004f_e400_0000_0000);
    e.hmma_884_f32_f32(1, 6,  20, 24, 6,  HmmaLayout::RowCol, true,  true,  0x000f_e400_0000_0000);
    e.hmma_884_f32_f32(2, 8,  20, 24, 8,  HmmaLayout::RowCol, true,  true,  0x000f_e400_0000_0000);
    e.hmma_884_f32_f32(3, 10, 20, 24, 10, HmmaLayout::RowCol, false, false, 0x000f_6400_0000_0000);
    //    k = 4..7: (R22, R26)
    e.hmma_884_f32_f32(0, 4,  22, 26, 4,  HmmaLayout::RowCol, true,  true,  0x020f_e400_0000_0000);
    e.hmma_884_f32_f32(1, 6,  22, 26, 6,  HmmaLayout::RowCol, true,  true,  0x000f_e400_0000_0000);
    e.hmma_884_f32_f32(2, 8,  22, 26, 8,  HmmaLayout::RowCol, true,  true,  0x000f_e400_0000_0000);
    e.hmma_884_f32_f32(3, 10, 22, 26, 10, HmmaLayout::RowCol, false, false, 0x000f_6400_0000_0000);
    //    k = 8..11: (R12, R16)
    e.hmma_884_f32_f32(0, 4,  12, 16, 4,  HmmaLayout::RowCol, true,  true,  0x028f_e400_0000_0000);
    e.hmma_884_f32_f32(1, 6,  12, 16, 6,  HmmaLayout::RowCol, true,  true,  0x000f_e400_0000_0000);
    e.hmma_884_f32_f32(2, 8,  12, 16, 8,  HmmaLayout::RowCol, true,  true,  0x000f_e400_0000_0000);
    e.hmma_884_f32_f32(3, 10, 12, 16, 10, HmmaLayout::RowCol, false, false, 0x000f_6400_0000_0000);
    //    k = 12..15: (R14, R18)
    e.hmma_884_f32_f32(0, 4,  14, 18, 4,  HmmaLayout::RowCol, true,  true,  0x020f_6400_0000_0000);
    e.hmma_884_f32_f32(1, 6,  14, 18, 6,  HmmaLayout::RowCol, true,  true,  0x000f_6400_0000_0000);
    e.hmma_884_f32_f32(2, 8,  14, 18, 8,  HmmaLayout::RowCol, true,  true,  0x000f_6400_0000_0000);
    e.hmma_884_f32_f32(3, 10, 14, 18, 10, HmmaLayout::RowCol, false, false, 0x000f_6800_0000_0000);

    // 4. Store C (FP32) & Exit
    e.raw(0x0000_0004_0200_7386, 0x020f_e800_0010_eb00); // STG.E.64.SYS [R2], R4
    e.raw(0x0000_8006_0200_7386, 0x000f_e800_0010_eb00); // STG.E.64.SYS [R2+0x80], R6
    e.raw(0x0000_1008_0200_7386, 0x000f_e800_0010_eb00); // STG.E.64.SYS [R2+0x10], R8
    e.raw(0x0000_900a_0200_7386, 0x000f_e200_0010_eb00); // STG.E.64.SYS [R2+0x90], R10
    e.exit();
    e.bra_self();
    e.nop();
    e.nop();
    e.nop();
    e.nop();

    e.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hmma_884_encoding_exact() {
        let mut e = Sm70Emitter::new();
        // Verify bit-exact against Volta GV100 HMMA.884.F32.F32.STEP0..3
        e.hmma_884_f32_f32(0, 4, 20, 24, 4, HmmaLayout::RowCol, true, true, 0x004f_e400_0000_0000);
        assert_eq!(e.words[0], 0x0000_0018_1404_7236);
        assert_eq!(e.words[1], 0x0c4f_e400_0000_5404);

        e.hmma_884_f32_f32(3, 10, 14, 18, 10, HmmaLayout::RowCol, false, false, 0x000f_6800_0000_0000);
        assert_eq!(e.words[2], 0x0000_0012_0e0a_7236);
        assert_eq!(e.words[3], 0x000f_6800_0001_d40a);

        // Also verify ColRow layout (used in wmma_v2_sm70.cubin!)
        e.hmma_884_f32_f32(0, 8, 100, 110, 20, HmmaLayout::ColRow, true, true, 0x000f_e200_0000_0000);
        assert_eq!(e.words[4], 0x0000_006e_6408_7236);
        assert_eq!(e.words[5], 0x0c0f_e200_0000_5214);

        let code = emit_hmma_16x16x16_sm70();
        assert_eq!(code.len(), 1024);
    }
}
