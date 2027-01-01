//! Maxwell (`sm_50` GM107/GM108 / `sm_52` GM200/GM204/GM206) Queue Meta Data v01_07
//! (`NVB0C0_QMDV01_07` / `NVB1C0_QMDV01_07`).
//!
//! Every bitfield coordinate is verified 1:1 against NVIDIA official `open-gpu-doc`
//! headers `clb0c0qmd.h` (`MAXWELL_COMPUTE_A = 0xB0C0`) and `clb1c0qmd.h`
//! (`MAXWELL_COMPUTE_B = 0xB1C0`).
//!
//! Exact differences between `NVB0C0_QMDV01_07` (`sm_50`) and `NVB1C0_QMDV01_07` (`sm_52`):
//! - Bit `198`: `QMD_RESERVED_A` on `0xB0C0` (`sm_50`), `SM_GLOBAL_CACHING_ENABLE` on `0xB1C0` (`sm_52`).
//! - Bit `1599`: `QMD_RESERVED_P` on `0xB0C0`, `HW_ONLY_SCG_TYPE` on `0xB1C0` (hardware-owned; leave 0).
//!
//! Key architectural differences from Pascal `QMDV02_01` (`clc0c0qmd.h` / `clc1c0qmd.h`):
//! - `QMD_VERSION [579:576] = 7`, `QMD_MAJOR_VERSION [583:580] = 1` (low byte `0x17`, not `0x21`).
//! - `QMD_GROUP_ID [197:192]` (Pascal moved it to `[133:128]`).
//! - `SEMAPHORE_RELEASE_ENABLE0 [202:202]` (Pascal moved it to `[138:138]`).
//! - `DEPENDENT_QMD_POINTER [191:160]`, `SCHEDULE_ENABLE [205]`, `TYPE [206]`, `FIELD_COPY [207]`.
//! - `INVALIDATE_*` flags occupy `[255:250]` (Pascal moved them to `[191:186]`).
//! - `CTA_RASTER_DEPTH [447:432]` (Pascal widened/shifted to `[463:448]`).
//! - `L1_CONFIGURATION [671:669]`: `1=16KB`, `2=32KB`, `3=48KB`.
//! - `CONSTANT_BUFFER_ADDR_LOWER(i) [(959+i*64):(928+i*64)]`, `ADDR_UPPER(i)` 8 bits (`40-bit VA`),
//!   `INVALIDATE(i)` bit `974+i*64`, `SIZE(i) [(991+i*64):(975+i*64)]` in **bytes** (unshifted, max 64 KiB).
//! - `SHADER_LOCAL_MEMORY_LOW_SIZE [1463:1440]`, `BARRIER_COUNT [1471:1467]`,
//!   `SHADER_LOCAL_MEMORY_HIGH_SIZE [1495:1472]`, `REGISTER_COUNT [1503:1496]`,
//!   `SHADER_LOCAL_MEMORY_CRS_SIZE [1527:1504]`, `SASS_VERSION [1535:1528]`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

pub const MAXWELL_SM50_SASS_VERSION: u8 = 0x50;
pub const MAXWELL_SM52_SASS_VERSION: u8 = 0x52;

/// Maximum per-CTA static + dynamic shared memory on Maxwell (`sm_50` / `sm_52`): 48 KiB.
pub const MAXWELL_MAX_SMEM_BYTES: u32 = 49_152;

#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV01_07 {
    pub words: [u32; 64],
}

impl QmdV01_07 {
    /// Construct a fresh Maxwell `QMDV01_07` with `sass_version` (`0x50` for `0xB0C0` or `0x52` for `0xB1C0`).
    pub fn new(sass_version: u8) -> Self {
        debug_assert!(
            sass_version == MAXWELL_SM50_SASS_VERSION || sass_version == MAXWELL_SM52_SASS_VERSION,
            "unexpected Maxwell SASS_VERSION 0x{sass_version:02x}"
        );
        let mut q = Self { words: [0u32; 64] };
        // QMD version 1.7 (clb0c0qmd.h / clb1c0qmd.h)
        q.set_bits(579, 576, 7); // QMD_VERSION = 7
        q.set_bits(583, 580, 1); // QMD_MAJOR_VERSION = 1
        q.set_bits(197, 192, 0x3F); // QMD_GROUP_ID = 0x3F
        if sass_version == MAXWELL_SM52_SASS_VERSION {
            // Defined on MAXWELL_COMPUTE_B (0xB1C0) only; reserved on 0xB0C0 (sm_50).
            q.set_bits(198, 198, 1); // NVB1C0_QMDV01_07_SM_GLOBAL_CACHING_ENABLE = 1
        }
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        q.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
        // Invalidate caches before dispatch (clb0c0qmd.h MW(255:250))
        q.set_bits(250, 250, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        q.set_bits(251, 251, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        q.set_bits(252, 252, 1); // INVALIDATE_TEXTURE_DATA_CACHE
        q.set_bits(253, 253, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(254, 254, 1); // INVALIDATE_INSTRUCTION_CACHE
        q.set_bits(255, 255, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        // Maxwell SASS version (0x50 = sm_50 GM107/GM108, 0x52 = sm_52 GM200/GM204/GM206)
        q.set_bits(1535, 1528, sass_version as u64);
        q
    }

    /// Clear per-dispatch cache invalidation flags for back-to-back iterations.
    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(250, 250, 0);
        self.set_bits(251, 251, 0);
        self.set_bits(252, 252, 0);
        self.set_bits(253, 253, 0);
        self.set_bits(254, 254, 0);
        self.set_bits(255, 255, 0);
    }

    /// Toggle `INVALIDATE_SHADER_DATA_CACHE` (bit 253) while keeping I-cache and C-cache hot.
    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(253, 253, if enable { 1 } else { 0 });
    }

    /// Chain a hardware `DEPENDENT_QMD` (`NVB0C0_QMDV01_07` / `NVB1C0_QMDV01_07`).
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD VA must be 256-byte aligned");
        self.set_bits(205, 205, 1); // DEPENDENT_QMD_SCHEDULE_ENABLE = TRUE
        self.set_bits(206, 206, 1); // DEPENDENT_QMD_TYPE = GRID
        self.set_bits(207, 207, 0); // DEPENDENT_QMD_FIELD_COPY = FALSE
        self.set_bits(191, 160, next_qmd_va >> 8); // DEPENDENT_QMD_POINTER
    }

    /// Disable hardware `DEPENDENT_QMD` chaining on this QMD.
    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(205, 205, 0);
        self.set_bits(206, 206, 0);
        self.set_bits(207, 207, 0);
        self.set_bits(191, 160, 0);
    }

    /// Write `val` into inclusive bit range `[hi:lo]` across the 64-dword QMD.
    pub fn set_bits(&mut self, hi: usize, lo: usize, val: u64) {
        assert!(hi >= lo && hi < 2048);
        let width = hi - lo + 1;
        assert!(width <= 64);
        let mut remaining = width;
        let mut cur_bit = lo;
        let mut v = val;
        while remaining > 0 {
            let word_idx = cur_bit / 32;
            let bit_off = cur_bit % 32;
            let take = remaining.min(32 - bit_off);
            let mask: u32 = if take == 32 { u32::MAX } else { (1u32 << take) - 1 };
            self.words[word_idx] &= !(mask << bit_off);
            self.words[word_idx] |= ((v as u32) & mask) << bit_off;
            v >>= take;
            cur_bit += take;
            remaining -= take;
        }
    }

    pub fn set_grid(&mut self, gx: u32, gy: u16, gz: u16) {
        self.set_bits(415, 384, gx as u64); // CTA_RASTER_WIDTH
        self.set_bits(431, 416, gy as u64); // CTA_RASTER_HEIGHT
        self.set_bits(447, 432, gz as u64); // CTA_RASTER_DEPTH (clb0c0qmd.h MW(447:432))
    }

    pub fn set_block(&mut self, bx: u16, by: u16, bz: u16) {
        self.set_bits(607, 592, bx as u64); // CTA_THREAD_DIMENSION0
        self.set_bits(623, 608, by as u64); // CTA_THREAD_DIMENSION1
        self.set_bits(639, 624, bz as u64); // CTA_THREAD_DIMENSION2
    }

    /// Set the 32-bit `PROGRAM_OFFSET [287:256]` relative to `NVB0C0_SET_PROGRAM_REGION_A/B`.
    /// Must be 32-byte aligned (Dyalith enforces 4 KiB alignment per kernel).
    pub fn set_program_offset(&mut self, offset: u32) {
        assert!(offset & 0x1F == 0, "Maxwell PROGRAM_OFFSET must be >= 32-byte aligned");
        self.set_bits(287, 256, offset as u64);
    }

    /// Configure per-thread registers (`REGISTER_COUNT [1503:1496]`), barriers (`[1471:1467]`),
    /// shared memory (`[561:544]`), `L1_CONFIGURATION [671:669]`, and local memory sizes.
    pub fn set_resources(&mut self, regs: u32, barriers: u32, smem_bytes: u32, slm_bytes: u32) {
        assert!(regs <= 255, "Maxwell QMDV01_07 REGISTER_COUNT must fit in 8 bits (0..=255)");
        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        assert!(
            smem_aligned <= MAXWELL_MAX_SMEM_BYTES,
            "Maxwell per-CTA shared memory {smem_aligned} exceeds 48 KiB ({MAXWELL_MAX_SMEM_BYTES})"
        );
        self.set_bits(1503, 1496, regs as u64); // REGISTER_COUNT (word 46 [31:24])
        self.set_bits(1471, 1467, barriers.max(1).min(31) as u64); // BARRIER_COUNT (word 45 [31:27])
        let slm_aligned = (slm_bytes + 15) & !15;
        self.set_bits(1463, 1440, slm_aligned as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE (word 45 [23:0])
        self.set_bits(1495, 1472, 0); // SHADER_LOCAL_MEMORY_HIGH_SIZE (word 46 [23:0])
        self.set_bits(1527, 1504, 0x800); // SHADER_LOCAL_MEMORY_CRS_SIZE (2 KiB stack, word 47 [23:0])
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE (word 17 [17:0])
        // L1_CONFIGURATION (MW(671:669)): 1=16KB, 2=32KB, 3=48KB
        let l1_cfg = if smem_aligned > 32_768 {
            3
        } else if smem_aligned > 16_384 {
            2
        } else {
            1
        };
        self.set_bits(671, 669, l1_cfg);
    }

    /// Bind constant buffer `idx` (`0..8`) with 256-byte-aligned 40-bit GPU VA and byte size (`<= 64 KiB`).
    /// Note: `QMDV01_07_CONSTANT_BUFFER_SIZE` stores **bytes** directly in `[991:975]` (NOT shifted by 4 like Pascal!).
    pub fn set_cbuf(&mut self, idx: usize, addr: u64, size_bytes: u32) {
        assert!(idx < 8);
        assert!(addr < (1u64 << 40), "Maxwell QMDV01_07 cbuf addr must fit in 40 bits");
        assert!(addr & 0xFF == 0, "cbuf addr must be 256-byte aligned");
        let sz = (size_bytes + 0xFF) & !0xFF;
        assert!(sz <= 0x1_0000);
        self.set_bits(640 + idx, 640 + idx, 1); // CONSTANT_BUFFER_VALID(i)
        let base = 928 + idx * 64; // clb0c0qmd.h MW((959+i*64):(928+i*64))
        self.set_bits(base + 31, base, addr & 0xFFFF_FFFF); // ADDR_LOWER
        self.set_bits(base + 39, base + 32, (addr >> 32) & 0xFF); // ADDR_UPPER (8 bits)
        self.set_bits(base + 46, base + 46, 1); // INVALIDATE
        self.set_bits(base + 63, base + 47, sz as u64); // SIZE in bytes (17 bits, unshifted!)
    }

    /// Release semaphore 0 when the grid completes (40-bit VA `< 0x100_0000_0000`).
    pub fn set_release0(&mut self, addr: u64, payload: u32, four_words: bool) {
        assert!(addr < (1u64 << 40), "QMDV01_07 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(202, 202, 1); // SEMAPHORE_RELEASE_ENABLE0 (word 6 bit 10)
        self.set_bits(767, 736, addr & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER (word 23)
        self.set_bits(775, 768, (addr >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER (word 24 [7:0])
        self.set_bits(799, 799, if four_words { 0 } else { 1 }); // 0 = FOUR_WORDS, 1 = ONE_WORD
        self.set_bits(831, 800, payload as u64); // RELEASE0_PAYLOAD (word 25)
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 256) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qmd_v01_07_sm50_and_sm52_bitfields_against_open_gpu_doc() {
        assert_eq!(std::mem::size_of::<QmdV01_07>(), 256);

        let q50 = QmdV01_07::new(MAXWELL_SM50_SASS_VERSION);
        // Word 18 [583:576]: QMD_VERSION=7, QMD_MAJOR_VERSION=1 -> 0x17
        assert_eq!(q50.words[18] & 0xFF, 0x17);
        // Word 6 [198:192]: QMD_GROUP_ID=0x3F; bit 6 (global bit 198) MUST be 0 on 0xB0C0 (sm_50)!
        assert_eq!(q50.words[6] & 0x7F, 0x3F);
        // Word 47 [1535:1528]: SASS_VERSION = 0x50
        assert_eq!(q50.words[47] >> 24, 0x50);
        // Invalidate bits [255:250] in word 7 [31:26]
        assert_eq!(q50.words[7] >> 26, 0x3F);

        let mut q52 = QmdV01_07::new(MAXWELL_SM52_SASS_VERSION);
        assert_eq!(q52.words[18] & 0xFF, 0x17);
        // On 0xB1C0 (sm_52), SM_GLOBAL_CACHING_ENABLE (bit 198 -> word 6 bit 6) MUST be 1!
        assert_eq!(q52.words[6] & 0x7F, 0x7F);
        // Word 47 [1535:1528]: SASS_VERSION = 0x52
        assert_eq!(q52.words[47] >> 24, 0x52);

        q52.set_grid(128, 2, 3);
        assert_eq!(q52.words[12], 128);
        assert_eq!(q52.words[13] & 0xFFFF, 2);
        // CTA_RASTER_DEPTH is word 13 [31:16] (MW(447:432)), NOT word 14 like Pascal!
        assert_eq!(q52.words[13] >> 16, 3);
        assert_eq!(q52.words[14], 0);

        q52.set_block(256, 1, 1);
        assert_eq!(q52.words[18] >> 16, 256);
        assert_eq!(q52.words[19] & 0xFFFF, 1);
        assert_eq!(q52.words[19] >> 16, 1);

        q52.set_program_offset(0x0012_3480);
        assert_eq!(q52.words[8], 0x0012_3480);

        q52.set_resources(64, 2, 4096, 0);
        // Word 46 [31:24] = REGISTER_COUNT (MW(1503:1496))
        assert_eq!(q52.words[46] >> 24, 64);
        // Word 45 [31:27] = BARRIER_COUNT (MW(1471:1467))
        assert_eq!(q52.words[45] >> 27, 2);
        // Word 47 [23:0] = CRS_SIZE = 0x800
        assert_eq!(q52.words[47] & 0x00FF_FFFF, 0x800);
        // Word 17 [17:0] = SHARED_MEMORY_SIZE
        assert_eq!(q52.words[17] & 0x3_FFFF, 4096);
        // Word 20 [31:29] = L1_CONFIGURATION (MW(671:669)) = 1 (16KB)
        assert_eq!(q52.words[20] >> 29, 1);

        q52.set_cbuf(0, 0x10_0000_0200, 0x200);
        assert_eq!(q52.words[20] & 1, 1); // CONSTANT_BUFFER_VALID(0)
        // cbuf 0 starts at word 29 (bit 928)
        assert_eq!(q52.words[29], 0x0000_0200);
        assert_eq!(q52.words[30] & 0xFF, 0x10); // ADDR_UPPER (8 bits)
        assert_eq!((q52.words[30] >> 14) & 1, 1); // INVALIDATE (bit 974)
        assert_eq!(q52.words[30] >> 15, 0x200); // SIZE in bytes (unshifted, bits 991:975!)

        q52.set_release0(0x10_0000_1000, 99, false);
        assert_eq!((q52.words[6] >> 10) & 1, 1); // SEMAPHORE_RELEASE_ENABLE0 (bit 202)
        assert_eq!(q52.words[23], 0x0000_1000);
        assert_eq!(q52.words[24] & 0xFF, 0x10);
        assert_eq!(q52.words[24] >> 31, 1); // ONE_WORD
        assert_eq!(q52.words[25], 99);

        q52.set_dependent_qmd(0x10_0001_0000);
        assert_eq!(q52.words[5], (0x10_0001_0000u64 >> 8) as u32);
        assert_eq!((q52.words[6] >> 13) & 0x7, 0b011); // bits 205..=207
        q52.clear_dependent_qmd();
        assert_eq!(q52.words[5], 0);
        assert_eq!((q52.words[6] >> 13) & 0x7, 0);

        q52.clear_cache_invalidates();
        assert_eq!(q52.words[7] >> 26, 0);
        q52.set_invalidate_shader_data_cache(true);
        assert_eq!((q52.words[7] >> 29) & 1, 1); // bit 253
    }
}
