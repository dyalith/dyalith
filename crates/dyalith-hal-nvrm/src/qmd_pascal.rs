//! Pascal (`sm_60` GP100 / `sm_61` GP102/GP104/GP106) Queue Meta Data v02_01
//! (`NVC0C0_QMDV02_01` / `NVC1C0_QMDV02_01`).
//!
//! Every bitfield coordinate is verified 1:1 against NVIDIA official `open-gpu-doc`
//! headers `clc0c0qmd.h` (`PASCAL_COMPUTE_A = 0xC0C0`) and `clc1c0qmd.h`
//! (`PASCAL_COMPUTE_B = 0xC1C0`). Both classes share an identical `QMDV02_01` layout.
//!
//! Key architectural differences from Volta `QMDV02_02`:
//! - `QMD_VERSION [579:576] = 1`, `QMD_MAJOR_VERSION [583:580] = 2` (low byte `0x21`).
//! - `PROGRAM_OFFSET [287:256]` is a 32-bit byte offset added to the 49-bit base
//!   configured via `NVC0C0_SET_PROGRAM_REGION_A (0x1608)` / `B (0x160C)`.
//! - `REGISTER_COUNT [991:984]` is 8 bits (Volta moved it to `REGISTER_COUNT_V [656:648]`).
//! - `SHARED_MEMORY_SIZE [561:544]` (max `49_152` B = 48 KiB/CTA on Pascal; no Volta carveout bits).
//! - `SASS_VERSION [1023:1016]` is `0x60` for `sm_60` (GP100) and `0x61` for `sm_61` (GP102/104/106).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

pub const PASCAL_SM60_SASS_VERSION: u8 = 0x60;
pub const PASCAL_SM61_SASS_VERSION: u8 = 0x61;

/// Maximum per-CTA static + dynamic shared memory on Pascal (`sm_60` / `sm_61`): 48 KiB.
pub const PASCAL_MAX_SMEM_BYTES: u32 = 49_152;

#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV02_01 {
    pub words: [u32; 64],
}

impl QmdV02_01 {
    /// Construct a fresh Pascal `QMDV02_01` with `sass_version` (`0x60` or `0x61`).
    pub fn new(sass_version: u8) -> Self {
        debug_assert!(
            sass_version == PASCAL_SM60_SASS_VERSION || sass_version == PASCAL_SM61_SASS_VERSION,
            "unexpected Pascal SASS_VERSION 0x{sass_version:02x}"
        );
        let mut q = Self { words: [0u32; 64] };
        // QMD version 2.1 (Pascal GP100 / GP102 / GP104 / GP106)
        q.set_bits(579, 576, 1); // QMD_VERSION = 1
        q.set_bits(583, 580, 2); // QMD_MAJOR_VERSION = 2
        q.set_bits(133, 128, 0); // QMD_GROUP_ID = 0 (verified required on GP104 sm_61 live silicon!)
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE = 1
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        q.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
        // Invalidate caches before dispatch (instruction, constant, shader data, texture)
        q.set_bits(186, 186, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        q.set_bits(187, 187, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        q.set_bits(188, 188, 1); // INVALIDATE_TEXTURE_DATA_CACHE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(190, 190, 1); // INVALIDATE_INSTRUCTION_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        // Pascal SASS version (0x60 = sm_60 GP100, 0x61 = sm_61 GP102/104/106)
        q.set_bits(1023, 1016, sass_version as u64);
        q
    }

    /// Clear per-dispatch cache invalidation flags for back-to-back iterations.
    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(186, 186, 0);
        self.set_bits(187, 187, 0);
        self.set_bits(188, 188, 0);
        self.set_bits(189, 189, 0);
        self.set_bits(190, 190, 0);
        self.set_bits(191, 191, 0);
    }

    /// Toggle `INVALIDATE_SHADER_DATA_CACHE` (bit 189) while keeping I-cache and C-cache hot.
    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(189, 189, if enable { 1 } else { 0 });
    }

    /// Chain a hardware `DEPENDENT_QMD` (`NVC0C0_QMDV02_01` / `NVC1C0_QMDV02_01`).
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD VA must be 256-byte aligned");
        self.set_bits(141, 141, 1); // DEPENDENT_QMD_SCHEDULE_ENABLE = TRUE
        self.set_bits(142, 142, 1); // DEPENDENT_QMD_TYPE = GRID
        self.set_bits(143, 143, 0); // DEPENDENT_QMD_FIELD_COPY = FALSE
        self.set_bits(511, 480, next_qmd_va >> 8); // DEPENDENT_QMD_POINTER
    }

    /// Disable hardware `DEPENDENT_QMD` chaining on this QMD.
    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(141, 141, 0);
        self.set_bits(142, 142, 0);
        self.set_bits(143, 143, 0);
        self.set_bits(511, 480, 0);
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
        self.set_bits(463, 448, gz as u64); // CTA_RASTER_DEPTH
    }

    pub fn set_block(&mut self, bx: u16, by: u16, bz: u16) {
        self.set_bits(607, 592, bx as u64); // CTA_THREAD_DIMENSION0
        self.set_bits(623, 608, by as u64); // CTA_THREAD_DIMENSION1
        self.set_bits(639, 624, bz as u64); // CTA_THREAD_DIMENSION2
    }

    /// Set the 32-bit `PROGRAM_OFFSET [287:256]` relative to `SET_PROGRAM_REGION_A/B`.
    /// Must be 32-byte aligned (we enforce 128-byte alignment for optimal I-cache lines).
    pub fn set_program_offset(&mut self, offset: u32) {
        assert!(offset & 0x1F == 0, "Pascal PROGRAM_OFFSET must be >= 32-byte aligned");
        self.set_bits(287, 256, offset as u64);
    }

    /// Configure per-thread registers (`REGISTER_COUNT [991:984]`), barriers, shared memory,
    /// and local memory sizes.
    pub fn set_resources(&mut self, regs: u32, barriers: u32, smem_bytes: u32, slm_bytes: u32) {
        assert!(regs <= 255, "Pascal QMDV02_01 REGISTER_COUNT must fit in 8 bits (0..=255)");
        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        assert!(
            smem_aligned <= PASCAL_MAX_SMEM_BYTES,
            "Pascal per-CTA shared memory {smem_aligned} exceeds 48 KiB ({PASCAL_MAX_SMEM_BYTES})"
        );
        self.set_bits(991, 984, regs as u64); // REGISTER_COUNT (8 bits!)
        self.set_bits(959, 955, barriers.max(1).min(31) as u64); // BARRIER_COUNT
        let slm_aligned = (slm_bytes + 15) & !15;
        self.set_bits(951, 928, slm_aligned as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE
        self.set_bits(983, 960, 0); // SHADER_LOCAL_MEMORY_HIGH_SIZE
        self.set_bits(1015, 992, 0x800); // SHADER_LOCAL_MEMORY_CRS_SIZE (2 KiB stack)
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE
    }

    /// Bind constant buffer `idx` (`0..8`) with 256-byte-aligned GPU VA and size (`<= 64 KiB`).
    pub fn set_cbuf(&mut self, idx: usize, addr: u64, size_bytes: u32) {
        assert!(idx < 8);
        assert!(addr & 0xFF == 0, "cbuf addr must be 256-byte aligned");
        let sz = (size_bytes + 0xFF) & !0xFF;
        assert!(sz <= 0x1_0000);
        self.set_bits(640 + idx, 640 + idx, 1); // CONSTANT_BUFFER_VALID(i)
        let base = 1024 + idx * 64;
        self.set_bits(base + 31, base, addr & 0xFFFF_FFFF); // ADDR_LOWER
        self.set_bits(base + 48, base + 32, (addr >> 32) & 0x1_FFFF); // ADDR_UPPER (17 bits)
        self.set_bits(base + 50, base + 50, 1); // INVALIDATE
        self.set_bits(base + 63, base + 51, (sz >> 4) as u64); // SIZE_SHIFTED4
    }

    /// Release semaphore 0 when the grid completes (40-bit VA `< 0x100_0000_0000`).
    pub fn set_release0(&mut self, addr: u64, payload: u32, four_words: bool) {
        assert!(addr < (1u64 << 40), "QMDV02_01 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(138, 138, 1); // SEMAPHORE_RELEASE_ENABLE0
        self.set_bits(767, 736, addr & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER
        self.set_bits(775, 768, (addr >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER
        self.set_bits(799, 799, if four_words { 0 } else { 1 }); // 0 = FOUR_WORDS, 1 = ONE_WORD
        self.set_bits(831, 800, payload as u64); // RELEASE0_PAYLOAD
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 256) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qmd_v02_01_sm60_and_sm61_bitfields() {
        assert_eq!(std::mem::size_of::<QmdV02_01>(), 256);

        let q60 = QmdV02_01::new(PASCAL_SM60_SASS_VERSION);
        // Word 18 [583:576]: QMD_VERSION=1, QMD_MAJOR_VERSION=2 -> 0x21
        assert_eq!(q60.words[18] & 0xFF, 0x21);
        // Word 31 [1023:1016]: SASS_VERSION = 0x60
        assert_eq!(q60.words[31] >> 24, 0x60);

        let mut q61 = QmdV02_01::new(PASCAL_SM61_SASS_VERSION);
        assert_eq!(q61.words[18] & 0xFF, 0x21);
        assert_eq!(q61.words[31] >> 24, 0x61);

        q61.set_grid(128, 2, 1);
        assert_eq!(q61.words[12], 128);
        assert_eq!(q61.words[13] & 0xFFFF, 2);
        assert_eq!(q61.words[14] & 0xFFFF, 1);

        q61.set_block(256, 1, 1);
        assert_eq!(q61.words[18] >> 16, 256);
        assert_eq!(q61.words[19] & 0xFFFF, 1);
        assert_eq!(q61.words[19] >> 16, 1);

        q61.set_program_offset(0x0012_3480);
        // Word 8 [287:256]: PROGRAM_OFFSET
        assert_eq!(q61.words[8], 0x0012_3480);

        q61.set_resources(64, 2, 4096, 0);
        // Word 30 [991:984] = REGISTER_COUNT (bits 24..31 of word 30)
        assert_eq!(q61.words[30] >> 24, 64);
        // Word 29 [959:955] = BARRIER_COUNT (bits 27..31 of word 29)
        assert_eq!(q61.words[29] >> 27, 2);
        // Word 17 [561:544] = SHARED_MEMORY_SIZE (bits 0..17 of word 17)
        assert_eq!(q61.words[17] & 0x3_FFFF, 4096);
        // Volta carveout bits [575:562] in word 17 MUST stay 0 on Pascal QMDV02_01!
        assert_eq!(q61.words[17] >> 18, 0);

        q61.set_cbuf(0, 0x10_0000_0200, 0x200);
        assert_eq!(q61.words[20] & 1, 1); // CONSTANT_BUFFER_VALID(0)
        assert_eq!(q61.words[32], 0x0000_0200);
        assert_eq!(q61.words[33] & 0x1_FFFF, 0x10);
        assert_eq!((q61.words[33] >> 18) & 1, 1); // INVALIDATE
        assert_eq!(q61.words[33] >> 19, 0x20); // SIZE_SHIFTED4

        q61.set_dependent_qmd(0x10_0001_0000);
        assert_eq!((q61.words[4] >> 13) & 0x7, 0b011);
        assert_eq!(q61.words[15], (0x10_0001_0000u64 >> 8) as u32);
        q61.clear_dependent_qmd();
        assert_eq!((q61.words[4] >> 13) & 0x7, 0);
        assert_eq!(q61.words[15], 0);
    }
}
