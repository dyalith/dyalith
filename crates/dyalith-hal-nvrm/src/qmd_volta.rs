//! Volta (GV100 / sm_70) Queue Meta Data v02_02 (`NVC3C0_QMDV02_02`).
//! Bitfield coordinates verified 1:1 against `clc3c0qmd.h` and Mesa NAK `qmd.rs`.

#![allow(dead_code)]

#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV02_02 {
    pub words: [u32; 64],
}

impl QmdV02_02 {
    pub fn new() -> Self {
        let mut q = Self { words: [0u32; 64] };
        // QMD version 2.2 (Volta GV100)
        q.set_bits(579, 576, 2); // QMD_VERSION = 2
        q.set_bits(583, 580, 2); // QMD_MAJOR_VERSION = 2
        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID = 0x3F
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
        // Volta sm_70 SASS version
        q.set_bits(1023, 1016, 0x70); // SASS_VERSION = 0x70
        q
    }

    /// Clear per-dispatch cache invalidation flags (for back-to-back repeated timed iterations
    /// after caches were already invalidated once before the timer started).
    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(186, 186, 0);
        self.set_bits(187, 187, 0);
        self.set_bits(188, 188, 0);
        self.set_bits(189, 189, 0);
        self.set_bits(190, 190, 0);
        self.set_bits(191, 191, 0);
    }

    /// Toggle `INVALIDATE_SHADER_DATA_CACHE` (bit 189) while keeping L0 I-cache and L1 constant cache hot.
    /// Used on chained `DEPENDENT_QMD` consumers so `LDG.E.CONSTANT` sees fresh producer writes without PBDMA WFI.
    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(189, 189, if enable { 1 } else { 0 });
    }

    /// Chain a Volta hardware `DEPENDENT_QMD` (`NVC3C0_QMDV02_02`, verified 1:1 against `clc3c0qmd.h`):
    /// - `DEPENDENT_QMD_SCHEDULE_ENABLE [141:141] = 1`
    /// - `DEPENDENT_QMD_TYPE [142:142] = 1` (`GRID`)
    /// - `DEPENDENT_QMD_FIELD_COPY [143:143] = 0` (`FALSE`)
    /// - `DEPENDENT_QMD_POINTER [511:480] = (next_qmd_va >> 8)` (256-byte aligned, `< 40-bit` VA)
    /// CWD launches `next_qmd_va` directly on grid completion without a pushbuffer `WFI + SEND_PCAS` roundtrip!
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

    /// Inspect the chained `DEPENDENT_QMD` virtual address (if enabled).
    pub fn dependent_qmd_va(&self) -> Option<u64> {
        let enabled = (self.words[4] >> (141 - 128)) & 1;
        if enabled == 0 {
            return None;
        }
        Some((self.words[15] as u64) << 8)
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

    pub fn set_program_addr(&mut self, addr: u64) {
        assert!(addr & 0x7F == 0, "Volta program address must be 128-byte aligned");
        self.set_bits(1567, 1536, addr & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        self.set_bits(1584, 1568, (addr >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER (17 bits -> 49-bit VA)
    }

    pub fn set_resources(&mut self, regs: u32, barriers: u32, smem_bytes: u32, slm_bytes: u32, threads_per_block: u32) {
        assert!(regs <= 255);
        self.set_bits(656, 648, regs as u64); // REGISTER_COUNT_V (9 bits)
        self.set_bits(959, 955, barriers.max(1).min(31) as u64); // BARRIER_COUNT
        // Shader local memory per thread (keep small default if 0, aligned to 16B)
        let slm_aligned = (slm_bytes + 15) & !15;
        self.set_bits(951, 928, slm_aligned as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE
        self.set_bits(983, 960, 0); // SHADER_LOCAL_MEMORY_HIGH_SIZE
        self.set_bits(1015, 992, 0x800); // SHADER_LOCAL_MEMORY_CRS_SIZE (2 KiB call-return stack)

        // GV100 shared memory carveout configs: [8, 16, 32, 64, 96] KiB -> hw = (kb/4) + 1
        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE
        let configs_kb: [u32; 5] = [8, 16, 32, 64, 96];
        let min_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_aligned)
            .unwrap_or(96);
        let warps = (threads_per_block + 31) / 32;
        let max_blocks_by_warps = (64 / warps.max(1)).max(1);
        let target_blocks = if smem_aligned > 0 {
            max_blocks_by_warps.min((96 * 1024) / smem_aligned).max(1)
        } else {
            1
        };
        let target_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_aligned * target_blocks)
            .unwrap_or(96);
        let max_kb = 96u32;
        self.set_bits(568, 562, ((min_kb / 4) + 1) as u64); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(575, 569, ((max_kb / 4) + 1) as u64); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(663, 657, ((target_kb / 4) + 1) as u64); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    }

    pub fn set_cbuf(&mut self, idx: usize, addr: u64, size_bytes: u32) {
        assert!(idx < 8);
        assert!(addr & 0xFF == 0, "cbuf addr must be 256-byte aligned");
        let sz = (size_bytes + 0xFF) & !0xFF;
        assert!(sz <= 0x1_0000);
        self.set_bits(640 + idx, 640 + idx, 1); // CONSTANT_BUFFER_VALID(i)
        let base = 1024 + idx * 64;
        self.set_bits(base + 31, base, addr & 0xFFFF_FFFF); // ADDR_LOWER
        self.set_bits(base + 48, base + 32, (addr >> 32) & 0x1_FFFF); // ADDR_UPPER
        self.set_bits(base + 50, base + 50, 1); // INVALIDATE
        self.set_bits(base + 63, base + 51, (sz >> 4) as u64); // SIZE_SHIFTED4
    }

    /// Release semaphore 0 when the grid finishes (40-bit VA < 0x100_0000_0000).
    /// When `four_words == true`, writes 16 bytes: `[payload: u32, 0: u32, timestamp_ns: u64]`.
    pub fn set_release0(&mut self, addr: u64, payload: u32, four_words: bool) {
        assert!(addr < (1u64 << 40), "QMDV02_02 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(138, 138, 1); // SEMAPHORE_RELEASE_ENABLE0
        self.set_bits(767, 736, addr & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER
        self.set_bits(775, 768, (addr >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER (8 bits -> 40-bit VA)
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
    fn test_qmd_v02_02_layout() {
        let mut q = QmdV02_02::new();
        assert_eq!(std::mem::size_of::<QmdV02_02>(), 256);
        // Word 18: bits 576..607 -> QMD_VERSION=2 (bits 0..3), QMD_MAJOR_VERSION=2 (bits 4..7)
        assert_eq!(q.words[18] & 0xFF, 0x22);
        // Word 31: bits 992..1023 -> SASS_VERSION=0x70 at bits 24..31
        assert_eq!(q.words[31] >> 24, 0x70);
        q.set_grid(18, 18, 1);
        assert_eq!(q.words[12], 18); // bits 384..415
        assert_eq!(q.words[13] & 0xFFFF, 18); // bits 416..431
        assert_eq!(q.words[14] & 0xFFFF, 1); // bits 448..463
        q.set_cbuf(0, 0x10_0000_0100, 0x200);
        assert_eq!(q.words[32], 0x0000_0100);
        assert_eq!(q.words[33] & 0x1_FFFF, 0x10);
        assert_eq!((q.words[33] >> 18) & 1, 1); // INVALIDATE
        assert_eq!(q.words[33] >> 19, 0x20); // SIZE_SHIFTED4 = 0x200 >> 4 = 0x20
    }

    #[test]
    fn test_qmd_v02_02_dependent_qmd_bitfields() {
        let mut q = QmdV02_02::new();
        q.clear_cache_invalidates();
        assert_eq!(q.dependent_qmd_va(), None);
        assert_eq!((q.words[5] >> (189 - 160)) & 1, 0);

        let next_va = 0x10_1234_5600u64;
        q.set_dependent_qmd(next_va);
        // Word 4 covers bits 128..159:
        //   bit 141 -> shift 13 (SCHEDULE_ENABLE=1)
        //   bit 142 -> shift 14 (TYPE=GRID=1)
        //   bit 143 -> shift 15 (FIELD_COPY=0)
        assert_eq!((q.words[4] >> 13) & 0x7, 0b011);
        // Word 15 covers bits 480..511: DEPENDENT_QMD_POINTER = next_va >> 8
        assert_eq!(q.words[15], (next_va >> 8) as u32);
        assert_eq!(q.dependent_qmd_va(), Some(next_va));

        q.set_invalidate_shader_data_cache(true);
        assert_eq!((q.words[5] >> 29) & 1, 1); // bit 189 = word 5 bit 29
        assert_eq!((q.words[5] >> 30) & 3, 0); // I-cache (190) & C-cache (191) remain HOT (0)!

        q.clear_dependent_qmd();
        assert_eq!(q.dependent_qmd_va(), None);
        assert_eq!((q.words[4] >> 13) & 0x7, 0);
        assert_eq!(q.words[15], 0);
    }
}
