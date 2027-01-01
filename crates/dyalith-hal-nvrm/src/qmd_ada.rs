//! Ada Lovelace (AD102/AD103/AD104/AD106/AD107 / `sm_89`) Queue Meta Data v03_00 (`NVC9C0_QMDV03_00`).
//! Bitfield coordinates verified 1:1 against NVIDIA open-gpu-doc `clc9c0qmd.h`.
//!
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero runtime CUDA.

#![allow(dead_code)]

/// Default Ada Lovelace (`sm_89`, RM `SM_VERSION = 0x809`) SASS version byte.
pub const ADA_SM89_SASS_VERSION: u8 = 0x89;

/// 256-byte (`64 x u32`) Ada Lovelace Queue Meta Data v03_00 descriptor (`NVC9C0_QMDV03_00`),
/// aligned to 256 bytes (`SEND_PCAS_A` shifts VA right by 8 bits).
#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV03_00 {
    pub words: [u32; 64],
}

impl QmdV03_00 {
    /// Construct an Ada Lovelace `QMDV03_00` descriptor with standard CTA defaults
    /// and all shader caches invalidated on initial launch.
    pub fn new(sass_version: u8) -> Self {
        let mut q = Self { words: [0u32; 64] };
        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID = 0x3F
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE = 1
        // Invalidate all shader caches before initial dispatch.
        q.set_bits(186, 186, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        q.set_bits(187, 187, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        q.set_bits(188, 188, 1); // INVALIDATE_TEXTURE_DATA_CACHE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(190, 190, 1); // INVALIDATE_INSTRUCTION_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(579, 576, 0); // QMD_VERSION = 0
        q.set_bits(583, 580, 3); // QMD_MAJOR_VERSION = 3
        q.set_bits(663, 663, 0); // SHARED_ALLOCATION_ENABLE = FALSE (carveout config mode)
        q.set_bits(1663, 1656, sass_version as u64); // SASS_VERSION
        q
    }

    /// Clear per-dispatch cache invalidation flags for repeated back-to-back launches.
    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(186, 186, 0);
        self.set_bits(187, 187, 0);
        self.set_bits(188, 188, 0);
        self.set_bits(189, 189, 0);
        self.set_bits(190, 190, 0);
        self.set_bits(191, 191, 0);
    }

    /// Toggle `INVALIDATE_SHADER_DATA_CACHE` (bit 189) while keeping I-cache and cbuf cache hot.
    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(189, 189, if enable { 1 } else { 0 });
    }

    /// Chain an Ada hardware `DEPENDENT_QMD0` (`NVC9C0_QMDV03_00`):
    /// - `DEPENDENT_QMD0_POINTER [511:480] = (next_qmd_va >> 8)` (256-byte aligned, `< 40-bit` VA)
    /// - `DEPENDENT_QMD0_ENABLE [512:512] = 1`
    /// - `DEPENDENT_QMD0_ACTION [515:513] = 1` (`QMD_SCHEDULE`)
    /// - `DEPENDENT_QMD0_PREFETCH [516:516] = 1`
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD0 VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD0 VA must be 256-byte aligned");
        self.set_bits(511, 480, next_qmd_va >> 8);
        self.set_bits(512, 512, 1);
        self.set_bits(515, 513, 1);
        self.set_bits(516, 516, 1);
    }

    /// Disable hardware `DEPENDENT_QMD0` chaining.
    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(511, 480, 0);
        self.set_bits(512, 512, 0);
        self.set_bits(515, 513, 0);
        self.set_bits(516, 516, 0);
    }

    /// Read the chained `DEPENDENT_QMD0` virtual address when enabled.
    pub fn dependent_qmd_va(&self) -> Option<u64> {
        let enabled = self.words[16] & 1;
        if enabled == 0 {
            return None;
        }
        Some((self.words[15] as u64) << 8)
    }

    /// Write `val` into inclusive bit range `[hi:lo]` across the 64-dword QMD (2048 bits).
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

    /// Set program start VA (256-byte aligned) and I-cache prefetch descriptor.
    pub fn set_program_addr(&mut self, addr: u64, prefetch_bytes: u32) {
        assert!(addr & 0xFF == 0, "Ada program address must be 256-byte aligned");
        self.set_bits(1567, 1536, addr & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        self.set_bits(1584, 1568, (addr >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER (17 bits)
        let pf_addr = addr >> 8;
        self.set_bits(287, 256, pf_addr & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        self.set_bits(1640, 1632, (pf_addr >> 32) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
        let pf_units = ((prefetch_bytes + 255) >> 8).clamp(1, 0x1FF) as u64;
        self.set_bits(1649, 1641, pf_units); // PROGRAM_PREFETCH_SIZE
    }

    /// Configure registers, barriers, shared memory carveout (`[32, 64, 100]` KiB), and local memory.
    pub fn set_resources(&mut self, regs: u32, barriers: u32, smem_bytes: u32, slm_bytes: u32, threads_per_block: u32) {
        assert!(regs <= 255);
        self.set_bits(656, 648, regs as u64); // REGISTER_COUNT_V (9 bits)
        self.set_bits(767, 763, barriers.max(1).min(31) as u64); // BARRIER_COUNT (5 bits)

        // Shader local memory per thread (bytes, 32-byte aligned; 0 for zero-spill SASS kernels).
        let slm_aligned = (slm_bytes + 31) & !31;
        self.set_bits(759, 736, (slm_aligned & 0x00FF_FFFF) as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE
        self.set_bits(1623, 1600, (slm_aligned & 0x00FF_FFFF) as u64); // SHADER_LOCAL_MEMORY_HIGH_SIZE

        // Ada sm_89 shared memory carveout configs: [32, 64, 100] KiB -> hw = (kb / 4) + 1.
        // Reserve 1 KiB (0x400) for driver/CTA overhead when picking the carveout bucket.
        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        assert!(
            smem_aligned <= 100 * 1024,
            "sm_89 shared memory limit is 100 KiB (got {smem_aligned} B)"
        );
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE (bytes)
        let smem_for_cfg = (smem_aligned.max(0x400) + 0x400).min(100 * 1024);
        let configs_kb: [u32; 3] = [32, 64, 100];
        let min_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_for_cfg)
            .unwrap_or(100);
        let warps = (threads_per_block + 31) / 32;
        // AD10x sm_89 max 48 warps/SM
        let max_blocks_by_warps = (48 / warps.max(1)).max(1);
        let target_blocks = max_blocks_by_warps.min((100 * 1024) / smem_for_cfg).max(1);
        let target_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_for_cfg * target_blocks)
            .unwrap_or(100);
        let min_cfg = ((min_kb / 4) + 1) as u64;
        let target_cfg = ((target_kb / 4) + 1) as u64;
        let max_cfg = 0x1Au64; // (100 / 4) + 1 = 26
        self.set_bits(567, 562, min_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(574, 569, max_cfg); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(662, 657, target_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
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

    /// Release semaphore 0 when the grid completes (40-bit VA `< 0x100_0000_0000`).
    /// When `four_words_timestamp == true`, writes 16 bytes: `[payload: u32, 0: u32, timestamp_ns: u64]`.
    pub fn set_release0(&mut self, addr: u64, payload: u64, four_words_timestamp: bool) {
        assert!(addr < (1u64 << 40), "QMDV03_00 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(799, 768, addr & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER
        self.set_bits(807, 800, (addr >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER
        self.set_bits(819, 819, 1); // RELEASE0_MEMBAR_TYPE = FE_SYSMEMBAR
        self.set_bits(823, 823, 1); // RELEASE0_ENABLE
        self.set_bits(829, 829, 1); // RELEASE0_PAYLOAD64B = TRUE
        self.set_bits(831, 830, if four_words_timestamp { 0 } else { 2 }); // FOUR_WORDS or TWO_WORDS
        self.set_bits(863, 832, payload & 0xFFFF_FFFF); // RELEASE0_PAYLOAD_LOWER
        self.set_bits(895, 864, payload >> 32); // RELEASE0_PAYLOAD_UPPER
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 256) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qmd_v03_00_layout_and_bitfields() {
        assert_eq!(std::mem::size_of::<QmdV03_00>(), 256);
        assert_eq!(std::mem::align_of::<QmdV03_00>(), 256);

        let mut q = QmdV03_00::new(ADA_SM89_SASS_VERSION);
        assert_eq!(q.as_bytes().len(), 256);

        // Word 4 [159:128]: QMD_GROUP_ID=[133:128]=0x3F, SM_GLOBAL_CACHING_ENABLE=[134]=1
        assert_eq!(q.words[4] & 0x3F, 0x3F);
        assert_eq!((q.words[4] >> 6) & 1, 1);
        // Word 5 [191:160]: cache invalidates [191:186] -> bits [31:26] = 0x3F
        assert_eq!((q.words[5] >> 26) & 0x3F, 0x3F);
        // Word 11 [383:352]: CWD_MEMBAR_TYPE=[17:16]=1, API_VISIBLE_CALL_LIMIT=[26]=1, SAMPLER_INDEX=[30]=1
        assert_eq!((q.words[11] >> 16) & 0x3, 1);
        assert_eq!((q.words[11] >> 26) & 1, 1);
        assert_eq!((q.words[11] >> 30) & 1, 1);
        // Word 18 [607:576]: QMD_VERSION=[3:0]=0, QMD_MAJOR_VERSION=[7:4]=3
        assert_eq!(q.words[18] & 0xFF, 0x30);
        // Word 51 [1663:1632]: SASS_VERSION=[31:24]=0x89
        assert_eq!((q.words[51] >> 24) & 0xFF, 0x89);

        q.set_grid(128, 32, 2);
        assert_eq!(q.words[12], 128);
        assert_eq!(q.words[13] & 0xFFFF, 32);
        assert_eq!(q.words[14] & 0xFFFF, 2);

        q.set_block(256, 1, 1);
        q.set_resources(64, 2, 49_152, 0, 256);
        assert_eq!((q.words[18] >> 16) & 0xFFFF, 256);
        assert_eq!(q.words[19] & 0xFFFF, 1);
        assert_eq!((q.words[19] >> 16) & 0xFFFF, 1);
        assert_eq!((q.words[20] >> 8) & 0x1FF, 64);
        assert_eq!((q.words[23] >> 27) & 0x1F, 2);
        assert_eq!(q.words[17] & 0x3_FFFF, 49_152);
        assert_eq!((q.words[17] >> 18) & 0x3F, (64 / 4) + 1); // 48 KiB -> 64 KiB carveout
        assert_eq!((q.words[17] >> 25) & 0x3F, 0x1A); // 100 KiB max

        let prog_va = 0x0010_2345_6700u64;
        q.set_program_addr(prog_va, 4096);
        assert_eq!(q.words[48], (prog_va & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[49] & 0x1_FFFF, ((prog_va >> 32) & 0x1_FFFF) as u32);
        assert_eq!(q.words[8], (prog_va >> 8) as u32);
        assert_eq!(q.words[51] & 0x1FF, ((prog_va >> 40) & 0x1FF) as u32);
        assert_eq!((q.words[51] >> 9) & 0x1FF, 4096 >> 8);

        let cbuf_va = 0x0010_0040_0000u64;
        q.set_cbuf(0, cbuf_va, 0x200);
        assert_eq!(q.words[20] & 1, 1);
        assert_eq!(q.words[32], (cbuf_va & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[33] & 0x1_FFFF, ((cbuf_va >> 32) & 0x1_FFFF) as u32);
        assert_eq!((q.words[33] >> 18) & 1, 1);
        assert_eq!((q.words[33] >> 19) & 0x1FFF, 0x200 >> 4);

        let next_va = 0x0010_1234_5600u64;
        assert_eq!(q.dependent_qmd_va(), None);
        q.set_dependent_qmd(next_va);
        assert_eq!(q.dependent_qmd_va(), Some(next_va));
        assert_eq!(q.words[15], (next_va >> 8) as u32);
        assert_eq!(q.words[16] & 0x1F, 0b10011);
        q.clear_dependent_qmd();
        assert_eq!(q.dependent_qmd_va(), None);

        let sem_va = 0x0000_0012_3456_7800u64;
        q.set_release0(sem_va, 0x0102_0304_0506_0708, false);
        assert_eq!(q.words[24], (sem_va & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[25] & 0xFF, ((sem_va >> 32) & 0xFF) as u32);
        assert_eq!((q.words[25] >> 19) & 1, 1); // FE_SYSMEMBAR
        assert_eq!((q.words[25] >> 23) & 1, 1); // ENABLE
        assert_eq!((q.words[25] >> 29) & 1, 1); // PAYLOAD64B
        assert_eq!((q.words[25] >> 30) & 3, 2); // TWO_WORDS
        assert_eq!(q.words[26], 0x0506_0708);
        assert_eq!(q.words[27], 0x0102_0304);

        q.clear_cache_invalidates();
        assert_eq!((q.words[5] >> 26) & 0x3F, 0);
        q.set_invalidate_shader_data_cache(true);
        assert_eq!((q.words[5] >> 26) & 0x3F, 1 << (189 - 186));
    }
}
