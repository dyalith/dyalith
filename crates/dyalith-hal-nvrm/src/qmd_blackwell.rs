//! Blackwell (GB20x / sm_120a & GB100 / sm_100a) Queue Meta Data v05_00 (`NVCEC0_QMDV05_00`).
//! Bitfield coordinates verified 1:1 against NVIDIA open-gpu-kernel-modules R615 `clcec0qmd.h`.

#![allow(dead_code)]

/// Default Blackwell consumer (`sm_120`, RM `SM_VERSION = 0xA04`) SASS version nibble encoding:
/// `((0xA04 & 0xF00) >> 4) | (0xA04 & 0xF) = 0xA4`.
pub const BLACKWELL_SM120_SASS_VERSION: u8 = 0xA4;

/// Derive the QMD `SASS_VERSION` byte from RM `NV0080_CTRL_GR_INFO_INDEX_SM_VERSION`.
#[inline]
pub const fn sm_version_to_qmd_sass_version(sm_version: u32) -> u8 {
    (((sm_version & 0xF00) >> 4) | (sm_version & 0xF)) as u8
}

/// 384-byte (`96 x u32`) Blackwell Queue Meta Data v05_00 descriptor (`NVCEC0_QMDV05_00`),
/// aligned to 256 bytes (`SEND_PCAS_A` shifts VA right by 8 bits).
#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV05_00 {
    pub words: [u32; 96],
}

impl QmdV05_00 {
    /// Construct a Blackwell `QMDV05_00` descriptor with standard CTA grid defaults
    /// and all shader caches invalidated on first launch.
    pub fn new(sass_version: u8) -> Self {
        let mut q = Self { words: [0u32; 96] };
        q.set_bits(149, 144, 0x3F); // QMD_GROUP_ID = 0x3F
        q.set_bits(153, 151, 2); // QMD_TYPE = GRID_CTA (2)
        q.set_bits(455, 448, sass_version as u64); // SASS_VERSION
        q.set_bits(456, 456, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(457, 457, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(467, 464, 0); // QMD_MINOR_VERSION = 0
        q.set_bits(471, 468, 5); // QMD_MAJOR_VERSION = 5
        // Invalidate caches before initial dispatch
        q.set_bits(472, 472, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        q.set_bits(473, 473, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        q.set_bits(474, 474, 1); // INVALIDATE_TEXTURE_DATA_CACHE
        q.set_bits(475, 475, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(476, 476, 1); // INVALIDATE_INSTRUCTION_CACHE
        q.set_bits(477, 477, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(625, 624, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
        q
    }

    /// Clear per-dispatch cache invalidation flags for back-to-back repeated iterations.
    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(472, 472, 0);
        self.set_bits(473, 473, 0);
        self.set_bits(474, 474, 0);
        self.set_bits(475, 475, 0);
        self.set_bits(476, 476, 0);
        self.set_bits(477, 477, 0);
    }

    /// Toggle `INVALIDATE_SHADER_DATA_CACHE` (bit 475) while keeping I-cache & constant cache hot.
    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(475, 475, if enable { 1 } else { 0 });
    }

    /// Chain a Blackwell hardware `DEPENDENT_QMD0` (`NVCEC0_QMDV05_00`):
    /// - `DEPENDENT_QMD0_ENABLE [336:336] = 1`
    /// - `DEPENDENT_QMD0_ACTION [339:337] = 1` (`QMD_SCHEDULE`)
    /// - `DEPENDENT_QMD0_PREFETCH [340:340] = 1`
    /// - `DEPENDENT_QMD0_POINTER [415:384] = (next_qmd_va >> 8)` (256-byte aligned, `< 40-bit` VA)
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD0 VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD0 VA must be 256-byte aligned");
        self.set_bits(336, 336, 1); // DEPENDENT_QMD0_ENABLE = TRUE
        self.set_bits(339, 337, 1); // DEPENDENT_QMD0_ACTION = QMD_SCHEDULE
        self.set_bits(340, 340, 1); // DEPENDENT_QMD0_PREFETCH = TRUE
        self.set_bits(415, 384, next_qmd_va >> 8); // DEPENDENT_QMD0_POINTER
    }

    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(336, 336, 0);
        self.set_bits(339, 337, 0);
        self.set_bits(340, 340, 0);
        self.set_bits(415, 384, 0);
    }

    pub fn dependent_qmd_va(&self) -> Option<u64> {
        let enabled = (self.words[10] >> (336 - 320)) & 1;
        if enabled == 0 {
            return None;
        }
        Some((self.words[12] as u64) << 8)
    }

    /// Write `val` into inclusive bit range `[hi:lo]` across the 96-dword QMD (3072 bits).
    pub fn set_bits(&mut self, hi: usize, lo: usize, val: u64) {
        assert!(hi >= lo && hi < 3072);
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
        self.set_bits(1279, 1248, gx as u64); // GRID_WIDTH
        self.set_bits(1295, 1280, gy as u64); // GRID_HEIGHT
        self.set_bits(1327, 1312, gz as u64); // GRID_DEPTH
    }

    pub fn set_block(&mut self, bx: u16, by: u16, bz: u16) {
        self.set_bits(1103, 1088, bx as u64); // CTA_THREAD_DIMENSION0
        self.set_bits(1119, 1104, by as u64); // CTA_THREAD_DIMENSION1
        self.set_bits(1127, 1120, bz as u64); // CTA_THREAD_DIMENSION2
    }

    /// Set program start VA (256-byte aligned) and I-cache prefetch descriptor.
    pub fn set_program_addr(&mut self, addr: u64, prefetch_bytes: u32) {
        assert!(addr & 0xFF == 0, "Blackwell program address must be 256-byte aligned");
        let addr_sh4 = addr >> 4;
        self.set_bits(1055, 1024, addr_sh4 & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER_SHIFTED4
        self.set_bits(1076, 1056, (addr_sh4 >> 32) & 0x1F_FFFF); // PROGRAM_ADDRESS_UPPER_SHIFTED4
        let pf_units = ((prefetch_bytes + 255) >> 8).clamp(1, 0x1FF) as u64;
        self.set_bits(1085, 1077, pf_units); // PROGRAM_PREFETCH_SIZE
        let pf_addr = addr >> 8;
        self.set_bits(1919, 1888, pf_addr & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        self.set_bits(1936, 1920, (pf_addr >> 32) & 0x1_FFFF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
    }

    pub fn set_resources(&mut self, regs: u32, barriers: u32, smem_bytes: u32, slm_bytes: u32, threads_per_block: u32) {
        assert!(regs <= 255);
        self.set_bits(1136, 1128, regs as u64); // REGISTER_COUNT (9 bits)
        self.set_bits(1141, 1137, barriers.max(1).min(31) as u64); // BARRIER_COUNT (5 bits)

        // Shader local memory per thread (shifted by 4 -> 16-byte units; 0 for zero-spill SASS kernels!)
        let slm_aligned = (slm_bytes + 31) & !31;
        self.set_bits(1199, 1184, (slm_aligned >> 4) as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE_SHIFTED4
        self.set_bits(1215, 1200, (slm_aligned >> 4) as u64); // SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4

        // Consumer/workstation Blackwell sm_120 (GB20x) shared memory carveout configs:
        // [32, 64, 100] KiB -> hw = (kb / 4) + 1 (max = 0x1a = 26 -> 100 KiB).
        // Blackwell reserves 0x400 (1 KiB) per CTA on top of user SMEM, so 32 KiB user SMEM
        // requires at least the 64 KiB carveout (32 KiB carveout holds at most 31 KiB user).
        let smem_aligned = (smem_bytes.max(0x400) + 0xFF) & !0xFF;
        let smem_with_rsvd = smem_aligned + 0x400;
        assert!(smem_with_rsvd <= 100 * 1024, "sm_120 shared memory limit is 100 KiB (got {smem_aligned} + 1 KiB rsvd)");
        self.set_bits(1162, 1152, (smem_aligned >> 7) as u64); // SHARED_MEMORY_SIZE_SHIFTED7
        let configs_kb: [u32; 3] = [32, 64, 100];
        let min_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_with_rsvd)
            .unwrap_or(100);
        let warps = (threads_per_block + 31) / 32;
        // sm_120 max 48 warps/SM
        let max_blocks_by_warps = (48 / warps.max(1)).max(1);
        let target_blocks = max_blocks_by_warps.min((100 * 1024) / smem_with_rsvd).max(1);
        let target_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_with_rsvd * target_blocks)
            .unwrap_or(100);
        let min_cfg = ((min_kb / 4) + 1) as u64;
        let target_cfg = ((target_kb / 4) + 1) as u64;
        let max_cfg = 0x1Au64; // (100 / 4) + 1 = 26
        self.set_bits(1168, 1163, min_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(1174, 1169, max_cfg); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(1180, 1175, target_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    }

    pub fn set_cbuf(&mut self, idx: usize, addr: u64, size_bytes: u32) {
        assert!(idx < 8);
        assert!(addr & 0xFF == 0, "cbuf addr must be 256-byte aligned");
        let sz = (size_bytes + 0xFF) & !0xFF;
        assert!(sz <= 0x1_0000);
        let addr_sh6 = addr >> 6;
        let base = 1344 + idx * 64;
        self.set_bits(base + 31, base, addr_sh6 & 0xFFFF_FFFF); // CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6
        self.set_bits(base + 50, base + 32, (addr_sh6 >> 32) & 0x7_FFFF); // CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6
        self.set_bits(base + 63, base + 51, (sz >> 4) as u64); // CONSTANT_BUFFER_SIZE_SHIFTED4
        let ctl_bit = 1856 + idx * 4;
        self.set_bits(ctl_bit, ctl_bit, 1); // CONSTANT_BUFFER_VALID(i)
        self.set_bits(ctl_bit + 3, ctl_bit + 3, 1); // CONSTANT_BUFFER_INVALIDATE(i)
    }

    /// Release semaphore 0 when the grid completes.
    pub fn set_release0(&mut self, addr: u64, payload: u64, four_words_timestamp: bool) {
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(288, 288, 1); // RELEASE0_ENABLE
        self.set_bits(290, 289, if four_words_timestamp { 0 } else { 2 }); // FOUR_WORDS (0) or TWO_WORDS 64b (2)
        self.set_bits(291, 291, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        self.set_bits(300, 300, 1); // RELEASE_PAYLOAD64B = TRUE
        self.set_bits(511, 480, addr & 0xFFFF_FFFF); // RELEASE_SEMAPHORE0_ADDR_LOWER
        self.set_bits(536, 512, (addr >> 32) & 0x1FF_FFFF); // RELEASE_SEMAPHORE0_ADDR_UPPER (25 bits)
        self.set_bits(575, 544, payload & 0xFFFF_FFFF); // RELEASE_SEMAPHORE0_PAYLOAD_LOWER
        self.set_bits(607, 576, payload >> 32); // RELEASE_SEMAPHORE0_PAYLOAD_UPPER
    }

    pub fn as_bytes(&self) -> &[u8] {
        // Only the 384 active QMD bytes (struct size is 512 due to align(256))
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 384) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qmd_v05_00_layout_and_bitfields() {
        assert_eq!(std::mem::size_of::<QmdV05_00>(), 512); // align(256) pads 384 -> 512
        assert_eq!(std::mem::align_of::<QmdV05_00>(), 256);
        assert_eq!(sm_version_to_qmd_sass_version(0xA04), 0xA4);
        assert_eq!(sm_version_to_qmd_sass_version(0xA00), 0xA0);

        let mut q = QmdV05_00::new(BLACKWELL_SM120_SASS_VERSION);
        assert_eq!(q.as_bytes().len(), 384);

        // Word 4 covers bits 128..159: QMD_GROUP_ID=[149:144]=0x3F, QMD_TYPE=[153:151]=2
        assert_eq!((q.words[4] >> 16) & 0x3F, 0x3F);
        assert_eq!((q.words[4] >> 23) & 0x7, 2);

        // Word 14 covers bits 448..479:
        //   [7:0]=SASS_VERSION=0xA4, [8]=API_VISIBLE_CALL_LIMIT=1, [9]=SAMPLER_INDEX=1,
        //   [19:16]=MINOR=0, [23:20]=MAJOR=5, [29:24]=6 cache invalidate bits = 0x3F
        assert_eq!(q.words[14] & 0xFF, 0xA4);
        assert_eq!((q.words[14] >> 8) & 3, 0b11);
        assert_eq!((q.words[14] >> 16) & 0xFF, 0x50);
        assert_eq!((q.words[14] >> 24) & 0x3F, 0x3F);

        // Word 19 covers bits 608..639: CWD_MEMBAR_TYPE=[625:624]=1 -> shift 16
        assert_eq!((q.words[19] >> 16) & 0x3, 1);

        // Grid dims: word 39=[1279:1248], word 40=[1295:1280], word 41=[1327:1312]
        q.set_grid(128, 64, 2);
        assert_eq!(q.words[39], 128);
        assert_eq!(q.words[40] & 0xFFFF, 64);
        assert_eq!(q.words[41] & 0xFFFF, 2);

        // Block dims & resources:
        //   word 34=[1119:1088]: dim0=[15:0], dim1=[31:16]
        //   word 35=[1151:1120]: dim2=[7:0], regs=[16:8], barriers=[21:17]
        q.set_block(256, 1, 1);
        q.set_resources(64, 2, 49_152, 0, 256);
        assert_eq!(q.words[34] & 0xFFFF, 256);
        assert_eq!(q.words[34] >> 16, 1);
        assert_eq!(q.words[35] & 0xFF, 1);
        assert_eq!((q.words[35] >> 8) & 0x1FF, 64);
        assert_eq!((q.words[35] >> 17) & 0x1F, 2);

        // Word 36=[1183:1152]: smem_sh7=[10:0], min=[16:11], max=[22:17], target=[28:23]
        assert_eq!(q.words[36] & 0x7FF, 49_152 >> 7);
        assert_eq!((q.words[36] >> 11) & 0x3F, (64 / 4) + 1); // 48 KiB -> 64 KiB config
        assert_eq!((q.words[36] >> 17) & 0x3F, 0x1A); // 100 KiB max

        // Program addr: word 32=[1055:1024] (addr>>4), word 33=[1087:1056]
        // Prefetch addr: word 59=[1919:1888] (addr>>8), word 60=[1951:1920]
        let prog_va = 0x0010_2345_6700u64;
        q.set_program_addr(prog_va, 4096);
        assert_eq!(q.words[32], ((prog_va >> 4) & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[33] & 0x1F_FFFF, ((prog_va >> 36) & 0x1F_FFFF) as u32);
        assert_eq!((q.words[33] >> 21) & 0x1FF, 4096 >> 8);
        assert_eq!(q.words[59], ((prog_va >> 8) & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[60] & 0x1_FFFF, ((prog_va >> 40) & 0x1_FFFF) as u32);

        // CBUF0: word 42=[1375:1344] (addr>>6), word 43=[1407:1376], word 58=[1887:1856]
        let cbuf_va = 0x0010_0040_0000u64;
        q.set_cbuf(0, cbuf_va, 0x500);
        assert_eq!(q.words[42], ((cbuf_va >> 6) & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[43] & 0x7_FFFF, ((cbuf_va >> 38) & 0x7_FFFF) as u32);
        assert_eq!(q.words[43] >> 19, 0x500 >> 4);
        assert_eq!(q.words[58] & 0xF, 0b1001); // VALID(0) | INVALIDATE(0)

        // Dependent QMD0
        let next_va = 0x0010_1234_5600u64;
        assert_eq!(q.dependent_qmd_va(), None);
        q.set_dependent_qmd(next_va);
        assert_eq!(q.dependent_qmd_va(), Some(next_va));
        assert_eq!((q.words[10] >> 16) & 0x1F, 0b10011); // enable=1, action=1, prefetch=1
        assert_eq!(q.words[12], (next_va >> 8) as u32);
        q.clear_dependent_qmd();
        assert_eq!(q.dependent_qmd_va(), None);
    }
}
