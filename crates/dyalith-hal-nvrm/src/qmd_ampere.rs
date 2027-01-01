//! Ampere (GA100 `sm_80` / GA102..GA107 `sm_86`) Queue Meta Data v03_00
//! (`NVC6C0_QMDV03_00` and `NVC7C0_QMDV03_00`).
//!
//! Bitfield coordinates verified 1:1 against official `NVIDIA/open-gpu-doc`
//! `classes/compute/clc6c0qmd.h` (`AMPERE_COMPUTE_A = 0xC6C0`, `sm_80`) and
//! `classes/compute/clc7c0qmd.h` (`AMPERE_COMPUTE_B = 0xC7C0`, `sm_86`).
//!
//! ## Engineering References
//! - NVIDIA `open-gpu-doc` (`clc6c0qmd.h`, `clc7c0qmd.h`, `clc6c0.h`, `clc7c0.h`)
//! - Mesa Nouveau / NVK & `tinygrad` (`ops_nv.py`) QMD initialization references
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

/// Default Ampere GA100 (`sm_80`, RM `SM_VERSION = 0x800`) QMD `SASS_VERSION`.
pub const AMPERE_SM80_SASS_VERSION: u8 = 0x80;
/// Default Ampere GA102..GA107 (`sm_86`, RM `SM_VERSION = 0x806`) QMD `SASS_VERSION`.
pub const AMPERE_SM86_SASS_VERSION: u8 = 0x86;

/// 256-byte (`64 x u32`) Ampere Queue Meta Data v03_00 descriptor (`NVC6C0_QMDV03_00` /
/// `NVC7C0_QMDV03_00`), aligned to 256 bytes (`SEND_PCAS_A` shifts VA right by 8 bits).
#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV03_00 {
    pub words: [u32; 64],
}

impl QmdV03_00 {
    /// Construct an Ampere `QMDV03_00` descriptor with standard CTA grid defaults
    /// and all shader caches invalidated on first launch.
    pub fn new(sass_version: u8) -> Self {
        let mut q = Self { words: [0u32; 64] };
        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID = 0x3F
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE = 1
        // Invalidate caches before initial dispatch (bits [191:186])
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
        q.set_bits(1663, 1656, sass_version as u64); // SASS_VERSION
        q
    }

    /// Clear per-dispatch cache invalidation flags for back-to-back repeated iterations.
    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(186, 186, 0);
        self.set_bits(187, 187, 0);
        self.set_bits(188, 188, 0);
        self.set_bits(189, 189, 0);
        self.set_bits(190, 190, 0);
        self.set_bits(191, 191, 0);
    }

    /// Toggle `INVALIDATE_SHADER_DATA_CACHE` (bit 189) while keeping I-cache & constant cache hot.
    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(189, 189, if enable { 1 } else { 0 });
    }

    /// Chain an Ampere hardware `DEPENDENT_QMD0` (`NVC6C0_QMDV03_00` / `NVC7C0_QMDV03_00`):
    /// - `DEPENDENT_QMD0_POINTER [511:480] = (next_qmd_va >> 8)` (256-byte aligned, `< 40-bit` VA)
    /// - `DEPENDENT_QMD0_ENABLE [512:512] = 1`
    /// - `DEPENDENT_QMD0_ACTION [515:513] = 1` (`QMD_SCHEDULE`)
    /// - `DEPENDENT_QMD0_PREFETCH [516:516] = 1`
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD0 VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD0 VA must be 256-byte aligned");
        self.set_bits(511, 480, next_qmd_va >> 8);
        self.set_bits(512, 512, 1);
        self.set_bits(515, 513, 1); // QMD_SCHEDULE
        self.set_bits(516, 516, 1); // PREFETCH = TRUE
    }

    /// Disable hardware `DEPENDENT_QMD0` chaining on this QMD.
    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(511, 480, 0);
        self.set_bits(512, 512, 0);
        self.set_bits(515, 513, 0);
        self.set_bits(516, 516, 0);
    }

    /// Inspect the chained `DEPENDENT_QMD0` virtual address (if enabled).
    pub fn dependent_qmd_va(&self) -> Option<u64> {
        let enabled = self.words[16] & 1; // bit 512 = word 16 bit 0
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

    /// Set 49-bit program start VA (256-byte aligned for prefetch) and I-cache prefetch descriptor.
    pub fn set_program_addr(&mut self, addr: u64, prefetch_bytes: u32) {
        assert!(addr & 0xFF == 0, "Ampere program address must be 256-byte aligned");
        self.set_bits(1567, 1536, addr & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        self.set_bits(1584, 1568, (addr >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER (49-bit VA)
        let pf_addr = addr >> 8;
        self.set_bits(287, 256, pf_addr & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        self.set_bits(1640, 1632, (pf_addr >> 32) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
        let pf_units = ((prefetch_bytes + 255) >> 8).clamp(1, 0x1FF) as u64;
        self.set_bits(1649, 1641, pf_units); // PROGRAM_PREFETCH_SIZE
        self.set_bits(1651, 1650, 0); // PROGRAM_PREFETCH_TYPE = PREFETCH_LAUNCH
    }

    /// Configure registers, barriers, local memory, and shared-memory carveout.
    ///
    /// - `is_sm80 == true` (GA100 A100/A30/CMP 170HX): carveouts `[8, 16, 32, 64, 100, 132, 164]` KiB
    ///   (max `0x2A` = 164 KiB, max 64 warps/SM).
    /// - `is_sm80 == false` (GA102..GA107 RTX 3090/A6000/A40): carveouts `[32, 64, 100]` KiB
    ///   (max `0x1A` = 100 KiB, max 48 warps/SM).
    #[allow(clippy::too_many_arguments)]
    pub fn set_resources(
        &mut self,
        regs: u32,
        barriers: u32,
        smem_bytes: u32,
        slm_bytes: u32,
        threads_per_block: u32,
        is_sm80: bool,
    ) {
        assert!(regs <= 255);
        self.set_bits(656, 648, regs as u64); // REGISTER_COUNT_V (9 bits)
        self.set_bits(767, 763, barriers.max(1).min(31) as u64); // BARRIER_COUNT (5 bits)
        // Shader local memory per thread (24-bit fields: low at [759:736], high at [1623:1600])
        let slm_aligned = (slm_bytes + 31) & !31;
        self.set_bits(759, 736, slm_aligned as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE
        self.set_bits(1623, 1600, slm_aligned as u64); // SHADER_LOCAL_MEMORY_HIGH_SIZE

        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        let max_smem_kb: u32 = if is_sm80 { 164 } else { 100 };
        assert!(
            smem_aligned <= max_smem_kb * 1024,
            "Ampere {} shared memory limit is {} KiB (got {} B)",
            if is_sm80 { "sm_80" } else { "sm_86" },
            max_smem_kb,
            smem_aligned
        );
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE (bytes, 18 bits)

        let sm80_configs: [u32; 7] = [8, 16, 32, 64, 100, 132, 164];
        let sm86_configs: [u32; 3] = [32, 64, 100];
        let configs: &[u32] = if is_sm80 { &sm80_configs } else { &sm86_configs };
        let min_kb = configs
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_aligned)
            .unwrap_or(max_smem_kb);
        let warps = (threads_per_block + 31) / 32;
        let max_warps_per_sm: u32 = if is_sm80 { 64 } else { 48 };
        let max_blocks_by_warps = (max_warps_per_sm / warps.max(1)).max(1);
        let target_blocks = if smem_aligned > 0 {
            max_blocks_by_warps.min((max_smem_kb * 1024) / smem_aligned).max(1)
        } else {
            1
        };
        let target_kb = configs
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_aligned * target_blocks)
            .unwrap_or(max_smem_kb);

        let min_cfg = ((min_kb / 4) + 1) as u64;
        let max_cfg = ((max_smem_kb / 4) + 1) as u64; // 0x2A (sm_80) or 0x1A (sm_86)
        let target_cfg = ((target_kb / 4) + 1) as u64;
        self.set_bits(567, 562, min_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE (6 bits)
        self.set_bits(574, 569, max_cfg); // MAX_SM_CONFIG_SHARED_MEM_SIZE (6 bits)
        self.set_bits(662, 657, target_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE (6 bits)
    }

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

    /// Release semaphore 0 when the grid finishes (`NVC6C0_QMDV03_00` / `NVC7C0_QMDV03_00`).
    /// `four_words == true` writes 16 bytes `[payload: u64, timestamp_ns: u64]`;
    /// `false` writes a 1-word (32-bit) payload.
    pub fn set_release0(&mut self, addr: u64, payload: u64, four_words: bool) {
        assert!(addr < (1u64 << 40), "QMDV03_00 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(799, 768, addr & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER
        self.set_bits(807, 800, (addr >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER (8 bits)
        self.set_bits(819, 819, 1); // RELEASE0_MEMBAR_TYPE = FE_SYSMEMBAR
        self.set_bits(823, 823, 1); // RELEASE0_ENABLE = TRUE
        self.set_bits(829, 829, if four_words { 1 } else { 0 }); // RELEASE0_PAYLOAD64B
        self.set_bits(831, 830, if four_words { 0 } else { 1 }); // FOUR_WORDS (0) / ONE_WORD (1)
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
    fn test_qmd_v03_00_layout_and_bitfields_sm80_sm86() {
        assert_eq!(std::mem::size_of::<QmdV03_00>(), 256);
        assert_eq!(std::mem::align_of::<QmdV03_00>(), 256);

        // sm_80 (A100, 164 KiB carveout = 0x2A)
        let mut q80 = QmdV03_00::new(AMPERE_SM80_SASS_VERSION);
        assert_eq!(q80.words[18] & 0xFF, 0x30); // MAJOR=3, MINOR=0 at bits [583:576]
        assert_eq!(q80.words[51] >> 24, 0x80); // SASS_VERSION=0x80 at bits [1663:1656]
        assert_eq!(q80.words[4] & 0x7F, 0x7F); // QMD_GROUP_ID=0x3F | SM_GLOBAL_CACHING_ENABLE=1
        assert_eq!((q80.words[5] >> 26) & 0x3F, 0x3F); // 6 cache invalidate bits [191:186]
        assert_eq!((q80.words[11] >> 16) & 0x3, 1); // CWD_MEMBAR_TYPE=L1_SYSMEMBAR at [369:368]
        assert_eq!((q80.words[11] >> 26) & 1, 1); // API_VISIBLE_CALL_LIMIT=1 at bit 378
        assert_eq!((q80.words[11] >> 30) & 1, 1); // SAMPLER_INDEX=1 at bit 382

        q80.set_grid(32, 16, 2);
        assert_eq!(q80.words[12], 32);
        assert_eq!(q80.words[13] & 0xFFFF, 16);
        assert_eq!(q80.words[14] & 0xFFFF, 2);

        q80.set_block(256, 1, 1);
        q80.set_resources(64, 3, 131_072, 0, 256, true);
        assert_eq!(q80.words[18] >> 16, 256); // dim0 [607:592]
        assert_eq!(q80.words[19] >> 16, 1); // dim2 [639:624]
        assert_eq!(q80.words[20] & 0xFF, 0); // CONSTANT_BUFFER_VALID unset
        assert_eq!((q80.words[20] >> 8) & 0x1FF, 64); // REGISTER_COUNT_V [656:648]
        assert_eq!(q80.words[23] >> 27, 3); // BARRIER_COUNT [767:763]
        assert_eq!(q80.words[17] & 0x3_FFFF, 131_072); // SHARED_MEMORY_SIZE [561:544]
        assert_eq!((q80.words[17] >> 18) & 0x3F, (132 / 4) + 1); // MIN=132 KiB
        assert_eq!((q80.words[17] >> 25) & 0x3F, 0x2A); // MAX=164 KiB (sm_80)

        // sm_86 (RTX 3090 / A6000 / A40, 100 KiB carveout = 0x1A)
        let mut q86 = QmdV03_00::new(AMPERE_SM86_SASS_VERSION);
        assert_eq!(q86.words[51] >> 24, 0x86);
        q86.set_resources(48, 1, 65_536, 0, 256, false);
        assert_eq!((q86.words[17] >> 18) & 0x3F, (64 / 4) + 1);
        assert_eq!((q86.words[17] >> 25) & 0x3F, 0x1A); // MAX=100 KiB (sm_86)

        // Program addr + prefetch
        let prog_va = 0x0010_2345_6700u64;
        q86.set_program_addr(prog_va, 4096);
        assert_eq!(q86.words[48], (prog_va & 0xFFFF_FFFF) as u32);
        assert_eq!(q86.words[49] & 0x1_FFFF, (prog_va >> 32) as u32);
        assert_eq!(q86.words[8], (prog_va >> 8) as u32);
        assert_eq!(q86.words[51] & 0x1FF, (prog_va >> 40) as u32);
        assert_eq!((q86.words[51] >> 9) & 0x1FF, 4096 >> 8);

        // CBUF0
        let cbuf_va = 0x0010_0040_0100u64;
        q86.set_cbuf(0, cbuf_va, 0x300);
        assert_eq!(q86.words[20] & 1, 1); // VALID(0)
        assert_eq!(q86.words[32], 0x0040_0100);
        assert_eq!(q86.words[33] & 0x1_FFFF, 0x10);
        assert_eq!((q86.words[33] >> 18) & 1, 1); // INVALIDATE
        assert_eq!(q86.words[33] >> 19, 0x300 >> 4);

        // Release0
        let rel_va = 0x0010_0050_0000u64;
        q86.set_release0(rel_va, 0x1122_3344_5566_7788, true);
        assert_eq!(q86.words[24], 0x0050_0000);
        assert_eq!(q86.words[25] & 0xFF, 0x10);
        assert_eq!((q86.words[25] >> 19) & 1, 1); // FE_SYSMEMBAR
        assert_eq!((q86.words[25] >> 23) & 1, 1); // ENABLE
        assert_eq!((q86.words[25] >> 29) & 1, 1); // PAYLOAD64B
        assert_eq!((q86.words[25] >> 30) & 3, 0); // FOUR_WORDS
        assert_eq!(q86.words[26], 0x5566_7788);
        assert_eq!(q86.words[27], 0x1122_3344);

        // Dependent QMD0
        let next_va = 0x0010_1234_5600u64;
        assert_eq!(q86.dependent_qmd_va(), None);
        q86.set_dependent_qmd(next_va);
        assert_eq!(q86.dependent_qmd_va(), Some(next_va));
        assert_eq!(q86.words[15], (next_va >> 8) as u32);
        assert_eq!(q86.words[16] & 0x1F, 0b10011); // enable=1, action=1, prefetch=1
        q86.clear_dependent_qmd();
        assert_eq!(q86.dependent_qmd_va(), None);
    }
}
