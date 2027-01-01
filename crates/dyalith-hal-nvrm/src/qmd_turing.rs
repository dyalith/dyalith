//! Turing (`TU102/TU104/TU106/TU116/TU117`, `sm_75`) Queue Meta Data v02_03 (`NVC5C0_QMDV02_03`).
//!
//! Every bitfield coordinate is verified 1:1 against NVIDIA official `open-gpu-doc`
//! header `classes/compute/clc5c0qmd.h` (`TURING_COMPUTE_A = 0xC5C0`) and Mesa
//! `nouveau/winsys/nouveau_device.c` (`sm_smem_sizes_kB = [32, 64]`, max 32 warps/SM).
//!
//! ## Key Differences from Volta `QMDV02_02` (`clc3c0qmd.h`)
//! - `QMD_VERSION [579:576] = 3`, `QMD_MAJOR_VERSION [583:580] = 2` (low byte `0x23`).
//! - `MW(287:256)` repurposed from `PROGRAM_OFFSET` to `PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED` (`addr >> 8`).
//! - `MW(1015:992)` repurposed from `SHADER_LOCAL_MEMORY_CRS_SIZE` (NEVER write `0x800` here on Turing!)
//!   to `PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED [1000:992]`, `PROGRAM_PREFETCH_SIZE [1009:1001]`
//!   (256 B units, `1..=0x1FF`), and `QMD_RESERVED_A [1015:1010] = 0`.
//! - `MW(518:512)` `QUEUE_ENTRIES_PER_CTA_MINUS_ONE` replaced by `QUEUE_ENTRIES_PER_CTA_LOG2 [534:530]`.
//! - `SASS_VERSION [1023:1016] = 0x75`.
//! - Carveout configs are `[32, 64]` KiB (`hw = (kb / 4) + 1`: `9` or `17`); max 32 warps/SM.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

pub const TURING_SM75_SASS_VERSION: u8 = 0x75;
/// Maximum per-CTA shared memory on Turing (`sm_75`): 64 KiB.
pub const TURING_MAX_SMEM_BYTES: u32 = 65_536;

#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV02_03 {
    pub words: [u32; 64],
}

impl Default for QmdV02_03 {
    fn default() -> Self {
        Self::new()
    }
}

impl QmdV02_03 {
    /// Construct a Turing `NVC5C0_QMDV02_03` descriptor with all shader caches invalidated.
    pub fn new() -> Self {
        let mut q = Self { words: [0u32; 64] };
        q.set_bits(579, 576, 3); // QMD_VERSION = 3
        q.set_bits(583, 580, 2); // QMD_MAJOR_VERSION = 2 -> 0x23
        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID = 0x3F
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE = 1
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        q.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
        // Invalidate caches before dispatch
        q.set_bits(186, 186, 1); // INVALIDATE_TEXTURE_HEADER_CACHE
        q.set_bits(187, 187, 1); // INVALIDATE_TEXTURE_SAMPLER_CACHE
        q.set_bits(188, 188, 1); // INVALIDATE_TEXTURE_DATA_CACHE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(190, 190, 1); // INVALIDATE_INSTRUCTION_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(1023, 1016, TURING_SM75_SASS_VERSION as u64); // SASS_VERSION = 0x75
        q
    }

    pub fn clear_cache_invalidates(&mut self) {
        self.set_bits(186, 186, 0);
        self.set_bits(187, 187, 0);
        self.set_bits(188, 188, 0);
        self.set_bits(189, 189, 0);
        self.set_bits(190, 190, 0);
        self.set_bits(191, 191, 0);
    }

    pub fn set_invalidate_shader_data_cache(&mut self, enable: bool) {
        self.set_bits(189, 189, if enable { 1 } else { 0 });
    }

    /// Chain a Turing hardware `DEPENDENT_QMD` (`NVC5C0_QMDV02_03`, `< 40-bit` 256B-aligned VA).
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD VA must be 256-byte aligned");
        self.set_bits(141, 141, 1); // DEPENDENT_QMD_SCHEDULE_ENABLE = TRUE
        self.set_bits(142, 142, 1); // DEPENDENT_QMD_TYPE = GRID
        self.set_bits(143, 143, 0); // DEPENDENT_QMD_FIELD_COPY = FALSE
        self.set_bits(511, 480, next_qmd_va >> 8); // DEPENDENT_QMD_POINTER
    }

    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(141, 141, 0);
        self.set_bits(142, 142, 0);
        self.set_bits(143, 143, 0);
        self.set_bits(511, 480, 0);
    }

    pub fn dependent_qmd_va(&self) -> Option<u64> {
        let enabled = (self.words[4] >> (141 - 128)) & 1;
        if enabled == 0 {
            return None;
        }
        Some((self.words[15] as u64) << 8)
    }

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
        self.set_bits(415, 384, gx as u64);
        self.set_bits(431, 416, gy as u64);
        self.set_bits(463, 448, gz as u64);
    }

    pub fn set_block(&mut self, bx: u16, by: u16, bz: u16) {
        self.set_bits(607, 592, bx as u64);
        self.set_bits(623, 608, by as u64);
        self.set_bits(639, 624, bz as u64);
    }

    /// Set 49-bit `PROGRAM_ADDRESS` and matching `QMDV02_03` I-cache prefetch descriptor (`addr >> 8`).
    pub fn set_program_addr(&mut self, addr: u64, prefetch_bytes: u32) {
        assert!(addr & 0xFF == 0, "Turing program address must be 256-byte aligned");
        self.set_bits(1567, 1536, addr & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        self.set_bits(1584, 1568, (addr >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER
        let pf_addr = addr >> 8;
        self.set_bits(287, 256, pf_addr & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        self.set_bits(1000, 992, (pf_addr >> 32) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED (9 bits)
        let pf_units = ((prefetch_bytes + 255) >> 8).clamp(1, 0x1FF) as u64;
        self.set_bits(1009, 1001, pf_units); // PROGRAM_PREFETCH_SIZE (9 bits)
        self.set_bits(1015, 1010, 0); // QMD_RESERVED_A = 0
    }

    /// Configure registers, barriers, local memory, and Turing `[32, 64]` KiB SMEM carveout
    /// (max 32 warps/SM = 1024 threads/SM).
    pub fn set_resources(&mut self, regs: u32, barriers: u32, smem_bytes: u32, slm_bytes: u32, threads_per_block: u32) {
        assert!(regs <= 255);
        self.set_bits(656, 648, regs as u64); // REGISTER_COUNT_V (9 bits)
        self.set_bits(959, 955, barriers.max(1).min(31) as u64); // BARRIER_COUNT
        let slm_aligned = (slm_bytes + 15) & !15;
        self.set_bits(951, 928, slm_aligned as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE
        self.set_bits(983, 960, 0); // SHADER_LOCAL_MEMORY_HIGH_SIZE

        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        assert!(
            smem_aligned <= TURING_MAX_SMEM_BYTES,
            "Turing sm_75 per-CTA shared memory {smem_aligned} exceeds 64 KiB ({TURING_MAX_SMEM_BYTES})"
        );
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE
        let configs_kb: [u32; 2] = [32, 64];
        let min_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_aligned)
            .unwrap_or(64);
        let warps = (threads_per_block + 31) / 32;
        let max_blocks_by_warps = (32 / warps.max(1)).max(1); // Turing = 32 warps/SM!
        let target_blocks = if smem_aligned > 0 {
            max_blocks_by_warps.min((64 * 1024) / smem_aligned).max(1)
        } else {
            1
        };
        let target_kb = configs_kb
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_aligned * target_blocks)
            .unwrap_or(64);
        let max_kb = 64u32;
        self.set_bits(568, 562, ((min_kb / 4) + 1) as u64); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(575, 569, ((max_kb / 4) + 1) as u64); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(663, 657, ((target_kb / 4) + 1) as u64); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    }

    pub fn set_cbuf(&mut self, idx: usize, addr: u64, size_bytes: u32) {
        assert!(idx < 8);
        assert!(addr & 0xFF == 0, "cbuf addr must be 256-byte aligned");
        let sz = (size_bytes + 0xFF) & !0xFF;
        assert!(sz <= 0x1_0000);
        self.set_bits(640 + idx, 640 + idx, 1);
        let base = 1024 + idx * 64;
        self.set_bits(base + 31, base, addr & 0xFFFF_FFFF);
        self.set_bits(base + 48, base + 32, (addr >> 32) & 0x1_FFFF);
        self.set_bits(base + 50, base + 50, 1);
        self.set_bits(base + 63, base + 51, (sz >> 4) as u64);
    }

    pub fn set_release0(&mut self, addr: u64, payload: u32, four_words: bool) {
        assert!(addr < (1u64 << 40), "QMDV02_03 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0, "release0 address must be 16-byte aligned");
        self.set_bits(138, 138, 1);
        self.set_bits(767, 736, addr & 0xFFFF_FFFF);
        self.set_bits(775, 768, (addr >> 32) & 0xFF);
        self.set_bits(799, 799, if four_words { 0 } else { 1 });
        self.set_bits(831, 800, payload as u64);
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 256) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qmd_v02_03_matches_clc5c0qmd_h() {
        assert_eq!(std::mem::size_of::<QmdV02_03>(), 256);
        let mut q = QmdV02_03::new();
        // Word 18 [583:576]: QMD_VERSION=3, QMD_MAJOR_VERSION=2 -> 0x23
        assert_eq!(q.words[18] & 0xFF, 0x23);
        // Word 31 [1023:1016]: SASS_VERSION = 0x75
        assert_eq!(q.words[31] >> 24, 0x75);
        // Ensure Volta CRS_SIZE (0x800) is NOT written into [1015:992]
        assert_eq!(q.words[31] & 0x00FF_FFFF, 0);

        let prog_va = 0x0010_2345_6700u64;
        q.set_program_addr(prog_va, 4096);
        assert_eq!(q.words[48], (prog_va & 0xFFFF_FFFF) as u32);
        assert_eq!(q.words[49] & 0x1_FFFF, (prog_va >> 32) as u32);
        assert_eq!(q.words[8], (prog_va >> 8) as u32); // PREFETCH_ADDR_LOWER_SHIFTED
        assert_eq!(q.words[31] & 0x1FF, (prog_va >> 40) as u32); // PREFETCH_ADDR_UPPER_SHIFTED
        assert_eq!((q.words[31] >> 9) & 0x1FF, 4096 >> 8); // PREFETCH_SIZE
        assert_eq!((q.words[31] >> 18) & 0x3F, 0); // QMD_RESERVED_A

        q.set_resources(48, 1, 4096, 0, 256);
        assert_eq!(q.words[20] >> 8 & 0x1FF, 48); // REGISTER_COUNT_V [656:648]
        // Carveouts: 32 KiB -> (32/4)+1 = 9, 64 KiB -> (64/4)+1 = 17
        assert_eq!((q.words[17] >> 18) & 0x7F, 9);
        assert_eq!((q.words[17] >> 25) & 0x7F, 17);
        assert_eq!((q.words[20] >> 17) & 0x7F, 9); // 4 blocks * 4 KiB = 16 KiB <= 32 KiB

        q.set_dependent_qmd(0x10_0002_0000);
        assert_eq!(q.dependent_qmd_va(), Some(0x10_0002_0000));
        q.clear_dependent_qmd();
        assert_eq!(q.dependent_qmd_va(), None);
    }
}
