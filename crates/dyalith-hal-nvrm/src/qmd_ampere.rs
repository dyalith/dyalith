//! Ampere (GA100 `sm_80` / GA102..GA107 `sm_86`) Queue Meta Data descriptors:
//! - **`QmdV02_04`** (`NVC6C0_QMDV02_04`) for GA100 `AMPERE_COMPUTE_A` (`0xC6C0`, `sm_80`).
//! - **`QmdV03_00`** (`NVC7C0_QMDV03_00`) for GA102..GA107 `AMPERE_COMPUTE_B` (`0xC7C0`, `sm_86`).
//!
//! Bitfield coordinates checked 1:1 against `NVIDIA/open-gpu-doc`
//! `classes/compute/clc6c0qmd.h` (`NVC6C0_QMDV02_04`), `classes/compute/clc7c0qmd.h`
//! (`NVC7C0_QMDV03_00`), and live A100-SXM4-80GB `0xC6C0` QMD captures.
//!
//! ## Key Root-Cause Difference (`QMDV02_04` vs `QMDV03_00`)
//! - `QMD_MAJOR_VERSION:QMD_VERSION` (`w18[7:0]`): `0x24` on `QMDV02_04`, `0x30` on `QMDV03_00`.
//! - `BARRIER_COUNT`: **`w29[31:27]` (`MW(959:955)`)** on `QMDV02_04` vs `w23[31:27]` (`MW(767:763)`)
//!   on `QMDV03_00`. Sending `QMDV03_00` to `0xC6C0` leaves `BARRIER_COUNT = 0`, deadlocking `BAR.SYNC 0`.
//! - `SHADER_LOCAL_MEMORY_LOW_SIZE`: `w29[23:0]` (`MW(951:928)`) on `QMDV02_04`.
//! - `SHADER_LOCAL_MEMORY_HIGH_SIZE`: `w30[23:0]` (`MW(983:960)`) on `QMDV02_04`.
//! - `PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED` / `SIZE` / `TYPE` / `SASS_VERSION`:
//!   `w31` (`MW(1023:992)`) on `QMDV02_04` vs `w51` (`MW(1663:1632)`) on `QMDV03_00`.
//! - `SEMAPHORE_RELEASE_ENABLE0`: bit `138` (`w04[10]`), 32-bit `RELEASE0_PAYLOAD` in `w25`
//!   (`MW(831:800)`), and `RELEASE0_STRUCTURE_SIZE` at bit `799` (`w24[31]`) on `QMDV02_04`.
//!
//! ## Engineering References
//! - NVIDIA `open-gpu-doc` (`clc6c0qmd.h`, `clc7c0qmd.h`, `clc6c0.h`, `clc7c0.h`)
//! - Mesa Nouveau / NVK & `tinygrad` (`ops_nv.py`) QMD initialization references
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

/// Default Ampere GA100 (`sm_80`, fallback when RM `SM_VERSION` is out of range) QMD `SASS_VERSION`.
/// Note: on live A100-PCIe-80GB (`0x20B5`, `0xC6C0`), OpenRM `NV0080_CTRL_GR_INFO_INDEX_SM_VERSION`
/// reports `0x802` -> `SASS_VERSION = 0x82` (analogous to Blackwell `sm_120` reporting `0xA04` -> `0xA4`).
pub const AMPERE_SM80_SASS_VERSION: u8 = 0x80;
/// Default Ampere GA102..GA107 (`sm_86`, RM `SM_VERSION = 0x806`) QMD `SASS_VERSION`.
pub const AMPERE_SM86_SASS_VERSION: u8 = 0x86;

/// 256-byte (`64 x u32`) Ampere GA100 (`0xC6C0`, `sm_80`) Queue Meta Data v02_04 descriptor
/// (`NVC6C0_QMDV02_04`), aligned to 256 bytes (`SEND_PCAS_A` shifts VA right by 8 bits).
#[repr(C, align(256))]
#[derive(Clone, Copy)]
pub struct QmdV02_04 {
    pub words: [u32; 64],
}

impl QmdV02_04 {
    /// Construct a GA100 `NVC6C0_QMDV02_04` descriptor with standard CTA grid defaults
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
        q.set_bits(366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        q.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(579, 576, 4); // QMD_VERSION = 4
        q.set_bits(583, 580, 2); // QMD_MAJOR_VERSION = 2 -> w18[7:0] = 0x24
        q.set_bits(1023, 1016, sass_version as u64); // SASS_VERSION (w31[31:24])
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

    /// Chain a GA100 hardware `DEPENDENT_QMD0` (`NVC6C0_QMDV02_04`):
    /// - `DEPENDENT_QMD0_ENABLE [141:141] = 1`
    /// - `DEPENDENT_QMD0_ACTION [144:142] = 1` (`QMD_SCHEDULE`)
    /// - `DEPENDENT_QMD0_PREFETCH [145:145] = 1`
    /// - `DEPENDENT_QMD0_POINTER [511:480] = (next_qmd_va >> 8)` (256-byte aligned, `< 40-bit` VA)
    pub fn set_dependent_qmd(&mut self, next_qmd_va: u64) {
        assert!(next_qmd_va < (1u64 << 40), "DEPENDENT_QMD0 VA must fit in 40 bits");
        assert!(next_qmd_va & 0xFF == 0, "DEPENDENT_QMD0 VA must be 256-byte aligned");
        self.set_bits(141, 141, 1);
        self.set_bits(144, 142, 1); // QMD_SCHEDULE
        self.set_bits(145, 145, 1); // PREFETCH = TRUE
        self.set_bits(511, 480, next_qmd_va >> 8);
    }

    /// Disable hardware `DEPENDENT_QMD0` chaining on this QMD.
    pub fn clear_dependent_qmd(&mut self) {
        self.set_bits(141, 141, 0);
        self.set_bits(144, 142, 0);
        self.set_bits(145, 145, 0);
        self.set_bits(511, 480, 0);
    }

    /// Inspect the chained `DEPENDENT_QMD0` virtual address (if enabled).
    pub fn dependent_qmd_va(&self) -> Option<u64> {
        let enabled = (self.words[4] >> (141 - 128)) & 1;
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
        self.set_bits(415, 384, gx as u64); // CTA_RASTER_WIDTH (w12)
        self.set_bits(431, 416, gy as u64); // CTA_RASTER_HEIGHT (w13[15:0])
        self.set_bits(463, 448, gz as u64); // CTA_RASTER_DEPTH (w14[15:0])
    }

    pub fn set_block(&mut self, bx: u16, by: u16, bz: u16) {
        self.set_bits(607, 592, bx as u64); // CTA_THREAD_DIMENSION0 (w18[31:16])
        self.set_bits(623, 608, by as u64); // CTA_THREAD_DIMENSION1 (w19[15:0])
        self.set_bits(639, 624, bz as u64); // CTA_THREAD_DIMENSION2 (w19[31:16])
    }

    /// Set 49-bit program start VA (256-byte aligned) and `QMDV02_04` I-cache prefetch descriptor.
    pub fn set_program_addr(&mut self, addr: u64, prefetch_bytes: u32) {
        assert!(addr & 0xFF == 0, "Ampere program address must be 256-byte aligned");
        self.set_bits(1567, 1536, addr & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER (w48)
        self.set_bits(1584, 1568, (addr >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER (w49[16:0])
        let pf_addr = addr >> 8;
        self.set_bits(287, 256, pf_addr & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED (w08)
        self.set_bits(1000, 992, (pf_addr >> 32) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED (w31[8:0])
        let pf_units = ((prefetch_bytes + 255) >> 8).clamp(1, 0x1FF) as u64;
        self.set_bits(1009, 1001, pf_units); // PROGRAM_PREFETCH_SIZE (w31[17:9])
        self.set_bits(1011, 1010, 0); // PROGRAM_PREFETCH_TYPE = PREFETCH_LAUNCH (w31[19:18])
    }

    /// Configure registers, barriers (`w29[31:27]`), local memory (`w29[23:0]`, `w30[23:0]`),
    /// and GA100 shared-memory carveout (`[32, 64, 100, 132, 164]` KiB, max 64 warps/SM, 32 CTAs/SM).
    pub fn set_resources(
        &mut self,
        regs: u32,
        barriers: u32,
        smem_bytes: u32,
        slm_bytes: u32,
        threads_per_block: u32,
    ) {
        assert!(regs <= 255);
        self.set_bits(656, 648, regs as u64); // REGISTER_COUNT_V (w20[16:8])
        self.set_bits(959, 955, barriers.max(1).min(31) as u64); // BARRIER_COUNT (w29[31:27])
        let slm_aligned = (slm_bytes + 31) & !31;
        self.set_bits(951, 928, slm_aligned as u64); // SHADER_LOCAL_MEMORY_LOW_SIZE (w29[23:0])
        self.set_bits(983, 960, slm_aligned as u64); // SHADER_LOCAL_MEMORY_HIGH_SIZE (w30[23:0])

        let smem_aligned = (smem_bytes + 0xFF) & !0xFF;
        let max_smem_kb: u32 = 164;
        assert!(
            smem_aligned <= max_smem_kb * 1024,
            "Ampere sm_80 shared memory limit is {} KiB (got {} B)",
            max_smem_kb,
            smem_aligned
        );
        self.set_bits(561, 544, smem_aligned as u64); // SHARED_MEMORY_SIZE (w17[17:0])

        // Reserve 1 KiB (0x400) per CTA for hardware/driver SMEM overhead.
        let smem_for_cfg = (smem_aligned.max(0x400) + 0x400).min(max_smem_kb * 1024);
        let configs: [u32; 5] = [32, 64, 100, 132, 164];
        let min_kb = configs
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_for_cfg)
            .unwrap_or(max_smem_kb);
        let warps = (threads_per_block + 31) / 32;
        let max_blocks_by_warps = (64 / warps.max(1)).min(32).max(1);
        let target_blocks = if smem_aligned > 0 {
            max_blocks_by_warps.min((max_smem_kb * 1024) / smem_for_cfg).max(1)
        } else {
            1
        };
        let target_kb = configs
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_for_cfg * target_blocks)
            .unwrap_or(max_smem_kb);

        let min_cfg = ((min_kb / 4) + 1) as u64;
        let max_cfg = ((max_smem_kb / 4) + 1) as u64; // 0x2A (164 KiB)
        let target_cfg = ((target_kb / 4) + 1) as u64;
        self.set_bits(568, 562, min_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE (7 bits, w17[24:18])
        self.set_bits(575, 569, max_cfg); // MAX_SM_CONFIG_SHARED_MEM_SIZE (7 bits, w17[31:25])
        self.set_bits(663, 657, target_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE (7 bits, w20[23:17])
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

    /// Release semaphore 0 when the grid finishes (`NVC6C0_QMDV02_04`):
    /// `four_words == true` writes 16 bytes (`STRUCTURE_SIZE = 0`); `false` writes 1 word (`STRUCTURE_SIZE = 1`).
    pub fn set_release0(&mut self, addr: u64, payload: u32, four_words: bool) {
        assert!(addr < (1u64 << 40), "QMDV02_04 release0 address must fit in 40 bits");
        assert!(addr & 0xF == 0 || !four_words, "four-word release0 address must be 16-byte aligned");
        self.set_bits(138, 138, 1); // SEMAPHORE_RELEASE_ENABLE0 = TRUE
        self.set_bits(767, 736, addr & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER (w23)
        self.set_bits(775, 768, (addr >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER (w24[7:0])
        self.set_bits(799, 799, if four_words { 0 } else { 1 }); // RELEASE0_STRUCTURE_SIZE (w24[31])
        self.set_bits(831, 800, payload as u64); // RELEASE0_PAYLOAD (w25)
    }

    pub fn set_sass_version(&mut self, sass_version: u8) {
        self.set_bits(1023, 1016, sass_version as u64); // SASS_VERSION (w31[31:24])
    }

    pub fn set_barrier_count(&mut self, barriers: u32) {
        self.set_bits(959, 955, barriers.min(31) as u64); // BARRIER_COUNT (w29[31:27])
    }

    pub fn set_smem_cfg(&mut self, min_cfg: u64, target_cfg: u64, max_cfg: u64) {
        self.set_bits(568, 562, min_cfg & 0x7F); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(575, 569, max_cfg & 0x7F); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(663, 657, target_cfg & 0x7F); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 256) }
    }

    /// Format key `NVC6C0_QMDV02_04` SMEM/resource words for live diagnostics.
    pub fn format_smem_diag(&self) -> String {
        let smem_bytes = self.words[17] & 0x3_FFFF;
        let min_cfg = (self.words[17] >> 18) & 0x7F;
        let max_cfg = (self.words[17] >> 25) & 0x7F;
        let target_cfg = (self.words[20] >> 17) & 0x7F;
        let regs = (self.words[20] >> 8) & 0x1FF;
        let barriers = self.words[29] >> 27;
        let slm_low = self.words[29] & 0xFF_FFFF;
        let slm_high = self.words[30] & 0xFF_FFFF;
        let sass = self.words[31] >> 24;
        format!(
            "qmd=v02_04 w17={:#010x} w18={:#010x} w20={:#010x} w29={:#010x} w30={:#010x} w31={:#010x} [smem={}B min={:#x} target={:#x} max={:#x} regs={} bar={} slm=({},{}) sass={:#04x}]",
            self.words[17], self.words[18], self.words[20], self.words[29], self.words[30], self.words[31],
            smem_bytes, min_cfg, target_cfg, max_cfg, regs, barriers, slm_low, slm_high, sass
        )
    }
}

/// 256-byte (`64 x u32`) Ampere GA102..GA107 Queue Meta Data v03_00 descriptor
/// (`NVC7C0_QMDV03_00`), aligned to 256 bytes (`SEND_PCAS_A` shifts VA right by 8 bits).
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
        q.set_bits(663, 663, 0); // SHARED_ALLOCATION_ENABLE = FALSE (carveout config mode)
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

    /// Toggle `INVALIDATE_INSTRUCTION_CACHE` (bit 190) and `INVALIDATE_SHADER_CONSTANT_CACHE` (bit 191).
    pub fn set_icache_cinv_invalidate(&mut self, enable: bool) {
        let v = if enable { 1 } else { 0 };
        self.set_bits(190, 190, v);
        self.set_bits(191, 191, v);
    }

    /// Toggle `RUN_CTA_IN_ONE_SM_PARTITION` (bit 135).
    pub fn set_cta_in_one_sm_partition(&mut self, enable: bool) {
        self.set_bits(135, 135, if enable { 1 } else { 0 });
    }

    /// Configure shader local memory fields (`low_only` matches Mesa NVK, `high_only` matches `tinygrad`).
    pub fn set_slm_mode(&mut self, slm_bytes: u32, write_low: bool, write_high: bool) {
        let slm_aligned = (slm_bytes + 31) & !31;
        self.set_bits(759, 736, if write_low { slm_aligned as u64 } else { 0 });
        self.set_bits(1623, 1600, if write_high { slm_aligned as u64 } else { 0 });
    }

    /// Apply Mesa NVK minimal `NVC6C0_QMDV03_00` defaults for `0xC6C0` diagnostics:
    /// `QMD_GROUP_ID = 0`, `CWD_MEMBAR_TYPE = L1_NONE (0)`, `SAMPLER_INDEX = INDEPENDENTLY (0)`,
    /// cache invalidate bits `[191:186] = 0`, `SASS_VERSION = 0`.
    pub fn set_nvk_minimal_defaults(&mut self) {
        self.set_bits(133, 128, 0);
        self.clear_cache_invalidates();
        self.set_bits(369, 368, 0);
        self.set_bits(382, 382, 0);
        self.set_bits(1663, 1656, 0);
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
    /// - `is_sm80 == true` (GA100 A100/A30/CMP 170HX, `0xC6C0`): carveouts `[32, 64, 100, 132, 164]` KiB
    ///   (floor 32 KiB = `0x09` matching `0xC7C0` and `tinygrad` `ops_nv.py`, max `0x2A` = 164 KiB, max 64 warps/SM).
    /// - `is_sm80 == false` (GA102..GA107 RTX 3090/A6000/A40, `0xC7C0`): carveouts `[32, 64, 100]` KiB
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

        // Reserve 1 KiB (0x400) per CTA for hardware/driver SMEM overhead (matching qmd_ada.rs)
        // and keep GA100's carveout floor at 32 KiB (0x09) while retaining 132/164 KiB upper tiers.
        let smem_for_cfg = (smem_aligned.max(0x400) + 0x400).min(max_smem_kb * 1024);
        let sm80_configs: [u32; 5] = [32, 64, 100, 132, 164];
        let sm86_configs: [u32; 3] = [32, 64, 100];
        let configs: &[u32] = if is_sm80 { &sm80_configs } else { &sm86_configs };
        let min_kb = configs
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_for_cfg)
            .unwrap_or(max_smem_kb);
        let warps = (threads_per_block + 31) / 32;
        let max_warps_per_sm: u32 = if is_sm80 { 64 } else { 48 };
        // Hardware max resident CTAs/SM: GA100 (sm_80) = 32, GA102..GA107 (sm_86) = 16.
        // Without this clamp, 1-warp CTAs over-request carveout (e.g. 64 * 2 KiB -> 132 KiB on sm_80).
        let max_ctas_per_sm: u32 = if is_sm80 { 32 } else { 16 };
        let max_blocks_by_warps = (max_warps_per_sm / warps.max(1)).min(max_ctas_per_sm).max(1);
        let target_blocks = if smem_aligned > 0 {
            max_blocks_by_warps.min((max_smem_kb * 1024) / smem_for_cfg).max(1)
        } else {
            1
        };
        let target_kb = configs
            .iter()
            .copied()
            .find(|&kb| kb * 1024 >= smem_for_cfg * target_blocks)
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

    pub fn set_sass_version(&mut self, sass_version: u8) {
        self.set_bits(1663, 1656, sass_version as u64); // SASS_VERSION
    }

    pub fn set_barrier_count(&mut self, barriers: u32) {
        self.set_bits(767, 763, barriers.min(31) as u64); // BARRIER_COUNT (5 bits)
    }

    pub fn set_smem_cfg(&mut self, min_cfg: u64, target_cfg: u64, max_cfg: u64) {
        self.set_bits(567, 562, min_cfg & 0x3F); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(574, 569, max_cfg & 0x3F); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        self.set_bits(662, 657, target_cfg & 0x3F); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, 256) }
    }

    /// Format key `NVC6C0_QMDV03_00` / `NVC7C0_QMDV03_00` SMEM/resource words for live diagnostics.
    pub fn format_smem_diag(&self) -> String {
        let smem_bytes = self.words[17] & 0x3_FFFF;
        let min_cfg = (self.words[17] >> 18) & 0x3F;
        let max_cfg = (self.words[17] >> 25) & 0x3F;
        let target_cfg = (self.words[20] >> 17) & 0x3F;
        let shared_alloc_en = (self.words[20] >> 23) & 1;
        let regs = (self.words[20] >> 8) & 0x1FF;
        let barriers = self.words[23] >> 27;
        let sass = self.words[51] >> 24;
        format!(
            "w17={:#010x} w18={:#010x} w20={:#010x} w23={:#010x} w51={:#010x} [smem={}B min={:#x} target={:#x} max={:#x} alloc_en={} regs={} bar={} sass={:#04x}]",
            self.words[17], self.words[18], self.words[20], self.words[23], self.words[51],
            smem_bytes, min_cfg, target_cfg, max_cfg, shared_alloc_en, regs, barriers, sass
        )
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
        assert_eq!((q86.words[17] >> 18) & 0x3F, (100 / 4) + 1); // 64 KiB + 1 KiB CTA overhead -> 100 KiB
        assert_eq!((q86.words[17] >> 25) & 0x3F, 0x1A); // MAX=100 KiB (sm_86)
        q86.set_resources(48, 1, 63 * 1024, 0, 256, false);
        assert_eq!((q86.words[17] >> 18) & 0x3F, (64 / 4) + 1); // 63 KiB + 1 KiB -> 64 KiB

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

    #[test]
    fn test_qmd_v03_00_c6c0_smem_setup_invariants() {
        // Live GA100 (0xC6C0, A100-PCIe-80GB) OpenRM reports SM_VERSION=0x802 -> SASS_VERSION=0x82.
        let mut q_hmma = QmdV03_00::new(0x82);
        q_hmma.set_grid(1, 1, 1);
        q_hmma.set_block(32, 1, 1);
        q_hmma.set_resources(40, 1, 1024, 0, 32, true);
        assert_eq!(q_hmma.words[18] & 0xFF, 0x30); // QMD v3.0
        assert_eq!(q_hmma.words[51] >> 24, 0x82); // SASS_VERSION
        assert_eq!((q_hmma.words[20] >> 23) & 1, 0); // bit 663 SHARED_ALLOCATION_ENABLE=0
        assert_eq!(q_hmma.words[17] & 0x3_FFFF, 1024); // SHARED_MEMORY_SIZE=1024 B
        assert_eq!((q_hmma.words[17] >> 18) & 0x3F, (32 / 4) + 1); // MIN=32 KiB (0x09 >= 0x09)
        assert_eq!((q_hmma.words[17] >> 25) & 0x3F, 0x2A); // MAX=164 KiB (0x2A)
        assert_eq!((q_hmma.words[20] >> 17) & 0x3F, (64 / 4) + 1); // 32 CTAs/SM cap * (1 KiB + 1 KiB) = 64 KiB -> 0x11
        assert_eq!((q_hmma.words[20] >> 8) & 0x1FF, 40);
        assert_eq!(q_hmma.words[23] >> 27, 1); // BARRIER_COUNT=1

        // smem=0 on C6C0 also keeps MIN/TARGET at 32 KiB floor (never 8 KiB / 0x03).
        let mut q_zero = QmdV03_00::new(0x82);
        q_zero.set_resources(24, 1, 0, 0, 256, true);
        assert_eq!(q_zero.words[17] & 0x3_FFFF, 0);
        assert_eq!((q_zero.words[17] >> 18) & 0x3F, 9);
        assert_eq!((q_zero.words[20] >> 17) & 0x3F, 9);
        assert_eq!((q_zero.words[17] >> 25) & 0x3F, 0x2A);

        // smem=512 (cp_async_copy_sm8x) on C6C0: 32 CTAs/SM cap * 2 KiB = 64 KiB (0x11).
        let mut q_cp = QmdV03_00::new(0x82);
        q_cp.set_resources(32, 1, 512, 0, 32, true);
        assert_eq!(q_cp.words[17] & 0x3_FFFF, 512);
        assert_eq!((q_cp.words[17] >> 18) & 0x3F, 9);
        assert_eq!((q_cp.words[20] >> 17) & 0x3F, 0x11);

        // Max 164 KiB boundary clamps cleanly without overflow.
        let mut q_max = QmdV03_00::new(0x82);
        q_max.set_resources(64, 1, 164 * 1024, 0, 256, true);
        assert_eq!((q_max.words[17] >> 18) & 0x3F, 0x2A);
        assert_eq!((q_max.words[20] >> 17) & 0x3F, 0x2A);
        assert_eq!((q_max.words[17] >> 25) & 0x3F, 0x2A);

        // sm_86 (0xC7C0) hmma_16816_f32_sm8x: 16 CTAs/SM cap * 2 KiB = 32 KiB (0x09).
        let mut q86_hmma = QmdV03_00::new(AMPERE_SM86_SASS_VERSION);
        q86_hmma.set_resources(40, 1, 1024, 0, 32, false);
        assert_eq!((q86_hmma.words[17] >> 18) & 0x3F, 9);
        assert_eq!((q86_hmma.words[20] >> 17) & 0x3F, 9);
        assert_eq!((q86_hmma.words[17] >> 25) & 0x3F, 0x1A);
    }

    #[test]
    fn test_qmd_v02_04_matches_clc6c0qmd_and_live_a100_capture() {
        assert_eq!(std::mem::size_of::<QmdV02_04>(), 256);
        assert_eq!(std::mem::align_of::<QmdV02_04>(), 256);

        let bit_range = |q: &QmdV02_04, hi: usize, lo: usize| -> u64 {
            let mut val = 0u64;
            for b in (lo..=hi).rev() {
                val = (val << 1) | (((q.words[b / 32] >> (b % 32)) & 1) as u64);
            }
            val
        };

        // Reconstruct the live A100-SXM4-80GB `k_bar2<<<dim3(7,11,13), dim3(64,1,1)>>>`
        // `NVC6C0_QMDV02_04` capture word-for-word.
        let mut q = QmdV02_04::new(0x82);
        let prog_va = 0x0000_7edf_3128_4300u64;
        let cbuf0_va = 0x0000_7edf_3022_0000u64;
        let cbuf1_va = 0x0000_7edf_3001_0000u64;
        let cbuf7_va = 0x0000_7edf_3000_0000u64;
        let rel0_va = 0x0000_0002_05c3_ff7cu64;
        q.set_grid(7, 11, 13);
        q.set_block(64, 1, 1);
        q.set_program_addr(prog_va, 0x0a00); // 10 * 256 B
        q.set_resources(16, 1, 0x500, 0, 64);
        q.set_smem_cfg(0x11, 0x11, 0x2A); // live CUDA driver uses 64 KiB min/target, 164 KiB max
        q.set_bits(951, 928, 0); // SHADER_LOCAL_MEMORY_LOW_SIZE = 0
        q.set_bits(983, 960, 0x640); // SHADER_LOCAL_MEMORY_HIGH_SIZE = 0x640
        q.set_cbuf(0, cbuf0_va, 0x1900);
        q.set_cbuf(1, cbuf1_va, 0x0900);
        q.set_cbuf(7, cbuf7_va, 0x1_0000);
        q.set_release0(rel0_va, 6, false);

        // Live capture header/control words
        assert_eq!(q.words[4], 0x0000_047f); // group=0x3f, sm_global_cache=1, rel0_en=1
        assert_eq!(q.words[8], 0xdf31_2843); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        assert_eq!(q.words[11], 0x4401_0000 | (1 << 14)); // cwd_membar=1, api=1, sampler=1, rel_membar=1
        assert_eq!(q.words[12], 0x0000_0007); // CTA_RASTER_WIDTH = 7
        assert_eq!(q.words[13], 0x0000_000b); // CTA_RASTER_HEIGHT = 11
        assert_eq!(q.words[14], 0x0000_000d); // CTA_RASTER_DEPTH = 13
        assert_eq!(q.words[17], 0x5444_0500); // smem=0x500, min=0x11, max=0x2a
        assert_eq!(q.words[18], 0x0040_0024); // QMD v2.4, CTA_THREAD_DIMENSION0 = 64
        assert_eq!(q.words[19], 0x0001_0001); // dim1=1, dim2=1
        assert_eq!(q.words[20], 0x0022_1083); // cbuf_valid=0x83, regs=16, target=0x11
        assert_eq!(q.words[23], 0x05c3_ff7c); // RELEASE0_ADDRESS_LOWER
        assert_eq!(q.words[24], 0x8000_0002); // RELEASE0_ADDRESS_UPPER=2, ONE_WORD=1
        assert_eq!(q.words[25], 0x0000_0006); // RELEASE0_PAYLOAD=6
        assert_eq!(q.words[29], 0x0800_0000); // BARRIER_COUNT=1 at w29[31:27], SLM_LOW=0
        assert_eq!(q.words[30], 0x0000_0640); // SLM_HIGH=0x640
        assert_eq!(q.words[31], 0x8200_147e); // pf_hi=0x7e, pf_sz=0x0a, pf_type=0, sass=0x82
        assert_eq!(q.words[32], 0x3022_0000); // cbuf0 lo
        assert_eq!(q.words[33], 0x0c84_7edf); // cbuf0 hi + inv=1 + sz=0x1900
        assert_eq!(q.words[48], 0x3128_4300); // PROGRAM_ADDRESS_LOWER
        assert_eq!(q.words[49], 0x0000_7edf); // PROGRAM_ADDRESS_UPPER

        // Verify clc6c0qmd.h MW(hi:lo) bit coordinates on QmdV02_04 defaults
        let mut q2 = QmdV02_04::new(0x82);
        q2.set_resources(40, 5, 1024, 128, 32);
        assert_eq!(bit_range(&q2, 959, 955), 5); // BARRIER_COUNT (w29[31:27])
        assert_eq!(bit_range(&q2, 767, 763), 0); // NOT at QMDV03_00 offset w23[31:27]!
        assert_eq!(bit_range(&q2, 951, 928), 128); // SLM_LOW
        assert_eq!(bit_range(&q2, 983, 960), 128); // SLM_HIGH
        assert_eq!(bit_range(&q2, 568, 562), 0x09); // MIN=32 KiB
        assert_eq!(bit_range(&q2, 575, 569), 0x2A); // MAX=164 KiB
        assert_eq!(bit_range(&q2, 663, 657), 0x11); // 32 CTAs/SM * 2 KiB = 64 KiB
        assert_eq!(bit_range(&q2, 1023, 1016), 0x82); // SASS_VERSION
        assert_eq!(bit_range(&q2, 191, 186), 0x3F); // all 6 cache invalidates
        q2.set_dependent_qmd(0x0000_0034_5678_9A00);
        assert_eq!(bit_range(&q2, 141, 141), 1);
        assert_eq!(bit_range(&q2, 144, 142), 1);
        assert_eq!(bit_range(&q2, 145, 145), 1);
        assert_eq!(q2.dependent_qmd_va(), Some(0x0000_0034_5678_9A00));
        q2.clear_dependent_qmd();
        assert_eq!(q2.dependent_qmd_va(), None);
        assert!(q2.format_smem_diag().contains("qmd=v02_04"));
        assert!(q2.format_smem_diag().contains("bar=5"));
        assert!(q2.format_smem_diag().contains("sass=0x82"));
    }

    #[test]
    fn test_qmd_v03_00_matches_clc6c0qmd_header_bit_coordinates() {
        // Golden check against NVIDIA/open-gpu-doc classes/compute/clc6c0qmd.h (NVC6C0_QMDV03_00)
        // covering every bit range written by QmdV03_00:
        //   QMD_GROUP_ID                     MW(133:128)
        //   SM_GLOBAL_CACHING_ENABLE         MW(134:134)
        //   RUN_CTA_IN_ONE_SM_PARTITION      MW(135:135)
        //   INVALIDATE_*_CACHE               MW(191:186)
        //   PROGRAM_PREFETCH_ADDR_LOWER_SHF  MW(287:256)
        //   CWD_MEMBAR_TYPE                  MW(369:368)
        //   API_VISIBLE_CALL_LIMIT           MW(378:378)
        //   SAMPLER_INDEX                    MW(382:382)
        //   CTA_RASTER_WIDTH/HEIGHT/DEPTH    MW(415:384), MW(431:416), MW(463:448)
        //   DEPENDENT_QMD0_*                 MW(511:480), MW(512), MW(515:513), MW(516)
        //   SHARED_MEMORY_SIZE               MW(561:544)
        //   MIN/MAX_SM_CONFIG_SHARED_MEM     MW(567:562), MW(574:569) (reserved: 568, 575)
        //   QMD_VERSION / QMD_MAJOR_VERSION  MW(579:576), MW(583:580)
        //   CTA_THREAD_DIMENSION0/1/2        MW(607:592), MW(623:608), MW(639:624)
        //   CONSTANT_BUFFER_VALID(i)         MW(640+i:640+i)
        //   REGISTER_COUNT_V                 MW(656:648)
        //   TARGET_SM_CONFIG_SHARED_MEM_SIZE MW(662:657)
        //   SHARED_ALLOCATION_ENABLE         MW(663:663)
        //   SHADER_LOCAL_MEMORY_LOW_SIZE     MW(759:736)
        //   BARRIER_COUNT                    MW(767:763)
        //   RELEASE0_ADDRESS_LOWER/UPPER     MW(799:768), MW(807:800)
        //   RELEASE0_MEMBAR_TYPE/ENABLE      MW(819), MW(823)
        //   RELEASE0_PAYLOAD64B/STRUCT_SIZE  MW(829), MW(831:830)
        //   RELEASE0_PAYLOAD_LOWER/UPPER     MW(863:832), MW(895:864)
        //   CONSTANT_BUFFER_*(i)             MW(1024+i*64 .. 1087+i*64)
        //   PROGRAM_ADDRESS_LOWER/UPPER      MW(1567:1536), MW(1584:1568)
        //   SHADER_LOCAL_MEMORY_HIGH_SIZE    MW(1623:1600)
        //   PROGRAM_PREFETCH_ADDR_UPPER_SHF  MW(1640:1632)
        //   PROGRAM_PREFETCH_SIZE/TYPE       MW(1649:1641), MW(1651:1650)
        //   SASS_VERSION                     MW(1663:1656)
        let bit_range = |q: &QmdV03_00, hi: usize, lo: usize| -> u64 {
            let mut val = 0u64;
            for b in (lo..=hi).rev() {
                val = (val << 1) | (((q.words[b / 32] >> (b % 32)) & 1) as u64);
            }
            val
        };
        let mut q = QmdV03_00::new(0x82);
        let prog_va = 0x0001_2345_6789_AB00u64; // 49-bit VA, 256B aligned
        let cbuf0_va = 0x0000_0045_6789_0100u64;
        let cbuf2_va = 0x0000_0089_ABCD_0200u64;
        let rel_va = 0x0000_0076_5432_1000u64; // 40-bit VA, 16B aligned
        let dep_va = 0x0000_0034_5678_9A00u64; // 40-bit VA, 256B aligned
        q.set_grid(7, 5, 3);
        q.set_block(64, 4, 2);
        q.set_program_addr(prog_va, 4096);
        q.set_resources(40, 5, 512, 128, 32, true);
        q.set_cbuf(0, cbuf0_va, 0x300);
        q.set_cbuf(2, cbuf2_va, 0x500);
        q.set_release0(rel_va, 0x0102_0304_0506_0708, true);
        q.set_dependent_qmd(dep_va);

        assert_eq!(bit_range(&q, 133, 128), 0x3F);
        assert_eq!(bit_range(&q, 134, 134), 1);
        assert_eq!(bit_range(&q, 135, 135), 0);
        assert_eq!(bit_range(&q, 191, 186), 0x3F);
        assert_eq!(bit_range(&q, 287, 256), (prog_va >> 8) & 0xFFFF_FFFF);
        assert_eq!(bit_range(&q, 369, 368), 1);
        assert_eq!(bit_range(&q, 378, 378), 1);
        assert_eq!(bit_range(&q, 382, 382), 1);
        assert_eq!(bit_range(&q, 415, 384), 7);
        assert_eq!(bit_range(&q, 431, 416), 5);
        assert_eq!(bit_range(&q, 463, 448), 3);
        assert_eq!(bit_range(&q, 511, 480), dep_va >> 8);
        assert_eq!(bit_range(&q, 512, 512), 1);
        assert_eq!(bit_range(&q, 515, 513), 1);
        assert_eq!(bit_range(&q, 516, 516), 1);
        assert_eq!(bit_range(&q, 561, 544), 512);
        assert_eq!(bit_range(&q, 567, 562), 0x09); // 32 KiB
        assert_eq!(bit_range(&q, 568, 568), 0); // reserved
        assert_eq!(bit_range(&q, 574, 569), 0x2A); // 164 KiB
        assert_eq!(bit_range(&q, 575, 575), 0); // reserved
        assert_eq!(bit_range(&q, 579, 576), 0);
        assert_eq!(bit_range(&q, 583, 580), 3);
        assert_eq!(bit_range(&q, 607, 592), 64);
        assert_eq!(bit_range(&q, 623, 608), 4);
        assert_eq!(bit_range(&q, 639, 624), 2);
        assert_eq!(bit_range(&q, 640, 640), 1);
        assert_eq!(bit_range(&q, 641, 641), 0);
        assert_eq!(bit_range(&q, 642, 642), 1);
        assert_eq!(bit_range(&q, 656, 648), 40);
        assert_eq!(bit_range(&q, 662, 657), 0x11); // 64 KiB
        assert_eq!(bit_range(&q, 663, 663), 0); // carveout mode
        assert_eq!(bit_range(&q, 759, 736), 128);
        assert_eq!(bit_range(&q, 767, 763), 5);
        assert_eq!(bit_range(&q, 799, 768), rel_va & 0xFFFF_FFFF);
        assert_eq!(bit_range(&q, 807, 800), (rel_va >> 32) & 0xFF);
        assert_eq!(bit_range(&q, 819, 819), 1);
        assert_eq!(bit_range(&q, 823, 823), 1);
        assert_eq!(bit_range(&q, 829, 829), 1);
        assert_eq!(bit_range(&q, 831, 830), 0);
        assert_eq!(bit_range(&q, 863, 832), 0x0506_0708);
        assert_eq!(bit_range(&q, 895, 864), 0x0102_0304);
        for (idx, va, sz) in [(0usize, cbuf0_va, 0x300u64), (2usize, cbuf2_va, 0x500u64)] {
            let base = 1024 + idx * 64;
            assert_eq!(bit_range(&q, base + 31, base), va & 0xFFFF_FFFF);
            assert_eq!(bit_range(&q, base + 48, base + 32), (va >> 32) & 0x1_FFFF);
            assert_eq!(bit_range(&q, base + 50, base + 50), 1);
            assert_eq!(bit_range(&q, base + 63, base + 51), sz >> 4);
        }
        assert_eq!(bit_range(&q, 1567, 1536), prog_va & 0xFFFF_FFFF);
        assert_eq!(bit_range(&q, 1584, 1568), (prog_va >> 32) & 0x1_FFFF);
        assert_eq!(bit_range(&q, 1623, 1600), 128);
        assert_eq!(bit_range(&q, 1640, 1632), (prog_va >> 40) & 0x1FF);
        assert_eq!(bit_range(&q, 1649, 1641), 4096 >> 8);
        assert_eq!(bit_range(&q, 1651, 1650), 0);
        assert_eq!(bit_range(&q, 1663, 1656), 0x82);
        assert!(q.format_smem_diag().contains("smem=512B"));

        // Verify diagnostic mode helpers match clc6c0qmd.h
        q.set_cta_in_one_sm_partition(true);
        assert_eq!(bit_range(&q, 135, 135), 1);
        q.set_icache_cinv_invalidate(false);
        assert_eq!(bit_range(&q, 191, 186), 0x0F); // bits 190..191 cleared, 186..189 intact
        q.set_slm_mode(128, true, false);
        assert_eq!(bit_range(&q, 759, 736), 128);
        assert_eq!(bit_range(&q, 1623, 1600), 0);
        q.set_slm_mode(128, false, true);
        assert_eq!(bit_range(&q, 759, 736), 0);
        assert_eq!(bit_range(&q, 1623, 1600), 128);
        q.set_nvk_minimal_defaults();
        assert_eq!(bit_range(&q, 133, 128), 0);
        assert_eq!(bit_range(&q, 191, 186), 0);
        assert_eq!(bit_range(&q, 369, 368), 0);
        assert_eq!(bit_range(&q, 382, 382), 0);
        assert_eq!(bit_range(&q, 1663, 1656), 0);

        // Golden check against clc6c0.h NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_*
        assert_eq!(crate::nv_abi::NVC6C0_SEND_SIGNALING_PCAS2_B, 0x02C0);
        assert_eq!(crate::nv_abi::NVC6C0_SEND_SIGNALING_PCAS2_B_INVALIDATE_COPY_SCHEDULE, 0x3);
        assert_eq!(crate::nv_abi::NVC6C0_SEND_SIGNALING_PCAS2_B_PREFETCH_SCHEDULE, 0x9);
        assert_eq!(crate::nv_abi::NVC6C0_SEND_SIGNALING_PCAS2_B_INVALIDATE_PREFETCH_COPY_SCHEDULE, 0xA);
        assert_eq!(
            crate::nv_abi::NVC6C0_SEND_SIGNALING_PCAS2_B_INVALIDATE_PREFETCH_COPY_FORCE_REQUIRE_SCHEDULING,
            0xB
        );
    }
}
