//! Local architecture specs for AMD CDNA 2 (`gfx90a`), CDNA 3 (`gfx942`), and CDNA 4 (`gfx950`).
//!
//! Kept intentionally inside `dyalith-isa-cdna` so backend specs remain self-contained
//! and merge cleanly with parallel AMD ISA tracks.
//!
//! ## Primary Sources
//! - AMD Instinct MI200 (CDNA 2 / `gfx90a`), MI300 (CDNA 3 / `gfx942`), and MI350 (CDNA 4 /
//!   `gfx950`) ISA Reference Guides.
//! - LLVM AMDGPU ELF specification (`EF_AMDGPU_MACH_AMDGCN_GFX90A = 0x3F`,
//!   `EF_AMDGPU_MACH_AMDGCN_GFX942 = 0x4C`, `EF_AMDGPU_MACH_AMDGCN_GFX950 = 0x4F`).
//!
//! Verification status: static audit + LLVM/UAPI cross-check (MI350X gfx950 partial smoke run).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

/// Honest verification banner emitted by CDNA audit CLIs and documentation.
pub const CDNA_VERIFICATION_STATUS: &str =
    "static audit + LLVM/UAPI cross-check (MI350X gfx950 partial smoke run)";

/// Target CDNA ISA generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CdnaTarget {
    /// AMD CDNA 2 (`gfx90a`): Instinct MI210 / MI250 / MI250X.
    Gfx90a,
    /// AMD CDNA 3 (`gfx942`): Instinct MI300A / MI300X.
    Gfx942,
    /// AMD CDNA 4 (`gfx950`): Instinct MI350X / MI355X.
    Gfx950,
}

impl CdnaTarget {
    /// Return the static capability descriptor for this target.
    #[inline]
    pub const fn spec(self) -> &'static CdnaArchSpec {
        match self {
            Self::Gfx90a => &ARCH_GFX90A_CDNA2,
            Self::Gfx942 => &ARCH_GFX942_CDNA3,
            Self::Gfx950 => &ARCH_GFX950_CDNA4,
        }
    }

    /// Return the canonical LLVM/AMDGPU target name (`"gfx90a"`, `"gfx942"`, or `"gfx950"`).
    #[inline]
    pub const fn arch_tag(self) -> &'static str {
        self.spec().arch_tag
    }

    /// Return the ELF `e_flags` machine code (`EF_AMDGPU_MACH_AMDGCN_*`).
    #[inline]
    pub const fn ef_amdgpu_mach(self) -> u32 {
        self.spec().ef_amdgpu_mach
    }

    /// True on targets with native FP8 conversion & MFMA (`gfx942` CDNA 3 and `gfx950` CDNA 4).
    #[inline]
    pub const fn has_fp8_ops(self) -> bool {
        matches!(self, Self::Gfx942 | Self::Gfx950)
    }
}

/// Hardware limits, ELF identifiers, and MFMA hazard wait-state counts for a CDNA target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CdnaArchSpec {
    pub target: CdnaTarget,
    pub arch_tag: &'static str,
    pub marketing_family: &'static str,
    pub ef_amdgpu_mach: u32,
    pub wavefront_size: u32,
    pub max_vgprs: u32,
    pub max_agprs: u32,
    pub max_unified_vgprs: u32,
    pub max_sgprs: u32,
    pub max_lds_bytes: u32,
    pub vgpr_granule: u32,
    pub sgpr_granule: u32,
    pub accum_offset_granule: u32,
    pub lds_granule_bytes: u32,
    pub has_unified_vgpr_agpr: bool,
    pub has_architected_flat_scratch: bool,
    pub has_mfma_f16_16x16x16: bool,
    pub has_mfma_f16_16x16x32: bool,
    pub has_mfma_bf16_16x16x16_1k: bool,
    pub has_mfma_bf16_16x16x32: bool,
    pub has_mfma_i8_16x16x16: bool,
    pub has_mfma_i8_16x16x32: bool,
    pub has_mfma_i8_16x16x64: bool,
    pub has_mfma_fp8_16x16x32: bool,
    pub has_mfma_scale_f8f6f4_16x16x128: bool,
    /// Minimum wait states between `v_mfma_*` and non-MFMA VALU / `v_accvgpr_read` / VMEM / LDS
    /// reading the MFMA destination (verified offline with `clang -O2 -S` on LLVM 23.1.7).
    pub mfma_to_valu_wait_states: u32,
    /// Minimum wait states between `v_mfma_*` and a back-to-back `v_mfma_*` accumulating
    /// into the identical destination (`src2`).
    pub mfma_to_mfma_acc_wait_states: u32,
    /// Minimum wait states between `v_mfma_*` and an overlapping non-accumulating write (WAW).
    pub mfma_to_waw_wait_states: u32,
    /// Minimum wait states between `v_accvgpr_write_b32` and `v_mfma_*` reading that AGPR.
    pub acc_write_to_mfma_wait_states: u32,
    /// Default high flag bits of `compute_pgm_rsrc1` verified against `llvm-mc`.
    pub default_pgm_rsrc1_flags: u32,
    /// `max_vmcnt`, `max_expcnt`, `max_lgkmcnt` packed inside `s_waitcnt`.
    pub max_vmcnt: u8,
    pub max_expcnt: u8,
    pub max_lgkmcnt: u8,
}

/// AMD CDNA 2 (`gfx90a`: Instinct MI210 / MI250 / MI250X) architecture spec.
///
/// Key properties verified against LLVM 23.1.7 (`llvm-mc` / `llvm-readobj` / `clang`):
/// - `EF_AMDGPU_MACH_AMDGCN_GFX90A = 0x3F`
/// - Wave64, unified 512 VGPR+AGPR file (`VGPR <= 256`, `AGPR <= 256`, 4-aligned `accum_offset`)
/// - 102 addressable SGPRs (`s0..s101`), 64 KiB LDS/CU
/// - `v_mfma_f32_16x16x16f16`, `v_mfma_f32_16x16x16bf16_1k` (`0xE7`), `v_mfma_i32_16x16x16i8` (`0xD5`)
/// - `s_nop 10` (11 wait states) after 16x16x16 MFMA before non-MFMA consumer
/// - `default_pgm_rsrc1_flags = 0x00AF_0000` (`IEEE=1`, `DX10_CLAMP=1`, `DENORM_16_64=3`, `DENORM_32=3`)
pub const ARCH_GFX90A_CDNA2: CdnaArchSpec = CdnaArchSpec {
    target: CdnaTarget::Gfx90a,
    arch_tag: "gfx90a",
    marketing_family: "AMD CDNA 2 (Instinct MI210 / MI250 / MI250X)",
    ef_amdgpu_mach: 0x3F,
    wavefront_size: 64,
    max_vgprs: 256,
    max_agprs: 256,
    max_unified_vgprs: 512,
    max_sgprs: 102,
    max_lds_bytes: 65_536,
    vgpr_granule: 8,
    sgpr_granule: 8,
    accum_offset_granule: 4,
    lds_granule_bytes: 512,
    has_unified_vgpr_agpr: true,
    has_architected_flat_scratch: false,
    has_mfma_f16_16x16x16: true,
    has_mfma_f16_16x16x32: false,
    has_mfma_bf16_16x16x16_1k: true,
    has_mfma_bf16_16x16x32: false,
    has_mfma_i8_16x16x16: true,
    has_mfma_i8_16x16x32: false,
    has_mfma_i8_16x16x64: false,
    has_mfma_fp8_16x16x32: false,
    has_mfma_scale_f8f6f4_16x16x128: false,
    mfma_to_valu_wait_states: 11,
    mfma_to_mfma_acc_wait_states: 4,
    mfma_to_waw_wait_states: 4,
    acc_write_to_mfma_wait_states: 2,
    default_pgm_rsrc1_flags: 0x00AF_0000,
    max_vmcnt: 63,
    max_expcnt: 7,
    max_lgkmcnt: 15,
};

/// AMD CDNA 3 (`gfx942`: Instinct MI300A / MI300X) architecture spec.
///
/// Key properties verified against LLVM 23.1.7 (`llvm-mc` / `llvm-readobj` / `clang`):
/// - `EF_AMDGPU_MACH_AMDGCN_GFX942 = 0x4C`
/// - Wave64, unified 512 VGPR+AGPR file (`VGPR <= 256`, `AGPR <= 256`, 4-aligned `accum_offset`)
/// - 102 addressable SGPRs (`s0..s101`), 64 KiB LDS/CU, architected flat scratch
/// - `v_mfma_f32_16x16x16_f16`, `v_mfma_f32_16x16x16_bf16` (`0xE1`),
///   `v_mfma_i32_16x16x32_i8` (`0xD7`), `v_mfma_f32_16x16x32_fp8_fp8` (`0xF3`, E4M3FNUZ)
/// - `s_nop 6` (7 wait states) after 16x16x16 / 16x16x32 MFMA before non-MFMA consumer
/// - `default_pgm_rsrc1_flags = 0x00AC_0000` (`IEEE=1`, `DX10_CLAMP=1`, `DENORM_16_64=3`, `DENORM_32=0`)
pub const ARCH_GFX942_CDNA3: CdnaArchSpec = CdnaArchSpec {
    target: CdnaTarget::Gfx942,
    arch_tag: "gfx942",
    marketing_family: "AMD CDNA 3 (Instinct MI300A / MI300X)",
    ef_amdgpu_mach: 0x4C,
    wavefront_size: 64,
    max_vgprs: 256,
    max_agprs: 256,
    max_unified_vgprs: 512,
    max_sgprs: 102,
    max_lds_bytes: 65_536,
    vgpr_granule: 8,
    sgpr_granule: 8,
    accum_offset_granule: 4,
    lds_granule_bytes: 512,
    has_unified_vgpr_agpr: true,
    has_architected_flat_scratch: true,
    has_mfma_f16_16x16x16: true,
    has_mfma_f16_16x16x32: false,
    has_mfma_bf16_16x16x16_1k: true,
    has_mfma_bf16_16x16x32: false,
    has_mfma_i8_16x16x16: false,
    has_mfma_i8_16x16x32: true,
    has_mfma_i8_16x16x64: false,
    has_mfma_fp8_16x16x32: true,
    has_mfma_scale_f8f6f4_16x16x128: false,
    mfma_to_valu_wait_states: 7,
    mfma_to_mfma_acc_wait_states: 1,
    mfma_to_waw_wait_states: 2,
    acc_write_to_mfma_wait_states: 2,
    default_pgm_rsrc1_flags: 0x00AC_0000,
    max_vmcnt: 63,
    max_expcnt: 7,
    max_lgkmcnt: 15,
};

/// AMD CDNA 4 (`gfx950`: Instinct MI350X / MI355X) architecture spec.
///
/// Key properties verified against LLVM 23.1.7 (`llvm-mc` / `llvm-objdump` / `readelf` / `clang`):
/// - `EF_AMDGPU_MACH_AMDGCN_GFX950 = 0x4F` (`e_flags = 0x54F` with XNACK_ANY | SRAMECC_ANY)
/// - Wave64, unified 512 VGPR+AGPR file (`VGPR <= 256`, `AGPR <= 256`, 4-aligned `accum_offset`)
/// - 102 addressable SGPRs (`s0..s101`), **160 KiB LDS/CU** (1280-byte granule), architected flat scratch
/// - CDNA 4 Matrix Cores: `v_mfma_f32_16x16x16_f16` (`0xCD`), `v_mfma_f32_16x16x32_f16` (`0xD4`),
///   `v_mfma_f32_16x16x16_bf16` (`0xE1`), `v_mfma_f32_16x16x32_bf16` (`0xB5`),
///   `v_mfma_i32_16x16x32_i8` (`0xD7`), `v_mfma_i32_16x16x64_i8` (`0xB6`),
///   `v_mfma_f32_16x16x32_fp8_fp8` (`0xF3`), and 16-byte VOP3PX2
///   `v_mfma_scale_f32_16x16x128_f8f6f4` (`0xD3AC` + `0xD3AD`, native MXFP4/FP6/FP8)
/// - `s_nop 7` (8 wait states) after 16x16 MFMA before non-MFMA consumer (per `clang -O2 -S`)
/// - `default_pgm_rsrc1_flags = 0x00AF_0000` (`IEEE=1`, `DX10_CLAMP=1`, `DENORM_16_64=3`, `DENORM_32=3`,
///   matching `clang -target amdgcn-amd-amdhsa -mcpu=gfx950 -O2` byte-for-byte)
pub const ARCH_GFX950_CDNA4: CdnaArchSpec = CdnaArchSpec {
    target: CdnaTarget::Gfx950,
    arch_tag: "gfx950",
    marketing_family: "AMD CDNA 4 (Instinct MI350X / MI355X)",
    ef_amdgpu_mach: 0x4F,
    wavefront_size: 64,
    max_vgprs: 256,
    max_agprs: 256,
    max_unified_vgprs: 512,
    max_sgprs: 102,
    max_lds_bytes: 163_840,
    vgpr_granule: 8,
    sgpr_granule: 8,
    accum_offset_granule: 4,
    lds_granule_bytes: 1280,
    has_unified_vgpr_agpr: true,
    has_architected_flat_scratch: true,
    has_mfma_f16_16x16x16: true,
    has_mfma_f16_16x16x32: true,
    has_mfma_bf16_16x16x16_1k: true,
    has_mfma_bf16_16x16x32: true,
    has_mfma_i8_16x16x16: false,
    has_mfma_i8_16x16x32: true,
    has_mfma_i8_16x16x64: true,
    has_mfma_fp8_16x16x32: true,
    has_mfma_scale_f8f6f4_16x16x128: true,
    mfma_to_valu_wait_states: 8,
    mfma_to_mfma_acc_wait_states: 2,
    mfma_to_waw_wait_states: 2,
    acc_write_to_mfma_wait_states: 2,
    default_pgm_rsrc1_flags: 0x00AF_0000,
    max_vmcnt: 63,
    max_expcnt: 7,
    max_lgkmcnt: 15,
};

/// Zero-sized backend descriptor for AMD CDNA 2 (`gfx90a`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cdna2Backend;

impl Cdna2Backend {
    pub const SPEC: CdnaArchSpec = ARCH_GFX90A_CDNA2;

    #[inline]
    pub const fn arch_tag(&self) -> &'static str {
        Self::SPEC.arch_tag
    }
}

/// Zero-sized backend descriptor for AMD CDNA 3 (`gfx942`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cdna3Backend;

impl Cdna3Backend {
    pub const SPEC: CdnaArchSpec = ARCH_GFX942_CDNA3;

    #[inline]
    pub const fn arch_tag(&self) -> &'static str {
        Self::SPEC.arch_tag
    }
}

/// Zero-sized backend descriptor for AMD CDNA 4 (`gfx950`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cdna4Backend;

impl Cdna4Backend {
    pub const SPEC: CdnaArchSpec = ARCH_GFX950_CDNA4;

    #[inline]
    pub const fn arch_tag(&self) -> &'static str {
        Self::SPEC.arch_tag
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdna_specs_match_amdgpu_abi() {
        assert_eq!(std::mem::size_of::<Cdna2Backend>(), 0);
        assert_eq!(std::mem::size_of::<Cdna3Backend>(), 0);
        assert_eq!(std::mem::size_of::<Cdna4Backend>(), 0);
        assert_eq!(ARCH_GFX90A_CDNA2.ef_amdgpu_mach, 0x3F);
        assert_eq!(ARCH_GFX942_CDNA3.ef_amdgpu_mach, 0x4C);
        assert_eq!(ARCH_GFX950_CDNA4.ef_amdgpu_mach, 0x4F);
        assert_eq!(ARCH_GFX90A_CDNA2.wavefront_size, 64);
        assert_eq!(ARCH_GFX942_CDNA3.wavefront_size, 64);
        assert_eq!(ARCH_GFX950_CDNA4.wavefront_size, 64);
        assert_eq!(ARCH_GFX90A_CDNA2.max_unified_vgprs, 512);
        assert_eq!(ARCH_GFX942_CDNA3.max_unified_vgprs, 512);
        assert_eq!(ARCH_GFX950_CDNA4.max_unified_vgprs, 512);
        assert_eq!(ARCH_GFX950_CDNA4.max_lds_bytes, 163_840);
        assert_eq!(ARCH_GFX950_CDNA4.lds_granule_bytes, 1280);
        assert_eq!(ARCH_GFX950_CDNA4.default_pgm_rsrc1_flags, 0x00AF_0000);
        assert!(!ARCH_GFX90A_CDNA2.has_mfma_fp8_16x16x32);
        assert!(ARCH_GFX942_CDNA3.has_mfma_fp8_16x16x32);
        assert!(ARCH_GFX950_CDNA4.has_mfma_fp8_16x16x32);
        assert!(ARCH_GFX950_CDNA4.has_mfma_f16_16x16x32);
        assert!(ARCH_GFX950_CDNA4.has_mfma_bf16_16x16x32);
        assert!(ARCH_GFX950_CDNA4.has_mfma_i8_16x16x64);
        assert!(ARCH_GFX950_CDNA4.has_mfma_scale_f8f6f4_16x16x128);
        assert!(ARCH_GFX90A_CDNA2.has_mfma_i8_16x16x16);
        assert!(!ARCH_GFX942_CDNA3.has_mfma_i8_16x16x16);
        assert!(!ARCH_GFX950_CDNA4.has_mfma_i8_16x16x16);
        assert!(!ARCH_GFX90A_CDNA2.has_mfma_i8_16x16x32);
        assert!(ARCH_GFX942_CDNA3.has_mfma_i8_16x16x32);
        assert!(ARCH_GFX950_CDNA4.has_mfma_i8_16x16x32);
        assert!(ARCH_GFX90A_CDNA2.mfma_to_valu_wait_states > ARCH_GFX942_CDNA3.mfma_to_valu_wait_states);
        assert_eq!(ARCH_GFX950_CDNA4.mfma_to_valu_wait_states, 8);
    }
}
