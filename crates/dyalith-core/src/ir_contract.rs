//! Multi-architecture IR, exactness obligation, and backend contract types.
//!
//! ## Scientific Lineage
//! - **I. Ya. Akushskii & D. I. Yuditskii** (*Mashinnaya arifmetika v ostatochnykh klassakh*,
//!   Sovetskoe Radio, Moscow, 1968; T-340A (1960–1963), 5E53) alongside A. Svoboda & M. Valach
//!   (1955–1957) and H. L. Garner (1959) — carry-free modular/RNS integer accumulation.
//! - **K. Ozaki et al.** (*Numerical Algorithms* 59(1):95–118, 2012), **FP4 Radix-13**
//!   (`arXiv:2608.06812`), and **Khattak & Mikaitis** (`arXiv:2512.07004`). See `FOUNDATIONS.md`.
//!
//! Defines three zero-cost layers shared across target backends in this engine:
//! - **Layer 1 (Exact-Integer Tensor IR metadata):** value-range anchors,
//!   integer accumulator exactness proofs, floating-point characterization
//!   gates, and the `arXiv:2608.06812` base-13 MXFP4 limb contract.
//! - **Layer 2 (Schedule IR metadata):** tile geometry, pipeline depth,
//!   async copy mode, and shared-memory feasibility checks against [`ArchCaps`].
//! - **Layer 3 (Backend trait):** [`IsaBackend`] and [`AuditLimits`].

/// Global memory to shared memory copy mechanism supported by a target SM family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncCopyMode {
    /// Synchronous register-staged global loads (`LDG` -> `STS`).
    Sync,
    /// Ampere/Ada asynchronous global-to-shared copy (`cp.async`).
    CpAsync,
    /// Hopper/Blackwell Tensor Memory Accelerator asynchronous bulk copy (`TMA`).
    Tma,
}

impl AsyncCopyMode {
    #[inline]
    const fn rank(self) -> u8 {
        match self {
            Self::Sync => 0,
            Self::CpAsync => 1,
            Self::Tma => 2,
        }
    }

    /// Returns `true` when `self` can execute on hardware advertising `max_mode`.
    #[inline]
    pub const fn is_supported_by(self, max_mode: Self) -> bool {
        self.rank() <= max_mode.rank()
    }
}

/// Host kernel-driver / resource-manager control plane used to drive a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlPlaneKind {
    /// Proprietary NVIDIA RM for Maxwell (`sm_50` GM107/GM108 & `sm_52` GM200/GM204/GM206).
    /// Uses `MAXWELL_CHANNEL_GPFIFO_A (0xB06F)` BAR1 USERD doorbells, `MAXWELL_COMPUTE_A/B
    /// (0xB0C0/0xB1C0)`, `MAXWELL_DMA_COPY_A (0xB0B5)`, and `QMDV01_07`.
    ProprietaryRmMaxwell,
    /// Proprietary NVIDIA RM for Pascal (`sm_60`/`sm_61`), covered by R580 LTSB.
    /// Uses `PASCAL_CHANNEL_GPFIFO_A (0xC06F)` BAR1 USERD doorbells and `QMDV02_01`.
    ProprietaryRmPascal,
    /// Proprietary NVIDIA RM for Volta (`sm_70`), covered by R580 LTSB until
    /// June 2028. Open kernel modules and mainline `nova` are GSP-only (`sm_75+`).
    ProprietaryRmVolta,
    /// GSP-backed open kernel modules / mainline `nova` control plane (`sm_75+`).
    OpenRmGsp,
    /// Upstream Linux kernel `amdkfd` (`/dev/kfd`) + `amdgpu` DRM render node control plane
    /// driving user-mode HSA AQL packet queues via doorbell MMIO (zero ROCm/HIP/HSA runtime).
    AmdKfdAql,
    /// Host CPU mock control plane for offline verification and tests.
    MockCpu,
}

/// Primary matrix multiply-accumulate instruction family for a target backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmaFamily {
    /// `sm_50`/`sm_52` (Maxwell GM10x/GM20x) pure FP32 `FFMA` + `XMAD` + `SHFL` path
    /// (no `IDP4A` and no `HFMA2`/`HADD2`/`HMUL2`).
    MaxwellFfma,
    /// `sm_60` (GP100 / Tesla P100) native 2× packed FP16 `HFMA2`/`HADD2`/`HMUL2` (no `IDP4A`).
    PascalFp16x2,
    /// `sm_70` `HMMA.884` (`mma.sync.m8n8k4.f16`) with 23-bit fraction truncation.
    MmaSyncM8n8k4Fp16,
    /// `sm_61`/`sm_70+` exact 4-way signed/unsigned int8 dot product (`IDP.4A` / `IDP4A`).
    Idp4aExactI32,
    /// `sm_75+` exact `s8 x s8 -> s32` IMMA (eliminates weight digit planes for `E2M1 x 2`).
    MmaSyncImmaS8,
    /// `sm_80`/`sm_86`/`sm_89` `mma.sync.m16n8k32.s8`.
    MmaSyncM16n8k32S8,
    /// `sm_90a` Hopper warpgroup MMA (`wgmma`) for FP8 or S8.
    WgmmaFp8OrS8,
    /// `sm_120a` consumer / RTX PRO Blackwell block-scaled `mma.sync.m16n8k64` MXFP4 (no `tcgen05`).
    MmaSyncM16n8k64Mxf4BlockScale,
    /// `sm_100a` datacenter Blackwell `tcgen05.mma` (`kind::i8`, `kind::mxf4`, `mxf4nvf4`, `mxf8f6f4` + TMEM).
    Tcgen05Mma,
    /// AMD Vega 20 (`gfx906`) / RDNA2 (`gfx1030`) dot-product family (`v_dot4_i32_i8`, `v_dot2_f32_f16`).
    AmdDotI8F16,
    /// AMD CDNA2 (`gfx90a`) / CDNA3 (`gfx942`) / CDNA4 (`gfx950`) 16×16 Matrix Fused Multiply-Add (`v_mfma_*_16x16*`).
    AmdMfma16x16,
    /// AMD RDNA3 (`gfx1100`) / RDNA4 (`gfx1200`) 16×16 Wave Matrix Multiply-Accumulate (`v_wmma_*_16x16*`).
    AmdWmma16x16,
}

/// Hardware capabilities and auditor limits for an SM architecture family.
///
/// `sm_count` is intentionally `Option<u32>` and set to `None` in architecture
/// family constants; callers populate it at runtime from device discovery
/// rather than hardcoding a single SKU count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchCaps {
    pub arch_tag: &'static str,
    pub sm_count: Option<u32>,
    pub reserved_top_gprs: u32,
    pub max_smem_bytes: u32,
    pub max_regs_per_thread: u32,
    pub max_barriers: u32,
    pub async_copy: AsyncCopyMode,
    pub control_plane: ControlPlaneKind,
    pub primary_mma: MmaFamily,
    pub has_tcgen05: bool,
    pub has_tmem: bool,
    pub supports_bf16_tc: bool,
    pub supports_fp8_tc: bool,
    pub supports_fp4_tc: bool,
    pub supports_imma_s8: bool,
}

/// Maxwell GM107/GM108 (`sm_50`, GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10)
/// architecture capabilities.
///
/// Per-CTA max shared memory is 48 KiB (`49_152` B; 64 KiB/SM), 0 hardware-reserved top GPRs,
/// pure `FFMA` + `XMAD` + `SHFL` only (no `IDP4A`, no `HFMA2`, no `MUFU.SQRT`), proprietary RM.
pub const ARCH_SM50_MAXWELL: ArchCaps = ArchCaps {
    arch_tag: "sm_50",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 49_152,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::ProprietaryRmMaxwell,
    primary_mma: MmaFamily::MaxwellFfma,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: false,
};

/// Maxwell GM200/GM204/GM206 (`sm_52`, Tesla M40 12/24 GB, Tesla M60 / M4, GTX TITAN X Maxwell,
/// GTX 980 Ti / 980 / 970 / 960 / 950, Quadro M4000..M6000) architecture capabilities.
///
/// Per-CTA max shared memory is 48 KiB (`49_152` B; 96 KiB/SM), 0 hardware-reserved top GPRs,
/// pure `FFMA` + `XMAD` + `SHFL` only (no `IDP4A`, no `HFMA2`), proprietary RM.
pub const ARCH_SM52_MAXWELL: ArchCaps = ArchCaps {
    arch_tag: "sm_52",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 49_152,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::ProprietaryRmMaxwell,
    primary_mma: MmaFamily::MaxwellFfma,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: false,
};

/// Pascal GP100 (`sm_60`, Tesla P100) architecture capabilities.
///
/// Per-CTA max shared memory is 48 KiB (`49_152` B; 64 KiB/SM), 0 hardware-reserved
/// top GPRs, native 2× packed FP16 `HFMA2`/`HADD2`/`HMUL2`, NO `IDP4A`, proprietary RM.
pub const ARCH_SM60_PASCAL_GP100: ArchCaps = ArchCaps {
    arch_tag: "sm_60",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 49_152,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::ProprietaryRmPascal,
    primary_mma: MmaFamily::PascalFp16x2,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: false,
};

/// Pascal GP102/GP104/GP106 (`sm_61`, GTX 1070/1080 Ti, Tesla P40/P4, P102/P104/P106)
/// architecture capabilities.
///
/// Per-CTA max shared memory is 48 KiB (`49_152` B; 96 KiB/SM), 0 hardware-reserved
/// top GPRs, native 4-way INT8 `IDP.4A` (up to 47 TOPS on Tesla P40), degraded 1/64-rate
/// `HFMA2`, proprietary RM.
pub const ARCH_SM61_PASCAL: ArchCaps = ArchCaps {
    arch_tag: "sm_61",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 49_152,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::ProprietaryRmPascal,
    primary_mma: MmaFamily::Idp4aExactI32,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: false,
};

/// Volta (`sm_70`) architecture capabilities.
///
/// Per-SM max shared memory is 96 KiB (`98_304` B), top 2 allocated GPRs per
/// thread are reserved by hardware, and the control plane is proprietary RM.
pub const ARCH_SM70_VOLTA: ArchCaps = ArchCaps {
    arch_tag: "sm_70",
    sm_count: None,
    reserved_top_gprs: 2,
    max_smem_bytes: 98_304,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::ProprietaryRmVolta,
    primary_mma: MmaFamily::MmaSyncM8n8k4Fp16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: false,
};

/// Turing (`sm_75`) architecture capabilities (GSP open RM, exact `s8` IMMA).
pub const ARCH_SM75_TURING: ArchCaps = ArchCaps {
    arch_tag: "sm_75",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::MmaSyncImmaS8,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// Ampere (`sm_80`) architecture capabilities (GA100: A100 40/80 GB, A30, CMP 170HX, A800;
/// `cp.async`, BF16 TC, FP64 `DMMA.884`, `m16n8k32.s8`, 164 KiB SMEM/SM).
pub const ARCH_SM80_AMPERE: ArchCaps = ArchCaps {
    arch_tag: "sm_80",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 167_936,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::CpAsync,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::MmaSyncM16n8k32S8,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// Ampere (`sm_86`) architecture capabilities (GA102/GA103/GA104/GA106/GA107:
/// RTX 3090/3090 Ti/3080/3070/3060, RTX A6000/A5000/A4000, A40, A10;
/// `cp.async`, BF16 TC, `m16n8k32.s8`, 100 KiB SMEM/SM, no full-rate FP64 DMMA).
pub const ARCH_SM86_AMPERE: ArchCaps = ArchCaps {
    arch_tag: "sm_86",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 102_400,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::CpAsync,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::MmaSyncM16n8k32S8,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// Ada Lovelace (`sm_89`) architecture capabilities (`cp.async`, BF16 + FP8 TC).
pub const ARCH_SM89_ADA: ArchCaps = ArchCaps {
    arch_tag: "sm_89",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 102_400,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::CpAsync,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::MmaSyncM16n8k32S8,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// Hopper (`sm_90a`) architecture capabilities (`TMA`, `wgmma`, BF16 + FP8 TC).
pub const ARCH_SM90A_HOPPER: ArchCaps = ArchCaps {
    arch_tag: "sm_90a",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 233_472,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Tma,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::WgmmaFp8OrS8,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// Datacenter Blackwell (`sm_100a`) capabilities (`TMA`, `tcgen05.mma`, TMEM, FP4 TC).
pub const ARCH_SM100A_BLACKWELL_DC: ArchCaps = ArchCaps {
    arch_tag: "sm_100a",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 233_472,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Tma,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::Tcgen05Mma,
    has_tcgen05: true,
    has_tmem: true,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: true,
    supports_imma_s8: true,
};

/// Consumer / RTX PRO Blackwell (`sm_120a`) capabilities (`TMA`, block-scaled MXFP4, no `tcgen05`/TMEM).
pub const ARCH_SM120A_BLACKWELL_WORKSTATION: ArchCaps = ArchCaps {
    arch_tag: "sm_120a",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 102_400,
    max_regs_per_thread: 255,
    max_barriers: 16,
    async_copy: AsyncCopyMode::Tma,
    control_plane: ControlPlaneKind::OpenRmGsp,
    primary_mma: MmaFamily::MmaSyncM16n8k64Mxf4BlockScale,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: true,
    supports_imma_s8: true,
};

// ---------------------------------------------------------------------------
// AMD AMDGCN / CDNA / RDNA architecture capability descriptors
//
// Primary sources:
// - AMD Vega 7nm (gfx906), CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950),
//   RDNA2 (gfx1030), RDNA3 (gfx1100), and RDNA4 (gfx1200) Open ISA Reference Guides.
// - Verified register ceilings and MMA instructions cross-checked against
//   LLVM AMDGPU backend (`llvm-mc -triple=amdgcn-amd-amdhsa`).
//
// Verification status: statically audited + LLVM/UAPI cross-verified
// (NOT yet tested on physical AMD silicon).
// ---------------------------------------------------------------------------

/// AMD-specific architectural parameters extending vendor-neutral [`ArchCaps`]
/// without altering existing NVIDIA descriptor layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdArchLimits {
    pub arch_tag: &'static str,
    pub wavefront_size: u32,
    pub max_vgprs: u32,
    pub max_sgprs: u32,
    pub max_agprs: u32,
    pub lds_bytes_per_cu: u32,
    pub architected_flat_scratch: bool,
    pub supports_bf16_matrix: bool,
    pub supports_fp8_matrix: bool,
    pub supports_int8_matrix: bool,
}

/// AMD Vega 20 (`gfx906`, Radeon VII / Instinct MI50 / MI60) architecture capabilities.
///
/// Wavefront64, 64 KiB LDS/CU, 256 VGPRs, 102 SGPRs (`s0..s101`), 0 AGPRs,
/// `v_dot4_i32_i8` / `v_dot2_f32_f16` dot products (no MFMA/BF16/FP8).
pub const ARCH_GFX906_VEGA20: ArchCaps = ArchCaps {
    arch_tag: "gfx906",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdDotI8F16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// AMD CDNA2 (`gfx90a`, Instinct MI210 / MI250 / MI250X) architecture capabilities.
///
/// Wavefront64, 64 KiB LDS/CU, 256 VGPRs + 256 AGPRs (512 unified), 102 SGPRs (`s0..s101`),
/// 16×16 MFMA for FP16/BF16/INT8 (no FP8).
pub const ARCH_GFX90A_CDNA2: ArchCaps = ArchCaps {
    arch_tag: "gfx90a",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdMfma16x16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// AMD CDNA3 (`gfx942`, Instinct MI300X / MI300A / MI325X) architecture capabilities.
///
/// Wavefront64, 64 KiB LDS/CU, 256 VGPRs + 256 AGPRs (512 unified), 102 SGPRs (`s0..s101`),
/// architected flat scratch, 16×16 MFMA for FP16/BF16/FP8/INT8.
pub const ARCH_GFX942_CDNA3: ArchCaps = ArchCaps {
    arch_tag: "gfx942",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdMfma16x16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// AMD CDNA4 (`gfx950`, Instinct MI350X / MI355X) architecture capabilities.
///
/// Wavefront64, 160 KiB LDS/CU (`163_840` B), 256 VGPRs + 256 AGPRs (512 unified),
/// 102 SGPRs (`s0..s101`), architected flat scratch, 16×16 MFMA for FP16/BF16/FP8/INT8
/// (including double-K `16x16x32` FP16/BF16, `16x16x64` INT8, and scaled MXFP4/FP8 `16x16x128`).
pub const ARCH_GFX950_CDNA4: ArchCaps = ArchCaps {
    arch_tag: "gfx950",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 163_840,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdMfma16x16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: true,
    supports_imma_s8: true,
};

/// AMD RDNA2 (`gfx1030`, RX 6800/6900 XT / W6800) architecture capabilities.
///
/// Wavefront32 default (64 optional), 64 KiB LDS/CU (128 KiB/WGP), 256 VGPRs,
/// 106 SGPRs (`s0..s105`), 0 AGPRs, `v_dot4_i32_i8` / `v_dot2_f32_f16` (no WMMA/BF16/FP8).
pub const ARCH_GFX1030_RDNA2: ArchCaps = ArchCaps {
    arch_tag: "gfx1030",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdDotI8F16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: false,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// AMD RDNA3 (`gfx1100`, RX 7900 XTX / W7900) architecture capabilities.
///
/// Wavefront32 default (64 optional), 64 KiB LDS/CU (128 KiB/WGP), 256 VGPRs,
/// 106 SGPRs (`s0..s105`), 0 AGPRs, architected flat scratch, 16×16 WMMA for FP16/BF16/INT8.
pub const ARCH_GFX1100_RDNA3: ArchCaps = ArchCaps {
    arch_tag: "gfx1100",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdWmma16x16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: false,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// AMD RDNA4 (`gfx1200`, RX 9070 / 9070 XT) architecture capabilities.
///
/// Wavefront32 default (64 optional), 64 KiB LDS/CU (128 KiB/WGP), 256 VGPRs,
/// 106 SGPRs (`s0..s105`), 0 AGPRs, architected flat scratch, 16×16 WMMA for FP16/BF16/FP8/INT8.
pub const ARCH_GFX1200_RDNA4: ArchCaps = ArchCaps {
    arch_tag: "gfx1200",
    sm_count: None,
    reserved_top_gprs: 0,
    max_smem_bytes: 65_536,
    max_regs_per_thread: 256,
    max_barriers: 1,
    async_copy: AsyncCopyMode::Sync,
    control_plane: ControlPlaneKind::AmdKfdAql,
    primary_mma: MmaFamily::AmdWmma16x16,
    has_tcgen05: false,
    has_tmem: false,
    supports_bf16_tc: true,
    supports_fp8_tc: true,
    supports_fp4_tc: false,
    supports_imma_s8: true,
};

/// Exact AMD register, LDS, wavefront, and matrix limits for all 7 target AMD architectures.
pub const AMD_ARCH_LIMITS: [AmdArchLimits; 7] = [
    AmdArchLimits {
        arch_tag: "gfx906",
        wavefront_size: 64,
        max_vgprs: 256,
        max_sgprs: 102,
        max_agprs: 0,
        lds_bytes_per_cu: 65_536,
        architected_flat_scratch: false,
        supports_bf16_matrix: false,
        supports_fp8_matrix: false,
        supports_int8_matrix: true,
    },
    AmdArchLimits {
        arch_tag: "gfx90a",
        wavefront_size: 64,
        max_vgprs: 256,
        max_sgprs: 102,
        max_agprs: 256,
        lds_bytes_per_cu: 65_536,
        architected_flat_scratch: false,
        supports_bf16_matrix: true,
        supports_fp8_matrix: false,
        supports_int8_matrix: true,
    },
    AmdArchLimits {
        arch_tag: "gfx942",
        wavefront_size: 64,
        max_vgprs: 256,
        max_sgprs: 102,
        max_agprs: 256,
        lds_bytes_per_cu: 65_536,
        architected_flat_scratch: true,
        supports_bf16_matrix: true,
        supports_fp8_matrix: true,
        supports_int8_matrix: true,
    },
    AmdArchLimits {
        arch_tag: "gfx950",
        wavefront_size: 64,
        max_vgprs: 256,
        max_sgprs: 102,
        max_agprs: 256,
        lds_bytes_per_cu: 163_840,
        architected_flat_scratch: true,
        supports_bf16_matrix: true,
        supports_fp8_matrix: true,
        supports_int8_matrix: true,
    },
    AmdArchLimits {
        arch_tag: "gfx1030",
        wavefront_size: 32,
        max_vgprs: 256,
        max_sgprs: 106,
        max_agprs: 0,
        lds_bytes_per_cu: 65_536,
        architected_flat_scratch: false,
        supports_bf16_matrix: false,
        supports_fp8_matrix: false,
        supports_int8_matrix: true,
    },
    AmdArchLimits {
        arch_tag: "gfx1100",
        wavefront_size: 32,
        max_vgprs: 256,
        max_sgprs: 106,
        max_agprs: 0,
        lds_bytes_per_cu: 65_536,
        architected_flat_scratch: true,
        supports_bf16_matrix: true,
        supports_fp8_matrix: false,
        supports_int8_matrix: true,
    },
    AmdArchLimits {
        arch_tag: "gfx1200",
        wavefront_size: 32,
        max_vgprs: 256,
        max_sgprs: 106,
        max_agprs: 0,
        lds_bytes_per_cu: 65_536,
        architected_flat_scratch: true,
        supports_bf16_matrix: true,
        supports_fp8_matrix: true,
        supports_int8_matrix: true,
    },
];

/// Look up AMD register, wavefront, LDS, and matrix limits by `arch_tag`.
pub fn amd_arch_limits(arch_tag: &str) -> Option<AmdArchLimits> {
    AMD_ARCH_LIMITS.iter().copied().find(|l| l.arch_tag == arch_tag)
}

// ---------------------------------------------------------------------------
// Layer 1: Exact-Integer Tensor IR metadata
// ---------------------------------------------------------------------------

/// Default minimum randomized MMA probes required to clear [`FpCharacterizationGate`].
pub const MIN_FP_CHARACTERIZATION_MMAS: u64 = 100_000_000;

/// Layer 1 signed integer range and shared exponent anchor for a tensor operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueRangeSpec {
    pub bit_width: u8,
    pub signed_min: i64,
    pub signed_max: i64,
    pub exponent_anchor: i16,
}

/// Proof obligation asserting a dot-product accumulation fits a signed accumulator
/// without wraparound or saturation: `k_dim * abs_a_max * abs_b_max < 2^(acc_bits - 1)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactnessObligation {
    pub k_dim: u32,
    pub abs_a_max: u32,
    pub abs_b_max: u32,
    pub acc_bits: u8,
}

impl ExactnessObligation {
    /// Worst-case absolute accumulation `k_dim * abs_a_max * abs_b_max` using
    /// saturating `u128` arithmetic (mathematically exact for all `u32` inputs
    /// since `(u32::MAX)^3 < 2^96 < u128::MAX`).
    #[inline]
    pub const fn max_abs_sum_u128(&self) -> u128 {
        let per_term = (self.abs_a_max as u128).saturating_mul(self.abs_b_max as u128);
        (self.k_dim as u128).saturating_mul(per_term)
    }

    /// Returns `true` if `|sum| < 2^(acc_bits - 1)` holds for all admissible inputs.
    ///
    /// Returns `false` for invalid accumulator widths (`acc_bits == 0 || acc_bits > 127`).
    /// For example, `s8 x s8 -> s32` (`abs_a_max = 128`, `abs_b_max = 128`,
    /// `acc_bits = 32`) passes at `k_dim = 131_071` and fails at `k_dim = 131_072`.
    #[inline]
    pub const fn is_proven_exact(&self) -> bool {
        if self.acc_bits == 0 || self.acc_bits > 127 {
            return false;
        }
        let signed_bound = 1u128 << (self.acc_bits - 1);
        self.max_abs_sum_u128() < signed_bound
    }
}

/// Empirical hardware characterization gate for non-integer FP Tensor Core paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FpCharacterizationGate {
    pub min_random_mmas: u64,
    pub observed_random_mmas: u64,
    pub mismatches: u64,
}

impl Default for FpCharacterizationGate {
    fn default() -> Self {
        Self {
            min_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            observed_random_mmas: 0,
            mismatches: 0,
        }
    }
}

impl FpCharacterizationGate {
    /// Returns `true` iff at least `min_random_mmas` probes ran with zero mismatches.
    #[inline]
    pub const fn is_cleared(&self) -> bool {
        self.observed_random_mmas >= self.min_random_mmas && self.mismatches == 0
    }
}

/// Ozaki base-13 MXFP4 limb decomposition contract (`arXiv:2608.06812`).
///
/// E2M1 magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` doubled into exact integers
/// span `[-12, 12]`, giving a maximum absolute magnitude of `12` and radix `13`.
/// Floating-point Tensor Core execution of these limbs requires clearing
/// [`FpCharacterizationGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OzakiBase13Mxfp4Spec {
    pub limb_radix: u8,
    pub e2m1_doubled_abs_max: u8,
    pub requires_char_gate: bool,
}

impl OzakiBase13Mxfp4Spec {
    pub const DEFAULT: Self = Self {
        limb_radix: 13,
        e2m1_doubled_abs_max: 12,
        requires_char_gate: true,
    };
}

impl Default for OzakiBase13Mxfp4Spec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

// ---------------------------------------------------------------------------
// Layer 2: Schedule IR metadata
// ---------------------------------------------------------------------------

/// Hardware-independent tile schedule metadata checked against [`ArchCaps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleTileSpec {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub pipeline_stages: u8,
    pub async_copy: AsyncCopyMode,
    pub shared_mem_bytes: u32,
    pub num_warps: u16,
}

impl ScheduleTileSpec {
    /// Returns `true` when shared-memory usage and copy mode fit `caps`.
    #[inline]
    pub const fn fits_arch(&self, caps: &ArchCaps) -> bool {
        self.shared_mem_bytes <= caps.max_smem_bytes
            && self.async_copy.is_supported_by(caps.async_copy)
    }
}

// ---------------------------------------------------------------------------
// Layer 3: Backend trait & auditor limits
// ---------------------------------------------------------------------------

/// Static per-architecture limits consumed by kernel binary/IR auditors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuditLimits {
    pub max_smem_bytes: u32,
    pub reserved_top_gprs: u32,
    pub max_regs_per_thread: u32,
    pub max_barriers: u32,
}

impl AuditLimits {
    /// Derives auditor limits directly from an [`ArchCaps`] descriptor.
    #[inline]
    pub const fn from_arch_caps(caps: &ArchCaps) -> Self {
        Self {
            max_smem_bytes: caps.max_smem_bytes,
            reserved_top_gprs: caps.reserved_top_gprs,
            max_regs_per_thread: caps.max_regs_per_thread,
            max_barriers: caps.max_barriers,
        }
    }
}

/// Target ISA backend contract implementing kernel auditing and launch defaults.
pub trait IsaBackend: Send + Sync + 'static {
    const CAPS: ArchCaps;
    type KernelBlob: Send + Sync;
    type AuditStats;

    fn arch_tag(&self) -> &'static str;

    #[inline]
    fn audit_limits(&self) -> AuditLimits {
        AuditLimits::from_arch_caps(&Self::CAPS)
    }

    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>>;

    #[inline]
    fn streamk_default_ctas(&self, sm_count: u32) -> u32 {
        sm_count.saturating_mul(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_ARCHES: [ArchCaps; 7] = [
        ARCH_SM70_VOLTA,
        ARCH_SM75_TURING,
        ARCH_SM80_AMPERE,
        ARCH_SM89_ADA,
        ARCH_SM90A_HOPPER,
        ARCH_SM100A_BLACKWELL_DC,
        ARCH_SM120A_BLACKWELL_WORKSTATION,
    ];

    #[test]
    fn arch_capability_matrix_invariants() {
        for caps in ALL_ARCHES {
            assert_eq!(
                caps.sm_count, None,
                "{} must not hardcode sm_count",
                caps.arch_tag
            );
            assert!(caps.max_smem_bytes > 0);
            assert_eq!(caps.max_regs_per_thread, 255);
            assert_eq!(caps.max_barriers, 16);
        }

        // Volta (sm_70): proprietary RM, top-2 reserved GPRs, Sync copy, no IMMA/BF16/FP8/FP4.
        assert_eq!(ARCH_SM70_VOLTA.arch_tag, "sm_70");
        assert_eq!(ARCH_SM70_VOLTA.reserved_top_gprs, 2);
        assert_eq!(ARCH_SM70_VOLTA.max_smem_bytes, 98_304);
        assert_eq!(ARCH_SM70_VOLTA.async_copy, AsyncCopyMode::Sync);
        assert_eq!(
            ARCH_SM70_VOLTA.control_plane,
            ControlPlaneKind::ProprietaryRmVolta
        );
        assert_eq!(ARCH_SM70_VOLTA.primary_mma, MmaFamily::MmaSyncM8n8k4Fp16);
        assert!(!ARCH_SM70_VOLTA.has_tcgen05);
        assert!(!ARCH_SM70_VOLTA.has_tmem);
        assert!(!ARCH_SM70_VOLTA.supports_bf16_tc);
        assert!(!ARCH_SM70_VOLTA.supports_fp8_tc);
        assert!(!ARCH_SM70_VOLTA.supports_fp4_tc);
        assert!(!ARCH_SM70_VOLTA.supports_imma_s8);

        // sm_75+ families use OpenRmGsp and support exact s8 IMMA.
        for caps in &ALL_ARCHES[1..] {
            assert_eq!(caps.control_plane, ControlPlaneKind::OpenRmGsp);
            assert!(caps.supports_imma_s8);
        }

        assert_eq!(ARCH_SM75_TURING.primary_mma, MmaFamily::MmaSyncImmaS8);
        assert_eq!(ARCH_SM75_TURING.async_copy, AsyncCopyMode::Sync);
        assert!(!ARCH_SM75_TURING.supports_bf16_tc);

        assert_eq!(ARCH_SM80_AMPERE.async_copy, AsyncCopyMode::CpAsync);
        assert_eq!(ARCH_SM80_AMPERE.primary_mma, MmaFamily::MmaSyncM16n8k32S8);
        assert!(ARCH_SM80_AMPERE.supports_bf16_tc);
        assert!(!ARCH_SM80_AMPERE.supports_fp8_tc);
        assert!(!ARCH_SM80_AMPERE.supports_fp4_tc);

        assert_eq!(ARCH_SM89_ADA.async_copy, AsyncCopyMode::CpAsync);
        assert!(ARCH_SM89_ADA.supports_bf16_tc);
        assert!(ARCH_SM89_ADA.supports_fp8_tc);
        assert!(!ARCH_SM89_ADA.supports_fp4_tc);

        assert_eq!(ARCH_SM90A_HOPPER.async_copy, AsyncCopyMode::Tma);
        assert_eq!(ARCH_SM90A_HOPPER.primary_mma, MmaFamily::WgmmaFp8OrS8);
        assert!(ARCH_SM90A_HOPPER.supports_bf16_tc);
        assert!(ARCH_SM90A_HOPPER.supports_fp8_tc);
        assert!(!ARCH_SM90A_HOPPER.supports_fp4_tc);
        assert!(!ARCH_SM90A_HOPPER.has_tcgen05);
        assert!(!ARCH_SM90A_HOPPER.has_tmem);

        // Critical Blackwell split: sm_100a has tcgen05 + TMEM, sm_120a does NOT.
        assert_eq!(ARCH_SM100A_BLACKWELL_DC.async_copy, AsyncCopyMode::Tma);
        assert_eq!(ARCH_SM100A_BLACKWELL_DC.primary_mma, MmaFamily::Tcgen05Mma);
        assert!(ARCH_SM100A_BLACKWELL_DC.has_tcgen05);
        assert!(ARCH_SM100A_BLACKWELL_DC.has_tmem);
        assert!(ARCH_SM100A_BLACKWELL_DC.supports_fp4_tc);

        assert_eq!(
            ARCH_SM120A_BLACKWELL_WORKSTATION.async_copy,
            AsyncCopyMode::Tma
        );
        assert_eq!(
            ARCH_SM120A_BLACKWELL_WORKSTATION.primary_mma,
            MmaFamily::MmaSyncM16n8k64Mxf4BlockScale
        );
        assert!(!ARCH_SM120A_BLACKWELL_WORKSTATION.has_tcgen05);
        assert!(!ARCH_SM120A_BLACKWELL_WORKSTATION.has_tmem);
        assert!(ARCH_SM120A_BLACKWELL_WORKSTATION.supports_fp4_tc);
    }

    #[test]
    fn exactness_obligation_boundaries() {
        // s8 x s8 -> s32: K * 128 * 128 < 2^31
        let s8_ok = ExactnessObligation {
            k_dim: 131_071,
            abs_a_max: 128,
            abs_b_max: 128,
            acc_bits: 32,
        };
        let s8_fail = ExactnessObligation {
            k_dim: 131_072,
            ..s8_ok
        };
        assert_eq!(s8_ok.max_abs_sum_u128(), 2_147_467_264);
        assert!(s8_ok.is_proven_exact());
        assert_eq!(s8_fail.max_abs_sum_u128(), 2_147_483_648);
        assert!(!s8_fail.is_proven_exact());

        // E2M1 x 2 exact integers (abs_max = 12)
        let ozaki = OzakiBase13Mxfp4Spec::default();
        assert_eq!(ozaki.limb_radix, 13);
        assert_eq!(ozaki.e2m1_doubled_abs_max, 12);
        assert!(ozaki.requires_char_gate);
        assert_eq!(ozaki, OzakiBase13Mxfp4Spec::DEFAULT);

        let e2m1_ok = ExactnessObligation {
            k_dim: 14_913_080,
            abs_a_max: u32::from(ozaki.e2m1_doubled_abs_max),
            abs_b_max: u32::from(ozaki.e2m1_doubled_abs_max),
            acc_bits: 32,
        };
        let e2m1_fail = ExactnessObligation {
            k_dim: 14_913_081,
            ..e2m1_ok
        };
        assert_eq!(e2m1_ok.max_abs_sum_u128(), 2_147_483_520);
        assert!(e2m1_ok.is_proven_exact());
        assert_eq!(e2m1_fail.max_abs_sum_u128(), 2_147_483_664);
        assert!(!e2m1_fail.is_proven_exact());

        let mixed_s8_e2m1_ok = ExactnessObligation {
            k_dim: 1_398_101,
            abs_a_max: 128,
            abs_b_max: 12,
            acc_bits: 32,
        };
        let mixed_s8_e2m1_fail = ExactnessObligation {
            k_dim: 1_398_102,
            ..mixed_s8_e2m1_ok
        };
        assert_eq!(mixed_s8_e2m1_ok.max_abs_sum_u128(), 2_147_483_136);
        assert!(mixed_s8_e2m1_ok.is_proven_exact());
        assert_eq!(mixed_s8_e2m1_fail.max_abs_sum_u128(), 2_147_484_672);
        assert!(!mixed_s8_e2m1_fail.is_proven_exact());

        // Accumulator width guards
        let acc_zero = ExactnessObligation {
            k_dim: 0,
            abs_a_max: 0,
            abs_b_max: 0,
            acc_bits: 0,
        };
        let acc_128 = ExactnessObligation {
            acc_bits: 128,
            ..acc_zero
        };
        let acc_1_zero = ExactnessObligation {
            acc_bits: 1,
            ..acc_zero
        };
        let acc_1_one = ExactnessObligation {
            k_dim: 1,
            abs_a_max: 1,
            abs_b_max: 1,
            acc_bits: 1,
        };
        let acc_127_max = ExactnessObligation {
            k_dim: u32::MAX,
            abs_a_max: u32::MAX,
            abs_b_max: u32::MAX,
            acc_bits: 127,
        };
        assert!(!acc_zero.is_proven_exact());
        assert!(!acc_128.is_proven_exact());
        assert!(acc_1_zero.is_proven_exact());
        assert!(!acc_1_one.is_proven_exact());
        assert!(acc_127_max.is_proven_exact());

        let range = ValueRangeSpec {
            bit_width: 4,
            signed_min: -12,
            signed_max: 12,
            exponent_anchor: -1,
        };
        assert_eq!(range.bit_width, 4);
        assert_eq!(range.signed_min, -12);
        assert_eq!(range.signed_max, 12);
        assert_eq!(range.exponent_anchor, -1);
    }

    #[test]
    fn fp_characterization_gate_checks() {
        let default_gate = FpCharacterizationGate::default();
        assert_eq!(default_gate.min_random_mmas, MIN_FP_CHARACTERIZATION_MMAS);
        assert!(!default_gate.is_cleared());

        let too_few = FpCharacterizationGate {
            min_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            observed_random_mmas: MIN_FP_CHARACTERIZATION_MMAS - 1,
            mismatches: 0,
        };
        assert!(!too_few.is_cleared());

        let with_mismatch = FpCharacterizationGate {
            min_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            observed_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            mismatches: 1,
        };
        assert!(!with_mismatch.is_cleared());

        let exact_pass = FpCharacterizationGate {
            min_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            observed_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            mismatches: 0,
        };
        assert!(exact_pass.is_cleared());

        let over_pass = FpCharacterizationGate {
            min_random_mmas: MIN_FP_CHARACTERIZATION_MMAS,
            observed_random_mmas: MIN_FP_CHARACTERIZATION_MMAS + 50_000_000,
            mismatches: 0,
        };
        assert!(over_pass.is_cleared());
    }

    #[test]
    fn schedule_tile_fits_arch_checks() {
        let sync_96k = ScheduleTileSpec {
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            pipeline_stages: 2,
            async_copy: AsyncCopyMode::Sync,
            shared_mem_bytes: 98_304,
            num_warps: 8,
        };
        assert!(sync_96k.fits_arch(&ARCH_SM70_VOLTA));
        assert!(!sync_96k.fits_arch(&ARCH_SM75_TURING));
        assert!(sync_96k.fits_arch(&ARCH_SM80_AMPERE));

        let sync_over_96k = ScheduleTileSpec {
            shared_mem_bytes: 98_305,
            ..sync_96k
        };
        assert!(!sync_over_96k.fits_arch(&ARCH_SM70_VOLTA));

        let cp_async_64k = ScheduleTileSpec {
            async_copy: AsyncCopyMode::CpAsync,
            shared_mem_bytes: 65_536,
            ..sync_96k
        };
        assert!(!cp_async_64k.fits_arch(&ARCH_SM70_VOLTA));
        assert!(!cp_async_64k.fits_arch(&ARCH_SM75_TURING));
        assert!(cp_async_64k.fits_arch(&ARCH_SM80_AMPERE));
        assert!(cp_async_64k.fits_arch(&ARCH_SM89_ADA));
        assert!(cp_async_64k.fits_arch(&ARCH_SM90A_HOPPER));
        assert!(cp_async_64k.fits_arch(&ARCH_SM100A_BLACKWELL_DC));
        assert!(cp_async_64k.fits_arch(&ARCH_SM120A_BLACKWELL_WORKSTATION));

        let tma_228k = ScheduleTileSpec {
            async_copy: AsyncCopyMode::Tma,
            shared_mem_bytes: 233_472,
            pipeline_stages: 4,
            ..sync_96k
        };
        assert!(!tma_228k.fits_arch(&ARCH_SM80_AMPERE));
        assert!(!tma_228k.fits_arch(&ARCH_SM89_ADA));
        assert!(tma_228k.fits_arch(&ARCH_SM90A_HOPPER));
        assert!(tma_228k.fits_arch(&ARCH_SM100A_BLACKWELL_DC));
        assert!(!tma_228k.fits_arch(&ARCH_SM120A_BLACKWELL_WORKSTATION));

        let tma_100k = ScheduleTileSpec {
            shared_mem_bytes: 102_400,
            ..tma_228k
        };
        assert!(tma_100k.fits_arch(&ARCH_SM120A_BLACKWELL_WORKSTATION));
        let tma_over_100k = ScheduleTileSpec {
            shared_mem_bytes: 102_401,
            ..tma_228k
        };
        assert!(!tma_over_100k.fits_arch(&ARCH_SM120A_BLACKWELL_WORKSTATION));
    }

    #[test]
    fn isa_backend_default_methods_and_audit_limits() {
        struct MockVoltaBackend;

        impl IsaBackend for MockVoltaBackend {
            const CAPS: ArchCaps = ARCH_SM70_VOLTA;
            type KernelBlob = u32;
            type AuditStats = u32;

            fn arch_tag(&self) -> &'static str {
                Self::CAPS.arch_tag
            }

            fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
                if *k <= self.audit_limits().max_regs_per_thread {
                    Ok(*k)
                } else {
                    Err(vec![format!("reg count {} exceeds limit", k)])
                }
            }
        }

        let backend = MockVoltaBackend;
        assert_eq!(backend.arch_tag(), "sm_70");
        assert_eq!(
            backend.audit_limits(),
            AuditLimits {
                max_smem_bytes: 98_304,
                reserved_top_gprs: 2,
                max_regs_per_thread: 255,
                max_barriers: 16,
            }
        );
        assert_eq!(backend.audit_kernel(&64), Ok(64));
        assert!(backend.audit_kernel(&256).is_err());
        assert_eq!(backend.streamk_default_ctas(80), 160);
        assert_eq!(backend.streamk_default_ctas(u32::MAX), u32::MAX);
    }

    #[test]
    fn amd_arch_capability_matrix_invariants() {
        let amd_arches = [
            ARCH_GFX906_VEGA20,
            ARCH_GFX90A_CDNA2,
            ARCH_GFX942_CDNA3,
            ARCH_GFX950_CDNA4,
            ARCH_GFX1030_RDNA2,
            ARCH_GFX1100_RDNA3,
            ARCH_GFX1200_RDNA4,
        ];

        for caps in amd_arches {
            assert_eq!(caps.sm_count, None, "{} must not hardcode CU count", caps.arch_tag);
            let expected_lds = if caps.arch_tag == "gfx950" {
                163_840
            } else {
                65_536
            };
            assert_eq!(caps.max_smem_bytes, expected_lds);
            assert_eq!(caps.max_regs_per_thread, 256);
            assert_eq!(caps.reserved_top_gprs, 0);
            assert_eq!(caps.async_copy, AsyncCopyMode::Sync);
            assert_eq!(caps.control_plane, ControlPlaneKind::AmdKfdAql);
            assert!(!caps.has_tcgen05);
            assert!(!caps.has_tmem);
            assert_eq!(caps.supports_fp4_tc, caps.arch_tag == "gfx950");
            assert!(caps.supports_imma_s8);

            let lim = amd_arch_limits(caps.arch_tag).expect("missing AMD limits");
            assert_eq!(lim.lds_bytes_per_cu, expected_lds);
            assert_eq!(lim.max_vgprs, 256);
            assert_eq!(lim.supports_bf16_matrix, caps.supports_bf16_tc);
            assert_eq!(lim.supports_fp8_matrix, caps.supports_fp8_tc);
            assert_eq!(lim.supports_int8_matrix, caps.supports_imma_s8);
        }

        assert_eq!(ARCH_GFX906_VEGA20.primary_mma, MmaFamily::AmdDotI8F16);
        assert!(!ARCH_GFX906_VEGA20.supports_bf16_tc);
        assert!(!ARCH_GFX906_VEGA20.supports_fp8_tc);
        assert_eq!(amd_arch_limits("gfx906").unwrap().wavefront_size, 64);
        assert_eq!(amd_arch_limits("gfx906").unwrap().max_sgprs, 102);
        assert_eq!(amd_arch_limits("gfx906").unwrap().max_agprs, 0);

        assert_eq!(ARCH_GFX90A_CDNA2.primary_mma, MmaFamily::AmdMfma16x16);
        assert!(ARCH_GFX90A_CDNA2.supports_bf16_tc);
        assert!(!ARCH_GFX90A_CDNA2.supports_fp8_tc);
        assert_eq!(amd_arch_limits("gfx90a").unwrap().max_agprs, 256);
        assert!(!amd_arch_limits("gfx90a").unwrap().architected_flat_scratch);

        assert_eq!(ARCH_GFX942_CDNA3.primary_mma, MmaFamily::AmdMfma16x16);
        assert!(ARCH_GFX942_CDNA3.supports_bf16_tc);
        assert!(ARCH_GFX942_CDNA3.supports_fp8_tc);
        assert_eq!(amd_arch_limits("gfx942").unwrap().max_agprs, 256);
        assert!(amd_arch_limits("gfx942").unwrap().architected_flat_scratch);

        assert_eq!(ARCH_GFX950_CDNA4.primary_mma, MmaFamily::AmdMfma16x16);
        assert_eq!(ARCH_GFX950_CDNA4.max_smem_bytes, 163_840);
        assert!(ARCH_GFX950_CDNA4.supports_bf16_tc);
        assert!(ARCH_GFX950_CDNA4.supports_fp8_tc);
        assert!(ARCH_GFX950_CDNA4.supports_fp4_tc);
        assert_eq!(amd_arch_limits("gfx950").unwrap().max_agprs, 256);
        assert_eq!(amd_arch_limits("gfx950").unwrap().lds_bytes_per_cu, 163_840);
        assert!(amd_arch_limits("gfx950").unwrap().architected_flat_scratch);

        assert_eq!(ARCH_GFX1030_RDNA2.primary_mma, MmaFamily::AmdDotI8F16);
        assert!(!ARCH_GFX1030_RDNA2.supports_bf16_tc);
        assert!(!ARCH_GFX1030_RDNA2.supports_fp8_tc);
        assert_eq!(amd_arch_limits("gfx1030").unwrap().wavefront_size, 32);
        assert_eq!(amd_arch_limits("gfx1030").unwrap().max_sgprs, 106);

        assert_eq!(ARCH_GFX1100_RDNA3.primary_mma, MmaFamily::AmdWmma16x16);
        assert!(ARCH_GFX1100_RDNA3.supports_bf16_tc);
        assert!(!ARCH_GFX1100_RDNA3.supports_fp8_tc);
        assert!(amd_arch_limits("gfx1100").unwrap().architected_flat_scratch);

        assert_eq!(ARCH_GFX1200_RDNA4.primary_mma, MmaFamily::AmdWmma16x16);
        assert!(ARCH_GFX1200_RDNA4.supports_bf16_tc);
        assert!(ARCH_GFX1200_RDNA4.supports_fp8_tc);
        assert!(amd_arch_limits("gfx1200").unwrap().architected_flat_scratch);
    }
}
