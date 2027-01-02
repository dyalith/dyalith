//! Multi-architecture runtime dispatch binding [`GpuHal`], [`IsaBackend`], and [`TopologyDiscovery`].
//!
//! Unifies Maxwell (`sm_50`/`sm_52`, proprietary RM), Pascal (`sm_60`/`sm_61`, proprietary RM),
//! Volta (`sm_70`, proprietary RM), Ada Lovelace (`sm_89`, GSP Open RM), and consumer/workstation
//! Blackwell (`sm_120a`, GSP Open RM) behind zero-cost static-dispatch traits without introducing
//! any runtime dynamic dispatch on hot paths.

use dyalith_core::ir_contract::{
    ArchCaps, ControlPlaneKind, IsaBackend, ARCH_SM120A_BLACKWELL_WORKSTATION,
    ARCH_SM50_MAXWELL, ARCH_SM52_MAXWELL, ARCH_SM60_PASCAL_GP100, ARCH_SM61_PASCAL,
    ARCH_SM70_VOLTA, ARCH_SM75_TURING, ARCH_SM80_AMPERE, ARCH_SM86_AMPERE, ARCH_SM89_ADA,
};
use dyalith_hal_nvrm::hal::{GpuHal, LinuxSysfsTopology, SystemTopology, TopologyDiscovery};
use dyalith_hal_nvrm::volta_dev::{CardSummary, GpuArchFamily, GpuArchKind, VoltaDevice};
#[cfg(feature = "nvidia-sm120")]
use dyalith_isa_sm120::backend::Sm120Backend;
#[cfg(feature = "nvidia-sm5x-sm6x")]
use dyalith_isa_sm6x::backend::{Sm50Backend, Sm52Backend, Sm60Backend, Sm61Backend};
#[cfg(feature = "nvidia-sm70")]
use dyalith_isa_sm70::backend::Sm70Backend;
#[cfg(feature = "nvidia-sm75")]
use dyalith_isa_sm75::backend::Sm75Backend;
#[cfg(feature = "nvidia-sm8x")]
use dyalith_isa_sm8x::backend::{Sm80Backend, Sm86Backend};
#[cfg(feature = "nvidia-sm89")]
use dyalith_isa_sm89::backend::Sm89Backend;

/// Selected compile-time ISA backend matching the live GPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveIsaBackend {
    #[cfg(feature = "nvidia-sm5x-sm6x")]
    Sm50(Sm50Backend),
    #[cfg(feature = "nvidia-sm5x-sm6x")]
    Sm52(Sm52Backend),
    #[cfg(feature = "nvidia-sm5x-sm6x")]
    Sm60(Sm60Backend),
    #[cfg(feature = "nvidia-sm5x-sm6x")]
    Sm61(Sm61Backend),
    #[cfg(feature = "nvidia-sm70")]
    Sm70(Sm70Backend),
    #[cfg(feature = "nvidia-sm75")]
    Sm75(Sm75Backend),
    #[cfg(feature = "nvidia-sm8x")]
    Sm80(Sm80Backend),
    #[cfg(feature = "nvidia-sm8x")]
    Sm86(Sm86Backend),
    #[cfg(feature = "nvidia-sm89")]
    Sm89(Sm89Backend),
    #[cfg(feature = "nvidia-sm120")]
    Sm120(Sm120Backend),
    Disabled(GpuArchFamily),
}

impl ActiveIsaBackend {
    #[inline]
    pub const fn from_arch_family(family: GpuArchFamily) -> Self {
        match family {
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchFamily::MaxwellSm50 => Self::Sm50(Sm50Backend),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchFamily::MaxwellSm52 => Self::Sm52(Sm52Backend),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchFamily::PascalSm60 => Self::Sm60(Sm60Backend),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchFamily::PascalSm61 => Self::Sm61(Sm61Backend),
            #[cfg(feature = "nvidia-sm70")]
            GpuArchFamily::VoltaSm70 => Self::Sm70(Sm70Backend),
            #[cfg(feature = "nvidia-sm75")]
            GpuArchFamily::TuringSm75 => Self::Sm75(Sm75Backend),
            #[cfg(feature = "nvidia-sm8x")]
            GpuArchFamily::AmpereSm80 => Self::Sm80(Sm80Backend),
            #[cfg(feature = "nvidia-sm8x")]
            GpuArchFamily::AmpereSm86 => Self::Sm86(Sm86Backend),
            #[cfg(feature = "nvidia-sm89")]
            GpuArchFamily::AdaSm89 => Self::Sm89(Sm89Backend),
            #[cfg(feature = "nvidia-sm120")]
            GpuArchFamily::BlackwellSm120 => Self::Sm120(Sm120Backend),
            #[allow(unreachable_patterns)]
            other => Self::Disabled(other),
        }
    }

    #[inline]
    pub const fn from_arch_kind(arch: GpuArchKind) -> Self {
        match arch {
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchKind::PascalSm60 => Self::Sm60(Sm60Backend),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            GpuArchKind::PascalSm61 => Self::Sm61(Sm61Backend),
            #[cfg(feature = "nvidia-sm70")]
            GpuArchKind::VoltaSm70 => Self::Sm70(Sm70Backend),
            #[cfg(feature = "nvidia-sm120")]
            GpuArchKind::BlackwellSm120 => Self::Sm120(Sm120Backend),
            #[allow(unreachable_patterns)]
            GpuArchKind::PascalSm60 => Self::Disabled(GpuArchFamily::PascalSm60),
            #[allow(unreachable_patterns)]
            GpuArchKind::PascalSm61 => Self::Disabled(GpuArchFamily::PascalSm61),
            #[allow(unreachable_patterns)]
            GpuArchKind::VoltaSm70 => Self::Disabled(GpuArchFamily::VoltaSm70),
            #[allow(unreachable_patterns)]
            GpuArchKind::BlackwellSm120 => Self::Disabled(GpuArchFamily::BlackwellSm120),
        }
    }

    #[inline]
    pub fn arch_tag(&self) -> &'static str {
        match self {
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm50(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm52(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm60(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm61(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm70")]
            Self::Sm70(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm75")]
            Self::Sm75(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm8x")]
            Self::Sm80(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm8x")]
            Self::Sm86(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm89")]
            Self::Sm89(b) => b.arch_tag(),
            #[cfg(feature = "nvidia-sm120")]
            Self::Sm120(b) => b.arch_tag(),
            Self::Disabled(f) => match f {
                GpuArchFamily::MaxwellSm50 => "sm_50",
                GpuArchFamily::MaxwellSm52 => "sm_52",
                GpuArchFamily::PascalSm60 => "sm_60",
                GpuArchFamily::PascalSm61 => "sm_61",
                GpuArchFamily::VoltaSm70 => "sm_70",
                GpuArchFamily::TuringSm75 => "sm_75",
                GpuArchFamily::AmpereSm80 => "sm_80",
                GpuArchFamily::AmpereSm86 => "sm_86",
                GpuArchFamily::AdaSm89 => "sm_89",
                GpuArchFamily::BlackwellSm120 => "sm_120a",
            },
        }
    }

    /// Return [`ArchCaps`] with runtime-discovered `sm_count` populated.
    #[inline]
    pub const fn caps_with_sm_count(&self, sm_count: u32) -> ArchCaps {
        let mut caps = match self {
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm50(_) => ARCH_SM50_MAXWELL,
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm52(_) => ARCH_SM52_MAXWELL,
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm60(_) => ARCH_SM60_PASCAL_GP100,
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm61(_) => ARCH_SM61_PASCAL,
            #[cfg(feature = "nvidia-sm70")]
            Self::Sm70(_) => ARCH_SM70_VOLTA,
            #[cfg(feature = "nvidia-sm75")]
            Self::Sm75(_) => ARCH_SM75_TURING,
            #[cfg(feature = "nvidia-sm8x")]
            Self::Sm80(_) => ARCH_SM80_AMPERE,
            #[cfg(feature = "nvidia-sm8x")]
            Self::Sm86(_) => ARCH_SM86_AMPERE,
            #[cfg(feature = "nvidia-sm89")]
            Self::Sm89(_) => ARCH_SM89_ADA,
            #[cfg(feature = "nvidia-sm120")]
            Self::Sm120(_) => ARCH_SM120A_BLACKWELL_WORKSTATION,
            Self::Disabled(f) => match f {
                GpuArchFamily::MaxwellSm50 => ARCH_SM50_MAXWELL,
                GpuArchFamily::MaxwellSm52 => ARCH_SM52_MAXWELL,
                GpuArchFamily::PascalSm60 => ARCH_SM60_PASCAL_GP100,
                GpuArchFamily::PascalSm61 => ARCH_SM61_PASCAL,
                GpuArchFamily::VoltaSm70 => ARCH_SM70_VOLTA,
                GpuArchFamily::TuringSm75 => ARCH_SM75_TURING,
                GpuArchFamily::AmpereSm80 => ARCH_SM80_AMPERE,
                GpuArchFamily::AmpereSm86 => ARCH_SM86_AMPERE,
                GpuArchFamily::AdaSm89 => ARCH_SM89_ADA,
                GpuArchFamily::BlackwellSm120 => ARCH_SM120A_BLACKWELL_WORKSTATION,
            },
        };
        caps.sm_count = Some(sm_count);
        caps
    }

    #[inline]
    pub fn streamk_default_ctas(&self, sm_count: u32) -> u32 {
        match self {
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm50(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm52(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm60(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm5x-sm6x")]
            Self::Sm61(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm70")]
            Self::Sm70(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm75")]
            Self::Sm75(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm8x")]
            Self::Sm80(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm8x")]
            Self::Sm86(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm89")]
            Self::Sm89(b) => b.streamk_default_ctas(sm_count),
            #[cfg(feature = "nvidia-sm120")]
            Self::Sm120(b) => b.streamk_default_ctas(sm_count),
            Self::Disabled(_) => sm_count.max(1),
        }
    }
}

/// Multi-GPU AllReduce transport policy for Turing fleets (Tesla T4, RTX 20x0/2080 Ti 22GB mod,
/// Quadro RTX, CMP 30HX/40HX/50HX rigs).
#[inline]
pub fn select_turing_allreduce_mode(
    cards: &[CardSummary],
    p2p_hw_ok: bool,
    min_pcie_link_width: Option<u32>,
    force_host_ar: bool,
) -> PascalAllReduceMode {
    select_pascal_allreduce_mode(cards, p2p_hw_ok, min_pcie_link_width, force_host_ar)
}

/// Multi-GPU AllReduce transport policy for Ampere fleets (`TP=1` single RTX 3090 24 GB / A100,
/// or `TP=2..=8` multi-GPU PCIe BAR1 P2P vs pinned Host-AR fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmpereAllReduceMode {
    /// `TP=1` single-GPU zero-AllReduce fast-path (zero staging copies, zero host sync).
    ZeroAllReduceTp1,
    /// `TP=2..=8` pinned-memory Host-AR AllReduce fallback (consumer RTX 30x0, CMP 170HX/90HX/70HX,
    /// PCIe x1/x4 risers, or cross-NUMA setups where BAR1 P2P is unavailable).
    PinnedHostAr,
    /// `TP=2..=8` direct PCIe BAR1 P2P AllReduce (A100/A30/A800/A40/A10/RTX A6000..A4000 with verified P2P + x8/x16 links).
    P2pBar1,
}

/// Classify the safest and fastest AllReduce transport for an Ampere GPU group (`TP=1..=8`).
pub fn select_ampere_allreduce_mode(
    cards: &[CardSummary],
    p2p_hw_ok: bool,
    min_pcie_link_width: Option<u32>,
    force_host_ar: bool,
) -> AmpereAllReduceMode {
    if cards.len() <= 1 {
        return AmpereAllReduceMode::ZeroAllReduceTp1;
    }
    if force_host_ar || !p2p_hw_ok {
        return AmpereAllReduceMode::PinnedHostAr;
    }
    if let Some(w) = min_pcie_link_width {
        if w <= 4 {
            return AmpereAllReduceMode::PinnedHostAr;
        }
    }
    if cards.iter().any(|c| c.is_headless_mining_card() || !c.supports_bar1_p2p_hint()) {
        return AmpereAllReduceMode::PinnedHostAr;
    }
    AmpereAllReduceMode::P2pBar1
}

/// Multi-GPU `TP=1..=8` AllReduce transport policy for Ada Lovelace (`sm_89`) fleets
/// (single RTX 4060/4090, multi-GPU consumer RTX 40xx rigs, or L40S/L4/RTX 6000 Ada servers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaAllReduceMode {
    /// `TP=1` single-GPU zero-AllReduce fast-path (zero staging copies, zero host sync).
    ZeroAllReduceTp1,
    /// `TP=2..=8` pinned-memory Host-AR AllReduce fallback (consumer RTX 40xx without BAR1 P2P
    /// or PCIe x1/x4 risers).
    PinnedHostAr,
    /// `TP=2..=8` direct PCIe BAR1 P2P AllReduce (L40S/L40/L4/RTX 6000 Ada with x8/x16 P2P).
    P2pBar1,
}

/// Select the AllReduce transport for an Ada Lovelace GPU group (`TP=1..=8`).
pub fn select_ada_allreduce_mode(
    cards: &[CardSummary],
    p2p_hw_ok: bool,
    min_pcie_link_width: Option<u32>,
    force_host_ar: bool,
) -> AdaAllReduceMode {
    if cards.len() <= 1 {
        return AdaAllReduceMode::ZeroAllReduceTp1;
    }
    if force_host_ar || !p2p_hw_ok || cards.len() > 8 {
        return AdaAllReduceMode::PinnedHostAr;
    }
    if let Some(w) = min_pcie_link_width {
        if w <= 4 {
            return AdaAllReduceMode::PinnedHostAr;
        }
    }
    if cards.iter().any(|c| !c.supports_bar1_p2p_hint()) {
        return AdaAllReduceMode::PinnedHostAr;
    }
    AdaAllReduceMode::P2pBar1
}

/// Multi-GPU AllReduce transport policy for Pascal fleets (single GTX 1070/P40/P100,
/// multi-GPU consumer/mining rigs on PCIe x1/x4 risers, or multi-GPU Tesla P100/P40 servers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PascalAllReduceMode {
    /// `TP=1` single-GPU zero-AllReduce fast-path (zero staging copies, zero host sync).
    ZeroAllReduceTp1,
    /// `TP=2..=8` pinned-memory Host-AR AllReduce fallback (required on headless mining cards
    /// P102-100/P104-100/P106-100, consumer GTX 10x0 without BAR1 P2P, and PCIe x1/x4 risers).
    PinnedHostAr,
    /// `TP=2..=8` direct PCIe BAR1 P2P AllReduce (datacenter Tesla P100/P40 with verified P2P + x8/x16 links).
    P2pBar1,
}

/// Classify the safest and fastest AllReduce transport for a Pascal GPU group.
pub fn select_pascal_allreduce_mode(
    cards: &[CardSummary],
    p2p_hw_ok: bool,
    min_pcie_link_width: Option<u32>,
    force_host_ar: bool,
) -> PascalAllReduceMode {
    if cards.len() <= 1 {
        return PascalAllReduceMode::ZeroAllReduceTp1;
    }
    if force_host_ar || !p2p_hw_ok {
        return PascalAllReduceMode::PinnedHostAr;
    }
    // PCIe x1/x4 risers (common on P102/P104/P106 mining boards) cannot run BAR1 P2P safely.
    if let Some(w) = min_pcie_link_width {
        if w <= 4 {
            return PascalAllReduceMode::PinnedHostAr;
        }
    }
    if cards.iter().any(|c| c.is_headless_mining_card() || !c.supports_bar1_p2p_hint()) {
        return PascalAllReduceMode::PinnedHostAr;
    }
    PascalAllReduceMode::P2pBar1
}

/// Discovered live device + ISA backend + Linux NUMA topology profile.
#[derive(Debug, Clone)]
pub struct RuntimeHardwareProfile {
    pub gpu_minor: u32,
    pub arch_label: String,
    pub arch_family: GpuArchFamily,
    pub arch_kind: GpuArchKind,
    pub driver_major: u32,
    pub control_plane: ControlPlaneKind,
    pub backend: ActiveIsaBackend,
    pub caps: ArchCaps,
    pub vram_mib: u64,
    pub dual_ce: bool,
    pub streamk_ctas: u32,
    pub topology: Option<SystemTopology>,
}

impl RuntimeHardwareProfile {
    /// Inspect an already-opened [`VoltaDevice`] (Maxwell `sm_50`/`sm_52`, Pascal `sm_60`/`sm_61`,
    /// Volta `sm_70`, or Blackwell `sm_120a`) using [`GpuHal`] and [`TopologyDiscovery`].
    pub fn inspect_device<T: TopologyDiscovery>(dev: &VoltaDevice, topo: &T) -> Self {
        let arch_family = dev.family();
        let arch_kind = dev.arch();
        let backend = ActiveIsaBackend::from_arch_family(arch_family);
        let sm_count = dev.sm_count();
        let caps = backend.caps_with_sm_count(sm_count);
        let streamk_ctas = backend.streamk_default_ctas(sm_count);
        Self {
            gpu_minor: dev.card_info().minor,
            arch_label: dev.card_info().arch_label().to_string(),
            arch_family,
            arch_kind,
            driver_major: dev.driver_major(),
            control_plane: dev.control_plane(),
            backend,
            caps,
            vram_mib: dev.card_info().fb_mib,
            dual_ce: dev.has_dual_ce(),
            streamk_ctas,
            topology: topo.discover().ok(),
        }
    }

    /// Open any supported bare-metal NVIDIA GPU (Maxwell `sm_50`/`sm_52`, Pascal `sm_60`/`sm_61`,
    /// Volta `sm_70`, or Blackwell `sm_120a`) and return both the live device and its hardware profile.
    pub fn open_any(gpu: Option<usize>) -> Result<(VoltaDevice, Self), String> {
        let dev = VoltaDevice::open_any_with_maxwell(gpu)?;
        let profile = Self::inspect_device(&dev, &LinuxSysfsTopology);
        Ok((dev, profile))
    }
}

/// Static-dispatch helper verifying a kernel blob against a target [`IsaBackend`]
/// and returning its recommended Stream-K CTA count for `sm_count`.
pub fn audit_kernel_for_backend<B: IsaBackend>(
    backend: &B,
    blob: &B::KernelBlob,
    sm_count: u32,
) -> Result<(B::AuditStats, u32), Vec<String>> {
    let stats = backend.audit_kernel(blob)?;
    Ok((stats, backend.streamk_default_ctas(sm_count)))
}

#[cfg(all(
    test,
    feature = "nvidia-sm5x-sm6x",
    feature = "nvidia-sm70",
    feature = "nvidia-sm75",
    feature = "nvidia-sm8x",
    feature = "nvidia-sm89",
    feature = "nvidia-sm120"
))]
mod tests {
    use super::*;
    use dyalith_core::ir_contract::{AsyncCopyMode, MmaFamily};
    use dyalith_isa_sm120::ops_sm120::emit_vec_add_f32_sm120;
    use dyalith_isa_sm6x::kernels_sm6x::emit_vec_add_f32_sm6x;
    use dyalith_isa_sm6x::sass_sm6x::PascalTarget;
    use dyalith_isa_sm70::ops_sm70::emit_f32_to_f16_sm70;

    #[test]
    fn active_backend_dispatch_covers_maxwell_pascal_volta_and_blackwell() {
        let b50 = ActiveIsaBackend::from_arch_family(GpuArchFamily::MaxwellSm50);
        assert_eq!(b50.arch_tag(), "sm_50");
        let c50 = b50.caps_with_sm_count(5);
        assert_eq!(c50.sm_count, Some(5));
        assert_eq!(c50.control_plane, ControlPlaneKind::ProprietaryRmMaxwell);
        assert_eq!(c50.primary_mma, MmaFamily::MaxwellFfma);
        assert_eq!(c50.max_smem_bytes, 49_152);
        assert_eq!(b50.streamk_default_ctas(5), 10);

        let b52 = ActiveIsaBackend::from_arch_family(GpuArchFamily::MaxwellSm52);
        assert_eq!(b52.arch_tag(), "sm_52");
        let c52 = b52.caps_with_sm_count(24);
        assert_eq!(c52.sm_count, Some(24));
        assert_eq!(c52.control_plane, ControlPlaneKind::ProprietaryRmMaxwell);
        assert_eq!(c52.primary_mma, MmaFamily::MaxwellFfma);
        assert_eq!(c52.max_smem_bytes, 49_152);
        assert_eq!(b52.streamk_default_ctas(24), 48);

        let b60 = ActiveIsaBackend::from_arch_kind(GpuArchKind::PascalSm60);
        assert_eq!(b60.arch_tag(), "sm_60");
        let c60 = b60.caps_with_sm_count(56);
        assert_eq!(c60.sm_count, Some(56));
        assert_eq!(c60.control_plane, ControlPlaneKind::ProprietaryRmPascal);
        assert_eq!(c60.primary_mma, MmaFamily::PascalFp16x2);
        assert_eq!(c60.max_smem_bytes, 49_152);
        assert_eq!(b60.streamk_default_ctas(56), 112);

        let b61 = ActiveIsaBackend::from_arch_kind(GpuArchKind::PascalSm61);
        assert_eq!(b61.arch_tag(), "sm_61");
        let c61 = b61.caps_with_sm_count(15);
        assert_eq!(c61.sm_count, Some(15));
        assert_eq!(c61.control_plane, ControlPlaneKind::ProprietaryRmPascal);
        assert_eq!(c61.primary_mma, MmaFamily::Idp4aExactI32);
        assert_eq!(b61.streamk_default_ctas(15), 30);

        let b70 = ActiveIsaBackend::from_arch_kind(GpuArchKind::VoltaSm70);
        assert_eq!(b70.arch_tag(), "sm_70");
        let c70 = b70.caps_with_sm_count(80);
        assert_eq!(c70.sm_count, Some(80));
        assert_eq!(c70.control_plane, ControlPlaneKind::ProprietaryRmVolta);
        assert_eq!(c70.async_copy, AsyncCopyMode::Sync);
        assert_eq!(b70.streamk_default_ctas(80), 160);

        let b75 = ActiveIsaBackend::from_arch_family(GpuArchFamily::TuringSm75);
        assert_eq!(b75.arch_tag(), "sm_75");
        let c75 = b75.caps_with_sm_count(40);
        assert_eq!(c75.sm_count, Some(40));
        assert_eq!(c75.control_plane, ControlPlaneKind::OpenRmGsp);
        assert_eq!(c75.primary_mma, MmaFamily::MmaSyncImmaS8);
        assert_eq!(c75.max_smem_bytes, 65_536);
        assert_eq!(c75.reserved_top_gprs, 0);
        assert_eq!(b75.streamk_default_ctas(40), 80);
        let b89 = ActiveIsaBackend::from_arch_family(GpuArchFamily::AdaSm89);
        assert_eq!(b89.arch_tag(), "sm_89");
        let c89 = b89.caps_with_sm_count(128);
        assert_eq!(c89.sm_count, Some(128));
        assert_eq!(c89.control_plane, ControlPlaneKind::OpenRmGsp);
        assert_eq!(c89.async_copy, AsyncCopyMode::CpAsync);
        assert!(c89.supports_fp8_tc);
        assert!(c89.supports_bf16_tc);
        assert!(c89.supports_imma_s8);
        assert_eq!(b89.streamk_default_ctas(128), 256);

        let b120 = ActiveIsaBackend::from_arch_kind(GpuArchKind::BlackwellSm120);
        assert_eq!(b120.arch_tag(), "sm_120a");
        let c120 = b120.caps_with_sm_count(84);
        assert_eq!(c120.sm_count, Some(84));
        assert_eq!(c120.control_plane, ControlPlaneKind::OpenRmGsp);
        assert_eq!(c120.primary_mma, MmaFamily::MmaSyncM16n8k64Mxf4BlockScale);
        assert!(!c120.has_tcgen05);
        assert!(c120.supports_fp4_tc);
        assert_eq!(b120.streamk_default_ctas(84), 168);

        let b80 = ActiveIsaBackend::from_arch_family(GpuArchFamily::AmpereSm80);
        assert_eq!(b80.arch_tag(), "sm_80");
        let c80 = b80.caps_with_sm_count(108);
        assert_eq!(c80.sm_count, Some(108));
        assert_eq!(c80.control_plane, ControlPlaneKind::OpenRmGsp);
        assert_eq!(c80.async_copy, AsyncCopyMode::CpAsync);
        assert_eq!(c80.max_smem_bytes, 167_936);
        assert!(c80.supports_bf16_tc);
        assert!(c80.supports_imma_s8);
        assert_eq!(b80.streamk_default_ctas(108), 216);

        let b86 = ActiveIsaBackend::from_arch_family(GpuArchFamily::AmpereSm86);
        assert_eq!(b86.arch_tag(), "sm_86");
        let c86 = b86.caps_with_sm_count(82);
        assert_eq!(c86.sm_count, Some(82));
        assert_eq!(c86.control_plane, ControlPlaneKind::OpenRmGsp);
        assert_eq!(c86.async_copy, AsyncCopyMode::CpAsync);
        assert_eq!(c86.max_smem_bytes, 102_400);
        assert!(c86.supports_bf16_tc);
        assert!(c86.supports_imma_s8);
        assert_eq!(b86.streamk_default_ctas(82), 164);
    }

    #[test]
    fn ampere_allreduce_policy_handles_tp1_consumer_cmp_and_datacenter() {
        let mk = |device_id: u16| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 1,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib: 24576,
        };
        assert_eq!(
            select_ampere_allreduce_mode(&[mk(0x2204)], false, Some(16), false),
            AmpereAllReduceMode::ZeroAllReduceTp1
        );
        // 2x RTX 3090 consumer -> PinnedHostAr
        assert_eq!(
            select_ampere_allreduce_mode(&[mk(0x2204), mk(0x2204)], true, Some(16), false),
            AmpereAllReduceMode::PinnedHostAr
        );
        // 2x CMP 170HX mining -> PinnedHostAr
        assert_eq!(
            select_ampere_allreduce_mode(&[mk(0x20C2), mk(0x20C2)], true, Some(16), false),
            AmpereAllReduceMode::PinnedHostAr
        );
        // 4x A100 80GB SXM4 on x16 with P2P -> P2pBar1
        assert_eq!(
            select_ampere_allreduce_mode(&[mk(0x20B2), mk(0x20B2), mk(0x20B2), mk(0x20B2)], true, Some(16), false),
            AmpereAllReduceMode::P2pBar1
        );
        // 2x RTX A6000 on x4 riser -> PinnedHostAr
        assert_eq!(
            select_ampere_allreduce_mode(&[mk(0x2230), mk(0x2230)], true, Some(4), false),
            AmpereAllReduceMode::PinnedHostAr
        );
    }

    #[test]
    fn static_dispatch_audits_sm50_sm52_sm60_sm61_sm70_and_sm120_kernels() {
        let k50 = emit_vec_add_f32_sm6x(PascalTarget::Sm50);
        let (r50, ctas50) = audit_kernel_for_backend(&Sm50Backend, &k50, 5).unwrap();
        assert!(r50.ok());
        assert_eq!(ctas50, 10);

        let k52 = emit_vec_add_f32_sm6x(PascalTarget::Sm52);
        let (r52, ctas52) = audit_kernel_for_backend(&Sm52Backend, &k52, 24).unwrap();
        assert!(r52.ok());
        assert_eq!(ctas52, 48);

        let k60 = emit_vec_add_f32_sm6x(PascalTarget::Sm60);
        let (r60, ctas60) = audit_kernel_for_backend(&Sm60Backend, &k60, 56).unwrap();
        assert!(r60.ok());
        assert_eq!(ctas60, 112);

        let k61 = emit_vec_add_f32_sm6x(PascalTarget::Sm61);
        let (r61, ctas61) = audit_kernel_for_backend(&Sm61Backend, &k61, 15).unwrap();
        assert!(r61.ok());
        assert_eq!(ctas61, 30);

        let k70 = emit_f32_to_f16_sm70();
        let (r70, ctas70) = audit_kernel_for_backend(&Sm70Backend, &k70, 80).unwrap();
        assert!(r70.ok());
        assert_eq!(ctas70, 160);

        let k89 = dyalith_isa_sm89::kernels_sm89::emit_vec_add_f32_sm89();
        let (r89, ctas89) = audit_kernel_for_backend(&Sm89Backend, &k89, 128).unwrap();
        assert!(r89.ok());
        assert_eq!(ctas89, 256);

        let k120 = emit_vec_add_f32_sm120();
        let (r120, ctas120) = audit_kernel_for_backend(&Sm120Backend, &k120, 84).unwrap();
        assert!(r120.ok());
        assert_eq!(ctas120, 168);
    }

    #[test]
    fn pascal_allreduce_policy_handles_tp1_mining_risers_consumer_and_tesla() {
        let mk = |device_id: u16| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 1,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib: 8192,
        };
        // Single GTX 1070 -> TP=1 zero-AllReduce fast-path
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x1B81)], false, Some(16), false),
            PascalAllReduceMode::ZeroAllReduceTp1
        );
        // 4x P104-100 mining rig on PCIe x1 risers -> PinnedHostAr
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x1B87), mk(0x1B87), mk(0x1B87), mk(0x1B87)], true, Some(1), false),
            PascalAllReduceMode::PinnedHostAr
        );
        // 2x GTX 1070 consumer (no BAR1 P2P) -> PinnedHostAr
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x1B81), mk(0x1B81)], true, Some(16), false),
            PascalAllReduceMode::PinnedHostAr
        );
        // 2x Tesla P40 on x16 with hardware P2P -> P2pBar1
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x1B38), mk(0x1B38)], true, Some(16), false),
            PascalAllReduceMode::P2pBar1
        );
        // 2x Tesla P40 on x4 riser -> PinnedHostAr
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x1B38), mk(0x1B38)], true, Some(4), false),
            PascalAllReduceMode::PinnedHostAr
        );
        // 2x Tesla P100 when P2P probe fails -> PinnedHostAr
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x15F8), mk(0x15F8)], false, Some(16), false),
            PascalAllReduceMode::PinnedHostAr
        );
        // Single Tesla M40 24 GB -> ZeroAllReduceTp1
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x17FD)], false, Some(16), false),
            PascalAllReduceMode::ZeroAllReduceTp1
        );
        // 2x and 4x Tesla M40 24 GB Maxwell -> automatic PinnedHostAr (supports_bar1_p2p_hint() == false)
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x17FD), mk(0x17FD)], true, Some(16), false),
            PascalAllReduceMode::PinnedHostAr
        );
        assert_eq!(
            select_pascal_allreduce_mode(&[mk(0x17FD), mk(0x17FD), mk(0x17FD), mk(0x17FD)], true, Some(16), false),
            PascalAllReduceMode::PinnedHostAr
        );
    }

    #[test]
    fn ada_allreduce_policy_handles_tp1_consumer_riser_and_datacenter_tp8() {
        let mk = |device_id: u16| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 1,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib: 24576,
        };
        // Single RTX 4060 / RTX 4090 -> TP=1 zero-AllReduce fast-path
        assert_eq!(
            select_ada_allreduce_mode(&[mk(0x2882)], false, Some(8), false),
            AdaAllReduceMode::ZeroAllReduceTp1
        );
        assert_eq!(
            select_ada_allreduce_mode(&[mk(0x2684)], false, Some(16), false),
            AdaAllReduceMode::ZeroAllReduceTp1
        );
        // 2x consumer RTX 4090 -> PinnedHostAr
        assert_eq!(
            select_ada_allreduce_mode(&[mk(0x2684), mk(0x2684)], true, Some(16), false),
            AdaAllReduceMode::PinnedHostAr
        );
        // 8x L40S on PCIe x16 with hardware P2P -> P2pBar1
        let l40s_x8 = vec![mk(0x26B9); 8];
        assert_eq!(
            select_ada_allreduce_mode(&l40s_x8, true, Some(16), false),
            AdaAllReduceMode::P2pBar1
        );
        // 2x L40S on x4 riser -> PinnedHostAr
        assert_eq!(
            select_ada_allreduce_mode(&[mk(0x26B9), mk(0x26B9)], true, Some(4), false),
            AdaAllReduceMode::PinnedHostAr
        );
        // Force host AR overrides P2P hint
        assert_eq!(
            select_ada_allreduce_mode(&[mk(0x26B9), mk(0x26B9)], true, Some(16), true),
            AdaAllReduceMode::PinnedHostAr
        );
    }
}
