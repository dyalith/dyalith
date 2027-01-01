//! Multi-architecture runtime dispatch binding [`GpuHal`], [`IsaBackend`], and [`TopologyDiscovery`].
//!
//! Unifies Volta (`sm_70`, proprietary RM) and consumer/workstation Blackwell (`sm_120a`, GSP Open RM)
//! behind zero-cost static-dispatch traits without introducing any runtime dynamic dispatch on hot paths.

use dyalith_core::ir_contract::{
    ArchCaps, ControlPlaneKind, IsaBackend, ARCH_SM120A_BLACKWELL_WORKSTATION, ARCH_SM70_VOLTA,
};
use dyalith_hal_nvrm::hal::{GpuHal, LinuxSysfsTopology, SystemTopology, TopologyDiscovery};
use dyalith_hal_nvrm::volta_dev::{GpuArchKind, VoltaDevice};
use dyalith_isa_sm120::backend::Sm120Backend;
use dyalith_isa_sm70::backend::Sm70Backend;

/// Selected compile-time ISA backend matching the live GPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveIsaBackend {
    Sm70(Sm70Backend),
    Sm120(Sm120Backend),
}

impl ActiveIsaBackend {
    #[inline]
    pub const fn from_arch_kind(arch: GpuArchKind) -> Self {
        match arch {
            GpuArchKind::VoltaSm70 => Self::Sm70(Sm70Backend),
            GpuArchKind::BlackwellSm120 => Self::Sm120(Sm120Backend),
        }
    }

    #[inline]
    pub fn arch_tag(&self) -> &'static str {
        match self {
            Self::Sm70(b) => b.arch_tag(),
            Self::Sm120(b) => b.arch_tag(),
        }
    }

    /// Return [`ArchCaps`] with runtime-discovered `sm_count` populated.
    #[inline]
    pub const fn caps_with_sm_count(&self, sm_count: u32) -> ArchCaps {
        let mut caps = match self {
            Self::Sm70(_) => ARCH_SM70_VOLTA,
            Self::Sm120(_) => ARCH_SM120A_BLACKWELL_WORKSTATION,
        };
        caps.sm_count = Some(sm_count);
        caps
    }

    #[inline]
    pub fn streamk_default_ctas(&self, sm_count: u32) -> u32 {
        match self {
            Self::Sm70(b) => b.streamk_default_ctas(sm_count),
            Self::Sm120(b) => b.streamk_default_ctas(sm_count),
        }
    }
}

/// Discovered live device + ISA backend + Linux NUMA topology profile.
#[derive(Debug, Clone)]
pub struct RuntimeHardwareProfile {
    pub gpu_minor: u32,
    pub arch_label: String,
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
    /// Inspect an already-opened [`VoltaDevice`] (Volta `sm_70` or Blackwell `sm_120a`)
    /// using [`GpuHal`] and [`TopologyDiscovery`].
    pub fn inspect_device<T: TopologyDiscovery>(dev: &VoltaDevice, topo: &T) -> Self {
        let arch_kind = dev.arch();
        let backend = ActiveIsaBackend::from_arch_kind(arch_kind);
        let sm_count = dev.sm_count();
        let caps = backend.caps_with_sm_count(sm_count);
        let streamk_ctas = backend.streamk_default_ctas(sm_count);
        Self {
            gpu_minor: dev.card_info().minor,
            arch_label: dev.card_info().arch_label().to_string(),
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

    /// Open any supported bare-metal NVIDIA GPU (Volta `sm_70` or Blackwell `sm_120a`)
    /// and return both the live device and its hardware profile.
    pub fn open_any(gpu: Option<usize>) -> Result<(VoltaDevice, Self), String> {
        let dev = VoltaDevice::open_any(gpu)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::ir_contract::{AsyncCopyMode, MmaFamily};
    use dyalith_isa_sm120::ops_sm120::emit_vec_add_f32_sm120;
    use dyalith_isa_sm70::ops_sm70::emit_f32_to_f16_sm70;

    #[test]
    fn active_backend_dispatch_covers_volta_and_blackwell() {
        let b70 = ActiveIsaBackend::from_arch_kind(GpuArchKind::VoltaSm70);
        assert_eq!(b70.arch_tag(), "sm_70");
        let c70 = b70.caps_with_sm_count(80);
        assert_eq!(c70.sm_count, Some(80));
        assert_eq!(c70.control_plane, ControlPlaneKind::ProprietaryRmVolta);
        assert_eq!(c70.async_copy, AsyncCopyMode::Sync);
        assert_eq!(b70.streamk_default_ctas(80), 160);

        let b120 = ActiveIsaBackend::from_arch_kind(GpuArchKind::BlackwellSm120);
        assert_eq!(b120.arch_tag(), "sm_120a");
        let c120 = b120.caps_with_sm_count(84);
        assert_eq!(c120.sm_count, Some(84));
        assert_eq!(c120.control_plane, ControlPlaneKind::OpenRmGsp);
        assert_eq!(c120.primary_mma, MmaFamily::MmaSyncM16n8k64Mxf4BlockScale);
        assert!(!c120.has_tcgen05);
        assert!(c120.supports_fp4_tc);
        assert_eq!(b120.streamk_default_ctas(84), 168);
    }

    #[test]
    fn static_dispatch_audits_both_sm70_and_sm120_kernels() {
        let k70 = emit_f32_to_f16_sm70();
        let (r70, ctas70) = audit_kernel_for_backend(&Sm70Backend, &k70, 80).unwrap();
        assert!(r70.ok());
        assert_eq!(ctas70, 160);

        let k120 = emit_vec_add_f32_sm120();
        let (r120, ctas120) = audit_kernel_for_backend(&Sm120Backend, &k120, 84).unwrap();
        assert!(r120.ok());
        assert_eq!(ctas120, 168);
    }
}
