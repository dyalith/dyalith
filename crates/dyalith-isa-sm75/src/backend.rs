//! Static-dispatch [`IsaBackend`] implementation for NVIDIA Turing (`sm_75`).

use dyalith_core::ir_contract::{ArchCaps, IsaBackend, ARCH_SM75_TURING};

use crate::audit_sass_sm75::{audit_kernel_sm75, KernelAuditReportSm75};
use crate::sass_sm75::GeneratedKernelSm75;

/// Zero-sized static-dispatch backend adapter wrapping `sm_75` SASS auditing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm75Backend;

impl IsaBackend for Sm75Backend {
    const CAPS: ArchCaps = ARCH_SM75_TURING;
    type KernelBlob = GeneratedKernelSm75;
    type AuditStats = KernelAuditReportSm75;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_75"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        let rep = audit_kernel_sm75(k);
        if rep.ok() {
            Ok(rep)
        } else {
            Err(rep.violations)
        }
    }
}
