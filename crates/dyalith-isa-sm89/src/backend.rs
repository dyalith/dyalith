//! Static-dispatch [`IsaBackend`] implementation for Ada Lovelace (`sm_89`).

use dyalith_core::ir_contract::{ArchCaps, IsaBackend, ARCH_SM89_ADA};

use crate::audit_sass_sm89::{audit_kernel_sm89, KernelAuditReportSm89};
use crate::sass_sm89::GeneratedKernelSm89;

/// Zero-sized static-dispatch backend adapter wrapping `sm_89` SASS auditing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm89Backend;

impl IsaBackend for Sm89Backend {
    const CAPS: ArchCaps = ARCH_SM89_ADA;
    type KernelBlob = GeneratedKernelSm89;
    type AuditStats = KernelAuditReportSm89;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_89"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        let report = audit_kernel_sm89(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::ir_contract::AuditLimits;

    #[test]
    fn sm89_backend_limits_and_contract() {
        let backend = Sm89Backend;
        assert_eq!(std::mem::size_of::<Sm89Backend>(), 0);
        assert_eq!(backend.arch_tag(), "sm_89");
        assert_eq!(Sm89Backend::CAPS, ARCH_SM89_ADA);
        assert_eq!(
            backend.audit_limits(),
            AuditLimits {
                max_smem_bytes: 102_400,
                reserved_top_gprs: 0,
                max_regs_per_thread: 255,
                max_barriers: 16,
            }
        );
        // RTX 4090 has 128 SMs -> default Stream-K CTA count = 256
        assert_eq!(backend.streamk_default_ctas(128), 256);
    }
}
