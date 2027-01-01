//! Static-dispatch [`IsaBackend`] implementation for consumer / workstation Blackwell (`sm_120a`).

use dyalith_core::ir_contract::{ArchCaps, IsaBackend, ARCH_SM120A_BLACKWELL_WORKSTATION};

use crate::audit_sass_sm120::{audit_kernel_sm120, KernelAuditReportSm120};
use crate::sass_sm120::GeneratedKernelSm120;

/// Zero-sized static-dispatch backend adapter wrapping `sm_120a` SASS auditing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm120Backend;

impl IsaBackend for Sm120Backend {
    const CAPS: ArchCaps = ARCH_SM120A_BLACKWELL_WORKSTATION;
    type KernelBlob = GeneratedKernelSm120;
    type AuditStats = KernelAuditReportSm120;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_120a"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        let report = audit_kernel_sm120(k);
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

    fn verify_with_backend<B: IsaBackend>(
        b: &B,
        k: &B::KernelBlob,
    ) -> Result<B::AuditStats, Vec<String>> {
        b.audit_kernel(k)
    }

    #[test]
    fn sm120_backend_limits_and_audit_contract() {
        let backend = Sm120Backend;
        assert_eq!(std::mem::size_of::<Sm120Backend>(), 0);
        assert_eq!(backend.arch_tag(), "sm_120a");
        assert_eq!(Sm120Backend::CAPS, ARCH_SM120A_BLACKWELL_WORKSTATION);
        assert_eq!(
            backend.audit_limits(),
            AuditLimits {
                max_smem_bytes: 102_400,
                reserved_top_gprs: 0,
                max_regs_per_thread: 255,
                max_barriers: 16,
            }
        );
        // RTX 5080 has 84 SMs -> default Stream-K CTA count = 168
        assert_eq!(backend.streamk_default_ctas(84), 168);

        let k = crate::gemm_sm120::emit_smoke_write_tid_sm120();
        let rep = verify_with_backend(&backend, &k).expect("smoke kernel must pass Sm120Backend audit");
        assert!(rep.ok());
    }
}
