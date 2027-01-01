//! Static-dispatch [`IsaBackend`] implementation for Volta (`sm_70`).

use dyalith_core::ir_contract::{ArchCaps, IsaBackend, ARCH_SM70_VOLTA};

use crate::audit_sass::KernelAuditReport;
use crate::gemm_sm70::GeneratedKernel;

/// Zero-sized static-dispatch backend adapter wrapping `sm_70` SASS auditing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm70Backend;

impl IsaBackend for Sm70Backend {
    const CAPS: ArchCaps = ARCH_SM70_VOLTA;
    type KernelBlob = GeneratedKernel;
    type AuditStats = KernelAuditReport;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_70"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        let report = crate::audit_sass::audit_kernel(k);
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
    use crate::gemm_ns_sm70::STREAMK_NUM_CTAS;
    use crate::ops_sm70::emit_f32_to_f16_sm70;
    use crate::sass_sm70::{Ctrl, Sm70Asm, Src};
    use dyalith_core::ir_contract::AuditLimits;

    fn verify_with_backend<B: IsaBackend>(
        b: &B,
        k: &B::KernelBlob,
    ) -> Result<B::AuditStats, Vec<String>> {
        b.audit_kernel(k)
    }

    #[test]
    fn sm70_backend_limits_and_streamk_defaults() {
        let backend = Sm70Backend;
        assert_eq!(std::mem::size_of::<Sm70Backend>(), 0);
        assert_eq!(backend.arch_tag(), "sm_70");
        assert_eq!(Sm70Backend::CAPS, ARCH_SM70_VOLTA);
        assert_eq!(
            backend.audit_limits(),
            AuditLimits {
                max_smem_bytes: 98_304,
                reserved_top_gprs: 2,
                max_regs_per_thread: 255,
                max_barriers: 16,
            }
        );
        assert_eq!(backend.streamk_default_ctas(80), 160);
        assert_eq!(backend.streamk_default_ctas(80), STREAMK_NUM_CTAS);
        assert_eq!(backend.streamk_default_ctas(1), 2);
    }

    #[test]
    fn sm70_backend_static_dispatch_audits_emitted_kernel() {
        let kernel = emit_f32_to_f16_sm70();
        let report = verify_with_backend(&Sm70Backend, &kernel)
            .expect("emit_f32_to_f16_sm70 must pass Sm70Backend audit");
        assert!(report.ok());
        assert_eq!(report.name, kernel.name);
        assert_eq!(report.code_bytes, kernel.code.len());
        assert_eq!(report.declared_regs, kernel.regs);
    }

    #[test]
    fn sm70_backend_forwards_audit_violations() {
        let mut a = Sm70Asm::new();
        a.mov(46, Src::Imm(0xC2F0_0000), Ctrl::stall(1));
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let bad = GeneratedKernel {
            name: "synthetic_backend_xid13_reject".to_string(),
            code: a.finish(),
            regs: 48,
            barriers: 0,
            smem_bytes: 0,
            block_x: 256,
        };
        let violations = verify_with_backend(&Sm70Backend, &bad)
            .expect_err("Sm70Backend must propagate top-2 reserved GPR violation");
        assert!(
            violations.iter().any(|v| v.contains("Xid 13")),
            "expected Xid 13 violation, got: {violations:?}"
        );
    }
}
