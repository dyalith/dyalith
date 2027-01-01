//! Static-dispatch [`IsaBackend`] implementations for NVIDIA Ampere `sm_80` (GA100: A100/A30/CMP 170HX)
//! and `sm_86` (GA102/GA103/GA104/GA106/GA107: RTX 3090/3080/3070/3060, RTX A6000/A5000/A4000, A40, A10).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ir_contract::{ArchCaps, IsaBackend, ARCH_SM80_AMPERE, ARCH_SM86_AMPERE};

use crate::audit_sass_sm8x::{audit_kernel_sm8x, KernelAuditReportSm8x};
use crate::sass_sm8x::{AmpereTarget, GeneratedKernelSm8x};

/// Zero-sized static-dispatch backend adapter for Ampere GA100 (`sm_80`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm80Backend;

impl IsaBackend for Sm80Backend {
    const CAPS: ArchCaps = ARCH_SM80_AMPERE;
    type KernelBlob = GeneratedKernelSm8x;
    type AuditStats = KernelAuditReportSm8x;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_80"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        if k.target != AmpereTarget::Sm80 {
            return Err(vec![format!(
                "{}: expected Sm80 kernel target, got {:?}",
                k.name, k.target
            )]);
        }
        let report = audit_kernel_sm8x(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}

/// Zero-sized static-dispatch backend adapter for Ampere GA102..GA107 (`sm_86`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm86Backend;

impl IsaBackend for Sm86Backend {
    const CAPS: ArchCaps = ARCH_SM86_AMPERE;
    type KernelBlob = GeneratedKernelSm8x;
    type AuditStats = KernelAuditReportSm8x;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_86"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        if k.target != AmpereTarget::Sm86 {
            return Err(vec![format!(
                "{}: expected Sm86 kernel target, got {:?}",
                k.name, k.target
            )]);
        }
        let report = audit_kernel_sm8x(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}
