//! Static-dispatch [`IsaBackend`] implementations for Maxwell `sm_50` (GM107/GM108),
//! `sm_52` (GM200/GM204/GM206), Pascal `sm_60` (GP100 / Tesla P100), and `sm_61`
//! (GP102 / GP104 / GP106: GTX 1070 / 1080 Ti, Tesla P40 / P4, P102 / P104 / P106).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ir_contract::{
    ArchCaps, IsaBackend, ARCH_SM50_MAXWELL, ARCH_SM52_MAXWELL, ARCH_SM60_PASCAL_GP100,
    ARCH_SM61_PASCAL,
};

use crate::audit_sass_sm6x::{audit_kernel_sm6x, KernelAuditReportSm6x};
use crate::sass_sm6x::{GeneratedKernelSm6x, PascalTarget};

/// Zero-sized static-dispatch backend adapter for Maxwell 1st-gen (`sm_50`, GM107 / GM108).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm50Backend;

impl IsaBackend for Sm50Backend {
    const CAPS: ArchCaps = ARCH_SM50_MAXWELL;
    type KernelBlob = GeneratedKernelSm6x;
    type AuditStats = KernelAuditReportSm6x;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_50"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        if k.target != PascalTarget::Sm50 {
            return Err(vec![format!(
                "{}: expected Sm50 kernel target, got {:?}",
                k.name, k.target
            )]);
        }
        let report = audit_kernel_sm6x(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}

/// Zero-sized static-dispatch backend adapter for Maxwell 2nd-gen (`sm_52`, GM200 / GM204 / GM206).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm52Backend;

impl IsaBackend for Sm52Backend {
    const CAPS: ArchCaps = ARCH_SM52_MAXWELL;
    type KernelBlob = GeneratedKernelSm6x;
    type AuditStats = KernelAuditReportSm6x;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_52"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        if k.target != PascalTarget::Sm52 {
            return Err(vec![format!(
                "{}: expected Sm52 kernel target, got {:?}",
                k.name, k.target
            )]);
        }
        let report = audit_kernel_sm6x(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}

/// Zero-sized static-dispatch backend adapter for Pascal GP100 (`sm_60`, Tesla P100).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm60Backend;

impl IsaBackend for Sm60Backend {
    const CAPS: ArchCaps = ARCH_SM60_PASCAL_GP100;
    type KernelBlob = GeneratedKernelSm6x;
    type AuditStats = KernelAuditReportSm6x;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_60"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        if k.target != PascalTarget::Sm60 {
            return Err(vec![format!(
                "{}: expected Sm60 kernel target, got {:?}",
                k.name, k.target
            )]);
        }
        let report = audit_kernel_sm6x(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}

/// Zero-sized static-dispatch backend adapter for Pascal GP102/104/106 (`sm_61`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sm61Backend;

impl IsaBackend for Sm61Backend {
    const CAPS: ArchCaps = ARCH_SM61_PASCAL;
    type KernelBlob = GeneratedKernelSm6x;
    type AuditStats = KernelAuditReportSm6x;

    #[inline]
    fn arch_tag(&self) -> &'static str {
        "sm_61"
    }

    #[inline]
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<Self::AuditStats, Vec<String>> {
        if k.target != PascalTarget::Sm61 {
            return Err(vec![format!(
                "{}: expected Sm61 kernel target, got {:?}",
                k.name, k.target
            )]);
        }
        let report = audit_kernel_sm6x(k);
        if report.ok() {
            Ok(report)
        } else {
            Err(report.violations)
        }
    }
}
