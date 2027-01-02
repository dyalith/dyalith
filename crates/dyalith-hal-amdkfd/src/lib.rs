//! Dyalith pure-Rust, zero-ROCm, zero-HIP, zero-HSA-runtime Linux AMD GPU HAL.
//!
//! Talks directly to the upstream Linux kernel `/dev/kfd` (`amdkfd`),
//! `/dev/dri/renderD*` (`amdgpu`), and `/sys/class/kfd/kfd/topology/nodes/*`.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - Upstream Linux kernel UAPI headers: `include/uapi/linux/kfd_ioctl.h`,
//!   `include/uapi/linux/kfd_sysfs.h`, and `include/uapi/drm/amdgpu_drm.h`.
//! - HSA Foundation System Architecture / AQL Specification v1.2.
//! - LLVM AMDGPU / AMDHSA Code Object V4/V5/V6 ELF64 specifications.
//! - AMD Open ISA Reference Guides (Vega 7nm `gfx906`, CDNA2 `gfx90a`, CDNA3 `gfx942`,
//!   RDNA2 `gfx1030`, RDNA3 `gfx1100`, RDNA4 `gfx1200`).

pub mod amdhsa;
pub mod aql;
pub mod audit_hal_amdkfd;
pub mod device;
pub mod kfd_ioctl;
pub mod topology;
