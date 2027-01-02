//! Pure-Rust AMD RDNA 3 (`gfx1100`, family-compatible with Strix Halo `gfx1151`)
//! and RDNA 4 (`gfx1200` / `gfx1201`: RX 9070 / RX 9070 XT) Wave32 AMDGPU ISA backend.
//!
//! Includes:
//! - [`isa_rdna`]: Type-safe Wave32 32/64/96-bit AMDGPU encoder covering real `gfx11` vs
//!   `gfx12` splits (split `s_wait_*cnt` vs `s_waitcnt`, `s_barrier_signal`/`s_barrier_wait`
//!   vs `s_barrier`, 96-bit `VGLOBAL` vs 64-bit `FLAT/GLOBAL`, `SMEM` opcode shift,
//!   `v_max_num_f32`/`v_min_num_f32`, and Wave32 `WMMA` operand widths + RDNA 4 FP8 WMMA).
//! - [`hsaco_rdna`]: Self-contained ELF64 `EM_AMDGPU` (`0xE0`) AMDHSA V3–V6 code-object
//!   emitter and parser with 64-byte `kernel_descriptor_t` (`WAVEFRONT_SIZE32 = 1`).
//! - [`audit_rdna`]: Static AMDGPU Wave32 ISA verifier enforcing instruction decoding,
//!   `s_endpgm`, branch targets, register/LDS bounds, dependency waits, `gfx12` split-barrier
//!   pairing, and `WMMA` alignment/width checks.
//! - [`kernels_rdna`]: 21 `gfx1100` + 23 `gfx1200` = 44 statically audited Wave32 LLM
//!   inference kernels.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - AMD RDNA 3 Instruction Set Architecture Reference Guide (Document 76500 / 2023).
//! - AMD RDNA 4 Instruction Set Architecture Reference Guide (2025).
//! - HSA Foundation System Architecture / AQL Specification v1.2.
//! - LLVM AMDGPU Backend & AMDHSA Code Object V3–V6 Specifications (verified offline
//!   against `/usr/bin/llvm-mc` and `/usr/bin/llvm-objdump`, LLVM 23.1.7).
//! - Linux kernel `amdkfd`/`amdgpu` UAPI (`include/uapi/linux/kfd_ioctl.h`,
//!   `include/uapi/drm/amdgpu_drm.h`).
//!
//! Zero external crates, zero runtime ROCm/HIP/HSA/LLVM/CUDA linkage.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

pub mod audit_rdna;
pub mod hsaco_rdna;
pub mod isa_rdna;
pub mod kernels_rdna;

/// Honest verification status banner printed by every AMD RDNA audit surface.
pub const RDNA_VERIFICATION_STATUS: &str =
    "statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon)";

/// Architecture capabilities for an AMD RDNA Wave32 GPU family.
///
/// Defined locally in `dyalith-isa-rdna` so `crates/dyalith-core` stays untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdnaArchCaps {
    pub arch_tag: &'static str,
    pub ef_amdgpu_mach: u32,
    pub wave_size: u32,
    pub max_vgprs_per_thread: u32,
    pub max_sgprs_per_wave: u32,
    pub max_lds_bytes_per_wg: u32,
    pub max_threads_per_wg: u32,
    pub is_gfx12: bool,
    pub supports_wmma_f16_bf16_iu8: bool,
    pub supports_wmma_fp8: bool,
    pub supports_fp8_cvt: bool,
}

/// AMD RDNA 3 (`gfx1100`: RX 7900 XTX / XT / GRE; family-compatible with `gfx1151`).
pub const ARCH_GFX1100_RDNA3: RdnaArchCaps = RdnaArchCaps {
    arch_tag: "gfx1100",
    ef_amdgpu_mach: 0x41,
    wave_size: 32,
    max_vgprs_per_thread: 256,
    max_sgprs_per_wave: 106,
    max_lds_bytes_per_wg: 65_536,
    max_threads_per_wg: 1024,
    is_gfx12: false,
    supports_wmma_f16_bf16_iu8: true,
    supports_wmma_fp8: false,
    supports_fp8_cvt: false,
};

/// AMD RDNA 3.5 (`gfx1151`: Strix Halo APU; shares `gfx1100` instruction encodings).
pub const ARCH_GFX1151_STRIX_HALO: RdnaArchCaps = RdnaArchCaps {
    arch_tag: "gfx1151",
    ef_amdgpu_mach: 0x4A,
    wave_size: 32,
    max_vgprs_per_thread: 256,
    max_sgprs_per_wave: 106,
    max_lds_bytes_per_wg: 65_536,
    max_threads_per_wg: 1024,
    is_gfx12: false,
    supports_wmma_f16_bf16_iu8: true,
    supports_wmma_fp8: false,
    supports_fp8_cvt: false,
};

/// AMD RDNA 4 (`gfx1200`: Navi 44 / RX 9060 family; native FP8 WMMA & split waits).
pub const ARCH_GFX1200_RDNA4: RdnaArchCaps = RdnaArchCaps {
    arch_tag: "gfx1200",
    ef_amdgpu_mach: 0x48,
    wave_size: 32,
    max_vgprs_per_thread: 256,
    max_sgprs_per_wave: 106,
    max_lds_bytes_per_wg: 65_536,
    max_threads_per_wg: 1024,
    is_gfx12: true,
    supports_wmma_f16_bf16_iu8: true,
    supports_wmma_fp8: true,
    supports_fp8_cvt: true,
};

/// AMD RDNA 4 (`gfx1201`: Navi 48 / RX 9070 / RX 9070 XT; shares `gfx1200` ISA).
pub const ARCH_GFX1201_RDNA4: RdnaArchCaps = RdnaArchCaps {
    arch_tag: "gfx1201",
    ef_amdgpu_mach: 0x4E,
    wave_size: 32,
    max_vgprs_per_thread: 256,
    max_sgprs_per_wave: 106,
    max_lds_bytes_per_wg: 65_536,
    max_threads_per_wg: 1024,
    is_gfx12: true,
    supports_wmma_f16_bf16_iu8: true,
    supports_wmma_fp8: true,
    supports_fp8_cvt: true,
};
