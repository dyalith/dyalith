//! Pure-Rust AMD CDNA 2 (`gfx90a`: Instinct MI210 / MI250 / MI250X),
//! CDNA 3 (`gfx942`: Instinct MI300A / MI300X), and
//! CDNA 4 (`gfx950`: Instinct MI350X / MI355X) AMDGPU backend.
//!
//! Includes:
//! - [`backend`]: local `ARCH_GFX90A_CDNA2`, `ARCH_GFX942_CDNA3`, and `ARCH_GFX950_CDNA4`
//!   hardware capability specs and zero-sized backend adapters.
//! - [`isa_cdna`]: type-safe pure-Rust 32-bit/64-bit/128-bit AMDGPU encoder covering `SOP1`/
//!   `SOP2`/`SOPC`/`SOPK`/`SOPP`, `SMEM`, `VOP1`/`VOP2`/`VOP2_DPP`/`VOPC`/`VOP3`/`VOP3P`, CDNA
//!   Matrix Cores (`VOP3P-MAI` `v_mfma_*` including `gfx942`/`gfx950` FP8 & INT8 K=32 and
//!   `gfx950` double-K `16x16x32` FP16/BF16, `16x16x64` INT8, and 16-byte VOP3PX2
//!   `v_mfma_scale_f32_16x16x128_f8f6f4`), `GLOBAL`, and `DS` instructions.
//! - [`hsaco_cdna`]: self-contained ELF64 `EM_AMDGPU` (`0xE0`) AMDHSA V3/V4/V5 code-object
//!   emitter and parser with exact 64-byte `kernel_descriptor_t` (`accum_offset`, VGPR/SGPR
//!   granulation, `group_segment_fixed_size`, `compute_pgm_rsrc1..3`).
//! - [`audit_cdna`]: static AMDGPU ISA verifier checking decode walk, `s_endpgm`, relative
//!   branch targets, VGPR+AGPR unified register bounds, SGPR/LDS bounds, `s_waitcnt`
//!   (`vmcnt`/`lgkmcnt`) dependency tracking, and CDNA2/CDNA3/CDNA4 MFMA hazard wait-state rules.
//! - [`kernels_cdna`]: 24 audited kernels on `gfx90a`, 26 on `gfx942`, and 30 on `gfx950`
//!   (80 total), covering norms, RoPE, activations, reductions, KV append (FP16 & FP8),
//!   GQA FlashDecoding, quantized GEMVs (FP16/BF16/Q8_0/Q4_K/MXFP4), MFMA GEMMs
//!   (FP16/BF16/INT8/FP8/MXFP4), and XGMI/PCIe AllReduce.
//!
//! ## Primary Sources & Attribution
//! - AMD Instinct MI200 (CDNA 2 / `gfx90a`), MI300 (CDNA 3 / `gfx942`), and MI350 (CDNA 4 /
//!   `gfx950`) Open Instruction Set Architecture Reference Guides.
//! - HSA Foundation Platform System Architecture & AQL Specification (AMDHSA ABI, `kernel_descriptor_t`).
//! - LLVM Project AMDGPU Backend & AMDHSA Code Object V3/V4/V5 Specifications
//!   (offline verification oracle: `llvm-mc` / `llvm-objdump` / `llvm-readobj` / `clang`).
//! - Linux kernel `amdkfd` / `amdgpu` UAPI headers (`include/uapi/linux/kfd_ioctl.h`,
//!   `include/uapi/drm/amdgpu_drm.h`).
//!
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//! Zero external crates, zero runtime ROCm/HIP/HSA/LLVM/CUDA linkage.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

pub mod audit_cdna;
pub mod backend;
pub mod hsaco_cdna;
pub mod isa_cdna;
pub mod kernels_cdna;
