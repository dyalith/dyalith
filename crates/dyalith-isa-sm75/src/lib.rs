//! Pure-Rust NVIDIA Turing (`sm_75`) 128-bit SASS assembler, ELF64 `.cubin` emitter,
//! static verifier, and kernel library (zero external crates, zero runtime CUDA).
//!
//! Covers TU102 / TU104 / TU106 / TU116 / TU117 GPUs:
//! - Tesla T4 16 GB, T4G, Tesla T10 / T40 24 GB
//! - GeForce RTX 2060 (6/12 GB), 2060 SUPER, 2070, 2070 SUPER, 2080, 2080 SUPER, 2080 Ti (11/12 GB & 22 GB mod)
//! - Quadro RTX 4000 / 5000 / 6000 / 8000, TITAN RTX
//! - GTX 1650 / 1650 SUPER / 1660 / 1660 SUPER / 1660 Ti, T400 / T600 / T1000
//! - CMP 30HX (TU116), CMP 40HX (TU106), CMP 50HX (TU102)
//!   *(Note: CMP 90HX `0x220D` is Ampere GA102 `sm_86`, NOT Turing `sm_75`.)*
//!
//! Verification status: `statically-audited + nvdisasm-verified (awaiting live silicon)`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

pub mod audit_sass_sm75;
pub mod backend;
pub mod cubin_sm75;
pub mod kernels_sm75;
pub mod sass_sm75;
