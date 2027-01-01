//! Dyalith native 128-bit NVIDIA Ampere (`sm_80` GA100 & `sm_86` GA102/GA103/GA104/GA106/GA107)
//! SASS assembler, ELF64 `.cubin` emitter/parser, static verifier, `IsaBackend` adapters,
//! Tensor Core (`HMMA.16816.F32`, `HMMA.16816.F32.BF16`, `IMMA.16832.S8.S8`, `DMMA.884` on `sm_80`),
//! async copy (`LDGSTS` / `cp.async`), and Qwen3.5 / Dense GQA / EXL3 inference kernels.
//!
//! Zero external crates, zero `unsafe`, zero runtime CUDA libraries.
//!
//! Verification status: statically-audited + `nvdisasm`-verified (awaiting live silicon).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

pub mod audit_sass_sm8x;
pub mod backend;
pub mod cubin_sm8x;
pub mod kernels_sm8x;
pub mod sass_sm8x;
