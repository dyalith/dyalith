//! Pure-Rust NVIDIA Ada Lovelace (`sm_89`, AD102/AD103/AD104/AD106/AD107) SASS backend.
//!
//! Includes:
//! - [`sass_sm89`]: 128-bit type-safe `sm_89` assembler (`QMMA` FP8, `HMMA` FP16/BF16,
//!   `IMMA.16832.S8`, `LDGSTS` / `cp.async`, `IDP.4A`, `LDSM`, `SHFL.SYNC`, `LDG.E.128`).
//! - [`cubin_sm89`]: ELF64 `.cubin` emitter and parser (`EF_CUDA_SM89 = 0x0059_0559`,
//!   `c[0x0][0x160]` parameter ABI).
//! - [`audit_sass_sm89`]: static verifier enforcing `ARCH_SM89_ADA` invariants.
//! - [`kernels_sm89`]: Qwen3.5, Dense GQA, EXL3 trellis (`IDP.4A` + `IMMA`), FP8/BF16/INT8
//!   Tensor Core smoke, and TP AllReduce kernels.
//! - [`backend`]: zero-sized [`backend::Sm89Backend`] implementing `IsaBackend`.
//!
//! Verification status: statically-audited + nvdisasm-verified (awaiting live silicon).
//! Zero external crates, zero runtime CUDA, zero `ptxas`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

pub mod audit_sass_sm89;
pub mod backend;
pub mod cubin_sm89;
pub mod kernels_sm89;
pub mod sass_sm89;
