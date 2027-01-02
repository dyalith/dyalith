//! Dyalith native 128-bit Blackwell (`sm_120a`, GB20x) SASS assembler, static verifier,
//! `IsaBackend` adapter, Tensor Core (`IMMA.16832.S8.S8`, `HMMA.16816.F32`, `OMMA.SF.16864` MXFP4)
//! GEMMs, and core inference kernels.
//!
//! Zero external crates, zero `unsafe`, zero CUDA libraries.

pub mod audit_sass_sm120;
pub mod backend;
pub mod exl3_sm120;
pub mod gemm_sm120;
pub mod native_models_sm120;
pub mod ops_sm120;
pub mod qwen35_batched_sm120;
pub mod qwen35_sm120;
pub mod sass_sm120;
