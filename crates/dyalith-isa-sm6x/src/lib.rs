//! Dyalith pure-Rust NVIDIA Maxwell (`sm_50` GM107/GM108 & `sm_52` GM200/GM204/GM206) and
//! Pascal (`sm_60` GP100 & `sm_61` GP102/GP104/GP106) 32-byte bundle SASS assembler, ELF64 `.cubin`
//! generator, static verifier/disassembler, `IsaBackend` adapters, and complete LLM inference kernel suite.
//!
//! Supported hardware targets (ZERO CUDA toolkit, ZERO external crates):
//! - `sm_50` (GM107 / GM108): GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10 —
//!   pure `FFMA` + `XMAD` + `SHFL` (no `IDP4A`, no `HFMA2`/`HADD2`/`HMUL2`, no `MUFU.SQRT`).
//! - `sm_52` (GM200 / GM204 / GM206): Tesla M40 12/24 GB, Tesla M60 / M4, GTX TITAN X Maxwell,
//!   GTX 980 Ti / 980 / 970 / 960 / 950 — pure `FFMA` + `XMAD` + `SHFL` (no `IDP4A`, no `HFMA2`).
//! - `sm_60` (GP100): Tesla P100 12 GB / 16 GB HBM2, Quadro GP100 — native 2x FP16 `HFMA2`/`HADD2`/`HMUL2`, no `IDP4A`.
//! - `sm_61` (GP102 / GP104 / GP106): GTX 1070 / 1070 Ti / 1080 / 1080 Ti, TITAN X / Xp,
//!   Tesla P40 (24 GB, 47 TOPS `IDP4A`) / Tesla P4 (8 GB, 22 TOPS `IDP4A`), and headless mining
//!   cards P102-100 / P104-100 / P106-100 / P106-090 — native 4x INT8 `IDP.4A`, degraded `HFMA2`.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

pub mod audit_sass_sm6x;
pub mod backend;
pub mod cubin_sm6x;
pub mod exl3_sm61;
pub mod frost_l2_sm61;
pub mod kernels_sm6x;
pub mod sass_sm6x;
