//! Dyalith SafeTensors and GGUF zero-copy weight loaders.
//!
//! ## Scientific Lineage
//! - **M. A. Kartsev** (*Computational Systems and Synchronous Arithmetic*, Moscow, 1978;
//!   M-9 design (1967), M-10 (1973), & M-13 (1984), NIIVK) — variable / reconfigurable word-length
//!   vector datapaths (independent Soviet parallel to ILLIAC IV) adapting word width (`2-bit`,
//!   `IQ2_XXS`, `MXFP4`, `FP8`, `BF16`, `FP16`, `FP32`) directly on a unified execution unit.
//!   See `FOUNDATIONS.md`.

pub mod dense_gqa_loader;
pub mod exl3_trellis;
pub mod frost;
pub mod gguf;
pub mod mmap_embd;
pub mod qwen35_loader;
pub mod qwen35moe_loader;
pub mod safetensors;
