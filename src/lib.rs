//! `volta_tc_nocuda` library & C-ABI drop-in bridge for `SpinorCoreLM` (C++20 / Rust).
//!
//! Exposes TWO clean integration paths (zero `ptxas`, zero `nvcc`, zero external crates):
//! 1. **Standard `sm_70` `.cubin` generator (`volta_tc_build_spinor_cubin`)**:
//!    Emits an ELF64 `EM_CUDA` (`sm_70`) `.cubin` ready for `cuModuleLoadDataEx` inside an existing CUDA context.
//! 2. **Bare-metal zero-`libcuda.so` C-ABI runtime (`volta_dev_*`)**:
//!    Directly talks to `/dev/nvidiactl`, `/dev/nvidia<N>`, `/dev/nvidia-uvm` via ioctl/mmap + MMIO doorbell.

#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::audit_sass;
pub use dyalith_brain::brain_store;
pub use dyalith_cpu::cpu_moe_avx512;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::cubin_elf;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::cubin_emit;
#[cfg(all(feature = "verify", feature = "nvidia-sm8x"))]
pub use dyalith_verify::ampere_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm89"))]
pub use dyalith_verify::ada_verify;
#[cfg(all(feature = "verify", any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna")))]
pub use dyalith_verify::amd_live;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::ds4_bench;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_engine::ds4_engine;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::ds4_layer0;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::ds4_turbo_verify;
pub use dyalith_tokenizer::ds4_tokenizer;
pub use dyalith_tokenizer::engram_norm_table;
pub use dyalith_exact_moe::compact_i64_ar;
pub use dyalith_exact_moe::exact_moe;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::exact_moe_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::fp8_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::gemm_ns_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::gemm_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::gemm_v3_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::gemv_ternary_sm70;
pub use dyalith_formats::gguf;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::iq2xxs_sm70;
#[cfg(any(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_kv::kv_store;
pub use dyalith_config::maya_config;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::mla_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_runtime::multi_volta;
#[cfg(any(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_runtime::seqmoe_cache;
#[cfg(any(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_runtime::sess_ewma_cache;
#[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))]
pub use dyalith_verify::pascal_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr40_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr41_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr42_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr43_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr44_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr45_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr46_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::pr52_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::qwen35_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
pub use dyalith_verify::qwen35moe_verify;
#[cfg(all(feature = "verify", feature = "nvidia-sm120"))]
pub use dyalith_verify::sm120_bench;
#[cfg(all(feature = "verify", feature = "nvidia-sm75"))]
pub use dyalith_verify::turing_verify;
pub use dyalith_formats::dense_gqa_loader;
pub use dyalith_formats::qwen35_loader;
pub use dyalith_formats::qwen35moe_loader;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_engine::dense_gqa_engine;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_engine::qwen35_engine;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_engine::qwen35moe_engine;
#[cfg(feature = "nvidia-sm120")]
pub use dyalith_isa_sm120::{audit_sass_sm120, backend as sm120_backend, gemm_sm120, ops_sm120, sass_sm120};
#[cfg(feature = "nvidia-sm75")]
pub use dyalith_isa_sm75::{audit_sass_sm75, backend as sm75_backend, cubin_sm75, kernels_sm75, sass_sm75};
#[cfg(feature = "nvidia-sm8x")]
pub use dyalith_isa_sm8x::{audit_sass_sm8x, backend as sm8x_backend, cubin_sm8x, kernels_sm8x, sass_sm8x};
#[cfg(feature = "nvidia-sm89")]
pub use dyalith_isa_sm89::{audit_sass_sm89, backend as sm89_backend, cubin_sm89, kernels_sm89, sass_sm89};
#[cfg(feature = "nvidia-sm5x-sm6x")]
pub use dyalith_isa_sm6x::{audit_sass_sm6x, backend as sm6x_backend, cubin_sm6x, kernels_sm6x, sass_sm6x};
#[cfg(feature = "amd-vega-rdna2")]
pub use dyalith_isa_vega_rdna2;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_ampere;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_ada;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_blackwell;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_maxwell;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_pascal;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_turing;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::mxfp4_sm70;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::nv_abi;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::ops_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::pack_sm70;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::qmd_volta;
#[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
pub use dyalith_hal_amdkfd;
#[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
pub use dyalith_hal_amdkfd::audit_hal_amdkfd;
pub use dyalith_formats::safetensors;
pub use dyalith_sampling::sampling;
pub use dyalith_sampling::univer_caltree;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::sass_hmma;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::sass_sm70;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_server::server;
#[cfg(all(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_server::sm120_server;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_isa_sm70::ternary_sm70;
#[cfg(any(feature = "nvidia-sm5x-sm6x", feature = "nvidia-sm70", feature = "nvidia-sm75", feature = "nvidia-sm8x", feature = "nvidia-sm89", feature = "nvidia-sm120"))]
pub use dyalith_hal_nvrm::volta_dev;
#[cfg(feature = "nvidia-sm70")]
pub use dyalith_server::webui;
pub use dyalith_core::{abi_consts, dtype, iq2_lut, json};
pub use dyalith_spec::{expert_layout, kv_layout, tokens};
#[cfg(any(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_engine::engram_par;
#[cfg(feature = "nvidia-sm8x")]
pub use dyalith_engine::qwen35_ampere;
#[cfg(feature = "nvidia-sm89")]
pub use dyalith_engine::qwen35_ada;
#[cfg(feature = "nvidia-sm5x-sm6x")]
pub use dyalith_engine::qwen35_pascal;
#[cfg(feature = "nvidia-sm75")]
pub use dyalith_engine::qwen35_turing;
#[cfg(feature = "nvidia-sm120")]
pub use dyalith_engine::qwen35_sm120_engine;
#[cfg(feature = "nvidia-sm120")]
pub use dyalith_engine::sm120_engine;
#[cfg(any(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_runtime::arch_dispatch;
#[cfg(any(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub use dyalith_runtime::pascal_allreduce;
#[cfg(feature = "nvidia-sm120")]
pub use dyalith_isa_sm120::qwen35_sm120;

#[cfg(feature = "nvidia-sm70")]
mod sm70_cabi {
    use super::*;
    use std::ptr;

use cubin_emit::{
    emit_sm70_cubin, CubinKernelSpec, CubinParam, PARAMS_ABSMEAN, PARAMS_FP16_GEMM, PARAMS_PACK_DUAL,
    PARAMS_TERNARY_GEMM,
};
use gemm_ns_sm70::{
    build_streamk_schedule, emit_gemm_streamk_128x128x32_sm70, emit_scale_tiles_sm70, SkPrepTile,
    StreamKTask,
};
use gemm_sm70::{GeneratedKernel, SassGemmMode};
use gemm_v3_sm70::{emit_gemm_64x64warp_sm70, Warp64Tile};
use gemv_ternary_sm70::emit_ternary_gemv_sm70;
use pack_sm70::{emit_absmean_reduce_sm70, emit_pack_f32_to_ternary2b_dual_sm70};
use ternary_sm70::{emit_ternary_gemm_128x128x32_sm70, emit_ternary_gemm_small_m_sm70, pack_ternary_2bit_kn};
use fp8_sm70::{emit_fp8_gemv_sm70, emit_fp8_hmma_128x64x32_sm70, emit_fp8_hmma_64x64x32_sm70};
use mla_sm70::{emit_mla_sparse_attn_sm70, emit_mla_split_merge_sm70};
use mxfp4_sm70::{
    emit_mxfp4_gemv_sm70, emit_mxfp4_hmma_128x64x32_sm70, emit_mxfp4_hmma_64x64x32_sm70,
    emit_mxfp4_moe_down_gemv_sm70, emit_mxfp4_moe_swiglu_gemv_sm70,
};
use ops_sm70::{
    emit_bf16_gemv_sm70, emit_compress_pool2_sm70, emit_engram_gate_add_sm70,
    emit_f32_add_inplace_sm70, emit_f32_to_f16_sm70, emit_hc_mixes_f32_sm70,
    emit_hc_post_f32_sm70, emit_hc_pre_f32_sm70, emit_indexer_score_sm70,
    emit_moe_gate_topk_sm70, emit_rmsnorm_bf16w_to_f16_sm70, emit_rope_inplace_f16_sm70,
    emit_swiglu_clamp_f32_to_f16_sm70,
};
use volta_dev::VoltaDevice;

/// Build a pure-Rust standard `sm_70` ELF64 `.cubin` containing ALL 26 Phase 2 `DeepSeek-V4.1-Flash`
/// kernels (`MXFP4`, `FP8`, `MLA FlashAttention/FlashDecoding`, `RMSNorm`, `RoPE`, `BF16 GEMV`, `HC`).
pub fn build_ds4_sm70_cubin() -> Vec<u8> {
    let p28: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 4 },
    ];
    let p36: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 4 },
        CubinParam { offset: 0x1C, size: 4 },
        CubinParam { offset: 0x20, size: 4 },
    ];
    let p40: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 4 },
        CubinParam { offset: 0x1C, size: 4 },
        CubinParam { offset: 0x20, size: 4 },
        CubinParam { offset: 0x24, size: 4 },
    ];
    let p44: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 4 },
        CubinParam { offset: 0x24, size: 4 },
        CubinParam { offset: 0x28, size: 4 },
    ];
    let p44_hc: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
        CubinParam { offset: 0x28, size: 4 },
    ];
    let p48: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 4 },
        CubinParam { offset: 0x24, size: 4 },
        CubinParam { offset: 0x28, size: 4 },
        CubinParam { offset: 0x2C, size: 4 },
    ];
    let p52: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 4 },
        CubinParam { offset: 0x24, size: 4 },
        CubinParam { offset: 0x28, size: 4 },
        CubinParam { offset: 0x2C, size: 4 },
        CubinParam { offset: 0x30, size: 4 },
    ];
    let _p76: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
        CubinParam { offset: 0x28, size: 8 },
        CubinParam { offset: 0x30, size: 4 },
        CubinParam { offset: 0x34, size: 4 },
        CubinParam { offset: 0x38, size: 4 },
        CubinParam { offset: 0x3C, size: 4 },
        CubinParam { offset: 0x40, size: 4 },
    ];
    let p80: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
        CubinParam { offset: 0x28, size: 8 },
        CubinParam { offset: 0x30, size: 8 },
        CubinParam { offset: 0x38, size: 4 },
        CubinParam { offset: 0x3C, size: 4 },
        CubinParam { offset: 0x40, size: 4 },
        CubinParam { offset: 0x44, size: 4 },
        CubinParam { offset: 0x48, size: 4 },
        CubinParam { offset: 0x4C, size: 4 },
    ];
    let p68: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
        CubinParam { offset: 0x28, size: 8 },
        CubinParam { offset: 0x30, size: 4 },
        CubinParam { offset: 0x34, size: 4 },
        CubinParam { offset: 0x38, size: 4 },
        CubinParam { offset: 0x3C, size: 4 },
        CubinParam { offset: 0x40, size: 4 },
    ];

    let p20: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 4 },
    ];
    let p24_add: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 4 },
        CubinParam { offset: 0x14, size: 4 },
    ];
    let p76_hcmix: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
        CubinParam { offset: 0x28, size: 8 },
        CubinParam { offset: 0x30, size: 8 },
        CubinParam { offset: 0x38, size: 4 },
        CubinParam { offset: 0x3C, size: 4 },
        CubinParam { offset: 0x40, size: 4 },
        CubinParam { offset: 0x44, size: 4 },
        CubinParam { offset: 0x48, size: 4 },
    ];

    let mut ks: Vec<(GeneratedKernel, &[CubinParam])> = Vec::new();
    for m in [1, 2, 4, 6, 8] {
        ks.push((emit_mxfp4_gemv_sm70(m), p48));
        ks.push((emit_fp8_gemv_sm70(m), p48));
    }
    for m in [1, 6] {
        ks.push((emit_mxfp4_moe_swiglu_gemv_sm70(m), p80));
        ks.push((emit_mxfp4_moe_down_gemv_sm70(m), p68));
        ks.push((emit_bf16_gemv_sm70(m), p40));
    }
    ks.push((emit_mxfp4_hmma_64x64x32_sm70(), p52));
    ks.push((emit_mxfp4_hmma_128x64x32_sm70(), p52));
    ks.push((emit_fp8_hmma_64x64x32_sm70(), p48));
    ks.push((emit_fp8_hmma_128x64x32_sm70(), p48));
    let p80_mla: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
        CubinParam { offset: 0x28, size: 8 },
        CubinParam { offset: 0x30, size: 4 },
        CubinParam { offset: 0x34, size: 4 },
        CubinParam { offset: 0x38, size: 4 },
        CubinParam { offset: 0x3C, size: 4 },
        CubinParam { offset: 0x40, size: 4 },
        CubinParam { offset: 0x44, size: 4 },
        CubinParam { offset: 0x48, size: 8 },
    ];
    ks.push((emit_mla_sparse_attn_sm70(false), p80_mla));
    ks.push((emit_mla_sparse_attn_sm70(true), p80_mla));
    ks.push((emit_mla_split_merge_sm70(), p44));
    ks.push((emit_rmsnorm_bf16w_to_f16_sm70(false), p36));
    ks.push((emit_rmsnorm_bf16w_to_f16_sm70(true), p36));
    ks.push((emit_rope_inplace_f16_sm70(), p40));
    ks.push((emit_hc_pre_f32_sm70(), p28));
    ks.push((emit_hc_post_f32_sm70(), p44_hc));
    ks.push((emit_f32_to_f16_sm70(), p20));
    ks.push((emit_f32_add_inplace_sm70(), p24_add));
    ks.push((emit_swiglu_clamp_f32_to_f16_sm70(), p36));
    let p40_ptrs5: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 8 },
    ];
    let p40_idx: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 4 },
        CubinParam { offset: 0x24, size: 4 },
    ];
    let p52_eng: &[CubinParam] = &[
        CubinParam { offset: 0x00, size: 8 },
        CubinParam { offset: 0x08, size: 8 },
        CubinParam { offset: 0x10, size: 8 },
        CubinParam { offset: 0x18, size: 8 },
        CubinParam { offset: 0x20, size: 4 },
        CubinParam { offset: 0x24, size: 4 },
        CubinParam { offset: 0x28, size: 4 },
        CubinParam { offset: 0x2C, size: 4 },
        CubinParam { offset: 0x30, size: 4 },
    ];

    ks.push((emit_hc_mixes_f32_sm70(), p76_hcmix));
    ks.push((emit_moe_gate_topk_sm70(), p48));
    ks.push((emit_indexer_score_sm70(), p40_idx));
    ks.push((emit_compress_pool2_sm70(), p40_ptrs5));
    ks.push((emit_engram_gate_add_sm70(), p52_eng));

    let specs: Vec<CubinKernelSpec<'_>> = ks
        .iter()
        .map(|(k, p)| CubinKernelSpec { kernel: k, params: p })
        .collect();
    emit_sm70_cubin(&specs)
}

/// Params ABI for `sass_streamk_128x128x32_*`:
/// `(A*, B*, C*, tasks*, M, N, K, alpha, beta, max_tasks_per_cta)` = 56 bytes.
pub const PARAMS_STREAMK_56: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 8 },
    CubinParam { offset: 0x18, size: 8 },
    CubinParam { offset: 0x20, size: 4 },
    CubinParam { offset: 0x24, size: 4 },
    CubinParam { offset: 0x28, size: 4 },
    CubinParam { offset: 0x2C, size: 4 },
    CubinParam { offset: 0x30, size: 4 },
    CubinParam { offset: 0x34, size: 4 },
];

/// Params ABI for `scale_tiles_128x128_f32_sm70`: `(C*, prep*, N, beta)` = 24 bytes.
pub const PARAMS_SCALE_TILES: &[CubinParam] = &[
    CubinParam { offset: 0x00, size: 8 },
    CubinParam { offset: 0x08, size: 8 },
    CubinParam { offset: 0x10, size: 4 },
    CubinParam { offset: 0x14, size: 4 },
];

/// Build the complete multi-kernel `SpinorCoreLM` `sm_70` `.cubin` (18 kernels, zero `ptxas`!).
pub fn build_spinor_sm70_cubin() -> Vec<u8> {
    let mut kernels: Vec<(GeneratedKernel, &'static [CubinParam])> = Vec::new();

    // 1. Step 1 V3 FP16 GEMM (standard 2D non-swizzled grid (N/BN, M/128, 1) + G=8 swizzled variants!)
    for (tile, modes) in [
        (Warp64Tile::Tile128x128, [SassGemmMode::Nn, SassGemmMode::Nt, SassGemmMode::Tn]),
        (Warp64Tile::Tile128x256, [SassGemmMode::Nn, SassGemmMode::Nt, SassGemmMode::Tn]),
    ] {
        for mode in modes {
            kernels.push((emit_gemm_64x64warp_sm70(tile, mode, 0, 2), PARAMS_FP16_GEMM));
        }
    }

    // 2. Step 2 Fused 2-Bit Ternary HMMA.884 (128x128x32 G=1 & G=8 + small-M 16/32/64x64x64)
    kernels.push((emit_ternary_gemm_128x128x32_sm70(0, 2), PARAMS_TERNARY_GEMM));
    let mut k_t_g8 = emit_ternary_gemm_128x128x32_sm70(3, 2);
    k_t_g8.name = "sass_ternary2b_128x128x32_g8_sm70".to_string();
    kernels.push((k_t_g8, PARAMS_TERNARY_GEMM));
    for bm in [16u32, 32, 64] {
        kernels.push((emit_ternary_gemm_small_m_sm70(bm, 2), PARAMS_TERNARY_GEMM));
    }

    // 3. Step 3.2 GPU Absmean Reduce + Dual-Direction FP32 -> 2-Bit Ternary Packer
    kernels.push((emit_absmean_reduce_sm70(), PARAMS_ABSMEAN));
    kernels.push((emit_pack_f32_to_ternary2b_dual_sm70(), PARAMS_PACK_DUAL));

    // 4. Step 3.3 Hybrid Stream-K FP16 GEMM (general NN/NT/TN + symmetric X @ X^T) + tile prep
    kernels.push((emit_scale_tiles_sm70(), PARAMS_SCALE_TILES));
    for mode in [SassGemmMode::Nn, SassGemmMode::Nt, SassGemmMode::Tn] {
        kernels.push((emit_gemm_streamk_128x128x32_sm70(mode, 2), PARAMS_STREAMK_56));
    }

    // 5. Step 4 Ultra-Fast 2-Bit Ternary GEMV (M = 1, 2, 4, 8)
    for mb in [1u32, 2, 4, 8] {
        kernels.push((emit_ternary_gemv_sm70(mb), PARAMS_TERNARY_GEMM));
    }

    let specs: Vec<CubinKernelSpec<'_>> = kernels
        .iter()
        .map(|(k, p)| CubinKernelSpec { kernel: k, params: p })
        .collect();
    emit_sm70_cubin(&specs)
}

// =============================================================================
// C-ABI Exports (`libvolta_tc_nocuda.a` + `include/volta_tc_nocuda.h`)
// =============================================================================

/// Build the full `SpinorCoreLM` `sm_70` `.cubin` into a heap-allocated buffer.
/// Caller must free with `volta_tc_free_buf(*out_buf, *out_len)`. Returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn volta_tc_build_spinor_cubin(
    out_buf: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    if out_buf.is_null() || out_len.is_null() {
        return -1;
    }
    let mut cubin = build_spinor_sm70_cubin().into_boxed_slice();
    let len = cubin.len();
    let ptr = cubin.as_mut_ptr();
    std::mem::forget(cubin);
    *out_buf = ptr;
    *out_len = len;
    0
}

#[no_mangle]
pub unsafe extern "C" fn volta_tc_free_buf(buf: *mut u8, len: usize) {
    if !buf.is_null() && len > 0 {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(buf, len));
    }
}

/// CPU helper: pack row-major `int8_t w_nk[N * K] ∈ {-1, 0, +1}` into coalesced `uint32_t out_kn[(K/16) * N]`.
#[no_mangle]
pub unsafe extern "C" fn volta_tc_pack_ternary_2bit_cpu(
    w_nk: *const i8,
    n: usize,
    k: usize,
    out_kn: *mut u32,
) -> i32 {
    if w_nk.is_null() || out_kn.is_null() || k % 16 != 0 {
        return -1;
    }
    let src = std::slice::from_raw_parts(w_nk, n * k);
    let packed = pack_ternary_2bit_kn(src, n, k);
    ptr::copy_nonoverlapping(packed.as_ptr(), out_kn, packed.len());
    0
}

/// Build Hybrid Stream-K task & prep-tile arrays on CPU for `sass_streamk_128x128x32_*_sm70`.
/// Caller frees `out_tasks` (`*out_tasks_len * sizeof(StreamKTask)`) and `out_prep` with `volta_tc_free_buf`.
#[no_mangle]
pub unsafe extern "C" fn volta_tc_build_streamk_schedule(
    m: u32,
    n: u32,
    k: u32,
    symm_xxt: i32,
    num_ctas: u32,
    out_num_ctas: *mut u32,
    out_max_tasks: *mut u32,
    out_tasks: *mut *mut StreamKTask,
    out_tasks_len: *mut usize,
    out_prep: *mut *mut SkPrepTile,
    out_prep_len: *mut usize,
) -> i32 {
    if m % 128 != 0 || n % 128 != 0 || k % 32 != 0 || k == 0 {
        return -1;
    }
    if symm_xxt != 0 && m != n {
        return -2;
    }
    let sched = build_streamk_schedule(m, n, k, symm_xxt != 0, num_ctas);
    *out_num_ctas = sched.num_ctas;
    *out_max_tasks = sched.max_tasks_per_cta;

    let mut t_box = sched.tasks.into_boxed_slice();
    *out_tasks_len = t_box.len();
    *out_tasks = t_box.as_mut_ptr();
    std::mem::forget(t_box);

    let mut p_box = sched.prep_tiles.into_boxed_slice();
    *out_prep_len = p_box.len();
    *out_prep = p_box.as_mut_ptr();
    std::mem::forget(p_box);
    0
}

/// Opaque handle for zero-CUDA bare-metal Volta GPU device.
pub struct VoltaDevHandle {
    dev: VoltaDevice,
    stg_id: usize,
    code_id: usize,
}

#[no_mangle]
pub unsafe extern "C" fn volta_dev_open(gpu_index: i32) -> *mut VoltaDevHandle {
    let req = if gpu_index < 0 { None } else { Some(gpu_index as usize) };
    let mut dev = match VoltaDevice::open(req) {
        Ok(d) => d,
        Err(_) => return ptr::null_mut(),
    };
    let stg_id = match dev.alloc_sysmem(4 * 1024 * 1024) {
        Ok(id) => id,
        Err(_) => return ptr::null_mut(),
    };
    let code_id = match dev.alloc_vram(256 * 1024) {
        Ok(id) => id,
        Err(_) => return ptr::null_mut(),
    };
    Box::into_raw(Box::new(VoltaDevHandle { dev, stg_id, code_id }))
}

#[no_mangle]
pub unsafe extern "C" fn volta_dev_close(h: *mut VoltaDevHandle) {
    if !h.is_null() {
        let _ = Box::from_raw(h);
    }
}

#[no_mangle]
pub unsafe extern "C" fn volta_dev_alloc_vram(
    h: *mut VoltaDevHandle,
    bytes: usize,
    out_va: *mut u64,
) -> i32 {
    if h.is_null() || out_va.is_null() {
        return -1;
    }
    let dev = &mut (*h).dev;
    match dev.alloc_vram(bytes.max(4096)) {
        Ok(id) => {
            *out_va = dev.buf(id).gpu_va;
            id as i32
        }
        Err(_) => -1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn volta_dev_upload(
    h: *mut VoltaDevHandle,
    dst_va: u64,
    src: *const u8,
    bytes: usize,
) -> i32 {
    if h.is_null() || (src.is_null() && bytes > 0) {
        return -1;
    }
    let handle = &mut *h;
    let cap = handle.dev.buf(handle.stg_id).size;
    let stg_va = handle.dev.buf(handle.stg_id).gpu_va;
    let mut off = 0usize;
    while off < bytes {
        let len = (bytes - off).min(cap);
        ptr::copy_nonoverlapping(src.add(off), handle.dev.buf(handle.stg_id).cpu_ptr, len);
        if handle.dev.dma_copy(dst_va + off as u64, stg_va, len).is_err() {
            return -2;
        }
        off += len;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn volta_dev_download(
    h: *mut VoltaDevHandle,
    dst: *mut u8,
    src_va: u64,
    bytes: usize,
) -> i32 {
    if h.is_null() || (dst.is_null() && bytes > 0) {
        return -1;
    }
    let handle = &mut *h;
    let cap = handle.dev.buf(handle.stg_id).size;
    let stg_va = handle.dev.buf(handle.stg_id).gpu_va;
    let mut off = 0usize;
    while off < bytes {
        let len = (bytes - off).min(cap);
        if handle.dev.dma_copy(stg_va, src_va + off as u64, len).is_err() {
            return -2;
        }
        ptr::copy_nonoverlapping(handle.dev.buf(handle.stg_id).cpu_ptr, dst.add(off), len);
        off += len;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn volta_dev_launch_raw(
    h: *mut VoltaDevHandle,
    sass: *const u8,
    sass_len: usize,
    regs: u32,
    smem_bytes: u32,
    gx: u32,
    gy: u16,
    gz: u16,
    block_x: u16,
    params: *const u8,
    params_len: usize,
    iters: usize,
    out_ns: *mut u64,
) -> i32 {
    if h.is_null() || sass.is_null() || params.is_null() || iters == 0 || iters > 256 {
        return -1;
    }
    let handle = &mut *h;
    let code_va = handle.dev.buf(handle.code_id).gpu_va;
    let mut padded = vec![0u8; sass_len + 4096];
    ptr::copy_nonoverlapping(sass, padded.as_mut_ptr(), sass_len);
    if volta_dev_upload(h, code_va, padded.as_ptr(), padded.len()) != 0 {
        return -2;
    }
    let p_slice = std::slice::from_raw_parts(params, params_len);
    match handle.dev.launch_compute(
        code_va,
        None,
        regs,
        1,
        smem_bytes,
        0,
        (gx, gy, gz),
        (block_x, 1, 1),
        p_slice,
        iters,
    ) {
        Ok(ns) => {
            if !out_ns.is_null() {
                *out_ns = ns;
            }
            0
        }
        Err(_) => -3,
    }
}
}
#[cfg(feature = "nvidia-sm70")]
pub use sm70_cabi::*;
