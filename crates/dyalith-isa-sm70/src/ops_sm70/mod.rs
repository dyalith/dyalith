//! Pure-Rust Volta (`GV100` / `sm_70`) SASS Transformer Primitives for `DeepSeek-V4.1-Flash-1214`.
//!
//! Zero CUDA libraries, zero `ptxas`, zero external crates.
//! Kernels emitted:
//! 1. `sass_rmsnorm_f32_bf16w_to_f16_sm70` — Exact RMSNorm (`eps=1e-20`, FP32 in, BF16 weight, FP16 out)
//! 2. `sass_rmsnorm_f16_bf16w_to_f16_sm70` — Exact RMSNorm (`eps=1e-20`, FP16 in, BF16 weight, FP16 out)
//! 3. `sass_rope_inplace_f16_sm70`         — Complex RoPE (`rope_dim=64`, forward & inverse conjugate)
//! 4. `sass_bf16_gemv_m{1,6}_sm70`         — Zero-SMEM coalesced 512B/warp BF16 GEMV (`lm_head`, `gate`, `wo_a`)
//! 5. `sass_hc_pre_f32_sm70`               — Hyper-Connections (`hc_mult=4`) collapse `[M, 4, D] -> [M, D]`
//! 6. `sass_hc_post_f32_sm70`              — Hyper-Connections (`hc_mult=4`) expand+mix `[M, D] + [M, 4, D] -> [M, 4, D]`

#![allow(dead_code)]

use crate::sass_sm70::{Ctrl, Pred, Sm70Asm, Src, RZ};

pub use dyalith_core::abi_consts::{
    VOCAB_SHARD_RECORD_BYTES, VOCAB_SHARD_RECORD_U32S, VOCAB_SHARD_TOPK,
};

mod norm_rope_gemv;
mod elementwise_hc_basic;
mod routing_indexer_engram;
mod hc_sinkhorn;
mod kv_mem_ops;
mod bf16_hmma_splitk;
mod p2p_fused;
mod topk_vocab_fp4;
mod route_ar_sync;

pub use norm_rope_gemv::{
    emit_rmsnorm_bf16w_to_f16_sm70, emit_rmsnorm_strided_f32_to_f16_sm70,
    emit_rope_inplace_f16_sm70, emit_q_f32_to_f16_rope_sm70, emit_bf16_gemv_sm70,
};
pub use elementwise_hc_basic::{
    emit_hc_pre_f32_sm70, emit_hc_post_f32_sm70, emit_hc_post_bf16_sm70, emit_f32_to_f16_sm70,
    emit_f32_scaled_to_f16_sm70, emit_f32_add_inplace_sm70, emit_swiglu_clamp_f32_to_f16_sm70,
    emit_swiglu_clamp_interleaved_f32_to_f16_sm70, emit_hc_mixes_f32_sm70,
};
pub use routing_indexer_engram::{
    emit_moe_gate_topk_sm70, emit_indexer_score_sm70, emit_compress_pool2_sm70,
    emit_engram_gate_add_sm70, emit_argmax_rows_f32_sm70, emit_markov_gemv_top2_sm70,
};
pub use hc_sinkhorn::{
    emit_hc_mixes_proj_sm70, emit_hc_mixes_proj_m6_sm70, emit_hc_mixes_proj_wide_sm70,
    emit_hc_mixes_sinkhorn_sm70, emit_hc_mixes_proj_s32_sm70, emit_hc_mixes_proj_m6_s32_sm70,
    emit_hc_mixes_sinkhorn_s32_sm70,
};
pub use kv_mem_ops::{
    emit_kv_scatter_ring_sm70, emit_moe_reduce_add_f32_sm70, emit_moe_reduce_add_bf16_sm70,
    emit_copy_2d_u32_sm70, emit_copy_f32_vec4_sm70, emit_gather_rows_f16_sm70,
    emit_scatter_add_weighted_f32_sm70, emit_block_max_64_f32_sm70,
};
pub use bf16_hmma_splitk::{
    emit_bf16_hmma_64x64x32_sm70, emit_f32_to_bf16_pack_sm70, emit_bf16_to_f32_unpack_sm70,
    emit_bf16_broadcast_hc4_sm70, SplitKOut, emit_splitk_reduce_sm70, emit_splitk_reduce_f32_sm70,
    emit_bf16_hmma_16x32x64_sm70,
};
pub use p2p_fused::{
    emit_p2p_bf16_push_sm70, emit_p2p_bf16_reduce_sm70, emit_hc_pre_rmsnorm_f16_sm70,
    emit_hc_pre_rmsnorm_f16_fast_sm70, emit_splitk_reduce_rmsnorm_f16_sm70,
    emit_splitk_reduce_rmsnorm_f16_fast_sm70, emit_splitk_rms_kv_rope_ring_sm70,
    emit_splitk_reduce_gate_topk_sm70, emit_splitk_reduce_swiglu_f16_sm70,
};
pub use topk_vocab_fp4::{
    emit_topk512_f32_rows_sm70, emit_vocab_shard_topk64_lse_sm70, emit_fp16_to_fp4_e4m3_kv_sm70,
    emit_fp16_to_mxfp4_ik_sm70,
};
pub use route_ar_sync::{
    GPU_ROUTE_EXACT_OFF_G1, GPU_ROUTE_EXACT_OFF_G2, GPU_ROUTE_EXACT_OFF_G4,
    GPU_ROUTE_EXACT_OFF_ALL, GPU_ROUTE_EXACT_OFF_SW, GPU_ROUTE_EXACT_OFF_DN,
    GPU_ROUTE_EXACT_OFF_KL, GPU_ROUTE_IQ2_M1_OFF_EIDS, GPU_ROUTE_IQ2_M1_OFF_RW,
    GPU_ROUTE_IQ2_M1_OFF_KL, GPU_ROUTE_IQ2_OFF_IND1, GPU_ROUTE_IQ2_OFF_IND2,
    GPU_ROUTE_IQ2_OFF_HMMA, GPU_ROUTE_IQ2_OFF_KL, emit_gpu_route_pack_exact_sm70,
    emit_gpu_route_pack_iq2_sm70, emit_gpu_ar_f32_reduce4_sm70, emit_globaltimer_stamp_sm70,
    emit_gpu_ar_sem_poll_sm70,
};

#[cfg(test)]
mod tests;

#[inline]
fn emit_add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn emit_add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(6));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}
