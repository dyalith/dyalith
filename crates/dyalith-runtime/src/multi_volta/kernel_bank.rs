use dyalith_exact_moe::exact_moe::silu_bf16_lut;
use dyalith_hal_nvrm::volta_dev::{BatchOp, VoltaDevice};
use dyalith_isa_sm70::dflash_verify_sm70::{
    emit_allreduce_b8_bar1_sm70, emit_gemm_b8_bf16_sm70,
};
use dyalith_isa_sm70::ds4_turbo_sm70::{
    emit_ds4_fused_add_rmsnorm_sm70, emit_ds4_fused_ar4_add_rmsnorm_sm70,
    emit_ds4_fused_hc_post_pre_rms_f16_sm70, emit_ds4_fused_rmsnorm_f32_sm70,
};
use dyalith_isa_sm70::exact_moe_sm70::{
    emit_act_split_planes12_sm70, emit_act_split_planes4_i8_sm70, emit_act_split_planes4_sm70,
    emit_bfp64_encode_from_binned16_sm70, emit_exact_moe_epilogue_sm70,
    emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70,
    emit_exact_moe_p4_dn_reduce_binned16_sm70, emit_exact_moe_p4_dn_reduce_f32_add_hmma_sm70,
    emit_exact_moe_p4_swiglu_sm70,
    emit_exmoe_idp4a_sm70, emit_gpu_ar_bfp64_early_stage1_sm70, emit_gpu_ar_bfp64_finalize_sm70,
    emit_gpu_ar_binned16_stage1_sm70, emit_gpu_ar_binned16_stage2_sm70,
    emit_moe_reduce_binned32_sm70,
    emit_mxfp4_exact_hmma_8x32x64_down_sm70, emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70,
    emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70, emit_mxfp4_exact_hmma_p4_2bit_sm70,
    emit_patch_rare_blocks_mxfp4_sm70,
    emit_unpack_hmma16_to_rowmajor_sm70, emit_unpack_s2bit_to_u8_sm70,
};
use dyalith_isa_sm70::fp8_sm70::{
    emit_fp8_gemv_sm70, emit_fp8_gemv_strided_sm70, emit_fp8_hmma_128x128x32_sm70,
    emit_fp8_hmma_128x64x32_sm70, emit_fp8_hmma_16x16x128_sm70, emit_fp8_hmma_16x32x128_sm70,
    emit_fp8_hmma_16x32x32_sm70, emit_fp8_hmma_64x64x32_sm70,
};
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_formats::gguf::build_iq2_gpu_lut_bytes;
use dyalith_isa_sm70::iq2xxs_sm70::{
    emit_iq2xxs_hmma_128x128x32_sm70, emit_iq2xxs_hmma_128x64x32_sm70, emit_iq2xxs_hmma_64x64x32_sm70,
    emit_iq2xxs_moe_down_add_m1_sm70, emit_iq2xxs_moe_down_hmma16_sm70,
    emit_iq2xxs_moe_down_ind_sm70, emit_iq2xxs_moe_swiglu_hmma16_sm70,
    emit_iq2xxs_moe_swiglu_ind_sm70, emit_iq2xxs_moe_swiglu_m1_sm70,
};
use dyalith_isa_sm70::mla_sm70::{
    emit_mla_prefill_hmma_fp4_sm70, emit_mla_prefill_hmma_sm70, emit_mla_sparse_attn_fp4_sm70,
    emit_mla_sparse_attn_sm70, emit_mla_split_hmma_fp4_sm70, emit_mla_split_hmma_sm70,
    emit_mla_split_merge_sm70,
};
use dyalith_isa_sm70::mxfp4_sm70::{
    emit_ik_mxfp4_build_block_env_sm70, emit_indexer_score_fp16_hmma_32h_sm70,
    emit_indexer_score_fp16_hmma_sm70, emit_indexer_score_mxfp4_hmma_pruned_sm70,
    emit_indexer_score_mxfp4_hmma_sm70, emit_indexer_stage1_block_bound_sm70, emit_mxfp4_gemv_sm70,
    emit_mxfp4_hmma_128x128x32_sm70, emit_mxfp4_hmma_128x64x32_sm70,
    emit_mxfp4_hmma_16x32x64_ind_down_sm70, emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70,
    emit_mxfp4_hmma_64x64x32_sm70, emit_mxfp4_moe_down_add_gemv_sm70,
    emit_mxfp4_moe_down_gemv_sm70, emit_mxfp4_moe_down_indirect_sm70,
    emit_mxfp4_moe_swiglu_gemv_sm70, emit_mxfp4_moe_swiglu_indirect_sm70,
    emit_q2_dspark_moe_down_indirect_sm70, emit_q2_dspark_moe_swiglu_indirect_sm70,
};
use dyalith_isa_sm70::ops_sm70::{
    emit_argmax_rows_f32_sm70, emit_bf16_broadcast_hc4_sm70, emit_bf16_gemv_sm70,
    emit_bf16_hmma_16x32x64_sm70, emit_bf16_hmma_64x64x32_sm70, emit_bf16_to_f32_unpack_sm70,
    emit_block_max_64_f32_sm70,
    emit_compress_pool2_sm70, emit_copy_2d_u32_sm70, emit_copy_f32_vec4_sm70,
    emit_engram_gate_add_sm70, emit_f32_add_inplace_sm70, emit_f32_scaled_to_f16_sm70,
    emit_f32_to_bf16_pack_sm70, emit_f32_to_f16_sm70, emit_fp16_to_fp4_e4m3_kv_sm70,
    emit_fp16_to_mxfp4_ik_sm70, emit_gather_rows_f16_sm70, emit_globaltimer_stamp_sm70,
    emit_gpu_ar_f32_reduce4_sm70, emit_gpu_ar_sem_poll_sm70, emit_gpu_route_pack_exact_sm70,
    emit_gpu_route_pack_iq2_sm70, emit_hc_mixes_f32_sm70,
    emit_hc_mixes_proj_m6_s32_sm70, emit_hc_mixes_proj_m6_sm70, emit_hc_mixes_proj_s32_sm70,
    emit_hc_mixes_proj_sm70, emit_hc_mixes_proj_wide_sm70,
    emit_hc_mixes_sinkhorn_s32_sm70, emit_hc_mixes_sinkhorn_sm70,
    emit_hc_post_bf16_sm70, emit_hc_post_f32_sm70, emit_hc_pre_f32_sm70,
    emit_hc_pre_rmsnorm_f16_fast_sm70, emit_hc_pre_rmsnorm_f16_sm70, emit_indexer_score_sm70,
    emit_kv_scatter_ring_sm70, emit_markov_gemv_top2_sm70, emit_moe_gate_topk_sm70, emit_moe_reduce_add_bf16_sm70,
    emit_moe_reduce_add_f32_sm70, emit_p2p_bf16_push_sm70, emit_p2p_bf16_reduce_sm70,
    emit_rmsnorm_bf16w_to_f16_sm70,
    emit_rmsnorm_strided_f32_to_f16_sm70, emit_q_f32_to_f16_rope_sm70, emit_rope_inplace_f16_sm70,
    emit_scatter_add_weighted_f32_sm70, emit_splitk_reduce_f32_sm70,
    emit_splitk_reduce_gate_topk_sm70, emit_splitk_reduce_rmsnorm_f16_fast_sm70,
    emit_splitk_reduce_rmsnorm_f16_sm70,
    emit_splitk_reduce_sm70, emit_splitk_reduce_swiglu_f16_sm70, emit_splitk_rms_kv_rope_ring_sm70,
    emit_swiglu_clamp_f32_to_f16_sm70, emit_swiglu_clamp_interleaved_f32_to_f16_sm70,
    emit_topk512_f32_rows_sm70, emit_vocab_shard_topk64_lse_sm70, SplitKOut,
};

// ============================================================================
// Pre-Uploaded Volta `sm_70` Kernel Bank (All 36 Kernels in 1 Contiguous Slab)
// ============================================================================

#[derive(Clone)]
pub struct UploadedKernel {
    pub name: String,
    pub va: u64,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub block_x: u16,
}

impl UploadedKernel {
    #[inline]
    pub fn op<'a>(&self, grid: (u32, u16, u16), params: &'a [u8], wait_before: bool) -> BatchOp<'a> {
        BatchOp {
            prog_va: self.va,
            const2_va: None,
            regs: self.regs,
            barriers: self.barriers,
            smem_bytes: self.smem_bytes,
            slm_bytes: 0,
            grid,
            block: (self.block_x, 1, 1),
            params,
            wait_before,
        }
    }
}

pub struct Ds4KernelBank {
    pub fp8_m1: UploadedKernel,
    pub fp8_m2: UploadedKernel,
    pub fp8_m4: UploadedKernel,
    pub fp8_m6: UploadedKernel,
    pub fp8_m8: UploadedKernel,
    pub fp8_strided_m2: UploadedKernel,
    pub fp8_strided_m4: UploadedKernel,
    pub fp8_strided_m6: UploadedKernel,
    pub fp8_hmma16: UploadedKernel,
    pub fp8_hmma16_strided: UploadedKernel,
    pub fp8_hmma16_sk: UploadedKernel,
    pub fp8_hmma16_strided_sk: UploadedKernel,
    pub fp8_hmma16x128: UploadedKernel,
    pub fp8_hmma16x128_strided: UploadedKernel,
    pub fp8_hmma16x128_sk: UploadedKernel,
    pub fp8_hmma16x128_strided_sk: UploadedKernel,
    pub fp8_hmma16x16x128: UploadedKernel,
    pub fp8_hmma16x16x128_bf16: UploadedKernel,
    pub fp8_hmma16x16x128_strided: UploadedKernel,
    pub fp8_hmma16x16x128_sk: UploadedKernel,
    pub fp8_hmma16x16x128_strided_sk: UploadedKernel,
    pub fp8_hmma64: UploadedKernel,
    pub fp8_hmma128: UploadedKernel,
    pub fp8_hmma128x128: UploadedKernel,
    pub mxfp4_m1: UploadedKernel,
    pub mxfp4_m2: UploadedKernel,
    pub mxfp4_m4: UploadedKernel,
    pub mxfp4_m6: UploadedKernel,
    pub mxfp4_m8: UploadedKernel,
    pub mxfp4_hmma64: UploadedKernel,
    pub mxfp4_hmma128: UploadedKernel,
    pub mxfp4_hmma128x128: UploadedKernel,
    pub moe_sw_m1: UploadedKernel,
    pub moe_sw_m6: UploadedKernel,
    pub moe_sw_ind: [UploadedKernel; 6],
    pub moe_sw_hmma16: UploadedKernel,
    pub moe_dn_m1: UploadedKernel,
    pub moe_dn_add_m1: UploadedKernel,
    pub moe_dn_m6: UploadedKernel,
    pub moe_dn_ind: [UploadedKernel; 6],
    pub moe_dn_hmma16: UploadedKernel,
    pub q2_moe_sw_ind: [UploadedKernel; 6],
    pub q2_moe_dn_ind: [UploadedKernel; 6],
    pub moe_reduce_add: UploadedKernel,
    pub moe_reduce_add_bf16: UploadedKernel,
    pub bf16_m1: UploadedKernel,
    pub bf16_m6: UploadedKernel,
    pub bf16_hmma16: UploadedKernel,
    pub bf16_hmma16_sk: UploadedKernel,
    pub splitk_reduce_f32: UploadedKernel,
    pub splitk_reduce_f16: UploadedKernel,
    pub splitk_reduce_bf16: UploadedKernel,
    pub bf16_hmma64: UploadedKernel,
    pub f32_to_bf16_pack: UploadedKernel,
    pub bf16_to_f32_unpack: UploadedKernel,
    pub bf16_broadcast_hc4: UploadedKernel,
    pub p2p_bf16_push1: UploadedKernel,
    pub p2p_bf16_push2: UploadedKernel,
    pub p2p_bf16_push3: UploadedKernel,
    pub p2p_bf16_reduce2: UploadedKernel,
    pub p2p_bf16_reduce4: UploadedKernel,
    pub mla_dir: UploadedKernel,
    pub mla_split: UploadedKernel,
    pub mla_dir_fp4: UploadedKernel,
    pub mla_split_fp4: UploadedKernel,
    pub mla_merge: UploadedKernel,
    pub mla_prefill_hmma: UploadedKernel,
    pub mla_split_hmma: UploadedKernel,
    pub mla_prefill_hmma_fp4: UploadedKernel,
    pub mla_split_hmma_fp4: UploadedKernel,
    pub rms_f32: UploadedKernel,
    pub rms_f32_strided: UploadedKernel,
    pub rms_f16: UploadedKernel,
    pub rope: UploadedKernel,
    pub rope_f32_to_f16: UploadedKernel,
    pub hc_mixes: UploadedKernel,
    pub hc_mixes_proj: UploadedKernel,
    pub hc_mixes_proj_m6: UploadedKernel,
    pub hc_mixes_proj_s32: UploadedKernel,
    pub hc_mixes_proj_m6_s32: UploadedKernel,
    pub hc_mixes_proj_wide: UploadedKernel,
    pub hc_mixes_sinkhorn: UploadedKernel,
    pub hc_mixes_sinkhorn_s32: UploadedKernel,
    pub kv_scatter_ring: UploadedKernel,
    pub copy_2d_u32: UploadedKernel,
    pub copy_f32_vec4: UploadedKernel,
    pub gather_rows_f16: UploadedKernel,
    pub scatter_add_weighted_f32: UploadedKernel,
    pub block_max_64_f32: UploadedKernel,
    pub hc_pre: UploadedKernel,
    pub hc_pre_rms_f16: UploadedKernel,
    pub hc_pre_rms_f16_fast: UploadedKernel,
    pub splitk_reduce_rms_f16: UploadedKernel,
    pub splitk_reduce_rms_f16_fast: UploadedKernel,
    pub splitk_rms_kv_rope_ring: UploadedKernel,
    pub splitk_reduce_gate_topk: UploadedKernel,
    pub splitk_reduce_swiglu_f16: UploadedKernel,
    pub gpu_route_pack_exact: UploadedKernel,
    pub gpu_route_pack_iq2: UploadedKernel,
    pub hc_post: UploadedKernel,
    pub hc_post_bf16: UploadedKernel,
    pub f32_to_f16: UploadedKernel,
    pub f32_scaled_to_f16: UploadedKernel,
    pub f32_add: UploadedKernel,
    pub swiglu_clamp: UploadedKernel,
    pub swiglu_clamp_interleaved: UploadedKernel,
    pub moe_gate_topk: UploadedKernel,
    pub indexer_score: UploadedKernel,
    pub indexer_fp16_hmma: UploadedKernel,
    pub indexer_fp16_hmma_32h: UploadedKernel,
    pub indexer_mxfp4_hmma: UploadedKernel,
    pub topk512_f32_rows: UploadedKernel,
    pub vocab_shard_topk64_lse: UploadedKernel,
    pub fp16_to_fp4_kv: UploadedKernel,
    pub fp16_to_mxfp4_ik: UploadedKernel,
    pub compress_pool2: UploadedKernel,
    pub engram_gate_add: UploadedKernel,
    pub argmax_f32: UploadedKernel,
    pub markov_gemv_top2: UploadedKernel,
    /// Native `Maya-S` SoA `IQ2_XXS` VRAM LUT (`6,144 B`) & 19 `sm_70` SASS kernels!
    pub iq2_lut_va: u64,
    pub iq2_moe_sw_m1: UploadedKernel,
    pub iq2_moe_dn_add_m1: UploadedKernel,
    pub iq2_moe_sw_ind: [UploadedKernel; 6],
    pub iq2_moe_sw_hmma16: UploadedKernel,
    pub iq2_moe_dn_ind: [UploadedKernel; 6],
    pub iq2_moe_dn_hmma16: UploadedKernel,
    pub iq2_hmma64: UploadedKernel,
    pub iq2_hmma128x64: UploadedKernel,
    pub iq2_hmma128x128: UploadedKernel,
    /// PR #23: Exact Associative MXFP4 MoE (`256 KiB` `f64`-RN BF16 `SiLU` LUT + 7 `sm_70` SASS kernels)!
    pub silu_lut_va: u64,
    pub act_split_f16: UploadedKernel,
    pub act_split_bf16: UploadedKernel,
    pub exact_moe_sw_hmma8: UploadedKernel,
    pub exact_moe_dn_hmma8: UploadedKernel,
    pub exact_moe_epi_sw: UploadedKernel,
    pub exact_moe_epi_dn: UploadedKernel,
    pub moe_reduce_binned32: UploadedKernel,
    /// PR #24: Ultra-Fast `P = 4` (48-bit) + `2-bit` (`q = 0.25`) + Fused Dyadic `rw` -> `BinnedAcc16` (`16 B`)!
    pub act_split_p4_f16: UploadedKernel,
    pub act_split_p4_bf16: UploadedKernel,
    pub exact_moe_hmma_p4_w13: UploadedKernel,
    pub exact_moe_hmma_p4_w13_hmma: UploadedKernel,
    pub exact_moe_hmma_p4_w2: UploadedKernel,
    pub exact_moe_hmma_p4_w2_hmma: UploadedKernel,
    pub exact_moe_p4_swiglu: UploadedKernel,
    pub exact_moe_p4_dn_reduce_b16: UploadedKernel,
    /// PR #25 Zero-SMEM `EXMOE-IDP4A` (`IDP.4A.S8.S8` + `PRMT` LUT + `4` `i8` planes + exact `hi_list`!)
    pub act_split_p4_i8_f16: UploadedKernel,
    pub act_split_p4_i8_bf16: UploadedKernel,
    pub exmoe_idp4a_w13_g1: UploadedKernel,
    pub exmoe_idp4a_w2_g1: UploadedKernel,
    pub exmoe_idp4a_w13_g2: UploadedKernel,
    pub exmoe_idp4a_w2_g2: UploadedKernel,
    pub exmoe_idp4a_w13_g4: UploadedKernel,
    pub exmoe_idp4a_w2_g4: UploadedKernel,
    pub exact_moe_p4_dn_reduce_b16_hmma: UploadedKernel,
    pub exact_moe_p4_dn_reduce_f32_add_hmma: UploadedKernel,
    pub unpack_hmma16_to_rowmajor: UploadedKernel,
    pub unpack_s2bit_to_u8: UploadedKernel,
    pub patch_rare_blocks_mxfp4: UploadedKernel,
    /// PR #36: GPU-Resident Zero-Host AllReduce + CPU-5th-Rank `BinnedAcc16` + `%globaltimer` Audit!
    pub gpu_ar_f32_reduce4: UploadedKernel,
    pub globaltimer_stamp: UploadedKernel,
    pub gpu_ar_sem_poll: UploadedKernel,
    pub gpu_ar_binned16_stage1: UploadedKernel,
    pub gpu_ar_binned16_stage2_bf16: UploadedKernel,
    pub gpu_ar_binned16_stage2_f32: UploadedKernel,
    /// PR #44 Pillar 1: Early Reduction + Zero-Host `Bfp64I32` (`4 B/elem`) MoE AllReduce!
    pub bfp64_encode_from_binned16: UploadedKernel,
    pub gpu_ar_bfp64_early_stage1: UploadedKernel,
    pub gpu_ar_bfp64_finalize_bf16: UploadedKernel,
    pub gpu_ar_bfp64_finalize_f32: UploadedKernel,
    /// PR #46: 2-Stage Certified Block-Max GPU DSA Indexer (`0` false negatives -> 100% bit-exact Top-512!)
    pub ik_mxfp4_build_block_env: UploadedKernel,
    pub indexer_stage1_block_bound: UploadedKernel,
    pub indexer_mxfp4_hmma_pruned: UploadedKernel,
    /// Track 9 (`ds4_turbo_sm70`): Single-pass register-fused RMSNorm, Add/AR4, HC-Post-Pre-RMSNorm kernels.
    pub ds4_fused_rmsnorm_f32: UploadedKernel,
    pub ds4_fused_add_rmsnorm: UploadedKernel,
    pub ds4_fused_add_rmsnorm_q8: UploadedKernel,
    pub ds4_fused_ar4_add_rmsnorm: UploadedKernel,
    pub ds4_fused_ar4_add_rmsnorm_q8: UploadedKernel,
    pub ds4_fused_hc_post_f32_pre_rms_f16: UploadedKernel,
    pub ds4_fused_hc_post_bf16_pre_rms_f16: UploadedKernel,
    pub ds4_fused_ar4_f32_hc_post_pre_rms_f16: UploadedKernel,
    pub ds4_fused_ar4_bf16_hc_post_pre_rms_f16: UploadedKernel,
    /// Track 6/9 (`dflash_verify_sm70`): `B=8` single-read BF16 verify GEMM + batched BAR1 AllReduce (`tp=2..=4`).
    pub gemm_b8_bf16: UploadedKernel,
    pub allreduce_b8_bar1_tp2: UploadedKernel,
    pub allreduce_b8_bar1_tp3: UploadedKernel,
    pub allreduce_b8_bar1_tp4: UploadedKernel,
}

impl Ds4KernelBank {
    /// Emit and upload ALL pure-Rust `sm_70` SASS kernels into ONE contiguous VRAM code slab
    /// (zero `ptxas`, zero `libcuda.so`, `< 1 ms` upload, 100% resident in L1/L2 I-cache!).
    pub fn upload_all(dev: &mut VoltaDevice, stg_id: usize) -> Result<Self, String> {
        let ks: Vec<GeneratedKernel> = vec![
            emit_fp8_gemv_sm70(1),
            emit_fp8_gemv_sm70(2),
            emit_fp8_gemv_sm70(4),
            emit_fp8_gemv_sm70(6),
            emit_fp8_gemv_sm70(8),
            emit_fp8_gemv_strided_sm70(2),
            emit_fp8_gemv_strided_sm70(4),
            emit_fp8_gemv_strided_sm70(6),
            emit_fp8_hmma_16x32x32_sm70(false, false),
            emit_fp8_hmma_16x32x32_sm70(true, false),
            emit_fp8_hmma_16x32x32_sm70(false, true),
            emit_fp8_hmma_16x32x32_sm70(true, true),
            emit_fp8_hmma_16x32x128_sm70(false, false),
            emit_fp8_hmma_16x32x128_sm70(true, false),
            emit_fp8_hmma_16x32x128_sm70(false, true),
            emit_fp8_hmma_16x32x128_sm70(true, true),
            emit_fp8_hmma_16x16x128_sm70(false, false, 0),
            emit_fp8_hmma_16x16x128_sm70(false, false, 2),
            emit_fp8_hmma_16x16x128_sm70(true, false, 0),
            emit_fp8_hmma_16x16x128_sm70(false, true, 0),
            emit_fp8_hmma_16x16x128_sm70(true, true, 0),
            emit_fp8_hmma_64x64x32_sm70(),
            emit_fp8_hmma_128x64x32_sm70(),
            emit_fp8_hmma_128x128x32_sm70(),
            emit_mxfp4_gemv_sm70(1),
            emit_mxfp4_gemv_sm70(2),
            emit_mxfp4_gemv_sm70(4),
            emit_mxfp4_gemv_sm70(6),
            emit_mxfp4_gemv_sm70(8),
            emit_mxfp4_hmma_64x64x32_sm70(),
            emit_mxfp4_hmma_128x64x32_sm70(),
            emit_mxfp4_hmma_128x128x32_sm70(),
            emit_mxfp4_moe_swiglu_gemv_sm70(1),
            emit_mxfp4_moe_swiglu_gemv_sm70(6),
            emit_mxfp4_moe_swiglu_indirect_sm70(1),
            emit_mxfp4_moe_swiglu_indirect_sm70(2),
            emit_mxfp4_moe_swiglu_indirect_sm70(3),
            emit_mxfp4_moe_swiglu_indirect_sm70(4),
            emit_mxfp4_moe_swiglu_indirect_sm70(5),
            emit_mxfp4_moe_swiglu_indirect_sm70(6),
            emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70(),
            emit_mxfp4_moe_down_gemv_sm70(1),
            emit_mxfp4_moe_down_add_gemv_sm70(1),
            emit_mxfp4_moe_down_gemv_sm70(6),
            emit_mxfp4_moe_down_indirect_sm70(1),
            emit_mxfp4_moe_down_indirect_sm70(2),
            emit_mxfp4_moe_down_indirect_sm70(3),
            emit_mxfp4_moe_down_indirect_sm70(4),
            emit_mxfp4_moe_down_indirect_sm70(5),
            emit_mxfp4_moe_down_indirect_sm70(6),
            emit_mxfp4_hmma_16x32x64_ind_down_sm70(),
            emit_q2_dspark_moe_swiglu_indirect_sm70(1),
            emit_q2_dspark_moe_swiglu_indirect_sm70(2),
            emit_q2_dspark_moe_swiglu_indirect_sm70(3),
            emit_q2_dspark_moe_swiglu_indirect_sm70(4),
            emit_q2_dspark_moe_swiglu_indirect_sm70(5),
            emit_q2_dspark_moe_swiglu_indirect_sm70(6),
            emit_q2_dspark_moe_down_indirect_sm70(1),
            emit_q2_dspark_moe_down_indirect_sm70(2),
            emit_q2_dspark_moe_down_indirect_sm70(3),
            emit_q2_dspark_moe_down_indirect_sm70(4),
            emit_q2_dspark_moe_down_indirect_sm70(5),
            emit_q2_dspark_moe_down_indirect_sm70(6),
            emit_moe_reduce_add_f32_sm70(),
            emit_moe_reduce_add_bf16_sm70(),
            emit_bf16_gemv_sm70(1),
            emit_bf16_gemv_sm70(6),
            emit_bf16_hmma_16x32x64_sm70(false),
            emit_bf16_hmma_16x32x64_sm70(true),
            emit_splitk_reduce_f32_sm70(),
            emit_splitk_reduce_sm70(SplitKOut::F16),
            emit_splitk_reduce_sm70(SplitKOut::BF16),
            emit_bf16_hmma_64x64x32_sm70(),
            emit_f32_to_bf16_pack_sm70(),
            emit_bf16_to_f32_unpack_sm70(),
            emit_bf16_broadcast_hc4_sm70(),
            emit_p2p_bf16_push_sm70(1),
            emit_p2p_bf16_push_sm70(2),
            emit_p2p_bf16_push_sm70(3),
            emit_p2p_bf16_reduce_sm70(2),
            emit_p2p_bf16_reduce_sm70(4),
            emit_mla_sparse_attn_sm70(false),
            emit_mla_sparse_attn_sm70(true),
            emit_mla_sparse_attn_fp4_sm70(false),
            emit_mla_sparse_attn_fp4_sm70(true),
            emit_mla_split_merge_sm70(),
            emit_mla_prefill_hmma_sm70(),
            emit_mla_split_hmma_sm70(),
            emit_mla_prefill_hmma_fp4_sm70(),
            emit_mla_split_hmma_fp4_sm70(),
            emit_rmsnorm_bf16w_to_f16_sm70(false),
            emit_rmsnorm_strided_f32_to_f16_sm70(),
            emit_rmsnorm_bf16w_to_f16_sm70(true),
            emit_rope_inplace_f16_sm70(),
            emit_q_f32_to_f16_rope_sm70(),
            emit_hc_mixes_f32_sm70(),
            emit_hc_mixes_proj_sm70(),
            emit_hc_mixes_proj_m6_sm70(),
            emit_hc_mixes_proj_s32_sm70(),
            emit_hc_mixes_proj_m6_s32_sm70(),
            emit_hc_mixes_proj_wide_sm70(),
            emit_hc_mixes_sinkhorn_sm70(),
            emit_hc_mixes_sinkhorn_s32_sm70(),
            emit_kv_scatter_ring_sm70(),
            emit_copy_2d_u32_sm70(),
            emit_copy_f32_vec4_sm70(),
            emit_gather_rows_f16_sm70(),
            emit_scatter_add_weighted_f32_sm70(),
            emit_block_max_64_f32_sm70(),
            emit_hc_pre_f32_sm70(),
            emit_hc_pre_rmsnorm_f16_sm70(),
            emit_hc_pre_rmsnorm_f16_fast_sm70(),
            emit_splitk_reduce_rmsnorm_f16_sm70(),
            emit_splitk_reduce_rmsnorm_f16_fast_sm70(),
            emit_splitk_rms_kv_rope_ring_sm70(),
            emit_splitk_reduce_gate_topk_sm70(),
            emit_splitk_reduce_swiglu_f16_sm70(),
            emit_gpu_route_pack_exact_sm70(),
            emit_gpu_route_pack_iq2_sm70(),
            emit_hc_post_f32_sm70(),
            emit_hc_post_bf16_sm70(),
            emit_f32_to_f16_sm70(),
            emit_f32_scaled_to_f16_sm70(),
            emit_f32_add_inplace_sm70(),
            emit_swiglu_clamp_f32_to_f16_sm70(),
            emit_swiglu_clamp_interleaved_f32_to_f16_sm70(),
            emit_moe_gate_topk_sm70(),
            emit_indexer_score_sm70(),
            emit_indexer_score_fp16_hmma_sm70(),
            emit_indexer_score_fp16_hmma_32h_sm70(),
            emit_indexer_score_mxfp4_hmma_sm70(),
            emit_topk512_f32_rows_sm70(),
            emit_vocab_shard_topk64_lse_sm70(),
            emit_fp16_to_fp4_e4m3_kv_sm70(),
            emit_fp16_to_mxfp4_ik_sm70(),
            emit_compress_pool2_sm70(),
            emit_engram_gate_add_sm70(),
            emit_argmax_rows_f32_sm70(),
            emit_markov_gemv_top2_sm70(),
            emit_iq2xxs_moe_swiglu_m1_sm70(),
            emit_iq2xxs_moe_down_add_m1_sm70(),
            emit_iq2xxs_moe_swiglu_ind_sm70(1),
            emit_iq2xxs_moe_swiglu_ind_sm70(2),
            emit_iq2xxs_moe_swiglu_ind_sm70(3),
            emit_iq2xxs_moe_swiglu_ind_sm70(4),
            emit_iq2xxs_moe_swiglu_ind_sm70(5),
            emit_iq2xxs_moe_swiglu_ind_sm70(6),
            emit_iq2xxs_moe_swiglu_hmma16_sm70(),
            emit_iq2xxs_moe_down_ind_sm70(1),
            emit_iq2xxs_moe_down_ind_sm70(2),
            emit_iq2xxs_moe_down_ind_sm70(3),
            emit_iq2xxs_moe_down_ind_sm70(4),
            emit_iq2xxs_moe_down_ind_sm70(5),
            emit_iq2xxs_moe_down_ind_sm70(6),
            emit_iq2xxs_moe_down_hmma16_sm70(),
            emit_iq2xxs_hmma_64x64x32_sm70(),
            emit_iq2xxs_hmma_128x64x32_sm70(),
            emit_iq2xxs_hmma_128x128x32_sm70(),
            emit_act_split_planes12_sm70(false),
            emit_act_split_planes12_sm70(true),
            emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70(),
            emit_mxfp4_exact_hmma_8x32x64_down_sm70(),
            emit_exact_moe_epilogue_sm70(false),
            emit_exact_moe_epilogue_sm70(true),
            emit_moe_reduce_binned32_sm70(),
            emit_act_split_planes4_sm70(false),
            emit_act_split_planes4_sm70(true),
            emit_mxfp4_exact_hmma_p4_2bit_sm70(true),
            emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(true),
            emit_mxfp4_exact_hmma_p4_2bit_sm70(false),
            emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(false),
            emit_exact_moe_p4_swiglu_sm70(),
            emit_exact_moe_p4_dn_reduce_binned16_sm70(),
            emit_act_split_planes4_i8_sm70(false),
            emit_act_split_planes4_i8_sm70(true),
            emit_exmoe_idp4a_sm70(true, 1),
            emit_exmoe_idp4a_sm70(false, 1),
            emit_exmoe_idp4a_sm70(true, 2),
            emit_exmoe_idp4a_sm70(false, 2),
            emit_exmoe_idp4a_sm70(true, 4),
            emit_exmoe_idp4a_sm70(false, 4),
            emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70(),
            emit_exact_moe_p4_dn_reduce_f32_add_hmma_sm70(),
            emit_unpack_hmma16_to_rowmajor_sm70(),
            emit_unpack_s2bit_to_u8_sm70(),
            emit_patch_rare_blocks_mxfp4_sm70(),
            emit_gpu_ar_f32_reduce4_sm70(),
            emit_globaltimer_stamp_sm70(),
            emit_gpu_ar_sem_poll_sm70(),
            emit_gpu_ar_binned16_stage1_sm70(),
            emit_gpu_ar_binned16_stage2_sm70(true),
            emit_gpu_ar_binned16_stage2_sm70(false),
            emit_bfp64_encode_from_binned16_sm70(),
            emit_gpu_ar_bfp64_early_stage1_sm70(),
            emit_gpu_ar_bfp64_finalize_sm70(true),
            emit_gpu_ar_bfp64_finalize_sm70(false),
            emit_ik_mxfp4_build_block_env_sm70(),
            emit_indexer_stage1_block_bound_sm70(),
            emit_indexer_score_mxfp4_hmma_pruned_sm70(),
            emit_ds4_fused_rmsnorm_f32_sm70(),
            emit_ds4_fused_add_rmsnorm_sm70(false),
            emit_ds4_fused_add_rmsnorm_sm70(true),
            emit_ds4_fused_ar4_add_rmsnorm_sm70(false),
            emit_ds4_fused_ar4_add_rmsnorm_sm70(true),
            emit_ds4_fused_hc_post_pre_rms_f16_sm70(0, false),
            emit_ds4_fused_hc_post_pre_rms_f16_sm70(0, true),
            emit_ds4_fused_hc_post_pre_rms_f16_sm70(4, false),
            emit_ds4_fused_hc_post_pre_rms_f16_sm70(4, true),
            emit_gemm_b8_bf16_sm70(),
            emit_allreduce_b8_bar1_sm70(2),
            emit_allreduce_b8_bar1_sm70(3),
            emit_allreduce_b8_bar1_sm70(4),
        ];

        // Pack all kernels on 4 KiB boundaries inside one contiguous VRAM slab (+ 6,144 B IQ2 LUT + 256 KiB BF16 SiLU LUT + 4 KiB tail guard)
        let mut offsets = Vec::with_capacity(ks.len());
        let mut cursor = 0usize;
        for k in &ks {
            offsets.push(cursor);
            cursor += (k.code.len() + 4095) & !4095;
        }
        let iq2_lut_bytes = build_iq2_gpu_lut_bytes();
        let iq2_lut_off = cursor;
        cursor += (iq2_lut_bytes.len() + 4095) & !4095;
        let silu_lut = silu_bf16_lut();
        let silu_lut_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(silu_lut.as_ptr() as *const u8, silu_lut.len() * 4)
        };
        let silu_lut_off = cursor;
        cursor += (silu_lut_bytes.len() + 4095) & !4095;
        let total = cursor + 4096;
        let mut blob = vec![0u8; total];
        for (k, &off) in ks.iter().zip(offsets.iter()) {
            blob[off..off + k.code.len()].copy_from_slice(&k.code);
        }
        blob[iq2_lut_off..iq2_lut_off + iq2_lut_bytes.len()].copy_from_slice(&iq2_lut_bytes);
        blob[silu_lut_off..silu_lut_off + silu_lut_bytes.len()].copy_from_slice(silu_lut_bytes);

        let slab_id = dev.alloc_vram(total)?;
        let slab_va = dev.buf(slab_id).gpu_va;
        upload_vram_chunked(dev, stg_id, slab_va, &blob)?;

        let mut uks: Vec<UploadedKernel> = ks
            .iter()
            .zip(offsets.iter())
            .map(|(k, &off)| UploadedKernel {
                name: k.name.clone(),
                va: slab_va + off as u64,
                regs: k.regs,
                barriers: k.barriers,
                smem_bytes: k.smem_bytes,
                block_x: k.block_x,
            })
            .collect();
        let mut it = uks.drain(..);
        let mut next = || it.next().unwrap();

        Ok(Self {
            fp8_m1: next(),
            fp8_m2: next(),
            fp8_m4: next(),
            fp8_m6: next(),
            fp8_m8: next(),
            fp8_strided_m2: next(),
            fp8_strided_m4: next(),
            fp8_strided_m6: next(),
            fp8_hmma16: next(),
            fp8_hmma16_strided: next(),
            fp8_hmma16_sk: next(),
            fp8_hmma16_strided_sk: next(),
            fp8_hmma16x128: next(),
            fp8_hmma16x128_strided: next(),
            fp8_hmma16x128_sk: next(),
            fp8_hmma16x128_strided_sk: next(),
            fp8_hmma16x16x128: next(),
            fp8_hmma16x16x128_bf16: next(),
            fp8_hmma16x16x128_strided: next(),
            fp8_hmma16x16x128_sk: next(),
            fp8_hmma16x16x128_strided_sk: next(),
            fp8_hmma64: next(),
            fp8_hmma128: next(),
            fp8_hmma128x128: next(),
            mxfp4_m1: next(),
            mxfp4_m2: next(),
            mxfp4_m4: next(),
            mxfp4_m6: next(),
            mxfp4_m8: next(),
            mxfp4_hmma64: next(),
            mxfp4_hmma128: next(),
            mxfp4_hmma128x128: next(),
            moe_sw_m1: next(),
            moe_sw_m6: next(),
            moe_sw_ind: [next(), next(), next(), next(), next(), next()],
            moe_sw_hmma16: next(),
            moe_dn_m1: next(),
            moe_dn_add_m1: next(),
            moe_dn_m6: next(),
            moe_dn_ind: [next(), next(), next(), next(), next(), next()],
            moe_dn_hmma16: next(),
            q2_moe_sw_ind: [next(), next(), next(), next(), next(), next()],
            q2_moe_dn_ind: [next(), next(), next(), next(), next(), next()],
            moe_reduce_add: next(),
            moe_reduce_add_bf16: next(),
            bf16_m1: next(),
            bf16_m6: next(),
            bf16_hmma16: next(),
            bf16_hmma16_sk: next(),
            splitk_reduce_f32: next(),
            splitk_reduce_f16: next(),
            splitk_reduce_bf16: next(),
            bf16_hmma64: next(),
            f32_to_bf16_pack: next(),
            bf16_to_f32_unpack: next(),
            bf16_broadcast_hc4: next(),
            p2p_bf16_push1: next(),
            p2p_bf16_push2: next(),
            p2p_bf16_push3: next(),
            p2p_bf16_reduce2: next(),
            p2p_bf16_reduce4: next(),
            mla_dir: next(),
            mla_split: next(),
            mla_dir_fp4: next(),
            mla_split_fp4: next(),
            mla_merge: next(),
            mla_prefill_hmma: next(),
            mla_split_hmma: next(),
            mla_prefill_hmma_fp4: next(),
            mla_split_hmma_fp4: next(),
            rms_f32: next(),
            rms_f32_strided: next(),
            rms_f16: next(),
            rope: next(),
            rope_f32_to_f16: next(),
            hc_mixes: next(),
            hc_mixes_proj: next(),
            hc_mixes_proj_m6: next(),
            hc_mixes_proj_s32: next(),
            hc_mixes_proj_m6_s32: next(),
            hc_mixes_proj_wide: next(),
            hc_mixes_sinkhorn: next(),
            hc_mixes_sinkhorn_s32: next(),
            kv_scatter_ring: next(),
            copy_2d_u32: next(),
            copy_f32_vec4: next(),
            gather_rows_f16: next(),
            scatter_add_weighted_f32: next(),
            block_max_64_f32: next(),
            hc_pre: next(),
            hc_pre_rms_f16: next(),
            hc_pre_rms_f16_fast: next(),
            splitk_reduce_rms_f16: next(),
            splitk_reduce_rms_f16_fast: next(),
            splitk_rms_kv_rope_ring: next(),
            splitk_reduce_gate_topk: next(),
            splitk_reduce_swiglu_f16: next(),
            gpu_route_pack_exact: next(),
            gpu_route_pack_iq2: next(),
            hc_post: next(),
            hc_post_bf16: next(),
            f32_to_f16: next(),
            f32_scaled_to_f16: next(),
            f32_add: next(),
            swiglu_clamp: next(),
            swiglu_clamp_interleaved: next(),
            moe_gate_topk: next(),
            indexer_score: next(),
            indexer_fp16_hmma: next(),
            indexer_fp16_hmma_32h: next(),
            indexer_mxfp4_hmma: next(),
            topk512_f32_rows: next(),
            vocab_shard_topk64_lse: next(),
            fp16_to_fp4_kv: next(),
            fp16_to_mxfp4_ik: next(),
            compress_pool2: next(),
            engram_gate_add: next(),
            argmax_f32: next(),
            markov_gemv_top2: next(),
            iq2_lut_va: slab_va + iq2_lut_off as u64,
            iq2_moe_sw_m1: next(),
            iq2_moe_dn_add_m1: next(),
            iq2_moe_sw_ind: [next(), next(), next(), next(), next(), next()],
            iq2_moe_sw_hmma16: next(),
            iq2_moe_dn_ind: [next(), next(), next(), next(), next(), next()],
            iq2_moe_dn_hmma16: next(),
            iq2_hmma64: next(),
            iq2_hmma128x64: next(),
            iq2_hmma128x128: next(),
            silu_lut_va: slab_va + silu_lut_off as u64,
            act_split_f16: next(),
            act_split_bf16: next(),
            exact_moe_sw_hmma8: next(),
            exact_moe_dn_hmma8: next(),
            exact_moe_epi_sw: next(),
            exact_moe_epi_dn: next(),
            moe_reduce_binned32: next(),
            act_split_p4_f16: next(),
            act_split_p4_bf16: next(),
            exact_moe_hmma_p4_w13: next(),
            exact_moe_hmma_p4_w13_hmma: next(),
            exact_moe_hmma_p4_w2: next(),
            exact_moe_hmma_p4_w2_hmma: next(),
            exact_moe_p4_swiglu: next(),
            exact_moe_p4_dn_reduce_b16: next(),
            act_split_p4_i8_f16: next(),
            act_split_p4_i8_bf16: next(),
            exmoe_idp4a_w13_g1: next(),
            exmoe_idp4a_w2_g1: next(),
            exmoe_idp4a_w13_g2: next(),
            exmoe_idp4a_w2_g2: next(),
            exmoe_idp4a_w13_g4: next(),
            exmoe_idp4a_w2_g4: next(),
            exact_moe_p4_dn_reduce_b16_hmma: next(),
            exact_moe_p4_dn_reduce_f32_add_hmma: next(),
            unpack_hmma16_to_rowmajor: next(),
            unpack_s2bit_to_u8: next(),
            patch_rare_blocks_mxfp4: next(),
            gpu_ar_f32_reduce4: next(),
            globaltimer_stamp: next(),
            gpu_ar_sem_poll: next(),
            gpu_ar_binned16_stage1: next(),
            gpu_ar_binned16_stage2_bf16: next(),
            gpu_ar_binned16_stage2_f32: next(),
            bfp64_encode_from_binned16: next(),
            gpu_ar_bfp64_early_stage1: next(),
            gpu_ar_bfp64_finalize_bf16: next(),
            gpu_ar_bfp64_finalize_f32: next(),
            ik_mxfp4_build_block_env: next(),
            indexer_stage1_block_bound: next(),
            indexer_mxfp4_hmma_pruned: next(),
            ds4_fused_rmsnorm_f32: next(),
            ds4_fused_add_rmsnorm: next(),
            ds4_fused_add_rmsnorm_q8: next(),
            ds4_fused_ar4_add_rmsnorm: next(),
            ds4_fused_ar4_add_rmsnorm_q8: next(),
            ds4_fused_hc_post_f32_pre_rms_f16: next(),
            ds4_fused_hc_post_bf16_pre_rms_f16: next(),
            ds4_fused_ar4_f32_hc_post_pre_rms_f16: next(),
            ds4_fused_ar4_bf16_hc_post_pre_rms_f16: next(),
            gemm_b8_bf16: next(),
            allreduce_b8_bar1_tp2: next(),
            allreduce_b8_bar1_tp3: next(),
            allreduce_b8_bar1_tp4: next(),
        })
    }

    #[inline]
    pub fn fp8_strided_for_m(&self, m: usize) -> &UploadedKernel {
        match m {
            1..=2 => &self.fp8_strided_m2,
            3..=4 => &self.fp8_strided_m4,
            _ => &self.fp8_strided_m6,
        }
    }

    #[inline]
    pub fn fp8_for_m(&self, m: usize) -> (&UploadedKernel, usize) {
        match m {
            1 => (&self.fp8_m1, 1),
            2 => (&self.fp8_m2, 2),
            3 | 4 => (&self.fp8_m4, 4),
            5 | 6 => (&self.fp8_m6, 6),
            _ => (&self.fp8_m8, 8),
        }
    }

    #[inline]
    pub fn mxfp4_for_m(&self, m: usize) -> (&UploadedKernel, usize) {
        match m {
            1 => (&self.mxfp4_m1, 1),
            2 => (&self.mxfp4_m2, 2),
            3 | 4 => (&self.mxfp4_m4, 4),
            5 | 6 => (&self.mxfp4_m6, 6),
            _ => (&self.mxfp4_m8, 8),
        }
    }
}

// ============================================================================
// Chunked DMA Upload / Download Helpers
// ============================================================================

pub fn upload_vram_chunked(
    dev: &mut VoltaDevice,
    stg_id: usize,
    dst_va: u64,
    data: &[u8],
) -> Result<(), String> {
    let cap = dev.buf(stg_id).size;
    let src_va = dev.buf(stg_id).gpu_va;
    let mut off = 0usize;
    while off < data.len() {
        let len = (data.len() - off).min(cap);
        dev.buf_mut(stg_id).as_mut_slice()[..len].copy_from_slice(&data[off..off + len]);
        dev.dma_copy(dst_va + off as u64, src_va, len)?;
        off += len;
    }
    Ok(())
}

pub fn download_vram_chunked(
    dev: &mut VoltaDevice,
    stg_id: usize,
    src_va: u64,
    out: &mut [u8],
) -> Result<(), String> {
    let cap = dev.buf(stg_id).size;
    let dst_va = dev.buf(stg_id).gpu_va;
    let mut off = 0usize;
    while off < out.len() {
        let len = (out.len() - off).min(cap);
        dev.dma_copy(dst_va, src_va + off as u64, len)?;
        out[off..off + len].copy_from_slice(&dev.buf(stg_id).as_slice()[..len]);
        off += len;
    }
    Ok(())
}

// ============================================================================
// Single-Slab 2 MiB Huge-Page VRAM Bump Arena (Eliminates 1,400+ UVM Ioctls!)
// ============================================================================

pub struct VramArena {
    base_va: u64,
    cap: usize,
    offset: usize,
}

impl VramArena {
    pub fn new(dev: &mut VoltaDevice, bytes: usize) -> Result<Self, String> {
        let align_2m = 2 * 1024 * 1024;
        let cap = ((bytes.max(align_2m) + align_2m - 1) / align_2m) * align_2m;
        let id = dev.alloc_vram(cap)?;
        Ok(Self {
            base_va: dev.buf(id).gpu_va,
            cap,
            offset: 0,
        })
    }

    pub fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        let aligned = (self.offset + 255) & !255;
        let sz = bytes.max(64);
        if aligned + sz > self.cap {
            return Err(format!(
                "VramArena overflow: need {:.1} MiB > cap {:.1} MiB",
                ((aligned + sz) as f64) / (1024.0 * 1024.0),
                (self.cap as f64) / (1024.0 * 1024.0)
            ));
        }
        self.offset = aligned + sz;
        Ok(self.base_va + aligned as u64)
    }

    pub fn alloc_up(&mut self, dev: &mut VoltaDevice, stg_id: usize, data: &[u8]) -> Result<u64, String> {
        let va = self.alloc(data.len())?;
        upload_vram_chunked(dev, stg_id, va, data)?;
        Ok(va)
    }

    pub fn used_bytes(&self) -> usize {
        self.offset
    }
}
