//! Multi-Volta (`TP = 1..4`) Bare-Metal Runtime, Lock-Free Direct-Sysmem One-Shot AllReduce,
//! Global Dynamic LRU Expert Cache (`2 MiB` Huge-Page VRAM Pool), and Pre-Uploaded `sm_70` Kernel Bank.
//!
//! ZERO CUDA libraries (`libcuda.so`, `libcublas.so`, `libnccl.so`), ZERO external crates (`std` only).
//! Designed for `4× Volta` (`2× V100S-PCIE-32GB` + `2× PG500-216 32GB`, NUMA 2+2) AND `1× V100S` testing.

#![allow(dead_code)]

mod numa_store;
mod kernel_bank;
mod lru_cache;
mod vram_pool;
mod allreduce;
mod affinity;
mod cold_coop;

#[cfg(test)]
#[path = "tests_core.rs"]
mod tests;
#[cfg(test)]
#[path = "tests_coop.rs"]
mod pr30_multi_volta_tests;

// ============================================================================
pub use dyalith_spec::expert_layout::{
    Expert2BitLayout, EXP_IQ2_STRIDE, EXP_IQ2_TOTAL_BYTES, EXP_IQ2_W_BYTES,
    EXP_PACKED_STRIDE, EXP_S1_BYTES, EXP_S2_BYTES, EXP_TOTAL_BYTES, EXP_W1_BYTES,
    EXP_W2_BYTES, STREAM_POOL_SLOTS,
};

pub use self::numa_store::{
    NumaExpertStore, Expert2BitLayoutPackExt, expand_2bit_mat_to_raw_mxfp4,
    expand_2bit_mat_rows_to_raw_mxfp4, NumaExpertStore2Bit,
};
pub use self::kernel_bank::{
    UploadedKernel, Ds4KernelBank, upload_vram_chunked, download_vram_chunked, VramArena,
};
pub use self::lru_cache::{ExpertKey, LruExpertTable};
pub use self::vram_pool::{
    VramExpertPool, STAGING_RING_SLOTS, StagingSlotState, StagingSlot, PreemptibleStagingRing,
    VramExpertPool2Bit,
};
pub use self::allreduce::{
    SpinBarrier, P2pArMode, resolve_p2p_ar_mode, P2pMesh, GPU_AR_ATTN_SLOTS,
    GPU_AR_ATTN_SLOT_BYTES, GPU_AR_MOE_SLOTS, GPU_AR_MOE_B16_SLOT_BYTES,
    GPU_AR_MOE_BFP_WORDS_OFF, GPU_AR_MOE_BFP_EXPS_OFF, GPU_AR_MOE_BFP_SLOT_BYTES,
    GPU_AR_MOE_FB_SLOT_BYTES, GPU_AR_MOE_OUT_SLOT_BYTES, GPU_AR_SIG_ATTN_OFF,
    GPU_AR_SIG_MOE_GPU_OFF, GPU_AR_SIG_MOE_CPU_OFF, GPU_AR_SIG_MOE_CPU_MASK_OFF,
    GPU_AR_SIG_MOE_STAGE1_OFF, GPU_AR_SIG_MOE_BCAST_OFF, sem_geq_circ, GpuArTransport,
    resolve_gpu_ar_transport, GpuResidentArMesh, MoeArTiming, AllReduceHub,
};
pub use self::affinity::{
    pin_thread_for_gpu, pin_thread_for_gpu_promo, pin_thread_for_io, promo_pin_cpu_for_gpu,
};
pub use self::cold_coop::{
    DEFAULT_PROMO_CHUNK_KIB, plan_paced_dma_chunks, COLD_COOP_PARTS, COLD_COOP_BLOCK_COLS,
    COLD_COOP_SIZES, COLD_COOP_KINDS, cold_coop_kind_of, cold_coop_blocks_of_all,
    cold_coop_blocks_of, ColdCoopZ8CostModel, ColdCoopPlan, ColdCoopTable, ColdCoopMode,
    COLD_COOP_AUTO_DEFAULT_MIN_COLD, COLD_COOP_AUTO_DEFAULT_MIN_M, ColdCoopController,
};
