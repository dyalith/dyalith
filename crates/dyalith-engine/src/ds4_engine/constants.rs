// ============================================================================
// Constants & Small Serialization Helpers
// ============================================================================

pub(super) const HIDDEN_DIM: usize = 5120;
pub(super) const MOE_INTER: usize = 2304;
pub(super) const Q_LORA_RANK: usize = 1280;
pub(super) const O_LORA_RANK: usize = 1024;
pub(super) const O_GROUPS: usize = 8;
pub(super) const N_HEADS: usize = 64;
pub(super) const N_INDEX_HEADS: usize = 32;
pub(super) const N_ROUTED_EXPERTS: usize = 384;
pub(super) const TOP_K: usize = 6;
pub(super) const DSPARK_EXPERTS: usize = 128;
pub(super) const DSPARK_TOP_K: usize = 3;
pub(super) const DSPARK_BLOCK: usize = 5;
pub(super) const DSPARK_MARKOV_RANK: usize = 256;
pub(super) const HC_MULT: usize = 4;
pub(super) const VOCAB_SIZE: usize = 129280;
pub(super) const DECODE_MAX_M: usize = 128;
/// Max decode/batch size using PR #23 Exact Associative MXFP4 MoE (`M=1..=32`, covers DSpark & B=2..4 continuous batching!).
pub(super) const EXACT_MOE_MAX_M: usize = 32;
pub(super) const MAX_BATCH_M: usize = 512;
pub(super) const PF_MAX_C: usize = 16_384;
/// PR #32 Pillar 2: Multi-chunk layer-by-layer prefill unit (`8,192` tokens/chunk, up to `8 × 8,192 = 65,536`!).
pub const PF_MULTI_CHUNK_UNIT: usize = 8_192;
pub const PF_MULTI_MAX_C: usize = 65_536;
pub(super) const PF_MOE_MAX_BATCH: usize = 1024;
pub(super) const PF_ROUTER_RW_DELTA: usize = 32_768;

/// Direct GPU-written router + `norm_f16` output offsets inside coherent `ar_out` (`24 MiB` buffer):
/// - Slots `0` (`0 MiB`) & `1` (`11 MiB`): 2-buffer ping-pong BF16 AllReduce (`m = 1024` = `10.49 MiB`!)
/// - Tail `22 MiB..24 MiB`: router EIDs/RW (`0..8 KiB`) + `norm_f16` (`M <= 32` = `320 KiB`)!
pub(super) const AR_PING_STRIDE: usize = 11 * 1024 * 1024;
pub(super) const ROUTER_SYSMEM_OFF: usize = 22 * 1024 * 1024;
pub(super) const ROUTER_RW_DELTA: usize = 4096;
/// PR #26 Pillar 3B mid-stream hardware `SemRelease` slot in coherent `ar_out` (64B-aligned, strictly disjoint from RW & NORM!).
pub(super) const GATE_SEM_SYSMEM_OFF: usize = ROUTER_SYSMEM_OFF + 7680;
pub(super) const NORM_SYSMEM_OFF: usize = ROUTER_SYSMEM_OFF + 8192;
/// PR #24 zero-retrain 2-layer lookahead gate prediction slots inside `ar_out` (strictly disjoint from `NORM_SYSMEM_OFF`!).
pub(super) const PRED_L1_SYSMEM_OFF: usize = ROUTER_SYSMEM_OFF + 512 * 1024;
pub(super) const PRED_L2_SYSMEM_OFF: usize = ROUTER_SYSMEM_OFF + 520 * 1024;
/// Non-overlapping coherent `ar_in` sysmem control slots (`22.0 MiB..23.2 MiB`) for ZERO-sync-DMA decode (`M <= 32`)!
/// (`ROUTER_SYSMEM_OFF..+128 KiB` in `ar_in` holds grouped MoE `pack_buf`.)
pub(super) const CTRL_EMBED_OFF: usize = ROUTER_SYSMEM_OFF + 128 * 1024;    // 384 KiB (up to M=32 BF16 embeds = 320 KiB)
pub(super) const CTRL_PRE_OFF: usize = ROUTER_SYSMEM_OFF + 512 * 1024;      // 16 KiB  (pre_init)
pub(super) const CTRL_POS_OFF: usize = ROUTER_SYSMEM_OFF + 528 * 1024;      // 16 KiB  (pos_ids)
pub(super) const CTRL_COMP_POS_OFF: usize = ROUTER_SYSMEM_OFF + 544 * 1024; // 16 KiB  (comp_pos_id)
pub(super) const CTRL_MKV_OFF: usize = ROUTER_SYSMEM_OFF + 560 * 1024;      // 16 KiB  (markov_emb_f16)
pub(super) const CTRL_TOPK_OFF: usize = ROUTER_SYSMEM_OFF + 576 * 1024;     // 512 KiB (topk_idxs up to M=32 * 640 * 4 = 80 KiB)
pub(super) const CTRL_SLOT_TBL_OFF: usize = ROUTER_SYSMEM_OFF + 1088 * 1024; // 64 KiB (PR #26 Pillar 3B `T[epoch & 1]` 40x384 u32!)
/// PR #29 Pillar 2 non-overlapping coherent `ar_in` slots (`23.125..23.69 MiB < 24 MiB`) eliminating
/// blocking `upload_vram_chunked` DMAs for `>262K` dynamic RoPE and `tq_index_and_gather` `q_all+w_all`!
pub(super) const CTRL_ROPE_WIN_OFF: usize = ROUTER_SYSMEM_OFF + 1152 * 1024; // 32 KiB (dynamic win RoPE for decode M<=32)
pub(super) const CTRL_ROPE_CMP_OFF: usize = ROUTER_SYSMEM_OFF + 1184 * 1024; // 32 KiB (dynamic cmp RoPE for decode M<=32)
pub(super) const CTRL_IDX_QW_OFF: usize = ROUTER_SYSMEM_OFF + 1216 * 1024;   // 512 KiB (coalesced q_all + w_all for decode M<=32)

/// PR #29 Pillar 1: minimum KV slot token count protected against eviction by short (`< 16K`) requests.
pub const GIANT_SLOT_PROTECTION_TOKENS: usize = 16_384;

/// Check whether `tp` supports exact (even or uneven block-aligned) DS4 Tensor Parallel sharding.
///
/// For `TP = 3`, this shards `O_GROUPS = 8 -> [3, 3, 2]` (hence `N_HEADS = 64 -> [24, 24, 16]`,
/// keeping every 8-head `wo_a` slice intact with zero extra cross-GPU communication!),
/// `N_INDEX_HEADS = 32 -> [11, 11, 10]`, `MOE_INTER = 2304 -> [768, 768, 768]`,
/// `5 * HIDDEN_DIM = 25600 -> [8576, 8512, 8512]`, `VOCAB_SIZE = 129280 -> [43136, 43072, 43072]`,
/// and `DSPARK_EXPERTS = 128 -> [43, 43, 42]`.
#[allow(dead_code)]
#[inline]
pub(super) fn ds4_supports_tp(tp: usize) -> bool {
    tp >= 1
        && tp <= O_GROUPS
        && tp <= N_INDEX_HEADS
        && MOE_INTER % 64 == 0
        && MOE_INTER / 64 >= tp
        && (5 * HIDDEN_DIM) % 64 == 0
        && (5 * HIDDEN_DIM) / 64 >= tp
        && VOCAB_SIZE % 64 == 0
        && VOCAB_SIZE / 64 >= tp
        && DSPARK_EXPERTS >= tp
}

/// Whole-group `wo_a` shard `(g_start, g_loc)` partitioning `O_GROUPS = 8`.
#[inline]
pub(super) fn ds4_group_shard(rank: usize, tp: usize) -> (usize, usize) {
    dyalith_core::sharding::split_blocks_uneven(O_GROUPS, 1, rank, tp)
}

/// Whole-`wo_a`-group attention head shard `(h_start, h_loc)` partitioning `N_HEADS = 64`
/// (`8` heads per `wo_a` group -> `TP=3` yields `[24, 24, 16]`, `TP=4` yields `[16, 16, 16, 16]`).
#[inline]
pub(super) fn ds4_head_shard(rank: usize, tp: usize) -> (usize, usize) {
    let heads_per_group = N_HEADS / O_GROUPS;
    let (g_start, g_loc) = ds4_group_shard(rank, tp);
    (g_start * heads_per_group, g_loc * heads_per_group)
}

/// Indexer head shard `(ih_start, ih_loc)` partitioning `N_INDEX_HEADS = 32`
/// (`TP=3` yields `[11, 11, 10]`, `TP=4` yields `[8, 8, 8, 8]`).
#[inline]
pub(super) fn ds4_index_head_shard(rank: usize, tp: usize) -> (usize, usize) {
    dyalith_core::sharding::split_blocks_uneven(N_INDEX_HEADS, 1, rank, tp)
}

/// Maximum indexer head count across ranks (`11` for `TP=3`, `8` for `TP=4`).
#[inline]
pub(super) fn ds4_index_head_max(tp: usize) -> usize {
    dyalith_core::sharding::split_blocks_max(N_INDEX_HEADS, 1, tp)
}

/// Shared-expert FFN shard `(sh_start, sh_loc)` partitioning `MOE_INTER = 2304` (64-aligned;
/// exact `[768, 768, 768]` for `TP=3`, `[576, 576, 576, 576]` for `TP=4`).
#[inline]
pub(super) fn ds4_sh_inter_shard(rank: usize, tp: usize) -> (usize, usize) {
    dyalith_core::sharding::split_blocks_uneven(MOE_INTER, 64, rank, tp)
}

/// Engram `wkv` row shard `(eng_start, eng_loc)` partitioning `5 * HIDDEN_DIM = 25600` (64-aligned;
/// `[8576, 8512, 8512]` for `TP=3`, `[6400, 6400, 6400, 6400]` for `TP=4`).
#[inline]
pub(super) fn ds4_engram_shard(rank: usize, tp: usize) -> (usize, usize) {
    dyalith_core::sharding::split_blocks_uneven(5 * HIDDEN_DIM, 64, rank, tp)
}

/// Maximum Engram `wkv` row count across ranks (`8576` for `TP=3`, `6400` for `TP=4`).
#[inline]
pub(super) fn ds4_engram_max(tp: usize) -> usize {
    dyalith_core::sharding::split_blocks_max(5 * HIDDEN_DIM, 64, tp)
}

/// LM-head / Markov-head vocab shard `(v_start, v_loc)` partitioning `VOCAB_SIZE = 129280`
/// (64-aligned; `[43136, 43072, 43072]` for `TP=3`, `[32320, 32320, 32320, 32320]` for `TP=4`).
#[inline]
pub(super) fn ds4_vocab_shard(rank: usize, tp: usize) -> (usize, usize) {
    dyalith_core::sharding::split_blocks_uneven(VOCAB_SIZE, 64, rank, tp)
}

/// Maximum vocab shard length across ranks (`43136` for `TP=3`, `32320` for `TP=4`).
#[inline]
pub(super) fn ds4_vocab_max(tp: usize) -> usize {
    dyalith_core::sharding::split_blocks_max(VOCAB_SIZE, 64, tp)
}

/// DSpark MTP routed expert shard `(e_start, e_loc)` partitioning `DSPARK_EXPERTS = 128`
/// (`[43, 43, 42]` for `TP=3`, `[32, 32, 32, 32]` for `TP=4`).
#[inline]
pub(super) fn ds4_dspark_expert_shard(rank: usize, tp: usize) -> (usize, usize) {
    dyalith_core::sharding::split_blocks_uneven(DSPARK_EXPERTS, 1, rank, tp)
}
