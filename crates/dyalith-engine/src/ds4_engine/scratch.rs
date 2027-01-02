use std::sync::Arc;
use dyalith_runtime::multi_volta::{
    EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES, VramArena, upload_vram_chunked,
};
use dyalith_config::maya_config::ROPE_COS_SIN_GPU_CAP;
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_kv::kv_store::{
    HEAD_DIM, INDEX_HEAD_DIM, INDEX_TOPK, KV_SOURCE_RATIOS, NUM_BACKBONE_LAYERS, TurboQuant4mArchive,
    WINDOW_SIZE, precompute_yarn_rope_cos_sin,
};
use dyalith_tokenizer::ds4_tokenizer::{ENGRAM_HASH_COLS, ENGRAM_HEAD_DIM};

use super::constants::{
    ds4_group_shard, ds4_head_shard, ds4_index_head_shard, ds4_sh_inter_shard, ds4_vocab_shard,
    DECODE_MAX_M, DSPARK_MARKOV_RANK, EXACT_MOE_MAX_M, HC_MULT, HIDDEN_DIM, MAX_BATCH_M, MOE_INTER,
    N_INDEX_HEADS, N_ROUTED_EXPERTS, O_LORA_RANK, PF_MOE_MAX_BATCH, Q_LORA_RANK, TOP_K,
};
use super::weight_loader::{alloc_up, f32_bytes};

// ============================================================================
// Per-GPU Scratch Workspace (`M <= 8`, Zero Allocation During Inference!)
// ============================================================================

pub(super) struct ScratchGpu {
    pub(super) hc_x: u64,          // [M, 4, 5120] F32
    pub(super) hc_x2: u64,         // [M, 4, 5120] F32
    pub(super) pre_in: u64,        // [M, 4] F32
    pub(super) pre_mean: u64,      // [M, 4] F32 constant [0.25, 0.25, 0.25, 0.25] for DSpark target hidden!
    pub(super) attn_pre: u64,      // [M, 4] F32
    pub(super) attn_post: u64,     // [M, 4] F32
    pub(super) attn_comb: u64,     // [M, 16] F32
    pub(super) ffn_pre: u64,       // [M, 4] F32
    pub(super) ffn_post: u64,      // [M, 4] F32
    pub(super) ffn_comb: u64,      // [M, 16] F32
    pub(super) hc_part: u64,       // [M, 25, 16] F32 (96-CTA parallel hc_mixes partials!)
    pub(super) sub_f32: u64,       // [M, 5120] F32
    pub(super) norm_f16: u64,      // [M, 5120] F16
    pub(super) qr_f32: u64,        // [M, 1280] F32
    pub(super) qr_f16: u64,        // [M, 1280] F16
    pub(super) q_f32: u64,         // [M, H_loc, 512] F32
    pub(super) q_f16: u64,         // [M, H_loc, 512] F16
    pub(super) kv_f32: u64,        // [M, 512] F32
    pub(super) kv_f16: u64,        // [M, 512] F16 (also used as DSpark draft_kv Bank 1!)
    pub(super) o_f16: u64,         // [M, H_loc, 512] F16
    pub(super) o_part: u64,        // [20, M, H_loc, 512] F32 (Split-KV FlashDecoding)
    pub(super) ml_part: u64,       // [20, M, H_loc, 2] F32
    pub(super) olora_f32: u64,     // [M, G_loc * 1024] F32
    pub(super) olora_f16: u64,     // [M, G_loc * 1024] F16
    pub(super) pos_ids: u64,       // [M] u32 (L2-cached VRAM, uploaded ONCE per forward!)
    pub(super) comp_pos_id: u64,   // [1] u32 (L2-cached VRAM for compressor / DSpark main_x)
    pub(super) topk_idxs: u64,     // [M, 640] i32 (L2-cached VRAM, uploaded only on source layers!)
    pub(super) logits_gate: u64,   // [M, 384] F32
    pub(super) eids_out: u64,      // [M, 6] u32
    pub(super) rw_out: u64,        // [M, 6] F32
    pub(super) slot_eids_rw: u64,  // 128 KiB contiguous VRAM: M=1 slot_eids/rw OR M>1 grouped MoE descriptors + k_loc
    /// PR #26 Pillar 3B double-buffered VRAM slot table `T[epoch & 1]` (`40 × 384 × 4 B = 60 KiB × 2`).
    pub(super) gpu_slot_tbl: [u64; 2],
    pub(super) moe_h: u64,         // [36, 2304] F16 (or [6, M, 2304] F16)
    pub(super) moe_y_tmp: u64,     // [MAX_BATCH_M * TOP_K, 5120] F32 (L2-hot grouped indirect MoE down partials!)
    pub(super) sh_g: u64,          // [M, 2304/tp] F32
    pub(super) sh_u: u64,          // [M, 2304/tp] F32
    pub(super) sh_h: u64,          // [M, 2304/tp] F16
    pub(super) comp_kv: u64,       // [M, 512] F32
    pub(super) comp_sc: u64,       // [M, 512] F32
    pub(super) comp_hist_kv: [u64; 3], // [M, 512] F32 saved per ratio-2 source for exact DSpark odd-pos rollback!
    pub(super) comp_hist_sc: [u64; 3], // [M, 512] F32
    pub(super) comp_pool: u64,     // [512] F32
    comp_lat_f16: u64,  // [512] F16
    pub(super) idx_q_f32: u64,     // [M, 32/tp, 128] F32
    pub(super) idx_q_f16: u64,     // [M, 32/tp, 128] F16
    pub(super) idx_k_f32: u64,     // [128] F32
    pub(super) idx_w_f32: u64,     // [M, 32/tp] F32
    pub(super) eng_in_f16: u64,    // [M, 6144] F16
    pub(super) main_hid_f32: u64,  // [M, 3, 5120] F32 (DSpark target layers 37, 38, 39!)
    pub(super) main_hid_f16: u64,  // [M, 15360] F16
    pub(super) main_x_f32: u64,    // [M, 5120] F32
    pub(super) main_x_f16: u64,    // [M, 5120] F16
    pub(super) markov_emb_f16: u64,// [256] F16
    pub(super) head_logits: u64,   // [MAX_BATCH_M, VOCAB_SIZE/tp] F32
    pub(super) splitk_part: u64,   // 8 MiB L2-hot deterministic Split-K FP32 workspace (4 × 2 MiB slots `[sk, M, N]`)
    pub(super) cos_sin_win: u64,   // [rope_cap, 32, 2] F32 (theta=10000, no YaRN)
    pub(super) cos_sin_cmp: u64,   // [rope_cap, 32, 2] F32 (theta=160000, dynamic YaRN factor)
    pub(super) rope_dyn_win: u64,  // [MAX_BATCH_M, 32, 2] F32 (on-the-fly window for pos >= rope_cap, >1M ctx!)
    pub(super) rope_dyn_cmp: u64,  // [MAX_BATCH_M, 32, 2] F32
    pub(super) rope_cap: usize,
    pub(super) yarn_factor: f64,
    // PR #23 Exact Associative MXFP4 MoE scratch buffers (`~18.6 MiB` when `exact_moe`, `0 B` on Q2 Maya-S!)
    pub(super) exact_x_planes: u64, // [EXACT_MOE_MAX_M, 2, 5120] FP16
    pub(super) exact_h_planes: u64, // [EXACT_MOE_MAX_M * TOP_K, 2, 2304] FP16
    pub(super) exact_qexp_x: u64,   // [EXACT_MOE_MAX_M] i32
    pub(super) exact_spcnt_x: u64,  // [EXACT_MOE_MAX_M] u32
    pub(super) exact_sp_x: u64,     // [EXACT_MOE_MAX_M, 5120] SparseActElem (8 B)
    pub(super) exact_qexp_h: u64,   // [EXACT_MOE_MAX_M * TOP_K] i32
    pub(super) exact_spcnt_h: u64,  // [EXACT_MOE_MAX_M * TOP_K] u32
    pub(super) exact_sp_h: u64,     // [EXACT_MOE_MAX_M * TOP_K, 2304] SparseActElem (8 B)
    pub(super) exact_i64_a: u64,    // [EXACT_MOE_MAX_M * TOP_K, 5120] i64 (`G_i64` for SwiGLU, `D_i64` for Down!)
    pub(super) exact_i64_b: u64,    // [EXACT_MOE_MAX_M * TOP_K, 2304] i64 (`U_i64` for SwiGLU)
}

impl ScratchGpu {
    pub(super) fn allocate(
        arena: &mut VramArena,
        dev: &mut VoltaDevice,
        stg_id: usize,
        rank: usize,
        tp: usize,
        max_seq: usize,
        yarn_factor: f64,
        alloc_exact_moe: bool,
    ) -> Result<Self, String> {
        let (_, h_loc) = ds4_head_shard(rank, tp);
        let (_, g_loc) = ds4_group_shard(rank, tp);
        let (_, sh_loc) = ds4_sh_inter_shard(rank, tp);
        let (_, ih_loc) = ds4_index_head_shard(rank, tp);
        let (_, v_loc) = ds4_vocab_shard(rank, tp);
        let pre_mean_host: Vec<f32> = vec![0.25f32; DECODE_MAX_M * HC_MULT];
        let pre_mean = alloc_up(arena, dev, stg_id, f32_bytes(&pre_mean_host))?;

        let rope_cap = max_seq.min(ROPE_COS_SIN_GPU_CAP).max(512);
        let cs_win = precompute_yarn_rope_cos_sin(rope_cap, 64, 0, 10000.0, 1.0, 32.0, 1.0);
        let cs_cmp = precompute_yarn_rope_cos_sin(rope_cap, 64, 65536, 160000.0, yarn_factor, 32.0, 1.0);
        let cos_sin_win = alloc_up(arena, dev, stg_id, f32_bytes(&cs_win))?;
        let cos_sin_cmp = alloc_up(arena, dev, stg_id, f32_bytes(&cs_cmp))?;

        let mut alloc = |bytes: usize| -> Result<u64, String> { arena.alloc(bytes) };

        let sc = Self {
            hc_x: alloc(DECODE_MAX_M * HC_MULT * HIDDEN_DIM * 4)?,
            hc_x2: alloc(DECODE_MAX_M * HC_MULT * HIDDEN_DIM * 4)?,
            pre_in: alloc(DECODE_MAX_M * HC_MULT * 4)?,
            pre_mean,
            attn_pre: alloc(MAX_BATCH_M * HC_MULT * 4)?,
            attn_post: alloc(MAX_BATCH_M * HC_MULT * 4)?,
            attn_comb: alloc(MAX_BATCH_M * 16 * 4)?,
            ffn_pre: alloc(DECODE_MAX_M * HC_MULT * 4)?,
            ffn_post: alloc(DECODE_MAX_M * HC_MULT * 4)?,
            ffn_comb: alloc(DECODE_MAX_M * 16 * 4)?,
            hc_part: alloc(MAX_BATCH_M * 25 * 32 * 4)?,
            sub_f32: alloc(MAX_BATCH_M * HIDDEN_DIM * 4)?,
            norm_f16: alloc((MAX_BATCH_M + 6) * HIDDEN_DIM * 2)?,
            qr_f32: alloc(MAX_BATCH_M * (Q_LORA_RANK + HEAD_DIM) * 4)?,
            qr_f16: alloc(MAX_BATCH_M * Q_LORA_RANK * 2)?,
            q_f32: alloc(MAX_BATCH_M * h_loc * HEAD_DIM * 4)?,
            q_f16: alloc(MAX_BATCH_M * h_loc * HEAD_DIM * 2)?,
            kv_f32: alloc(MAX_BATCH_M * HEAD_DIM * 4)?,
            kv_f16: alloc(MAX_BATCH_M * HEAD_DIM * 2)?,
            o_f16: alloc(MAX_BATCH_M * h_loc * HEAD_DIM * 2)?,
            o_part: alloc(512 * h_loc * HEAD_DIM * 4)?,
            ml_part: alloc(512 * h_loc * 8)?,
            olora_f32: alloc(MAX_BATCH_M * g_loc * O_LORA_RANK * 4)?,
            olora_f16: alloc(MAX_BATCH_M * g_loc * O_LORA_RANK * 2)?,
            pos_ids: alloc(MAX_BATCH_M * 4)?,
            comp_pos_id: alloc(MAX_BATCH_M * 4)?,
            topk_idxs: alloc(MAX_BATCH_M * (WINDOW_SIZE + INDEX_TOPK + 16) * 4)?,
            logits_gate: alloc((DECODE_MAX_M + 6) * N_ROUTED_EXPERTS * 4)?,
            eids_out: alloc(DECODE_MAX_M * TOP_K * 4)?,
            rw_out: alloc(DECODE_MAX_M * TOP_K * 4)?,
            slot_eids_rw: alloc(131_072)?,
            gpu_slot_tbl: [
                alloc(NUM_BACKBONE_LAYERS * N_ROUTED_EXPERTS * 4)?,
                alloc(NUM_BACKBONE_LAYERS * N_ROUTED_EXPERTS * 4)?,
            ],
            moe_h: alloc(DECODE_MAX_M * TOP_K * MOE_INTER * 2)?,
            moe_y_tmp: alloc(DECODE_MAX_M * TOP_K * HIDDEN_DIM * 4)?,
            sh_g: alloc(DECODE_MAX_M * (2 * sh_loc) * 4)?,
            sh_u: alloc(DECODE_MAX_M * sh_loc * 4)?,
            sh_h: alloc(DECODE_MAX_M * sh_loc * 2)?,
            comp_kv: alloc((MAX_BATCH_M + 6) * HEAD_DIM * 4)?,
            comp_sc: alloc((MAX_BATCH_M + 6) * HEAD_DIM * 4)?,
            comp_hist_kv: [
                alloc(DECODE_MAX_M * HEAD_DIM * 4)?,
                alloc(DECODE_MAX_M * HEAD_DIM * 4)?,
                alloc(DECODE_MAX_M * HEAD_DIM * 4)?,
            ],
            comp_hist_sc: [
                alloc(DECODE_MAX_M * HEAD_DIM * 4)?,
                alloc(DECODE_MAX_M * HEAD_DIM * 4)?,
                alloc(DECODE_MAX_M * HEAD_DIM * 4)?,
            ],
            comp_pool: alloc((MAX_BATCH_M + 6) * HEAD_DIM * 4)?,
            comp_lat_f16: alloc(HEAD_DIM * 2)?,
            idx_q_f32: alloc(MAX_BATCH_M * ih_loc * INDEX_HEAD_DIM * 4)?,
            idx_q_f16: alloc(MAX_BATCH_M * ih_loc * INDEX_HEAD_DIM * 2)?,
            idx_k_f32: alloc((MAX_BATCH_M + 6) * INDEX_HEAD_DIM * 4)?,
            idx_w_f32: alloc((MAX_BATCH_M + 6) * ih_loc * 4)?,
            eng_in_f16: alloc(384 * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM * 2)?,
            main_hid_f32: alloc(DECODE_MAX_M * 3 * HIDDEN_DIM * 4)?,
            main_hid_f16: alloc(DECODE_MAX_M * 3 * HIDDEN_DIM * 2)?,
            main_x_f32: alloc(DECODE_MAX_M * HIDDEN_DIM * 4)?,
            main_x_f16: alloc(DECODE_MAX_M * HIDDEN_DIM * 2)?,
            // PR #45 Pillar 1 (`PCTree`): 8 rows (`4 KiB`) for single-pass level-batched Markov-head evaluation!
            markov_emb_f16: alloc(8 * DSPARK_MARKOV_RANK * 2)?,
            head_logits: alloc(64 * v_loc * 4)?,
            splitk_part: alloc(8 * 1024 * 1024)?,
            cos_sin_win,
            cos_sin_cmp,
            rope_dyn_win: alloc((MAX_BATCH_M + 2) * 64 * 4)?,
            rope_dyn_cmp: alloc((MAX_BATCH_M + 2) * 64 * 4)?,
            rope_cap,
            yarn_factor,
            exact_x_planes: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * 4 * HIDDEN_DIM * 2)? } else { 0 },
            exact_h_planes: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * TOP_K * 4 * MOE_INTER * 2)? } else { 0 },
            exact_qexp_x: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * 4)? } else { 0 },
            exact_spcnt_x: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * 4)? } else { 0 },
            exact_sp_x: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * HIDDEN_DIM * 4)? } else { 0 },
            exact_qexp_h: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * TOP_K * 4)? } else { 0 },
            exact_spcnt_h: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * TOP_K * 4)? } else { 0 },
            exact_sp_h: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * TOP_K * MOE_INTER * 8)? } else { 0 },
            exact_i64_a: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * TOP_K * HIDDEN_DIM * 16)? } else { 0 },
            exact_i64_b: if alloc_exact_moe { alloc(EXACT_MOE_MAX_M * TOP_K * MOE_INTER * 16)? } else { 0 },
        };
        // Zero FP16/F32 activation buffers ONCE at init so padded rows NEVER read NaN!
        let zeros = vec![0u8; (DECODE_MAX_M * HC_MULT * HIDDEN_DIM * 4).max((MAX_BATCH_M + 6) * HIDDEN_DIM * 2)];
        for (va, sz) in [
            (sc.hc_x, DECODE_MAX_M * HC_MULT * HIDDEN_DIM * 4),
            (sc.hc_x2, DECODE_MAX_M * HC_MULT * HIDDEN_DIM * 4),
            (sc.norm_f16, (MAX_BATCH_M + 6) * HIDDEN_DIM * 2),
            (sc.qr_f16, MAX_BATCH_M * Q_LORA_RANK * 2),
            (sc.olora_f16, MAX_BATCH_M * g_loc * O_LORA_RANK * 2),
            (sc.moe_h, DECODE_MAX_M * TOP_K * MOE_INTER * 2),
            (sc.sh_h, DECODE_MAX_M * sh_loc * 2),
            (sc.main_hid_f16, DECODE_MAX_M * 3 * HIDDEN_DIM * 2),
            (sc.main_x_f16, DECODE_MAX_M * HIDDEN_DIM * 2),
        ] {
            upload_vram_chunked(dev, stg_id, va, &zeros[..sz])?;
        }
        Ok(sc)
    }
}

/// Sharded 4-Bit `MXFP4` `index_k` VRAM Pool + Official `288 B/slot` (`E2M1 + E4M3FN/16`) Native VRAM KV
/// (or O(1) `4M` TurboQuant scan scratch when `fp4_native == false`)!
pub(super) struct TqShardedIndexGpu {
    /// True for `KvFormat::Fp4` (official `DeepSeek-V4.1-Flash` `288 B/slot` KV 100% resident in VRAM, `0` PCIe gather!).
    pub(super) fp4_native: bool,
    pub(super) fp4_kv_q_va: [u64; 4],
    pub(super) fp4_kv_s_va: [u64; 4],
    pub(super) fp4_kv_cap: [usize; 4],
    pub(super) ik_w_va: [u64; 4],
    pub(super) ik_s_va: [u64; 4],
    /// PR #46: Per-64-slot 8-chunk split certified Cauchy-Schwarz ball envelopes (`mu[128]` + `rad[8]` F32 = `1.99 MiB` at 1M ctx = `0.70%` of FP4 KV!).
    pub(super) ik_env_min_va: [u64; 4], // holds `env_mu[n_blks, 128]` F32
    pub(super) ik_env_max_va: [u64; 4], // holds `env_rad[n_blks, 8]` F32
    pub(super) ik_env_built_blks: [usize; 4],
    /// PR #46: Stage-1 block upper bounds `[cm, n_blks]` F32 & Stage-2 active-block flags `[cm, n_blks]` u8!
    pub(super) ik_blk_ub_va: u64,
    pub(super) ik_blk_mask_va: u64,
    pub(super) ik_blk_buf_cap: usize,
    pub(super) loc_cap: [usize; 4],
    pub(super) q_all_f16: u64,   // [MAX_BATCH_M, 32, 128] FP16
    pub(super) w_all_f32: u64,   // [MAX_BATCH_M, 32] FP32
    pub(super) scores_f32: u64,  // [scores_cap] FP32 (>= 16 MiB: holds 4M 1-tok OR 128-tok batched scans!)
    pub(super) scores_cap: usize,
    pub(super) blk_max_f32: u64, // [blk_max_cap] FP32
    pub(super) blk_max_cap: usize,
    pub(super) shared_tq: Arc<TurboQuant4mArchive>,
    pub(super) logical_pos: usize,
    pub(super) logical_clen: [usize; 4],
    /// Number of compressed slots already ingested into `fp4_kv` / `shared_tq` + sharded `ik_w/ik_s` (`<= logical_clen`).
    pub(super) ingested_clen: [usize; 4],
    /// While `clen <= bank_cap` (TurboQuant mode only), `kv.compress_kv_va(s)` holds exact FP16 latents directly (`0` decode!).
    pub(super) direct_vram_valid: [bool; 4],
}

impl TqShardedIndexGpu {
    pub(super) fn allocate(
        dev: &mut VoltaDevice,
        max_seq: usize,
        tp: usize,
        shared_tq: Arc<TurboQuant4mArchive>,
        fp4_native: bool,
    ) -> Result<Self, String> {
        let mut loc_cap = [0usize; 4];
        let mut fp4_kv_cap = [0usize; 4];
        let mut tot = MAX_BATCH_M * N_INDEX_HEADS * INDEX_HEAD_DIM * 2
            + MAX_BATCH_M * N_INDEX_HEADS * 4
            + 65_536;
        let mut max_loc = 4096usize;
        for s in 0..4 {
            let full = ((max_seq + KV_SOURCE_RATIOS[s] - 1) / KV_SOURCE_RATIOS[s] + 63) & !63;
            let lc = (((full + tp - 1) / tp) + 63) & !63;
            loc_cap[s] = lc;
            max_loc = max_loc.max(lc);
            let n_env_blks = (lc / 64).max(1);
            tot += lc * 64 + lc * 4 + n_env_blks * (INDEX_HEAD_DIM * 4 + 8 * 4) + 8192;
            if fp4_native {
                fp4_kv_cap[s] = full;
                tot += full * (HEAD_DIM / 2) + full * (HEAD_DIM / 16) + 8192;
            }
        }
        // Allocate >= 16 MiB (4M floats) so `grid.y = M` batches ALL 128 prefill tokens in ONE GPU launch!
        let scores_cap = max_loc.max(4 * 1024 * 1024);
        let blk_max_cap = ((max_loc + 63) / 64).max(16_384) * 4;
        let ik_blk_buf_cap = (((max_loc + 63) / 64) * 32).max(65_536);
        tot += scores_cap * 4 + blk_max_cap * 4 + ik_blk_buf_cap * 5 + 32_768;
        let mut arena = VramArena::new(dev, tot)?;
        let mut ik_w_va = [0u64; 4];
        let mut ik_s_va = [0u64; 4];
        let mut ik_env_min_va = [0u64; 4];
        let mut ik_env_max_va = [0u64; 4];
        let mut fp4_kv_q_va = [0u64; 4];
        let mut fp4_kv_s_va = [0u64; 4];
        for s in 0..4 {
            let n_env_blks = (loc_cap[s] / 64).max(1);
            ik_w_va[s] = arena.alloc(loc_cap[s] * 64)?;
            ik_s_va[s] = arena.alloc(loc_cap[s] * 4)?;
            ik_env_min_va[s] = arena.alloc(n_env_blks * INDEX_HEAD_DIM * 4)?;
            ik_env_max_va[s] = arena.alloc(n_env_blks * 8 * 4)?;
            if fp4_native {
                fp4_kv_q_va[s] = arena.alloc(fp4_kv_cap[s] * (HEAD_DIM / 2))?;
                fp4_kv_s_va[s] = arena.alloc(fp4_kv_cap[s] * (HEAD_DIM / 16))?;
            }
        }
        Ok(Self {
            fp4_native,
            fp4_kv_q_va,
            fp4_kv_s_va,
            fp4_kv_cap,
            ik_w_va,
            ik_s_va,
            ik_env_min_va,
            ik_env_max_va,
            ik_env_built_blks: [0; 4],
            ik_blk_ub_va: arena.alloc(ik_blk_buf_cap * 4)?,
            ik_blk_mask_va: arena.alloc(ik_blk_buf_cap)?,
            ik_blk_buf_cap,
            loc_cap,
            q_all_f16: arena.alloc(MAX_BATCH_M * N_INDEX_HEADS * INDEX_HEAD_DIM * 2)?,
            w_all_f32: arena.alloc(MAX_BATCH_M * N_INDEX_HEADS * 4)?,
            scores_f32: arena.alloc(scores_cap * 4)?,
            scores_cap,
            blk_max_f32: arena.alloc(blk_max_cap * 4)?,
            blk_max_cap,
            shared_tq,
            logical_pos: 0,
            logical_clen: [0; 4],
            ingested_clen: [0; 4],
            direct_vram_valid: [!fp4_native; 4],
        })
    }
}

/// VRAM Slab descriptor for Layer-by-Layer Expert-Grouped `HMMA.884` Super-Chunk / Multi-Chunk Prefill
/// (`C <= 65,536` tokens = `8 × 8,192` chunks!).
///
/// - On `ExpertPoolKind::Exact2Bit` (PR #32 Pillar 2 & 3): dynamically constructed via [`Self::from_borrowed_slabs`]
///   over tail-borrowed `(w1_tail, w3_tail, w2_tail)` of `VramExpertPool2Bit` (`0 MiB` static VRAM during decode ->
///   `+423` MORE exact decode expert slots/GPU, AND up to `65,536`-token multi-chunk prefill!).
/// - On `ExpertPoolKind::Legacy` (`IQ2_XXS` / `VOLTA_EXACT_MOE=0`): statically allocated (`C = 16,384`, `hc_split == max_c`).
#[derive(Clone, Copy)]
pub struct PrefillBufGpu {
    pub max_c: usize,
    pub tok_buf_cap: usize,
    /// Row index where `hc_x` transitions from `hc_x_lo` (`[0..hc_split)`) to `hc_x_hi` (`[hc_split..max_c)`).
    /// Always a multiple of `512` (or `== max_c` when contiguous)!
    pub hc_split: usize,
    pub hc_x_lo: u64,  // [hc_split, 4, 5120] F32
    pub hc_x_hi: u64,  // [max_c - hc_split, 4, 5120] F32
    pub pre_in: u64,       // [C, 4] F32
    pub ffn_pre: u64,      // [C, 4] F32
    pub ffn_post: u64,     // [C, 4] F32
    pub ffn_comb: u64,     // [C, 16] F32
    pub ffn_norm_f16: u64, // [C+8, 5120] F16
    pub ffn_out_f32: u64,  // [C+8, 5120] F32
    pub moe_x_f16: u64,    // [1024, 5120] F16
    pub moe_g_f32: u64,    // [1024, 2304] F32
    pub moe_u_f32: u64,    // [1024, 2304] F32
    pub moe_h_f16: u64,    // [1024, 2304] F16
    pub moe_y_f32: u64,    // [1024, 5120] F32
    pub tok_idx: u64,      // [tok_buf_cap] u32
    pub tok_rw: u64,       // [tok_buf_cap] f32
    pub topk_idxs: u64,    // [C, WINDOW_SIZE + INDEX_TOPK + 16] i32
    /// PR #24 Lossless 2-bit -> raw MXFP4 single-expert prefill scratch (`18.8 MiB` when `exact_moe`, `0 B` on `IQ2_XXS`!)
    pub tmp_w1: u64,
    pub tmp_s1: u64,
    pub tmp_w3: u64,
    pub tmp_s3: u64,
    pub tmp_w2: u64,
    pub tmp_s2: u64,
    /// PR #35 (`OBS-23`): Contiguous `STREAM_POOL_SLOTS × raw_s_slot_stride` raw `u8` E8M0 scale slab
    /// carved inside borrowed `w2_tail` (`0 MiB` static decode VRAM, `0` extra borrowed slots for `C >= 2K`!)
    /// so ephemeral streaming cold experts run `HMMA.884` directly with ZERO `W_hmma` CPU repack / GPU unpack!
    pub stream_raw_s_va: u64,
    pub stream_raw_s_stride: usize,
}

impl PrefillBufGpu {
    #[inline]
    pub fn hc_x_va(&self, row: usize) -> u64 {
        if row < self.hc_split {
            self.hc_x_lo + (row * HC_MULT * HIDDEN_DIM * 4) as u64
        } else {
            self.hc_x_hi + ((row - self.hc_split) * HC_MULT * HIDDEN_DIM * 4) as u64
        }
    }

    /// Return the VRAM VA of raw `(s1_u8, s3_u8, s2_u8)` for ephemeral streaming slot `stream_idx < STREAM_POOL_SLOTS`.
    #[inline]
    pub fn raw_s_va_for_stream_idx(&self, stream_idx: usize) -> Option<u64> {
        if self.stream_raw_s_va != 0
            && self.stream_raw_s_stride > 0
            && stream_idx < dyalith_runtime::multi_volta::STREAM_POOL_SLOTS
        {
            Some(self.stream_raw_s_va + (stream_idx * self.stream_raw_s_stride) as u64)
        } else {
            None
        }
    }

    /// Pack a `PrefillBufGpu` cleanly inside the 3 disjoint borrowed tail slabs `(w1_tail, w3_tail, w2_tail)`
    /// of `VramExpertPool2Bit` (`each_slab_bytes` bytes each), verifying zero overlap & zero out-of-bounds!
    pub fn from_borrowed_slabs(
        w1_tail: u64,
        w3_tail: u64,
        w2_tail: u64,
        each_slab_bytes: usize,
        max_c: usize,
        hc_split: usize,
        alloc_2bit_tmp: bool,
    ) -> Result<Self, String> {
        Self::from_borrowed_slabs_with_raw_s(
            w1_tail,
            w3_tail,
            w2_tail,
            each_slab_bytes,
            max_c,
            hc_split,
            alloc_2bit_tmp,
            0,
        )
    }

    /// PR #35 (`OBS-23`): Borrowed-slab constructor that opportunistically carves `STREAM_POOL_SLOTS`
    /// raw-MXFP4 scale slots (`raw_s_slot_stride` each) out of the slack inside `w2_tail`!
    #[allow(clippy::too_many_arguments)]
    pub fn from_borrowed_slabs_with_raw_s(
        w1_tail: u64,
        w3_tail: u64,
        w2_tail: u64,
        each_slab_bytes: usize,
        max_c: usize,
        hc_split: usize,
        alloc_2bit_tmp: bool,
        raw_s_slot_stride: usize,
    ) -> Result<Self, String> {
        let align256 = |n: usize| (n + 255) & !255;
        let hi_rows = max_c.saturating_sub(hc_split);
        let hc_lo_bytes = align256(hc_split * HC_MULT * HIDDEN_DIM * 4);
        let hc_hi_bytes = align256(hi_rows * HC_MULT * HIDDEN_DIM * 4);
        if hc_lo_bytes > each_slab_bytes || hc_hi_bytes > each_slab_bytes {
            return Err(format!(
                "PrefillBufGpu borrowed hc_x overflow: lo={hc_lo_bytes}, hi={hc_hi_bytes}, slab={each_slab_bytes}"
            ));
        }
        let mut off2 = 0usize;
        let mut take2 = |sz: usize| -> Result<u64, String> {
            let aligned = align256(sz);
            if off2 + aligned > each_slab_bytes {
                return Err(format!(
                    "PrefillBufGpu borrowed w2_tail overflow: need {}, slab={each_slab_bytes}",
                    off2 + aligned
                ));
            }
            let va = w2_tail + off2 as u64;
            off2 += aligned;
            Ok(va)
        };
        let pad_c = max_c + 8;
        let tok_buf_cap = (max_c * TOP_K).max(PF_MOE_MAX_BATCH);
        let topk_cols_max = WINDOW_SIZE + INDEX_TOPK + 16;
        let pre_in = take2(max_c * HC_MULT * 4)?;
        let ffn_pre = take2(max_c * HC_MULT * 4)?;
        let ffn_post = take2(max_c * HC_MULT * 4)?;
        let ffn_comb = take2(max_c * 16 * 4)?;
        let ffn_norm_f16 = take2(pad_c * HIDDEN_DIM * 2)?;
        let ffn_out_f32 = take2(pad_c * HIDDEN_DIM * 4)?;
        let moe_x_f16 = take2(PF_MOE_MAX_BATCH * HIDDEN_DIM * 2)?;
        let moe_g_f32 = take2(PF_MOE_MAX_BATCH * MOE_INTER * 4)?;
        let moe_u_f32 = take2(PF_MOE_MAX_BATCH * MOE_INTER * 4)?;
        let moe_h_f16 = take2(PF_MOE_MAX_BATCH * MOE_INTER * 2)?;
        let moe_y_f32 = take2(PF_MOE_MAX_BATCH * HIDDEN_DIM * 4)?;
        let tok_idx = take2(tok_buf_cap * 4)?;
        let tok_rw = take2(tok_buf_cap * 4)?;
        let topk_idxs = take2(max_c * topk_cols_max * 4)?;
        let tmp_w1 = if alloc_2bit_tmp { take2(EXP_W1_BYTES)? } else { 0 };
        let tmp_s1 = if alloc_2bit_tmp { take2(EXP_S1_BYTES)? } else { 0 };
        let tmp_w3 = if alloc_2bit_tmp { take2(EXP_W1_BYTES)? } else { 0 };
        let tmp_s3 = if alloc_2bit_tmp { take2(EXP_S1_BYTES)? } else { 0 };
        let tmp_w2 = if alloc_2bit_tmp { take2(EXP_W2_BYTES)? } else { 0 };
        let tmp_s2 = if alloc_2bit_tmp { take2(EXP_S2_BYTES)? } else { 0 };
        let (stream_raw_s_va, stream_raw_s_stride) = if alloc_2bit_tmp && raw_s_slot_stride > 0 {
            let stride = align256(raw_s_slot_stride);
            let need = align256(dyalith_runtime::multi_volta::STREAM_POOL_SLOTS * stride);
            if off2 + need <= each_slab_bytes {
                let va = w2_tail + off2 as u64;
                off2 += need;
                (va, stride)
            } else {
                (0u64, 0usize)
            }
        } else {
            (0u64, 0usize)
        };
        let _ = off2;
        Ok(Self {
            max_c,
            tok_buf_cap,
            hc_split,
            hc_x_lo: w1_tail,
            hc_x_hi: w3_tail,
            pre_in,
            ffn_pre,
            ffn_post,
            ffn_comb,
            ffn_norm_f16,
            ffn_out_f32,
            moe_x_f16,
            moe_g_f32,
            moe_u_f32,
            moe_h_f16,
            moe_y_f32,
            tok_idx,
            tok_rw,
            topk_idxs,
            tmp_w1,
            tmp_s1,
            tmp_w3,
            tmp_s3,
            tmp_w2,
            tmp_s2,
            stream_raw_s_va,
            stream_raw_s_stride,
        })
    }

    pub(super) fn allocate(dev: &mut VoltaDevice, max_c: usize, alloc_2bit_tmp: bool) -> Result<Self, String> {
        let pad_c = max_c + 8; // +8 rows safety margin for bf16_m6 tail reads!
        let tok_buf_cap = (max_c * TOP_K).max(PF_MOE_MAX_BATCH);
        let topk_cols_max = WINDOW_SIZE + INDEX_TOPK + 16;
        let tmp_extra = if alloc_2bit_tmp {
            EXP_W1_BYTES * 2 + EXP_S1_BYTES * 2 + EXP_W2_BYTES + EXP_S2_BYTES + 16_384
        } else {
            0
        };
        let bytes = max_c * HC_MULT * HIDDEN_DIM * 4
            + max_c * (4 + 4 + 4 + 16) * 4
            + pad_c * HIDDEN_DIM * 2
            + pad_c * HIDDEN_DIM * 4
            + PF_MOE_MAX_BATCH * HIDDEN_DIM * 2
            + PF_MOE_MAX_BATCH * MOE_INTER * 4 * 2
            + PF_MOE_MAX_BATCH * MOE_INTER * 2
            + PF_MOE_MAX_BATCH * HIDDEN_DIM * 4
            + tok_buf_cap * 8
            + max_c * topk_cols_max * 4
            + tmp_extra
            + 65_536;
        let mut arena = VramArena::new(dev, bytes)?;
        let hc_x = arena.alloc(max_c * HC_MULT * HIDDEN_DIM * 4)?;
        Ok(Self {
            max_c,
            tok_buf_cap,
            hc_split: max_c,
            hc_x_lo: hc_x,
            hc_x_hi: hc_x,
            pre_in: arena.alloc(max_c * HC_MULT * 4)?,
            ffn_pre: arena.alloc(max_c * HC_MULT * 4)?,
            ffn_post: arena.alloc(max_c * HC_MULT * 4)?,
            ffn_comb: arena.alloc(max_c * 16 * 4)?,
            ffn_norm_f16: arena.alloc(pad_c * HIDDEN_DIM * 2)?,
            ffn_out_f32: arena.alloc(pad_c * HIDDEN_DIM * 4)?,
            moe_x_f16: arena.alloc(PF_MOE_MAX_BATCH * HIDDEN_DIM * 2)?,
            moe_g_f32: arena.alloc(PF_MOE_MAX_BATCH * MOE_INTER * 4)?,
            moe_u_f32: arena.alloc(PF_MOE_MAX_BATCH * MOE_INTER * 4)?,
            moe_h_f16: arena.alloc(PF_MOE_MAX_BATCH * MOE_INTER * 2)?,
            moe_y_f32: arena.alloc(PF_MOE_MAX_BATCH * HIDDEN_DIM * 4)?,
            tok_idx: arena.alloc(tok_buf_cap * 4)?,
            tok_rw: arena.alloc(tok_buf_cap * 4)?,
            topk_idxs: arena.alloc(max_c * topk_cols_max * 4)?,
            tmp_w1: if alloc_2bit_tmp { arena.alloc(EXP_W1_BYTES)? } else { 0 },
            tmp_s1: if alloc_2bit_tmp { arena.alloc(EXP_S1_BYTES)? } else { 0 },
            tmp_w3: if alloc_2bit_tmp { arena.alloc(EXP_W1_BYTES)? } else { 0 },
            tmp_s3: if alloc_2bit_tmp { arena.alloc(EXP_S1_BYTES)? } else { 0 },
            tmp_w2: if alloc_2bit_tmp { arena.alloc(EXP_W2_BYTES)? } else { 0 },
            tmp_s2: if alloc_2bit_tmp { arena.alloc(EXP_S2_BYTES)? } else { 0 },
            stream_raw_s_va: 0,
            stream_raw_s_stride: 0,
        })
    }
}
