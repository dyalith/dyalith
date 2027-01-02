use std::time::Instant;
use dyalith_runtime::multi_volta::{
    AllReduceHub, EXP_IQ2_W_BYTES, EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES, ExpertKey,
    upload_vram_chunked,
};
use dyalith_cpu::cpu_moe_avx512::{CpuExact2BitJob, CpuExpertJob, CpuIq2ExpertJob};
use dyalith_exact_moe::exact_moe::BinnedAcc16;
use dyalith_isa_sm70::ops_sm70::{
    GPU_ROUTE_EXACT_OFF_ALL, GPU_ROUTE_EXACT_OFF_DN, GPU_ROUTE_EXACT_OFF_G1, GPU_ROUTE_EXACT_OFF_G2,
    GPU_ROUTE_EXACT_OFF_G4, GPU_ROUTE_EXACT_OFF_KL, GPU_ROUTE_EXACT_OFF_SW, GPU_ROUTE_IQ2_M1_OFF_EIDS,
    GPU_ROUTE_IQ2_M1_OFF_RW, GPU_ROUTE_IQ2_OFF_HMMA, GPU_ROUTE_IQ2_OFF_IND1, GPU_ROUTE_IQ2_OFF_IND2,
    GPU_ROUTE_IQ2_OFF_KL, SplitKOut,
};
use dyalith_kv::kv_store::{
    CANDIDATE_BLOCK_SIZE, CANDIDATE_SOURCE_LAYER, CANDIDATE_TOPK_BLOCKS, HEAD_DIM, INDEX_HEAD_DIM,
    INDEX_TOPK, KvStore, WINDOW_RING_CAP, WINDOW_SIZE, apply_dsa_recency_bias, build_dspark_chained_topk_idxs,
    build_dspark_chained_topk_idxs_ring, build_tree_window_topk_idxs, build_window_topk_idxs,
    build_window_topk_idxs_ring,
    layer_compress_ratio, layer_kv_source_idx, select_candidate_blocks_cpu,
};
use dyalith_spec::expert_layout::{EXP_Q2_S1_BYTES, EXP_Q2_S2_BYTES, EXP_Q2_W1_BYTES, EXP_Q2_W2_BYTES};
use dyalith_tokenizer::ds4_tokenizer::{ENGRAM_HASH_COLS, ENGRAM_HEAD_DIM};
use dyalith_formats::safetensors::SafeTensorsSet;

use crate::engram_par::lookup_engram_embed_f16_parallel;
use super::{ActiveStagingDma, ExpertPoolKind, PendingPromo, RankCtx, SocketCpuMoeGuard};
use super::super::constants::{
    ds4_dspark_expert_shard, ds4_engram_max, ds4_engram_shard, ds4_group_shard, ds4_head_shard,
    ds4_index_head_shard, ds4_sh_inter_shard,
    CTRL_COMP_POS_OFF, CTRL_TOPK_OFF, DSPARK_EXPERTS, DSPARK_TOP_K, EXACT_MOE_MAX_M, GATE_SEM_SYSMEM_OFF,
    HC_MULT, HIDDEN_DIM, MAX_BATCH_M, MOE_INTER, NORM_SYSMEM_OFF, N_INDEX_HEADS,
    N_ROUTED_EXPERTS, O_LORA_RANK, PRED_L1_SYSMEM_OFF, PRED_L2_SYSMEM_OFF, Q_LORA_RANK,
    ROUTER_RW_DELTA, ROUTER_SYSMEM_OFF, TOP_K,
};
use super::super::cont_batch::{CONT_CTRL_TOPK_SLOT_BYTES, CONT_TOPK_SLOT_BYTES, ContBatchAttnSpec};
use super::super::planners::{plan_fp16_indexer_slice_m, snap_cold_coop_div_k};
use super::super::scratch::TqShardedIndexGpu;
use super::super::spec_tree::SpecTreeMeta;
use super::super::weight_loader::{i32_bytes, pf32, pu32, pu64, u32_bytes};

impl RankCtx {
    /// PR #34 Pillar 1: Per-slot heterogeneous KV scatter + compressor + indexer + FlashMLA attention
    /// inside a single shared continuous-batching `run_block` pass (`1 <= B <= 4`, `total_m <= 32`)!
    #[allow(clippy::too_many_arguments)]
    fn run_cont_batch_attn_kv_and_mla(
        &mut self,
        layer_id: usize,
        is_mtp: bool,
        ratio: usize,
        h_loc: u32,
        ih_loc: u32,
        cs_va: u64,
        sink: u64,
        comp_meta: Option<(usize, u64, Option<u64>, u64)>,
        idx_meta: Option<(u64, u64, u64, Option<u64>, Option<u64>)>,
        cb: &ContBatchAttnSpec,
    ) -> Result<(), String> {
        let is_tq_mode = self.tq_gpu.is_some();
        let is_fp4_native = self.tq_gpu.as_ref().map(|tq| tq.fp4_native).unwrap_or(false);

        for (b, sl) in cb.slices.iter().enumerate() {
            let m_b = sl.m_rows;
            let row_off = sl.row_off;
            let win_va = self.kv.window_kv_va_slot(sl.live_ring_idx, layer_id);
            let ring_cap = self.kv.window_ring_cap_slot(sl.live_ring_idx);
            let ring_mask = (ring_cap - 1) as u32;
            let kv_src_b = self.sc.kv_f16 + (row_off * HEAD_DIM * 2) as u64;
            let q_va_b = self.sc.q_f16 + (row_off * (h_loc as usize) * HEAD_DIM * 2) as u64;
            let o_va_b = self.sc.o_f16 + (row_off * (h_loc as usize) * HEAD_DIM * 2) as u64;
            let topk_va_b = self.sc.topk_idxs + (b * CONT_TOPK_SLOT_BYTES) as u64;
            let ctrl_topk_b = CTRL_TOPK_OFF + b * CONT_CTRL_TOPK_SLOT_BYTES;

            // PR #43 Pillar 3: Batched `DSpark` (`is_mtp == true`) runs ONE shared 3-layer MTP pass across
            // all `B` concurrent slots, attending each slot `b` to its OWN `(live_ring_idx, mtp_layer)` KV ring
            // + its own `DSPARK_BLOCK = 5` candidate rows in `sc.kv_f16` (ZERO extra VRAM!)
            if is_mtp {
                let (didxs, stride) = build_dspark_chained_topk_idxs_ring(sl.start_pos, 0, m_b, ring_cap);
                if layer_id == self.num_layers {
                    self.push_ctrl_upload(ctrl_topk_b, topk_va_b, i32_bytes(&didxs), CONT_CTRL_TOPK_SLOT_BYTES, false)?;
                }
                self.push_mla_attn(
                    q_va_b,
                    win_va,
                    o_va_b,
                    sink,
                    topk_va_b,
                    h_loc,
                    stride,
                    m_b,
                    ring_cap as u32,
                    kv_src_b,
                    None,
                    true,
                );
                continue;
            }

            // Scatter this slot's rotated FP16 KV rows into its OWN live GPU sliding-window ring!
            self.push_kv_scatter_ring_masked(m_b, kv_src_b, win_va, sl.start_pos, ring_mask, true);

            if ratio == 0 {
                if layer_id == 0 {
                    let widxs = build_window_topk_idxs_ring(sl.start_pos, m_b, ring_cap, 0);
                    self.push_ctrl_upload(ctrl_topk_b, topk_va_b, i32_bytes(&widxs), CONT_CTRL_TOPK_SLOT_BYTES, false)?;
                }
                self.push_mla_attn(
                    q_va_b,
                    win_va,
                    o_va_b,
                    sink,
                    topk_va_b,
                    h_loc,
                    WINDOW_SIZE,
                    m_b,
                    0x7FFF_FFFF,
                    0,
                    None,
                    true,
                );
                continue;
            }

            let src_idx = layer_kv_source_idx(layer_id).unwrap();
            let base_c = sl.kv_base_pos / ratio;
            let new_clen = (sl.start_pos + m_b) / ratio;
            let norm_va_b = self.sc.norm_f16 + (row_off * HIDDEN_DIM * 2) as u64;
            let qr_va_b = self.sc.qr_f16 + (row_off * Q_LORA_RANK * 2) as u64;
            let pos_va_b = self.sc.pos_ids + (row_off * 4) as u64;
            let (kv_st_va, sc_st_va) = self.kv.compressor_state_va_slot(sl.live_ring_idx, src_idx);

            // (a) Compressor + index_k update on KV source layers `[2, 8, 14, 20]`
            if let Some((c_ratio, c_wkv, c_wgate, c_norm)) = comp_meta {
                let (_, _, _, i_wk, i_knorm) = idx_meta.unwrap();
                let wk_va = i_wk.unwrap();
                let knorm_va = i_knorm.unwrap();

                let mut tq_written: Option<(usize, usize, usize)> = None;
                if c_ratio == 1 {
                    let abs_first = base_c + sl.start_pos;
                    let dst_slot = if is_fp4_native { 0usize } else { abs_first };
                    let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                    let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                    self.push_bf16(m_b, norm_va_b, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                    self.push_rms_f32(m_b, self.sc.comp_kv, c_norm, cmp_dst, HEAD_DIM as u32, true);
                    self.push_bf16(m_b, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                    self.push_rms_f32(m_b, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                    self.push_rope(m_b, cmp_dst, cs_va, pos_va_b, 1, HEAD_DIM as u32, 0, false);
                    self.push_rope(m_b, ik_dst, cs_va, pos_va_b, 1, INDEX_HEAD_DIM as u32, 0, true);
                    if is_tq_mode {
                        tq_written = Some((abs_first, m_b, dst_slot));
                    }
                } else {
                    // Backup active odd-pos state slot 0 -> slot 1 (`2 KiB`) BEFORE overwriting so speculative rollback is 100% exact!
                    let v4_one = (HEAD_DIM / 4) as u32;
                    if sl.start_pos % 2 == 1 {
                        self.push_copy_f32_vec4(kv_st_va, kv_st_va + (HEAD_DIM * 4) as u64, v4_one, true);
                        self.push_copy_f32_vec4(sc_st_va, sc_st_va + (HEAD_DIM * 4) as u64, v4_one, false);
                    }
                    self.push_bf16(m_b, norm_va_b, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                    if let Some(wg_va) = c_wgate {
                        self.push_bf16(m_b, norm_va_b, wg_va, self.sc.comp_sc, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                    }
                    let mut rope_pos_vec = [0u32; EXACT_MOE_MAX_M];
                    let mut first_local_cpos = 0usize;
                    let mut n_pairs = 0usize;
                    let k_p2 = self.kb.compress_pool2.clone();
                    for mi in 0..m_b {
                        let pos = sl.start_pos + mi;
                        if pos % 2 == 1 {
                            if n_pairs == 0 {
                                first_local_cpos = pos / 2;
                            }
                            let even_kv = if mi == 0 {
                                kv_st_va
                            } else {
                                self.sc.comp_kv + ((mi - 1) * HEAD_DIM * 4) as u64
                            };
                            let even_sc = if mi == 0 {
                                sc_st_va
                            } else {
                                self.sc.comp_sc + ((mi - 1) * HEAD_DIM * 4) as u64
                            };
                            let odd_kv = self.sc.comp_kv + (mi * HEAD_DIM * 4) as u64;
                            let odd_sc = self.sc.comp_sc + (mi * HEAD_DIM * 4) as u64;
                            let pool_dst = self.sc.comp_pool + (n_pairs * HEAD_DIM * 4) as u64;
                            let mut pp = Vec::with_capacity(40);
                            pu64(&mut pp, even_kv);
                            pu64(&mut pp, odd_kv);
                            pu64(&mut pp, even_sc);
                            pu64(&mut pp, odd_sc);
                            pu64(&mut pp, pool_dst);
                            self.cmd.push(&k_p2, (2, 1, 1), pp, n_pairs == 0);
                            rope_pos_vec[n_pairs] = if self.dyn_rope_active {
                                (cb.total_m + row_off + mi) as u32
                            } else {
                                ((pos / 2) * 2) as u32
                            };
                            n_pairs += 1;
                        }
                    }
                    if n_pairs > 0 {
                        let abs_first = base_c + first_local_cpos;
                        let dst_slot = if is_fp4_native { 0usize } else { abs_first };
                        let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                        let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                        let ctrl_cp = CTRL_COMP_POS_OFF + b * 256;
                        let cp_va = self.sc.comp_pos_id + (b * 64 * 4) as u64;
                        self.push_ctrl_upload(ctrl_cp, cp_va, u32_bytes(&rope_pos_vec[..n_pairs]), 256, false)?;
                        self.push_rms_f32(n_pairs, self.sc.comp_pool, c_norm, cmp_dst, HEAD_DIM as u32, true);
                        self.push_bf16(n_pairs, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                        self.push_rms_f32(n_pairs, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                        self.push_rope(n_pairs, cmp_dst, cs_va, cp_va, 1, HEAD_DIM as u32, 0, false);
                        self.push_rope(n_pairs, ik_dst, cs_va, cp_va, 1, INDEX_HEAD_DIM as u32, 0, true);
                        if is_tq_mode {
                            tq_written = Some((abs_first, n_pairs, dst_slot));
                        }
                    }
                    // Save per-row compressor history for exact speculative rollback (`row_off..row_off+m_b`)!
                    if src_idx < 3 && m_b > 1 {
                        let hist_off = (row_off * HEAD_DIM * 4) as u64;
                        let v4_m = (m_b * HEAD_DIM / 4) as u32;
                        self.push_copy_f32_vec4(self.sc.comp_kv, self.sc.comp_hist_kv[src_idx] + hist_off, v4_m, true);
                        self.push_copy_f32_vec4(self.sc.comp_sc, self.sc.comp_hist_sc[src_idx] + hist_off, v4_m, false);
                    }
                    if (sl.start_pos + m_b) % 2 == 1 {
                        let last_off = ((m_b - 1) * HEAD_DIM * 4) as u64;
                        self.push_copy_f32_vec4(self.sc.comp_kv + last_off, kv_st_va, v4_one, true);
                        self.push_copy_f32_vec4(self.sc.comp_sc + last_off, sc_st_va, v4_one, false);
                    }
                }

                if let Some((abs_first, n_new, vram_slot_base)) = tq_written {
                    if is_fp4_native {
                        self.tq_ingest_new_slots(src_idx, abs_first, n_new, vram_slot_base)?;
                    }
                }
            }

            // (b) Indexer on index-source layers `[2, 8, 14, 20, 24, 28, 32, 36]`
            if let Some((iwqb_w, iwqb_s, iwp, _, _)) = idx_meta {
                let widxs = build_window_topk_idxs_ring(sl.start_pos, m_b, ring_cap, 0);
                let c_topk = new_clen.min(INDEX_TOPK);
                let total_cols = ((WINDOW_SIZE + c_topk + 7) / 8) * 8;
                let mut combined = vec![-1i32; m_b * total_cols];
                for mi in 0..m_b {
                    combined[mi * total_cols..mi * total_cols + WINDOW_SIZE]
                        .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
                }

                if new_clen > 0 && new_clen <= INDEX_TOPK {
                    for mi in 0..m_b {
                        let reach = (sl.start_pos + mi + 1) / ratio;
                        for t in 0..reach.min(new_clen) {
                            combined[mi * total_cols + WINDOW_SIZE + t] = (ring_cap + t) as i32;
                        }
                    }
                    if layer_id == CANDIDATE_SOURCE_LAYER {
                        self.cont_slot_candidates[b] = vec![true; new_clen];
                    }
                } else if new_clen > INDEX_TOPK {
                    self.push_fp8(
                        m_b,
                        qr_va_b,
                        iwqb_w,
                        iwqb_s,
                        self.sc.idx_q_f32,
                        ih_loc * INDEX_HEAD_DIM as u32,
                        Q_LORA_RANK as u32,
                        1.0,
                        0.0,
                        true,
                    );
                    let w_scale = (INDEX_HEAD_DIM as f32).powf(-0.5) * (N_INDEX_HEADS as f32).powf(-0.5);
                    self.push_bf16(m_b, norm_va_b, iwp, self.sc.idx_w_f32, ih_loc, HIDDEN_DIM as u32, w_scale, 0.0, false);
                    self.push_f32_to_f16(
                        self.sc.idx_q_f32,
                        self.sc.idx_q_f16,
                        (m_b as u32) * ih_loc * INDEX_HEAD_DIM as u32,
                        true,
                    );
                    self.push_rope(m_b, self.sc.idx_q_f16, cs_va, pos_va_b, ih_loc, INDEX_HEAD_DIM as u32, 0, true);

                    if is_fp4_native {
                        let _ = self.tq_index_and_gather_at(
                            src_idx,
                            layer_id,
                            sl.start_pos,
                            m_b,
                            ratio,
                            new_clen,
                            &mut combined,
                            total_cols,
                            base_c,
                            ring_cap,
                            self.sc.idx_q_f16,
                            self.sc.idx_w_f32,
                            None,
                        )?;
                    } else {
                        let ik_base_va = self.kv.index_k_va(src_idx) + (base_c * INDEX_HEAD_DIM * 2) as u64;
                        let q_f32_cap_elems = MAX_BATCH_M * (h_loc as usize) * HEAD_DIM;
                        let safe_ar_elems = ROUTER_SYSMEM_OFF / 4; // 22 MiB strictly below 22..24 MiB control slots & 24 MiB ar_bytes!
                        let slice_max_m = plan_fp16_indexer_slice_m(
                            m_b,
                            new_clen,
                            q_f32_cap_elems,
                            safe_ar_elems,
                            ih_loc == 8,
                        );
                        let apply_cand = layer_id > CANDIDATE_SOURCE_LAYER && self.cont_slot_candidates[b].len() == new_clen;
                        let recency_eps = self.dsa_recency_eps;
                        let mut im0 = 0usize;
                        while im0 < m_b {
                            let cm = (m_b - im0).min(slice_max_m);
                            let slice_elems = cm * new_clen;
                            if slice_elems > safe_ar_elems {
                                return Err(format!(
                                    "ContBatch FP16 indexer slice overflow: cm={cm} * new_clen={new_clen} ({slice_elems} f32s) > safe_ar_elems={safe_ar_elems}"
                                ));
                            }
                            let use_vram_idx_dma = slice_elems <= q_f32_cap_elems;
                            let idx_out_va = if use_vram_idx_dma { self.sc.q_f32 } else { self.ar_out_va };
                            let idx_q_va = self.sc.idx_q_f16 + (im0 * ih_loc as usize * INDEX_HEAD_DIM * 2) as u64;
                            let idx_w_va = self.sc.idx_w_f32 + (im0 * ih_loc as usize * 4) as u64;
                            if ih_loc == 8 {
                                let k_hm = self.kb.indexer_fp16_hmma.clone();
                                let mut pi = Vec::with_capacity(40);
                                pu64(&mut pi, idx_q_va);
                                pu64(&mut pi, ik_base_va);
                                pu64(&mut pi, idx_w_va);
                                pu64(&mut pi, idx_out_va);
                                pu32(&mut pi, new_clen as u32);
                                pu32(&mut pi, cm as u32);
                                self.cmd.push(&k_hm, (((new_clen + 63) / 64) as u32, ((cm + 3) / 4) as u16, 1), pi, true);
                            } else {
                                let k_isc = self.kb.indexer_score.clone();
                                let mut pi = Vec::with_capacity(40);
                                pu64(&mut pi, idx_q_va);
                                pu64(&mut pi, ik_base_va);
                                pu64(&mut pi, idx_w_va);
                                pu64(&mut pi, idx_out_va);
                                pu32(&mut pi, ih_loc);
                                pu32(&mut pi, new_clen as u32);
                                self.cmd.push(&k_isc, (((new_clen + 7) / 8) as u32, cm as u16, 1), pi, true);
                            }
                            self.cmd.exec(&mut self.dev)?;
                            if use_vram_idx_dma {
                                self.dev.dma_copy(self.ar_out_va, self.sc.q_f32, slice_elems * 4)?;
                            }
                            self.ar_sum(slice_elems);
                            let sc_ptr = self.dev.buf(self.ar_in_id).cpu_ptr as usize;
                            if layer_id == CANDIDATE_SOURCE_LAYER && im0 + cm == m_b {
                                let last_reach = (sl.start_pos + m_b) / ratio;
                                let last_row = unsafe {
                                    std::slice::from_raw_parts((sc_ptr as *const f32).add((cm - 1) * new_clen), new_clen)
                                };
                                self.cont_slot_candidates[b] = select_candidate_blocks_cpu(
                                    last_row,
                                    last_reach,
                                    CANDIDATE_TOPK_BLOCKS * self.candidate_mult,
                                    CANDIDATE_BLOCK_SIZE,
                                );
                            }
                            for ri in 0..cm {
                                let mi = im0 + ri;
                                let reach = ((sl.start_pos + mi + 1) / ratio).min(new_clen);
                                let row = unsafe {
                                    std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * new_clen), reach)
                                };
                                let mut pairs: Vec<(usize, f32)> = if apply_cand {
                                    let cands = &self.cont_slot_candidates[b];
                                    row.iter()
                                        .copied()
                                        .enumerate()
                                        .map(|(t, v)| (t, if cands[t] { apply_dsa_recency_bias(v, t, reach, recency_eps) } else { f32::NEG_INFINITY }))
                                        .collect()
                                } else {
                                    row.iter()
                                        .copied()
                                        .enumerate()
                                        .map(|(t, v)| (t, apply_dsa_recency_bias(v, t, reach, recency_eps)))
                                        .collect()
                                };
                                if pairs.len() > INDEX_TOPK {
                                    pairs.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                    });
                                    pairs.truncate(INDEX_TOPK);
                                }
                                let mut top: Vec<usize> = pairs.iter().map(|&(t, _)| t).collect();
                                top.sort_unstable();
                                for (slot_i, &t) in top.iter().enumerate() {
                                    combined[mi * total_cols + WINDOW_SIZE + slot_i] = (ring_cap + t) as i32;
                                }
                            }
                            im0 += cm;
                        }
                    }
                }
                self.push_ctrl_upload(ctrl_topk_b, topk_va_b, i32_bytes(&combined), CONT_CTRL_TOPK_SLOT_BYTES, false)?;
                self.cont_slot_topk_cols[b] = total_cols;
            }

            // (c) FlashMLA Sparse Attention on this slot's `(win_va, cmp_va_b, topk_va_b)` -> `o_va_b`!
            let (cmp_kv_va_use, cmp_kv_s_va) = if is_fp4_native {
                let tq = self.tq_gpu.as_ref().unwrap();
                (
                    tq.fp4_kv_q_va[src_idx] + (base_c * (HEAD_DIM / 2)) as u64,
                    Some(tq.fp4_kv_s_va[src_idx] + (base_c * (HEAD_DIM / 16)) as u64),
                )
            } else {
                (
                    self.kv.compress_kv_va(src_idx) + (base_c * HEAD_DIM * 2) as u64,
                    None,
                )
            };
            self.push_mla_attn(
                q_va_b,
                win_va,
                o_va_b,
                sink,
                topk_va_b,
                h_loc,
                self.cont_slot_topk_cols[b],
                m_b,
                ring_cap as u32,
                cmp_kv_va_use,
                cmp_kv_s_va,
                true,
            );
        }
        Ok(())
    }

    /// Restore ratio-2 compressor odd-position state for a continuous-batch slot after speculative rejection!
    pub(in crate::ds4_engine) fn restore_cont_slot_r2_state(
        &mut self,
        live_ring_idx: usize,
        row_off: usize,
        start_pos: usize,
        accepted: usize,
    ) {
        let new_pos = start_pos + accepted;
        if new_pos % 2 == 0 {
            return;
        }
        let v4_one = (HEAD_DIM / 4) as u32;
        for src_idx in 0..3 {
            let (kv_st_va, sc_st_va) = self.kv.compressor_state_va_slot(live_ring_idx, src_idx);
            if accepted == 0 {
                // Restores pre-step backup from slot 1 -> slot 0!
                self.push_copy_f32_vec4(kv_st_va + (HEAD_DIM * 4) as u64, kv_st_va, v4_one, src_idx == 0);
                self.push_copy_f32_vec4(sc_st_va + (HEAD_DIM * 4) as u64, sc_st_va, v4_one, false);
            } else {
                let hist_off = ((row_off + accepted - 1) * HEAD_DIM * 4) as u64;
                self.push_copy_f32_vec4(self.sc.comp_hist_kv[src_idx] + hist_off, kv_st_va, v4_one, src_idx == 0);
                self.push_copy_f32_vec4(self.sc.comp_hist_sc[src_idx] + hist_off, sc_st_va, v4_one, false);
            }
        }
    }

    /// Run one Transformer `Block` (backbone layer `0..40` OR `DSpark` MTP layer) for linear OR SpecTree tokens!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block(
        &mut self,
        layer_idx: usize,
        is_mtp: bool,
        start_pos: usize,
        m: usize,
        weights: &SafeTensorsSet,
        engram_hashes: Option<&[[[usize; ENGRAM_HASH_COLS]; 2]]>,
        dspark_main_x: Option<u64>,
        ablate_scale: Option<f32>,
        tree: Option<&SpecTreeMeta>,
    ) -> Result<(), String> {
        self.run_block_inner(layer_idx, is_mtp, start_pos, m, weights, engram_hashes, dspark_main_x, ablate_scale, tree, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_block_inner(
        &mut self,
        layer_idx: usize,
        is_mtp: bool,
        start_pos: usize,
        m: usize,
        weights: &SafeTensorsSet,
        engram_hashes: Option<&[[[usize; ENGRAM_HASH_COLS]; 2]]>,
        dspark_main_x: Option<u64>,
        ablate_scale: Option<f32>,
        tree: Option<&SpecTreeMeta>,
        cont_batch: Option<&ContBatchAttnSpec>,
    ) -> Result<(), String> {
        let (_, h_loc_u) = ds4_head_shard(self.rank, self.tp);
        let (_, g_loc) = ds4_group_shard(self.rank, self.tp);
        let (_, sh_loc_u) = ds4_sh_inter_shard(self.rank, self.tp);
        let (_, ih_loc_u) = ds4_index_head_shard(self.rank, self.tp);
        let h_loc = h_loc_u as u32;
        let sh_loc = sh_loc_u as u32;
        let ih_loc = ih_loc_u as u32;
        let m_u32 = m as u32;

        if !is_mtp {
            self.poll_pending_promo()?;
        }

        // Grab layer weights metadata (copy lightweight VA fields to avoid borrow conflict with `self.cmd`)
        let lw_ref = if is_mtp {
            &self.dspark.as_ref().unwrap().layers[layer_idx]
        } else {
            &self.layers[layer_idx]
        };
        let layer_id = lw_ref.layer_id;
        let (hc_afn, hc_asc, hc_abs) = (lw_ref.hc_attn_fn, lw_ref.hc_attn_sc, lw_ref.hc_attn_bs);
        let (hc_ffn, hc_fsc, hc_fbs) = (lw_ref.hc_ffn_fn, lw_ref.hc_ffn_sc, lw_ref.hc_ffn_bs);
        let (anorm, qnorm, kvnorm, fnorm, sink) = (lw_ref.attn_norm, lw_ref.q_norm, lw_ref.kv_norm, lw_ref.ffn_norm, lw_ref.attn_sink);
        let (wqa_w, wqa_s, wqb_w, wqb_s) = (lw_ref.wq_a_w, lw_ref.wq_a_s, lw_ref.wq_b_w, lw_ref.wq_b_s);
        let (wkv_w, wkv_s, woa_w, woa_s, wob_w, wob_s) = (lw_ref.wkv_w, lw_ref.wkv_s, lw_ref.wo_a_w, lw_ref.wo_a_s, lw_ref.wo_b_w, lw_ref.wo_b_s);
        let (gate_w, gate_b) = (lw_ref.gate_w, lw_ref.gate_b);
        let (sh1_w, sh1_s, sh3_w, sh3_s, sh2_w, sh2_s) = (lw_ref.sh_w1_w, lw_ref.sh_w1_s, lw_ref.sh_w3_w, lw_ref.sh_w3_s, lw_ref.sh_w2_w, lw_ref.sh_w2_s);
        let comp_meta = lw_ref.compressor.as_ref().map(|c| (c.ratio, c.wkv, c.wgate, c.norm));
        let idx_meta = lw_ref.indexer.as_ref().map(|x| (x.wq_b_w, x.wq_b_s, x.weights_proj, x.wk, x.k_norm));
        let eng_meta = lw_ref.engram.as_ref().map(|e| (e.engram_idx, e.wkv_w, e.wkv_s, e.q_weight, e.k_weight));

        // ------------------------------------------------------------------
        // 0. Optional Engram Gated Residual (layers 1 and 14) — Zero-PCIe-Thrash VRAM + Exact FP32 AllGather!
        //    Stages `eng_in` ONCE (`ar_in -> sc.eng_in_f16` VRAM), runs `ewkv` at 900 GB/s HBM2 -> exact FP32 `ar_out`,
        //    zero-alloc `all_gather_transpose_f32_parallel`, stages ONCE into VRAM `sc.o_part` for `engram_gate_add`!
        //    Cuts Decode Engram from `3.7–4.75 ms/step` down to `~0.75 ms/step` with 100% bit-exact FP32 parity!
        // ------------------------------------------------------------------
        if !self.ram_skip_engram {
        if let (Some((e_idx, ewkv_w, ewkv_s, eqw, ekw)), Some(hashes)) = (eng_meta, engram_hashes) {
            let t_eng = Instant::now();
            // Flush any fused previous-layer `hc_post` BEFORE `broadcast_from_rank0` overwrites `ar_in[0..]`!
            self.cmd.exec(&mut self.dev)?;
            let m_pad = if (m >= 64 && m % 64 == 0) || m <= 32 { m } else { self.kb.fp8_for_m(m).1.max(m) };
            let n_elems = m * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
            let n_elems_pad = m_pad * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
            if self.rank == 0 {
                let ar_u16 = unsafe {
                    std::slice::from_raw_parts_mut(self.dev.buf_mut(self.ar_out_id).cpu_ptr as *mut u16, n_elems_pad)
                };
                lookup_engram_embed_f16_parallel(
                    weights,
                    layer_id,
                    hashes,
                    e_idx,
                    &mut ar_u16[..n_elems],
                    &self.cpu_pool,
                )?;
                if n_elems_pad > n_elems {
                    ar_u16[n_elems..n_elems_pad].fill(0);
                }
            }
            self.hub.broadcast_from_rank0(self.rank, n_elems_pad * 2);

            let (_, n_loc_u) = ds4_engram_shard(self.rank, self.tp);
            let n_loc = n_loc_u as u32;
            let total_n = 5 * HIDDEN_DIM;
            let eng_k = (ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM) as u32;
            let use_vram_f32_ag = m <= 32 && n_loc_u % 4 == 0 && total_n % self.tp == 0;

            // Stage `eng_in_f16` ONCE into L2-cached VRAM (eliminates 200 CTAs hammering uncached PCIe sysmem!)
            self.push_copy_f32_vec4(self.ar_in_va, self.sc.eng_in_f16, (n_elems_pad * 2 / 16) as u32, true);
            if use_vram_f32_ag {
                let ew_sk = if (4..=32).contains(&m) {
                    Self::choose_hmma16_split_k_fp8(m, n_loc, eng_k)
                } else {
                    1
                };
                if ew_sk > 1 && m * n_loc_u * (ew_sk as usize) * 4 <= 2 * 1024 * 1024 {
                    let p_ew = self.push_fp8_sk_phase1(m, self.sc.eng_in_f16, ewkv_w, ewkv_s, n_loc, eng_k, ew_sk, true);
                    self.push_splitk_reduce_mode(SplitKOut::F32, p_ew, m, self.ar_out_va, n_loc, n_loc * 4, ew_sk, 0.25, 0.0, true);
                } else {
                    self.push_fp8(m, self.sc.eng_in_f16, ewkv_w, ewkv_s, self.sc.q_f32, n_loc, eng_k, 1.0, 0.0, true);
                    self.push_copy_f32_vec4(self.sc.q_f32, self.ar_out_va, (m * n_loc_u / 4) as u32, true);
                }
                self.cmd.exec(&mut self.dev)?;
                let eng_f32_src = if self.tp == 1 {
                    self.ar_out_va
                } else {
                    let t0 = Instant::now();
                    self.hub.all_gather_transpose_f32_parallel(self.rank, m, n_loc_u, &self.cpu_pool);
                    self.allreduce_us += t0.elapsed().as_secs_f64() * 1e6;
                    self.ar_in_va
                };
                // Stage exact FP32 ONCE into VRAM `sc.o_part` (16 MiB free before Attn -> 0 PCIe reads in gate!)
                self.push_copy_f32_vec4(eng_f32_src, self.sc.o_part, (m * total_n / 4) as u32, true);
                let k_eng = self.kb.engram_gate_add.clone();
                let mut pe = Vec::with_capacity(52);
                pu64(&mut pe, self.sc.hc_x);
                pu64(&mut pe, self.sc.o_part);
                pu64(&mut pe, eqw);
                pu64(&mut pe, ekw);
                pu32(&mut pe, HIDDEN_DIM as u32);
                pf32(&mut pe, 1.0 / (HIDDEN_DIM as f32));
                pf32(&mut pe, (HIDDEN_DIM as f32).powf(-0.5));
                pf32(&mut pe, 1e-20);
                pf32(&mut pe, 1e-6);
                self.cmd.push(&k_eng, (HC_MULT as u32, m as u16, 1), pe, true);
            } else if total_n % self.tp == 0 {
                self.push_fp8(m, self.sc.eng_in_f16, ewkv_w, ewkv_s, self.sc.q_f32, n_loc, eng_k, 1.0, 0.0, true);
                self.cmd.exec(&mut self.dev)?;
                self.dev.dma_copy(self.ar_out_va, self.sc.q_f32, m * n_loc_u * 4)?;
                if self.tp == 1 {
                    let src = self.read_ar_out_f32(m * total_n).to_vec();
                    self.write_ar_in_f32(&src);
                } else {
                    let t0 = Instant::now();
                    self.hub.all_gather_f32(self.rank, m * n_loc_u);
                    self.allreduce_us += t0.elapsed().as_secs_f64() * 1e6;
                    let flat = self.read_ar_in_f32(self.tp * m * n_loc_u).to_vec();
                    let mut reord = vec![0.0f32; m * total_n];
                    for r in 0..self.tp {
                        for mi in 0..m {
                            let s_off = (r * m + mi) * n_loc_u;
                            let d_off = mi * total_n + r * n_loc_u;
                            reord[d_off..d_off + n_loc_u].copy_from_slice(&flat[s_off..s_off + n_loc_u]);
                        }
                    }
                    self.write_ar_in_f32(&reord);
                }
                let k_eng = self.kb.engram_gate_add.clone();
                let mut pe = Vec::with_capacity(52);
                pu64(&mut pe, self.sc.hc_x);
                pu64(&mut pe, self.ar_in_va);
                pu64(&mut pe, eqw);
                pu64(&mut pe, ekw);
                pu32(&mut pe, HIDDEN_DIM as u32);
                pf32(&mut pe, 1.0 / (HIDDEN_DIM as f32));
                pf32(&mut pe, (HIDDEN_DIM as f32).powf(-0.5));
                pf32(&mut pe, 1e-20);
                pf32(&mut pe, 1e-6);
                self.cmd.push(&k_eng, (HC_MULT as u32, m as u16, 1), pe, true);
            } else {
                // Uneven 64-aligned Engram `wkv` shard (e.g. `TP=3` -> `[8576, 8512, 8512]`).
                let eng_max = ds4_engram_max(self.tp);
                self.push_fp8(m, self.sc.eng_in_f16, ewkv_w, ewkv_s, self.sc.q_f32, n_loc, eng_k, 1.0, 0.0, true);
                self.push_copy_2d_u32(
                    self.sc.q_f32,
                    self.ar_out_va,
                    n_loc,
                    eng_max as u32,
                    n_loc,
                    m as u32,
                    true,
                );
                self.cmd.exec(&mut self.dev)?;
                let t0 = Instant::now();
                self.hub.all_gather_f32(self.rank, m * eng_max);
                self.allreduce_us += t0.elapsed().as_secs_f64() * 1e6;
                let flat = self.read_ar_in_f32(self.tp * m * eng_max).to_vec();
                let mut reord = vec![0.0f32; m * total_n];
                for r in 0..self.tp {
                    let (r_start, r_len) = ds4_engram_shard(r, self.tp);
                    for mi in 0..m {
                        let s_off = (r * m + mi) * eng_max;
                        let d_off = mi * total_n + r_start;
                        reord[d_off..d_off + r_len].copy_from_slice(&flat[s_off..s_off + r_len]);
                    }
                }
                self.write_ar_in_f32(&reord);
                let k_eng = self.kb.engram_gate_add.clone();
                let mut pe = Vec::with_capacity(52);
                pu64(&mut pe, self.sc.hc_x);
                pu64(&mut pe, self.ar_in_va);
                pu64(&mut pe, eqw);
                pu64(&mut pe, ekw);
                pu32(&mut pe, HIDDEN_DIM as u32);
                pf32(&mut pe, 1.0 / (HIDDEN_DIM as f32));
                pf32(&mut pe, (HIDDEN_DIM as f32).powf(-0.5));
                pf32(&mut pe, 1e-20);
                pf32(&mut pe, 1e-6);
                self.cmd.push(&k_eng, (HC_MULT as u32, m as u16, 1), pe, true);
            }
            self.engram_us += t_eng.elapsed().as_secs_f64() * 1e6;
        }
        }

        // ------------------------------------------------------------------
        // 0b. Capture DSpark target layer inputs (`layers 37, 38, 39` -> `h.mean(dim=2)`)
        // ------------------------------------------------------------------
        // 0b. Capture DSpark target layer inputs (`layers 37, 38, 39` -> `h.mean(dim=2)`), ZERO CPU-GPU sync!
        if !is_mtp && self.dspark.is_some() && matches!(layer_id, 37 | 38 | 39) {
            let slot = layer_id - 37; // 0, 1, 2
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x);
            pu64(&mut p, self.sc.pre_mean);
            pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
            self.push_copy_2d_u32(
                self.sc.sub_f32,
                self.sc.main_hid_f32 + (slot * HIDDEN_DIM * 4) as u64,
                HIDDEN_DIM as u32,
                (3 * HIDDEN_DIM) as u32,
                HIDDEN_DIM as u32,
                m_u32,
                true,
            );
        }

        // ------------------------------------------------------------------
        // 1. Attention Sublayer: HC -> norm -> wq_a/wkv -> norm -> wq_b/RoPE -> MLA -> wo_a -> wo_b
        // ------------------------------------------------------------------
        let t_blk_attn = Instant::now();
        let ratio = layer_compress_ratio(layer_id);
        let cs_va = if self.dyn_rope_active {
            if ratio > 0 { self.sc.rope_dyn_cmp } else { self.sc.rope_dyn_win }
        } else if ratio > 0 {
            self.sc.cos_sin_cmp
        } else {
            self.sc.cos_sin_win
        };
        // `self.sc.pos_ids` is ALREADY uploaded ONCE in L2-cached VRAM by `forward_backbone`/`dspark_draft`!
        let pos_ids_va = self.sc.pos_ids;
        let comp_pos_va = self.sc.comp_pos_id;
        let topk_va = self.sc.topk_idxs;

        // If `is_mtp`, first update `mtp` window KV cache with `main_x` at `start_pos` (`model.py:1084-1109`)!
        if let Some(mx_va) = dspark_main_x {
            // `comp_pos_id` is already uploaded ONCE in `dspark_draft` to `start_pos`!
            self.push_fp8(1, mx_va, wkv_w, wkv_s, self.sc.kv_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
            let win_slot = self.kv.window_slot_va(layer_id, start_pos);
            self.push_rms_f32(1, self.sc.kv_f32, kvnorm, win_slot, HEAD_DIM as u32, true);
            self.push_rope(1, win_slot, cs_va, comp_pos_va, 1, HEAD_DIM as u32, 0, true);
            self.cmd.exec(&mut self.dev)?;
        }

        // (1a) Hyper-Connections + Attn RMSNorm + `wq_a || wkv`:
        //      PR #26 Fused path (`fused_ops == true`):
        //        Wave 1: `hc_mixes_proj_s32 || hc_pre_rms_f16_fast`
        //        Wave 2: `hc_mixes_sinkhorn_s32 || wq_a || wkv`
        //        Wave 3: `splitk_reduce_rms_f16_fast(wq_a) || splitk_rms_kv_rope_ring(wkv)` (fuses sk_red+RMS+RoPE+Ring!)
        let read_only_probe = self.read_only_probe || self.counterfactual_probe.is_some();
        let kv_dst_va = if !is_mtp && !read_only_probe && m == 1 && cont_batch.is_none() {
            self.kv.window_slot_va(layer_id, start_pos)
        } else {
            self.sc.kv_f16
        };
        let kv_ring_dst = if !is_mtp && !read_only_probe && cont_batch.is_none() {
            self.kv.window_kv_va(layer_id)
        } else {
            self.sc.kv_f16
        };
        let kv_ring_spos = if !is_mtp && !read_only_probe && cont_batch.is_none() { start_pos as u32 } else { 0u32 };
        let kv_ring_mask = if !is_mtp && !read_only_probe && cont_batch.is_none() {
            (WINDOW_RING_CAP - 1) as u32
        } else {
            0u32
        };
        let sk_q = if (4..=32).contains(&m) { Self::choose_hmma16_split_k_fp8(m, Q_LORA_RANK as u32, HIDDEN_DIM as u32) } else { 1 };
        let sk_k = if (4..=32).contains(&m) { Self::choose_hmma16_split_k_fp8(m, HEAD_DIM as u32, HIDDEN_DIM as u32) } else { 1 };
        if self.fused_ops {
            self.push_hc_mixes_proj(m, self.sc.hc_x, hc_afn, true);
            self.push_hc_pre_rms_f16(m, self.sc.hc_x, self.sc.pre_in, anorm, self.sc.norm_f16, HIDDEN_DIM as u32, false);
            self.push_hc_mixes_sinkhorn(m, hc_asc, hc_abs, self.sc.attn_pre, self.sc.attn_post, self.sc.attn_comb, true);
            if sk_q > 1 && sk_k > 1 {
                let p_q = self.push_fp8_sk_phase1(m, self.sc.norm_f16, wqa_w, wqa_s, Q_LORA_RANK as u32, HIDDEN_DIM as u32, sk_q, false);
                let p_k = self.push_fp8_sk_phase1(m, self.sc.norm_f16, wkv_w, wkv_s, HEAD_DIM as u32, HIDDEN_DIM as u32, sk_k, false);
                self.push_splitk_reduce_rms_f16(p_q, qnorm, self.sc.qr_f16, m, Q_LORA_RANK as u32, sk_q, 0.25, true);
                self.push_splitk_rms_kv_rope_ring(p_k, kvnorm, kv_ring_dst, 0, cs_va, pos_ids_va, m, sk_k, 0.25, kv_ring_spos, kv_ring_mask, false);
            } else {
                self.push_fp8(m, self.sc.norm_f16, wqa_w, wqa_s, self.sc.qr_f32, Q_LORA_RANK as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_fp8(m, self.sc.norm_f16, wkv_w, wkv_s, self.sc.kv_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_splitk_reduce_rms_f16(self.sc.qr_f32, qnorm, self.sc.qr_f16, m, Q_LORA_RANK as u32, 1, 1.0, true);
                self.push_splitk_rms_kv_rope_ring(self.sc.kv_f32, kvnorm, kv_ring_dst, 0, cs_va, pos_ids_va, m, 1, 1.0, kv_ring_spos, kv_ring_mask, false);
            }
        } else {
            self.push_hc_mixes_proj(m, self.sc.hc_x, hc_afn, true);

            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x); pu64(&mut p, self.sc.pre_in); pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, false);

            self.push_hc_mixes_sinkhorn(m, hc_asc, hc_abs, self.sc.attn_pre, self.sc.attn_post, self.sc.attn_comb, true);
            self.push_rms_f32(m, self.sc.sub_f32, anorm, self.sc.norm_f16, HIDDEN_DIM as u32, false);
            if sk_q > 1 && sk_k > 1 {
                let p_q = self.push_fp8_sk_phase1(m, self.sc.norm_f16, wqa_w, wqa_s, Q_LORA_RANK as u32, HIDDEN_DIM as u32, sk_q, true);
                let p_k = self.push_fp8_sk_phase1(m, self.sc.norm_f16, wkv_w, wkv_s, HEAD_DIM as u32, HIDDEN_DIM as u32, sk_k, false);
                self.push_splitk_reduce_mode(SplitKOut::F32, p_q, m, self.sc.qr_f32, Q_LORA_RANK as u32, (Q_LORA_RANK * 4) as u32, sk_q, 0.25, 0.0, true);
                self.push_splitk_reduce_mode(SplitKOut::F32, p_k, m, self.sc.kv_f32, HEAD_DIM as u32, (HEAD_DIM * 4) as u32, sk_k, 0.25, 0.0, false);
                self.push_rms_f32(m, self.sc.qr_f32, qnorm, self.sc.qr_f16, Q_LORA_RANK as u32, true);
                self.push_rms_f32(m, self.sc.kv_f32, kvnorm, kv_dst_va, HEAD_DIM as u32, false);
            } else {
                self.push_fp8(m, self.sc.norm_f16, wqa_w, wqa_s, self.sc.qr_f32, Q_LORA_RANK as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                self.push_fp8(m, self.sc.norm_f16, wkv_w, wkv_s, self.sc.kv_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_rms_f32(m, self.sc.qr_f32, qnorm, self.sc.qr_f16, Q_LORA_RANK as u32, true);
                self.push_rms_f32(m, self.sc.kv_f32, kvnorm, kv_dst_va, HEAD_DIM as u32, false);
            }
        }
        self.push_fp8(m, self.sc.qr_f16, wqb_w, wqb_s, self.sc.q_f32, h_loc * HEAD_DIM as u32, Q_LORA_RANK as u32, 1.0, 0.0, true);
        if !self.fused_ops {
            self.push_rope(m, kv_dst_va, cs_va, pos_ids_va, 1, HEAD_DIM as u32, 0, false);
        }
        // Fused `q_f32 -> q_f16 + forward RoPE` in ONE coalesced 0-divergence kernel (-40 launches + -40 WFI/step!)
        self.push_q_f32_to_f16_rope(m, self.sc.q_f32, self.sc.q_f16, cs_va, pos_ids_va, h_loc, HEAD_DIM as u32, true);
        if let Some(cb) = cont_batch {
            let t_d_comp = Instant::now();
            self.run_cont_batch_attn_kv_and_mla(
                layer_id, is_mtp, ratio, h_loc, ih_loc, cs_va, sink, comp_meta, idx_meta, cb,
            )?;
            if !is_mtp && self.dprof.enabled {
                self.dprof.attn_comp_us += t_d_comp.elapsed().as_secs_f64() * 1e6;
            }
        } else {
        // Zero-sync GPU scatter of `kv_f16[0..m]` into sliding-window ring (already fused when `fused_ops`!)
        if !self.fused_ops && !is_mtp && !read_only_probe && m > 1 {
            self.push_kv_scatter_ring(m, self.sc.kv_f16, self.kv.window_kv_va(layer_id), start_pos, false);
        }

        // (1b) Compressor + Indexer (for backbone layers with `compress_ratio > 0`)
        let t_d_comp = Instant::now();
        let (win_kv_va, cmp_kv_va, win_offset, topk_cols) = if is_mtp {
            let (didxs, stride) = build_dspark_chained_topk_idxs(
                start_pos,
                self.dspark_prefix,
                m.saturating_sub(self.dspark_prefix),
            );
            if layer_idx == 0 {
                self.push_ctrl_upload(CTRL_TOPK_OFF, topk_va, i32_bytes(&didxs), 512 * 1024, false)?;
            }
            (self.kv.window_kv_va(layer_id), self.sc.kv_f16, WINDOW_RING_CAP as u32, stride)
        } else if ratio == 0 {
            if layer_id == 0 {
                let mut widxs = if let Some(tm) = tree {
                    build_tree_window_topk_idxs(start_pos, &tm.parent, &tm.depth)
                } else {
                    build_window_topk_idxs(start_pos, m, true)
                };
                if let Some(cf_mask) = self.counterfactual_probe {
                    let prov = &self.slots[self.active_slot].provenance;
                    cf_mask.mask_window_topk_idxs(start_pos, m, WINDOW_RING_CAP, &mut widxs, prov);
                }
                self.push_ctrl_upload(CTRL_TOPK_OFF, topk_va, i32_bytes(&widxs), 512 * 1024, false)?;
            }
            (self.kv.window_kv_va(layer_id), 0u64, 0x7FFF_FFFFu32, WINDOW_SIZE)
        } else {
            let src_idx = layer_kv_source_idx(layer_id).unwrap();
            let base_cpos = start_pos / ratio;
            let new_clen = if let Some(tm) = tree {
                if ratio == 1 { start_pos + m } else { base_cpos + tm.r2_n_pairs }
            } else {
                (start_pos + m) / ratio
            };

            // If this layer owns compressed KV (`layers 2, 8, 14, 20`), compress & append new latents + index_k!
            // PR #51: Skipped completely when `read_only_probe == true` (`0 ULP` live KV preservation!).
            let is_tq_mode = self.tq_gpu.is_some();
            if !read_only_probe {
            if let Some((c_ratio, c_wkv, c_wgate, c_norm)) = comp_meta {
                let (_, _, _, i_wk, i_knorm) = idx_meta.unwrap();
                let wk_va = i_wk.unwrap();
                let knorm_va = i_knorm.unwrap();
                let (kv_st_va, sc_st_va) = self.kv.compressor_state_va(src_idx);
                let bank_cap = self.kv.compress_cap(src_idx);
                let mut tq_written: Option<(usize, usize, usize)> = None;
                let tq_direct_ok = |tq_opt: &Option<TqShardedIndexGpu>, end_c: usize| -> bool {
                    tq_opt.as_ref().map(|tq| tq.direct_vram_valid[src_idx] && end_c <= bank_cap).unwrap_or(false)
                };

                if m == 1 {
                    let pos = start_pos;
                    let cpos = pos / c_ratio;
                    let dst_slot = if !is_tq_mode || tq_direct_ok(&self.tq_gpu, cpos + 1) {
                        cpos
                    } else {
                        self.tq_flush_pending_ingest(src_idx)?;
                        if let Some(ref mut tq) = self.tq_gpu { tq.direct_vram_valid[src_idx] = false; }
                        0usize
                    };
                    let lat_ready = if c_ratio == 1 {
                        self.push_bf16(1, self.sc.norm_f16, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                        let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                        self.push_rms_f32(1, self.sc.comp_kv, c_norm, cmp_dst, HEAD_DIM as u32, true);
                        true
                    } else {
                        let slot = pos % 2;
                        let kv_dst = kv_st_va + (slot * HEAD_DIM * 4) as u64;
                        let sc_dst = sc_st_va + (slot * HEAD_DIM * 4) as u64;
                        self.push_bf16(1, self.sc.norm_f16, c_wkv, kv_dst, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                        if let Some(wg_va) = c_wgate {
                            self.push_bf16(1, self.sc.norm_f16, wg_va, sc_dst, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                        }
                        if slot == 1 {
                            let k_p2 = self.kb.compress_pool2.clone();
                            let mut pp = Vec::with_capacity(40);
                            pu64(&mut pp, kv_st_va);
                            pu64(&mut pp, kv_st_va + (HEAD_DIM * 4) as u64);
                            pu64(&mut pp, sc_st_va);
                            pu64(&mut pp, sc_st_va + (HEAD_DIM * 4) as u64);
                            pu64(&mut pp, self.sc.comp_pool);
                            self.cmd.push(&k_p2, (2, 1, 1), pp, true);
                            let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                            self.push_rms_f32(1, self.sc.comp_pool, c_norm, cmp_dst, HEAD_DIM as u32, true);
                            true
                        } else {
                            false
                        }
                    };
                    if lat_ready {
                        let rope_pos = ((cpos * c_ratio).saturating_sub(self.dyn_rope_base)) as u32;
                        self.push_ctrl_upload(CTRL_COMP_POS_OFF, comp_pos_va, u32_bytes(&[rope_pos]), 16 * 1024, false)?;
                        let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                        let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                        self.push_bf16(1, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                        self.push_rms_f32(1, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                        self.push_rope(1, cmp_dst, cs_va, comp_pos_va, 1, HEAD_DIM as u32, 0, false);
                        self.push_rope(1, ik_dst, cs_va, comp_pos_va, 1, INDEX_HEAD_DIM as u32, 0, true);
                        if is_tq_mode {
                            tq_written = Some((cpos, 1, dst_slot));
                        }
                    }
                } else if c_ratio == 1 {
                    let dst_slot = if !is_tq_mode || tq_direct_ok(&self.tq_gpu, start_pos + m) {
                        start_pos
                    } else {
                        self.tq_flush_pending_ingest(src_idx)?;
                        if let Some(ref mut tq) = self.tq_gpu { tq.direct_vram_valid[src_idx] = false; }
                        0usize
                    };
                    let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                    let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                    self.push_bf16(m, self.sc.norm_f16, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                    self.push_rms_f32(m, self.sc.comp_kv, c_norm, cmp_dst, HEAD_DIM as u32, true);
                    self.push_bf16(m, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                    self.push_rms_f32(m, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                    self.push_rope(m, cmp_dst, cs_va, pos_ids_va, 1, HEAD_DIM as u32, 0, false);
                    self.push_rope(m, ik_dst, cs_va, pos_ids_va, 1, INDEX_HEAD_DIM as u32, 0, true);
                    if is_tq_mode {
                        tq_written = Some((start_pos, m, dst_slot));
                    }
                } else {
                    self.push_bf16(m, self.sc.norm_f16, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                    if let Some(wg_va) = c_wgate {
                        self.push_bf16(m, self.sc.norm_f16, wg_va, self.sc.comp_sc, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                    }
                    let mut rope_pos_vec = [0u32; MAX_BATCH_M];
                    let mut first_cpos = 0usize;
                    let mut n_pairs = 0usize;
                    let k_p2 = self.kb.compress_pool2.clone();
                    for mi in 0..m {
                        let (pos, p_idx) = if let Some(tm) = tree {
                            (start_pos + tm.depth[mi], tm.parent[mi])
                        } else {
                            (start_pos + mi, if mi == 0 { -1i16 } else { (mi - 1) as i16 })
                        };
                        if pos % 2 == 1 {
                            if n_pairs == 0 {
                                first_cpos = if tree.is_some() { start_pos / 2 } else { pos / 2 };
                            }
                            let even_kv = if p_idx < 0 {
                                kv_st_va
                            } else {
                                self.sc.comp_kv + ((p_idx as usize) * HEAD_DIM * 4) as u64
                            };
                            let even_sc = if p_idx < 0 {
                                sc_st_va
                            } else {
                                self.sc.comp_sc + ((p_idx as usize) * HEAD_DIM * 4) as u64
                            };
                            let odd_kv = self.sc.comp_kv + (mi * HEAD_DIM * 4) as u64;
                            let odd_sc = self.sc.comp_sc + (mi * HEAD_DIM * 4) as u64;
                            let pool_dst = self.sc.comp_pool + (n_pairs * HEAD_DIM * 4) as u64;
                            let mut pp = Vec::with_capacity(40);
                            pu64(&mut pp, even_kv); pu64(&mut pp, odd_kv);
                            pu64(&mut pp, even_sc); pu64(&mut pp, odd_sc);
                            pu64(&mut pp, pool_dst);
                            self.cmd.push(&k_p2, (2, 1, 1), pp, n_pairs == 0);
                            rope_pos_vec[n_pairs] = (((pos / 2) * 2).saturating_sub(self.dyn_rope_base)) as u32;
                            n_pairs += 1;
                        }
                    }
                    if n_pairs > 0 {
                        self.push_ctrl_upload(CTRL_COMP_POS_OFF, comp_pos_va, u32_bytes(&rope_pos_vec[..n_pairs]), 16 * 1024, false)?;
                        let dst_slot = if !is_tq_mode || tq_direct_ok(&self.tq_gpu, first_cpos + n_pairs) {
                            first_cpos
                        } else {
                            self.tq_flush_pending_ingest(src_idx)?;
                            if let Some(ref mut tq) = self.tq_gpu { tq.direct_vram_valid[src_idx] = false; }
                            0usize
                        };
                        let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                        let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                        self.push_rms_f32(n_pairs, self.sc.comp_pool, c_norm, cmp_dst, HEAD_DIM as u32, true);
                        self.push_bf16(n_pairs, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                        self.push_rms_f32(n_pairs, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                        self.push_rope(n_pairs, cmp_dst, cs_va, comp_pos_va, 1, HEAD_DIM as u32, 0, false);
                        self.push_rope(n_pairs, ik_dst, cs_va, comp_pos_va, 1, INDEX_HEAD_DIM as u32, 0, true);
                        if is_tq_mode {
                            tq_written = Some((first_cpos, n_pairs, dst_slot));
                        }
                    }
                    // Zero-sync VRAM-to-VRAM history & odd-state copies inside the SAME GPU doorbell!
                    let mut first_cp = true;
                    if src_idx < 3 && (self.dspark.is_some() || tree.is_some()) {
                        let v4 = (m * HEAD_DIM / 4) as u32;
                        self.push_copy_f32_vec4(self.sc.comp_kv, self.sc.comp_hist_kv[src_idx], v4, first_cp);
                        first_cp = false;
                        self.push_copy_f32_vec4(self.sc.comp_sc, self.sc.comp_hist_sc[src_idx], v4, false);
                    }
                    if tree.is_none() && (start_pos + m) % 2 == 1 {
                        let last_off = ((m - 1) * HEAD_DIM * 4) as u64;
                        let v4 = (HEAD_DIM / 4) as u32;
                        self.push_copy_f32_vec4(self.sc.comp_kv + last_off, kv_st_va, v4, first_cp);
                        self.push_copy_f32_vec4(self.sc.comp_sc + last_off, sc_st_va, v4, false);
                    }
                }

                // TurboQuant 4M mode: lazily defer WHT/MXFP4 ingest while `direct_vram_valid` (`<= 16,384` slots)
                // so decode incurs ZERO `cmd.exec` flushes / D2H DMAs / barriers (`-1.7 ms/step`), while flushing
                // losslessly in ONE vectorized pass the moment context crosses `TQ_GPU_GATHER_SLOTS`!
                if let Some((first_cpos, n_new, vram_slot_base)) = tq_written {
                    let is_fp4_native = self.tq_gpu.as_ref().map(|tq| tq.fp4_native).unwrap_or(false);
                    let lazy_direct = !is_fp4_native
                        && self.tq_gpu.as_ref()
                            .map(|tq| tq.direct_vram_valid[src_idx] && first_cpos + n_new <= bank_cap)
                            .unwrap_or(false);
                    if lazy_direct {
                        if let Some(ref mut tq) = self.tq_gpu {
                            tq.logical_clen[src_idx] = tq.logical_clen[src_idx].max(first_cpos + n_new);
                        }
                    } else {
                        if !is_fp4_native {
                            self.cmd.exec(&mut self.dev)?;
                        }
                        self.tq_ingest_new_slots(src_idx, first_cpos, n_new, vram_slot_base)?;
                    }
                }
            }
            }

            // If this layer is an index source (`2, 8, 14, 20, 24, 28, 32, 36`), compute & publish `topk_idxs`!
            if let Some((iwqb_w, iwqb_s, iwp, _, _)) = idx_meta {
                let mut widxs = if let Some(tm) = tree {
                    build_tree_window_topk_idxs(start_pos, &tm.parent, &tm.depth)
                } else {
                    build_window_topk_idxs(start_pos, m, true)
                };
                if let Some(cf_mask) = self.counterfactual_probe {
                    let prov = &self.slots[self.active_slot].provenance;
                    cf_mask.mask_window_topk_idxs(start_pos, m, WINDOW_RING_CAP, &mut widxs, prov);
                }
                let c_topk = new_clen.min(INDEX_TOPK);
                let total_cols = ((WINDOW_SIZE + c_topk + 7) / 8) * 8;
                let mut combined = vec![-1i32; m * total_cols];
                for mi in 0..m {
                    combined[mi * total_cols..mi * total_cols + WINDOW_SIZE]
                        .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
                }

                let bank_cap_idx = self.kv.compress_cap(src_idx);
                let tq_fast_fp16_idx = is_tq_mode
                    && self.tq_gpu.as_ref().map(|tq| tq.direct_vram_valid[src_idx] && new_clen <= bank_cap_idx).unwrap_or(false)
                    && ih_loc == 8;
                if is_tq_mode && !tq_fast_fp16_idx {
                    // Zero-raw-FP16-KV 4M TurboQuant/FP4 path: coalesced GPU scan + concurrent S-slice Top-512!
                    self.tq_flush_pending_ingest(src_idx)?;
                    if new_clen > INDEX_TOPK {
                        self.push_fp8(m, self.sc.qr_f16, iwqb_w, iwqb_s, self.sc.idx_q_f32, ih_loc * INDEX_HEAD_DIM as u32, Q_LORA_RANK as u32, 1.0, 0.0, true);
                        let w_scale = (INDEX_HEAD_DIM as f32).powf(-0.5) * (N_INDEX_HEADS as f32).powf(-0.5);
                        self.push_bf16(m, self.sc.norm_f16, iwp, self.sc.idx_w_f32, ih_loc, HIDDEN_DIM as u32, w_scale, 0.0, false);
                        self.push_f32_to_f16(self.sc.idx_q_f32, self.sc.idx_q_f16, m_u32 * ih_loc * INDEX_HEAD_DIM as u32, true);
                        self.push_rope(m, self.sc.idx_q_f16, cs_va, pos_ids_va, ih_loc, INDEX_HEAD_DIM as u32, 0, true);
                        // PR #29 Pillar 2: stay queued (0 premature cmd.exec!) so `tq_index_and_gather`
                        // coalesces `idx_q_f16 + idx_w_f32` into ONE GPU doorbell & ONE AllGather!
                    }
                    let _ = self.tq_index_and_gather(src_idx, layer_id, start_pos, m, ratio, new_clen, &mut combined, total_cols, tree)?;
                    self.push_ctrl_upload(CTRL_TOPK_OFF, topk_va, i32_bytes(&combined), 512 * 1024, false)?;
                    self.shared_topk_cols = total_cols;
                } else {
                if new_clen > 0 && new_clen <= INDEX_TOPK {
                    if let Some(tm) = tree {
                        for mi in 0..m {
                            let mut col = WINDOW_SIZE;
                            for t in 0..base_cpos {
                                combined[mi * total_cols + col] = (WINDOW_RING_CAP + t) as i32;
                                col += 1;
                            }
                            for anc in tm.ancestors_of(mi) {
                                let slot_opt = if ratio == 1 {
                                    Some(base_cpos + anc)
                                } else {
                                    tm.r2_pair_idx[anc].map(|pidx| base_cpos + pidx)
                                };
                                if let Some(slot) = slot_opt {
                                    combined[mi * total_cols + col] = (WINDOW_RING_CAP + slot) as i32;
                                    col += 1;
                                }
                            }
                        }
                    } else {
                        let cf_mask = self.counterfactual_probe;
                        let prov = &self.slots[self.active_slot].provenance;
                        for mi in 0..m {
                            let reach = (start_pos + mi + 1) / ratio;
                            let mut col = WINDOW_SIZE;
                            for t in 0..reach.min(new_clen) {
                                if let Some(cmask) = cf_mask {
                                    if cmask.should_mask_compressed_slot(ratio, t, prov) {
                                        continue;
                                    }
                                }
                                combined[mi * total_cols + col] = (WINDOW_RING_CAP + t) as i32;
                                col += 1;
                            }
                        }
                    }
                    if layer_id == CANDIDATE_SOURCE_LAYER {
                        self.shared_candidates = vec![true; new_clen];
                    }
                } else if new_clen > INDEX_TOPK {
                    self.push_fp8(m, self.sc.qr_f16, iwqb_w, iwqb_s, self.sc.idx_q_f32, ih_loc * INDEX_HEAD_DIM as u32, Q_LORA_RANK as u32, 1.0, 0.0, true);
                    let w_scale = (INDEX_HEAD_DIM as f32).powf(-0.5) * (N_INDEX_HEADS as f32).powf(-0.5);
                    self.push_bf16(m, self.sc.norm_f16, iwp, self.sc.idx_w_f32, ih_loc, HIDDEN_DIM as u32, w_scale, 0.0, false);
                    self.push_f32_to_f16(self.sc.idx_q_f32, self.sc.idx_q_f16, m_u32 * ih_loc * INDEX_HEAD_DIM as u32, true);
                    self.push_rope(m, self.sc.idx_q_f16, cs_va, pos_ids_va, ih_loc, INDEX_HEAD_DIM as u32, 0, true);

                    let q_f32_cap_elems = MAX_BATCH_M * (h_loc as usize) * HEAD_DIM;
                    let safe_ar_elems = ROUTER_SYSMEM_OFF / 4; // 22 MiB strictly below 22..24 MiB control slots & 24 MiB ar_bytes!
                    let slice_max_m = plan_fp16_indexer_slice_m(
                        m,
                        new_clen,
                        q_f32_cap_elems,
                        safe_ar_elems,
                        ih_loc == 8,
                    );
                    if layer_id == CANDIDATE_SOURCE_LAYER && tree.is_some() {
                        self.shared_candidates = vec![true; new_clen];
                    }
                    let apply_cand = layer_id > CANDIDATE_SOURCE_LAYER && self.shared_candidates.len() == new_clen;
                    let cand_ptr = self.shared_candidates.as_ptr() as usize;
                    let cmb_ptr = combined.as_mut_ptr() as usize;
                    let tree_anc_slots: Vec<Vec<usize>> = if let Some(tm) = tree {
                        (0..m)
                            .map(|mi| {
                                tm.ancestors_of(mi)
                                    .into_iter()
                                    .filter_map(|anc| {
                                        if ratio == 1 {
                                            Some(base_cpos + anc)
                                        } else {
                                            tm.r2_pair_idx[anc].map(|pidx| base_cpos + pidx)
                                        }
                                    })
                                    .collect()
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let anc_ptr = tree_anc_slots.as_ptr() as usize;
                    let tree_depths: Vec<usize> = tree.map(|tm| tm.depth.clone()).unwrap_or_default();
                    let tdep_ptr = tree_depths.as_ptr() as usize;
                    let is_tree_idx = tree.is_some();
                    let recency_eps = self.dsa_recency_eps;
                    let cf_mask_opt = self.counterfactual_probe;

                    let mut im0 = 0usize;
                    while im0 < m {
                        let cm = (m - im0).min(slice_max_m);
                        let slice_elems = cm * new_clen;
                        if slice_elems > safe_ar_elems {
                            return Err(format!(
                                "FP16 indexer slice overflow: cm={cm} * new_clen={new_clen} ({slice_elems} f32s) > safe_ar_elems={safe_ar_elems}"
                            ));
                        }
                        let use_vram_idx_dma = slice_elems <= q_f32_cap_elems;
                        let idx_out_va = if use_vram_idx_dma { self.sc.q_f32 } else { self.ar_out_va };
                        let idx_q_va = self.sc.idx_q_f16 + (im0 * ih_loc as usize * INDEX_HEAD_DIM * 2) as u64;
                        let idx_w_va = self.sc.idx_w_f32 + (im0 * ih_loc as usize * 4) as u64;
                        if ih_loc == 8 {
                            // `HMMA.884` FP16 Tensor Core Indexer (~3× faster decode Attn at 16K+ FP16!)
                            let k_hm = self.kb.indexer_fp16_hmma.clone();
                            let mut pi = Vec::with_capacity(40);
                            pu64(&mut pi, idx_q_va);
                            pu64(&mut pi, self.kv.index_k_va(src_idx));
                            pu64(&mut pi, idx_w_va);
                            pu64(&mut pi, idx_out_va);
                            pu32(&mut pi, new_clen as u32);
                            pu32(&mut pi, cm as u32);
                            self.cmd.push(&k_hm, (((new_clen + 63) / 64) as u32, ((cm + 3) / 4) as u16, 1), pi, true);
                        } else {
                            let k_isc = self.kb.indexer_score.clone();
                            let mut pi = Vec::with_capacity(40);
                            pu64(&mut pi, idx_q_va);
                            pu64(&mut pi, self.kv.index_k_va(src_idx));
                            pu64(&mut pi, idx_w_va);
                            pu64(&mut pi, idx_out_va);
                            pu32(&mut pi, ih_loc);
                            pu32(&mut pi, new_clen as u32);
                            self.cmd.push(&k_isc, (((new_clen + 7) / 8) as u32, cm as u16, 1), pi, true);
                        }
                        self.cmd.exec(&mut self.dev)?;
                        if use_vram_idx_dma {
                            self.dev.dma_copy(self.ar_out_va, self.sc.q_f32, slice_elems * 4)?;
                        }

                        self.ar_sum(slice_elems);
                        let sc_ptr = self.dev.buf(self.ar_in_id).cpu_ptr as usize;
                        if layer_id == CANDIDATE_SOURCE_LAYER && !is_tree_idx && im0 + cm == m {
                            let last_reach = (start_pos + m) / ratio;
                            let last_row = unsafe {
                                std::slice::from_raw_parts((sc_ptr as *const f32).add((cm - 1) * new_clen), new_clen)
                            };
                            self.shared_candidates = select_candidate_blocks_cpu(
                                last_row,
                                last_reach,
                                CANDIDATE_TOPK_BLOCKS * self.candidate_mult,
                                CANDIDATE_BLOCK_SIZE,
                            );
                        }
                        let prov_ref = &self.slots[self.active_slot].provenance;
                        self.cpu_pool.parallel_for(self.rank, cm, 1, |lo, hi| {
                            for ri in lo..hi {
                                let mi = im0 + ri;
                                let eff_pos_mi = if is_tree_idx {
                                    start_pos + unsafe { *(tdep_ptr as *const usize).add(mi) }
                                } else {
                                    start_pos + mi
                                };
                                let reach = ((eff_pos_mi + 1) / ratio).min(new_clen);
                                let mut pairs: Vec<(usize, f32)> = if is_tree_idx {
                                    let row = unsafe {
                                        std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * new_clen), new_clen)
                                    };
                                    let anc_slots = unsafe { &*(anc_ptr as *const Vec<usize>).add(mi) };
                                    let mut p = Vec::with_capacity(base_cpos + anc_slots.len());
                                    if apply_cand {
                                        let cands = unsafe { std::slice::from_raw_parts(cand_ptr as *const bool, new_clen) };
                                        for t in 0..base_cpos {
                                            p.push((t, if cands[t] { apply_dsa_recency_bias(row[t], t, reach, recency_eps) } else { f32::NEG_INFINITY }));
                                        }
                                        for &slot in anc_slots {
                                            p.push((slot, if cands[slot] { apply_dsa_recency_bias(row[slot], slot, reach, recency_eps) } else { f32::NEG_INFINITY }));
                                        }
                                    } else {
                                        for t in 0..base_cpos {
                                            p.push((t, apply_dsa_recency_bias(row[t], t, reach, recency_eps)));
                                        }
                                        for &slot in anc_slots {
                                            p.push((slot, apply_dsa_recency_bias(row[slot], slot, reach, recency_eps)));
                                        }
                                    }
                                    p
                                } else {
                                    let row = unsafe {
                                        std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * new_clen), reach)
                                    };
                                    if apply_cand {
                                        let cands = unsafe { std::slice::from_raw_parts(cand_ptr as *const bool, new_clen) };
                                        row.iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(t, _)| !cf_mask_opt.is_some_and(|cm| cm.should_mask_compressed_slot(ratio, t, prov_ref)))
                                            .map(|(t, v)| (t, if cands[t] { apply_dsa_recency_bias(v, t, reach, recency_eps) } else { f32::NEG_INFINITY }))
                                            .collect()
                                    } else {
                                        row.iter()
                                            .copied()
                                            .enumerate()
                                            .filter(|&(t, _)| !cf_mask_opt.is_some_and(|cm| cm.should_mask_compressed_slot(ratio, t, prov_ref)))
                                            .map(|(t, v)| (t, apply_dsa_recency_bias(v, t, reach, recency_eps)))
                                            .collect()
                                    }
                                };
                                if pairs.len() > INDEX_TOPK {
                                    pairs.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                    });
                                    pairs.truncate(INDEX_TOPK);
                                }
                                let mut top: Vec<usize> = pairs.iter().map(|&(t, _)| t).collect();
                                top.sort_unstable();
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut((cmb_ptr as *mut i32).add(mi * total_cols), total_cols)
                                };
                                for (slot_i, &t) in top.iter().enumerate() {
                                    dst[WINDOW_SIZE + slot_i] = (WINDOW_RING_CAP + t) as i32;
                                }
                            }
                        });
                        // PR #49: Observe-only Rank-0 DSA Top-512 attribution on FP16 non-TQ decode path (`0 ULP` read-only!).
                        // Must run on slice `im0 == 0` while `sc_ptr` holds row 0!
                        if im0 == 0
                            && self.rank == 0
                            && m > 0
                            && self.shield_telemetry_enabled
                            && self.slots[self.active_slot].provenance.has_tool_tokens()
                        {
                            let reach0 = ((start_pos + 1) / ratio).min(new_clen);
                            let row0 = unsafe {
                                std::slice::from_raw_parts(sc_ptr as *const f32, reach0)
                            };
                            self.shield_dsa_scratch.clear();
                            let row_cmb = &combined[WINDOW_SIZE..total_cols];
                            for &enc_idx in row_cmb {
                                if enc_idx < WINDOW_RING_CAP as i32 {
                                    continue;
                                }
                                let slot = (enc_idx as usize) - WINDOW_RING_CAP;
                                if slot < reach0 {
                                    self.shield_dsa_scratch.push((slot, row0[slot]));
                                }
                            }
                            let prov = &self.slots[self.active_slot].provenance;
                            self.shield_telemetry.observe_dsa_topk(
                                layer_id,
                                ratio,
                                reach0,
                                &self.shield_dsa_scratch,
                                prov,
                            );
                        }
                        im0 += cm;
                    }
                }
                // When `new_clen <= INDEX_TOPK`, layers 2/8/14 (r=2) share IDENTICAL topk_idxs (upload only on L2!),
                // and layers 20/24/28/32/36 (r=1) share IDENTICAL topk_idxs (upload only on L20!) — 2 DMAs/tok total!
                let need_upload = new_clen > INDEX_TOPK || layer_id == 2 || layer_id == 20;
                if need_upload {
                    self.push_ctrl_upload(CTRL_TOPK_OFF, topk_va, i32_bytes(&combined), 512 * 1024, false)?;
                }
                self.shared_topk_cols = total_cols;
                }
            }
            (self.kv.window_kv_va(layer_id), self.kv.compress_kv_va(src_idx), WINDOW_RING_CAP as u32, self.shared_topk_cols)
        };
        if !is_mtp && self.dprof.enabled {
            self.dprof.attn_comp_us += t_d_comp.elapsed().as_secs_f64() * 1e6;
        }

        // (1c) MLA Sparse Attention (`HMMA.884` Split-KV FlashMLA for decode `m < 64`, single-pass FlashMLA for prefill!)
        let (cmp_kv_va_use, cmp_kv_s_va) = if !is_mtp && ratio > 0 {
            if let Some(ref tq) = self.tq_gpu {
                if tq.fp4_native {
                    let s_idx = layer_kv_source_idx(layer_id).unwrap();
                    (tq.fp4_kv_q_va[s_idx], Some(tq.fp4_kv_s_va[s_idx]))
                } else {
                    (cmp_kv_va, None)
                }
            } else {
                (cmp_kv_va, None)
            }
        } else {
            (cmp_kv_va, None)
        };
        self.push_mla_attn(
            self.sc.q_f16, win_kv_va, self.sc.o_f16, sink, topk_va,
            h_loc, topk_cols, m, win_offset, cmp_kv_va_use, cmp_kv_s_va, true,
        );
        }

        // Inverse RoPE on O
        self.push_rope(m, self.sc.o_f16, cs_va, pos_ids_va, h_loc, HEAD_DIM as u32, 1, true);

        // Grouped wo_a (`g_loc` groups: 2 at TP=4, 8 at TP=1).
        // - `M >= 64`: 2D pack -> `HMMA.884` Tensor Core `fp8_hmma64` -> 2D unpack (zero syncs!)
        // - `M ∈ 2..=6`: strided batched FP8 GEMV reading each weight matrix ONCE for all `m` tokens!
        if m == 1 {
            for g in 0..g_loc {
                let x_va = self.sc.o_f16 + (g * 4096 * 2) as u64;
                let w_va = woa_w + (g * O_LORA_RANK * 4096) as u64;
                let s_va = woa_s + (g * (O_LORA_RANK / 32) * (4096 / 32)) as u64;
                let y_va = self.sc.olora_f32 + (g * O_LORA_RANK * 4) as u64;
                self.push_fp8(1, x_va, w_va, s_va, y_va, O_LORA_RANK as u32, 4096, 1.0, 0.0, g == 0);
            }
        } else if m >= 64 && m % 64 == 0 {
            let grp_x_bytes = (m * 4096 * 2) as u64;
            let grp_y_bytes = (m * O_LORA_RANK * 4) as u64;
            for g in 0..g_loc {
                let x_va = self.sc.o_f16 + (g * 4096 * 2) as u64;
                self.push_copy_2d_u32(x_va, self.sc.q_f16 + (g as u64) * grp_x_bytes, (g_loc * 2048) as u32, 2048, 2048, m_u32, g == 0);
            }
            for g in 0..g_loc {
                let w_va = woa_w + (g * O_LORA_RANK * 4096) as u64;
                let s_va = woa_s + (g * (O_LORA_RANK / 32) * (4096 / 32)) as u64;
                self.push_fp8(m, self.sc.q_f16 + (g as u64) * grp_x_bytes, w_va, s_va, self.sc.q_f32 + (g as u64) * grp_y_bytes, O_LORA_RANK as u32, 4096, 1.0, 0.0, g == 0);
            }
            for g in 0..g_loc {
                let y_va = self.sc.olora_f32 + (g * O_LORA_RANK * 4) as u64;
                self.push_copy_2d_u32(self.sc.q_f32 + (g as u64) * grp_y_bytes, y_va, O_LORA_RANK as u32, (g_loc * O_LORA_RANK) as u32, O_LORA_RANK as u32, m_u32, g == 0);
            }
        } else if (4..=32).contains(&m) && g_loc <= 4 && Self::choose_hmma16_split_k_fp8(m, O_LORA_RANK as u32, 4096) > 1 {
            // Concurrent Split-K `wo_a` groups + fused `splitk_reduce_f16` DIRECTLY into `olora_f16`
            // (eliminates 40 `f32_to_f16` launches + 80 WFI barriers/step!)
            let sk = Self::choose_hmma16_split_k_fp8(m, O_LORA_RANK as u32, 4096);
            let x_stride = (g_loc * 4096 * 2) as u32;
            let y_f32_stride = (g_loc * O_LORA_RANK * 4) as u32;
            let y_f16_stride = (g_loc * O_LORA_RANK * 2) as u32;
            let mut parts = [0u64; 4];
            for g in 0..g_loc {
                let x_va = self.sc.o_f16 + (g * 4096 * 2) as u64;
                let w_va = woa_w + (g * O_LORA_RANK * 4096) as u64;
                let s_va = woa_s + (g * (O_LORA_RANK / 32) * (4096 / 32)) as u64;
                parts[g] = self.push_fp8_strided_sk_phase1(m, x_va, w_va, s_va, O_LORA_RANK as u32, 4096, x_stride, y_f32_stride, sk, g == 0);
            }
            for g in 0..g_loc {
                let y_f16_va = self.sc.olora_f16 + (g * O_LORA_RANK * 2) as u64;
                self.push_splitk_reduce_mode(SplitKOut::F16, parts[g], m, y_f16_va, O_LORA_RANK as u32, y_f16_stride, sk, 0.25, 0.0, g == 0);
            }
        } else {
            let x_stride = (g_loc * 4096 * 2) as u32;
            let y_stride = (g_loc * O_LORA_RANK * 4) as u32;
            for g in 0..g_loc {
                let x_va = self.sc.o_f16 + (g * 4096 * 2) as u64;
                let w_va = woa_w + (g * O_LORA_RANK * 4096) as u64;
                let s_va = woa_s + (g * (O_LORA_RANK / 32) * (4096 / 32)) as u64;
                let y_va = self.sc.olora_f32 + (g * O_LORA_RANK * 4) as u64;
                self.push_fp8_strided(m, x_va, w_va, s_va, y_va, O_LORA_RANK as u32, 4096, x_stride, y_stride, 1.0, 0.0, g == 0);
            }
            let olora_k_tmp = (g_loc * O_LORA_RANK) as u32;
            self.push_f32_to_f16(self.sc.olora_f32, self.sc.olora_f16, m_u32 * olora_k_tmp, true);
        }
        let olora_k = (g_loc * O_LORA_RANK) as u32;
        if m == 1 || (m >= 64 && m % 64 == 0) {
            self.push_f32_to_f16(self.sc.olora_f32, self.sc.olora_f16, m_u32 * olora_k, true);
        }

        // RowParallel `wo_b`:
        // - Decode `M ∈ 4..=16` (`bf16_ar_direct` + `sk > 1`): fused `splitk_reduce_bf16` DIRECTLY into `ar_out_va` (-40 launches/step!)
        // - Other Decode `M ∈ 2..64` (no ablation): `wo_b -> sub_f32` + `f32_to_bf16_pack -> ar_out_va`
        // - Prefill `M >= 64` (no ablation): VRAM `o_f16` + burst DMA BF16 AR
        // - `M == 1` or ablation: fused FP32 `copy_f32_vec4` -> `ar_out_va`
        let eff_ablate = if is_mtp { None } else { ablate_scale };
        let has_ablate = !is_mtp && self.has_any_ablate(eff_ablate);
        let layer_focus = !is_mtp && self.layer_focus_active(layer_id);
        let layer_countersteer = !is_mtp
            && cont_batch.is_none()
            && self.layer_countersteer_active_for_range(layer_id, start_pos, m);
        let use_bf16_ar = m >= 2 && !has_ablate && !layer_focus && !layer_countersteer;
        let bf16_ar_direct = use_bf16_ar && m < 64;
        let use_p2p_attn = self.p2p.is_some() && bf16_ar_direct && m <= 32;
        let use_gpu_ar_attn = self.gpu_ar.is_some()
            && !has_ablate
            && !layer_focus
            && !layer_countersteer
            && m <= self.gpu_ar_attn_max_m
            && !use_p2p_attn;
        let wob_sk = if bf16_ar_direct && (4..=32).contains(&m) && olora_k % 64 == 0 {
            Self::choose_hmma16_split_k_fp8(m, HIDDEN_DIM as u32, olora_k)
        } else {
            1
        };
        let can_fuse_ar4_hc = self.turbo_flags.fused_kernels
            && self.fused_ops
            && self.tp == 4
            && use_gpu_ar_attn
            && !has_ablate
            && !layer_focus
            && !layer_countersteer
            && (is_mtp || self.deferred_promo.is_none())
            && HIDDEN_DIM == 5120;
        let mut fused_ar4_args: Option<(u32, usize, bool, Option<u64>)> = None;
        let mut attn_sub_va = if bf16_ar_direct || !use_bf16_ar { self.ar_in_va } else { self.sc.o_f16 };
        if bf16_ar_direct {
            let (gpu_attn_seq, gpu_attn_slot) = if use_gpu_ar_attn {
                self.gpu_ar.as_mut().unwrap().next_attn_epoch()
            } else {
                (0, 0)
            };
            let attn_out_dst = if use_p2p_attn {
                self.p2p.as_ref().unwrap().src_va
            } else if use_gpu_ar_attn {
                self.gpu_ar.as_ref().unwrap().attn_src_va(self.rank, gpu_attn_slot)
            } else {
                self.ar_out_va
            };
            let mut local_bf16_self_va: Option<u64> = None;
            if wob_sk > 1 {
                let p_wob = self.push_fp8_sk_phase1(m, self.sc.olora_f16, wob_w, wob_s, HIDDEN_DIM as u32, olora_k, wob_sk, true);
                self.push_splitk_reduce_mode(SplitKOut::BF16, p_wob, m, attn_out_dst, HIDDEN_DIM as u32, (HIDDEN_DIM * 2) as u32, wob_sk, 0.25, 0.0, true);
            } else if (4..=32).contains(&m) && Self::use_fp8_16128(HIDDEN_DIM as u32, olora_k) {
                // PR #26: Direct BF16 `16x16x128` -> VRAM `o_f16` (13.8us PG500 / 10.3us V100S)
                // + 128B full-TLP `STG.E.128` copy to PCIe sysmem (4.5-6.0us) = ~19us vs 27.4us old!
                let k_bf = self.kb.fp8_hmma16x16x128_bf16.clone();
                let mut pb = Vec::with_capacity(52);
                pu64(&mut pb, self.sc.olora_f16); pu64(&mut pb, wob_w); pu64(&mut pb, wob_s); pu64(&mut pb, self.sc.o_f16);
                pu32(&mut pb, HIDDEN_DIM as u32); pu32(&mut pb, olora_k); pf32(&mut pb, 1.0); pf32(&mut pb, 0.0);
                pu32(&mut pb, m as u32);
                self.cmd.push(&k_bf, ((HIDDEN_DIM / 16) as u32, ((m + 15) / 16) as u16, 1), pb, true);
                self.push_copy_f32_vec4(self.sc.o_f16, attn_out_dst, (m * HIDDEN_DIM * 2 / 16) as u32, true);
                local_bf16_self_va = Some(self.sc.o_f16);
            } else {
                self.push_fp8(m, self.sc.olora_f16, wob_w, wob_s, self.sc.sub_f32, HIDDEN_DIM as u32, olora_k, 1.0, 0.0, true);
                self.push_f32_to_bf16_pack(self.sc.sub_f32, attn_out_dst, (m * HIDDEN_DIM / 4) as u32, true);
            }
            if use_p2p_attn {
                // Zero-CPU PCIe BAR1 P2P AllReduce stays inside `self.cmd` -> fuses straight into Post-HC + FFN-Gate + TopK!
                attn_sub_va = self.run_p2p_bf16_ar(m * HIDDEN_DIM, true, is_mtp)?;
            } else if use_gpu_ar_attn {
                if can_fuse_ar4_hc {
                    // Track 9: defer AR4 + hc_post + hc_pre_rms_f16 into ONE single-pass kernel (3 -> 1 launches!).
                    fused_ar4_args = Some((gpu_attn_seq, gpu_attn_slot, true, local_bf16_self_va));
                } else {
                    // PR #36 Pillar 1: Zero-Host GPU-Resident BF16 AllReduce fuses straight into Post-HC + Gate + Sh13!
                    attn_sub_va = self.append_gpu_ar_attn_steps(
                        gpu_attn_seq,
                        gpu_attn_slot,
                        m * HIDDEN_DIM,
                        true,
                        local_bf16_self_va,
                    );
                    if !is_mtp && self.deferred_promo.is_some() {
                        let _ = self.cmd.kick_async(&mut self.dev)?;
                        self.run_deferred_promo(weights)?;
                    }
                }
            } else {
                if !is_mtp && self.deferred_promo.is_some() {
                    let attn_sem = self.cmd.kick_async(&mut self.dev)?;
                    self.run_deferred_promo(weights)?;
                    if let Some(sem) = attn_sem {
                        self.dev.compute_wait(sem)?;
                    }
                } else {
                    self.cmd.exec(&mut self.dev)?;
                }
                let t_d_ar = Instant::now();
                self.ar_sum_bf16(m * HIDDEN_DIM);
                if !is_mtp && self.dprof.enabled {
                    self.dprof.attn_ar_us += t_d_ar.elapsed().as_secs_f64() * 1e6;
                }
            }
        } else if use_bf16_ar {
            self.push_fp8(m, self.sc.olora_f16, wob_w, wob_s, self.sc.sub_f32, HIDDEN_DIM as u32, olora_k, 1.0, 0.0, true);
            self.push_f32_to_bf16_pack(self.sc.sub_f32, self.sc.o_f16, (m * HIDDEN_DIM / 4) as u32, true);
            self.cmd.exec(&mut self.dev)?;
            self.dev.dma_copy(self.ar_out_va, self.sc.o_f16, m * HIDDEN_DIM * 2)?;
            self.ar_sum_bf16(m * HIDDEN_DIM);
            self.dev.dma_copy(self.sc.o_f16, self.ar_in_va, m * HIDDEN_DIM * 2)?;
        } else if use_gpu_ar_attn {
            // PR #36 Pillar 1: Zero-Host GPU-Resident FP32 AllReduce (`M == 1`!) fuses straight into Post-HC + Gate + Sh13!
            let (gpu_attn_seq, gpu_attn_slot) = self.gpu_ar.as_mut().unwrap().next_attn_epoch();
            let attn_out_dst = self.gpu_ar.as_ref().unwrap().attn_src_va(self.rank, gpu_attn_slot);
            self.push_fp8(m, self.sc.olora_f16, wob_w, wob_s, self.sc.sub_f32, HIDDEN_DIM as u32, olora_k, 1.0, 0.0, true);
            self.push_copy_f32_vec4(self.sc.sub_f32, attn_out_dst, (m * HIDDEN_DIM / 4) as u32, true);
            if can_fuse_ar4_hc {
                // Track 9: defer AR4 + hc_post + hc_pre_rms_f16 into ONE single-pass kernel (3 -> 1 launches!).
                fused_ar4_args = Some((gpu_attn_seq, gpu_attn_slot, false, Some(self.sc.sub_f32)));
            } else {
                attn_sub_va = self.append_gpu_ar_attn_steps(
                    gpu_attn_seq,
                    gpu_attn_slot,
                    m * HIDDEN_DIM,
                    false,
                    Some(self.sc.sub_f32),
                );
                if !is_mtp && self.deferred_promo.is_some() {
                    let _ = self.cmd.kick_async(&mut self.dev)?;
                    self.run_deferred_promo(weights)?;
                }
            }
        } else {
            self.push_fp8(m, self.sc.olora_f16, wob_w, wob_s, self.sc.sub_f32, HIDDEN_DIM as u32, olora_k, 1.0, 0.0, true);
            self.push_copy_f32_vec4(self.sc.sub_f32, self.ar_out_va, (m * HIDDEN_DIM / 4) as u32, true);
            if !is_mtp && self.deferred_promo.is_some() {
                let attn_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = attn_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            // One-Shot Zero-NCCL AllReduce (`~5 µs` across 4× Volta!) + optional refusal ablation / Focus steering (attn output ONLY)
            let t_d_ar = Instant::now();
            self.ar_sum_ablate_focus(
                m * HIDDEN_DIM,
                m,
                eff_ablate,
                if is_mtp { None } else { Some(layer_id) },
            );
            if layer_countersteer {
                self.apply_countersteer_inplace_on_ar_in(layer_id, start_pos, m);
            }
            if !is_mtp && self.dprof.enabled {
                self.dprof.attn_ar_us += t_d_ar.elapsed().as_secs_f64() * 1e6;
            }
        }
        if !is_mtp {
            self.t_attn_us += t_blk_attn.elapsed().as_secs_f64() * 1e6;
        }
        let t_blk_moe = Instant::now();

        // ------------------------------------------------------------------
        // 2. Post-Attn HC -> FFN HC -> ffn_norm -> Router Gate + Shared w1/w3 (concurrent!)
        // ------------------------------------------------------------------
        let can_fuse_hc_post_pre = self.turbo_flags.fused_kernels
            && self.fused_ops
            && HIDDEN_DIM == 5120;
        let did_fused_hc_post_pre = if let Some((gpu_attn_seq, gpu_attn_slot, is_bf16, local_self_va)) =
            fused_ar4_args
        {
            self.push_ds4_fused_ar4_hc_post_pre_rms_f16(
                gpu_attn_seq,
                gpu_attn_slot,
                m,
                is_bf16,
                local_self_va,
                self.sc.hc_x,
                self.sc.attn_post,
                self.sc.attn_comb,
                self.sc.attn_pre,
                self.sc.hc_x2,
                fnorm,
                self.sc.norm_f16,
            );
            true
        } else if can_fuse_hc_post_pre {
            self.push_ds4_fused_hc_post_pre_rms_f16(
                m,
                attn_sub_va,
                self.sc.hc_x,
                self.sc.attn_post,
                self.sc.attn_comb,
                self.sc.attn_pre,
                self.sc.hc_x2,
                fnorm,
                self.sc.norm_f16,
                use_bf16_ar,
                true,
            );
            true
        } else {
            if use_bf16_ar {
                let k_hcb = self.kb.hc_post_bf16.clone();
                let sub_va = attn_sub_va;
                let mut p = Vec::with_capacity(44);
                pu64(&mut p, sub_va); pu64(&mut p, self.sc.hc_x); pu64(&mut p, self.sc.attn_post);
                pu64(&mut p, self.sc.attn_comb); pu64(&mut p, self.sc.hc_x2); pu32(&mut p, HIDDEN_DIM as u32);
                self.cmd.push(&k_hcb, ((HIDDEN_DIM / 1024) as u32, m as u16, 1), p, true);
            } else {
                let k_hcp = self.kb.hc_post.clone();
                let mut p = Vec::with_capacity(44);
                pu64(&mut p, attn_sub_va); pu64(&mut p, self.sc.hc_x); pu64(&mut p, self.sc.attn_post);
                pu64(&mut p, self.sc.attn_comb); pu64(&mut p, self.sc.hc_x2); pu32(&mut p, HIDDEN_DIM as u32);
                self.cmd.push(&k_hcp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
            }
            false
        };

        let n_exp = if is_mtp { DSPARK_EXPERTS } else { N_ROUTED_EXPERTS };
        let top_k = if is_mtp { DSPARK_TOP_K } else { TOP_K };
        let eids_sys_va = self.ar_out_va + ROUTER_SYSMEM_OFF as u64;
        let rw_sys_va = self.ar_out_va + (ROUTER_SYSMEM_OFF + ROUTER_RW_DELTA) as u64;
        let sk_gate = if (4..=32).contains(&m) { Self::choose_hmma16_split_k(m, n_exp as u32, HIDDEN_DIM as u32) } else { 1 };
        let sk_sh13 = if (4..=32).contains(&m) { Self::choose_hmma16_split_k_fp8(m, 2 * sh_loc, HIDDEN_DIM as u32) } else { 1 };
        let use_cpu_cold = !is_mtp && self.cpu_cold_moe && m <= 32;
        let mtp_has_cold = is_mtp && self.dspark.as_ref().map_or(false, |ds| ds.has_cold_ram());
        let need_norm_sysmem = use_cpu_cold || mtp_has_cold;
        let use_exact_moe = self.exact_moe && !self.is_iq2 && !is_mtp && m <= EXACT_MOE_MAX_M && self.experts.is_2bit();
        // PR #36 Pillar 2: Zero-Host GPU-Resident 2-Stage `BinnedAcc16` + CPU-as-5th-Rank MoE AllReduce
        // (opt-in `VOLTA_GPU_AR_MOE=1`: default OFF on PCIe Gen3 `z8` where Xeon L3 AVX-512 `SocketBinnedPreSlab`
        // beats PCIe Gen3 for 16 B/elem `BinnedAcc16`, while Attention `2 B/elem` GPU-AR stays ON by default!).
        let use_gpu_ar_bfp64 = self.gpu_ar.is_some()
            && self.gpu_ar_bfp64_moe_on
            && !is_mtp
            && use_exact_moe
            && !has_ablate
            && !layer_focus
            && m <= EXACT_MOE_MAX_M;
        let use_gpu_ar_moe = use_gpu_ar_bfp64
            || (self.gpu_ar.is_some()
                && self.gpu_ar_moe_on
                && !is_mtp
                && use_exact_moe
                && !has_ablate
                && !layer_focus
                && m <= EXACT_MOE_MAX_M);
        let (gpu_moe_seq, gpu_moe_slot) = if use_gpu_ar_moe {
            self.gpu_ar.as_mut().unwrap().next_moe_epoch()
        } else {
            (0, 0)
        };
        let moe_b16_dst = if use_gpu_ar_moe {
            self.gpu_ar.as_ref().unwrap().moe_gpu_va(self.rank, gpu_moe_slot)
        } else {
            self.ar_out_va
        };
        let mut gpu_ar_moe_out_va: u64 = 0;
        let do_lookahead = !is_mtp
            && self.staging_prefetch_on
            && self.exact_moe
            && self.experts.is_2bit()
            && m <= EXACT_MOE_MAX_M
            && self.fused_ops
            && layer_id + 1 < self.num_layers;
        // PR #26 Pillar 3B: On-GPU `Gate T[epoch mod 2]` + mid-stream `SemRelease` + fixed-grid MoE (-40 gate flushes/step)!
        // - Native `MXFP4` (`use_exact_moe`): active for `M == 1` (`max_act=6`, single `g1` grid -> +4..6% win; for `M>=2`,
        //   CPU-packed tight `n_g1/n_g2/n_g4/n_active` avoids empty fixed-grid CTAs & unskipped `act_split` rows!).
        // - `Q2` (`self.is_iq2`): active for `M ∈ 1..=6` (no `act_split`, 75-96% VRAM hit -> `gpu_tail <= 0.08 ms`!).
        let use_gpu_route = !is_mtp
            && cont_batch.is_none()
            && self.gpu_route_on
            && self.fused_ops
            && !do_lookahead
            && self.ram_skip_w == 0.0
            && use_cpu_cold
            && top_k <= 6
            && ((use_exact_moe && m == 1 && (self.moe_inter_loc & 63) == 0)
                || (self.is_iq2 && m <= 6))
            && self.deferred_promo.is_none()
            && self.p2p.is_none()
            && eff_ablate.is_none();
        let (gate_eids_va, gate_rw_va) = if use_gpu_route {
            (self.sc.eids_out, self.sc.rw_out)
        } else {
            (eids_sys_va, rw_sys_va)
        };
        let pred_l1_gate = if do_lookahead {
            let l1 = &self.layers[layer_id + 1];
            Some((l1.gate_w, l1.gate_b))
        } else {
            None
        };
        // In `TP=4` (`4.33 MiB = 0.38 ms` DMA < 1 layer), `L+1` alone finishes in 1 layer -> skip `L+2` gate to halve lookahead cost!
        let pred_l2_gate = if do_lookahead && !self.mxfp4_tp && layer_id + 2 < self.num_layers {
            let l2 = &self.layers[layer_id + 2];
            Some((l2.gate_w, l2.gate_b))
        } else {
            None
        };
        let pred1_eids_va = self.ar_out_va + PRED_L1_SYSMEM_OFF as u64;
        let pred1_rw_va = self.ar_out_va + (PRED_L1_SYSMEM_OFF + ROUTER_RW_DELTA) as u64;
        let pred2_eids_va = self.ar_out_va + PRED_L2_SYSMEM_OFF as u64;
        let pred2_rw_va = self.ar_out_va + (PRED_L2_SYSMEM_OFF + ROUTER_RW_DELTA) as u64;
        if self.fused_ops {
            // PR #19/24 3-Wave Fused MoE Gate + Zero-Sync 2-Layer Lookahead Gate (l+1, l+2):
            //   Wave 1: `hc_mixes_proj || hc_pre_rms_f16`
            //   Wave 2: `hc_mixes_sinkhorn || gate_w[l] || sh13[l] || [gate_w[l+1]] || [gate_w[l+2]] || [copy_norm_sysmem]`
            //   Wave 3: `gate_topk[l] || swiglu_f16[l] || [gate_topk[l+1]] || [gate_topk[l+2]]` -> `cmd.exec()`!
            self.push_hc_mixes_proj(m, self.sc.hc_x2, hc_ffn, true);
            if !did_fused_hc_post_pre {
                self.push_hc_pre_rms_f16(m, self.sc.hc_x2, self.sc.attn_pre, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, false);
            }
            self.push_hc_mixes_sinkhorn(m, hc_fsc, hc_fbs, self.sc.ffn_pre, self.sc.ffn_post, self.sc.ffn_comb, true);
            if need_norm_sysmem {
                let norm_vec4s = (m * HIDDEN_DIM * 2 / 16) as u32;
                self.push_copy_f32_vec4(self.sc.norm_f16, self.ar_out_va + NORM_SYSMEM_OFF as u64, norm_vec4s, false);
            }
            if sk_gate > 1 && sk_sh13 > 1 {
                let p_gate = self.push_bf16_sk_phase1(m, self.sc.norm_f16, gate_w, n_exp as u32, HIDDEN_DIM as u32, sk_gate, false);
                let p_sh13 = self.push_fp8_sk_phase1(m, self.sc.norm_f16, sh1_w, sh1_s, 2 * sh_loc, HIDDEN_DIM as u32, sk_sh13, false);
                let p_pred1 = pred_l1_gate.map(|(gw1, _)| {
                    self.push_bf16_sk_phase1(m, self.sc.norm_f16, gw1, n_exp as u32, HIDDEN_DIM as u32, sk_gate, false)
                });
                let p_pred2 = pred_l2_gate.map(|(gw2, _)| {
                    self.push_bf16_sk_phase1(m, self.sc.norm_f16, gw2, n_exp as u32, HIDDEN_DIM as u32, sk_gate, false)
                });

                let k_gt = self.kb.splitk_reduce_gate_topk.clone();
                let mut pg = Vec::with_capacity(56);
                pu64(&mut pg, p_gate);
                pu64(&mut pg, gate_b);
                pu64(&mut pg, gate_eids_va);
                pu64(&mut pg, gate_rw_va);
                pu32(&mut pg, n_exp as u32);
                pu32(&mut pg, top_k as u32);
                pf32(&mut pg, 1.0);
                pf32(&mut pg, 1.5);
                pu32(&mut pg, (m * n_exp * 4) as u32);
                pu32(&mut pg, sk_gate);
                self.cmd.push(&k_gt, (m_u32, 1, 1), pg, true);

                let k_sw = self.kb.splitk_reduce_swiglu_f16.clone();
                let mut ps = Vec::with_capacity(40);
                pu64(&mut ps, p_sh13);
                pu64(&mut ps, self.sc.sh_h);
                pu32(&mut ps, sh_loc);
                pu32(&mut ps, (m as u32) * 2 * sh_loc * 4);
                pu32(&mut ps, sk_sh13);
                pf32(&mut ps, 0.25);
                pf32(&mut ps, 10.0);
                pf32(&mut ps, -10.0);
                self.cmd.push(&k_sw, ((sh_loc + 255) / 256, m as u16, 1), ps, false);

                if let (Some(pp1), Some((_, gb1))) = (p_pred1, pred_l1_gate) {
                    let mut pg1 = Vec::with_capacity(56);
                    pu64(&mut pg1, pp1);
                    pu64(&mut pg1, gb1);
                    pu64(&mut pg1, pred1_eids_va);
                    pu64(&mut pg1, pred1_rw_va);
                    pu32(&mut pg1, n_exp as u32);
                    pu32(&mut pg1, top_k as u32);
                    pf32(&mut pg1, 1.0);
                    pf32(&mut pg1, 1.5);
                    pu32(&mut pg1, (m * n_exp * 4) as u32);
                    pu32(&mut pg1, sk_gate);
                    self.cmd.push(&k_gt, (m_u32, 1, 1), pg1, false);
                }
                if let (Some(pp2), Some((_, gb2))) = (p_pred2, pred_l2_gate) {
                    let mut pg2 = Vec::with_capacity(56);
                    pu64(&mut pg2, pp2);
                    pu64(&mut pg2, gb2);
                    pu64(&mut pg2, pred2_eids_va);
                    pu64(&mut pg2, pred2_rw_va);
                    pu32(&mut pg2, n_exp as u32);
                    pu32(&mut pg2, top_k as u32);
                    pf32(&mut pg2, 1.0);
                    pf32(&mut pg2, 1.5);
                    pu32(&mut pg2, (m * n_exp * 4) as u32);
                    pu32(&mut pg2, sk_gate);
                    self.cmd.push(&k_gt, (m_u32, 1, 1), pg2, false);
                }
            } else if m == 1 && (n_exp % 32 == 0) && (HIDDEN_DIM % 64 == 0) {
                // PR #26 M=1 Fast Gate + Fused `sh13` GEMV (`-11.2 us/layer = -0.45 ms/step` at M=1,
                // AND bit-exact `M=1 == M=6` router gate via identical `bf16_hmma16_sk` + `splitk_reduce_gate_topk`!):
                let sk_g1 = Self::choose_hmma16_split_k(1, n_exp as u32, HIDDEN_DIM as u32).max(1);
                let p_gate = self.push_bf16_sk_phase1(1, self.sc.norm_f16, gate_w, n_exp as u32, HIDDEN_DIM as u32, sk_g1, false);
                self.push_fp8(1, self.sc.norm_f16, sh1_w, sh1_s, self.sc.sh_g, 2 * sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);
                let p_pred1 = pred_l1_gate.map(|(gw1, _)| {
                    self.push_bf16_sk_phase1(1, self.sc.norm_f16, gw1, n_exp as u32, HIDDEN_DIM as u32, sk_g1, false)
                });
                let p_pred2 = pred_l2_gate.map(|(gw2, _)| {
                    self.push_bf16_sk_phase1(1, self.sc.norm_f16, gw2, n_exp as u32, HIDDEN_DIM as u32, sk_g1, false)
                });

                let k_gt = self.kb.splitk_reduce_gate_topk.clone();
                let mut pg = Vec::with_capacity(56);
                pu64(&mut pg, p_gate);
                pu64(&mut pg, gate_b);
                pu64(&mut pg, gate_eids_va);
                pu64(&mut pg, gate_rw_va);
                pu32(&mut pg, n_exp as u32);
                pu32(&mut pg, top_k as u32);
                pf32(&mut pg, 1.0);
                pf32(&mut pg, 1.5);
                pu32(&mut pg, (n_exp * 4) as u32);
                pu32(&mut pg, sk_g1);
                self.cmd.push(&k_gt, (1, 1, 1), pg, true);

                let k_sw = self.kb.swiglu_clamp_interleaved.clone();
                let mut ps = Vec::with_capacity(28);
                pu64(&mut ps, self.sc.sh_g); pu64(&mut ps, self.sc.sh_h);
                pu32(&mut ps, sh_loc); pf32(&mut ps, 10.0); pf32(&mut ps, -10.0);
                self.cmd.push(&k_sw, ((sh_loc + 255) / 256, 1, 1), ps, false);

                if let (Some(pp1), Some((_, gb1))) = (p_pred1, pred_l1_gate) {
                    let mut pg1 = Vec::with_capacity(56);
                    pu64(&mut pg1, pp1); pu64(&mut pg1, gb1);
                    pu64(&mut pg1, pred1_eids_va); pu64(&mut pg1, pred1_rw_va);
                    pu32(&mut pg1, n_exp as u32); pu32(&mut pg1, top_k as u32);
                    pf32(&mut pg1, 1.0); pf32(&mut pg1, 1.5);
                    pu32(&mut pg1, (n_exp * 4) as u32); pu32(&mut pg1, sk_g1);
                    self.cmd.push(&k_gt, (1, 1, 1), pg1, false);
                }
                if let (Some(pp2), Some((_, gb2))) = (p_pred2, pred_l2_gate) {
                    let mut pg2 = Vec::with_capacity(56);
                    pu64(&mut pg2, pp2); pu64(&mut pg2, gb2);
                    pu64(&mut pg2, pred2_eids_va); pu64(&mut pg2, pred2_rw_va);
                    pu32(&mut pg2, n_exp as u32); pu32(&mut pg2, top_k as u32);
                    pf32(&mut pg2, 1.0); pf32(&mut pg2, 1.5);
                    pu32(&mut pg2, (n_exp * 4) as u32); pu32(&mut pg2, sk_g1);
                    self.cmd.push(&k_gt, (1, 1, 1), pg2, false);
                }
            } else {
                self.push_bf16(m, self.sc.norm_f16, gate_w, self.sc.logits_gate, n_exp as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_fp8(m, self.sc.norm_f16, sh1_w, sh1_s, self.sc.sh_g, sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_fp8(m, self.sc.norm_f16, sh3_w, sh3_s, self.sc.sh_u, sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);
                let pred1_lg = self.sc.moe_y_tmp;
                let pred2_lg = self.sc.moe_y_tmp + 65_536;
                if let Some((gw1, _)) = pred_l1_gate {
                    self.push_bf16(m, self.sc.norm_f16, gw1, pred1_lg, n_exp as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                }
                if let Some((gw2, _)) = pred_l2_gate {
                    self.push_bf16(m, self.sc.norm_f16, gw2, pred2_lg, n_exp as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                }

                let k_gt = self.kb.moe_gate_topk.clone();
                let mut pg = Vec::with_capacity(48);
                pu64(&mut pg, self.sc.logits_gate);
                pu64(&mut pg, gate_b);
                pu64(&mut pg, gate_eids_va);
                pu64(&mut pg, gate_rw_va);
                pu32(&mut pg, n_exp as u32);
                pu32(&mut pg, top_k as u32);
                pf32(&mut pg, 1.0);
                pf32(&mut pg, 1.5);
                self.cmd.push(&k_gt, (m_u32, 1, 1), pg, true);

                let k_sw = self.kb.swiglu_clamp.clone();
                let mut ps = Vec::with_capacity(36);
                pu64(&mut ps, self.sc.sh_g); pu64(&mut ps, self.sc.sh_u); pu64(&mut ps, self.sc.sh_h);
                pu32(&mut ps, m_u32 * sh_loc); pf32(&mut ps, 10.0); pf32(&mut ps, -10.0);
                self.cmd.push(&k_sw, ((m_u32 * sh_loc + 255) / 256, 1, 1), ps, false);

                if let Some((_, gb1)) = pred_l1_gate {
                    let mut pg1 = Vec::with_capacity(48);
                    pu64(&mut pg1, pred1_lg);
                    pu64(&mut pg1, gb1);
                    pu64(&mut pg1, pred1_eids_va);
                    pu64(&mut pg1, pred1_rw_va);
                    pu32(&mut pg1, n_exp as u32);
                    pu32(&mut pg1, top_k as u32);
                    pf32(&mut pg1, 1.0);
                    pf32(&mut pg1, 1.5);
                    self.cmd.push(&k_gt, (m_u32, 1, 1), pg1, false);
                }
                if let Some((_, gb2)) = pred_l2_gate {
                    let mut pg2 = Vec::with_capacity(48);
                    pu64(&mut pg2, pred2_lg);
                    pu64(&mut pg2, gb2);
                    pu64(&mut pg2, pred2_eids_va);
                    pu64(&mut pg2, pred2_rw_va);
                    pu32(&mut pg2, n_exp as u32);
                    pu32(&mut pg2, top_k as u32);
                    pf32(&mut pg2, 1.0);
                    pf32(&mut pg2, 1.5);
                    self.cmd.push(&k_gt, (m_u32, 1, 1), pg2, false);
                }
            }
        } else {
            self.push_hc_mixes_proj(m, self.sc.hc_x2, hc_ffn, true);

            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x2); pu64(&mut p, self.sc.attn_pre); pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, false);

            self.push_hc_mixes_sinkhorn(m, hc_fsc, hc_fbs, self.sc.ffn_pre, self.sc.ffn_post, self.sc.ffn_comb, true);
            self.push_rms_f32(m, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, false);

            if sk_gate > 1 && sk_sh13 > 1 {
                let p_gate = self.push_bf16_sk_phase1(m, self.sc.norm_f16, gate_w, n_exp as u32, HIDDEN_DIM as u32, sk_gate, true);
                let p_sh13 = self.push_fp8_sk_phase1(m, self.sc.norm_f16, sh1_w, sh1_s, 2 * sh_loc, HIDDEN_DIM as u32, sk_sh13, false);
                self.push_splitk_reduce_mode(SplitKOut::F32, p_gate, m, self.sc.logits_gate, n_exp as u32, (n_exp * 4) as u32, sk_gate, 1.0, 0.0, true);
                self.push_splitk_reduce_mode(SplitKOut::F32, p_sh13, m, self.sc.sh_g, 2 * sh_loc, 2 * sh_loc * 4, sk_sh13, 0.25, 0.0, false);

                let k_gt = self.kb.moe_gate_topk.clone();
                let mut pg = Vec::with_capacity(48);
                pu64(&mut pg, self.sc.logits_gate);
                pu64(&mut pg, gate_b);
                pu64(&mut pg, gate_eids_va);
                pu64(&mut pg, gate_rw_va);
                pu32(&mut pg, n_exp as u32);
                pu32(&mut pg, top_k as u32);
                pf32(&mut pg, 1.0);
                pf32(&mut pg, 1.5);
                self.cmd.push(&k_gt, (m_u32, 1, 1), pg, true);

                let k_sw = self.kb.swiglu_clamp_interleaved.clone();
                let mut ps = Vec::with_capacity(28);
                pu64(&mut ps, self.sc.sh_g); pu64(&mut ps, self.sc.sh_h);
                pu32(&mut ps, sh_loc); pf32(&mut ps, 10.0); pf32(&mut ps, -10.0);
                self.cmd.push(&k_sw, ((sh_loc + 255) / 256, m as u16, 1), ps, false);
            } else {
                self.push_bf16(m, self.sc.norm_f16, gate_w, self.sc.logits_gate, n_exp as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                self.push_fp8(m, self.sc.norm_f16, sh1_w, sh1_s, self.sc.sh_g, sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_fp8(m, self.sc.norm_f16, sh3_w, sh3_s, self.sc.sh_u, sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);

                let k_gt = self.kb.moe_gate_topk.clone();
                let mut pg = Vec::with_capacity(48);
                pu64(&mut pg, self.sc.logits_gate);
                pu64(&mut pg, gate_b);
                pu64(&mut pg, gate_eids_va);
                pu64(&mut pg, gate_rw_va);
                pu32(&mut pg, n_exp as u32);
                pu32(&mut pg, top_k as u32);
                pf32(&mut pg, 1.0);
                pf32(&mut pg, 1.5);
                self.cmd.push(&k_gt, (m_u32, 1, 1), pg, true);

                let k_sw = self.kb.swiglu_clamp.clone();
                let mut ps = Vec::with_capacity(36);
                pu64(&mut ps, self.sc.sh_g); pu64(&mut ps, self.sc.sh_u); pu64(&mut ps, self.sc.sh_h);
                pu32(&mut ps, m_u32 * sh_loc); pf32(&mut ps, 10.0); pf32(&mut ps, -10.0);
                self.cmd.push(&k_sw, ((m_u32 * sh_loc + 255) / 256, 1, 1), ps, false);
            }
            if need_norm_sysmem {
                let norm_vec4s = (m * HIDDEN_DIM * 2 / 16) as u32;
                self.push_copy_f32_vec4(self.sc.norm_f16, self.ar_out_va + NORM_SYSMEM_OFF as u64, norm_vec4s, false);
            }
        }

        let pre_kicked_gpu_sem: Option<u32> = if use_gpu_route {
            // PR #26 Pillar 3B: On-GPU route packer -> mid-stream `SemRelease` -> fixed-grid `sh_w2 + MoE` -> ONE `kick_async`!
            let k_rp = if use_exact_moe {
                self.kb.gpu_route_pack_exact.clone()
            } else {
                self.kb.gpu_route_pack_iq2.clone()
            };
            let tbl_layer_va = self.sc.gpu_slot_tbl[self.gpu_slot_epoch]
                + (layer_id * N_ROUTED_EXPERTS * 4) as u64;
            let mut prp = Vec::with_capacity(56);
            pu64(&mut prp, self.sc.eids_out);
            pu64(&mut prp, self.sc.rw_out);
            pu64(&mut prp, tbl_layer_va);
            pu64(&mut prp, self.sc.slot_eids_rw);
            pu64(&mut prp, eids_sys_va);
            pu64(&mut prp, rw_sys_va);
            pu32(&mut prp, m as u32);
            pu32(&mut prp, top_k as u32);
            self.cmd.push(&k_rp, (1, 1, 1), prp, true);

            self.gate_sem_seq = self.gate_sem_seq.wrapping_add(1).max(1);
            let want_gate_seq = self.gate_sem_seq;
            self.cmd.push_sys_membar();
            self.cmd.push_sem_release(self.ar_out_va + GATE_SEM_SYSMEM_OFF as u64, want_gate_seq);
            self.cmd.push_invalidate_l1();

            // Wave 5: `sh_w2` + Fixed-Grid MoE queued in the EXACT SAME pushbuffer (0 host sync between Gate & MoE!)
            if use_exact_moe {
                let (base_w1, base_s1, base_w3, base_s3, base_w2, base_s2, lay, slot_meta_va) = {
                    let p2 = self.experts.as_2bit();
                    (p2.w1_va, p2.s1_va, p2.w3_va, p2.s3_va, p2.w2_va, p2.s2_va, p2.layout, p2.slot_meta_va)
                };
                let inter_loc = lay.inter_loc;
                self.push_fp8(m, self.sc.sh_h, sh2_w, sh2_s, self.sc.sub_f32, HIDDEN_DIM as u32, sh_loc, 1.0, 0.0, false);

                let k_s1 = self.kb.act_split_p4_i8_f16.clone();
                let mut ps1 = Vec::with_capacity(56);
                pu64(&mut ps1, self.sc.norm_f16);
                pu64(&mut ps1, self.sc.exact_x_planes);
                pu64(&mut ps1, self.sc.exact_qexp_x);
                pu64(&mut ps1, self.sc.exact_spcnt_x);
                pu64(&mut ps1, self.sc.exact_sp_x);
                pu32(&mut ps1, HIDDEN_DIM as u32);
                pu32(&mut ps1, HIDDEN_DIM as u32);
                pu32(&mut ps1, HIDDEN_DIM as u32);
                self.cmd.push(&k_s1, (m as u32, 1, 1), ps1, false);

                let max_act = (m * top_k) as u16;
                if m == 1 {
                    let k_g1 = self.kb.exmoe_idp4a_w13_g1.clone();
                    let mut pw13 = Vec::with_capacity(108);
                    pu64(&mut pw13, self.sc.exact_x_planes);
                    pu64(&mut pw13, base_w1); pu64(&mut pw13, base_s1);
                    pu64(&mut pw13, base_w3); pu64(&mut pw13, base_s3);
                    pu64(&mut pw13, self.sc.exact_i64_a);
                    pu64(&mut pw13, self.sc.exact_i64_b);
                    pu64(&mut pw13, self.sc.slot_eids_rw + GPU_ROUTE_EXACT_OFF_G1 as u64);
                    pu32(&mut pw13, inter_loc as u32);
                    pu32(&mut pw13, HIDDEN_DIM as u32);
                    pu32(&mut pw13, lay.w1_bytes as u32);
                    pu32(&mut pw13, lay.s1_bytes as u32);
                    pu32(&mut pw13, lay.s1_row_stride as u32);
                    pu32(&mut pw13, HIDDEN_DIM as u32);
                    pu64(&mut pw13, self.sc.exact_spcnt_x);
                    pu64(&mut pw13, self.sc.exact_sp_x);
                    pu32(&mut pw13, HIDDEN_DIM as u32);
                    self.cmd.push(&k_g1, ((inter_loc / 16) as u32, max_act, 2), pw13, true);
                } else {
                    let max_g2 = ((m * top_k) / 2) as u16;
                    let max_g4 = ((m * top_k) / 3) as u16;
                    let mut w13_first = true;
                    for &(n_b, off_b, ref kb_k) in &[
                        (max_act, GPU_ROUTE_EXACT_OFF_G1, self.kb.exmoe_idp4a_w13_g1.clone()),
                        (max_g2,  GPU_ROUTE_EXACT_OFF_G2, self.kb.exmoe_idp4a_w13_g2.clone()),
                        (max_g4,  GPU_ROUTE_EXACT_OFF_G4, self.kb.exmoe_idp4a_w13_g4.clone()),
                    ] {
                        if n_b == 0 { continue; }
                        let mut pw13 = Vec::with_capacity(108);
                        pu64(&mut pw13, self.sc.exact_x_planes);
                        pu64(&mut pw13, base_w1); pu64(&mut pw13, base_s1);
                        pu64(&mut pw13, base_w3); pu64(&mut pw13, base_s3);
                        pu64(&mut pw13, self.sc.exact_i64_a);
                        pu64(&mut pw13, self.sc.exact_i64_b);
                        pu64(&mut pw13, self.sc.slot_eids_rw + off_b as u64);
                        pu32(&mut pw13, inter_loc as u32);
                        pu32(&mut pw13, HIDDEN_DIM as u32);
                        pu32(&mut pw13, lay.w1_bytes as u32);
                        pu32(&mut pw13, lay.s1_bytes as u32);
                        pu32(&mut pw13, lay.s1_row_stride as u32);
                        pu32(&mut pw13, HIDDEN_DIM as u32);
                        pu64(&mut pw13, self.sc.exact_spcnt_x);
                        pu64(&mut pw13, self.sc.exact_sp_x);
                        pu32(&mut pw13, HIDDEN_DIM as u32);
                        self.cmd.push(kb_k, ((inter_loc / 16) as u32, n_b, 2), pw13, w13_first);
                        w13_first = false;
                    }
                }

                let k_esw = self.kb.exact_moe_p4_swiglu.clone();
                let mut pesw = Vec::with_capacity(80);
                pu64(&mut pesw, self.sc.exact_i64_a);
                pu64(&mut pesw, self.sc.exact_i64_b);
                pu64(&mut pesw, self.sc.norm_f16);
                pu64(&mut pesw, self.sc.exact_qexp_x);
                pu64(&mut pesw, self.sc.moe_h);
                pu64(&mut pesw, self.kb.silu_lut_va);
                pu64(&mut pesw, self.sc.slot_eids_rw + GPU_ROUTE_EXACT_OFF_SW as u64);
                pu64(&mut pesw, slot_meta_va);
                pu32(&mut pesw, inter_loc as u32);
                pu32(&mut pesw, HIDDEN_DIM as u32);
                pf32(&mut pesw, 10.0);
                pf32(&mut pesw, -10.0);
                self.cmd.push(&k_esw, (((inter_loc + 63) / 64) as u32, max_act, 1), pesw, true);

                if m == 1 {
                    let k_s2 = self.kb.act_split_p4_i8_bf16.clone();
                    let mut ps2 = Vec::with_capacity(56);
                    pu64(&mut ps2, self.sc.moe_h);
                    pu64(&mut ps2, self.sc.exact_h_planes);
                    pu64(&mut ps2, self.sc.exact_qexp_h);
                    pu64(&mut ps2, self.sc.exact_spcnt_h);
                    pu64(&mut ps2, self.sc.exact_sp_h);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    self.cmd.push(&k_s2, (max_act as u32, 1, 1), ps2, true);

                    let k_w2 = self.kb.exmoe_idp4a_w2_g1.clone();
                    let mut pw2 = Vec::with_capacity(64);
                    pu64(&mut pw2, self.sc.exact_h_planes);
                    pu64(&mut pw2, base_w2); pu64(&mut pw2, base_s2);
                    pu64(&mut pw2, self.sc.exact_i64_a);
                    pu64(&mut pw2, self.sc.slot_eids_rw + GPU_ROUTE_EXACT_OFF_G1 as u64);
                    pu32(&mut pw2, HIDDEN_DIM as u32);
                    pu32(&mut pw2, inter_loc as u32);
                    pu32(&mut pw2, lay.w2_bytes as u32);
                    pu32(&mut pw2, lay.s2_bytes as u32);
                    pu32(&mut pw2, lay.s2_row_stride as u32);
                    pu32(&mut pw2, inter_loc as u32);
                    self.cmd.push(&k_w2, ((HIDDEN_DIM / 16) as u32, max_act, 1), pw2, true);
                } else {
                    let k_s2 = self.kb.act_split_p4_bf16.clone();
                    let mut ps2 = Vec::with_capacity(56);
                    pu64(&mut ps2, self.sc.moe_h);
                    pu64(&mut ps2, self.sc.exact_h_planes);
                    pu64(&mut ps2, self.sc.exact_qexp_h);
                    pu64(&mut ps2, self.sc.exact_spcnt_h);
                    pu64(&mut ps2, self.sc.exact_sp_h);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    self.cmd.push(&k_s2, (max_act as u32, 1, 1), ps2, true);

                    let k_w2 = self.kb.exact_moe_hmma_p4_w2_hmma.clone();
                    let mut pw2 = Vec::with_capacity(64);
                    pu64(&mut pw2, self.sc.exact_h_planes);
                    pu64(&mut pw2, base_w2); pu64(&mut pw2, base_s2);
                    pu64(&mut pw2, self.sc.exact_i64_a);
                    pu64(&mut pw2, self.sc.slot_eids_rw + GPU_ROUTE_EXACT_OFF_ALL as u64);
                    pu32(&mut pw2, HIDDEN_DIM as u32);
                    pu32(&mut pw2, inter_loc as u32);
                    pu32(&mut pw2, lay.w2_bytes as u32);
                    pu32(&mut pw2, lay.s2_bytes as u32);
                    pu32(&mut pw2, lay.s2_row_stride as u32);
                    pu32(&mut pw2, inter_loc as u32);
                    self.cmd.push(&k_w2, ((HIDDEN_DIM / 32) as u32, max_act, 1), pw2, true);
                }

                let k_edn = self.kb.exact_moe_p4_dn_reduce_b16_hmma.clone();
                let mut pedn = Vec::with_capacity(124);
                pu64(&mut pedn, self.sc.sub_f32);
                pu64(&mut pedn, self.sc.exact_i64_a);
                pu64(&mut pedn, base_w2); pu64(&mut pedn, base_s2);
                pu64(&mut pedn, self.sc.moe_h);
                pu64(&mut pedn, self.sc.exact_qexp_h);
                pu64(&mut pedn, self.sc.exact_spcnt_h);
                pu64(&mut pedn, self.sc.exact_sp_h);
                pu64(&mut pedn, self.sc.slot_eids_rw + GPU_ROUTE_EXACT_OFF_DN as u64);
                pu64(&mut pedn, self.sc.slot_eids_rw + GPU_ROUTE_EXACT_OFF_KL as u64);
                pu64(&mut pedn, slot_meta_va);
                pu64(&mut pedn, moe_b16_dst);
                pu32(&mut pedn, HIDDEN_DIM as u32);
                pu32(&mut pedn, inter_loc as u32);
                pu32(&mut pedn, top_k as u32);
                pu32(&mut pedn, lay.w2_bytes as u32);
                pu32(&mut pedn, lay.s2_bytes as u32);
                pu32(&mut pedn, lay.s2_row_stride as u32);
                pu32(&mut pedn, inter_loc as u32);
                self.cmd.push(&k_edn, ((HIDDEN_DIM / 256) as u32, m as u16, 1), pedn, true);
                if use_gpu_ar_bfp64 {
                    gpu_ar_moe_out_va = self.append_gpu_ar_bfp64_early_moe_steps(gpu_moe_seq, gpu_moe_slot, m, use_bf16_ar);
                } else if use_gpu_ar_moe {
                    gpu_ar_moe_out_va = self.append_gpu_ar_moe_steps(gpu_moe_seq, gpu_moe_slot, m, use_bf16_ar);
                }
            } else {
                // `self.is_iq2`: fixed-grid IQ2_XXS MoE (`M == 1` or `M ∈ 2..=6`)
                let (base_w1, base_w3, base_w2) = match &self.experts {
                    ExpertPoolKind::Legacy(pl) => (pl.w1_va, pl.w3_va, pl.w2_va),
                    _ => unreachable!("is_iq2 requires Legacy expert pool"),
                };
                self.push_fp8(m, self.sc.sh_h, sh2_w, sh2_s, self.sc.sub_f32, HIDDEN_DIM as u32, sh_loc, 1.0, 0.0, false);
                if m == 1 {
                    let k_msw = self.kb.iq2_moe_sw_m1.clone();
                    let mut pm = Vec::with_capacity(72);
                    pu64(&mut pm, self.sc.norm_f16);
                    pu64(&mut pm, base_w1);
                    pu64(&mut pm, base_w3);
                    pu64(&mut pm, self.sc.moe_h);
                    pu64(&mut pm, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_M1_OFF_EIDS as u64);
                    pu64(&mut pm, self.kb.iq2_lut_va);
                    pu32(&mut pm, MOE_INTER as u32);
                    pu32(&mut pm, HIDDEN_DIM as u32);
                    pu32(&mut pm, EXP_IQ2_W_BYTES as u32);
                    pf32(&mut pm, 10.0);
                    pf32(&mut pm, -10.0);
                    self.cmd.push(&k_msw, ((MOE_INTER / 4) as u32, top_k as u16, 1), pm, false);

                    let k_mdn = self.kb.iq2_moe_dn_add_m1.clone();
                    let mut pd = Vec::with_capacity(64);
                    pu64(&mut pd, self.sc.moe_h);
                    pu64(&mut pd, base_w2);
                    pu64(&mut pd, self.sc.sub_f32);
                    pu64(&mut pd, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_M1_OFF_EIDS as u64);
                    pu64(&mut pd, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_M1_OFF_RW as u64);
                    pu64(&mut pd, self.kb.iq2_lut_va);
                    pu32(&mut pd, HIDDEN_DIM as u32);
                    pu32(&mut pd, MOE_INTER as u32);
                    pu32(&mut pd, EXP_IQ2_W_BYTES as u32);
                    pu32(&mut pd, u32::MAX); // dynamic k_loc from `[P_EIDS + 512]`
                    self.cmd.push(&k_mdn, ((HIDDEN_DIM / 4) as u32, 1, 1), pd, true);
                    self.push_copy_f32_vec4(self.sc.sub_f32, self.ar_out_va, (HIDDEN_DIM / 4) as u32, true);
                } else {
                    let g_ind1 = (m * top_k).min(16) as u16;
                    let g_ind2 = ((m * top_k) / 2).min(8) as u16;
                    let g_hmma = if m <= 2 {
                        0u16
                    } else {
                        ((m * top_k).saturating_sub(16)).max((m * top_k) / 3).min(20) as u16
                    };

                    let k_sw1 = self.kb.iq2_moe_sw_ind[0].clone();
                    let mut pm1 = Vec::with_capacity(72);
                    pu64(&mut pm1, self.sc.norm_f16);
                    pu64(&mut pm1, base_w1);
                    pu64(&mut pm1, base_w3);
                    pu64(&mut pm1, self.sc.moe_h);
                    pu64(&mut pm1, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_IND1 as u64);
                    pu64(&mut pm1, self.kb.iq2_lut_va);
                    pu32(&mut pm1, MOE_INTER as u32);
                    pu32(&mut pm1, HIDDEN_DIM as u32);
                    pu32(&mut pm1, EXP_IQ2_W_BYTES as u32);
                    pf32(&mut pm1, 10.0);
                    pf32(&mut pm1, -10.0);
                    self.cmd.push(&k_sw1, ((MOE_INTER / 4) as u32, g_ind1, 1), pm1, false);

                    let k_sw2 = self.kb.iq2_moe_sw_ind[1].clone();
                    let mut pm2 = Vec::with_capacity(72);
                    pu64(&mut pm2, self.sc.norm_f16);
                    pu64(&mut pm2, base_w1);
                    pu64(&mut pm2, base_w3);
                    pu64(&mut pm2, self.sc.moe_h);
                    pu64(&mut pm2, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_IND2 as u64);
                    pu64(&mut pm2, self.kb.iq2_lut_va);
                    pu32(&mut pm2, MOE_INTER as u32);
                    pu32(&mut pm2, HIDDEN_DIM as u32);
                    pu32(&mut pm2, EXP_IQ2_W_BYTES as u32);
                    pf32(&mut pm2, 10.0);
                    pf32(&mut pm2, -10.0);
                    self.cmd.push(&k_sw2, ((MOE_INTER / 4) as u32, g_ind2, 1), pm2, false);

                    if g_hmma > 0 {
                        let k_swh = self.kb.iq2_moe_sw_hmma16.clone();
                        let mut pmh = Vec::with_capacity(72);
                        pu64(&mut pmh, self.sc.norm_f16);
                        pu64(&mut pmh, base_w1);
                        pu64(&mut pmh, base_w3);
                        pu64(&mut pmh, self.sc.moe_h);
                        pu64(&mut pmh, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_HMMA as u64);
                        pu64(&mut pmh, self.kb.iq2_lut_va);
                        pu32(&mut pmh, MOE_INTER as u32);
                        pu32(&mut pmh, HIDDEN_DIM as u32);
                        pu32(&mut pmh, EXP_IQ2_W_BYTES as u32);
                        pf32(&mut pmh, 10.0);
                        pf32(&mut pmh, -10.0);
                        self.cmd.push(&k_swh, ((MOE_INTER / 16) as u32, g_hmma, 1), pmh, false);
                    }

                    let k_dn1 = self.kb.iq2_moe_dn_ind[0].clone();
                    let mut pd1 = Vec::with_capacity(52);
                    pu64(&mut pd1, self.sc.moe_h);
                    pu64(&mut pd1, base_w2);
                    pu64(&mut pd1, self.sc.moe_y_tmp);
                    pu64(&mut pd1, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_IND1 as u64);
                    pu64(&mut pd1, self.kb.iq2_lut_va);
                    pu32(&mut pd1, HIDDEN_DIM as u32);
                    pu32(&mut pd1, MOE_INTER as u32);
                    pu32(&mut pd1, EXP_IQ2_W_BYTES as u32);
                    self.cmd.push(&k_dn1, ((HIDDEN_DIM / 4) as u32, g_ind1, 1), pd1, true);

                    let k_dn2 = self.kb.iq2_moe_dn_ind[1].clone();
                    let mut pd2 = Vec::with_capacity(52);
                    pu64(&mut pd2, self.sc.moe_h);
                    pu64(&mut pd2, base_w2);
                    pu64(&mut pd2, self.sc.moe_y_tmp);
                    pu64(&mut pd2, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_IND2 as u64);
                    pu64(&mut pd2, self.kb.iq2_lut_va);
                    pu32(&mut pd2, HIDDEN_DIM as u32);
                    pu32(&mut pd2, MOE_INTER as u32);
                    pu32(&mut pd2, EXP_IQ2_W_BYTES as u32);
                    self.cmd.push(&k_dn2, ((HIDDEN_DIM / 4) as u32, g_ind2, 1), pd2, false);

                    if g_hmma > 0 {
                        let k_dnh = self.kb.iq2_moe_dn_hmma16.clone();
                        let mut pdh = Vec::with_capacity(52);
                        pu64(&mut pdh, self.sc.moe_h);
                        pu64(&mut pdh, base_w2);
                        pu64(&mut pdh, self.sc.moe_y_tmp);
                        pu64(&mut pdh, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_HMMA as u64);
                        pu64(&mut pdh, self.kb.iq2_lut_va);
                        pu32(&mut pdh, HIDDEN_DIM as u32);
                        pu32(&mut pdh, MOE_INTER as u32);
                        pu32(&mut pdh, EXP_IQ2_W_BYTES as u32);
                        self.cmd.push(&k_dnh, ((HIDDEN_DIM / 32) as u32, g_hmma, 1), pdh, false);
                    }

                    if bf16_ar_direct {
                        let k_red = self.kb.moe_reduce_add_bf16.clone();
                        let mut pr = Vec::with_capacity(40);
                        pu64(&mut pr, self.sc.sub_f32);
                        pu64(&mut pr, self.sc.moe_y_tmp);
                        pu64(&mut pr, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_KL as u64);
                        pu64(&mut pr, self.ar_out_va);
                        pu32(&mut pr, (HIDDEN_DIM / 4) as u32);
                        pu32(&mut pr, top_k as u32);
                        self.cmd.push(&k_red, (((HIDDEN_DIM / 4 + 255) / 256) as u32, m as u16, 1), pr, true);
                    } else {
                        let k_red = self.kb.moe_reduce_add.clone();
                        let mut pr = Vec::with_capacity(32);
                        pu64(&mut pr, self.sc.sub_f32);
                        pu64(&mut pr, self.sc.moe_y_tmp);
                        pu64(&mut pr, self.sc.slot_eids_rw + GPU_ROUTE_IQ2_OFF_KL as u64);
                        pu32(&mut pr, HIDDEN_DIM as u32);
                        pu32(&mut pr, top_k as u32);
                        self.cmd.push(&k_red, ((HIDDEN_DIM / 256) as u32, m as u16, 1), pr, true);
                        if use_bf16_ar {
                            self.push_f32_to_bf16_pack(self.sc.sub_f32, self.sc.o_f16, (m * HIDDEN_DIM / 4) as u32, true);
                        } else {
                            self.push_copy_f32_vec4(self.sc.sub_f32, self.ar_out_va, (m * HIDDEN_DIM / 4) as u32, true);
                        }
                    }
                }
            }

            if self.dprof.enabled {
                self.dprof.moe_launches += self.cmd.op_count as u64;
            }
            let sem = self.cmd.kick_async(&mut self.dev).map_err(|e| {
                format!("{e} [gpu_route_kick L{layer_id} R{} m={m} exact={use_exact_moe}]", self.rank)
            })?;

            // Spin-wait on mid-stream hardware `SemRelease` (`eids_sys + rw_sys + norm_f16` 100% coherent!)
            // while Volta continues uninterrupted into `sh_w2 + MoE`!
            let sem_ptr = unsafe { self.dev.buf(self.ar_out_id).cpu_ptr.add(GATE_SEM_SYSMEM_OFF) as *const u32 };
            let t_spin = Instant::now();
            loop {
                let cur = unsafe { std::ptr::read_volatile(sem_ptr) };
                if cur == want_gate_seq {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    break;
                }
                if t_spin.elapsed().as_secs() >= 15 {
                    return Err(format!(
                        "GPU Pillar 3B gate SemRelease timeout (L{layer_id} R{} m={m} got={cur:#x} want={want_gate_seq:#x})",
                        self.rank
                    ));
                }
                std::hint::spin_loop();
            }
            sem
        } else if !is_mtp && self.deferred_promo.is_some() {
            let topk_sem = self.cmd.kick_async(&mut self.dev)?;
            self.run_deferred_promo(weights)?;
            if let Some(sem) = topk_sem {
                self.dev.compute_wait(sem).map_err(|e| format!("{e} [gate_def L{layer_id} m={m}]"))?;
            }
            None
        } else {
            self.cmd.exec(&mut self.dev).map_err(|e| format!("{e} [gate L{layer_id} m={m} look={do_lookahead}]"))?;
            None
        };
        if !is_mtp && self.dprof.enabled {
            self.dprof.moe_gate_us += t_blk_moe.elapsed().as_secs_f64() * 1e6;
        }
        let t_d_prep = Instant::now();

        // Read `m * top_k` expert IDs & routing weights directly from coherent pinned sysmem (`0` DMA!)
        let (all_eids, all_rw): (Vec<u32>, Vec<f32>) = unsafe {
            let base = self.dev.buf(self.ar_out_id).cpu_ptr;
            let ep = base.add(ROUTER_SYSMEM_OFF) as *const u32;
            let rp = base.add(ROUTER_SYSMEM_OFF + ROUTER_RW_DELTA) as *const f32;
            (
                std::slice::from_raw_parts(ep, m * top_k).to_vec(),
                std::slice::from_raw_parts(rp, m * top_k).to_vec(),
            )
        };

        // Filter local experts owned by this rank (`e_start .. e_end`; heterogeneous on mixed Volta fleets!)
        let (e_start, e_loc) = if is_mtp {
            let (es, el) = ds4_dspark_expert_shard(self.rank, self.tp);
            (es as u32, el)
        } else {
            (self.e_start as u32, self.e_loc)
        };
        let e_end = e_start + e_loc as u32;

        // Collect all unique local experts needed across `0..m` (+ optional Rank-0 Zipf histogram!)
        if !is_mtp {
            // PR #49 + PR #51: Zero-alloc Rank-0 Tier-0 observe-only MoE Top-6 + `NORM_SYSMEM_OFF` telemetry
            // + `"SHP1"` AVX2+F16C+FMA linear probes & Ledoit–Wolf Mahalanobis (`use_gpu_ar_attn` stays 100% ON!).
            if self.rank == 0 && self.shield_telemetry_enabled && !read_only_probe {
                self.shield_telemetry
                    .observe_moe_topk(layer_id, &all_eids, &all_rw, m, top_k);
                let probe_wants_layer = self
                    .shield_probe
                    .as_ref()
                    .is_some_and(|p| p.layer_slot(layer_id).is_some());
                if need_norm_sysmem && (dyalith_shield::is_probed_norm_layer(layer_id) || probe_wants_layer) {
                    let row0_f16: &[u16] = unsafe {
                        let p = self.dev.buf(self.ar_out_id).cpu_ptr.add(NORM_SYSMEM_OFF) as *const u16;
                        std::slice::from_raw_parts(p, HIDDEN_DIM)
                    };
                    if dyalith_shield::is_probed_norm_layer(layer_id) {
                        self.shield_telemetry
                            .observe_norm_f16(layer_id, row0_f16, self.shield_trace.is_some());
                    }
                    if let Some(ref pack) = self.shield_probe {
                        self.shield_telemetry
                            .observe_shp1_probe(layer_id, row0_f16, pack);
                    }
                }
            }
            if let Some(ref mut hist) = self.expert_hist {
                let base = layer_id * N_ROUTED_EXPERTS;
                if base + N_ROUTED_EXPERTS <= hist.len() {
                    for &eid in &all_eids {
                        let e = eid as usize;
                        if e < N_ROUTED_EXPERTS {
                            hist[base + e] = hist[base + e].saturating_add(1);
                        }
                    }
                }
            }
            if let Some(ref mut tr) = self.expert_trace {
                use std::io::Write;
                if layer_id == 0 {
                    self.trace_step += 1;
                }
                let st = self.trace_step;
                let e_per_rank = (N_ROUTED_EXPERTS / self.tp.max(1)).max(1) as u32;
                for mi in 0..m {
                    for k in 0..top_k {
                        let eid = all_eids[mi * top_k + k];
                        let rw = all_rw[mi * top_k + k];
                        let owner = (eid / e_per_rank) as usize;
                        let r0_hit: u8 = if eid >= e_start && eid < e_end {
                            if self.experts.lru().lookup_resident(layer_id as u16, eid as u16).is_some() { 1 } else { 0 }
                        } else {
                            2
                        };
                        let _ = writeln!(tr, "{st},{layer_id},{m},{mi},{eid},{owner},{r0_hit},{rw:.6}");
                    }
                }
            }
            if let Some(ref mut tr_bin) = self.expert_trace_bin {
                // Log deduplicated `(session, layer, eid, tokens_to_expert, hit)` at `16 B/rec` (`~58 KiB/step`)!
                let mut seen_toks: Vec<(u16, usize)> = Vec::with_capacity(m * top_k);
                for mi in 0..m {
                    for k in 0..top_k {
                        let eid = all_eids[mi * top_k + k] as u16;
                        if let Some(entry) = seen_toks.iter_mut().find(|x| x.0 == eid) {
                            entry.1 += 1;
                        } else {
                            seen_toks.push((eid, 1));
                        }
                    }
                }
                let sess = self.active_slot;
                for (eid, tc) in seen_toks {
                    let hit = self.experts.lru().lookup_resident(layer_id as u16, eid).is_some();
                    tr_bin.log_access(sess, layer_id, eid, tc, hit);
                }
            }
        }
        let mut per_tok_local: Vec<(Vec<u16>, Vec<f32>)> = Vec::with_capacity(m);
        let mut uniq_local: Vec<u16> = Vec::new();
        for mi in 0..m {
            let mut le = Vec::new();
            let mut lw = Vec::new();
            for k in 0..top_k {
                let eid = all_eids[mi * top_k + k];
                if eid >= e_start && eid < e_end {
                    let eid16 = eid as u16;
                    let rw = all_rw[mi * top_k + k];
                    // Optional Maya weak-cold-expert skip (`ram_skip_w == 0.0` by default = 100% lossless!)
                    if !is_mtp
                        && self.ram_skip_w > 0.0
                        && k >= 3
                        && rw < self.ram_skip_w
                        && self.experts.lru().lookup_resident(layer_id as u16, eid16).is_none()
                    {
                        continue;
                    }
                    le.push(eid16);
                    lw.push(rw);
                    if !uniq_local.contains(&eid16) {
                        uniq_local.push(eid16);
                    }
                }
            }
            per_tok_local.push((le, lw));
        }

        // Enqueue PR #24 zero-retrain 2-layer lookahead predictions (`l+1` & `l+2`) into EDF StagingRing!
        if do_lookahead {
            let mut next_l1_pred: Vec<u16> = Vec::new();
            let mut next_l2_pred: Vec<u16> = Vec::new();
            let (p1_eids, p1_rw, p2_eids, p2_rw): (Vec<u32>, Vec<f32>, Vec<u32>, Vec<f32>) = unsafe {
                let base = self.dev.buf(self.ar_out_id).cpu_ptr;
                let e1 = std::slice::from_raw_parts(base.add(PRED_L1_SYSMEM_OFF) as *const u32, m * top_k).to_vec();
                let r1 = std::slice::from_raw_parts(base.add(PRED_L1_SYSMEM_OFF + ROUTER_RW_DELTA) as *const f32, m * top_k).to_vec();
                let (e2, r2) = if pred_l2_gate.is_some() {
                    (
                        std::slice::from_raw_parts(base.add(PRED_L2_SYSMEM_OFF) as *const u32, m * top_k).to_vec(),
                        std::slice::from_raw_parts(base.add(PRED_L2_SYSMEM_OFF + ROUTER_RW_DELTA) as *const f32, m * top_k).to_vec(),
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                (e1, r1, e2, r2)
            };
            let l1_id = (layer_id + 1) as u16;
            let mut l1_scores: Vec<(u16, f32)> = Vec::new();
            for (&eid, &rw) in p1_eids.iter().zip(p1_rw.iter()) {
                if eid >= e_start && eid < e_end {
                    let e16 = eid as u16;
                    if self.experts.lru().lookup_resident(l1_id, e16).is_none() {
                        if let Some(ent) = l1_scores.iter_mut().find(|x| x.0 == e16) {
                            ent.1 += rw;
                        } else {
                            l1_scores.push((e16, rw));
                        }
                    }
                }
            }
            l1_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let l1_take = if self.mxfp4_tp { 2usize } else { 4usize };
            for &(e16, sc) in l1_scores.iter().take(l1_take) {
                next_l1_pred.push(e16);
                let prio = ((sc * 20_000.0).clamp(1.0, 55_000.0) as u16).saturating_add(5_000);
                if let Some(ref mut ring) = self.staging_ring {
                    ring.enqueue_prefetch(ExpertKey { layer: l1_id, expert: e16 }, l1_id, prio);
                }
                if self.pref_prof.enabled {
                    self.pref_prof.staging_enqueued += 1;
                }
            }
            if pred_l2_gate.is_some() {
                let l2_id = (layer_id + 2) as u16;
                let mut l2_scores: Vec<(u16, f32)> = Vec::new();
                for (&eid, &rw) in p2_eids.iter().zip(p2_rw.iter()) {
                    if eid >= e_start && eid < e_end {
                        let e16 = eid as u16;
                        if self.experts.lru().lookup_resident(l2_id, e16).is_none() {
                            if let Some(ent) = l2_scores.iter_mut().find(|x| x.0 == e16) {
                                ent.1 += rw;
                            } else {
                                l2_scores.push((e16, rw));
                            }
                        }
                    }
                }
                l2_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(e16, sc) in l2_scores.iter().take(3) {
                    next_l2_pred.push(e16);
                    let prio = (sc * 20_000.0).clamp(1.0, 45_000.0) as u16;
                    if let Some(ref mut ring) = self.staging_ring {
                        ring.enqueue_prefetch(ExpertKey { layer: l2_id, expert: e16 }, l2_id, prio);
                    }
                    if self.pref_prof.enabled {
                        self.pref_prof.staging_enqueued += 1;
                    }
                }
            }
            if self.pref_prof.enabled {
                // Score previous layer's `l+1` & 2-layers-ago `l+2` predictions against ACTUAL cold experts of `layer_id`!
                for &eid in &uniq_local {
                    if self.experts.lru().lookup_resident(layer_id as u16, eid).is_none() {
                        if layer_id >= 1 {
                            self.pref_prof.l1_total_cold += 1;
                            if self.pref_prof.l1_pred.contains(&eid) {
                                self.pref_prof.l1_hits += 1;
                            }
                        }
                        if layer_id >= 2 {
                            self.pref_prof.l2_total_cold += 1;
                            if self.pref_prof.l2_queue[0].contains(&eid) {
                                self.pref_prof.l2_hits += 1;
                            }
                        }
                    }
                }
                self.pref_prof.l1_pred = next_l1_pred;
                let prev_q1 = std::mem::take(&mut self.pref_prof.l2_queue[1]);
                self.pref_prof.l2_queue[0] = prev_q1;
                self.pref_prof.l2_queue[1] = next_l2_pred;
            }
        }

        // Resolve local experts:
        // - MTP (`DSpark`): 100% VRAM resident
        // - Backbone with NUMA-local AVX-512 cold-expert offload + SLRU + PreemptibleStagingRing + async `COPY2`:
        //   * PR #35 Pillar 3A (Zero-Delay Cold-MoE Overlap): When `use_gpu_route && !is_mtp`, Volta is ALREADY
        //     executing `sh_w2 + hot MoE`! Defer `fence_staging_for_layer`, `poll_pending_promo`,
        //     `resolve_decode_async_epoch`, and `poll_staging_and_promo` until AFTER `handoff_socket_cold_send` /
        //     CPU cold MoE dispatch (right before `compute_wait(gpu_sem)`), eliminating 30–80 µs/layer of host
        //     bookkeeping delay before the 40-thread Xeon AVX-512 pool fires!
        let defer_gpu_route_bookkeeping = !is_mtp && use_gpu_route;
        if !is_mtp && !defer_gpu_route_bookkeeping {
            self.fence_staging_for_layer(layer_id)?;
            self.poll_pending_promo()?;
        }
        let mut cpu_eids: Vec<u16> = Vec::new();
        // `(eid, div_k)`: `div_k == 0` = full `[0..inter_loc]` on CPU; `div_k > 0` = Divisible tail `[div_k..inter_loc]` on CPU!
        let mut cpu_2bit_work: Vec<(u16, usize)> = Vec::new();
        let mut cold_coop_kind: Option<usize> = None;
        let mut pending_async_promo: Option<(ExpertKey, u32)> = None;
        let mut slot_lut = [u32::MAX; N_ROUTED_EXPERTS];
        let mut div_limit_lut = [0u32; N_ROUTED_EXPERTS];
        let (base_w1, base_s1, base_w3, base_s3, base_w2, base_s2) = if is_mtp {
            let ds = self.dspark.as_ref().unwrap();
            for &eid in &uniq_local {
                let sl = ds.vram_slot[layer_idx][eid as usize];
                if sl != u32::MAX {
                    slot_lut[eid as usize] = sl;
                } else if !ds.vram_only {
                    cpu_eids.push(eid);
                }
            }
            (
                ds.exp_w1[layer_idx], ds.exp_s1[layer_idx],
                ds.exp_w3[layer_idx], ds.exp_s3[layer_idx],
                ds.exp_w2[layer_idx], ds.exp_s2[layer_idx],
            )
        } else if use_gpu_route {
            // PR #26 Pillar 3B + PR #35 Pillar 3A: Build `cpu_eids`/`cpu_2bit_work` IMMEDIATELY from L1-resident
            // immutable `self.gpu_slot_shadow` (exact mirror of GPU's `T[epoch]`) so CPU cold MoE + `R1/R3 -> R0/R2`
            // handoff fire BEFORE any SLRU HashMap / promo-poll bookkeeping!
            let shadow_base = layer_id * N_ROUTED_EXPERTS;
            for &eid in &uniq_local {
                let sl = self.gpu_slot_shadow[shadow_base + eid as usize];
                if sl == u32::MAX {
                    cpu_eids.push(eid);
                    if use_exact_moe {
                        cpu_2bit_work.push((eid, 0));
                    }
                } else {
                    slot_lut[eid as usize] = sl;
                }
            }
            self.moe_layer_calls += 1;
            self.cold_experts_exec += cpu_eids.len() as u64;
            match &self.experts {
                ExpertPoolKind::Exact2Bit(p2) => (p2.w1_va, p2.s1_va, p2.w3_va, p2.s3_va, p2.w2_va, p2.s2_va),
                ExpertPoolKind::Legacy(pl) => (pl.w1_va, pl.s1_va, pl.w3_va, pl.s3_va, pl.w2_va, pl.s2_va),
            }
        } else if use_cpu_cold {
            let eff_admit = if self.is_iq2 { self.lru_admit_hits } else { self.mxfp4_admit_hits };
            let step_cap_ok = self.is_iq2
                || self.mxfp4_max_promo_step == 0
                || self.step_promos_started < self.mxfp4_max_promo_step;
            // Strict SLRU priority: confirmed 2-hit SLRU promos are NEVER blocked by speculative StagingRing!
            let can_promo = self.pending_promo.is_none()
                && self.queued_slru_promo.is_none()
                && self.deferred_promo.is_none()
                && step_cap_ok;
            let (gpu_pairs, cold_list, async_promo) = self.experts.lru_mut().resolve_decode_async(
                layer_id as u16,
                &uniq_local,
                eff_admit,
                can_promo,
            );
            if async_promo.is_some() {
                self.step_promos_started += 1;
                self.gpu_slot_dirty = true;
            }
            for (eid, sl) in gpu_pairs {
                slot_lut[eid as usize] = sl;
            }
            pending_async_promo = async_promo;
            if use_exact_moe {
                let lay = self.experts.as_2bit().layout;
                for eid in cold_list {
                    let st_hit = self
                        .staging_ring
                        .as_mut()
                        .and_then(|ring| ring.lookup_and_pin(ExpertKey { layer: layer_id as u16, expert: eid }));
                    if let Some((vslot, rdy, tot)) = st_hit {
                        if rdy >= tot {
                            slot_lut[eid as usize] = vslot;
                            div_limit_lut[eid as usize] = 0;
                            if self.pref_prof.enabled {
                                self.pref_prof.staging_full_hits += 1;
                            }
                        } else {
                            let div_k = lay.div_k_for_slices(rdy);
                            if div_k > 0 && div_k < lay.inter_loc {
                                slot_lut[eid as usize] = vslot;
                                div_limit_lut[eid as usize] = div_k as u32;
                                cpu_2bit_work.push((eid, div_k));
                                cpu_eids.push(eid);
                                if self.pref_prof.enabled {
                                    self.pref_prof.staging_partial_hits += 1;
                                }
                            } else {
                                cpu_2bit_work.push((eid, 0));
                                cpu_eids.push(eid);
                            }
                        }
                    } else {
                        cpu_2bit_work.push((eid, 0));
                        cpu_eids.push(eid);
                    }
                }
                // PR #30 Pillar 5 (`VOLTA_COLD_COOP_GPU=1` opt-in): exact associative cooperative CPU+GPU
                // cold-expert split (`share.h` most-rows-first + online wait-time controller, 0 LSB drift!).
                if self.cold_coop.enabled && !cpu_2bit_work.is_empty() && self.numa_store_2bit.is_some() {
                    let mut cold_counts: Vec<(u16, usize)> = Vec::with_capacity(cpu_2bit_work.len());
                    for &(eid, dk) in &cpu_2bit_work {
                        if dk == 0 {
                            let mut rc = 0usize;
                            for mi in 0..m {
                                if per_tok_local[mi].0.contains(&eid) {
                                    rc += 1;
                                }
                            }
                            cold_counts.push((eid, rc.max(1)));
                        }
                    }
                    let plan = self.cold_coop.plan_layer_for_batch(&cold_counts, self.moe_inter_loc, m);
                    if self.cold_coop.is_active_for(cold_counts.len(), m) {
                        cold_coop_kind = Some(plan.kind);
                    }
                    if plan.total_gpu_blocks > 0 {
                        let ns2_arc = self.numa_store_2bit.clone().unwrap();
                        let mut stream_used = 0usize;
                        for (eid, raw_div_k) in plan.splits {
                            let div_k = snap_cold_coop_div_k(raw_div_k, self.moe_inter_loc);
                            if div_k == 0 || stream_used >= 2 {
                                continue;
                            }
                            let st_slot = self.experts.stream_slot(stream_used);
                            stream_used += 1;
                            if let ExpertPoolKind::Exact2Bit(ref p2) = self.experts {
                                p2.pack_to_staging_parallel(
                                    &mut self.dev,
                                    self.stg_id,
                                    &ns2_arc,
                                    Some(self.numa_node),
                                    layer_id,
                                    eid,
                                    st_slot,
                                    &self.cpu_pool,
                                    self.rank,
                                )?;
                                let sem = p2.kick_expert_dma_async(&mut self.dev, self.stg_id, st_slot);
                                self.dev.dma_wait(sem)?;
                            }
                            slot_lut[eid as usize] = st_slot;
                            if div_k >= self.moe_inter_loc {
                                div_limit_lut[eid as usize] = 0;
                                cpu_2bit_work.retain(|&(e, _)| e != eid);
                                cpu_eids.retain(|&e| e != eid);
                            } else {
                                div_limit_lut[eid as usize] = div_k as u32;
                                for item in &mut cpu_2bit_work {
                                    if item.0 == eid {
                                        item.1 = div_k;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                cpu_eids = cold_list;
            }
            self.moe_layer_calls += 1;
            self.cold_experts_exec += cpu_eids.len() as u64;
            match &self.experts {
                ExpertPoolKind::Exact2Bit(p2) => (p2.w1_va, p2.s1_va, p2.w3_va, p2.s3_va, p2.w2_va, p2.s2_va),
                ExpertPoolKind::Legacy(pl) => (pl.w1_va, pl.s1_va, pl.w3_va, pl.s3_va, pl.w2_va, pl.s2_va),
            }
        } else {
            self.drain_staging_prefetch()?;
            self.drain_pending_promo()?;
            let t0 = Instant::now();
            let slots = if uniq_local.is_empty() {
                Vec::new()
            } else {
                match (&mut self.experts, &self.numa_store_2bit) {
                    (ExpertPoolKind::Exact2Bit(p2), Some(ns2)) => {
                        p2.ensure_experts(&mut self.dev, self.stg_id, ns2, layer_id, &uniq_local)?
                    }
                    (ExpertPoolKind::Legacy(pl), _) => {
                        pl.ensure_experts(&mut self.dev, self.stg_id, weights, layer_id, &uniq_local)?
                    }
                    _ => return Err("Exact2Bit pool requires NumaExpertStore2Bit".to_string()),
                }
            };
            self.expert_dma_us += t0.elapsed().as_secs_f64() * 1e6;
            self.moe_layer_calls += 1;
            if !uniq_local.is_empty() {
                self.gpu_slot_dirty = true;
            }
            for (&eid, &sl) in uniq_local.iter().zip(slots.iter()) {
                slot_lut[eid as usize] = sl;
            }
            match &self.experts {
                ExpertPoolKind::Exact2Bit(p2) => (p2.w1_va, p2.s1_va, p2.w3_va, p2.s3_va, p2.w2_va, p2.s2_va),
                ExpertPoolKind::Legacy(pl) => (pl.w1_va, pl.s1_va, pl.w3_va, pl.s3_va, pl.w2_va, pl.s2_va),
            }
        };

        // PR #35 Pillar 3A: Defer promo/staging polling until AFTER GPU `kick_async` + CPU cold-MoE launch!
        // Only run SLRU bookkeeping closure once GPU + CPU cold MoE are both running (or finished)!
        let mut pending_promo_deferred = pending_async_promo.take();
        let mut slru_bookkeeping_done = is_mtp;
        let run_deferred_slru_and_promo = |ctx: &mut RankCtx,
                                           pending_promo_opt: &mut Option<(ExpertKey, u32)>,
                                           done_flag: &mut bool|
         -> Result<(), String> {
            if *done_flag {
                return Ok(());
            }
            *done_flag = true;
            if defer_gpu_route_bookkeeping {
                ctx.fence_staging_for_layer(layer_id)?;
                ctx.poll_pending_promo()?;
                let eff_admit = if ctx.is_iq2 { ctx.lru_admit_hits } else { ctx.mxfp4_admit_hits };
                let step_cap_ok = ctx.is_iq2
                    || ctx.mxfp4_max_promo_step == 0
                    || ctx.step_promos_started < ctx.mxfp4_max_promo_step;
                let can_promo = ctx.pending_promo.is_none()
                    && ctx.queued_slru_promo.is_none()
                    && ctx.deferred_promo.is_none()
                    && step_cap_ok;
                let (_gpu_pairs, cold_list, async_promo) = ctx.experts.lru_mut().resolve_decode_async_epoch(
                    layer_id as u16,
                    &uniq_local,
                    eff_admit,
                    can_promo,
                    Some(layer_id as u16),
                );
                if async_promo.is_some() {
                    ctx.step_promos_started += 1;
                    ctx.gpu_slot_dirty = true;
                } else if can_promo {
                    for &eid in &cold_list {
                        let key = ExpertKey { layer: layer_id as u16, expert: eid };
                        let seen = ctx.experts.lru().get_access(key);
                        if ctx.step_boundary_cand.map_or(true, |(_, bs)| seen > bs) {
                            ctx.step_boundary_cand = Some((key, seen));
                        }
                    }
                }
                *pending_promo_opt = async_promo;
            }
            if let Some((p_key, p_slot)) = pending_promo_opt.take() {
                if let Some(ref packer) = ctx.promo_packer {
                    if packer.is_idle() && !matches!(ctx.active_staging_dma, Some(ActiveStagingDma::Packing { .. })) {
                        packer.submit(p_key.layer as usize, p_key.expert, p_slot, false);
                        ctx.pending_promo = Some(PendingPromo::Packing { key: p_key, slot: p_slot });
                    } else {
                        ctx.queued_slru_promo = Some((p_key, p_slot));
                    }
                } else {
                    ctx.deferred_promo = Some((p_key, p_slot));
                }
            }
            ctx.poll_staging_and_promo(layer_id + 1, layer_id + 1)
        };

        // Collective check: use Zero-CPU P2P BAR1 MoE AllReduce iff ALL 4 ranks have 0 cold CPU misses on this layer!
        let use_p2p_moe = if !use_exact_moe && self.p2p.is_some() && bf16_ar_direct && m <= 32 {
            let any_cold = self.hub.any_rank_flag(self.rank, !cpu_eids.is_empty());
            !any_cold
        } else {
            false
        };
        let moe_bf16_dst = if use_p2p_moe {
            self.p2p.as_ref().unwrap().src_va
        } else {
            self.ar_out_va
        };

        // Separate GPU-resident (SLRU + StagingRing full/Divisible) per-token expert lists!
        // When `use_gpu_route` is active, GPU ALREADY packed descriptors and launched `sh_w2 + MoE` in one pushbuffer!
        if !use_gpu_route {
        let mut per_tok_gpu: Vec<(Vec<u16>, Vec<f32>)> = Vec::with_capacity(m);
        for mi in 0..m {
            let mut ge = Vec::new();
            let mut gw = Vec::new();
            for (&eid, &rw) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                if slot_lut[eid as usize] != u32::MAX {
                    ge.push(eid);
                    gw.push(rw);
                }
            }
            per_tok_gpu.push((ge, gw));
        }

        let use_dspark_q2 = is_mtp && self.dspark.as_ref().is_some_and(|ds| ds.use_q2);
        if use_exact_moe {
            // PR #24 Ultra-Fast Zero-Alloc `P = 4` (48-bit) + `2-bit` (`q = 0.25`) + Fused Dyadic `rw` -> `BinnedAcc16` (`16 B`)!
            // Uses stack-allocated O(n_active) linked buckets + pre-allocated `self.exact_pack_buf` (ZERO heap allocs/layer!).
            let p2 = self.experts.as_2bit();
            let lay = p2.layout;
            let slot_meta_va = p2.slot_meta_va;
            let inter_loc = lay.inter_loc;

            const MAX_ACT: usize = EXACT_MOE_MAX_M * TOP_K;
            let mut exp_head = [u16::MAX; N_ROUTED_EXPERTS];
            let mut exp_tail = [u16::MAX; N_ROUTED_EXPERTS];
            let mut occ_next = [u16::MAX; MAX_ACT];
            let mut occ_tok = [0u32; MAX_ACT];
            let mut occ_dst = [0u32; MAX_ACT];
            let mut sw_entries = [[0u32; 4]; MAX_ACT];
            let mut dn_entries = [[0u32; 4]; MAX_ACT];
            let mut k_loc_arr = [0u32; EXACT_MOE_MAX_M];

            let mut next_dst = 0usize;
            for mi in 0..m {
                let ge = &per_tok_gpu[mi].0;
                let gw = &per_tok_gpu[mi].1;
                k_loc_arr[mi] = ge.len() as u32;
                for j in 0..ge.len() {
                    let e = ge[j];
                    let w = gw[j];
                    let ds = next_dst;
                    next_dst += 1;
                    let sl = slot_lut[e as usize];
                    let dlim = div_limit_lut[e as usize];
                    sw_entries[ds] = [sl, mi as u32, ds as u32, dlim];
                    dn_entries[mi * top_k + j] = [sl, ds as u32, w.to_bits(), dlim];
                    occ_tok[ds] = mi as u32;
                    occ_dst[ds] = ds as u32;
                    let eu = e as usize;
                    if exp_head[eu] == u16::MAX {
                        exp_head[eu] = ds as u16;
                        exp_tail[eu] = ds as u16;
                    } else {
                        occ_next[exp_tail[eu] as usize] = ds as u16;
                        exp_tail[eu] = ds as u16;
                    }
                }
            }
            let n_active = next_dst;

            // Count PR #25 `EXMOE-IDP4A` groups: `g1` (1 occ, D=4 64-reg), `g2` (2 occs, 64-reg), `g4` (3..=4 occs, 80-reg)!
            let mut n_g1 = 0usize;
            let mut n_g2 = 0usize;
            let mut n_g4 = 0usize;
            for &eid in &uniq_local {
                let mut cur = exp_head[eid as usize];
                if cur == u16::MAX {
                    continue;
                }
                let mut cnt = 0usize;
                while cur != u16::MAX {
                    cnt += 1;
                    cur = occ_next[cur as usize];
                }
                while cnt > 0 {
                    if cnt >= 3 {
                        n_g4 += 1;
                        cnt = cnt.saturating_sub(4);
                    } else if cnt == 2 {
                        n_g2 += 1;
                        cnt = 0;
                    } else {
                        n_g1 += 1;
                        cnt = 0;
                    }
                }
            }
            let n_groups = n_g1 + n_g2 + n_g4;
            let g2_desc_off = n_g1 * 256;
            let g4_desc_off = (n_g1 + n_g2) * 256;
            let desc_bytes = n_groups * 256;
            let sw_tbl_off = desc_bytes;
            let tent_off = sw_tbl_off + n_active * 16;
            let k_loc_off = tent_off + m * top_k * 16;
            let raw_len = k_loc_off + m * 4;
            let pad_len = (raw_len + 15) & !15;
            self.exact_pack_buf.clear();
            self.exact_pack_buf.resize(pad_len, 0);
            let pack_buf = &mut self.exact_pack_buf;

            let mut gi1 = 0usize;
            let mut gi2 = 0usize;
            let mut gi4 = 0usize;
            let mut all_div_mult64 = true;
            for &eid in &uniq_local {
                let mut cur = exp_head[eid as usize];
                if cur == u16::MAX {
                    continue;
                }
                let slot_id = slot_lut[eid as usize];
                let dlim = div_limit_lut[eid as usize];
                if (dlim & 63) != 0 {
                    all_div_mult64 = false;
                }
                let mut rem_cnt = 0usize;
                {
                    let mut p = cur;
                    while p != u16::MAX {
                        rem_cnt += 1;
                        p = occ_next[p as usize];
                    }
                }
                while cur != u16::MAX {
                    let take = if rem_cnt >= 3 { rem_cnt.min(4) } else { rem_cnt };
                    let off = if take >= 3 {
                        let o = g4_desc_off + gi4 * 256;
                        gi4 += 1;
                        o
                    } else if take == 2 {
                        let o = g2_desc_off + gi2 * 256;
                        gi2 += 1;
                        o
                    } else {
                        let o = gi1 * 256;
                        gi1 += 1;
                        o
                    };
                    for r in 0..take {
                        let idx = cur as usize;
                        pack_buf[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&occ_tok[idx].to_le_bytes());
                        pack_buf[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&occ_dst[idx].to_le_bytes());
                        cur = occ_next[idx];
                    }
                    rem_cnt -= take;
                    pack_buf[off..off + 4].copy_from_slice(&slot_id.to_le_bytes());
                    pack_buf[off + 4..off + 8].copy_from_slice(&(take as u32).to_le_bytes());
                    pack_buf[off + 200..off + 204].copy_from_slice(&dlim.to_le_bytes());
                }
            }
            debug_assert_eq!(gi1, n_g1);
            debug_assert_eq!(gi2, n_g2);
            debug_assert_eq!(gi4, n_g4);
            if n_active > 0 {
                let sw_bytes = unsafe {
                    std::slice::from_raw_parts(sw_entries.as_ptr() as *const u8, n_active * 16)
                };
                pack_buf[sw_tbl_off..sw_tbl_off + n_active * 16].copy_from_slice(sw_bytes);
            }
            let dn_bytes = unsafe {
                std::slice::from_raw_parts(dn_entries.as_ptr() as *const u8, m * top_k * 16)
            };
            pack_buf[tent_off..tent_off + m * top_k * 16].copy_from_slice(dn_bytes);
            let kl_bytes = unsafe {
                std::slice::from_raw_parts(k_loc_arr.as_ptr() as *const u8, m * 4)
            };
            pack_buf[k_loc_off..k_loc_off + m * 4].copy_from_slice(kl_bytes);

            if pad_len <= 131_072 {
                let dst = self.dev.buf_mut(self.ar_in_id).as_mut_slice();
                dst[ROUTER_SYSMEM_OFF..ROUTER_SYSMEM_OFF + pad_len].copy_from_slice(&self.exact_pack_buf[..pad_len]);
                self.push_copy_f32_vec4(self.sys_ctrl_va(ROUTER_SYSMEM_OFF), self.sc.slot_eids_rw, (pad_len / 16) as u32, true);
            } else {
                let tmp = self.exact_pack_buf.clone();
                upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.slot_eids_rw, &tmp)?;
            }

            // Wave 1: `sh_w2` -> `sub_f32` CONCURRENT with `act_split_p4_i8_f16` (`4` balanced `i8` planes + exact `hi_list`!)
            self.push_fp8(m, self.sc.sh_h, sh2_w, sh2_s, self.sc.sub_f32, HIDDEN_DIM as u32, sh_loc, 1.0, 0.0, true);
            if n_groups > 0 {
                // PR #27 Pillar 3 Hybrid Lossless `W13` Dispatch:
                //   - `M = 1` (`n_g2 + n_g4 == 0`, Cold Chat): `act_split_p4_i8_f16` + Zero-SMEM `EXMOE-IDP4A W13 g1` (`54.8 µs / 876 GB/s`!)
                //   - `M >= 2` (`n_g2 + n_g4 > 0`, MTP / batch, `inter_loc % 32 == 0`): `act_split_p4_f16` + 100%-coalesced
                //     `HMMA.884` on `W_hmma` (`1` launch for ALL `n_groups`, flat cost across `g=1..4`, `0` extra VRAM, `0` bit diffs!)
                let use_w13_hmma = match self.w13_hmma_mode {
                    0 => false,
                    1 => (inter_loc & 31) == 0,
                    _ => (n_g2 + n_g4) > 0 && (inter_loc & 31) == 0,
                };
                if use_w13_hmma {
                    let k_s1 = self.kb.act_split_p4_f16.clone();
                    let mut ps1 = Vec::with_capacity(56);
                    pu64(&mut ps1, self.sc.norm_f16);
                    pu64(&mut ps1, self.sc.exact_x_planes);
                    pu64(&mut ps1, self.sc.exact_qexp_x);
                    pu64(&mut ps1, self.sc.exact_spcnt_x);
                    pu64(&mut ps1, self.sc.exact_sp_x);
                    pu32(&mut ps1, HIDDEN_DIM as u32);
                    pu32(&mut ps1, HIDDEN_DIM as u32);
                    pu32(&mut ps1, HIDDEN_DIM as u32);
                    self.cmd.push(&k_s1, (m as u32, 1, 1), ps1, false);

                    let k_w13 = self.kb.exact_moe_hmma_p4_w13_hmma.clone();
                    let mut pw13 = Vec::with_capacity(92);
                    pu64(&mut pw13, self.sc.exact_x_planes);
                    pu64(&mut pw13, base_w1); pu64(&mut pw13, base_s1);
                    pu64(&mut pw13, base_w3); pu64(&mut pw13, base_s3);
                    pu64(&mut pw13, self.sc.exact_i64_a);
                    pu64(&mut pw13, self.sc.exact_i64_b);
                    pu64(&mut pw13, self.sc.slot_eids_rw);
                    pu32(&mut pw13, inter_loc as u32);
                    pu32(&mut pw13, HIDDEN_DIM as u32);
                    pu32(&mut pw13, lay.w1_bytes as u32);
                    pu32(&mut pw13, lay.s1_bytes as u32);
                    pu32(&mut pw13, lay.s1_row_stride as u32);
                    pu32(&mut pw13, HIDDEN_DIM as u32);
                    self.cmd.push(&k_w13, ((inter_loc / 32) as u32, n_groups as u16, 2), pw13, true);
                } else {
                    // 1) Split `norm_f16[0..m, 5120]` -> `4`-plane balanced signed `i8` `[M, K/32, 4_k8, 4_p, 8_i8]` (`32 B/k8`!)
                    let k_s1 = self.kb.act_split_p4_i8_f16.clone();
                    let mut ps1 = Vec::with_capacity(56);
                    pu64(&mut ps1, self.sc.norm_f16);
                    pu64(&mut ps1, self.sc.exact_x_planes);
                    pu64(&mut ps1, self.sc.exact_qexp_x);
                    pu64(&mut ps1, self.sc.exact_spcnt_x);
                    pu64(&mut ps1, self.sc.exact_sp_x);
                    pu32(&mut ps1, HIDDEN_DIM as u32);
                    pu32(&mut ps1, HIDDEN_DIM as u32);
                    pu32(&mut ps1, HIDDEN_DIM as u32);
                    self.cmd.push(&k_s1, (m as u32, 1, 1), ps1, false);

                    // 2) PR #25 Zero-SMEM `EXMOE-IDP4A` `P = 4` `W1 + W3` (`g1/g2/g4` concurrent, `770-890 GB/s`!)
                    let mut w13_first = true;
                    for &(n_b, off_b, ref kb_k) in &[
                        (n_g1, 0usize, self.kb.exmoe_idp4a_w13_g1.clone()),
                        (n_g2, g2_desc_off, self.kb.exmoe_idp4a_w13_g2.clone()),
                        (n_g4, g4_desc_off, self.kb.exmoe_idp4a_w13_g4.clone()),
                    ] {
                        if n_b == 0 { continue; }
                        let mut pw13 = Vec::with_capacity(108);
                        pu64(&mut pw13, self.sc.exact_x_planes);
                        pu64(&mut pw13, base_w1); pu64(&mut pw13, base_s1);
                        pu64(&mut pw13, base_w3); pu64(&mut pw13, base_s3);
                        pu64(&mut pw13, self.sc.exact_i64_a);
                        pu64(&mut pw13, self.sc.exact_i64_b);
                        pu64(&mut pw13, self.sc.slot_eids_rw + off_b as u64);
                        pu32(&mut pw13, inter_loc as u32);
                        pu32(&mut pw13, HIDDEN_DIM as u32);
                        pu32(&mut pw13, lay.w1_bytes as u32);
                        pu32(&mut pw13, lay.s1_bytes as u32);
                        pu32(&mut pw13, lay.s1_row_stride as u32);
                        pu32(&mut pw13, HIDDEN_DIM as u32);
                        pu64(&mut pw13, self.sc.exact_spcnt_x);
                        pu64(&mut pw13, self.sc.exact_sp_x);
                        pu32(&mut pw13, HIDDEN_DIM as u32);
                        self.cmd.push(kb_k, ((inter_loc / 16) as u32, n_b as u16, 2), pw13, w13_first);
                        w13_first = false;
                    }
                }

                // 3) `1-Thread = 1-Row` (`block=64`) `P = 4` `SwiGLU` Epilogue (`0` W/S reads on 99.32% rows + batched RareBlock24!)
                let k_esw = self.kb.exact_moe_p4_swiglu.clone();
                let mut pesw = Vec::with_capacity(80);
                pu64(&mut pesw, self.sc.exact_i64_a);
                pu64(&mut pesw, self.sc.exact_i64_b);
                pu64(&mut pesw, self.sc.norm_f16);
                pu64(&mut pesw, self.sc.exact_qexp_x);
                pu64(&mut pesw, self.sc.moe_h);
                pu64(&mut pesw, self.kb.silu_lut_va);
                pu64(&mut pesw, self.sc.slot_eids_rw + sw_tbl_off as u64);
                pu64(&mut pesw, slot_meta_va);
                pu32(&mut pesw, inter_loc as u32);
                pu32(&mut pesw, HIDDEN_DIM as u32);
                pf32(&mut pesw, 10.0);
                pf32(&mut pesw, -10.0);
                self.cmd.push(&k_esw, (((inter_loc + 63) / 64) as u32, n_active as u16, 1), pesw, true);

                // 4+5) Hybrid Lossless `W2` Dispatch:
                //   - `M = 1` (`n_g2 + n_g4 == 0`, Cold Chat) or non-64 divisible `k`: `s2_p6` (`P=6` `i8`) + Zero-SMEM `EXMOE-IDP4A W2` (`47-58 us`!)
                //   - `M >= 2` (`n_g2 + n_g4 > 0`, MTP / batch, `inter_loc % 64 == 0`): `s2_p4` (`P=4` FP16) + 100%-coalesced `HMMA.884` on `W_hmma` (`-25..-173 us/L`!)
                let use_w2_hmma = (n_g2 + n_g4) > 0 && (inter_loc & 63) == 0 && all_div_mult64;
                if use_w2_hmma {
                    let k_s2 = self.kb.act_split_p4_bf16.clone();
                    let mut ps2 = Vec::with_capacity(56);
                    pu64(&mut ps2, self.sc.moe_h);
                    pu64(&mut ps2, self.sc.exact_h_planes);
                    pu64(&mut ps2, self.sc.exact_qexp_h);
                    pu64(&mut ps2, self.sc.exact_spcnt_h);
                    pu64(&mut ps2, self.sc.exact_sp_h);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    self.cmd.push(&k_s2, (n_active as u32, 1, 1), ps2, true);

                    let k_w2 = self.kb.exact_moe_hmma_p4_w2_hmma.clone();
                    let mut pw2 = Vec::with_capacity(64);
                    pu64(&mut pw2, self.sc.exact_h_planes);
                    pu64(&mut pw2, base_w2); pu64(&mut pw2, base_s2);
                    pu64(&mut pw2, self.sc.exact_i64_a);
                    pu64(&mut pw2, self.sc.slot_eids_rw);
                    pu32(&mut pw2, HIDDEN_DIM as u32);
                    pu32(&mut pw2, inter_loc as u32);
                    pu32(&mut pw2, lay.w2_bytes as u32);
                    pu32(&mut pw2, lay.s2_bytes as u32);
                    pu32(&mut pw2, lay.s2_row_stride as u32);
                    pu32(&mut pw2, inter_loc as u32);
                    self.cmd.push(&k_w2, ((HIDDEN_DIM / 32) as u32, n_groups as u16, 1), pw2, true);
                } else {
                    let k_s2 = self.kb.act_split_p4_i8_bf16.clone();
                    let mut ps2 = Vec::with_capacity(56);
                    pu64(&mut ps2, self.sc.moe_h);
                    pu64(&mut ps2, self.sc.exact_h_planes);
                    pu64(&mut ps2, self.sc.exact_qexp_h);
                    pu64(&mut ps2, self.sc.exact_spcnt_h);
                    pu64(&mut ps2, self.sc.exact_sp_h);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    pu32(&mut ps2, inter_loc as u32);
                    self.cmd.push(&k_s2, (n_active as u32, 1, 1), ps2, true);

                    let mut w2_first = true;
                    for &(n_b, off_b, ref kb_k) in &[
                        (n_g1, 0usize, self.kb.exmoe_idp4a_w2_g1.clone()),
                        (n_g2, g2_desc_off, self.kb.exmoe_idp4a_w2_g2.clone()),
                        (n_g4, g4_desc_off, self.kb.exmoe_idp4a_w2_g4.clone()),
                    ] {
                        if n_b == 0 { continue; }
                        let mut pw2 = Vec::with_capacity(64);
                        pu64(&mut pw2, self.sc.exact_h_planes);
                        pu64(&mut pw2, base_w2); pu64(&mut pw2, base_s2);
                        pu64(&mut pw2, self.sc.exact_i64_a);
                        pu64(&mut pw2, self.sc.slot_eids_rw + off_b as u64);
                        pu32(&mut pw2, HIDDEN_DIM as u32);
                        pu32(&mut pw2, inter_loc as u32);
                        pu32(&mut pw2, lay.w2_bytes as u32);
                        pu32(&mut pw2, lay.s2_bytes as u32);
                        pu32(&mut pw2, lay.s2_row_stride as u32);
                        pu32(&mut pw2, inter_loc as u32);
                        self.cmd.push(kb_k, ((HIDDEN_DIM / 16) as u32, n_b as u16, 1), pw2, w2_first);
                        w2_first = false;
                    }
                }
            }

            // 6) Fused `W2` `P = 4` Epilogue (`W_hmma`-aware!) × Direct Dyadic `rw` + `sub_f32` -> `1 × STG.E.128` (`BinnedAcc16`, 16 B) straight to `ar_out_va`!
            let k_edn = self.kb.exact_moe_p4_dn_reduce_b16_hmma.clone();
            let mut pedn = Vec::with_capacity(124);
            pu64(&mut pedn, self.sc.sub_f32);
            pu64(&mut pedn, self.sc.exact_i64_a);
            pu64(&mut pedn, base_w2); pu64(&mut pedn, base_s2);
            pu64(&mut pedn, self.sc.moe_h);
            pu64(&mut pedn, self.sc.exact_qexp_h);
            pu64(&mut pedn, self.sc.exact_spcnt_h);
            pu64(&mut pedn, self.sc.exact_sp_h);
            pu64(&mut pedn, self.sc.slot_eids_rw + tent_off as u64);
            pu64(&mut pedn, self.sc.slot_eids_rw + k_loc_off as u64);
            pu64(&mut pedn, slot_meta_va);
            pu64(&mut pedn, moe_b16_dst);
            pu32(&mut pedn, HIDDEN_DIM as u32);
            pu32(&mut pedn, inter_loc as u32);
            pu32(&mut pedn, top_k as u32);
            pu32(&mut pedn, lay.w2_bytes as u32);
            pu32(&mut pedn, lay.s2_bytes as u32);
            pu32(&mut pedn, lay.s2_row_stride as u32);
            pu32(&mut pedn, inter_loc as u32);
            self.cmd.push(&k_edn, ((HIDDEN_DIM / 256) as u32, m as u16, 1), pedn, true);
            if use_gpu_ar_bfp64 {
                gpu_ar_moe_out_va = self.append_gpu_ar_bfp64_early_moe_steps(gpu_moe_seq, gpu_moe_slot, m, use_bf16_ar);
            } else if use_gpu_ar_moe {
                gpu_ar_moe_out_va = self.append_gpu_ar_moe_steps(gpu_moe_seq, gpu_moe_slot, m, use_bf16_ar);
            }
        } else if m == 1 && !use_dspark_q2 {
            // Pack single-token local GPU `(slot_eids, slot_rw)` into ZERO-sync sysmem -> VRAM copy!
            let k_loc = per_tok_gpu[0].0.len();
            if k_loc > 0 {
                let mut pack512 = [0u8; 512];
                for (j, (&eid, &rw)) in per_tok_gpu[0].0.iter().zip(per_tok_gpu[0].1.iter()).enumerate() {
                    pack512[j * 4..(j + 1) * 4].copy_from_slice(&slot_lut[eid as usize].to_le_bytes());
                    pack512[256 + j * 4..256 + (j + 1) * 4].copy_from_slice(&rw.to_le_bytes());
                }
                self.write_sys_ctrl(ROUTER_SYSMEM_OFF, &pack512);
                self.push_copy_f32_vec4(self.sys_ctrl_va(ROUTER_SYSMEM_OFF), self.sc.slot_eids_rw, 512 / 16, true);
            }
            let slot_eids_base = self.sc.slot_eids_rw;
            let slot_rw_base = self.sc.slot_eids_rw + 256;

            // Phase 1: `sh_w2` (`beta = 0.0 -> sub_f32`) runs CONCURRENTLY with `moe_sw_m1`
            self.push_fp8(1, self.sc.sh_h, sh2_w, sh2_s, self.sc.sub_f32, HIDDEN_DIM as u32, sh_loc, 1.0, 0.0, true);
            if k_loc > 0 {
                if self.is_iq2 {
                    let k_msw = self.kb.iq2_moe_sw_m1.clone();
                    let mut pm = Vec::with_capacity(72);
                    pu64(&mut pm, self.sc.norm_f16);
                    pu64(&mut pm, base_w1);
                    pu64(&mut pm, base_w3);
                    pu64(&mut pm, self.sc.moe_h);
                    pu64(&mut pm, slot_eids_base);
                    pu64(&mut pm, self.kb.iq2_lut_va);
                    pu32(&mut pm, MOE_INTER as u32);
                    pu32(&mut pm, HIDDEN_DIM as u32);
                    pu32(&mut pm, EXP_IQ2_W_BYTES as u32);
                    pf32(&mut pm, 10.0);
                    pf32(&mut pm, -10.0);
                    self.cmd.push(&k_msw, ((MOE_INTER / 4) as u32, k_loc as u16, 1), pm, false);

                    let k_mdn = self.kb.iq2_moe_dn_add_m1.clone();
                    let mut pd = Vec::with_capacity(64);
                    pu64(&mut pd, self.sc.moe_h);
                    pu64(&mut pd, base_w2);
                    pu64(&mut pd, self.sc.sub_f32);
                    pu64(&mut pd, slot_eids_base);
                    pu64(&mut pd, slot_rw_base);
                    pu64(&mut pd, self.kb.iq2_lut_va);
                    pu32(&mut pd, HIDDEN_DIM as u32);
                    pu32(&mut pd, MOE_INTER as u32);
                    pu32(&mut pd, EXP_IQ2_W_BYTES as u32);
                    pu32(&mut pd, k_loc as u32);
                    self.cmd.push(&k_mdn, ((HIDDEN_DIM / 4) as u32, 1, 1), pd, true);
                } else {
                    let k_msw = self.kb.moe_sw_m1.clone();
                    let mut pm = Vec::with_capacity(80);
                    pu64(&mut pm, self.sc.norm_f16);
                    pu64(&mut pm, base_w1); pu64(&mut pm, base_s1);
                    pu64(&mut pm, base_w3); pu64(&mut pm, base_s3);
                    pu64(&mut pm, self.sc.moe_h);
                    pu64(&mut pm, slot_eids_base);
                    pu32(&mut pm, MOE_INTER as u32);
                    pu32(&mut pm, HIDDEN_DIM as u32);
                    pu32(&mut pm, EXP_W1_BYTES as u32);
                    pu32(&mut pm, EXP_S1_BYTES as u32);
                    pf32(&mut pm, 10.0);
                    pf32(&mut pm, -10.0);
                    self.cmd.push(&k_msw, ((MOE_INTER / 4) as u32, k_loc as u16, 1), pm, false);

                    // Phase 2: `moe_dn_add_m1` adds routed output (`+=`) directly onto `sub_f32`!
                    let k_mdn = self.kb.moe_dn_add_m1.clone();
                    let mut pd = Vec::with_capacity(68);
                    pu64(&mut pd, self.sc.moe_h);
                    pu64(&mut pd, base_w2); pu64(&mut pd, base_s2);
                    pu64(&mut pd, self.sc.sub_f32);
                    pu64(&mut pd, slot_eids_base);
                    pu64(&mut pd, slot_rw_base);
                    pu32(&mut pd, HIDDEN_DIM as u32);
                    pu32(&mut pd, MOE_INTER as u32);
                    pu32(&mut pd, EXP_W2_BYTES as u32);
                    pu32(&mut pd, EXP_S2_BYTES as u32);
                    pu32(&mut pd, k_loc as u32);
                    self.cmd.push(&k_mdn, ((HIDDEN_DIM / 4) as u32, 1, 1), pd, true);
                }
            }
        } else {
            // Silicon-verified GV100 optimal hybrid MoE dispatch:
            // - 1-bank `code32` SoA `IQ2_XXS`: SwiGLU `ind[1..4]` (`45.6/47.0/63.3/75.2us < 83.8us`) + `hmma16` (`g >= 5`);
            //   Down `ind[1..2]` (`26.9/35.5us < 41.8-45.9us < 46.9us`) + `hmma16` (`g >= 3`)!
            // - Native `MXFP4`: SwiGLU `ind[1..6]` + `hmma16` (`g >= 7`); Down `ind[1..3]` + `hmma16` (`g >= 4`)!
            let (sw_max_ind, dn_max_ind, chunk_max) = if use_dspark_q2 {
                (6usize, 6usize, 6usize)
            } else if self.is_iq2 {
                let sw = std::env::var("VOLTA_IQ2_SW_MAX_IND")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4)
                    .clamp(0, 6);
                let dn = std::env::var("VOLTA_IQ2_DN_MAX_IND")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(2)
                    .clamp(0, 6);
                (sw, dn, 16usize)
            } else {
                (6usize, 3usize, 16usize)
            };
            let mut ind_buckets: [Vec<(u32, Vec<(u32, u32, f32)>)>; 6] = Default::default();
            let mut sw_hmma_groups: Vec<(u32, Vec<(u32, u32, f32)>)> = Vec::new();
            let mut dn_hmma_mid: Vec<(u32, Vec<(u32, u32, f32)>)> = Vec::new();
            for &eid in &uniq_local {
                let slot_id = slot_lut[eid as usize];
                if slot_id == u32::MAX { continue; }
                let mut occs: Vec<(u32, u32, f32)> = Vec::new();
                for mi in 0..m {
                    for (j, (&e, &w)) in per_tok_gpu[mi].0.iter().zip(per_tok_gpu[mi].1.iter()).enumerate() {
                        if e == eid {
                            occs.push((mi as u32, (mi * top_k + j) as u32, w));
                        }
                    }
                }
                for chunk in occs.chunks(chunk_max) {
                    let g = chunk.len();
                    if g <= sw_max_ind {
                        ind_buckets[g - 1].push((slot_id, chunk.to_vec()));
                        if g > dn_max_ind {
                            dn_hmma_mid.push((slot_id, chunk.to_vec()));
                        }
                    } else {
                        sw_hmma_groups.push((slot_id, chunk.to_vec()));
                    }
                }
            }

            let mut ind_offs = [0usize; 6];
            let mut cursor = 0usize;
            for b in 0..6 {
                ind_offs[b] = cursor;
                cursor += ind_buckets[b].len() * 128;
            }
            let h_off = cursor;
            let n_sw_hmma = sw_hmma_groups.len();
            let n_dn_hmma = n_sw_hmma + dn_hmma_mid.len();
            let k_loc_off = h_off + n_dn_hmma * 256;
            let mut pack_buf = vec![0u8; k_loc_off + m * 4];
            for b in 0..6 {
                for (gi, (slot_id, occs)) in ind_buckets[b].iter().enumerate() {
                    let off = ind_offs[b] + gi * 128;
                    pack_buf[off..off + 4].copy_from_slice(&slot_id.to_le_bytes());
                    for (r, &(tok_i, dst_s, rw)) in occs.iter().enumerate() {
                        pack_buf[off + 4 + r * 4..off + 8 + r * 4].copy_from_slice(&tok_i.to_le_bytes());
                        pack_buf[off + 28 + r * 4..off + 32 + r * 4].copy_from_slice(&dst_s.to_le_bytes());
                        pack_buf[off + 52 + r * 4..off + 56 + r * 4].copy_from_slice(&rw.to_le_bytes());
                    }
                }
            }
            for (gi, (slot_id, occs)) in sw_hmma_groups.iter().chain(dn_hmma_mid.iter()).enumerate() {
                let off = h_off + gi * 256;
                pack_buf[off..off + 4].copy_from_slice(&slot_id.to_le_bytes());
                pack_buf[off + 4..off + 8].copy_from_slice(&(occs.len() as u32).to_le_bytes());
                for (r, &(tok_i, dst_s, rw)) in occs.iter().enumerate() {
                    pack_buf[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&tok_i.to_le_bytes());
                    pack_buf[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&dst_s.to_le_bytes());
                    pack_buf[off + 136 + r * 4..off + 140 + r * 4].copy_from_slice(&rw.to_le_bytes());
                }
            }
            for mi in 0..m {
                let kl = per_tok_gpu[mi].0.len() as u32;
                pack_buf[k_loc_off + mi * 4..k_loc_off + (mi + 1) * 4].copy_from_slice(&kl.to_le_bytes());
            }
            if !pack_buf.is_empty() {
                // Zero-sync coherent sysmem -> VRAM `copy_f32_vec4` inside the SAME GPU doorbell!
                // Eliminates 40 synchronous `0xC3B5` host-wait DMA roundtrips/step (`-1.7 ms/step`!)
                let pad_len = (pack_buf.len() + 15) & !15;
                pack_buf.resize(pad_len, 0);
                if pad_len <= 131_072 {
                    self.write_sys_ctrl(ROUTER_SYSMEM_OFF, &pack_buf);
                    self.push_copy_f32_vec4(self.sys_ctrl_va(ROUTER_SYSMEM_OFF), self.sc.slot_eids_rw, (pad_len / 16) as u32, true);
                } else {
                    upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.slot_eids_rw, &pack_buf)?;
                }
            }

            // Phase 1: `sh_w2` CONCURRENT with routed SwiGLU kernels!
            self.push_fp8(m, self.sc.sh_h, sh2_w, sh2_s, self.sc.sub_f32, HIDDEN_DIM as u32, sh_loc, 1.0, 0.0, true);
            if self.is_iq2 {
                for b in 0..6 {
                    if !ind_buckets[b].is_empty() {
                        let k_msw = self.kb.iq2_moe_sw_ind[b].clone();
                        let mut pm = Vec::with_capacity(72);
                        pu64(&mut pm, self.sc.norm_f16);
                        pu64(&mut pm, base_w1);
                        pu64(&mut pm, base_w3);
                        pu64(&mut pm, self.sc.moe_h);
                        pu64(&mut pm, self.sc.slot_eids_rw + ind_offs[b] as u64);
                        pu64(&mut pm, self.kb.iq2_lut_va);
                        pu32(&mut pm, MOE_INTER as u32);
                        pu32(&mut pm, HIDDEN_DIM as u32);
                        pu32(&mut pm, EXP_IQ2_W_BYTES as u32);
                        pf32(&mut pm, 10.0);
                        pf32(&mut pm, -10.0);
                        self.cmd.push(&k_msw, ((MOE_INTER / 4) as u32, ind_buckets[b].len() as u16, 1), pm, false);
                    }
                }
                if n_sw_hmma > 0 {
                    let k_msw = self.kb.iq2_moe_sw_hmma16.clone();
                    let mut pm = Vec::with_capacity(72);
                    pu64(&mut pm, self.sc.norm_f16);
                    pu64(&mut pm, base_w1);
                    pu64(&mut pm, base_w3);
                    pu64(&mut pm, self.sc.moe_h);
                    pu64(&mut pm, self.sc.slot_eids_rw + h_off as u64);
                    pu64(&mut pm, self.kb.iq2_lut_va);
                    pu32(&mut pm, MOE_INTER as u32);
                    pu32(&mut pm, HIDDEN_DIM as u32);
                    pu32(&mut pm, EXP_IQ2_W_BYTES as u32);
                    pf32(&mut pm, 10.0);
                    pf32(&mut pm, -10.0);
                    self.cmd.push(&k_msw, ((MOE_INTER / 16) as u32, n_sw_hmma as u16, 1), pm, false);
                }
                let mut any_dn = false;
                for b in 0..dn_max_ind {
                    if !ind_buckets[b].is_empty() {
                        let k_mdn = self.kb.iq2_moe_dn_ind[b].clone();
                        let mut pd = Vec::with_capacity(52);
                        pu64(&mut pd, self.sc.moe_h);
                        pu64(&mut pd, base_w2);
                        pu64(&mut pd, self.sc.moe_y_tmp);
                        pu64(&mut pd, self.sc.slot_eids_rw + ind_offs[b] as u64);
                        pu64(&mut pd, self.kb.iq2_lut_va);
                        pu32(&mut pd, HIDDEN_DIM as u32);
                        pu32(&mut pd, MOE_INTER as u32);
                        pu32(&mut pd, EXP_IQ2_W_BYTES as u32);
                        self.cmd.push(&k_mdn, ((HIDDEN_DIM / 4) as u32, ind_buckets[b].len() as u16, 1), pd, !any_dn);
                        any_dn = true;
                    }
                }
                if n_dn_hmma > 0 {
                    let k_mdn = self.kb.iq2_moe_dn_hmma16.clone();
                    let mut pd = Vec::with_capacity(52);
                    pu64(&mut pd, self.sc.moe_h);
                    pu64(&mut pd, base_w2);
                    pu64(&mut pd, self.sc.moe_y_tmp);
                    pu64(&mut pd, self.sc.slot_eids_rw + h_off as u64);
                    pu64(&mut pd, self.kb.iq2_lut_va);
                    pu32(&mut pd, HIDDEN_DIM as u32);
                    pu32(&mut pd, MOE_INTER as u32);
                    pu32(&mut pd, EXP_IQ2_W_BYTES as u32);
                    self.cmd.push(&k_mdn, ((HIDDEN_DIM / 32) as u32, n_dn_hmma as u16, 1), pd, !any_dn);
                    any_dn = true;
                }
                if bf16_ar_direct {
                    // Fused vectorized `LDG.E.128` MoE reduce + BF16 pack straight into `moe_bf16_dst` (-40 launches/step)!
                    let k_red = self.kb.moe_reduce_add_bf16.clone();
                    let mut pr = Vec::with_capacity(40);
                    pu64(&mut pr, self.sc.sub_f32);
                    pu64(&mut pr, self.sc.moe_y_tmp);
                    pu64(&mut pr, self.sc.slot_eids_rw + k_loc_off as u64);
                    pu64(&mut pr, moe_bf16_dst);
                    pu32(&mut pr, (HIDDEN_DIM / 4) as u32);
                    pu32(&mut pr, top_k as u32);
                    self.cmd.push(&k_red, (((HIDDEN_DIM / 4 + 255) / 256) as u32, m as u16, 1), pr, true);
                } else if any_dn {
                    let k_red = self.kb.moe_reduce_add.clone();
                    let mut pr = Vec::with_capacity(32);
                    pu64(&mut pr, self.sc.sub_f32);
                    pu64(&mut pr, self.sc.moe_y_tmp);
                    pu64(&mut pr, self.sc.slot_eids_rw + k_loc_off as u64);
                    pu32(&mut pr, HIDDEN_DIM as u32);
                    pu32(&mut pr, top_k as u32);
                    self.cmd.push(&k_red, ((HIDDEN_DIM / 256) as u32, m as u16, 1), pr, true);
                }
            } else if use_dspark_q2 {
                // PR #33 Pillar 2B: Compact `Q2` (`2.5 bpw`, `-41%` VRAM & HBM) grouped indirect DSpark MoE!
                for b in 0..6 {
                    if !ind_buckets[b].is_empty() {
                        let k_msw = self.kb.q2_moe_sw_ind[b].clone();
                        let mut pm = Vec::with_capacity(80);
                        pu64(&mut pm, self.sc.norm_f16);
                        pu64(&mut pm, base_w1); pu64(&mut pm, base_s1);
                        pu64(&mut pm, base_w3); pu64(&mut pm, base_s3);
                        pu64(&mut pm, self.sc.moe_h);
                        pu64(&mut pm, self.sc.slot_eids_rw + ind_offs[b] as u64);
                        pu32(&mut pm, MOE_INTER as u32);
                        pu32(&mut pm, HIDDEN_DIM as u32);
                        pu32(&mut pm, EXP_Q2_W1_BYTES as u32);
                        pu32(&mut pm, EXP_Q2_S1_BYTES as u32);
                        pf32(&mut pm, 10.0);
                        pf32(&mut pm, -10.0);
                        self.cmd.push(&k_msw, ((MOE_INTER / 4) as u32, ind_buckets[b].len() as u16, 1), pm, false);
                    }
                }
                let mut any_dn = false;
                for b in 0..6 {
                    if !ind_buckets[b].is_empty() {
                        let k_mdn = self.kb.q2_moe_dn_ind[b].clone();
                        let mut pd = Vec::with_capacity(56);
                        pu64(&mut pd, self.sc.moe_h);
                        pu64(&mut pd, base_w2); pu64(&mut pd, base_s2);
                        pu64(&mut pd, self.sc.moe_y_tmp);
                        pu64(&mut pd, self.sc.slot_eids_rw + ind_offs[b] as u64);
                        pu32(&mut pd, HIDDEN_DIM as u32);
                        pu32(&mut pd, MOE_INTER as u32);
                        pu32(&mut pd, EXP_Q2_W2_BYTES as u32);
                        pu32(&mut pd, EXP_Q2_S2_BYTES as u32);
                        self.cmd.push(&k_mdn, ((HIDDEN_DIM / 4) as u32, ind_buckets[b].len() as u16, 1), pd, !any_dn);
                        any_dn = true;
                    }
                }
                if bf16_ar_direct {
                    let k_red = self.kb.moe_reduce_add_bf16.clone();
                    let mut pr = Vec::with_capacity(40);
                    pu64(&mut pr, self.sc.sub_f32);
                    pu64(&mut pr, self.sc.moe_y_tmp);
                    pu64(&mut pr, self.sc.slot_eids_rw + k_loc_off as u64);
                    pu64(&mut pr, moe_bf16_dst);
                    pu32(&mut pr, (HIDDEN_DIM / 4) as u32);
                    pu32(&mut pr, top_k as u32);
                    self.cmd.push(&k_red, (((HIDDEN_DIM / 4 + 255) / 256) as u32, m as u16, 1), pr, true);
                } else if any_dn {
                    let k_red = self.kb.moe_reduce_add.clone();
                    let mut pr = Vec::with_capacity(32);
                    pu64(&mut pr, self.sc.sub_f32);
                    pu64(&mut pr, self.sc.moe_y_tmp);
                    pu64(&mut pr, self.sc.slot_eids_rw + k_loc_off as u64);
                    pu32(&mut pr, HIDDEN_DIM as u32);
                    pu32(&mut pr, top_k as u32);
                    self.cmd.push(&k_red, ((HIDDEN_DIM / 256) as u32, m as u16, 1), pr, true);
                }
            } else {
                for b in 0..6 {
                    if !ind_buckets[b].is_empty() {
                        let k_msw = self.kb.moe_sw_ind[b].clone();
                        let mut pm = Vec::with_capacity(80);
                        pu64(&mut pm, self.sc.norm_f16);
                        pu64(&mut pm, base_w1); pu64(&mut pm, base_s1);
                        pu64(&mut pm, base_w3); pu64(&mut pm, base_s3);
                        pu64(&mut pm, self.sc.moe_h);
                        pu64(&mut pm, self.sc.slot_eids_rw + ind_offs[b] as u64);
                        pu32(&mut pm, MOE_INTER as u32);
                        pu32(&mut pm, HIDDEN_DIM as u32);
                        pu32(&mut pm, EXP_W1_BYTES as u32);
                        pu32(&mut pm, EXP_S1_BYTES as u32);
                        pf32(&mut pm, 10.0);
                        pf32(&mut pm, -10.0);
                        self.cmd.push(&k_msw, ((MOE_INTER / 4) as u32, ind_buckets[b].len() as u16, 1), pm, false);
                    }
                }
                if n_sw_hmma > 0 {
                    let k_msw = self.kb.moe_sw_hmma16.clone();
                    let mut pm = Vec::with_capacity(80);
                    pu64(&mut pm, self.sc.norm_f16);
                    pu64(&mut pm, base_w1); pu64(&mut pm, base_s1);
                    pu64(&mut pm, base_w3); pu64(&mut pm, base_s3);
                    pu64(&mut pm, self.sc.moe_h);
                    pu64(&mut pm, self.sc.slot_eids_rw + h_off as u64);
                    pu32(&mut pm, MOE_INTER as u32);
                    pu32(&mut pm, HIDDEN_DIM as u32);
                    pu32(&mut pm, EXP_W1_BYTES as u32);
                    pu32(&mut pm, EXP_S1_BYTES as u32);
                    pf32(&mut pm, 10.0);
                    pf32(&mut pm, -10.0);
                    self.cmd.push(&k_msw, ((MOE_INTER / 32) as u32, n_sw_hmma as u16, 1), pm, false);
                }

                // Phase 2: `moe_dn_ind[0..3]` (`g = 1..=3`) AND `moe_dn_hmma16` (`g >= 4`) CONCURRENTLY -> `moe_y_tmp`!
                let mut any_dn = false;
                for b in 0..dn_max_ind {
                    if !ind_buckets[b].is_empty() {
                        let k_mdn = self.kb.moe_dn_ind[b].clone();
                        let mut pd = Vec::with_capacity(56);
                        pu64(&mut pd, self.sc.moe_h);
                        pu64(&mut pd, base_w2); pu64(&mut pd, base_s2);
                        pu64(&mut pd, self.sc.moe_y_tmp);
                        pu64(&mut pd, self.sc.slot_eids_rw + ind_offs[b] as u64);
                        pu32(&mut pd, HIDDEN_DIM as u32);
                        pu32(&mut pd, MOE_INTER as u32);
                        pu32(&mut pd, EXP_W2_BYTES as u32);
                        pu32(&mut pd, EXP_S2_BYTES as u32);
                        self.cmd.push(&k_mdn, ((HIDDEN_DIM / 4) as u32, ind_buckets[b].len() as u16, 1), pd, !any_dn);
                        any_dn = true;
                    }
                }
                if n_dn_hmma > 0 {
                    let k_mdn = self.kb.moe_dn_hmma16.clone();
                    let mut pd = Vec::with_capacity(56);
                    pu64(&mut pd, self.sc.moe_h);
                    pu64(&mut pd, base_w2); pu64(&mut pd, base_s2);
                    pu64(&mut pd, self.sc.moe_y_tmp);
                    pu64(&mut pd, self.sc.slot_eids_rw + h_off as u64);
                    pu32(&mut pd, HIDDEN_DIM as u32);
                    pu32(&mut pd, MOE_INTER as u32);
                    pu32(&mut pd, EXP_W2_BYTES as u32);
                    pu32(&mut pd, EXP_S2_BYTES as u32);
                    self.cmd.push(&k_mdn, ((HIDDEN_DIM / 32) as u32, n_dn_hmma as u16, 1), pd, !any_dn);
                    any_dn = true;
                }

                // Phase 3: ONE coalesced `moe_reduce_add` (or fused BF16 pack straight into `moe_bf16_dst`!)
                if bf16_ar_direct {
                    let k_red = self.kb.moe_reduce_add_bf16.clone();
                    let mut pr = Vec::with_capacity(40);
                    pu64(&mut pr, self.sc.sub_f32);
                    pu64(&mut pr, self.sc.moe_y_tmp);
                    pu64(&mut pr, self.sc.slot_eids_rw + k_loc_off as u64);
                    pu64(&mut pr, moe_bf16_dst);
                    pu32(&mut pr, (HIDDEN_DIM / 4) as u32);
                    pu32(&mut pr, top_k as u32);
                    self.cmd.push(&k_red, (((HIDDEN_DIM / 4 + 255) / 256) as u32, m as u16, 1), pr, true);
                } else if any_dn {
                    let k_red = self.kb.moe_reduce_add.clone();
                    let mut pr = Vec::with_capacity(32);
                    pu64(&mut pr, self.sc.sub_f32);
                    pu64(&mut pr, self.sc.moe_y_tmp);
                    pu64(&mut pr, self.sc.slot_eids_rw + k_loc_off as u64);
                    pu32(&mut pr, HIDDEN_DIM as u32);
                    pu32(&mut pr, top_k as u32);
                    self.cmd.push(&k_red, ((HIDDEN_DIM / 256) as u32, m as u16, 1), pr, true);
                }
            }
        }
        if !use_exact_moe {
            if bf16_ar_direct {
                // `m > 1` already wrote packed BF16 directly into `ar_out_va` via `moe_reduce_add_bf16`!
                if m == 1 {
                    self.push_f32_to_bf16_pack(self.sc.sub_f32, self.ar_out_va, (m * HIDDEN_DIM / 4) as u32, true);
                }
            } else if use_bf16_ar {
                self.push_f32_to_bf16_pack(self.sc.sub_f32, self.sc.o_f16, (m * HIDDEN_DIM / 4) as u32, true);
            } else {
                // Fused `copy_f32_vec4` (`STG.E.128.SYS`) -> coherent sysmem `ar_out_va` in the SAME GPU doorbell!
                self.push_copy_f32_vec4(self.sc.sub_f32, self.ar_out_va, (m * HIDDEN_DIM / 4) as u32, true);
            }
        }
        if !is_mtp && self.dprof.enabled {
            self.dprof.moe_launches += self.cmd.op_count as u64;
        }
        } // end `if !use_gpu_route`
        if !is_mtp && self.dprof.enabled {
            self.dprof.moe_prep_us += t_d_prep.elapsed().as_secs_f64() * 1e6;
        }

        let mut moe_sub_va = if bf16_ar_direct || use_exact_moe || !use_bf16_ar { self.ar_in_va } else { self.sc.o_f16 };
        if use_p2p_moe {
            // 100% GPU-resident layer across all 4 ranks -> Zero-CPU PCIe BAR1 P2P AllReduce fused straight into next layer!
            moe_sub_va = self.run_p2p_bf16_ar(m * HIDDEN_DIM, false, is_mtp)?;
            run_deferred_slru_and_promo(self, &mut pending_promo_deferred, &mut slru_bookkeeping_done)?;
            if !is_mtp {
                if self.dprof.enabled {
                    self.dprof.moe_gpu_only_cnt += 1;
                }
                self.t_moe_us += t_blk_moe.elapsed().as_secs_f64() * 1e6;
            }
        } else {
            let mut fused_cpu_delta_ptr: Option<*const f32> = None;
            let mut fused_cpu_binned16_ptr: Option<*const BinnedAcc16> = None;
            let mut fused_cpu_tok_mask: u32 = 0;
            let mut cpu_cold_published = false;
            // PR #27 Pillar 2: `TP=4` intra-socket CPU cold expert deduplication (`R0` runs Node 0 `[0..1152]` across
            // all 20 Node-0 cores; `R2` runs Node 1 `[1152..2304]` across all 20 Node-1 cores; `R1`/`R3` hand off their
            // `div_k == 0` lists and skip CPU work!). Cuts `acts_x` 2×, eliminates thread-pool contention, and cuts AR
            // CPU `BinnedAcc16` inputs 4 -> 2 while staying 100% NUMA-local and 100% bit-exact even across async promos!
            let tp4_cold_dedup_active = !is_mtp && use_exact_moe && use_cpu_cold && self.tp4_cold_dedup;
            if cpu_eids.is_empty() && !tp4_cold_dedup_active {
                let t_mg = Instant::now();
                if use_gpu_route {
                    if use_gpu_ar_moe {
                        self.gpu_ar.as_ref().unwrap().publish_cpu_cold_ready(gpu_moe_seq, 0);
                        cpu_cold_published = true;
                    }
                    run_deferred_slru_and_promo(self, &mut pending_promo_deferred, &mut slru_bookkeeping_done)?;
                    if !use_gpu_ar_moe {
                        if let Some(sem) = pre_kicked_gpu_sem {
                            self.dev.compute_wait(sem).map_err(|e| {
                                format!("{e} [gpu_route_only L{layer_id} R{} m={m} exact={use_exact_moe}]", self.rank)
                            })?;
                        }
                    }
                } else {
                    let g_sem = self.cmd.kick_async(&mut self.dev).map_err(|e| {
                        format!("{e} [gpu_only L{layer_id} R{} m={m} exact={use_exact_moe}]", self.rank)
                    })?;
                    if use_gpu_ar_moe {
                        self.gpu_ar.as_ref().unwrap().publish_cpu_cold_ready(gpu_moe_seq, 0);
                        cpu_cold_published = true;
                    }
                    run_deferred_slru_and_promo(self, &mut pending_promo_deferred, &mut slru_bookkeeping_done)?;
                    if !use_gpu_ar_moe {
                        if let Some(sem) = g_sem {
                            self.dev.compute_wait(sem).map_err(|e| {
                                format!("{e} [gpu_only_wait L{layer_id} R{} m={m} exact={use_exact_moe}]", self.rank)
                            })?;
                        }
                        if !use_exact_moe && use_bf16_ar && !bf16_ar_direct {
                            self.dev.dma_copy(self.ar_out_va, self.sc.o_f16, m * HIDDEN_DIM * 2)?;
                        }
                    }
                }
                if !is_mtp && self.dprof.enabled {
                    self.dprof.moe_gpu_only_us += t_mg.elapsed().as_secs_f64() * 1e6;
                    self.dprof.moe_gpu_only_cnt += 1;
                }
            } else {
            // TRUE OVERLAP: Kick GPU async (runs `sh_w2` + hot resident/staging experts on HBM2), then run ALL
            // cold experts (and Divisible Expert CPU tails!) CONCURRENTLY in ONE NUMA-strict AVX-512 dispatch!
            let gpu_sem = if use_gpu_route {
                pre_kicked_gpu_sem
            } else {
                self.cmd.kick_async(&mut self.dev).map_err(|e| {
                    format!("{e} [kick_async L{layer_id} R{} m={m} exact={use_exact_moe} cpu_cnt={}]", self.rank, cpu_eids.len())
                })?
            };
            let t_mc = Instant::now();
            let mut ran_cpu_cold = !cpu_eids.is_empty();
            let numa_opt = if self.numa_store.is_some() || self.numa_store_2bit.is_some() {
                Some(self.numa_node)
            } else {
                None
            };
            let x_f16: &[u16] = unsafe {
                let p = self.dev.buf(self.ar_out_id).cpu_ptr.add(NORM_SYSMEM_OFF) as *const u16;
                std::slice::from_raw_parts(p, m * HIDDEN_DIM)
            };
            let need_delta = m * HIDDEN_DIM;
            if !use_exact_moe {
                if self.cpu_delta_buf.len() < need_delta {
                    self.cpu_delta_buf.resize(need_delta, 0.0);
                }
                self.cpu_delta_buf[..need_delta].fill(0.0);
            }
            let _cpu_moe_guard = if ran_cpu_cold || tp4_cold_dedup_active {
                Some(SocketCpuMoeGuard::enter(&self.hub, self.numa_node))
            } else {
                None
            };
            if self.is_iq2 {
                let cpu_delta = &mut self.cpu_delta_buf[..need_delta];
                let mut iq2_jobs: Vec<CpuIq2ExpertJob<'_>> = Vec::with_capacity(cpu_eids.len());
                for &eid in &cpu_eids {
                    let mut occs = Vec::new();
                    for mi in 0..m {
                        for (&e, &w) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                            if e == eid {
                                occs.push((mi, w));
                            }
                        }
                    }
                    if occs.is_empty() {
                        continue;
                    }
                    let (w1, w3, w2) = if let Some((a, b, c)) =
                        self.numa_store.as_ref().and_then(|ns| ns.iq2_slices(layer_id, eid))
                    {
                        (a, b, c)
                    } else {
                        let pfx = format!("layers.{layer_id}.ffn.experts.{eid}");
                        (
                            weights.bytes(&format!("{pfx}.w1.weight"))?.1,
                            weights.bytes(&format!("{pfx}.w3.weight"))?.1,
                            weights.bytes(&format!("{pfx}.w2.weight"))?.1,
                        )
                    };
                    iq2_jobs.push(CpuIq2ExpertJob { w1, w3, w2, occs });
                }
                self.cpu_pool.exec_cold_iq2_experts_numa(self.rank, numa_opt, m, x_f16, &iq2_jobs, cpu_delta);
            } else if use_exact_moe {
                // PR #24/27 Zero-Copy 2-Bit AVX-512-VNNI Exact CPU Cold + Socket Deduplication -> `BinnedAcc16`!
                let ns2 = self
                    .numa_store_2bit
                    .as_ref()
                    .ok_or_else(|| "Exact2Bit CPU cold requires NumaExpertStore2Bit".to_string())?;
                let mut jobs2: Vec<CpuExact2BitJob<'_>> = Vec::with_capacity(cpu_2bit_work.len() * 2);
                if tp4_cold_dedup_active {
                    self.socket_cold_seq = self.socket_cold_seq.wrapping_add(1).max(1);
                    let seq = self.socket_cold_seq;
                    if (self.rank & 1) == 1 {
                        // Odd rank (`R1` on Node 0, `R3` on Node 1): hand off all `div_k == 0` cold experts to socket leader!
                        self.peer_cold_eids_scratch.clear();
                        for &(eid, div_k) in &cpu_2bit_work {
                            if div_k == 0 {
                                self.peer_cold_eids_scratch.push(eid);
                            }
                        }
                        self.hub.handoff_socket_cold_send(self.rank, seq, &self.peer_cold_eids_scratch);
                        // Execute ONLY divisible tails (`div_k > 0`, empty when `VOLTA_STAGING_PREFETCH=0`!)
                        for &(eid, div_k) in &cpu_2bit_work {
                            if div_k == 0 {
                                continue;
                            }
                            let mut occs = Vec::new();
                            for mi in 0..m {
                                for (&e, &w) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                                    if e == eid {
                                        occs.push((mi, w));
                                    }
                                }
                            }
                            if occs.is_empty() {
                                continue;
                            }
                            let (w1, w3, w2) = ns2.expert_div_tail_view(layer_id, eid, div_k).ok_or_else(|| {
                                format!("NumaExpertStore2Bit missing div tail (L{layer_id}, E{eid}, div_k={div_k})")
                            })?;
                            jobs2.push(CpuExact2BitJob { w1, w3, w2, occs });
                        }
                    } else {
                        // Even socket leader (`R0` on Node 0, `R2` on Node 1): receive peer's `div_k == 0` cold experts
                        // and execute BOTH `[0..576]` + `[576..1152]` (or `[1152..1728]` + `[1728..2304]`) in ONE dispatch!
                        self.hub.handoff_socket_cold_recv(self.rank, seq, &mut self.peer_cold_eids_scratch);
                        for &(eid, div_k) in &cpu_2bit_work {
                            let mut occs = Vec::new();
                            for mi in 0..m {
                                for (&e, &w) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                                    if e == eid {
                                        occs.push((mi, w));
                                    }
                                }
                            }
                            if occs.is_empty() {
                                continue;
                            }
                            let view = if div_k > 0 {
                                ns2.expert_div_tail_view(layer_id, eid, div_k)
                            } else {
                                ns2.expert_view(layer_id, eid)
                            };
                            let (w1, w3, w2) = view.ok_or_else(|| {
                                format!("NumaExpertStore2Bit missing view (L{layer_id}, E{eid}, div_k={div_k})")
                            })?;
                            jobs2.push(CpuExact2BitJob { w1, w3, w2, occs });
                        }
                        if !self.peer_cold_eids_scratch.is_empty() {
                            let peer_ns2 = self
                                .peer_numa_store_2bit
                                .as_ref()
                                .ok_or_else(|| "TP4 cold dedup missing peer_numa_store_2bit".to_string())?;
                            for &eid in &self.peer_cold_eids_scratch {
                                let mut occs = Vec::new();
                                for mi in 0..m {
                                    for (&e, &w) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                                        if e == eid {
                                            occs.push((mi, w));
                                        }
                                    }
                                }
                                if occs.is_empty() {
                                    continue;
                                }
                                let (w1, w3, w2) = peer_ns2.expert_view(layer_id, eid).ok_or_else(|| {
                                    format!("Peer NumaExpertStore2Bit missing view (L{layer_id}, E{eid})")
                                })?;
                                jobs2.push(CpuExact2BitJob { w1, w3, w2, occs });
                            }
                        }
                    }
                } else {
                    for &(eid, div_k) in &cpu_2bit_work {
                        let mut occs = Vec::new();
                        for mi in 0..m {
                            for (&e, &w) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                                if e == eid {
                                    occs.push((mi, w));
                                }
                            }
                        }
                        if occs.is_empty() {
                            continue;
                        }
                        let view = if div_k > 0 {
                            ns2.expert_div_tail_view(layer_id, eid, div_k)
                        } else {
                            ns2.expert_view(layer_id, eid)
                        };
                        let (w1, w3, w2) = view.ok_or_else(|| {
                            format!("NumaExpertStore2Bit missing view (L{layer_id}, E{eid}, div_k={div_k})")
                        })?;
                        jobs2.push(CpuExact2BitJob { w1, w3, w2, occs });
                    }
                }
                ran_cpu_cold = !jobs2.is_empty();
                if ran_cpu_cold {
                    struct ClearSocketBusy<'a>(&'a AllReduceHub, usize, bool);
                    impl Drop for ClearSocketBusy<'_> {
                        fn drop(&mut self) {
                            if self.2 {
                                self.0.set_socket_cpu_busy(self.1, false);
                            }
                        }
                    }
                    let advertise_busy = tp4_cold_dedup_active && (self.rank & 1) == 0;
                    if advertise_busy {
                        self.hub.set_socket_cpu_busy(self.numa_node, true);
                    }
                    let _busy_guard = ClearSocketBusy(&self.hub, self.numa_node, advertise_busy);
                    if use_gpu_ar_moe {
                        // PR #36 Pillar 2 (CPU-as-5th-Rank): Xeon AVX-512 writes `BinnedAcc16` DIRECTLY into
                        // NUMA-local zero-copy pinned sysmem `moe_cpu_b16[slot]` -> `publish_cpu_cold_ready` wakes Volta PBDMA!
                        let dst_b16 = self.gpu_ar.as_mut().unwrap().moe_cpu_slice_mut(gpu_moe_slot, need_delta);
                        fused_cpu_tok_mask = self.cpu_pool.exec_cold_experts_exact_2bit_dims_numa_masked(
                            self.rank,
                            numa_opt,
                            HIDDEN_DIM,
                            m,
                            x_f16,
                            &jobs2,
                            dst_b16,
                            false,
                        );
                        if use_gpu_ar_bfp64 {
                            self.gpu_ar.as_mut().unwrap().encode_and_publish_cpu_cold_bfp64(
                                gpu_moe_slot,
                                gpu_moe_seq,
                                m,
                                HIDDEN_DIM,
                                fused_cpu_tok_mask,
                            );
                        } else {
                            self.gpu_ar.as_ref().unwrap().publish_cpu_cold_ready(gpu_moe_seq, fused_cpu_tok_mask);
                        }
                        cpu_cold_published = true;
                    } else {
                        if self.cpu_binned16_buf.len() < need_delta {
                            self.cpu_binned16_buf.resize(need_delta, BinnedAcc16::ZERO);
                        }
                        fused_cpu_tok_mask = self.cpu_pool.exec_cold_experts_exact_2bit_dims_numa_masked(
                            self.rank,
                            numa_opt,
                            HIDDEN_DIM,
                            m,
                            x_f16,
                            &jobs2,
                            &mut self.cpu_binned16_buf[..need_delta],
                            false,
                        );
                        fused_cpu_binned16_ptr = if fused_cpu_tok_mask != 0 {
                            Some(self.cpu_binned16_buf.as_ptr())
                        } else {
                            None
                        };
                    }
                } else if use_gpu_ar_moe {
                    // No cold CPU jobs on this rank (e.g. odd rank under `tp4_cold_dedup`) -> release `mask = 0` immediately!
                    self.gpu_ar.as_ref().unwrap().publish_cpu_cold_ready(gpu_moe_seq, 0);
                    cpu_cold_published = true;
                }
            } else {
                let mut cpu_jobs: Vec<CpuExpertJob<'_>> = Vec::with_capacity(cpu_eids.len());
                for &eid in &cpu_eids {
                    let mut occs = Vec::new();
                    for mi in 0..m {
                        for (&e, &w) in per_tok_local[mi].0.iter().zip(per_tok_local[mi].1.iter()) {
                            if e == eid {
                                occs.push((mi, w));
                            }
                        }
                    }
                    if occs.is_empty() {
                        continue;
                    }
                    let (w1, s1, w3, s3, w2, s2) = if is_mtp {
                        let ds = self.dspark.as_ref().unwrap();
                        let ci = ds.cold_ram_idx[layer_idx][eid as usize] as usize;
                        let ce = &ds.cold_ram[layer_idx][ci];
                        (&ce.w1[..], &ce.s1[..], &ce.w3[..], &ce.s3[..], &ce.w2[..], &ce.s2[..])
                    } else if let Some((a, b, c, d, e, f)) =
                        self.numa_store.as_ref().and_then(|ns| ns.mxfp4_slices(layer_id, eid))
                    {
                        (a, b, c, d, e, f)
                    } else {
                        let pfx = format!("layers.{layer_id}.ffn.experts.{eid}");
                        (
                            weights.bytes(&format!("{pfx}.w1.weight"))?.1,
                            weights.bytes(&format!("{pfx}.w1.scale"))?.1,
                            weights.bytes(&format!("{pfx}.w3.weight"))?.1,
                            weights.bytes(&format!("{pfx}.w3.scale"))?.1,
                            weights.bytes(&format!("{pfx}.w2.weight"))?.1,
                            weights.bytes(&format!("{pfx}.w2.scale"))?.1,
                        )
                    };
                    cpu_jobs.push(CpuExpertJob { w1, s1, w3, s3, w2, s2, occs });
                }
                let cpu_delta = &mut self.cpu_delta_buf[..need_delta];
                self.cpu_pool.exec_cold_experts_numa(self.rank, numa_opt, m, x_f16, &cpu_jobs, cpu_delta);
            }

            let cpu_elapsed_us = t_mc.elapsed().as_secs_f64() * 1e6;
            drop(_cpu_moe_guard);
            if !is_mtp && self.dprof.enabled && ran_cpu_cold {
                self.dprof.moe_cpu_cold_us += cpu_elapsed_us;
                self.dprof.moe_cpu_cnt += 1;
            }
            // PR #35 Pillar 3A: Hide SLRU epoch resolution & promo-packer polling behind GPU tail!
            // (`handoff_socket_cold_send` on odd ranks and `exec_cold_experts` on even leaders ALREADY finished!)
            run_deferred_slru_and_promo(self, &mut pending_promo_deferred, &mut slru_bookkeeping_done)?;

            let t_mt = Instant::now();
            if use_gpu_ar_moe {
                // Under PR #36 GPU-Resident MoE AR, Volta runs Stage 1 -> Stage 2 -> Bcast asynchronously without host sync!
                // Wait on `MOE_GPU_SIG` ONLY if `cold_coop` needs exact GPU wait telemetry.
                if cold_coop_kind.is_some() {
                    self.gpu_ar.as_ref().unwrap().wait_moe_gpu_sig(gpu_moe_seq)?;
                }
            } else if let Some(sem) = gpu_sem {
                self.dev.compute_wait(sem).map_err(|e| {
                    format!("{e} [compute_wait L{layer_id} R{} m={m} exact={use_exact_moe} cpu_cnt={}]", self.rank, cpu_eids.len())
                })?;
            }
            let gpu_tail_us = t_mt.elapsed().as_secs_f64() * 1e6;
            if let Some(ck) = cold_coop_kind {
                // `gpu_total_us = cpu_elapsed_us + gpu_tail_us` when GPU finished after CPU,
                // or `< cpu_elapsed_us` when `gpu_tail_us ≈ 0` (CPU was the bottleneck!).
                let est_gpu_us = if gpu_tail_us > 15.0 {
                    cpu_elapsed_us + gpu_tail_us
                } else {
                    (cpu_elapsed_us - 20.0).max(0.0)
                };
                self.cold_coop.observe_wait(ck, est_gpu_us, cpu_elapsed_us);
            }
            if !is_mtp && self.dprof.enabled {
                if ran_cpu_cold {
                    self.dprof.moe_gpu_tail_us += gpu_tail_us;
                } else {
                    self.dprof.moe_gpu_only_us += gpu_tail_us;
                    self.dprof.moe_gpu_only_cnt += 1;
                }
            }
            // Under `tp4_cold_dedup`, once odd rank (`R1` Core 4 / `R3` Core 28) finishes GPU MoE,
            // cooperatively help socket leader (`R0`/`R2`) finish Node 0/1 CPU cold experts (all 22 cores/socket active!).
            if tp4_cold_dedup_active && !ran_cpu_cold && (self.rank & 1) == 1 {
                let leader_slot = self.rank & !1;
                while self.hub.is_socket_cpu_busy(self.numa_node) {
                    if !self.cpu_pool.try_help_slot_once(leader_slot, self.numa_node) {
                        std::hint::spin_loop();
                    }
                }
            }
            if !use_exact_moe {
                if use_bf16_ar {
                    if !bf16_ar_direct {
                        self.dev.dma_copy(self.ar_out_va, self.sc.o_f16, m * HIDDEN_DIM * 2)?;
                    }
                    if bf16_ar_direct && self.ar_fuse_cpu {
                        // PR #20 Fused 5th-participant CPU delta: merged in parallel inside `AllReduceHub` (0 serial pass, 1 BF16 round!)
                        fused_cpu_delta_ptr = Some(self.cpu_delta_buf.as_ptr());
                    } else {
                        let ar_out_u16 = unsafe {
                            std::slice::from_raw_parts_mut(self.dev.buf(self.ar_out_id).cpu_ptr as *mut u16, m * HIDDEN_DIM)
                        };
                        unsafe {
                            dyalith_cpu::cpu_moe_avx512::add_f32_to_bf16_inplace_avx512(
                                ar_out_u16.as_mut_ptr(),
                                self.cpu_delta_buf.as_ptr(),
                                m * HIDDEN_DIM,
                            );
                        }
                    }
                } else {
                    // Add CPU cold-expert delta directly onto GPU's `ar_out` in coherent L3 host sysmem (`~2 µs`)!
                    let ar_out_f32 = unsafe {
                        std::slice::from_raw_parts_mut(self.dev.buf(self.ar_out_id).cpu_ptr as *mut f32, m * HIDDEN_DIM)
                    };
                    for i in 0..need_delta {
                        ar_out_f32[i] += self.cpu_delta_buf[i];
                    }
                }
            }
        }

            // Guarantee every rank publishes its CPU-5th-rank ready signal when `use_gpu_ar_moe` is active!
            if use_gpu_ar_moe && !cpu_cold_published {
                self.gpu_ar.as_ref().unwrap().publish_cpu_cold_ready(gpu_moe_seq, 0);
            }
            // Release any pinned StagingRing slots for `layer_id` and fire `l+1` background COPY2 DMA BEFORE AR+Attn(l+1)!
            // Pass `min_pop_deadline = layer_id + 2` so we NEVER start a hopeless `L+1` pack after `MoE(L)` has already finished!
            if !is_mtp {
                if let Some(ref mut ring) = self.staging_ring {
                    if use_gpu_ar_moe {
                        self.gpu_ar.as_ref().unwrap().wait_moe_gpu_sig(gpu_moe_seq)?;
                    }
                    ring.release_layer(layer_id as u16);
                }
                self.poll_staging_and_promo(layer_id + 1, layer_id + 2)?;
            }

            // One-Shot Zero-NCCL AllReduce of global FFN output (`routed + shared + fused cpu_delta`) + optional refusal ablation!
            let t_mar = Instant::now();
            if use_gpu_ar_moe {
                // PR #36 Pillar 2: Zero-Host GPU-Resident `BinnedAcc16` + CPU-as-5th-Rank AllReduce ALREADY queued on GPU!
                moe_sub_va = gpu_ar_moe_out_va;
            } else if use_exact_moe {
                // PR #24: 100% Order- & Split-Independent `BinnedAcc16` (`16 B`) Exact NUMA-Write-Local Hub AllReduce!
                if !is_mtp && self.dprof.enabled {
                    let mt = self.hub.all_reduce_sum_binned16_timed_with_delta(
                        self.rank,
                        m,
                        HIDDEN_DIM,
                        &self.cpu_pool,
                        fused_cpu_tok_mask != 0,
                        use_bf16_ar,
                        fused_cpu_binned16_ptr,
                        fused_cpu_tok_mask,
                    );
                    self.allreduce_us += mt.wait_gpu_us + mt.wait_cpu_us + mt.xfer_us;
                    self.dprof.moe_ar_wait_gpu_us += mt.wait_gpu_us;
                    self.dprof.moe_ar_wait_cpu_us += mt.wait_cpu_us;
                    self.dprof.moe_ar_xfer_us += mt.xfer_us;
                    if self.rank == 0 {
                        for r in 0..self.tp.min(4) {
                            self.dprof.moe_rank_wait_us[r] += mt.rank_wait_us[r];
                        }
                        let lr = mt.laggard_rank.min(3);
                        if mt.laggard_was_cold {
                            self.dprof.moe_laggard_cpu[lr] += 1;
                        } else {
                            self.dprof.moe_laggard_gpu[lr] += 1;
                        }
                    }
                } else {
                    let t_ar = Instant::now();
                    self.hub.all_reduce_sum_binned16_with_delta(
                        self.rank,
                        m,
                        HIDDEN_DIM,
                        &self.cpu_pool,
                        use_bf16_ar,
                        fused_cpu_binned16_ptr,
                        fused_cpu_tok_mask,
                    );
                    self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
                }
                if !use_bf16_ar && has_ablate {
                    self.apply_ablation_inplace_on_ar_in(m, eff_ablate);
                }
            } else if use_bf16_ar {
                if !is_mtp && self.dprof.enabled {
                    let mt = if bf16_ar_direct && self.ar_fuse_cpu {
                        self.hub.all_reduce_sum_bf16_timed_with_delta(
                            self.rank,
                            m * HIDDEN_DIM,
                            &self.cpu_pool,
                            !cpu_eids.is_empty(),
                            fused_cpu_delta_ptr,
                        )
                    } else {
                        self.hub.all_reduce_sum_bf16_timed(
                            self.rank,
                            m * HIDDEN_DIM,
                            &self.cpu_pool,
                            !cpu_eids.is_empty(),
                        )
                    };
                    self.allreduce_us += mt.wait_gpu_us + mt.wait_cpu_us + mt.xfer_us;
                    self.dprof.moe_ar_wait_gpu_us += mt.wait_gpu_us;
                    self.dprof.moe_ar_wait_cpu_us += mt.wait_cpu_us;
                    self.dprof.moe_ar_xfer_us += mt.xfer_us;
                    if self.rank == 0 {
                        for r in 0..self.tp.min(4) {
                            self.dprof.moe_rank_wait_us[r] += mt.rank_wait_us[r];
                        }
                        let lr = mt.laggard_rank.min(3);
                        if mt.laggard_was_cold {
                            self.dprof.moe_laggard_cpu[lr] += 1;
                        } else {
                            self.dprof.moe_laggard_gpu[lr] += 1;
                        }
                    }
                } else if bf16_ar_direct && self.ar_fuse_cpu {
                    let t_ar = Instant::now();
                    self.hub.all_reduce_sum_bf16_with_delta(
                        self.rank,
                        m * HIDDEN_DIM,
                        &self.cpu_pool,
                        fused_cpu_delta_ptr,
                    );
                    self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
                } else {
                    self.ar_sum_bf16(m * HIDDEN_DIM);
                }
                if !bf16_ar_direct {
                    self.dev.dma_copy(self.sc.o_f16, self.ar_in_va, m * HIDDEN_DIM * 2)?;
                }
            } else {
                self.ar_sum_ablate(m * HIDDEN_DIM, m, eff_ablate);
            }
            if !is_mtp {
                if self.dprof.enabled {
                    self.dprof.moe_ar_us += t_mar.elapsed().as_secs_f64() * 1e6;
                }
                self.t_moe_us += t_blk_moe.elapsed().as_secs_f64() * 1e6;
            }
        }

        // Final FFN `hc_post` -> `hc_x`: leave queued in `self.cmd` so it FUSES straight into next layer's
        // attention batch (saves 40 GPU doorbells + 40 CPU-GPU semaphore waits per token!!).
        if use_bf16_ar {
            let k_hcb = self.kb.hc_post_bf16.clone();
            let sub_va = moe_sub_va;
            let mut p = Vec::with_capacity(44);
            pu64(&mut p, sub_va); pu64(&mut p, self.sc.hc_x2); pu64(&mut p, self.sc.ffn_post);
            pu64(&mut p, self.sc.ffn_comb); pu64(&mut p, self.sc.hc_x); pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hcb, ((HIDDEN_DIM / 1024) as u32, m as u16, 1), p, true);
        } else {
            let k_hcp = self.kb.hc_post.clone();
            let mut p = Vec::with_capacity(44);
            pu64(&mut p, moe_sub_va); pu64(&mut p, self.sc.hc_x2); pu64(&mut p, self.sc.ffn_post);
            pu64(&mut p, self.sc.ffn_comb); pu64(&mut p, self.sc.hc_x); pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hcp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
        }

        // Promote `ffn_pre -> pre_in` for next block in 0 ns via VA swap (saves 40 GPU DMAs/tok!)
        std::mem::swap(&mut self.sc.pre_in, &mut self.sc.ffn_pre);
        Ok(())
    }
}
