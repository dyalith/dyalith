use std::sync::Arc;
use std::time::Instant;
use dyalith_runtime::multi_volta::{download_vram_chunked, upload_vram_chunked};
use dyalith_kv::kv_store::{
    CANDIDATE_SOURCE_LAYER, CERT_DSA_BLOCK_LEN, CERT_DSA_MIN_BLOCKS, HEAD_DIM, INDEX_HEAD_DIM,
    INDEX_TOPK, KvStore, TurboQuant512, WINDOW_RING_CAP, WINDOW_SIZE, apply_dsa_recency_bias,
    quantize_mxfp4_128_from_f16,
};

use super::RankCtx;
use super::super::constants::{
    ds4_index_head_max, ds4_index_head_shard, CTRL_IDX_QW_OFF, N_INDEX_HEADS,
};
use super::super::planners::{choose_topk512_slices, merge_sliced_topk512_rows, plan_sharded_indexer_batch};
use super::super::spec_tree::{SpecTreeMeta, merge_tree_compressed_topk};
use super::super::weight_loader::{f32_bytes, pu32, pu64, u16_bytes, u32_bytes};

impl RankCtx {
    /// Ingest `n_new` newly compressed `(compress_kv[512], index_k[128])` FP16 slots from VRAM `vram_slot_base..`
    /// into shared `TurboQuant512` archive (`260 B/vec`, parallel AVX-512 WHT-512!) AND local sharded 4-bit MXFP4 `index_k` VRAM (`68 B/vec`)!
    pub(super) fn tq_ingest_new_slots(&mut self, src_idx: usize, first_cpos: usize, n_new: usize, vram_slot_base: usize) -> Result<(), String> {
        if n_new == 0 {
            return Ok(());
        }
        // Official `DeepSeek-V4.1-Flash` `288 B/slot` (`E2M1 + E4M3FN/16`) pure-GPU VRAM ingest:
        // ZERO CPU sync, ZERO PCIe DMA, ZERO host RAM — quantizes KV + sharded `index_k` directly in VRAM in `~1.3 µs`!
        if self.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(false) {
            let (kv_q_va, kv_s_va, kv_cap, ik_w_va, ik_s_va, loc_cap) = {
                let tq = self.tq_gpu.as_ref().unwrap();
                (
                    tq.fp4_kv_q_va[src_idx],
                    tq.fp4_kv_s_va[src_idx],
                    tq.fp4_kv_cap[src_idx],
                    tq.ik_w_va[src_idx],
                    tq.ik_s_va[src_idx],
                    tq.loc_cap[src_idx],
                )
            };
            if first_cpos + n_new > kv_cap {
                return Err(format!(
                    "Fp4 KV overflow on bank {src_idx}: {} > cap={kv_cap}",
                    first_cpos + n_new
                ));
            }
            if (first_cpos + n_new - 1) / self.tp >= loc_cap {
                return Err(format!(
                    "Fp4 sharded index_k overflow on bank {src_idx}: loc >= cap={loc_cap}"
                ));
            }
            let k_kv = self.kb.fp16_to_fp4_kv.clone();
            let mut pk = Vec::with_capacity(32);
            pu64(&mut pk, self.kv.compress_slot_va(src_idx, vram_slot_base));
            pu64(&mut pk, kv_q_va + (first_cpos * (HEAD_DIM / 2)) as u64);
            pu64(&mut pk, kv_s_va + (first_cpos * (HEAD_DIM / 16)) as u64);
            pu32(&mut pk, n_new as u32);
            self.cmd.push(&k_kv, (((n_new + 7) / 8) as u32, 1, 1), pk, true);

            let k_ik = self.kb.fp16_to_mxfp4_ik.clone();
            let mut pi = Vec::with_capacity(44);
            pu64(&mut pi, self.kv.index_k_slot_va(src_idx, vram_slot_base));
            pu64(&mut pi, ik_w_va);
            pu64(&mut pi, ik_s_va);
            pu32(&mut pi, n_new as u32);
            pu32(&mut pi, first_cpos as u32);
            pu32(&mut pi, self.tp.trailing_zeros());
            pu32(&mut pi, (self.tp - 1) as u32);
            pu32(&mut pi, self.rank as u32);
            self.cmd.push(&k_ik, (((n_new + 63) / 64) as u32, 1, 1), pi, false);

            if let Some(ref mut tq) = self.tq_gpu {
                let first_blk = (first_cpos / self.tp) / CERT_DSA_BLOCK_LEN;
                tq.ik_env_built_blks[src_idx] = tq.ik_env_built_blks[src_idx].min(first_blk);
                tq.logical_clen[src_idx] = tq.logical_clen[src_idx].max(first_cpos + n_new);
                tq.ingested_clen[src_idx] = tq.ingested_clen[src_idx].max(first_cpos + n_new);
            }
            return Ok(());
        }
        let mut kv_bytes = if self.rank == 0 {
            let mut b = vec![0u8; n_new * HEAD_DIM * 2];
            download_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_slot_va(src_idx, vram_slot_base), &mut b)?;
            b
        } else {
            Vec::new()
        };
        let mut ik_bytes = vec![0u8; n_new * INDEX_HEAD_DIM * 2];
        download_vram_chunked(&mut self.dev, self.stg_id, self.kv.index_k_slot_va(src_idx, vram_slot_base), &mut ik_bytes)?;
        let _ = &mut kv_bytes;

        let (ik_w_base, ik_s_base, loc_cap, shared_tq) = {
            let tq = self.tq_gpu.as_ref().unwrap();
            (tq.ik_w_va[src_idx], tq.ik_s_va[src_idx], tq.loc_cap[src_idx], Arc::clone(&tq.shared_tq))
        };

        // Rank 0 encodes `n_new` `TurboQuant512` (260 B) IN PARALLEL across shared AVX-512 cores!
        if self.rank == 0 {
            let mut encoded = vec![TurboQuant512::default(); n_new];
            let enc_addr = encoded.as_mut_ptr() as usize;
            let kv_addr = kv_bytes.as_ptr() as usize;
            self.cpu_pool.parallel_for(4, n_new, 4, |lo, hi| {
                let mut kv_f16 = [0u16; HEAD_DIM];
                for i in lo..hi {
                    let kb = unsafe { std::slice::from_raw_parts((kv_addr as *const u8).add(i * HEAD_DIM * 2), HEAD_DIM * 2) };
                    for j in 0..HEAD_DIM {
                        kv_f16[j] = u16::from_le_bytes([kb[2 * j], kb[2 * j + 1]]);
                    }
                    unsafe {
                        (&mut *(enc_addr as *mut TurboQuant512).add(i)).encode_from_f16(&kv_f16);
                    }
                }
            });
            shared_tq.banks[src_idx].write().unwrap().write_kv_batch_encoded(first_cpos, &encoded);
        }

        // Owning rank (`cpos % tp == rank`) quantizes `index_k` to native 4-bit MXFP4 (64 B + 4 B) in parallel and uploads to VRAM!
        let mut owned_pos: Vec<(usize, usize)> = Vec::new();
        for i in 0..n_new {
            let cpos = first_cpos + i;
            if cpos % self.tp == self.rank {
                let loc_t = cpos / self.tp;
                if loc_t >= loc_cap {
                    return Err(format!(
                        "TurboQuant sharded index_k overflow on bank {src_idx}: loc_t={loc_t} >= cap={loc_cap}"
                    ));
                }
                owned_pos.push((i, loc_t));
            }
        }
        if !owned_pos.is_empty() {
            let fl = owned_pos[0].1;
            let n_own = owned_pos.len();
            let mut w_batch = vec![0u8; n_own * 64];
            let mut s_batch = vec![0u8; n_own * 4];
            let ik_addr = ik_bytes.as_ptr() as usize;
            let w_addr = w_batch.as_mut_ptr() as usize;
            let s_addr = s_batch.as_mut_ptr() as usize;
            let own_addr = owned_pos.as_ptr() as usize;
            self.cpu_pool.parallel_for(self.rank, n_own, 16, |lo, hi| {
                let mut ik_f16 = [0u16; INDEX_HEAD_DIM];
                let mut w64 = [0u8; 64];
                let mut s4 = [0u8; 4];
                for k in lo..hi {
                    let (i, _) = unsafe { *(own_addr as *const (usize, usize)).add(k) };
                    let ib = unsafe {
                        std::slice::from_raw_parts((ik_addr as *const u8).add(i * INDEX_HEAD_DIM * 2), INDEX_HEAD_DIM * 2)
                    };
                    for j in 0..INDEX_HEAD_DIM {
                        ik_f16[j] = u16::from_le_bytes([ib[2 * j], ib[2 * j + 1]]);
                    }
                    quantize_mxfp4_128_from_f16(&ik_f16, &mut w64, &mut s4);
                    unsafe {
                        std::ptr::copy_nonoverlapping(w64.as_ptr(), (w_addr as *mut u8).add(k * 64), 64);
                        std::ptr::copy_nonoverlapping(s4.as_ptr(), (s_addr as *mut u8).add(k * 4), 4);
                    }
                }
            });
            upload_vram_chunked(&mut self.dev, self.stg_id, ik_w_base + (fl * 64) as u64, &w_batch)?;
            upload_vram_chunked(&mut self.dev, self.stg_id, ik_s_base + (fl * 4) as u64, &s_batch)?;
        }
        if let Some(ref mut tq) = self.tq_gpu {
            let first_blk = (first_cpos / self.tp.max(1)) / CERT_DSA_BLOCK_LEN;
            tq.ik_env_built_blks[src_idx] = tq.ik_env_built_blks[src_idx].min(first_blk);
            tq.logical_clen[src_idx] = tq.logical_clen[src_idx].max(first_cpos + n_new);
            tq.ingested_clen[src_idx] = tq.ingested_clen[src_idx].max(first_cpos + n_new);
        }
        self.hub.barrier();
        Ok(())
    }

    /// Exact `4M` sharded 4-bit MXFP4 `HMMA.884` GPU indexer scan (BATCHED `grid.y = cm`, ONE AllGather!)
    /// + parallel AVX-512 `O(1)` VRAM `TurboQuant512` gather (returns cached decoded FP16 for prefill followers!).
    /// PR #37: Supports `tree: Option<&SpecTreeMeta>` for 100% sibling-free `0 ULP` tree indexing at up to `1M` ctx!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tq_index_and_gather(
        &mut self,
        src_idx: usize,
        layer_id: usize,
        start_pos: usize,
        m: usize,
        ratio: usize,
        new_clen: usize,
        combined: &mut [i32],
        total_cols: usize,
        tree: Option<&SpecTreeMeta>,
    ) -> Result<Vec<u16>, String> {
        self.tq_index_and_gather_at(
            src_idx,
            layer_id,
            start_pos,
            m,
            ratio,
            new_clen,
            combined,
            total_cols,
            0,
            WINDOW_RING_CAP,
            self.sc.idx_q_f16,
            self.sc.idx_w_f32,
            tree,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tq_index_and_gather_at(
        &mut self,
        src_idx: usize,
        layer_id: usize,
        start_pos: usize,
        m: usize,
        ratio: usize,
        new_clen: usize,
        combined: &mut [i32],
        total_cols: usize,
        base_cpos: usize,
        ring_cap: usize,
        idx_q_f16_va: u64,
        idx_w_f32_va: u64,
        tree: Option<&SpecTreeMeta>,
    ) -> Result<Vec<u16>, String> {
        if new_clen == 0 {
            return Ok(Vec::new());
        }
        let bank_cap = self.kv.compress_cap(src_idx);
        let (shared_tq, direct_ok) = {
            let tq = self.tq_gpu.as_ref().unwrap();
            (
                Arc::clone(&tq.shared_tq),
                tq.fp4_native || (tq.direct_vram_valid[src_idx] && base_cpos + new_clen <= bank_cap),
            )
        };

        if new_clen <= INDEX_TOPK {
            let mut cached_f16 = Vec::new();
            if !direct_ok {
                let unique_slots: Vec<usize> = (0..new_clen).collect();
                let mut gathered_f16 = vec![0u16; unique_slots.len() * HEAD_DIM];
                let bank = shared_tq.banks[src_idx].read().unwrap();
                let dst_addr = gathered_f16.as_mut_ptr() as usize;
                self.cpu_pool.parallel_for(self.rank, unique_slots.len(), 16, |lo, hi| {
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut((dst_addr as *mut u16).add(lo * HEAD_DIM), (hi - lo) * HEAD_DIM)
                    };
                    bank.gather_decode_mse_f16_range(&unique_slots, lo, hi, sl);
                });
                drop(bank);
                upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_kv_va(src_idx), u16_bytes(&gathered_f16))?;
                cached_f16 = gathered_f16;
            }
            if let Some(tm) = tree {
                let base_cpos_tree = start_pos / ratio;
                for mi in 0..m {
                    let mut col = WINDOW_SIZE;
                    for t in 0..base_cpos_tree.min(new_clen) {
                        combined[mi * total_cols + col] = (ring_cap + t) as i32;
                        col += 1;
                    }
                    for slot in tm.anc_compressed_slots(base_cpos_tree, ratio, mi) {
                        if slot < new_clen && col < total_cols {
                            combined[mi * total_cols + col] = (ring_cap + slot) as i32;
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
                        combined[mi * total_cols + col] = (ring_cap + t) as i32;
                        col += 1;
                    }
                }
            }
            if layer_id == CANDIDATE_SOURCE_LAYER && base_cpos == 0 {
                self.shared_candidates = vec![true; new_clen];
            }
            return Ok(cached_f16);
        }

        // PR #29 Pillar 2: Coalesced `idx_q_f16 + idx_w_f32` GPU copy + ONE AllGather + ZERO-SYNC `CTRL_IDX_QW_OFF`
        // upload (cuts 8 blocking syncs/layer -> 2 syncs/layer = 48 fewer syncs per decode step!).
        // Supports uneven index-head sharding (e.g. `TP=3` -> `[11, 11, 10]`) via padded slot stride `ih_max`.
        let (_, ih_loc) = ds4_index_head_shard(self.rank, self.tp);
        let q_words_rank = m * ih_loc * (INDEX_HEAD_DIM / 2);
        let w_floats_rank = m * ih_loc;
        let mut q_all_u32 = vec![0u32; m * N_INDEX_HEADS * (INDEX_HEAD_DIM / 2)];
        let mut w_all = vec![0.0f32; m * N_INDEX_HEADS];
        if N_INDEX_HEADS % self.tp == 0 {
            let qw_words_rank = q_words_rank + w_floats_rank;
            debug_assert_eq!(q_words_rank % 4, 0);
            debug_assert_eq!(w_floats_rank % 4, 0);
            self.push_copy_f32_vec4(idx_q_f16_va, self.ar_out_va, (q_words_rank / 4) as u32, true);
            self.push_copy_f32_vec4(
                idx_w_f32_va,
                self.ar_out_va + (q_words_rank * 4) as u64,
                (w_floats_rank / 4) as u32,
                false,
            );
            self.cmd.exec(&mut self.dev)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, qw_words_rank);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            let row_h_u32 = ih_loc * (INDEX_HEAD_DIM / 2);
            let flat_u32 = unsafe {
                std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32, self.tp * qw_words_rank)
            };
            let flat_f32 = unsafe {
                std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const f32, self.tp * qw_words_rank)
            };
            for r in 0..self.tp {
                let r_base = r * qw_words_rank;
                for mi in 0..m {
                    let qs = r_base + mi * row_h_u32;
                    let qd = (mi * self.tp + r) * row_h_u32;
                    q_all_u32[qd..qd + row_h_u32].copy_from_slice(&flat_u32[qs..qs + row_h_u32]);
                    let ws = r_base + q_words_rank + mi * ih_loc;
                    let wd = mi * N_INDEX_HEADS + r * ih_loc;
                    w_all[wd..wd + ih_loc].copy_from_slice(&flat_f32[ws..ws + ih_loc]);
                }
            }
        } else {
            let ih_max = ds4_index_head_max(self.tp);
            let q_words_slot = m * ih_max * (INDEX_HEAD_DIM / 2);
            let w_floats_slot = (m * ih_max + 3) & !3;
            let qw_words_slot = q_words_slot + w_floats_slot;
            self.cmd.exec(&mut self.dev)?;
            self.dev.dma_copy(self.ar_out_va, idx_q_f16_va, q_words_rank * 4)?;
            self.dev.dma_copy(
                self.ar_out_va + (q_words_slot * 4) as u64,
                idx_w_f32_va,
                w_floats_rank * 4,
            )?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, qw_words_slot);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            let flat_u32 = unsafe {
                std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32, self.tp * qw_words_slot)
            };
            let flat_f32 = unsafe {
                std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const f32, self.tp * qw_words_slot)
            };
            for r in 0..self.tp {
                let (r_ih_start, r_ih_loc) = ds4_index_head_shard(r, self.tp);
                let r_row_h_u32 = r_ih_loc * (INDEX_HEAD_DIM / 2);
                let r_base = r * qw_words_slot;
                for mi in 0..m {
                    let qs = r_base + mi * r_row_h_u32;
                    let qd = (mi * N_INDEX_HEADS + r_ih_start) * (INDEX_HEAD_DIM / 2);
                    q_all_u32[qd..qd + r_row_h_u32].copy_from_slice(&flat_u32[qs..qs + r_row_h_u32]);
                    let ws = r_base + q_words_slot + mi * r_ih_loc;
                    let wd = mi * N_INDEX_HEADS + r_ih_start;
                    w_all[wd..wd + r_ih_loc].copy_from_slice(&flat_f32[ws..ws + r_ih_loc]);
                }
            }
        }

        let base_loc = base_cpos / self.tp;
        let (q_all_va, w_all_va, ik_w_va, ik_s_va, scores_va, scores_cap, blk_max_va, blk_max_cap) = {
            let tq = self.tq_gpu.as_ref().unwrap();
            (
                tq.q_all_f16,
                tq.w_all_f32,
                tq.ik_w_va[src_idx] + (base_loc * 64) as u64,
                tq.ik_s_va[src_idx] + (base_loc * 4) as u64,
                tq.scores_f32,
                tq.scores_cap,
                tq.blk_max_f32,
                tq.blk_max_cap,
            )
        };
        let q_bytes = u32_bytes(&q_all_u32);
        let w_bytes = f32_bytes(&w_all);
        let q_pad = (q_bytes.len() + 15) & !15;
        let w_pad = (w_bytes.len() + 15) & !15;
        if q_pad + w_pad <= 512 * 1024 {
            self.push_ctrl_upload(CTRL_IDX_QW_OFF, q_all_va, q_bytes, 512 * 1024, false)?;
            self.push_ctrl_upload(CTRL_IDX_QW_OFF + q_pad, w_all_va, w_bytes, 512 * 1024 - q_pad, false)?;
        } else {
            upload_vram_chunked(&mut self.dev, self.stg_id, q_all_va, q_bytes)?;
            upload_vram_chunked(&mut self.dev, self.stg_id, w_all_va, w_bytes)?;
        }

        let loc_len = if new_clen > self.rank { (new_clen - self.rank + self.tp - 1) / self.tp } else { 0 };
        let n_blks = (loc_len + 63) / 64;
        let mut per_tok_selected: Vec<Vec<usize>> = vec![Vec::new(); m];

        // BATCHED `grid.y = cm` GPU scan + PR #29 Concurrent `S`-Slice `sm_70` GPU Radix Top-512 across all 80 SMs!
        // PR #39: Rank-invariant `(batch_cm, fast_path)` from `max_loc_len = ceil(new_clen / tp)` so all ranks
        // ALWAYS enter `all_gather_f32` with identical `cm` and loop iteration counts!
        let max_ar_floats = (15 * 1024 * 1024) / 4; // 15 MiB safe below ROUTER_SYSMEM_OFF
        let pair_floats = INDEX_TOPK * 2;
        let use_gpu_topk = self.gpu_topk
            && self.tp.is_power_of_two()
            && self.dsa_recency_eps == 0.0
            && self.counterfactual_probe.is_none();
        let (batch_cm, fast_path) = plan_sharded_indexer_batch(
            new_clen,
            self.tp,
            m,
            use_gpu_topk,
            true,
            scores_cap,
            blk_max_cap,
            max_ar_floats,
        );

        let base_cpos_tree = start_pos / ratio;
        let tree_n_spec = if tree.is_some() {
            new_clen.saturating_sub(base_cpos_tree)
        } else {
            0
        };
        let comm_loc_len = if tree.is_some() {
            if base_cpos_tree > self.rank {
                (base_cpos_tree - self.rank + self.tp - 1) / self.tp
            } else {
                0
            }
        } else {
            loc_len
        };
        let tail_loc_len = loc_len.saturating_sub(comm_loc_len);

        let mut m0 = 0usize;
        while m0 < m {
            let cm = (m - m0).min(batch_cm);
            let mut gpu_wrote_ar_out = false;
            let mut send_buf = if use_gpu_topk && loc_len > 0 {
                Vec::new()
            } else {
                vec![0.0f32; cm * pair_floats]
            };
            let mut tree_local_tail = vec![0.0f32; if tree.is_some() { cm * tree_n_spec } else { 0 }];
            if loc_len > 0 {
                let q_batch_va = q_all_va + (m0 * N_INDEX_HEADS * INDEX_HEAD_DIM * 2) as u64;
                let w_batch_va = w_all_va + (m0 * N_INDEX_HEADS * 4) as u64;
                let (env_min_va, env_max_va, built_blks, blk_ub_va, blk_mask_va, blk_buf_cap) = {
                    let tq = self.tq_gpu.as_ref().unwrap();
                    (
                        tq.ik_env_min_va[src_idx],
                        tq.ik_env_max_va[src_idx],
                        tq.ik_env_built_blks[src_idx],
                        tq.ik_blk_ub_va,
                        tq.ik_blk_mask_va,
                        tq.ik_blk_buf_cap,
                    )
                };
                let n_full_blks = loc_len / CERT_DSA_BLOCK_LEN;
                let use_cert_2stage = self.cert_gpu_indexer_enabled
                    && base_cpos == 0
                    && tree.is_none()
                    && use_gpu_topk
                    && n_full_blks >= CERT_DSA_MIN_BLOCKS
                    && cm <= 32
                    && cm * n_blks <= blk_buf_cap;

                if use_cert_2stage {
                    // PR #46 Stage 0: Incrementally build FP32 (k_min, k_max) envelopes ONLY for newly completed 64-slot blocks!
                    if n_full_blks > built_blks {
                        let k_env = self.kb.ik_mxfp4_build_block_env.clone();
                        let mut pe = Vec::with_capacity(40);
                        pu64(&mut pe, ik_w_va);
                        pu64(&mut pe, ik_s_va);
                        pu64(&mut pe, env_min_va);
                        pu64(&mut pe, env_max_va);
                        pu32(&mut pe, built_blks as u32);
                        pu32(&mut pe, loc_len as u32);
                        self.cmd.push(&k_env, ((n_full_blks - built_blks) as u32, 1, 1), pe, true);
                        if let Some(ref mut tq) = self.tq_gpu {
                            tq.ik_env_built_blks[src_idx] = n_full_blks;
                        }
                    }

                    // PR #46 Stage 1: Compute certified block upper bounds U[cm, n_full_blks] (`64×` fewer elements!)
                    let k_s1 = self.kb.indexer_stage1_block_bound.clone();
                    let mut ps1 = Vec::with_capacity(44);
                    pu64(&mut ps1, q_batch_va);
                    pu64(&mut ps1, w_batch_va);
                    pu64(&mut ps1, env_min_va);
                    pu64(&mut ps1, env_max_va);
                    pu64(&mut ps1, blk_ub_va);
                    pu32(&mut ps1, n_full_blks as u32);
                    self.cmd.push(&k_s1, (n_full_blks as u32, cm as u16, 1), ps1, true);
                    self.cmd.exec(&mut self.dev)?;

                    let mut ubs_bytes = vec![0u8; cm * n_full_blks * 4];
                    download_vram_chunked(&mut self.dev, self.stg_id, blk_ub_va, &mut ubs_bytes)?;
                    let ubs: Vec<f32> = ubs_bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();

                    // Build seed mask (top 12 blocks by U[b] + trailing partial block) -> exact `tau_512` threshold!
                    let seed_k = ((INDEX_TOPK + CERT_DSA_BLOCK_LEN - 1) / CERT_DSA_BLOCK_LEN + 4).min(n_full_blks);
                    let mut seed_mask = vec![0u8; cm * n_blks];
                    for ri in 0..cm {
                        let row_ub = &ubs[ri * n_full_blks..(ri + 1) * n_full_blks];
                        let mut ord: Vec<(usize, f32)> = row_ub.iter().copied().enumerate().collect();
                        ord.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for &(b, _) in ord.iter().take(seed_k) {
                            seed_mask[ri * n_blks + b] = 1;
                        }
                        if n_blks > n_full_blks {
                            seed_mask[ri * n_blks + (n_blks - 1)] = 1;
                        }
                    }
                    upload_vram_chunked(&mut self.dev, self.stg_id, blk_mask_va, &seed_mask)?;
                    let k_pr = self.kb.indexer_mxfp4_hmma_pruned.clone();
                    let mut pp = Vec::with_capacity(52);
                    pu64(&mut pp, q_batch_va);
                    pu64(&mut pp, ik_w_va);
                    pu64(&mut pp, ik_s_va);
                    pu64(&mut pp, w_batch_va);
                    pu64(&mut pp, scores_va);
                    pu32(&mut pp, loc_len as u32);
                    pu32(&mut pp, 0);
                    pu64(&mut pp, blk_mask_va);
                    self.cmd.push(&k_pr, (n_blks as u32, cm as u16, 1), pp.clone(), true);
                    let ssh = self.tp.trailing_zeros();
                    self.push_topk512_f32_rows_strided(
                        scores_va,
                        self.ar_out_va,
                        cm,
                        loc_len,
                        loc_len,
                        start_pos + m0,
                        ratio,
                        ssh,
                        self.rank as u32,
                        true,
                    );
                    self.cmd.exec(&mut self.dev)?;

                    // Extract exact 512th lower bound `tau_512[ri]` -> mark ONLY blocks with `U[b] >= tau_512` active!
                    let mut active_mask = vec![0u8; cm * n_blks];
                    let ar_out_f = unsafe {
                        std::slice::from_raw_parts(
                            self.dev.buf(self.ar_out_id).cpu_ptr as *const f32,
                            cm * INDEX_TOPK * 2,
                        )
                    };
                    for ri in 0..cm {
                        let tau_512 = ar_out_f[ri * INDEX_TOPK * 2 + (INDEX_TOPK - 1) * 2 + 1];
                        let row_ub = &ubs[ri * n_full_blks..(ri + 1) * n_full_blks];
                        for b in 0..n_full_blks {
                            if row_ub[b] >= tau_512 {
                                active_mask[ri * n_blks + b] = 1;
                            }
                        }
                        if n_blks > n_full_blks {
                            active_mask[ri * n_blks + (n_blks - 1)] = 1;
                        }
                    }
                    upload_vram_chunked(&mut self.dev, self.stg_id, blk_mask_va, &active_mask)?;
                    // PR #46 Stage 2: Exact pruned `HMMA.884` on surviving blocks (`0` false negatives -> bit-exact Top-512!)
                    self.cmd.push(&k_pr, (n_blks as u32, cm as u16, 1), pp, true);
                } else {
                    let k_idx = self.kb.indexer_mxfp4_hmma.clone();
                    let mut pi = Vec::with_capacity(44);
                    pu64(&mut pi, q_batch_va);
                    pu64(&mut pi, ik_w_va);
                    pu64(&mut pi, ik_s_va);
                    pu64(&mut pi, w_batch_va);
                    pu64(&mut pi, scores_va);
                    pu32(&mut pi, loc_len as u32);
                    self.cmd.push(&k_idx, (((loc_len + 63) / 64) as u32, cm as u16, 1), pi, true);
                }

                if use_gpu_topk {
                    let scan_len = if tree.is_some() { comm_loc_len } else { loc_len };
                    let topk_base_pos = if tree.is_some() {
                        (base_cpos_tree + 1) * ratio
                    } else {
                        start_pos + m0
                    };
                    let n_slices = choose_topk512_slices(scan_len.max(1), cm)
                        .min((max_ar_floats / (cm * pair_floats)).max(1));
                    let ssh = self.tp.trailing_zeros();
                    let tail_out_off_floats = if n_slices <= 1 {
                        cm * pair_floats
                    } else {
                        n_slices * cm * pair_floats
                    };
                    let tail_out_va = self.ar_out_va + (tail_out_off_floats * 4) as u64;

                    if scan_len == 0 {
                        if tree.is_some() && tail_loc_len > 0 {
                            self.push_copy_2d_u32(
                                scores_va + (comm_loc_len * 4) as u64,
                                tail_out_va,
                                loc_len as u32,
                                tail_loc_len as u32,
                                tail_loc_len as u32,
                                cm as u32,
                                true,
                            );
                        }
                        self.cmd.exec(&mut self.dev)?;
                        send_buf.resize(cm * pair_floats, 0.0f32);
                        for ri in 0..cm {
                            for i in 0..INDEX_TOPK {
                                send_buf[ri * pair_floats + 2 * i] = f32::from_bits(u32::MAX);
                                send_buf[ri * pair_floats + 2 * i + 1] = f32::NEG_INFINITY;
                            }
                        }
                    } else if n_slices <= 1 {
                        // Single-pass `sm_70` GPU Radix Top-512 -> writes `4 KiB/tok` directly into `ar_out_va`!
                        self.push_topk512_f32_rows_strided(
                            scores_va,
                            self.ar_out_va,
                            cm,
                            scan_len,
                            loc_len,
                            topk_base_pos,
                            ratio,
                            ssh,
                            self.rank as u32,
                            true,
                        );
                        if tree.is_some() && tail_loc_len > 0 {
                            self.push_copy_2d_u32(
                                scores_va + (comm_loc_len * 4) as u64,
                                tail_out_va,
                                loc_len as u32,
                                tail_loc_len as u32,
                                tail_loc_len as u32,
                                cm as u32,
                                false,
                            );
                        }
                        self.cmd.exec(&mut self.dev)?;
                        gpu_wrote_ar_out = true;
                    } else {
                        // PR #29 Pillar 2: Concurrent `S`-slice GPU Top-512 across ALL 80 Volta SMs (10–25× faster
                        // at 250K–1M, 0 extra VRAM, 100.00% bit-exact `f32::total_cmp` + ascending `g_slot`, `20x=0`!)
                        let slice_len = (scan_len + n_slices - 1) / n_slices;
                        let mut launched = 0usize;
                        for s in 0..n_slices {
                            let j0 = s * slice_len;
                            if j0 >= scan_len {
                                break;
                            }
                            let len_s = (scan_len - j0).min(slice_len);
                            let sc_va_s = scores_va + (j0 * 4) as u64;
                            let out_va_s = self.ar_out_va + (launched * cm * pair_floats * 4) as u64;
                            let sadd_s = (self.rank as u32) + ((j0 as u32) << ssh);
                            self.push_topk512_f32_rows_strided(
                                sc_va_s,
                                out_va_s,
                                cm,
                                len_s,
                                loc_len,
                                topk_base_pos,
                                ratio,
                                ssh,
                                sadd_s,
                                launched == 0,
                            );
                            launched += 1;
                        }
                        if tree.is_some() && tail_loc_len > 0 {
                            self.push_copy_2d_u32(
                                scores_va + (comm_loc_len * 4) as u64,
                                tail_out_va,
                                loc_len as u32,
                                tail_loc_len as u32,
                                tail_loc_len as u32,
                                cm as u32,
                                false,
                            );
                        }
                        self.cmd.exec(&mut self.dev)?;
                        // Bit-exact merge of `launched * 512` pairs/row in parallel -> `send_buf[0..cm*1024]`!
                        send_buf.resize(cm * pair_floats, 0.0f32);
                        let src_ptr = self.dev.buf(self.ar_out_id).cpu_ptr as usize;
                        let dst_ptr = send_buf.as_mut_ptr() as usize;
                        if cm <= 2 {
                            let src_sl = unsafe {
                                std::slice::from_raw_parts(src_ptr as *const f32, launched * cm * pair_floats)
                            };
                            merge_sliced_topk512_rows(src_sl, &mut send_buf, cm, launched);
                        } else {
                            self.cpu_pool.parallel_for(self.rank, cm, 1, |lo, hi| {
                                let mut cands: Vec<(u32, f32)> = Vec::with_capacity(launched * INDEX_TOPK);
                                for ri in lo..hi {
                                    cands.clear();
                                    for s in 0..launched {
                                        let base = (s * cm + ri) * pair_floats;
                                        let sl = unsafe {
                                            std::slice::from_raw_parts((src_ptr as *const f32).add(base), pair_floats)
                                        };
                                        for i in 0..INDEX_TOPK {
                                            let gid = sl[2 * i].to_bits();
                                            if gid != u32::MAX {
                                                cands.push((gid, sl[2 * i + 1]));
                                            }
                                        }
                                    }
                                    if cands.len() > INDEX_TOPK {
                                        cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                        });
                                        cands.truncate(INDEX_TOPK);
                                    }
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (dst_ptr as *mut f32).add(ri * pair_floats),
                                            pair_floats,
                                        )
                                    };
                                    for i in 0..INDEX_TOPK {
                                        if i < cands.len() {
                                            dst[2 * i] = f32::from_bits(cands[i].0);
                                            dst[2 * i + 1] = cands[i].1;
                                        } else {
                                            dst[2 * i] = f32::from_bits(u32::MAX);
                                            dst[2 * i + 1] = f32::NEG_INFINITY;
                                        }
                                    }
                                }
                            });
                        }
                    }
                    if tree.is_some() && tail_loc_len > 0 && tree_n_spec > 0 {
                        let tail_sl = unsafe {
                            std::slice::from_raw_parts(
                                (self.dev.buf(self.ar_out_id).cpu_ptr as *const f32).add(tail_out_off_floats),
                                cm * tail_loc_len,
                            )
                        };
                        for ri in 0..cm {
                            for tj in 0..tail_loc_len {
                                let g_slot = (comm_loc_len + tj) * self.tp + self.rank;
                                if g_slot >= base_cpos_tree && g_slot < new_clen {
                                    tree_local_tail[ri * tree_n_spec + (g_slot - base_cpos_tree)] =
                                        tail_sl[ri * tail_loc_len + tj];
                                }
                            }
                        }
                    }
                } else if fast_path {
                    self.push_copy_f32_vec4(scores_va, self.ar_out_va, ((cm * loc_len + 3) / 4) as u32, true);
                    self.cmd.exec(&mut self.dev)?;
                    let sc_ptr = self.dev.buf(self.ar_out_id).cpu_ptr as usize;
                    let send_addr = send_buf.as_mut_ptr() as usize;
                    let tp = self.tp;
                    let rank = self.rank;
                    let recency_eps = self.dsa_recency_eps;
                    let is_tree_mode = tree.is_some();
                    if is_tree_mode && tree_n_spec > 0 {
                        for ri in 0..cm {
                            let sc_row = unsafe {
                                std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * loc_len), loc_len)
                            };
                            for j in comm_loc_len..loc_len {
                                let g_slot = j * tp + rank;
                                if g_slot >= base_cpos_tree && g_slot < new_clen {
                                    tree_local_tail[ri * tree_n_spec + (g_slot - base_cpos_tree)] = sc_row[j];
                                }
                            }
                        }
                    }
                    let cf_mask_opt = self.counterfactual_probe;
                    let prov_ref = &self.slots[self.active_slot].provenance;
                    self.cpu_pool.parallel_for(rank, cm, 1, |lo, hi| {
                        for ri in lo..hi {
                            let reach = if is_tree_mode {
                                base_cpos_tree
                            } else {
                                (start_pos + m0 + ri + 1) / ratio
                            };
                            let sc_row = unsafe {
                                std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * loc_len), loc_len)
                            };
                            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(loc_len);
                            for (j, &sc) in sc_row.iter().enumerate() {
                                let g_slot = j * tp + rank;
                                if g_slot < reach {
                                    if let Some(cmask) = cf_mask_opt {
                                        if cmask.should_mask_compressed_slot(ratio, g_slot, prov_ref) {
                                            continue;
                                        }
                                    }
                                    cands.push((g_slot as u32, apply_dsa_recency_bias(sc, g_slot, reach, recency_eps)));
                                }
                            }
                            if cands.len() > INDEX_TOPK {
                                cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                cands.truncate(INDEX_TOPK);
                            }
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((send_addr as *mut f32).add(ri * pair_floats), pair_floats)
                            };
                            for i in 0..INDEX_TOPK {
                                if i < cands.len() {
                                    dst[2 * i] = f32::from_bits(cands[i].0);
                                    dst[2 * i + 1] = cands[i].1;
                                } else {
                                    dst[2 * i] = f32::from_bits(u32::MAX);
                                    dst[2 * i + 1] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    });
                } else {
                    // Full 4M path (> 262K ctx): batched `block_max_64` (`grid.y = cm`) + batched DMA!
                    let k_bm = self.kb.block_max_64_f32.clone();
                    let mut pb = Vec::with_capacity(24);
                    pu64(&mut pb, scores_va);
                    pu64(&mut pb, blk_max_va);
                    pu32(&mut pb, loc_len as u32);
                    pu32(&mut pb, n_blks as u32);
                    self.cmd.push(&k_bm, (((n_blks + 7) / 8) as u32, cm as u16, 1), pb, true);
                    self.push_copy_f32_vec4(blk_max_va, self.ar_out_va, ((cm * n_blks + 3) / 4) as u32, true);
                    self.cmd.exec(&mut self.dev)?;
                    let bmax_all = self.read_ar_out_f32(cm * n_blks).to_vec();
                    let stg_va = self.dev.buf(self.stg_id).gpu_va;
                    for ri in 0..cm {
                        let reach = if tree.is_some() {
                            base_cpos_tree
                        } else {
                            (start_pos + m0 + ri + 1) / ratio
                        };
                        let bmax = &bmax_all[ri * n_blks..(ri + 1) * n_blks];
                        let recency_eps = self.dsa_recency_eps;
                        let mut blk_order: Vec<(usize, f32)> = bmax
                            .iter()
                            .copied()
                            .enumerate()
                            .map(|(b, v)| {
                                let hi_slot = ((b * 64 + 63) * self.tp + self.rank).min(reach.saturating_sub(1));
                                (b, apply_dsa_recency_bias(v, hi_slot, reach, recency_eps))
                            })
                            .collect();
                        let keep_blks = (INDEX_TOPK * self.candidate_mult).min(n_blks);
                        if keep_blks < blk_order.len() {
                            blk_order.select_nth_unstable_by(keep_blks, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            blk_order.truncate(keep_blks);
                        }
                        if tree.is_some() && tail_loc_len > 0 {
                            let tail_blk = comm_loc_len / 64;
                            for b in tail_blk..n_blks {
                                if !blk_order.iter().any(|&(bb, _)| bb == b) {
                                    blk_order.push((b, 0.0));
                                }
                            }
                        }
                        let mut xfers: Vec<(u64, u64, usize)> = Vec::with_capacity(blk_order.len());
                        let mut meta: Vec<(usize, usize, usize)> = Vec::with_capacity(blk_order.len());
                        let mut off_b = 0usize;
                        let row_sc_va = scores_va + (ri * loc_len * 4) as u64;
                        for &(b, _) in &blk_order {
                            let s0 = b * 64;
                            let cnt = (loc_len - s0).min(64);
                            xfers.push((stg_va + off_b as u64, row_sc_va + (s0 * 4) as u64, cnt * 4));
                            meta.push((s0, cnt, off_b));
                            off_b += cnt * 4;
                        }
                        for ch in xfers.chunks(256) {
                            self.dev.dma_copy_batch_sync(ch)?;
                        }
                        let stg_bytes = self.dev.buf(self.stg_id).as_slice();
                        let cf_mask_opt = self.counterfactual_probe;
                        let prov_ref = &self.slots[self.active_slot].provenance;
                        let mut cands = Vec::with_capacity(blk_order.len() * 64);
                        for (s0, cnt, boff) in meta {
                            for j in 0..cnt {
                                let g_slot = (s0 + j) * self.tp + self.rank;
                                let o = boff + 4 * j;
                                let sc = f32::from_le_bytes([stg_bytes[o], stg_bytes[o + 1], stg_bytes[o + 2], stg_bytes[o + 3]]);
                                if g_slot < reach {
                                    if let Some(cmask) = cf_mask_opt {
                                        if cmask.should_mask_compressed_slot(ratio, g_slot, prov_ref) {
                                            continue;
                                        }
                                    }
                                    cands.push((g_slot as u32, apply_dsa_recency_bias(sc, g_slot, reach, recency_eps)));
                                } else if tree.is_some() && g_slot >= base_cpos_tree && g_slot < new_clen {
                                    tree_local_tail[ri * tree_n_spec + (g_slot - base_cpos_tree)] = sc;
                                }
                            }
                        }
                        if cands.len() > INDEX_TOPK {
                            cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            cands.truncate(INDEX_TOPK);
                        }
                        let dst = &mut send_buf[ri * pair_floats..(ri + 1) * pair_floats];
                        for i in 0..INDEX_TOPK {
                            if i < cands.len() {
                                dst[2 * i] = f32::from_bits(cands[i].0);
                                dst[2 * i + 1] = cands[i].1;
                            } else {
                                dst[2 * i] = f32::from_bits(u32::MAX);
                                dst[2 * i + 1] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            } else {
                for ri in 0..cm {
                    for i in 0..INDEX_TOPK {
                        send_buf[ri * pair_floats + 2 * i] = f32::from_bits(u32::MAX);
                        send_buf[ri * pair_floats + 2 * i + 1] = f32::NEG_INFINITY;
                    }
                }
            }

            // ONE batched `AllGather` across all `tp` ranks for ALL `cm` tokens!
            if !gpu_wrote_ar_out {
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..cm * pair_floats * 4]
                    .copy_from_slice(f32_bytes(&send_buf));
            }
            let t_ar3 = Instant::now();
            self.hub.all_gather_f32(self.rank, cm * pair_floats);
            self.allreduce_us += t_ar3.elapsed().as_secs_f64() * 1e6;

            if let Some(tm) = tree {
                // Save gathered committed Top-512 pairs, then exchange tiny `<= 1 KiB` speculative tail scores!
                let gathered_comm: Vec<f32> = self.read_ar_in_f32(self.tp * cm * pair_floats).to_vec();
                let tree_spec_scores = if tree_n_spec > 0 {
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..cm * tree_n_spec * 4]
                        .copy_from_slice(f32_bytes(&tree_local_tail));
                    self.ar_sum(cm * tree_n_spec);
                    self.read_ar_in_f32(cm * tree_n_spec).to_vec()
                } else {
                    Vec::new()
                };
                for ri in 0..cm {
                    let mut comm_cands: Vec<(usize, f32)> = Vec::with_capacity(self.tp * INDEX_TOPK);
                    for r in 0..self.tp {
                        let base = (r * cm + ri) * pair_floats;
                        let sl = &gathered_comm[base..base + pair_floats];
                        for i in 0..INDEX_TOPK {
                            let gid = sl[2 * i].to_bits();
                            let sc = sl[2 * i + 1];
                            if gid != u32::MAX && (gid as usize) < base_cpos_tree {
                                comm_cands.push((gid as usize, sc));
                            }
                        }
                    }
                    let spec_row = if tree_n_spec > 0 {
                        &tree_spec_scores[ri * tree_n_spec..(ri + 1) * tree_n_spec]
                    } else {
                        &[]
                    };
                    if self.rank == 0
                        && m0 == 0
                        && ri == 0
                        && self.shield_telemetry_enabled
                        && self.slots[self.active_slot].provenance.has_tool_tokens()
                    {
                        self.shield_dsa_scratch.clear();
                        self.shield_dsa_scratch.extend_from_slice(&comm_cands);
                        if self.shield_dsa_scratch.len() > INDEX_TOPK {
                            self.shield_dsa_scratch.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            self.shield_dsa_scratch.truncate(INDEX_TOPK);
                        }
                        let prov = &self.slots[self.active_slot].provenance;
                        self.shield_telemetry.observe_dsa_topk(
                            layer_id,
                            ratio,
                            base_cpos_tree,
                            &self.shield_dsa_scratch,
                            prov,
                        );
                    }
                    per_tok_selected[m0 + ri] = merge_tree_compressed_topk(
                        base_cpos_tree,
                        ratio,
                        tm,
                        m0 + ri,
                        &comm_cands,
                        spec_row,
                        INDEX_TOPK,
                    );
                }
                m0 += cm;
                continue;
            }

            let gathered_ptr = self.dev.buf(self.ar_in_id).cpu_ptr as usize;
            let tp = self.tp;
            // PR #49: Observe-only Rank-0 DSA Top-512 attribution on `ri == 0` BEFORE `ar_in_id` is overwritten
            // by the second `all_gather_f32` (`0` heap allocs via `shield_dsa_scratch`, `0 ULP` read-only!).
            if self.rank == 0
                && m0 == 0
                && cm > 0
                && self.shield_telemetry_enabled
                && self.slots[self.active_slot].provenance.has_tool_tokens()
            {
                let reach0 = (start_pos + 1) / ratio;
                self.shield_dsa_scratch.clear();
                for r in 0..tp {
                    let base = (r * cm) * pair_floats;
                    let sl = unsafe {
                        std::slice::from_raw_parts((gathered_ptr as *const f32).add(base), pair_floats)
                    };
                    for i in 0..INDEX_TOPK {
                        let gid = sl[2 * i].to_bits();
                        let sc = sl[2 * i + 1];
                        if gid != u32::MAX && (gid as usize) < reach0 {
                            self.shield_dsa_scratch.push((gid as usize, sc));
                        }
                    }
                }
                if self.shield_dsa_scratch.len() > INDEX_TOPK {
                    self.shield_dsa_scratch.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    self.shield_dsa_scratch.truncate(INDEX_TOPK);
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
            let per_tok_ptr = per_tok_selected.as_mut_ptr() as usize;
            // PR #35 (`OBS-23`): 4× NUMA-sharded Top-512 merge at 273K–404K context (eliminates 4× redundant
            // cross-socket CPU merge across all 4 ranks while remaining 100% bit-identical (`0 ULP`)!).
            if tp == 4 && cm >= 4 {
                let r_chunk = (cm + 3) / 4;
                let r_lo = (self.rank * r_chunk).min(cm);
                let r_hi = ((self.rank + 1) * r_chunk).min(cm);
                let r_cnt = r_hi.saturating_sub(r_lo);
                let out_u32_ptr = self.dev.buf_mut(self.ar_out_id).cpu_ptr as usize;
                unsafe {
                    std::slice::from_raw_parts_mut(out_u32_ptr as *mut u32, r_chunk * INDEX_TOPK).fill(u32::MAX);
                }
                if r_cnt > 0 {
                    self.cpu_pool.parallel_for_numa(self.rank, Some(self.numa_node), r_cnt, 1, |lo, hi| {
                        for rel in lo..hi {
                            let ri = r_lo + rel;
                            let reach = (start_pos + m0 + ri + 1) / ratio;
                            let mut global_cands: Vec<(usize, f32)> = Vec::with_capacity(tp * INDEX_TOPK);
                            for r in 0..tp {
                                let base = (r * cm + ri) * pair_floats;
                                let sl = unsafe {
                                    std::slice::from_raw_parts((gathered_ptr as *const f32).add(base), pair_floats)
                                };
                                for i in 0..INDEX_TOPK {
                                    let gid = sl[2 * i].to_bits();
                                    let sc = sl[2 * i + 1];
                                    if gid != u32::MAX && (gid as usize) < reach {
                                        global_cands.push((gid as usize, sc));
                                    }
                                }
                            }
                            if global_cands.len() > INDEX_TOPK {
                                global_cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                global_cands.truncate(INDEX_TOPK);
                            }
                            let mut top: Vec<usize> = global_cands.iter().map(|&(t, _)| t).collect();
                            top.sort_unstable();
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((out_u32_ptr as *mut u32).add(rel * INDEX_TOPK), INDEX_TOPK)
                            };
                            for (si, &t) in top.iter().enumerate() {
                                dst[si] = t as u32;
                            }
                        }
                    });
                }
                let t_ar4 = Instant::now();
                self.hub.all_gather_f32(self.rank, r_chunk * INDEX_TOPK);
                self.allreduce_us += t_ar4.elapsed().as_secs_f64() * 1e6;
                let merged_all = unsafe {
                    std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32, 4 * r_chunk * INDEX_TOPK)
                };
                for ri in 0..cm {
                    let row = &merged_all[ri * INDEX_TOPK..(ri + 1) * INDEX_TOPK];
                    let mut top = Vec::with_capacity(INDEX_TOPK);
                    for &v in row {
                        if v == u32::MAX {
                            break;
                        }
                        top.push(v as usize);
                    }
                    per_tok_selected[m0 + ri] = top;
                }
            } else {
                self.cpu_pool.parallel_for(self.rank, cm, 1, |lo, hi| {
                    for ri in lo..hi {
                        let reach = (start_pos + m0 + ri + 1) / ratio;
                        let mut global_cands: Vec<(usize, f32)> = Vec::with_capacity(tp * INDEX_TOPK);
                        for r in 0..tp {
                            let base = (r * cm + ri) * pair_floats;
                            let sl = unsafe {
                                std::slice::from_raw_parts((gathered_ptr as *const f32).add(base), pair_floats)
                            };
                            for i in 0..INDEX_TOPK {
                                let gid = sl[2 * i].to_bits();
                                let sc = sl[2 * i + 1];
                                if gid != u32::MAX && (gid as usize) < reach {
                                    global_cands.push((gid as usize, sc));
                                }
                            }
                        }
                        if global_cands.len() > INDEX_TOPK {
                            global_cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            global_cands.truncate(INDEX_TOPK);
                        }
                        let mut top: Vec<usize> = global_cands.iter().map(|&(t, _)| t).collect();
                        top.sort_unstable();
                        unsafe {
                            *(per_tok_ptr as *mut Vec<usize>).add(m0 + ri) = top;
                        }
                    }
                });
            }
            m0 += cm;
        }

        // Fast zero-decode path while `new_clen <= TQ_GPU_GATHER_SLOTS` and VRAM still holds exact FP16 slots!
        if direct_ok {
            for (mi, top) in per_tok_selected.iter().enumerate() {
                for (slot_i, &t) in top.iter().enumerate() {
                    combined[mi * total_cols + WINDOW_SIZE + slot_i] = (ring_cap + t) as i32;
                }
            }
            return Ok(Vec::new());
        }

        // Full 4M O(1)-VRAM gather path (`new_clen > TQ_GPU_GATHER_SLOTS`): deduplicate + parallel AVX-512 WHT-512 decode!
        if let Some(ref mut tq) = self.tq_gpu {
            tq.direct_vram_valid[src_idx] = false;
        }
        let mut uniq_slots: Vec<usize> = Vec::with_capacity(INDEX_TOPK + m * 64);
        let mut uniq_map: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for top in &per_tok_selected {
            for &t in top {
                if !uniq_map.contains_key(&t) && uniq_slots.len() < bank_cap {
                    let idx = uniq_slots.len();
                    uniq_map.insert(t, idx);
                    uniq_slots.push(t);
                }
            }
        }
        let mut gathered_f16 = vec![0u16; uniq_slots.len() * HEAD_DIM];
        if !uniq_slots.is_empty() {
            let bank = shared_tq.banks[src_idx].read().unwrap();
            let dst_addr = gathered_f16.as_mut_ptr() as usize;
            self.cpu_pool.parallel_for(self.rank, uniq_slots.len(), 16, |lo, hi| {
                let sl = unsafe {
                    std::slice::from_raw_parts_mut((dst_addr as *mut u16).add(lo * HEAD_DIM), (hi - lo) * HEAD_DIM)
                };
                bank.gather_decode_mse_f16_range(&uniq_slots, lo, hi, sl);
            });
            drop(bank);
            upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_kv_va(src_idx), u16_bytes(&gathered_f16))?;
        }
        for (mi, top) in per_tok_selected.iter().enumerate() {
            for (slot_i, &t) in top.iter().enumerate() {
                if let Some(&packed) = uniq_map.get(&t) {
                    combined[mi * total_cols + WINDOW_SIZE + slot_i] = (ring_cap + packed) as i32;
                }
            }
        }
        Ok(gathered_f16)
    }

    /// Zero-drop `4M` TurboQuant prefill indexer + gather returning minimal `(s0, s1, sub_combined, gathered_f16)` slices
    /// so every single top-512 slot is ALWAYS materialized inside `TQ_GPU_GATHER_SLOTS (8192)` — NEVER dropped at ANY `m <= 512`!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tq_index_and_gather_prefill(
        &mut self,
        src_idx: usize,
        layer_id: usize,
        start_pos: usize,
        m: usize,
        ratio: usize,
        new_clen: usize,
        widxs: &[i32],
        total_cols: usize,
    ) -> Result<Vec<(usize, usize, Vec<i32>, Vec<u16>)>, String> {
        self.tq_index_and_gather_prefill_at(
            src_idx,
            layer_id,
            start_pos,
            m,
            ratio,
            new_clen,
            widxs,
            total_cols,
            0,
            WINDOW_RING_CAP,
        )
    }

    /// PR #40 (`OBS-27`): Generalized zero-drop `4M` TurboQuant prefill indexer + gather supporting ANY
    /// `(base_cpos, ring_cap)` so secondary concurrent slots (`live_ring_idx > 0`, `base_pos > 0`) blast
    /// bounded `2K–4K` prefill chunks at `1,000–2,000 tok/s` with zero cross-slot KV interference!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tq_index_and_gather_prefill_at(
        &mut self,
        src_idx: usize,
        layer_id: usize,
        start_pos: usize,
        m: usize,
        ratio: usize,
        new_clen: usize,
        widxs: &[i32],
        total_cols: usize,
        base_cpos: usize,
        ring_cap: usize,
    ) -> Result<Vec<(usize, usize, Vec<i32>, Vec<u16>)>, String> {
        if new_clen == 0 {
            let mut combined = vec![-1i32; m * total_cols];
            for mi in 0..m {
                combined[mi * total_cols..mi * total_cols + WINDOW_SIZE]
                    .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
            }
            return Ok(vec![(0, m, combined, Vec::new())]);
        }
        let bank_cap = self.kv.compress_cap(src_idx);
        let (shared_tq, direct_ok) = {
            let tq = self.tq_gpu.as_ref().unwrap();
            (
                Arc::clone(&tq.shared_tq),
                tq.fp4_native || (base_cpos == 0 && tq.direct_vram_valid[src_idx] && new_clen <= bank_cap),
            )
        };

        if new_clen <= INDEX_TOPK {
            let mut combined = vec![-1i32; m * total_cols];
            for mi in 0..m {
                combined[mi * total_cols..mi * total_cols + WINDOW_SIZE]
                    .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
                let reach = (start_pos + mi + 1) / ratio;
                for t in 0..reach.min(new_clen) {
                    combined[mi * total_cols + WINDOW_SIZE + t] = (ring_cap + t) as i32;
                }
            }
            let mut cached_f16 = Vec::new();
            if !direct_ok {
                let unique_slots: Vec<usize> = (0..new_clen).map(|t| base_cpos + t).collect();
                let mut gathered_f16 = vec![0u16; unique_slots.len() * HEAD_DIM];
                let bank = shared_tq.banks[src_idx].read().unwrap();
                let dst_addr = gathered_f16.as_mut_ptr() as usize;
                self.cpu_pool.parallel_for(self.rank, unique_slots.len(), 16, |lo, hi| {
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut((dst_addr as *mut u16).add(lo * HEAD_DIM), (hi - lo) * HEAD_DIM)
                    };
                    bank.gather_decode_mse_f16_range(&unique_slots, lo, hi, sl);
                });
                drop(bank);
                cached_f16 = gathered_f16;
            }
            if layer_id == CANDIDATE_SOURCE_LAYER && base_cpos == 0 {
                self.shared_candidates = vec![true; new_clen];
            }
            return Ok(vec![(0, m, combined, cached_f16)]);
        }

        // Full sharded 4-bit MXFP4 `HMMA.884` scan across all `tp` GPUs (chunked safely for `m <= 512`)!
        let (_, ih_loc) = ds4_index_head_shard(self.rank, self.tp);
        let q_words_rank = m * ih_loc * (INDEX_HEAD_DIM / 2);
        let base_loc = base_cpos / self.tp;
        let (q_all_va, w_all_va, ik_w_va, ik_s_va, scores_va, scores_cap, blk_max_va, blk_max_cap) = {
            let tq = self.tq_gpu.as_ref().unwrap();
            (
                tq.q_all_f16,
                tq.w_all_f32,
                tq.ik_w_va[src_idx] + (base_loc * 64) as u64,
                tq.ik_s_va[src_idx] + (base_loc * 4) as u64,
                tq.scores_f32,
                tq.scores_cap,
                tq.blk_max_f32,
                tq.blk_max_cap,
            )
        };
        let w_floats_rank = m * ih_loc;
        let mut w_all = vec![0.0f32; m * N_INDEX_HEADS];
        if N_INDEX_HEADS % self.tp == 0 {
            self.dev.dma_copy(self.ar_out_va, self.sc.idx_q_f16, q_words_rank * 4)?;
            let t_ar = Instant::now();
            self.hub.all_gather_transpose_bf16_parallel(self.rank, m, ih_loc * INDEX_HEAD_DIM, &self.cpu_pool);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
            self.dev.dma_copy(q_all_va, self.ar_in_va, m * N_INDEX_HEADS * INDEX_HEAD_DIM * 2)?;

            self.dev.dma_copy(self.ar_out_va, self.sc.idx_w_f32, w_floats_rank * 4)?;
            let t_ar2 = Instant::now();
            self.hub.all_gather_f32(self.rank, w_floats_rank);
            self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
            let w_flat = self.read_ar_in_f32(self.tp * w_floats_rank).to_vec();
            for r in 0..self.tp {
                for mi in 0..m {
                    let s_off = (r * m + mi) * ih_loc;
                    let d_off = mi * N_INDEX_HEADS + r * ih_loc;
                    w_all[d_off..d_off + ih_loc].copy_from_slice(&w_flat[s_off..s_off + ih_loc]);
                }
            }
        } else {
            let ih_max = ds4_index_head_max(self.tp);
            let q_words_slot = m * ih_max * (INDEX_HEAD_DIM / 2);
            self.dev.dma_copy(self.ar_out_va, self.sc.idx_q_f16, q_words_rank * 4)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, q_words_slot);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
            let mut q_all_u32 = vec![0u32; m * N_INDEX_HEADS * (INDEX_HEAD_DIM / 2)];
            {
                let flat_u32 = unsafe {
                    std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32, self.tp * q_words_slot)
                };
                for r in 0..self.tp {
                    let (r_ih_start, r_ih_loc) = ds4_index_head_shard(r, self.tp);
                    let r_row_h_u32 = r_ih_loc * (INDEX_HEAD_DIM / 2);
                    let r_base = r * q_words_slot;
                    for mi in 0..m {
                        let qs = r_base + mi * r_row_h_u32;
                        let qd = (mi * N_INDEX_HEADS + r_ih_start) * (INDEX_HEAD_DIM / 2);
                        q_all_u32[qd..qd + r_row_h_u32].copy_from_slice(&flat_u32[qs..qs + r_row_h_u32]);
                    }
                }
            }
            upload_vram_chunked(&mut self.dev, self.stg_id, q_all_va, u32_bytes(&q_all_u32))?;

            let w_floats_slot = m * ih_max;
            self.dev.dma_copy(self.ar_out_va, self.sc.idx_w_f32, w_floats_rank * 4)?;
            let t_ar2 = Instant::now();
            self.hub.all_gather_f32(self.rank, w_floats_slot);
            self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
            let w_flat = self.read_ar_in_f32(self.tp * w_floats_slot).to_vec();
            for r in 0..self.tp {
                let (r_ih_start, r_ih_loc) = ds4_index_head_shard(r, self.tp);
                for mi in 0..m {
                    let s_off = r * w_floats_slot + mi * r_ih_loc;
                    let d_off = mi * N_INDEX_HEADS + r_ih_start;
                    w_all[d_off..d_off + r_ih_loc].copy_from_slice(&w_flat[s_off..s_off + r_ih_loc]);
                }
            }
        }
        upload_vram_chunked(&mut self.dev, self.stg_id, w_all_va, f32_bytes(&w_all))?;

        let loc_len = if new_clen > self.rank { (new_clen - self.rank + self.tp - 1) / self.tp } else { 0 };
        let n_blks = (loc_len + 63) / 64;
        let mut per_tok_selected: Vec<Vec<usize>> = vec![Vec::new(); m];

        // PR #39 (`OBS-24` P0 fix): Rank-invariant `(batch_cm, fast_path)` from `max_loc_len = ceil(new_clen / tp)`!
        let max_ar_floats = (15 * 1024 * 1024) / 4;
        let pair_floats = INDEX_TOPK * 2;
        let use_gpu_topk = self.gpu_topk
            && self.tp.is_power_of_two()
            && self.dsa_recency_eps == 0.0
            && self.counterfactual_probe.is_none();
        let (batch_cm, fast_path) = plan_sharded_indexer_batch(
            new_clen,
            self.tp,
            m,
            use_gpu_topk,
            false,
            scores_cap,
            blk_max_cap,
            max_ar_floats,
        );

        let mut m0 = 0usize;
        while m0 < m {
            let cm = (m - m0).min(batch_cm);
            let mut gpu_wrote_ar_out = false;
            let mut send_buf = if use_gpu_topk && loc_len > 0 {
                Vec::new()
            } else {
                vec![0.0f32; cm * pair_floats]
            };
            if loc_len > 0 {
                let q_batch_va = q_all_va + (m0 * N_INDEX_HEADS * INDEX_HEAD_DIM * 2) as u64;
                let w_batch_va = w_all_va + (m0 * N_INDEX_HEADS * 4) as u64;
                let (env_min_va, env_max_va, built_blks, blk_ub_va, blk_mask_va, blk_buf_cap) = {
                    let tq = self.tq_gpu.as_ref().unwrap();
                    (
                        tq.ik_env_min_va[src_idx],
                        tq.ik_env_max_va[src_idx],
                        tq.ik_env_built_blks[src_idx],
                        tq.ik_blk_ub_va,
                        tq.ik_blk_mask_va,
                        tq.ik_blk_buf_cap,
                    )
                };
                let n_full_blks = loc_len / CERT_DSA_BLOCK_LEN;
                let use_cert_2stage = self.cert_gpu_indexer_enabled
                    && base_cpos == 0
                    && use_gpu_topk
                    && n_full_blks >= CERT_DSA_MIN_BLOCKS
                    && cm <= 32
                    && cm * n_blks <= blk_buf_cap;

                if use_cert_2stage {
                    // PR #46 Stage 0: Incrementally build FP32 (k_min, k_max) envelopes ONLY for newly completed 64-slot blocks!
                    if n_full_blks > built_blks {
                        let k_env = self.kb.ik_mxfp4_build_block_env.clone();
                        let mut pe = Vec::with_capacity(40);
                        pu64(&mut pe, ik_w_va);
                        pu64(&mut pe, ik_s_va);
                        pu64(&mut pe, env_min_va);
                        pu64(&mut pe, env_max_va);
                        pu32(&mut pe, built_blks as u32);
                        pu32(&mut pe, loc_len as u32);
                        self.cmd.push(&k_env, ((n_full_blks - built_blks) as u32, 1, 1), pe, true);
                        if let Some(ref mut tq) = self.tq_gpu {
                            tq.ik_env_built_blks[src_idx] = n_full_blks;
                        }
                    }

                    // PR #46 Stage 1: Compute certified block upper bounds U[cm, n_full_blks] (`64×` fewer elements!)
                    let k_s1 = self.kb.indexer_stage1_block_bound.clone();
                    let mut ps1 = Vec::with_capacity(44);
                    pu64(&mut ps1, q_batch_va);
                    pu64(&mut ps1, w_batch_va);
                    pu64(&mut ps1, env_min_va);
                    pu64(&mut ps1, env_max_va);
                    pu64(&mut ps1, blk_ub_va);
                    pu32(&mut ps1, n_full_blks as u32);
                    self.cmd.push(&k_s1, (n_full_blks as u32, cm as u16, 1), ps1, true);
                    self.cmd.exec(&mut self.dev)?;

                    let mut ubs_bytes = vec![0u8; cm * n_full_blks * 4];
                    download_vram_chunked(&mut self.dev, self.stg_id, blk_ub_va, &mut ubs_bytes)?;
                    let ubs: Vec<f32> = ubs_bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();

                    // Build seed mask (top 12 blocks by U[b] + trailing partial block) -> exact `tau_512` threshold!
                    let seed_k = ((INDEX_TOPK + CERT_DSA_BLOCK_LEN - 1) / CERT_DSA_BLOCK_LEN + 4).min(n_full_blks);
                    let mut seed_mask = vec![0u8; cm * n_blks];
                    for ri in 0..cm {
                        let row_ub = &ubs[ri * n_full_blks..(ri + 1) * n_full_blks];
                        let mut ord: Vec<(usize, f32)> = row_ub.iter().copied().enumerate().collect();
                        ord.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for &(b, _) in ord.iter().take(seed_k) {
                            seed_mask[ri * n_blks + b] = 1;
                        }
                        if n_blks > n_full_blks {
                            seed_mask[ri * n_blks + (n_blks - 1)] = 1;
                        }
                    }
                    upload_vram_chunked(&mut self.dev, self.stg_id, blk_mask_va, &seed_mask)?;
                    let k_pr = self.kb.indexer_mxfp4_hmma_pruned.clone();
                    let mut pp = Vec::with_capacity(52);
                    pu64(&mut pp, q_batch_va);
                    pu64(&mut pp, ik_w_va);
                    pu64(&mut pp, ik_s_va);
                    pu64(&mut pp, w_batch_va);
                    pu64(&mut pp, scores_va);
                    pu32(&mut pp, loc_len as u32);
                    pu32(&mut pp, 0);
                    pu64(&mut pp, blk_mask_va);
                    self.cmd.push(&k_pr, (n_blks as u32, cm as u16, 1), pp.clone(), true);
                    let ssh = self.tp.trailing_zeros();
                    self.push_topk512_f32_rows_strided(
                        scores_va,
                        self.ar_out_va,
                        cm,
                        loc_len,
                        loc_len,
                        start_pos + m0,
                        ratio,
                        ssh,
                        self.rank as u32,
                        true,
                    );
                    self.cmd.exec(&mut self.dev)?;

                    // Extract exact 512th lower bound `tau_512[ri]` -> mark ONLY blocks with `U[b] >= tau_512` active!
                    let mut active_mask = vec![0u8; cm * n_blks];
                    let ar_out_f = unsafe {
                        std::slice::from_raw_parts(
                            self.dev.buf(self.ar_out_id).cpu_ptr as *const f32,
                            cm * INDEX_TOPK * 2,
                        )
                    };
                    for ri in 0..cm {
                        let tau_512 = ar_out_f[ri * INDEX_TOPK * 2 + (INDEX_TOPK - 1) * 2 + 1];
                        let row_ub = &ubs[ri * n_full_blks..(ri + 1) * n_full_blks];
                        for b in 0..n_full_blks {
                            if row_ub[b] >= tau_512 {
                                active_mask[ri * n_blks + b] = 1;
                            }
                        }
                        if n_blks > n_full_blks {
                            active_mask[ri * n_blks + (n_blks - 1)] = 1;
                        }
                    }
                    upload_vram_chunked(&mut self.dev, self.stg_id, blk_mask_va, &active_mask)?;
                    // PR #46 Stage 2: Exact pruned `HMMA.884` on surviving blocks (`0` false negatives -> bit-exact Top-512!)
                    self.cmd.push(&k_pr, (n_blks as u32, cm as u16, 1), pp, true);
                } else {
                    let k_idx = self.kb.indexer_mxfp4_hmma.clone();
                    let mut pi = Vec::with_capacity(44);
                    pu64(&mut pi, q_batch_va);
                    pu64(&mut pi, ik_w_va);
                    pu64(&mut pi, ik_s_va);
                    pu64(&mut pi, w_batch_va);
                    pu64(&mut pi, scores_va);
                    pu32(&mut pi, loc_len as u32);
                    self.cmd.push(&k_idx, (((loc_len + 63) / 64) as u32, cm as u16, 1), pi, true);
                }

                if use_gpu_topk {
                    self.push_topk512_f32_rows(
                        scores_va,
                        self.ar_out_va,
                        cm,
                        loc_len,
                        start_pos + m0,
                        ratio,
                        self.tp.trailing_zeros(),
                        self.rank as u32,
                        true,
                    );
                    self.cmd.exec(&mut self.dev)?;
                    gpu_wrote_ar_out = true;
                } else if fast_path {
                    self.push_copy_f32_vec4(scores_va, self.ar_out_va, ((cm * loc_len + 3) / 4) as u32, true);
                    self.cmd.exec(&mut self.dev)?;
                    let sc_ptr = self.dev.buf(self.ar_out_id).cpu_ptr as usize;
                    let send_addr = send_buf.as_mut_ptr() as usize;
                    let tp = self.tp;
                    let rank = self.rank;
                    let recency_eps = self.dsa_recency_eps;
                    self.cpu_pool.parallel_for(rank, cm, 1, |lo, hi| {
                        for ri in lo..hi {
                            let reach = (start_pos + m0 + ri + 1) / ratio;
                            let sc_row = unsafe {
                                std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * loc_len), loc_len)
                            };
                            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(loc_len);
                            for (j, &sc) in sc_row.iter().enumerate() {
                                let g_slot = j * tp + rank;
                                if g_slot < reach {
                                    cands.push((g_slot as u32, apply_dsa_recency_bias(sc, g_slot, reach, recency_eps)));
                                }
                            }
                            if cands.len() > INDEX_TOPK {
                                cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                cands.truncate(INDEX_TOPK);
                            }
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((send_addr as *mut f32).add(ri * pair_floats), pair_floats)
                            };
                            for i in 0..INDEX_TOPK {
                                if i < cands.len() {
                                    dst[2 * i] = f32::from_bits(cands[i].0);
                                    dst[2 * i + 1] = cands[i].1;
                                } else {
                                    dst[2 * i] = f32::from_bits(u32::MAX);
                                    dst[2 * i + 1] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    });
                } else {
                    let k_bm = self.kb.block_max_64_f32.clone();
                    let mut pb = Vec::with_capacity(24);
                    pu64(&mut pb, scores_va);
                    pu64(&mut pb, blk_max_va);
                    pu32(&mut pb, loc_len as u32);
                    pu32(&mut pb, n_blks as u32);
                    self.cmd.push(&k_bm, (((n_blks + 7) / 8) as u32, cm as u16, 1), pb, true);
                    self.push_copy_f32_vec4(blk_max_va, self.ar_out_va, ((cm * n_blks + 3) / 4) as u32, true);
                    self.cmd.exec(&mut self.dev)?;
                    let bmax_all = self.read_ar_out_f32(cm * n_blks).to_vec();
                    let stg_va = self.dev.buf(self.stg_id).gpu_va;
                    for ri in 0..cm {
                        let reach = (start_pos + m0 + ri + 1) / ratio;
                        let bmax = &bmax_all[ri * n_blks..(ri + 1) * n_blks];
                        let recency_eps = self.dsa_recency_eps;
                        let mut blk_order: Vec<(usize, f32)> = bmax
                            .iter()
                            .copied()
                            .enumerate()
                            .map(|(b, v)| {
                                let hi_slot = ((b * 64 + 63) * self.tp + self.rank).min(reach.saturating_sub(1));
                                (b, apply_dsa_recency_bias(v, hi_slot, reach, recency_eps))
                            })
                            .collect();
                        let keep_blks = (INDEX_TOPK * self.candidate_mult).min(n_blks);
                        if keep_blks < blk_order.len() {
                            blk_order.select_nth_unstable_by(keep_blks, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            blk_order.truncate(keep_blks);
                        }
                        let mut xfers: Vec<(u64, u64, usize)> = Vec::with_capacity(keep_blks);
                        let mut meta: Vec<(usize, usize, usize)> = Vec::with_capacity(keep_blks);
                        let mut off_b = 0usize;
                        let row_sc_va = scores_va + (ri * loc_len * 4) as u64;
                        for &(b, _) in &blk_order {
                            let s0 = b * 64;
                            let cnt = (loc_len - s0).min(64);
                            xfers.push((stg_va + off_b as u64, row_sc_va + (s0 * 4) as u64, cnt * 4));
                            meta.push((s0, cnt, off_b));
                            off_b += cnt * 4;
                        }
                        for ch in xfers.chunks(256) {
                            self.dev.dma_copy_batch_sync(ch)?;
                        }
                        let stg_bytes = self.dev.buf(self.stg_id).as_slice();
                        let mut cands = Vec::with_capacity(keep_blks * 64);
                        for (s0, cnt, boff) in meta {
                            for j in 0..cnt {
                                let g_slot = (s0 + j) * self.tp + self.rank;
                                if g_slot < reach {
                                    let o = boff + 4 * j;
                                    let sc = f32::from_le_bytes([stg_bytes[o], stg_bytes[o + 1], stg_bytes[o + 2], stg_bytes[o + 3]]);
                                    cands.push((g_slot as u32, apply_dsa_recency_bias(sc, g_slot, reach, recency_eps)));
                                }
                            }
                        }
                        if cands.len() > INDEX_TOPK {
                            cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            cands.truncate(INDEX_TOPK);
                        }
                        let dst = &mut send_buf[ri * pair_floats..(ri + 1) * pair_floats];
                        for i in 0..INDEX_TOPK {
                            if i < cands.len() {
                                dst[2 * i] = f32::from_bits(cands[i].0);
                                dst[2 * i + 1] = cands[i].1;
                            } else {
                                dst[2 * i] = f32::from_bits(u32::MAX);
                                dst[2 * i + 1] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            } else {
                for ri in 0..cm {
                    for i in 0..INDEX_TOPK {
                        send_buf[ri * pair_floats + 2 * i] = f32::from_bits(u32::MAX);
                        send_buf[ri * pair_floats + 2 * i + 1] = f32::NEG_INFINITY;
                    }
                }
            }

            if !gpu_wrote_ar_out {
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..cm * pair_floats * 4]
                    .copy_from_slice(f32_bytes(&send_buf));
            }
            let t_ar3 = Instant::now();
            self.hub.all_gather_f32(self.rank, cm * pair_floats);
            self.allreduce_us += t_ar3.elapsed().as_secs_f64() * 1e6;
            let gathered_ptr = self.dev.buf(self.ar_in_id).cpu_ptr as usize;
            let tp = self.tp;
            let per_tok_ptr = per_tok_selected.as_mut_ptr() as usize;
            // PR #35 (`OBS-23`): 4× NUMA-sharded Top-512 merge at 273K–404K context (eliminates 4× redundant
            // cross-socket CPU merge across all 4 ranks while remaining 100% bit-identical (`0 ULP`)!).
            if tp == 4 && cm >= 4 {
                let r_chunk = (cm + 3) / 4;
                let r_lo = (self.rank * r_chunk).min(cm);
                let r_hi = ((self.rank + 1) * r_chunk).min(cm);
                let r_cnt = r_hi.saturating_sub(r_lo);
                let out_u32_ptr = self.dev.buf_mut(self.ar_out_id).cpu_ptr as usize;
                unsafe {
                    std::slice::from_raw_parts_mut(out_u32_ptr as *mut u32, r_chunk * INDEX_TOPK).fill(u32::MAX);
                }
                if r_cnt > 0 {
                    self.cpu_pool.parallel_for_numa(self.rank, Some(self.numa_node), r_cnt, 1, |lo, hi| {
                        for rel in lo..hi {
                            let ri = r_lo + rel;
                            let reach = (start_pos + m0 + ri + 1) / ratio;
                            let mut global_cands: Vec<(usize, f32)> = Vec::with_capacity(tp * INDEX_TOPK);
                            for r in 0..tp {
                                let base = (r * cm + ri) * pair_floats;
                                let sl = unsafe {
                                    std::slice::from_raw_parts((gathered_ptr as *const f32).add(base), pair_floats)
                                };
                                for i in 0..INDEX_TOPK {
                                    let gid = sl[2 * i].to_bits();
                                    let sc = sl[2 * i + 1];
                                    if gid != u32::MAX && (gid as usize) < reach {
                                        global_cands.push((gid as usize, sc));
                                    }
                                }
                            }
                            if global_cands.len() > INDEX_TOPK {
                                global_cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                global_cands.truncate(INDEX_TOPK);
                            }
                            let mut top: Vec<usize> = global_cands.iter().map(|&(t, _)| t).collect();
                            top.sort_unstable();
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((out_u32_ptr as *mut u32).add(rel * INDEX_TOPK), INDEX_TOPK)
                            };
                            for (si, &t) in top.iter().enumerate() {
                                dst[si] = t as u32;
                            }
                        }
                    });
                }
                let t_ar4 = Instant::now();
                self.hub.all_gather_f32(self.rank, r_chunk * INDEX_TOPK);
                self.allreduce_us += t_ar4.elapsed().as_secs_f64() * 1e6;
                let merged_all = unsafe {
                    std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32, 4 * r_chunk * INDEX_TOPK)
                };
                for ri in 0..cm {
                    let row = &merged_all[ri * INDEX_TOPK..(ri + 1) * INDEX_TOPK];
                    let mut top = Vec::with_capacity(INDEX_TOPK);
                    for &v in row {
                        if v == u32::MAX {
                            break;
                        }
                        top.push(v as usize);
                    }
                    per_tok_selected[m0 + ri] = top;
                }
            } else {
                self.cpu_pool.parallel_for(self.rank, cm, 1, |lo, hi| {
                    for ri in lo..hi {
                        let reach = (start_pos + m0 + ri + 1) / ratio;
                        let mut global_cands: Vec<(usize, f32)> = Vec::with_capacity(tp * INDEX_TOPK);
                        for r in 0..tp {
                            let base = (r * cm + ri) * pair_floats;
                            let sl = unsafe {
                                std::slice::from_raw_parts((gathered_ptr as *const f32).add(base), pair_floats)
                            };
                            for i in 0..INDEX_TOPK {
                                let gid = sl[2 * i].to_bits();
                                let sc = sl[2 * i + 1];
                                if gid != u32::MAX && (gid as usize) < reach {
                                    global_cands.push((gid as usize, sc));
                                }
                            }
                        }
                        if global_cands.len() > INDEX_TOPK {
                            global_cands.select_nth_unstable_by(INDEX_TOPK, |a, b| {
                                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                            });
                            global_cands.truncate(INDEX_TOPK);
                        }
                        let mut top: Vec<usize> = global_cands.iter().map(|&(t, _)| t).collect();
                        top.sort_unstable();
                        unsafe {
                            *(per_tok_ptr as *mut Vec<usize>).add(m0 + ri) = top;
                        }
                    }
                });
            }
            m0 += cm;
        }

        if direct_ok {
            let mut combined = vec![-1i32; m * total_cols];
            for (mi, top) in per_tok_selected.iter().enumerate() {
                combined[mi * total_cols..mi * total_cols + WINDOW_SIZE]
                    .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
                for (slot_i, &t) in top.iter().enumerate() {
                    combined[mi * total_cols + WINDOW_SIZE + slot_i] = (ring_cap + t) as i32;
                }
            }
            return Ok(vec![(0, m, combined, Vec::new())]);
        }

        // Partition `0..m` into minimal contiguous slices where `uniq_slots.len() <= TQ_GPU_GATHER_SLOTS` -> ZERO DROPPED SLOTS!
        if base_cpos == 0 {
            if let Some(ref mut tq) = self.tq_gpu {
                tq.direct_vram_valid[src_idx] = false;
            }
        }
        let mut slices: Vec<(usize, usize, Vec<i32>, Vec<u16>)> = Vec::new();
        let mut s0 = 0usize;
        while s0 < m {
            let mut uniq_slots: Vec<usize> = Vec::with_capacity(INDEX_TOPK * 2);
            let mut uniq_map: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            let mut s1 = s0;
            while s1 < m {
                let mut extra = 0usize;
                for &t in &per_tok_selected[s1] {
                    if !uniq_map.contains_key(&t) {
                        extra += 1;
                    }
                }
                if s1 > s0 && uniq_slots.len() + extra > bank_cap {
                    break;
                }
                for &t in &per_tok_selected[s1] {
                    if !uniq_map.contains_key(&t) {
                        let idx = uniq_slots.len();
                        uniq_map.insert(t, idx);
                        uniq_slots.push(base_cpos + t);
                    }
                }
                s1 += 1;
            }
            let sm = s1 - s0;
            let mut sub_cmb = vec![-1i32; sm * total_cols];
            for ri in 0..sm {
                let mi = s0 + ri;
                sub_cmb[ri * total_cols..ri * total_cols + WINDOW_SIZE]
                    .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
                for (slot_i, &t) in per_tok_selected[mi].iter().enumerate() {
                    if let Some(&packed) = uniq_map.get(&t) {
                        sub_cmb[ri * total_cols + WINDOW_SIZE + slot_i] = (ring_cap + packed) as i32;
                    }
                }
            }
            let mut gathered_f16 = vec![0u16; uniq_slots.len() * HEAD_DIM];
            if !uniq_slots.is_empty() {
                let bank = shared_tq.banks[src_idx].read().unwrap();
                let dst_addr = gathered_f16.as_mut_ptr() as usize;
                self.cpu_pool.parallel_for(self.rank, uniq_slots.len(), 16, |lo, hi| {
                    let sl = unsafe {
                        std::slice::from_raw_parts_mut((dst_addr as *mut u16).add(lo * HEAD_DIM), (hi - lo) * HEAD_DIM)
                    };
                    bank.gather_decode_mse_f16_range(&uniq_slots, lo, hi, sl);
                });
                drop(bank);
            }
            slices.push((s0, s1, sub_cmb, gathered_f16));
            s0 = s1;
        }
        Ok(slices)
    }
}
