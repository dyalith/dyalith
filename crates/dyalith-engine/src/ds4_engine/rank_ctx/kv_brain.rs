use std::sync::{Arc, Mutex};
use dyalith_brain::brain_store::{
    BRAIN_FLAG_HAS_FP16_INDEX_K, BRAIN_FLAG_HAS_MTP_WINDOWS, BRAIN_FLAG_HAS_MXFP4_INDEX_K, BRAIN_VERSION,
    BrainContainer, BrainFingerprint, BrainHeader, BrainIndexKBank, MAX_SHADOW_ANCHORS, ShadowAnchor,
    ShadowCheckpoint, gather_sharded_mxfp4_ik, live_window_ring_runs, now_unix_secs,
    scatter_sharded_mxfp4_ik,
};
use dyalith_runtime::multi_volta::{download_vram_chunked, upload_vram_chunked};
use dyalith_config::maya_config::MayaConfig;
use dyalith_kv::kv_store::{
    CED_DECODER_START_LAYER, CED_DECODER_TAIL_MIN, CERT_DSA_BLOCK_LEN, ContKvRegion, HEAD_DIM, INDEX_HEAD_DIM,
    KV_SOURCE_RATIOS, KV_TQ_VEC_BYTES, KvStore, KvWindowAnchor, MAX_SLOT_ANCHORS, TOTAL_LAYERS, TurboQuant512,
    WINDOW_RING_CAP, WINDOW_SIZE, decode_kv_vectors, encode_kv_vectors, push_window_anchor_bounded,
};

use super::RankCtx;

impl RankCtx {
    /// Download the compact live sliding window (`live_window_ring_runs(pos)`) for `0..n_layers`
    /// (`<= 5.5 MiB` for `43` full layers, `<= 2.50 MiB` for `20` `OBS-20` CED encoder-only layers!) +
    /// ratio-2 compressor states (`24 KiB`) at `pos` from VRAM.
    fn download_compact_window_and_comp_layers(
        &mut self,
        pos: usize,
        n_layers: usize,
    ) -> Result<(Vec<u8>, [(Vec<u8>, Vec<u8>); 3]), String> {
        self.cmd.exec(&mut self.dev)?;
        let n_l = n_layers.min(TOTAL_LAYERS);
        let win_len = pos.min(WINDOW_SIZE);
        let runs = live_window_ring_runs(pos);
        let slot_bytes = HEAD_DIM * 2;
        let mut win_all = vec![0u8; n_l * win_len * slot_bytes];
        for l in 0..n_l {
            let base_va = self.kv.window_kv_va(l);
            let mut dst_off = l * win_len * slot_bytes;
            for &(start_slot, count) in &runs {
                if count == 0 {
                    continue;
                }
                let nb = count * slot_bytes;
                let src_va = base_va + (start_slot * slot_bytes) as u64;
                download_vram_chunked(&mut self.dev, self.stg_id, src_va, &mut win_all[dst_off..dst_off + nb])?;
                dst_off += nb;
            }
        }
        let mut st_arr: [(Vec<u8>, Vec<u8>); 3] = Default::default();
        for s in 0..3 {
            let (kv_va, sc_va) = self.kv.compressor_state_va(s);
            let mut b_kv = vec![0u8; 2 * HEAD_DIM * 4];
            let mut b_sc = vec![0u8; 2 * HEAD_DIM * 4];
            download_vram_chunked(&mut self.dev, self.stg_id, kv_va, &mut b_kv)?;
            download_vram_chunked(&mut self.dev, self.stg_id, sc_va, &mut b_sc)?;
            st_arr[s] = (b_kv, b_sc);
        }
        Ok((win_all, st_arr))
    }

    fn download_compact_window_and_comp(&mut self, pos: usize) -> Result<(Vec<u8>, [(Vec<u8>, Vec<u8>); 3]), String> {
        self.download_compact_window_and_comp_layers(pos, TOTAL_LAYERS)
    }

    /// Upload a compact sliding window (`0..n_layers`) + ratio-2 compressor state snapshot at `pos` into VRAM.
    fn upload_compact_window_and_comp_layers(
        &mut self,
        pos: usize,
        n_layers: usize,
        window_bytes: &[u8],
        comp_state_bytes: &[(Vec<u8>, Vec<u8>); 3],
    ) -> Result<(), String> {
        let n_l = n_layers.min(TOTAL_LAYERS);
        let win_len = pos.min(WINDOW_SIZE);
        let slot_bytes = HEAD_DIM * 2;
        let compact_len = n_l * win_len * slot_bytes;
        if window_bytes.len() == compact_len {
            let runs = live_window_ring_runs(pos);
            for l in 0..n_l {
                let base_va = self.kv.window_kv_va(l);
                let mut src_off = l * win_len * slot_bytes;
                for &(start_slot, count) in &runs {
                    if count == 0 {
                        continue;
                    }
                    let nb = count * slot_bytes;
                    let dst_va = base_va + (start_slot * slot_bytes) as u64;
                    upload_vram_chunked(
                        &mut self.dev,
                        self.stg_id,
                        dst_va,
                        &window_bytes[src_off..src_off + nb],
                    )?;
                    src_off += nb;
                }
            }
        } else if n_l == TOTAL_LAYERS {
            let win_bytes_layer = WINDOW_RING_CAP * HEAD_DIM * 2;
            for l in 0..TOTAL_LAYERS {
                let src = &window_bytes[l * win_bytes_layer..(l + 1) * win_bytes_layer];
                upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.window_kv_va(l), src)?;
            }
        } else {
            return Err(format!(
                "compact window size mismatch for {n_l} layers at pos={pos}: got {} expected {compact_len}",
                window_bytes.len()
            ));
        }
        for s in 0..3 {
            let (kv_va, sc_va) = self.kv.compressor_state_va(s);
            if !comp_state_bytes[s].0.is_empty() {
                upload_vram_chunked(&mut self.dev, self.stg_id, kv_va, &comp_state_bytes[s].0)?;
                upload_vram_chunked(&mut self.dev, self.stg_id, sc_va, &comp_state_bytes[s].1)?;
            }
        }
        Ok(())
    }

    fn upload_compact_window_and_comp(
        &mut self,
        pos: usize,
        window_bytes: &[u8],
        comp_state_bytes: &[(Vec<u8>, Vec<u8>); 3],
    ) -> Result<(), String> {
        self.upload_compact_window_and_comp_layers(pos, TOTAL_LAYERS, window_bytes, comp_state_bytes)
    }

    /// PR #31 (`OBS-15(b)` / `OBS-16`): Bit-exact `O(1)` KV truncation across `tq_gpu` (`fp4` & `TurboQuant`)
    /// and `Fp16BlockKvStore`, synchronizing all TP ranks and pruning slot metadata strictly to `new_pos`.
    pub(in crate::ds4_engine) fn rollback_kv_to(&mut self, new_pos: usize) -> Result<(), String> {
        self.cmd.exec(&mut self.dev)?;
        if let Some(ref mut tq) = self.tq_gpu {
            tq.logical_pos = new_pos;
            if self.rank == 0 {
                tq.shared_tq.rollback_to(new_pos);
            }
            for s in 0..4 {
                let nc = new_pos / KV_SOURCE_RATIOS[s];
                tq.logical_clen[s] = nc;
                tq.ingested_clen[s] = tq.ingested_clen[s].min(nc);
                tq.ik_env_built_blks[s] = tq.ik_env_built_blks[s].min((nc / self.tp.max(1)) / CERT_DSA_BLOCK_LEN);
            }
            self.kv.rollback_to(new_pos.min(self.kv.max_seq_len()));
            self.hub.barrier();
        } else {
            self.kv.rollback_to(new_pos);
        }
        let sid = self.active_slot;
        let sl = &mut self.slots[sid];
        sl.pos = new_pos;
        if sl.token_ids.len() > new_pos {
            sl.token_ids.truncate(new_pos);
        }
        sl.anchors.retain(|a| a.pos <= new_pos);
        if sl.ckpt_pos > new_pos {
            sl.ckpt_pos = 0;
            sl.ckpt_token_ids.clear();
        }
        Ok(())
    }

    /// PR #31 (`OBS-15(b)` / `OBS-16`) + PR #34 (`OBS-20`): Capture a compact exact window anchor at `pos`
    /// (`valid_layers = 43` when all 43 layers are populated, or `valid_layers = 20` during `CED` prefix chunks
    /// costing only `2.50 MiB` / `0.22 ms` so later compaction reuses `[0..pos)` with `0 ULP` exactness!).
    pub(in crate::ds4_engine) fn capture_window_anchor_layers(&mut self, pos: usize, valid_layers: u8) -> Result<(), String> {
        if pos == 0 || valid_layers == 0 {
            return Ok(());
        }
        let n_l = (valid_layers as usize).min(TOTAL_LAYERS);
        let (win_all, st_arr) = self.download_compact_window_and_comp_layers(pos, n_l)?;
        let sid = self.active_slot;
        push_window_anchor_bounded(
            &mut self.slots[sid].anchors,
            KvWindowAnchor {
                pos,
                valid_layers: n_l as u8,
                window_bytes: win_all,
                comp_state_bytes: st_arr,
            },
            MAX_SLOT_ANCHORS,
        );
        Ok(())
    }

    pub(in crate::ds4_engine) fn capture_window_anchor(&mut self, pos: usize) -> Result<(), String> {
        self.capture_window_anchor_layers(pos, TOTAL_LAYERS as u8)
    }

    /// PR #31 (`OBS-15(b)` / `OBS-16`) + PR #34 (`OBS-20`): Restore saved exact window anchor `anchor_idx`
    /// (either full `43`-layer `<= 5.5 MiB` or `OBS-20` `20`-layer `<= 2.5 MiB` CED encoder-only!)
    /// and truncate `kv` / `tq_gpu` cleanly to `anchor.pos` with `0` LSB drift!
    pub(in crate::ds4_engine) fn restore_window_anchor(&mut self, anchor_idx: usize) -> Result<usize, String> {
        let sid = self.active_slot;
        let Some(anchor) = self.slots[sid].anchors.get(anchor_idx).cloned() else {
            return Ok(0);
        };
        if anchor.pos == 0 || anchor.window_bytes.is_empty() {
            return Ok(0);
        }
        let n_l = (anchor.valid_layers as usize).min(TOTAL_LAYERS).max(1);
        self.upload_compact_window_and_comp_layers(anchor.pos, n_l, &anchor.window_bytes, &anchor.comp_state_bytes)?;
        self.rollback_kv_to(anchor.pos)?;
        self.slots[sid].window_ring_floor = if anchor.is_full() {
            anchor.pos.saturating_sub(WINDOW_SIZE)
        } else {
            // `L20..39` SWA is intentionally NOT populated prior to `anchor.pos` — rebuilt cleanly during CED tail!
            anchor.pos
        };
        Ok(anchor.pos)
    }

    /// Snapshot the compact `<= 5.5 MiB` live sliding-window (`live_window_ring_runs`) + compressor-state
    /// checkpoint at `ckpt_pos` (`prompt_len - 2`) so future turns rewind bit-exactly in `< 0.7 ms`!
    /// Also records the exact same bytes as a [`KvWindowAnchor`] (`0` extra DMA!) for `OBS-16` compaction reuse.
    pub(in crate::ds4_engine) fn save_prefill_checkpoint(&mut self, ckpt_pos: usize, token_ids: &[u32]) -> Result<(), String> {
        if ckpt_pos == 0 {
            return Ok(());
        }
        let (win_all, st_arr) = self.download_compact_window_and_comp(ckpt_pos)?;
        let slot = &mut self.slots[self.active_slot];
        slot.ckpt_pos = ckpt_pos;
        slot.ckpt_token_ids.clear();
        slot.ckpt_token_ids.extend_from_slice(token_ids);
        slot.ckpt_window_bytes = win_all.clone();
        slot.ckpt_comp_state_bytes = st_arr.clone();
        push_window_anchor_bounded(
            &mut slot.anchors,
            KvWindowAnchor::full(ckpt_pos, win_all, st_arr),
            MAX_SLOT_ANCHORS,
        );
        Ok(())
    }

    /// Restore the active slot's compact `<= 5.5 MiB` prefill checkpoint and truncate `kv` / `tq_gpu` cleanly to `ckpt_pos`.
    pub(in crate::ds4_engine) fn restore_prefill_checkpoint(&mut self) -> Result<usize, String> {
        let sid = self.active_slot;
        let ckpt_pos = self.slots[sid].ckpt_pos;
        if ckpt_pos == 0 || self.slots[sid].ckpt_window_bytes.is_empty() {
            return Ok(0);
        }
        let win_bytes = self.slots[sid].ckpt_window_bytes.clone();
        let comp_bytes = self.slots[sid].ckpt_comp_state_bytes.clone();
        self.upload_compact_window_and_comp(ckpt_pos, &win_bytes, &comp_bytes)?;
        self.rollback_kv_to(ckpt_pos)?;
        self.slots[sid].window_ring_floor = ckpt_pos.saturating_sub(WINDOW_SIZE);
        Ok(ckpt_pos)
    }

    /// Archive the currently loaded GPU KV state into `self.slots[self.active_slot]` using `self.kv_format`
    /// (`FP16`, `INT8`, `FP4`, or `TurboQuant`) when switching between `--parallel N` slots!
    /// Uses compact `live_window_ring_runs(cur_pos)` (`<= 5.5 MiB` vs `43 MiB` -> **8× faster SWA switching**!).
    fn save_active_slot(&mut self, token_ids: &[u32]) -> Result<(), String> {
        if self.slots.len() <= 1 {
            self.slots[0].pos = if let Some(ref tq) = self.tq_gpu { tq.logical_pos } else { self.kv.current_pos() };
            self.slots[0].token_ids.clear();
            self.slots[0].token_ids.extend_from_slice(token_ids);
            self.slot_tick += 1;
            self.slots[0].last_used_tick = self.slot_tick;
            return Ok(());
        }
        let sid = self.active_slot;
        if self.tq_gpu.is_some() {
            self.cmd.exec(&mut self.dev)?;
            for s in 0..4 {
                self.tq_flush_pending_ingest(s)?;
            }
            self.hub.barrier();
            let (cur_pos, lclen, iclen, ik_w_va, ik_s_va, fp4_native, fp4_q_va, fp4_s_va) = {
                let tq = self.tq_gpu.as_ref().unwrap();
                (tq.logical_pos, tq.logical_clen, tq.ingested_clen, tq.ik_w_va, tq.ik_s_va, tq.fp4_native, tq.fp4_kv_q_va, tq.fp4_kv_s_va)
            };
            self.slot_tick += 1;
            let mut win_all = Vec::new();
            let mut st_arr: [(Vec<u8>, Vec<u8>); 3] = Default::default();
            let mut ik_w_arr: [Vec<u8>; 4] = Default::default();
            let mut ik_s_arr: [Vec<u8>; 4] = Default::default();
            let mut fp4_cmp_arr: [Vec<u8>; 4] = Default::default();
            if cur_pos > 0 {
                let win_len = cur_pos.min(WINDOW_SIZE);
                let runs = live_window_ring_runs(cur_pos);
                let slot_bytes = HEAD_DIM * 2;
                win_all = vec![0u8; TOTAL_LAYERS * win_len * slot_bytes];
                for l in 0..TOTAL_LAYERS {
                    let base_va = self.kv.window_kv_va(l);
                    let mut dst_off = l * win_len * slot_bytes;
                    for &(start_slot, count) in &runs {
                        if count == 0 {
                            continue;
                        }
                        let nb = count * slot_bytes;
                        let src_va = base_va + (start_slot * slot_bytes) as u64;
                        download_vram_chunked(&mut self.dev, self.stg_id, src_va, &mut win_all[dst_off..dst_off + nb])?;
                        dst_off += nb;
                    }
                }
                for s in 0..3 {
                    let (kv_va, sc_va) = self.kv.compressor_state_va(s);
                    let mut b_kv = vec![0u8; 2 * HEAD_DIM * 4];
                    let mut b_sc = vec![0u8; 2 * HEAD_DIM * 4];
                    download_vram_chunked(&mut self.dev, self.stg_id, kv_va, &mut b_kv)?;
                    download_vram_chunked(&mut self.dev, self.stg_id, sc_va, &mut b_sc)?;
                    st_arr[s] = (b_kv, b_sc);
                }
                for s in 0..4 {
                    let clen = iclen[s];
                    let loc_len = if clen > self.rank { (clen - 1 - self.rank) / self.tp + 1 } else { 0 };
                    if loc_len > 0 {
                        let mut wb = vec![0u8; loc_len * 64];
                        let mut sb = vec![0u8; loc_len * 4];
                        download_vram_chunked(&mut self.dev, self.stg_id, ik_w_va[s], &mut wb)?;
                        download_vram_chunked(&mut self.dev, self.stg_id, ik_s_va[s], &mut sb)?;
                        ik_w_arr[s] = wb;
                        ik_s_arr[s] = sb;
                    }
                    if fp4_native && clen > 0 {
                        let qb = clen * (HEAD_DIM / 2);
                        let sb = clen * (HEAD_DIM / 16);
                        let mut buf = vec![0u8; qb + sb];
                        download_vram_chunked(&mut self.dev, self.stg_id, fp4_q_va[s], &mut buf[..qb])?;
                        download_vram_chunked(&mut self.dev, self.stg_id, fp4_s_va[s], &mut buf[qb..])?;
                        fp4_cmp_arr[s] = buf;
                    }
                }
            }
            let slot = &mut self.slots[sid];
            slot.pos = cur_pos;
            slot.token_ids.clear();
            slot.token_ids.extend_from_slice(token_ids);
            slot.format = Some(self.kv_format);
            slot.window_bytes = win_all;
            slot.comp_state_bytes = st_arr;
            slot.compress_bytes = fp4_cmp_arr;
            slot.tq_ik_w_bytes = ik_w_arr;
            slot.tq_ik_s_bytes = ik_s_arr;
            slot.tq_logical_clen = lclen;
            slot.tq_ingested_clen = iclen;
            slot.last_used_tick = self.slot_tick;
            return Ok(());
        }
        let cur_pos = self.kv.current_pos();
        self.slot_tick += 1;
        let win_len = cur_pos.min(WINDOW_SIZE);
        let slot_bytes = HEAD_DIM * 2;
        let mut win_all = vec![0u8; TOTAL_LAYERS * win_len * slot_bytes];
        if cur_pos > 0 {
            let runs = live_window_ring_runs(cur_pos);
            for l in 0..TOTAL_LAYERS {
                let base_va = self.kv.window_kv_va(l);
                let mut dst_off = l * win_len * slot_bytes;
                for &(start_slot, count) in &runs {
                    if count == 0 {
                        continue;
                    }
                    let nb = count * slot_bytes;
                    let src_va = base_va + (start_slot * slot_bytes) as u64;
                    download_vram_chunked(&mut self.dev, self.stg_id, src_va, &mut win_all[dst_off..dst_off + nb])?;
                    dst_off += nb;
                }
            }
        }
        let mut cmp_arr: [Vec<u8>; 4] = Default::default();
        let mut cmp_lens = [0usize; 4];
        let mut ik_arr: [Vec<u8>; 4] = Default::default();
        for s in 0..4 {
            let clen = self.kv.compress_len(s);
            cmp_lens[s] = clen;
            if clen > 0 {
                let mut raw_cmp = vec![0u8; clen * HEAD_DIM * 2];
                download_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_kv_va(s), &mut raw_cmp)?;
                cmp_arr[s] = encode_kv_vectors(self.kv_format, &raw_cmp);
                let mut raw_ik = vec![0u8; clen * INDEX_HEAD_DIM * 2];
                download_vram_chunked(&mut self.dev, self.stg_id, self.kv.index_k_va(s), &mut raw_ik)?;
                ik_arr[s] = raw_ik;
            }
        }
        let mut st_arr: [(Vec<u8>, Vec<u8>); 3] = Default::default();
        if cur_pos > 0 {
            for s in 0..3 {
                let (kv_va, sc_va) = self.kv.compressor_state_va(s);
                let mut b_kv = vec![0u8; 2 * HEAD_DIM * 4];
                let mut b_sc = vec![0u8; 2 * HEAD_DIM * 4];
                download_vram_chunked(&mut self.dev, self.stg_id, kv_va, &mut b_kv)?;
                download_vram_chunked(&mut self.dev, self.stg_id, sc_va, &mut b_sc)?;
                st_arr[s] = (b_kv, b_sc);
            }
        }
        let slot = &mut self.slots[sid];
        slot.pos = cur_pos;
        slot.token_ids.clear();
        slot.token_ids.extend_from_slice(token_ids);
        slot.format = Some(self.kv_format);
        slot.window_bytes = win_all;
        slot.compress_bytes = cmp_arr;
        slot.compress_lens = cmp_lens;
        slot.index_k_bytes = ik_arr;
        slot.comp_state_bytes = st_arr;
        slot.last_used_tick = self.slot_tick;
        Ok(())
    }

    /// Activate parallel slot `target_slot` on GPU, restoring its archived KV (using compact `live_window_ring_runs`).
    pub(in crate::ds4_engine) fn switch_to_slot(&mut self, target_slot: usize) -> Result<(), String> {
        let target = target_slot % self.slots.len().max(1);
        if target == self.active_slot && self.vram_slot_valid {
            return Ok(());
        }
        // Snapshot current active slot before switching away (skip if VRAM was invalidated by an aborted ContBatch!).
        if self.vram_slot_valid {
            let prev_ids = self.slots[self.active_slot].token_ids.clone();
            self.save_active_slot(&prev_ids)?;
        }
        self.active_slot = target;
        self.vram_slot_valid = true;
        // PR #40 Pillar 2: Switch `Sess-EWMA` active session -> populates overlapped paced `COPY2` prewarm queue!
        self.experts.lru_mut().on_session_switch(target);
        if let Some(ref mut tr) = self.expert_trace_bin {
            tr.log_session_switch(target);
        }

        self.kv.reset();
        let upload_slot_windows = |ctx: &mut RankCtx, pos: usize, win_bytes: &[u8]| -> Result<(), String> {
            let win_len = pos.min(WINDOW_SIZE);
            let slot_bytes = HEAD_DIM * 2;
            if win_bytes.len() == TOTAL_LAYERS * win_len * slot_bytes {
                let runs = live_window_ring_runs(pos);
                for l in 0..TOTAL_LAYERS {
                    let base_va = ctx.kv.window_kv_va(l);
                    let mut src_off = l * win_len * slot_bytes;
                    for &(start_slot, count) in &runs {
                        if count == 0 {
                            continue;
                        }
                        let nb = count * slot_bytes;
                        let dst_va = base_va + (start_slot * slot_bytes) as u64;
                        upload_vram_chunked(&mut ctx.dev, ctx.stg_id, dst_va, &win_bytes[src_off..src_off + nb])?;
                        src_off += nb;
                    }
                }
            } else {
                let win_bytes_layer = WINDOW_RING_CAP * HEAD_DIM * 2;
                for l in 0..TOTAL_LAYERS {
                    let src = &win_bytes[l * win_bytes_layer..(l + 1) * win_bytes_layer];
                    upload_vram_chunked(&mut ctx.dev, ctx.stg_id, ctx.kv.window_kv_va(l), src)?;
                }
            }
            Ok(())
        };

        if self.tq_gpu.is_some() {
            let target_tq = Arc::clone(&self.tq_archives[target]);
            let pos = self.slots[target].pos;
            let has_full_win = pos > 0 && !self.slots[target].window_bytes.is_empty();
            // PR #54: Also support restoring a `20L` CED encoder-only anchor saved on partial-prefill cancel!
            let ced_anchor = if !has_full_win && pos > 0 {
                self.slots[target]
                    .anchors
                    .iter()
                    .find(|a| {
                        a.pos == pos
                            && (a.valid_layers as usize) >= CED_DECODER_START_LAYER
                            && !a.window_bytes.is_empty()
                    })
                    .cloned()
            } else {
                None
            };
            if has_full_win || ced_anchor.is_some() {
                if has_full_win {
                    let win_buf = self.slots[target].window_bytes.clone();
                    upload_slot_windows(self, pos, &win_buf)?;
                    for s in 0..3 {
                        let (kv_va, sc_va) = self.kv.compressor_state_va(s);
                        if !self.slots[target].comp_state_bytes[s].0.is_empty() {
                            upload_vram_chunked(&mut self.dev, self.stg_id, kv_va, &self.slots[target].comp_state_bytes[s].0)?;
                            upload_vram_chunked(&mut self.dev, self.stg_id, sc_va, &self.slots[target].comp_state_bytes[s].1)?;
                        }
                    }
                } else if let Some(ref anc) = ced_anchor {
                    let n_l = (anc.valid_layers as usize).min(TOTAL_LAYERS).max(1);
                    self.upload_compact_window_and_comp_layers(pos, n_l, &anc.window_bytes, &anc.comp_state_bytes)?;
                }
                let (ik_w_va, ik_s_va, fp4_native, fp4_q_va, fp4_s_va) = {
                    let tq = self.tq_gpu.as_ref().unwrap();
                    (tq.ik_w_va, tq.ik_s_va, tq.fp4_native, tq.fp4_kv_q_va, tq.fp4_kv_s_va)
                };
                for s in 0..4 {
                    if !self.slots[target].tq_ik_w_bytes[s].is_empty() {
                        upload_vram_chunked(&mut self.dev, self.stg_id, ik_w_va[s], &self.slots[target].tq_ik_w_bytes[s])?;
                    }
                    if !self.slots[target].tq_ik_s_bytes[s].is_empty() {
                        upload_vram_chunked(&mut self.dev, self.stg_id, ik_s_va[s], &self.slots[target].tq_ik_s_bytes[s])?;
                    }
                    if fp4_native && !self.slots[target].compress_bytes[s].is_empty() {
                        let clen = self.slots[target].tq_ingested_clen[s];
                        let qb = clen * (HEAD_DIM / 2);
                        let src = &self.slots[target].compress_bytes[s];
                        if src.len() >= qb + clen * (HEAD_DIM / 16) {
                            upload_vram_chunked(&mut self.dev, self.stg_id, fp4_q_va[s], &src[..qb])?;
                            upload_vram_chunked(&mut self.dev, self.stg_id, fp4_s_va[s], &src[qb..qb + clen * (HEAD_DIM / 16)])?;
                        }
                    }
                }
                let tq = self.tq_gpu.as_mut().unwrap();
                tq.shared_tq = target_tq;
                tq.logical_pos = pos;
                tq.logical_clen = self.slots[target].tq_logical_clen;
                tq.ingested_clen = self.slots[target].tq_ingested_clen;
                tq.ik_env_built_blks = [0; 4];
                tq.direct_vram_valid = [false; 4];
                self.slots[target].window_ring_floor = if has_full_win {
                    pos.saturating_sub(WINDOW_SIZE)
                } else {
                    pos
                };
            } else {
                let tq = self.tq_gpu.as_mut().unwrap();
                tq.shared_tq = target_tq;
                if self.rank == 0 {
                    tq.shared_tq.clear();
                }
                tq.logical_pos = 0;
                tq.logical_clen = [0; 4];
                tq.ingested_clen = [0; 4];
                tq.ik_env_built_blks = [0; 4];
                tq.direct_vram_valid = [!tq.fp4_native; 4];
                self.slots[target].pos = 0;
                self.slots[target].ckpt_pos = 0;
                self.slots[target].window_ring_floor = 0;
            }
            self.hub.barrier();
            return Ok(());
        }
        let pos = self.slots[target].pos;
        if pos == 0 || self.slots[target].window_bytes.is_empty() {
            self.slots[target].window_ring_floor = 0;
            return Ok(());
        }
        let fmt = self.slots[target].format.unwrap_or(self.kv_format);
        let win_buf = self.slots[target].window_bytes.clone();
        upload_slot_windows(self, pos, &win_buf)?;
        for s in 0..4 {
            let clen = self.slots[target].compress_lens[s];
            if clen > 0 {
                let raw_cmp = decode_kv_vectors(fmt, &self.slots[target].compress_bytes[s]);
                upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_kv_va(s), &raw_cmp)?;
                upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.index_k_va(s), &self.slots[target].index_k_bytes[s])?;
            }
        }
        for s in 0..3 {
            let (kv_va, sc_va) = self.kv.compressor_state_va(s);
            if !self.slots[target].comp_state_bytes[s].0.is_empty() {
                upload_vram_chunked(&mut self.dev, self.stg_id, kv_va, &self.slots[target].comp_state_bytes[s].0)?;
                upload_vram_chunked(&mut self.dev, self.stg_id, sc_va, &self.slots[target].comp_state_bytes[s].1)?;
            }
        }
        self.kv.commit_tokens(pos);
        self.slots[target].window_ring_floor = pos.saturating_sub(WINDOW_SIZE);
        Ok(())
    }

    /// PR #40 (`OBS-28`): Canonical chronological ring-run helper for ANY live ring capacity
    /// (`1024` for slot 0, `256` for extra concurrent slots `1..3`) — bit-identical byte order to
    /// `live_window_ring_runs(pos)` so `B=1` and `B=2..4` share 100% compatible `window_bytes`!
    #[inline]
    pub(in crate::ds4_engine) fn live_window_ring_runs_cap(pos: usize, ring_cap: usize) -> [(usize, usize); 2] {
        let win_len = pos.min(WINDOW_SIZE);
        if win_len == 0 || ring_cap == 0 {
            return [(0, 0), (0, 0)];
        }
        let first = pos - win_len;
        let start_slot = first % ring_cap;
        let first_run = win_len.min(ring_cap - start_slot);
        let second_run = win_len - first_run;
        [(start_slot, first_run), (0, second_run)]
    }

    /// PR #54: Download the compact chronological sliding window (`0..n_layers`, `<= 2.5 MiB` for `20L` CED!)
    /// and ratio-2 compressor states (`24 KiB`) for ANY concurrent live ring (`0..3`) at `pos`.
    pub(in crate::ds4_engine) fn download_cont_window_and_comp_layers(
        &mut self,
        live_ring_idx: usize,
        pos: usize,
        n_layers: usize,
    ) -> Result<(Vec<u8>, [(Vec<u8>, Vec<u8>); 3]), String> {
        self.cmd.exec(&mut self.dev)?;
        let n_l = n_layers.min(TOTAL_LAYERS);
        let ring_cap = self.kv.window_ring_cap_slot(live_ring_idx);
        let win_len = pos.min(WINDOW_SIZE);
        let slot_bytes = HEAD_DIM * 2;
        let runs = Self::live_window_ring_runs_cap(pos, ring_cap);
        let mut win_all = vec![0u8; n_l * win_len * slot_bytes];
        for l in 0..n_l {
            let base_va = self.kv.window_kv_va_slot(live_ring_idx, l);
            let mut dst_off = l * win_len * slot_bytes;
            for &(start_slot, count) in &runs {
                if count == 0 {
                    continue;
                }
                let nb = count * slot_bytes;
                let src_va = base_va + (start_slot * slot_bytes) as u64;
                download_vram_chunked(&mut self.dev, self.stg_id, src_va, &mut win_all[dst_off..dst_off + nb])?;
                dst_off += nb;
            }
        }
        let mut st_arr: [(Vec<u8>, Vec<u8>); 3] = Default::default();
        for s in 0..3 {
            let (kv_va, sc_va) = self.kv.compressor_state_va_slot(live_ring_idx, s);
            let mut b_kv = vec![0u8; 2 * HEAD_DIM * 4];
            let mut b_sc = vec![0u8; 2 * HEAD_DIM * 4];
            download_vram_chunked(&mut self.dev, self.stg_id, kv_va, &mut b_kv)?;
            download_vram_chunked(&mut self.dev, self.stg_id, sc_va, &mut b_sc)?;
            st_arr[s] = (b_kv, b_sc);
        }
        Ok((win_all, st_arr))
    }

    /// PR #40 (`OBS-28`) + PR #54: Restore a saved host slot (`ctx.slots[slot_id]`) directly into a
    /// concurrent session's disjoint KV region `(region.live_ring_idx, region.base_pos)` in `~2–15 ms`!
    /// Supports both full `43`-layer archives AND `20`-layer `CED` encoder-only partial-prefill anchors
    /// (when `prompt_ids.len() - anc.pos >= CED_DECODER_TAIL_MIN` -> `0 ULP` bit-exact!).
    /// Returns `(reused_pos, raw_lcp, is_ced_encoder_only)` — `reused_pos == 0` when cold or incompatible.
    pub(in crate::ds4_engine) fn restore_slot_into_cont_region(
        &mut self,
        slot_id: usize,
        region: ContKvRegion,
        prompt_ids: &[u32],
    ) -> Result<(usize, usize, bool), String> {
        // PR #53: Do NOT reject `slot_id == self.active_slot`! In long-lived `ContBatch` sessions,
        // the original primary slot may retire (archiving to host RAM) and re-enter while another
        // session is still active and `self.active_slot` still points to `slot_id`.
        if slot_id >= self.slots.len() || prompt_ids.len() < 2 {
            return Ok((0, 0, false));
        }
        let align = 2 * self.tp.max(1);
        if region.base_pos % align != 0 {
            return Ok((0, 0, false));
        }
        let is_tq = self.tq_gpu.is_some();
        let is_fp4_native = self.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(false);
        if is_tq && !is_fp4_native {
            return Ok((0, 0, false));
        }

        // PR #55: Validate backing compressed KV + window byte length PER TIER before committing to a
        // candidate, so stale/incomplete `sl.pos` metadata can NEVER shadow a valid `ckpt_pos`, `43L`,
        // or `20L-CED` anchor and cause a false cold re-prefill!
        let fp4_caps = self.tq_gpu.as_ref().map(|t| t.fp4_kv_cap);
        let fp16_caps = [
            self.kv.compress_cap(0),
            self.kv.compress_cap(1),
            self.kv.compress_cap(2),
            self.kv.compress_cap(3),
        ];
        let rank = self.rank;
        let tp = self.tp;
        let (reuse_pos, lcp, n_win_layers, win_bytes, comp_st) = {
            let sl = &self.slots[slot_id];
            if sl.pos == 0 || sl.token_ids.is_empty() {
                return Ok((0, 0, false));
            }
            let lcp = sl.token_ids.iter().zip(prompt_ids.iter()).take_while(|(a, b)| a == b).count().min(sl.pos);
            let max_reuse = (prompt_ids.len() - 1).min(region.cap_pos.saturating_sub(2));
            let has_backing_kv = |cand_pos: usize, cand_layers: usize, cand_win_len: usize| -> bool {
                if cand_pos < 64 || cand_pos > lcp || cand_pos > max_reuse {
                    return false;
                }
                let expected_win = cand_layers * cand_pos.min(WINDOW_SIZE) * (HEAD_DIM * 2);
                if cand_win_len != expected_win {
                    return false;
                }
                if is_fp4_native {
                    let caps = fp4_caps.unwrap();
                    for s in 0..4 {
                        let ratio = KV_SOURCE_RATIOS[s];
                        let base_c = region.base_pos / ratio;
                        let clen = cand_pos / ratio;
                        if base_c + clen > caps[s] {
                            return false;
                        }
                        if clen > 0 {
                            let need_cmp = clen * (HEAD_DIM / 2) + clen * (HEAD_DIM / 16);
                            if sl.compress_bytes[s].len() < need_cmp || sl.tq_ingested_clen[s] < clen {
                                return false;
                            }
                            let loc_len = if clen > rank { (clen - 1 - rank) / tp + 1 } else { 0 };
                            if loc_len > 0
                                && (sl.tq_ik_w_bytes[s].len() < loc_len * 64 || sl.tq_ik_s_bytes[s].len() < loc_len * 4)
                            {
                                return false;
                            }
                        }
                    }
                    true
                } else {
                    for s in 0..4 {
                        let ratio = KV_SOURCE_RATIOS[s];
                        let base_c = region.base_pos / ratio;
                        let clen = cand_pos / ratio;
                        if base_c + clen > fp16_caps[s] || sl.compress_lens[s] < clen {
                            return false;
                        }
                    }
                    true
                }
            };

            if lcp == sl.pos && has_backing_kv(sl.pos, TOTAL_LAYERS, sl.window_bytes.len()) {
                (sl.pos, lcp, TOTAL_LAYERS, sl.window_bytes.clone(), sl.comp_state_bytes.clone())
            } else if sl.ckpt_pos > 0 && has_backing_kv(sl.ckpt_pos, TOTAL_LAYERS, sl.ckpt_window_bytes.len()) {
                (sl.ckpt_pos, lcp, TOTAL_LAYERS, sl.ckpt_window_bytes.clone(), sl.ckpt_comp_state_bytes.clone())
            } else if let Some(anc) = sl
                .anchors
                .iter()
                .filter(|a| a.is_full() && has_backing_kv(a.pos, TOTAL_LAYERS, a.window_bytes.len()))
                .max_by_key(|a| a.pos)
            {
                (anc.pos, lcp, TOTAL_LAYERS, anc.window_bytes.clone(), anc.comp_state_bytes.clone())
            } else if let Some(anc) = sl
                .anchors
                .iter()
                .filter(|a| {
                    let nl = (a.valid_layers as usize).min(TOTAL_LAYERS);
                    nl >= CED_DECODER_START_LAYER
                        && prompt_ids.len().saturating_sub(a.pos) >= CED_DECODER_TAIL_MIN
                        && has_backing_kv(a.pos, nl, a.window_bytes.len())
                })
                .max_by_key(|a| a.pos)
            {
                let nl = (anc.valid_layers as usize).min(TOTAL_LAYERS);
                (anc.pos, lcp, nl, anc.window_bytes.clone(), anc.comp_state_bytes.clone())
            } else {
                return Ok((0, lcp, false));
            }
        };

        // 1. Upload canonical chronological `win_bytes` (`0..n_win_layers`) into this slot's live GPU ring!
        let ring_cap = self.kv.window_ring_cap_slot(region.live_ring_idx);
        let win_len = reuse_pos.min(WINDOW_SIZE);
        let slot_bytes = HEAD_DIM * 2;
        let runs = Self::live_window_ring_runs_cap(reuse_pos, ring_cap);
        for l in 0..n_win_layers {
            let base_va = self.kv.window_kv_va_slot(region.live_ring_idx, l);
            let mut src_off = l * win_len * slot_bytes;
            for &(start_slot, count) in &runs {
                if count == 0 {
                    continue;
                }
                let nb = count * slot_bytes;
                let dst_va = base_va + (start_slot * slot_bytes) as u64;
                upload_vram_chunked(&mut self.dev, self.stg_id, dst_va, &win_bytes[src_off..src_off + nb])?;
                src_off += nb;
            }
        }

        // 2. Upload compressor partial-pair state into this slot's own `compressor_state_va_slot`!
        for s in 0..3 {
            let (kv_va, sc_va) = self.kv.compressor_state_va_slot(region.live_ring_idx, s);
            if !comp_st[s].0.is_empty() {
                upload_vram_chunked(&mut self.dev, self.stg_id, kv_va, &comp_st[s].0)?;
                upload_vram_chunked(&mut self.dev, self.stg_id, sc_va, &comp_st[s].1)?;
            }
        }

        // 3. Upload compressed KV & `index_k` directly into `[base_c .. base_c + clen)` (0 touch on slot 0)!
        if is_fp4_native {
            let (ik_w_va, ik_s_va, fp4_q_va, fp4_s_va) = {
                let tq = self.tq_gpu.as_ref().unwrap();
                (tq.ik_w_va, tq.ik_s_va, tq.fp4_kv_q_va, tq.fp4_kv_s_va)
            };
            for s in 0..4 {
                let ratio = KV_SOURCE_RATIOS[s];
                let base_c = region.base_pos / ratio;
                let clen = reuse_pos / ratio;
                if clen == 0 {
                    continue;
                }
                let base_loc = base_c / self.tp;
                let loc_len = if clen > self.rank { (clen - 1 - self.rank) / self.tp + 1 } else { 0 };
                if loc_len > 0 {
                    let wb = self.slots[slot_id].tq_ik_w_bytes[s][..loc_len * 64].to_vec();
                    let sb = self.slots[slot_id].tq_ik_s_bytes[s][..loc_len * 4].to_vec();
                    upload_vram_chunked(&mut self.dev, self.stg_id, ik_w_va[s] + (base_loc * 64) as u64, &wb)?;
                    upload_vram_chunked(&mut self.dev, self.stg_id, ik_s_va[s] + (base_loc * 4) as u64, &sb)?;
                }
                let saved_clen = self.slots[slot_id].tq_ingested_clen[s];
                let saved_qb = saved_clen * (HEAD_DIM / 2);
                let qb = clen * (HEAD_DIM / 2);
                let sb = clen * (HEAD_DIM / 16);
                let q_slice = self.slots[slot_id].compress_bytes[s][..qb].to_vec();
                let s_slice = self.slots[slot_id].compress_bytes[s][saved_qb..saved_qb + sb].to_vec();
                upload_vram_chunked(&mut self.dev, self.stg_id, fp4_q_va[s] + (base_c * (HEAD_DIM / 2)) as u64, &q_slice)?;
                upload_vram_chunked(&mut self.dev, self.stg_id, fp4_s_va[s] + (base_c * (HEAD_DIM / 16)) as u64, &s_slice)?;
                if let Some(ref mut tq) = self.tq_gpu {
                    tq.logical_clen[s] = tq.logical_clen[s].max(base_c + clen);
                    tq.ingested_clen[s] = tq.ingested_clen[s].max(base_c + clen);
                    if base_c == 0 {
                        // PR #53: Rebuilding `base=0` invalidates cached certified-DSA envelopes (`0 ULP` exactness!).
                        tq.ik_env_built_blks[s] = 0;
                        tq.direct_vram_valid[s] = false;
                    }
                }
            }
        } else {
            let fmt = self.slots[slot_id].format.unwrap_or(self.kv_format);
            for s in 0..4 {
                let ratio = KV_SOURCE_RATIOS[s];
                let base_c = region.base_pos / ratio;
                let clen = reuse_pos / ratio;
                if clen == 0 {
                    continue;
                }
                let raw_cmp = decode_kv_vectors(fmt, &self.slots[slot_id].compress_bytes[s]);
                let cmp_bytes = clen * HEAD_DIM * 2;
                let ik_bytes = clen * INDEX_HEAD_DIM * 2;
                if raw_cmp.len() >= cmp_bytes && self.slots[slot_id].index_k_bytes[s].len() >= ik_bytes {
                    let ik_slice = self.slots[slot_id].index_k_bytes[s][..ik_bytes].to_vec();
                    upload_vram_chunked(
                        &mut self.dev,
                        self.stg_id,
                        self.kv.compress_kv_va(s) + (base_c * HEAD_DIM * 2) as u64,
                        &raw_cmp[..cmp_bytes],
                    )?;
                    upload_vram_chunked(
                        &mut self.dev,
                        self.stg_id,
                        self.kv.index_k_va(s) + (base_c * INDEX_HEAD_DIM * 2) as u64,
                        &ik_slice,
                    )?;
                }
            }
        }
        Ok((reuse_pos, lcp, n_win_layers < TOTAL_LAYERS))
    }

    /// PR #40 (`OBS-28`): Commit a retired concurrent session's updated full-layer KV state (`[0 .. cur_pos)`)
    /// from `(region.live_ring_idx, region.base_pos)` back into `self.slots[slot_id]`.
    pub(in crate::ds4_engine) fn save_slot_from_cont_region(
        &mut self,
        slot_id: usize,
        region: ContKvRegion,
        cur_pos: usize,
        token_ids: &[u32],
    ) -> Result<bool, String> {
        self.save_slot_from_cont_region_with_anchor(
            slot_id,
            region,
            cur_pos,
            token_ids,
            TOTAL_LAYERS as u8,
            None,
        )
    }

    /// PR #54: Commit a concurrent session's KV state (`[0 .. cur_pos)`) into `self.slots[slot_id]`,
    /// supporting either fresh full-43L VRAM download OR a pre-captured clean `20L`/`43L` window+compressor
    /// anchor (for 100% bit-exact partial-prefill preservation on mid-chunk client timeout/cancel!).
    pub(in crate::ds4_engine) fn save_slot_from_cont_region_with_anchor(
        &mut self,
        slot_id: usize,
        region: ContKvRegion,
        cur_pos: usize,
        token_ids: &[u32],
        valid_layers: u8,
        pre_captured: Option<(Vec<u8>, [(Vec<u8>, Vec<u8>); 3])>,
    ) -> Result<bool, String> {
        // PR #40 (`OBS-30`): Never write `slot.pos > slot.token_ids.len()`!
        let cur_pos = cur_pos.min(token_ids.len());
        if slot_id >= self.slots.len() || cur_pos == 0 {
            return Ok(false);
        }
        let align = 2 * self.tp.max(1);
        if region.base_pos % align != 0 {
            return Ok(false);
        }
        let is_tq = self.tq_gpu.is_some();
        let is_fp4_native = self.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(false);
        if is_tq && !is_fp4_native {
            return Ok(false);
        }
        self.cmd.exec(&mut self.dev)?;
        self.hub.barrier();

        let n_l = (valid_layers as usize).min(TOTAL_LAYERS).max(1);
        let is_full_layers = n_l >= TOTAL_LAYERS;
        let (win_all, st_arr) = if let Some(pair) = pre_captured {
            let win_len = cur_pos.min(WINDOW_SIZE);
            if pair.0.len() != n_l * win_len * (HEAD_DIM * 2) {
                return Ok(false);
            }
            pair
        } else {
            self.download_cont_window_and_comp_layers(region.live_ring_idx, cur_pos, n_l)?
        };

        self.slot_tick += 1;
        let keep_toks = cur_pos.min(token_ids.len());
        if is_fp4_native {
            let (ik_w_va, ik_s_va, fp4_q_va, fp4_s_va) = {
                let tq = self.tq_gpu.as_ref().unwrap();
                (tq.ik_w_va, tq.ik_s_va, tq.fp4_kv_q_va, tq.fp4_kv_s_va)
            };
            let mut ik_w_arr: [Vec<u8>; 4] = Default::default();
            let mut ik_s_arr: [Vec<u8>; 4] = Default::default();
            let mut fp4_cmp_arr: [Vec<u8>; 4] = Default::default();
            let mut clens = [0usize; 4];
            for s in 0..4 {
                let ratio = KV_SOURCE_RATIOS[s];
                let base_c = region.base_pos / ratio;
                let clen = cur_pos / ratio;
                clens[s] = clen;
                if clen == 0 {
                    continue;
                }
                let base_loc = base_c / self.tp;
                let loc_len = if clen > self.rank { (clen - 1 - self.rank) / self.tp + 1 } else { 0 };
                if loc_len > 0 {
                    let mut wb = vec![0u8; loc_len * 64];
                    let mut sb = vec![0u8; loc_len * 4];
                    download_vram_chunked(&mut self.dev, self.stg_id, ik_w_va[s] + (base_loc * 64) as u64, &mut wb)?;
                    download_vram_chunked(&mut self.dev, self.stg_id, ik_s_va[s] + (base_loc * 4) as u64, &mut sb)?;
                    ik_w_arr[s] = wb;
                    ik_s_arr[s] = sb;
                }
                let qb = clen * (HEAD_DIM / 2);
                let sb = clen * (HEAD_DIM / 16);
                let mut buf = vec![0u8; qb + sb];
                download_vram_chunked(&mut self.dev, self.stg_id, fp4_q_va[s] + (base_c * (HEAD_DIM / 2)) as u64, &mut buf[..qb])?;
                download_vram_chunked(&mut self.dev, self.stg_id, fp4_s_va[s] + (base_c * (HEAD_DIM / 16)) as u64, &mut buf[qb..])?;
                fp4_cmp_arr[s] = buf;
            }
            let slot = &mut self.slots[slot_id];
            slot.pos = cur_pos;
            slot.token_ids.clear();
            slot.token_ids.extend_from_slice(&token_ids[..keep_toks]);
            slot.format = Some(self.kv_format);
            if is_full_layers {
                slot.window_bytes = win_all.clone();
                slot.comp_state_bytes = st_arr.clone();
                slot.window_ring_floor = cur_pos.saturating_sub(WINDOW_SIZE);
            } else {
                // Keep `window_bytes` empty for 20L CED-only snapshots so full-43L paths never misread them!
                slot.window_bytes.clear();
                slot.comp_state_bytes = st_arr.clone();
                slot.window_ring_floor = cur_pos;
            }
            slot.compress_bytes = fp4_cmp_arr;
            slot.tq_ik_w_bytes = ik_w_arr;
            slot.tq_ik_s_bytes = ik_s_arr;
            slot.tq_logical_clen = clens;
            slot.tq_ingested_clen = clens;
            slot.last_used_tick = self.slot_tick;
            push_window_anchor_bounded(
                &mut slot.anchors,
                KvWindowAnchor {
                    pos: cur_pos,
                    valid_layers: n_l as u8,
                    window_bytes: win_all,
                    comp_state_bytes: st_arr,
                },
                MAX_SLOT_ANCHORS,
            );
            return Ok(true);
        }

        // Non-TQ FP16 KV save
        let mut cmp_arr: [Vec<u8>; 4] = Default::default();
        let mut cmp_lens = [0usize; 4];
        let mut ik_arr: [Vec<u8>; 4] = Default::default();
        for s in 0..4 {
            let ratio = KV_SOURCE_RATIOS[s];
            let base_c = region.base_pos / ratio;
            let clen = cur_pos / ratio;
            cmp_lens[s] = clen;
            if clen > 0 {
                let mut raw_cmp = vec![0u8; clen * HEAD_DIM * 2];
                download_vram_chunked(
                    &mut self.dev,
                    self.stg_id,
                    self.kv.compress_kv_va(s) + (base_c * HEAD_DIM * 2) as u64,
                    &mut raw_cmp,
                )?;
                cmp_arr[s] = encode_kv_vectors(self.kv_format, &raw_cmp);
                let mut raw_ik = vec![0u8; clen * INDEX_HEAD_DIM * 2];
                download_vram_chunked(
                    &mut self.dev,
                    self.stg_id,
                    self.kv.index_k_va(s) + (base_c * INDEX_HEAD_DIM * 2) as u64,
                    &mut raw_ik,
                )?;
                ik_arr[s] = raw_ik;
            }
        }
        let slot = &mut self.slots[slot_id];
        slot.pos = cur_pos;
        slot.token_ids.clear();
        slot.token_ids.extend_from_slice(&token_ids[..keep_toks]);
        slot.format = Some(self.kv_format);
        if is_full_layers {
            slot.window_bytes = win_all.clone();
            slot.window_ring_floor = cur_pos.saturating_sub(WINDOW_SIZE);
        } else {
            slot.window_bytes.clear();
            slot.window_ring_floor = cur_pos;
        }
        slot.compress_bytes = cmp_arr;
        slot.compress_lens = cmp_lens;
        slot.index_k_bytes = ik_arr;
        slot.comp_state_bytes = st_arr.clone();
        slot.last_used_tick = self.slot_tick;
        push_window_anchor_bounded(
            &mut slot.anchors,
            KvWindowAnchor {
                pos: cur_pos,
                valid_layers: n_l as u8,
                window_bytes: win_all,
                comp_state_bytes: st_arr,
            },
            MAX_SLOT_ANCHORS,
        );
        Ok(true)
    }

    /// Export `slot_id`'s live KV state across all TP ranks into a portable `VTBRN001` [`BrainContainer`]
    /// plus its optional `<= 5.5 MiB` stripped-`<think>` [`ShadowCheckpoint`] (returned on Rank 0).
    pub(in crate::ds4_engine) fn export_slot_to_brain(
        &mut self,
        slot_id: usize,
        cfg: &MayaConfig,
        meta_json: String,
        shared_ik: &Arc<Mutex<Vec<Option<([Vec<u8>; 4], [Vec<u8>; 4])>>>>,
    ) -> Result<Option<(BrainContainer, Option<ShadowCheckpoint>)>, String> {
        let target = slot_id % self.slots.len().max(1);
        if target != self.active_slot || !self.vram_slot_valid {
            self.switch_to_slot(target)?;
        }
        self.cmd.exec(&mut self.dev)?;
        if self.tq_gpu.is_some() {
            for s in 0..4 {
                self.tq_flush_pending_ingest(s)?;
            }
        }
        self.hub.barrier();

        let (cur_pos, clens) = if let Some(ref tq) = self.tq_gpu {
            (tq.logical_pos, tq.ingested_clen)
        } else {
            let p = self.kv.current_pos();
            (p, [self.kv.compress_len(0), self.kv.compress_len(1), self.kv.compress_len(2), self.kv.compress_len(3)])
        };

        // Every rank downloads its sharded MXFP4 `index_k` (`cpos % tp == rank`) for canonical TP-portable gather on Rank 0!
        if let Some(ref tq) = self.tq_gpu {
            let (ik_w_va, ik_s_va) = (tq.ik_w_va, tq.ik_s_va);
            let mut loc_w: [Vec<u8>; 4] = Default::default();
            let mut loc_s: [Vec<u8>; 4] = Default::default();
            for s in 0..4 {
                let clen = clens[s];
                let loc_len = if clen > self.rank { (clen - 1 - self.rank) / self.tp + 1 } else { 0 };
                if loc_len > 0 {
                    let mut wb = vec![0u8; loc_len * 64];
                    let mut sb = vec![0u8; loc_len * 4];
                    download_vram_chunked(&mut self.dev, self.stg_id, ik_w_va[s], &mut wb)?;
                    download_vram_chunked(&mut self.dev, self.stg_id, ik_s_va[s], &mut sb)?;
                    loc_w[s] = wb;
                    loc_s[s] = sb;
                }
            }
            shared_ik.lock().unwrap()[self.rank] = Some((loc_w, loc_s));
            self.hub.barrier();
        }

        // PR #40 (`OBS-30`): Keep `self.hub.barrier()` UNCONDITIONAL across all TP ranks even when Rank 0
        // rejects an inconsistent slot validation, preventing TP desync / deadlock during VTKV0001 shutdown!
        let res: Result<Option<(BrainContainer, Option<ShadowCheckpoint>)>, String> = if self.rank == 0 {
            (|| -> Result<Option<(BrainContainer, Option<ShadowCheckpoint>)>, String> {
                let mut token_ids = self.slots[target].token_ids.clone();
                if token_ids.len() > cur_pos {
                    token_ids.truncate(cur_pos);
                }
                if token_ids.len() != cur_pos {
                    return Err(format!(
                        "brain export slot {target} inconsistent token_ids len {} != pos {cur_pos}",
                        token_ids.len()
                    ));
                }
            let win_len = cur_pos.min(WINDOW_SIZE);
            let runs = live_window_ring_runs(cur_pos);
            let slot_bytes = HEAD_DIM * 2;
            let mut window_kv = vec![0u8; TOTAL_LAYERS * win_len * slot_bytes];
            if win_len > 0 {
                for l in 0..TOTAL_LAYERS {
                    let base_va = self.kv.window_kv_va(l);
                    let mut dst_off = l * win_len * slot_bytes;
                    for &(start_slot, count) in &runs {
                        if count == 0 {
                            continue;
                        }
                        let nb = count * slot_bytes;
                        let src_va = base_va + (start_slot * slot_bytes) as u64;
                        download_vram_chunked(
                            &mut self.dev,
                            self.stg_id,
                            src_va,
                            &mut window_kv[dst_off..dst_off + nb],
                        )?;
                        dst_off += nb;
                    }
                }
            }

            let mut comp_states: [(Vec<u8>, Vec<u8>); 3] = Default::default();
            if cur_pos > 0 {
                for s in 0..3 {
                    let (kv_va, sc_va) = self.kv.compressor_state_va(s);
                    let mut b_kv = vec![0u8; 2 * HEAD_DIM * 4];
                    let mut b_sc = vec![0u8; 2 * HEAD_DIM * 4];
                    download_vram_chunked(&mut self.dev, self.stg_id, kv_va, &mut b_kv)?;
                    download_vram_chunked(&mut self.dev, self.stg_id, sc_va, &mut b_sc)?;
                    comp_states[s] = (b_kv, b_sc);
                }
            }

            let mut compress_kv: [Vec<u8>; 4] = Default::default();
            let mut index_k: [BrainIndexKBank; 4] = Default::default();
            let is_tq_mode = self.tq_gpu.is_some();
            if is_tq_mode {
                let (fp4_native, fp4_q_va, fp4_s_va, shared_tq) = {
                    let tq = self.tq_gpu.as_ref().unwrap();
                    (tq.fp4_native, tq.fp4_kv_q_va, tq.fp4_kv_s_va, Arc::clone(&tq.shared_tq))
                };
                let ik_guard = shared_ik.lock().unwrap();
                for s in 0..4 {
                    let clen = clens[s];
                    if clen == 0 {
                        index_k[s] = BrainIndexKBank::Empty;
                        continue;
                    }
                    if fp4_native {
                        let qb = clen * (HEAD_DIM / 2);
                        let sb = clen * (HEAD_DIM / 16);
                        let mut buf = vec![0u8; qb + sb];
                        download_vram_chunked(&mut self.dev, self.stg_id, fp4_q_va[s], &mut buf[..qb])?;
                        download_vram_chunked(&mut self.dev, self.stg_id, fp4_s_va[s], &mut buf[qb..])?;
                        compress_kv[s] = buf;
                    } else {
                        let bank = shared_tq.banks[s].read().unwrap();
                        if bank.kv.len() < clen {
                            return Err(format!(
                                "brain export TurboQuant bank {s} short ({} < {clen})",
                                bank.kv.len()
                            ));
                        }
                        let mut buf = vec![0u8; clen * KV_TQ_VEC_BYTES];
                        for i in 0..clen {
                            bank.kv[i].to_bytes(&mut buf[i * KV_TQ_VEC_BYTES..(i + 1) * KV_TQ_VEC_BYTES]);
                        }
                        compress_kv[s] = buf;
                    }
                    let mut rw = Vec::with_capacity(self.tp);
                    let mut rs = Vec::with_capacity(self.tp);
                    for r in 0..self.tp {
                        let pair = ik_guard[r]
                            .as_ref()
                            .ok_or_else(|| format!("brain export missing rank {r} index_k"))?;
                        rw.push(pair.0[s].clone());
                        rs.push(pair.1[s].clone());
                    }
                    let (gw, gs) = gather_sharded_mxfp4_ik(clen, &rw, &rs)?;
                    index_k[s] = BrainIndexKBank::Mxfp4 { w: gw, s: gs };
                }
            } else {
                for s in 0..4 {
                    let clen = clens[s];
                    if clen == 0 {
                        index_k[s] = BrainIndexKBank::Empty;
                        continue;
                    }
                    let mut raw_cmp = vec![0u8; clen * HEAD_DIM * 2];
                    download_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_kv_va(s), &mut raw_cmp)?;
                    compress_kv[s] = encode_kv_vectors(self.kv_format, &raw_cmp);
                    let mut raw_ik = vec![0u8; clen * INDEX_HEAD_DIM * 2];
                    download_vram_chunked(&mut self.dev, self.stg_id, self.kv.index_k_va(s), &mut raw_ik)?;
                    index_k[s] = BrainIndexKBank::Fp16(raw_ik);
                }
            }

            let fp = BrainFingerprint::for_config(cfg);
            let flags = BRAIN_FLAG_HAS_MTP_WINDOWS
                | if is_tq_mode {
                    BRAIN_FLAG_HAS_MXFP4_INDEX_K
                } else {
                    BRAIN_FLAG_HAS_FP16_INDEX_K
                };
            let header = BrainHeader {
                version: BRAIN_VERSION,
                flags,
                kv_format: self.kv_format,
                num_layers: cfg.num_layers as u32,
                num_win_layers: TOTAL_LAYERS as u32,
                window_len: win_len as u32,
                pos: cur_pos as u64,
                created_unix: now_unix_secs(),
                yarn_factor_bits: fp.yarn_factor_bits,
                model_fingerprint: fp.model_fingerprint,
                compress_lens: [clens[0] as u64, clens[1] as u64, clens[2] as u64, clens[3] as u64],
                meta_json_len: meta_json.len() as u32,
            };
            let ckpt_opt = {
                let sl = &self.slots[target];
                let has_ckpt = sl.ckpt_pos > 0
                    && sl.ckpt_pos <= cur_pos
                    && sl.ckpt_token_ids.len() == sl.ckpt_pos
                    && !sl.ckpt_window_bytes.is_empty();
                // Sample up to `MAX_SHADOW_ANCHORS` evenly-spaced exact anchors (`<= 44 MiB`) for `OBS-16` compaction reuse!
                let valid_anchors: Vec<&KvWindowAnchor> = sl
                    .anchors
                    .iter()
                    .filter(|a| a.pos > 0 && a.pos <= cur_pos && !a.window_bytes.is_empty())
                    .collect();
                let mut shadow_anchors: Vec<ShadowAnchor> = Vec::new();
                if !valid_anchors.is_empty() {
                    if valid_anchors.len() <= MAX_SHADOW_ANCHORS {
                        for a in &valid_anchors {
                            shadow_anchors.push(ShadowAnchor {
                                pos: a.pos,
                                valid_layers: a.valid_layers,
                                window_kv: a.window_bytes.clone(),
                                comp_states: a.comp_state_bytes.clone(),
                            });
                        }
                    } else {
                        let n = valid_anchors.len();
                        for k in 0..MAX_SHADOW_ANCHORS {
                            let idx = (k * (n - 1)) / (MAX_SHADOW_ANCHORS - 1);
                            let a = valid_anchors[idx];
                            shadow_anchors.push(ShadowAnchor {
                                pos: a.pos,
                                valid_layers: a.valid_layers,
                                window_kv: a.window_bytes.clone(),
                                comp_states: a.comp_state_bytes.clone(),
                            });
                        }
                    }
                }
                if has_ckpt || !shadow_anchors.is_empty() {
                    Some(ShadowCheckpoint {
                        ckpt_pos: if has_ckpt { sl.ckpt_pos } else { 0 },
                        ckpt_token_ids: if has_ckpt { sl.ckpt_token_ids.clone() } else { Vec::new() },
                        ckpt_window_kv: if has_ckpt { sl.ckpt_window_bytes.clone() } else { Vec::new() },
                        ckpt_comp_states: if has_ckpt { sl.ckpt_comp_state_bytes.clone() } else { Default::default() },
                        anchors: shadow_anchors,
                    })
                } else {
                    None
                }
            };
            Ok(Some((
                BrainContainer {
                    header,
                    meta_json,
                    token_ids,
                    window_kv,
                    comp_states,
                    compress_kv,
                    index_k,
                },
                ckpt_opt,
            )))
            })()
        } else {
            Ok(None)
        };
        self.hub.barrier();
        res
    }

    /// Import a SHA-256 & fingerprint verified `VTBRN001` [`BrainContainer`] (and optional [`ShadowCheckpoint`])
    /// into `slot_id` across all TP ranks!
    pub(in crate::ds4_engine) fn import_brain_into_slot(
        &mut self,
        slot_id: usize,
        container: &BrainContainer,
        ckpt: Option<&ShadowCheckpoint>,
    ) -> Result<(), String> {
        let target = slot_id % self.slots.len().max(1);
        let cur_pos = container.header.pos as usize;
        let effective_cap = if self.tq_gpu.is_some() {
            self.max_context
        } else {
            self.kv.max_seq_len()
        };
        if cur_pos > effective_cap {
            return Err(format!(
                "brain pos {cur_pos} exceeds engine KV capacity {effective_cap} (increase --max-context)"
            ));
        }
        if target != self.active_slot || !self.vram_slot_valid {
            self.switch_to_slot(target)?;
        }
        self.cmd.exec(&mut self.dev)?;
        self.kv.reset();
        self.vram_slot_valid = true;

        // 1. Upload live SWA windows into exact ring positions `(first..cur_pos) % WINDOW_RING_CAP`
        let win_len = container.header.window_len as usize;
        let runs = live_window_ring_runs(cur_pos);
        let slot_bytes = HEAD_DIM * 2;
        if win_len > 0 {
            for l in 0..(container.header.num_win_layers as usize) {
                let base_va = self.kv.window_kv_va(l);
                let mut src_off = l * win_len * slot_bytes;
                for &(start_slot, count) in &runs {
                    if count == 0 {
                        continue;
                    }
                    let nb = count * slot_bytes;
                    let dst_va = base_va + (start_slot * slot_bytes) as u64;
                    upload_vram_chunked(
                        &mut self.dev,
                        self.stg_id,
                        dst_va,
                        &container.window_kv[src_off..src_off + nb],
                    )?;
                    src_off += nb;
                }
            }
        }

        // 2. Upload ratio-2 compressor partial states
        for s in 0..3 {
            let (kv_va, sc_va) = self.kv.compressor_state_va(s);
            if !container.comp_states[s].0.is_empty() {
                upload_vram_chunked(&mut self.dev, self.stg_id, kv_va, &container.comp_states[s].0)?;
            }
            if !container.comp_states[s].1.is_empty() {
                upload_vram_chunked(&mut self.dev, self.stg_id, sc_va, &container.comp_states[s].1)?;
            }
        }

        // 3. Upload compressed KV & scatter TP-portable `index_k`
        let clens: [usize; 4] = [
            container.header.compress_lens[0] as usize,
            container.header.compress_lens[1] as usize,
            container.header.compress_lens[2] as usize,
            container.header.compress_lens[3] as usize,
        ];
        if self.tq_gpu.is_some() {
            let target_tq = Arc::clone(&self.tq_archives[target]);
            let (fp4_native, fp4_q_va, fp4_s_va, fp4_cap, ik_w_va, ik_s_va, loc_cap) = {
                let tq = self.tq_gpu.as_ref().unwrap();
                (
                    tq.fp4_native,
                    tq.fp4_kv_q_va,
                    tq.fp4_kv_s_va,
                    tq.fp4_kv_cap,
                    tq.ik_w_va,
                    tq.ik_s_va,
                    tq.loc_cap,
                )
            };
            if !fp4_native && self.rank == 0 {
                target_tq.clear();
            }
            for s in 0..4 {
                let clen = clens[s];
                if clen == 0 {
                    continue;
                }
                if fp4_native {
                    if clen > fp4_cap[s] {
                        return Err(format!("brain bank {s} clen {clen} > fp4_kv_cap {}", fp4_cap[s]));
                    }
                    let qb = clen * (HEAD_DIM / 2);
                    let sb = clen * (HEAD_DIM / 16);
                    upload_vram_chunked(&mut self.dev, self.stg_id, fp4_q_va[s], &container.compress_kv[s][..qb])?;
                    upload_vram_chunked(&mut self.dev, self.stg_id, fp4_s_va[s], &container.compress_kv[s][qb..qb + sb])?;
                } else if self.rank == 0 {
                    let mut decoded = Vec::with_capacity(clen);
                    let src = &container.compress_kv[s];
                    for i in 0..clen {
                        decoded.push(TurboQuant512::from_bytes(&src[i * KV_TQ_VEC_BYTES..(i + 1) * KV_TQ_VEC_BYTES]));
                    }
                    target_tq.banks[s].write().unwrap().write_kv_batch_encoded(0, &decoded);
                }
                match &container.index_k[s] {
                    BrainIndexKBank::Mxfp4 { w, s: sc } => {
                        let (loc_w, loc_s) = scatter_sharded_mxfp4_ik(clen, w, sc, self.tp, self.rank)?;
                        let loc_len = loc_w.len() / 64;
                        if loc_len > loc_cap[s] {
                            return Err(format!(
                                "brain bank {s} local index_k {loc_len} > loc_cap {}",
                                loc_cap[s]
                            ));
                        }
                        if !loc_w.is_empty() {
                            upload_vram_chunked(&mut self.dev, self.stg_id, ik_w_va[s], &loc_w)?;
                            upload_vram_chunked(&mut self.dev, self.stg_id, ik_s_va[s], &loc_s)?;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "brain bank {s} expected MXFP4 index_k for kv_format={}",
                            self.kv_format.as_str()
                        ));
                    }
                }
            }
            let tq = self.tq_gpu.as_mut().unwrap();
            tq.shared_tq = target_tq;
            tq.logical_pos = cur_pos;
            tq.logical_clen = clens;
            tq.ingested_clen = clens;
            tq.ik_env_built_blks = [0; 4];
            tq.direct_vram_valid = [false; 4];
        } else {
            for s in 0..4 {
                let clen = clens[s];
                if clen == 0 {
                    continue;
                }
                let raw_cmp = decode_kv_vectors(container.header.kv_format, &container.compress_kv[s]);
                upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.compress_kv_va(s), &raw_cmp)?;
                match &container.index_k[s] {
                    BrainIndexKBank::Fp16(b) => {
                        upload_vram_chunked(&mut self.dev, self.stg_id, self.kv.index_k_va(s), b)?;
                    }
                    _ => {
                        return Err(format!(
                            "brain bank {s} expected FP16 index_k for kv_format={}",
                            self.kv_format.as_str()
                        ));
                    }
                }
            }
            self.kv.commit_tokens(cur_pos);
        }

        // 4. Synchronize slot metadata so the very next turn hits 100% `exact_full_reuse`, `AnchorRestore`, or `ckpt_reuse_ok`!
        let sl = &mut self.slots[target];
        sl.clear();
        sl.pos = cur_pos;
        sl.token_ids = container.token_ids.clone();
        sl.format = Some(container.header.kv_format);
        sl.window_ring_floor = cur_pos.saturating_sub(WINDOW_SIZE);
        if let Some(ck) = ckpt {
            if ck.ckpt_pos > 0 && ck.ckpt_pos <= cur_pos && ck.ckpt_token_ids.len() == ck.ckpt_pos {
                sl.ckpt_pos = ck.ckpt_pos;
                sl.ckpt_token_ids = ck.ckpt_token_ids.clone();
                sl.ckpt_window_bytes = ck.ckpt_window_kv.clone();
                sl.ckpt_comp_state_bytes = ck.ckpt_comp_states.clone();
            } else {
                sl.ckpt_pos = 0;
                sl.ckpt_token_ids.clear();
            }
            for a in &ck.anchors {
                if a.pos > 0 && a.pos <= cur_pos && !a.window_kv.is_empty() {
                    push_window_anchor_bounded(
                        &mut sl.anchors,
                        KvWindowAnchor {
                            pos: a.pos,
                            valid_layers: if a.valid_layers == 0 { TOTAL_LAYERS as u8 } else { a.valid_layers },
                            window_bytes: a.window_kv.clone(),
                            comp_state_bytes: a.comp_states.clone(),
                        },
                        MAX_SLOT_ANCHORS,
                    );
                }
            }
        } else {
            sl.ckpt_pos = 0;
            sl.ckpt_token_ids.clear();
        }
        self.slot_tick += 1;
        sl.last_used_tick = self.slot_tick;
        self.hub.barrier();
        Ok(())
    }

    /// Completely clear `slot_id`'s KV cache, TurboQuant archive, and prefix checkpoint across all TP ranks.
    pub(in crate::ds4_engine) fn reset_slot_state(&mut self, slot_id: usize) -> Result<(), String> {
        let target = slot_id % self.slots.len().max(1);
        self.cmd.exec(&mut self.dev)?;
        self.slots[target].clear();
        self.slots[target].ckpt_pos = 0;
        self.slots[target].ckpt_token_ids.clear();
        if self.rank == 0 {
            self.tq_archives[target].clear();
        }
        if target == self.active_slot {
            self.kv.reset();
            self.vram_slot_valid = true;
            if let Some(ref mut tq) = self.tq_gpu {
                tq.logical_pos = 0;
                tq.logical_clen = [0; 4];
                tq.ingested_clen = [0; 4];
                tq.ik_env_built_blks = [0; 4];
                tq.direct_vram_valid = [!tq.fp4_native; 4];
            }
        }
        self.hub.barrier();
        Ok(())
    }
}
