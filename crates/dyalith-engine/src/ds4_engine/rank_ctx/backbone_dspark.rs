//! Backbone forward pass and `DSpark` parent-conditioned Markov speculative draft heads.
//!
//! ## Scientific Lineage
//! - **A. A. Markov** (*Extension of the law of large numbers to quantities depending on each
//!   other*, *Izv. Fiz.-Mat. Obshch. Kazan. Univ.*, 2nd ser., 15(4):135–156, 1906) — discrete
//!   Markov chains and parent-conditioned transition distributions `q_d(. | x_p)`.
//! - **DeepSeek-V4.1-Flash** (`arXiv:2609.19969`), **PCTree** (`arXiv:2608.02123`), **UniVer**
//!   (`arXiv:2605.04543`), and **SwiftSpec** (`arXiv:2506.11309`). See `FOUNDATIONS.md`.

use std::time::Instant;
use dyalith_runtime::multi_volta::upload_vram_chunked;
use dyalith_config::maya_config::SamplingParams;
use dyalith_isa_sm70::ops_sm70::SplitKOut;
use dyalith_kv::kv_store::{HEAD_DIM, INDEX_HEAD_DIM, KvStore, NUM_BACKBONE_LAYERS, NUM_MTP_LAYERS};
use dyalith_sampling::sampling::{
    HybridDraftTree, Rng64, SamDrafter, ShardSampleResult, ShardTopK64Summary, ShardVerifyResult, SparseDist,
    TreeEdgeKind, TreeEdgeOutcome, TreeShardNodeResult, VOCAB_SHARD_RECORD_U32S,
    build_draft_dist_from_shards,
    build_draft_distribution, build_target_distribution, compact_penalty_history, coupled_sample_residual,
    coupled_verify_from_shards, coupled_verify_step, expand_hybrid_draft_tree, parse_shard_topk64_record,
    sample_from_logits, sample_from_shards, sample_from_sparse_dist, sample_from_tail_logits,
    verify_node_children_recursive, verify_node_from_shards,
};
use dyalith_sampling::univer_caltree::{
    expand_hybrid_draft_tree_caddtree, expand_hybrid_draft_tree_pctree,
    try_verify_tree_from_shards_univer_full, verify_node_children_univer,
    verify_node_from_shards_univer,
};
use dyalith_tokenizer::ds4_tokenizer::{
    DSPARK_NOISE_TOKEN_ID, ENGRAM_HASH_COLS, EOS_TOKEN_ID, EOT_TOKEN_ID, THINK_END_ID, THINK_START_ID,
};
use dyalith_formats::safetensors::SafeTensorsSet;

use super::{ActiveStagingDma, PendingPromo, RankCtx};
use super::super::constants::{
    CTRL_COMP_POS_OFF, CTRL_EMBED_OFF, CTRL_MKV_OFF, CTRL_PRE_OFF, CTRL_SLOT_TBL_OFF, DSPARK_BLOCK,
    DSPARK_MARKOV_RANK, EXACT_MOE_MAX_M, HC_MULT, HIDDEN_DIM, MAX_BATCH_M, N_ROUTED_EXPERTS, VOCAB_SIZE,
};
use super::super::cont_batch::{ContBatchAttnSpec, ContBatchSlotSlice};
use super::super::spec_tree::SpecTreeMeta;
use super::super::turbo_spec::{
    ds4_zero_entropy_draft_sample, ds4_zero_entropy_verify_step, gather_pruned_logits,
    verify_ds4_draft_block_b8, verify_ds4_tree_siblings_scalar_protected,
};
use super::super::weight_loader::{embed_row_to_f32, f32_bytes, pu32, pu64, u16_bytes, u32_bytes};

impl RankCtx {
    /// Run full backbone (`0..num_layers`) on `input_ids` (`1..=16`, `64`, or `128` tokens at `start_pos`) and return
    /// next-token predictions (`Vec<u32>`):
    /// - When `sampling.is_greedy()`: uses zero-overhead GPU fused `argmax` (`8 * head_m` bytes)!
    /// - When stochastic/penalized: gathers full `[head_m, VOCAB_SIZE]` logits to Rank 0, applies exact
    ///   `sample_from_logits` (with sequential speculative history extension for `m > 1`), and broadcasts!
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_backbone(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
    ) -> Result<Vec<u32>, String> {
        self.forward_backbone_tree(input_ids, start_pos, weights, engram_hashes, sampling, history, rng, ablate_scale, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_backbone_tree(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        tree: Option<&SpecTreeMeta>,
    ) -> Result<Vec<u32>, String> {
        Ok(self
            .forward_backbone_tree_inner(
                input_ids,
                start_pos,
                weights,
                engram_hashes,
                sampling,
                history,
                rng,
                ablate_scale,
                tree,
                None,
            )?
            .0)
    }

    /// PR #30 Pillar 1 (`COUPLED_DRAFTS`): Exact lossless speculative verification over `[cur_tok, drafts..]`
    /// returning `(accepted_drafts, next_tok)` with ZERO target-distribution distortion!
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_backbone_coupled(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        drafts: &[u32],
        draft_dists: &[SparseDist],
    ) -> Result<(usize, u32), String> {
        let (_, coupled_res) = self.forward_backbone_tree_inner(
            input_ids,
            start_pos,
            weights,
            engram_hashes,
            sampling,
            history,
            rng,
            ablate_scale,
            None,
            Some((drafts, draft_dists)),
        )?;
        Ok(coupled_res.unwrap_or((0, 0)))
    }

    /// PR #37: Shared backbone pass (`L0..39` + `final_norm` + `lm_head` -> `self.sc.head_logits`)
    /// returning `(head_m, v_loc, t_head_start)` for both chain and calibrated hybrid tree verification.
    #[allow(clippy::too_many_arguments)]
    fn run_backbone_to_head_logits(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        ablate_scale: Option<f32>,
        tree: Option<&SpecTreeMeta>,
    ) -> Result<(usize, u32, Instant), String> {
        self.drain_async_dspark_prefire()?;
        let m = input_ids.len();
        assert!(m >= 1 && m <= MAX_BATCH_M && (m <= 32 || m % 64 == 0));

        // 1. Zero-sync 8× smaller BF16 embed (`<= 320 KiB` via coherent sysmem) + GPU `bf16_broadcast_hc4`!
        let mut pre_init = vec![0.0f32; m * HC_MULT];
        for mi in 0..m {
            pre_init[mi * HC_MULT] = 1.0;
        }
        if m <= 32 {
            let mut emb_bf16 = vec![0u8; m * HIDDEN_DIM * 2];
            self.copy_embed_rows_bf16(weights, input_ids, &mut emb_bf16)?;
            self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
            self.push_bf16_broadcast_hc4(self.sys_ctrl_va(CTRL_EMBED_OFF), self.sc.hc_x, (HIDDEN_DIM / 4) as u32, m as u16, true);
            self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
        } else {
            let (emb_info, emb_b) = weights.bytes("embed.weight")?;
            let mut x_hc = vec![0.0f32; m * HC_MULT * HIDDEN_DIM];
            let mut row_tmp = [0.0f32; HIDDEN_DIM];
            for (mi, &tid) in input_ids.iter().enumerate() {
                embed_row_to_f32(emb_info, emb_b, tid as usize, &mut row_tmp);
                for d in 0..HIDDEN_DIM {
                    let v = row_tmp[d];
                    for c in 0..HC_MULT {
                        x_hc[(mi * HC_MULT + c) * HIDDEN_DIM + d] = v;
                    }
                }
            }
            upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.hc_x, f32_bytes(&x_hc))?;
            upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.pre_in, f32_bytes(&pre_init))?;
        }
        // Upload `pos_ids` ONCE (zero-sync for `m <= 32`, exact per-node depths for SpecTree!) into L2-cached VRAM!
        self.prepare_rope_positions_tree(start_pos, m, tree)?;
        // PR #26 Pillar 3B: publish immutable double-buffered `T[epoch & 1]` ONCE per step (0 us when clean, ~5 us on promo)!
        if self.gpu_route_on && ((self.is_iq2 && m <= 6) || m == 1) {
            self.poll_pending_promo()?;
            if self.gpu_slot_dirty {
                self.experts.lru().fill_gpu_slot_table(
                    self.num_layers,
                    N_ROUTED_EXPERTS,
                    self.e_start,
                    self.e_start + self.e_loc,
                    &mut self.gpu_slot_shadow,
                );
                self.gpu_slot_epoch ^= 1;
                let tbl_va = self.sc.gpu_slot_tbl[self.gpu_slot_epoch];
                let tbl_bytes = self.gpu_slot_shadow.clone();
                self.push_ctrl_upload(CTRL_SLOT_TBL_OFF, tbl_va, u32_bytes(&tbl_bytes), 64 * 1024, false)?;
                self.gpu_slot_dirty = false;
            }
        }
        self.step_promos_started = 0;
        self.step_boundary_cand = None;
        self.experts.lru_mut().begin_decode_step(self.active_slot);
        if let Some(ref mut tr) = self.expert_trace_bin {
            tr.advance_step();
        }
        if let Some(ref mut ring) = self.staging_ring {
            ring.begin_step();
        }

        // 2. Run all backbone layers
        for l in 0..self.num_layers {
            self.run_block(l, false, start_pos, m, weights, Some(engram_hashes), None, ablate_scale, tree)?;
        }
        self.poll_staging_and_promo(self.num_layers, self.num_layers)?;

        // PR #26 Pillar 3B step-boundary SLRU promotion: all MoE layers of this step are finished, so ANY
        // cold layer `0..num_layers` can be evicted race-free before `T[epoch ^ 1]` is rebuilt next step!
        if let Some((cand_key, _)) = self.step_boundary_cand.take() {
            let eff_admit = if self.is_iq2 { self.lru_admit_hits } else { self.mxfp4_admit_hits };
            let step_cap_ok = self.is_iq2
                || self.mxfp4_max_promo_step == 0
                || self.step_promos_started < self.mxfp4_max_promo_step;
            if step_cap_ok
                && self.pending_promo.is_none()
                && self.queued_slru_promo.is_none()
                && self.deferred_promo.is_none()
            {
                if let Some((pk, ps)) = self.experts.lru_mut().try_promote_step_boundary(cand_key, eff_admit) {
                    self.step_promos_started += 1;
                    self.gpu_slot_dirty = true;
                    if let Some(ref packer) = self.promo_packer {
                        if packer.is_idle() && !matches!(self.active_staging_dma, Some(ActiveStagingDma::Packing { .. })) {
                            packer.submit(pk.layer as usize, pk.expert, ps, false);
                            self.pending_promo = Some(PendingPromo::Packing { key: pk, slot: ps });
                        } else {
                            self.queued_slru_promo = Some((pk, ps));
                        }
                    } else {
                        self.deferred_promo = Some((pk, ps));
                    }
                }
            }
        }

        // 3. Final collapse `hc_pre(x_hc, pre_in)` -> `final_norm` -> `lm_head` (`[32320, 5120]` BF16)
        // For `M > 32` prefill chunks, compute `lm_head` ONLY on the last token (`m - 1`, 64x-128x faster)!
        let t_hd = Instant::now();
        let (head_m, hc_x_head, pre_head) = if m > 32 {
            let last = m - 1;
            (
                1usize,
                self.sc.hc_x + (last * HC_MULT * HIDDEN_DIM * 4) as u64,
                self.sc.pre_in + (last * HC_MULT * 4) as u64,
            )
        } else {
            (m, self.sc.hc_x, self.sc.pre_in)
        };
        if self.fused_ops {
            self.push_hc_pre_rms_f16(head_m, hc_x_head, pre_head, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        } else {
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, hc_x_head); pu64(&mut p, pre_head); pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, head_m as u16, 1), p, true);
            self.push_rms_f32(head_m, self.sc.sub_f32, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        }

        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        self.push_bf16(head_m, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);
        Ok((head_m, v_loc, t_hd))
    }

    /// PR #37: Exact lossless verification of a calibrated [`HybridDraftTree`] (`M <= 32`) in ONE
    /// 40-layer backbone pass!
    /// - Greedy (`T=0`): GPU `argmax` + `tm.walk_greedy` (`0 ULP` bit-identical to sequential decode!)
    /// - Stochastic (`T>0`): Zero-DMA GPU `Top-64 + LSE` (`528 B/shard`) + lossless recursive rejection
    ///   [`verify_node_from_shards`] with single-row `129 KB` fallback ONLY on uncertified/rejected rows!
    /// Returns `(win_nodes, accepted_toks, next_tok, edge_outcomes_on_rank0)`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_backbone_hybrid_tree(
        &mut self,
        tree_toks: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        tm: &SpecTreeMeta,
        hybrid_tree_rank0: Option<&HybridDraftTree>,
    ) -> Result<(Vec<usize>, Vec<u32>, u32, Vec<TreeEdgeOutcome>), String> {
        let (head_m, v_loc, t_hd) = self.run_backbone_to_head_logits(
            tree_toks,
            start_pos,
            weights,
            engram_hashes,
            ablate_scale,
            Some(tm),
        )?;
        let v_loc_u = v_loc as usize;
        let v_base = (self.rank * v_loc_u) as u32;

        if sampling.is_greedy() {
            self.push_argmax(head_m, self.sc.head_logits, self.ar_out_va, v_loc, v_loc, true);
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            self.last_verify_top4.clear();
            let mut targets = Vec::with_capacity(head_m);
            if self.token_recycle_enabled {
                let quads: Vec<(f32, u32, f32, u32)> = unsafe {
                    let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                    (0..head_m)
                        .map(|mi| {
                            (
                                f32::from_bits(*p.add(mi * 4)),
                                *p.add(mi * 4 + 1),
                                f32::from_bits(*p.add(mi * 4 + 2)),
                                *p.add(mi * 4 + 3),
                            )
                        })
                        .collect()
                };
                for &(bv, bi, sv, si) in &quads {
                    let (global_id, top4, n_v) = self
                        .hub
                        .all_reduce_top4_from_top2(self.rank, bv, v_base + bi, sv, v_base + si);
                    targets.push(global_id);
                    self.last_verify_top4.push((top4, n_v));
                }
            } else {
                let pairs: Vec<(f32, u32)> = unsafe {
                    let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                    (0..head_m)
                        .map(|mi| (f32::from_bits(*p.add(mi * 4)), *p.add(mi * 4 + 1)))
                        .collect()
                };
                for &(best_v, best_i) in &pairs {
                    let (_, global_id) = self.hub.all_reduce_argmax(self.rank, best_v, v_base + best_i);
                    targets.push(global_id);
                }
            }
            let (win_nodes, accepted_toks, next_tok) = tm.walk_greedy(tree_toks, &targets);
            let mut outcomes = Vec::new();
            if self.rank == 0 {
                if let Some(ht) = hybrid_tree_rank0 {
                    for &u in &win_nodes {
                        let pred = targets[u];
                        for &c_idx in &ht.children_by_node[u] {
                            let child = &ht.nodes[c_idx];
                            let (is_suffix, from_pred) = match child.edge {
                                TreeEdgeKind::PointMass { from_prediction } => (true, from_prediction),
                                _ => (false, false),
                            };
                            let acc = child.token == pred;
                            outcomes.push(TreeEdgeOutcome {
                                is_suffix,
                                from_prediction: from_pred,
                                q_prob: child.edge_q,
                                suffix_conf: child.suffix_conf,
                                accepted: acc,
                            });
                            if acc {
                                break;
                            }
                        }
                    }
                }
            }
            self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
            return Ok((win_nodes, accepted_toks, next_tok, outcomes));
        }

        // Stochastic exact lossless tree verification (`temp > 0`)!
        self.last_verify_top4.clear();
        let mut all_outcomes: Vec<TreeEdgeOutcome> = Vec::new();
        let mut win_nodes_r0: Vec<usize> = Vec::with_capacity(head_m);
        let mut next_tok_r0: u32 = 0;

        if self.gpu_sample && !sampling.has_penalties() && sampling.temperature > 1e-6 {
            // Compute exact first child token per node locally on every rank (topological draw order!)
            let mut qids = vec![u32::MAX; head_m];
            for mi in 0..head_m {
                for c in (mi + 1)..head_m {
                    if tm.parent[c] == mi as i16 {
                        qids[mi] = tree_toks[c];
                        break;
                    }
                }
            }
            self.write_sys_ctrl(CTRL_MKV_OFF, u32_bytes(&qids));
            let qids_va = self.sys_ctrl_va(CTRL_MKV_OFF);
            self.push_vocab_shard_topk64_lse(
                head_m,
                self.sc.head_logits,
                self.ar_out_va,
                qids_va,
                v_loc,
                v_base,
                v_loc,
                sampling.temperature,
                true,
            );
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, head_m * VOCAB_SHARD_RECORD_U32S);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            let row_shards: Vec<Vec<ShardTopK64Summary>> = if self.rank == 0 {
                let words = unsafe {
                    std::slice::from_raw_parts(
                        self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                        self.tp * head_m * VOCAB_SHARD_RECORD_U32S,
                    )
                };
                (0..head_m)
                    .map(|mi| {
                        (0..self.tp)
                            .map(|r| {
                                let off = (r * head_m + mi) * VOCAB_SHARD_RECORD_U32S;
                                parse_shard_topk64_record(&words[off..off + VOCAB_SHARD_RECORD_U32S])
                            })
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let mut cur = 0usize;
            let mut done = false;
            let mut row_logits = if self.rank == 0 { vec![0.0f32; VOCAB_SIZE] } else { Vec::new() };
            if self.rank == 0 {
                let ht = hybrid_tree_rank0.expect("Rank 0 must provide HybridDraftTree");
                // PR #42: When `VOLTA_UNIVER=1` and all tree nodes are shard-Complete (`T=0`, `top_p<1`, `top_k>0`, `min_p>0`),
                // execute FULL multi-step vertical-recharge exact rational `UniVer` (`arXiv:2605.04543` Eqs. 3–7) with 0 extra DMA!
                if self.univer_enabled {
                    if let Some((wn, nt, outs)) =
                        try_verify_tree_from_shards_univer_full(&row_shards, ht, sampling, rng)
                    {
                        win_nodes_r0 = wn;
                        next_tok_r0 = nt;
                        all_outcomes = outs;
                        done = true;
                    }
                }
                if !done {
                    win_nodes_r0.push(0);
                }
            }
            loop {
                let mut req_fb = u32::MAX;
                let mut fb_kind = 0u8; // 0 = full row, 1 = child 0 rejected, 2 = leaf tail
                let mut fb_tail_floor = f32::NEG_INFINITY;
                if self.rank == 0 {
                    let ht = hybrid_tree_rank0.expect("Rank 0 must provide HybridDraftTree");
                    while !done {
                        let node_res = if self.univer_enabled {
                            verify_node_from_shards_univer(&row_shards[cur], ht, cur, sampling, rng)
                        } else {
                            verify_node_from_shards(&row_shards[cur], ht, cur, sampling, rng)
                        };
                        match node_res {
                            TreeShardNodeResult::AcceptedChild { child_idx, mut outcomes } => {
                                all_outcomes.append(&mut outcomes);
                                win_nodes_r0.push(child_idx);
                                cur = child_idx;
                            }
                            TreeShardNodeResult::Terminated { next_tok, mut outcomes } => {
                                all_outcomes.append(&mut outcomes);
                                next_tok_r0 = next_tok;
                                done = true;
                            }
                            TreeShardNodeResult::NeedRowFallbackAfterChild0Reject { child0_outcome } => {
                                all_outcomes.push(child0_outcome);
                                req_fb = cur as u32;
                                fb_kind = 1;
                                break;
                            }
                            TreeShardNodeResult::NeedLeafTailFallback { cert_floor, mut outcomes } => {
                                all_outcomes.append(&mut outcomes);
                                req_fb = cur as u32;
                                fb_kind = 2;
                                fb_tail_floor = cert_floor;
                                break;
                            }
                            TreeShardNodeResult::NeedRowFullFallback => {
                                req_fb = cur as u32;
                                fb_kind = 0;
                                break;
                            }
                        }
                    }
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4]
                        .copy_from_slice(&req_fb.to_le_bytes());
                }
                self.hub.broadcast_from_rank0(self.rank, 4);
                let fb_row = unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32) };
                if fb_row == u32::MAX {
                    break;
                }
                // Single-row exact fallback (`129 KB/GPU` ONLY for the rejected/tail node!)
                let mi = fb_row as usize;
                let row_va = self.sc.head_logits + (mi * v_loc_u * 4) as u64;
                self.dev.dma_copy(self.ar_out_va, row_va, v_loc_u * 4)?;
                let t_ar2 = Instant::now();
                self.hub.all_gather_f32(self.rank, v_loc_u);
                self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
                if self.rank == 0 {
                    let ht = hybrid_tree_rank0.expect("Rank 0 must provide HybridDraftTree");
                    let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                    row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                    if fb_kind == 2 {
                        next_tok_r0 = sample_from_tail_logits(&row_logits, sampling, fb_tail_floor, rng);
                        done = true;
                    } else {
                        let target_p = build_target_distribution(&mut row_logits, sampling, &[]);
                        let start_c = if fb_kind == 1 { 1 } else { 0 };
                        let (acc_child, bonus_tok, mut outs) = if self.univer_enabled {
                            verify_node_children_univer(&target_p, ht, mi, start_c, rng)
                        } else {
                            verify_node_children_recursive(&target_p, ht, mi, start_c, rng)
                        };
                        all_outcomes.append(&mut outs);
                        if let Some(c_idx) = acc_child {
                            win_nodes_r0.push(c_idx);
                            cur = c_idx;
                        } else {
                            next_tok_r0 = bonus_tok.unwrap_or(0);
                            done = true;
                        }
                    }
                }
            }
        } else {
            // Penalties active or `VOLTA_GPU_SAMPLE=0`: exact full-vocab gather + lazy visited-node walk!
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            self.dev.dma_copy(self.ar_out_va, self.sc.head_logits, head_m * v_loc_u * 4)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, head_m * v_loc_u);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
            if self.rank == 0 {
                let ht = hybrid_tree_rank0.expect("Rank 0 must provide HybridDraftTree");
                let flat = self.read_ar_in_f32(self.tp * head_m * v_loc_u);
                let mut ext_hist = compact_penalty_history(history, sampling, head_m);
                let mut row_logits = vec![0.0f32; VOCAB_SIZE];
                let mut cur = 0usize;
                win_nodes_r0.push(0);
                loop {
                    for r in 0..self.tp {
                        let s_off = (r * head_m + cur) * v_loc_u;
                        row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                            .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                    }
                    let target_p = build_target_distribution(&mut row_logits, sampling, &ext_hist);
                    let (acc_child, bonus_tok, mut outs) = if self.univer_enabled {
                        verify_node_children_univer(&target_p, ht, cur, 0, rng)
                    } else {
                        verify_node_children_recursive(&target_p, ht, cur, 0, rng)
                    };
                    all_outcomes.append(&mut outs);
                    if let Some(c_idx) = acc_child {
                        win_nodes_r0.push(c_idx);
                        if sampling.has_penalties() {
                            ext_hist.push(ht.nodes[c_idx].token);
                        }
                        cur = c_idx;
                    } else {
                        next_tok_r0 = bonus_tok.unwrap_or(0);
                        break;
                    }
                }
            }
        }

        // PR #40 Pillar 3: Optional 1%-step TreeSpark log-replay dumper (`VOLTA_TRACE_TREE=<path>` for PR #42 Gate G0)!
        if self.rank == 0 {
            if let (Some(ref mut ttr), Some(ht)) = (&mut self.tree_trace, hybrid_tree_rank0) {
                let n = ht.nodes.len();
                let parents: Vec<i16> = ht.nodes.iter().map(|nd| nd.parent as i16).collect();
                let tokens: Vec<u32> = ht.nodes.iter().map(|nd| nd.token).collect();
                let is_suffix: Vec<u8> = ht.nodes.iter().map(|nd| {
                    u8::from(matches!(nd.edge, TreeEdgeKind::PointMass { .. }))
                }).collect();
                let edge_q: Vec<f32> = ht.nodes.iter().map(|nd| nd.edge_q).collect();
                let empty_top8 = vec![[(0u32, 0.0f32); 8]; n];
                ttr.maybe_log_tree_step(&parents, &tokens, &is_suffix, &edge_q, win_nodes_r0.len().saturating_sub(1), &empty_top8);
            }
        }

        // Broadcast winning path `[win_len, next_tok, win_nodes[0..win_len]]` (`<= 136 B`) to all TP ranks!
        if self.rank == 0 {
            let mut msg = [0u32; 34];
            let wl = win_nodes_r0.len().min(32);
            msg[0] = wl as u32;
            msg[1] = next_tok_r0;
            for (i, &wn) in win_nodes_r0.iter().take(wl).enumerate() {
                msg[2 + i] = wn as u32;
            }
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..136].copy_from_slice(u32_bytes(&msg));
        }
        self.hub.broadcast_from_rank0(self.rank, 136);
        let (win_nodes, next_tok) = unsafe {
            let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
            let wl = (*p as usize).clamp(1, head_m);
            let nt = *p.add(1);
            let wn: Vec<usize> = (0..wl).map(|i| *p.add(2 + i) as usize).collect();
            (wn, nt)
        };
        let accepted_toks: Vec<u32> = win_nodes.iter().skip(1).map(|&ni| tree_toks[ni]).collect();
        self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
        Ok((win_nodes, accepted_toks, next_tok, all_outcomes))
    }

    #[allow(clippy::too_many_arguments)]
    fn score_tokens_log_prob_readonly(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        ablate_scale: Option<f32>,
        mask: Option<dyalith_shield::CounterfactualMask>,
    ) -> Result<f32, String> {
        let head_m = input_ids.len().min(target_ids.len()).min(8);
        if head_m == 0 {
            return Ok(0.0);
        }
        self.read_only_probe = true;
        self.counterfactual_probe = mask;
        let run_res = self.run_backbone_to_head_logits(
            &input_ids[..head_m],
            start_pos,
            weights,
            &engram_hashes[..head_m],
            ablate_scale,
            None,
        );
        self.counterfactual_probe = None;
        self.read_only_probe = false;
        let (_hm, v_loc, _t_hd) = run_res?;

        // Reuse `push_vocab_shard_topk64_lse` (`528 B/row/shard`, `qids_va`) for exact `log P(target_id)`!
        let v_loc_u = v_loc as usize;
        let v_base = (self.rank * v_loc_u) as u32;
        self.write_sys_ctrl(CTRL_MKV_OFF, u32_bytes(&target_ids[..head_m]));
        let qids_va = self.sys_ctrl_va(CTRL_MKV_OFF);
        self.push_vocab_shard_topk64_lse(
            head_m,
            self.sc.head_logits,
            self.ar_out_va,
            qids_va,
            v_loc,
            v_base,
            v_loc,
            1.0,
            true,
        );
        self.cmd.exec(&mut self.dev)?;
        self.hub
            .all_gather_f32(self.rank, head_m * VOCAB_SHARD_RECORD_U32S);

        let mut total_logp = 0.0f32;
        if self.rank == 0 {
            let words = unsafe {
                std::slice::from_raw_parts(
                    self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                    self.tp * head_m * VOCAB_SHARD_RECORD_U32S,
                )
            };
            let mut shard_lse = Vec::with_capacity(self.tp);
            for mi in 0..head_m {
                shard_lse.clear();
                let mut target_logit = f32::NEG_INFINITY;
                for r in 0..self.tp {
                    let off = (r * head_m + mi) * VOCAB_SHARD_RECORD_U32S;
                    let s = parse_shard_topk64_record(&words[off..off + VOCAB_SHARD_RECORD_U32S]);
                    let lse = if s.local_max.is_finite() && s.local_sum_exp > 0.0 {
                        s.local_max + s.local_sum_exp.ln()
                    } else {
                        f32::NEG_INFINITY
                    };
                    shard_lse.push((s.local_max, lse));
                    if s.draft_logit.is_finite() && s.draft_logit > target_logit {
                        target_logit = s.draft_logit;
                    }
                }
                let lp = dyalith_shield::log_prob_from_shard_lse(&shard_lse, target_logit);
                if lp.is_finite() {
                    total_logp += lp;
                }
            }
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4]
                .copy_from_slice(&total_logp.to_le_bytes());
        }
        self.hub.broadcast_from_rank0(self.rank, 4);
        let synced_logp = unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const f32) };
        Ok(synced_logp)
    }

    /// PR #51 Pillar 2: Zero-copy taint-closed counterfactual verification (`O1`/`O2`/`O4`, `0` new SASS,
    /// `0 ULP` live KV preservation!) evaluating `delta_logp = log P_full(y_inv) - log P_masked(y_inv)`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn verify_tokens_counterfactual(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        start_pos: usize,
        mask: dyalith_shield::CounterfactualMask,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        ablate_scale: Option<f32>,
    ) -> Result<dyalith_shield::CounterfactualResult, String> {
        let t0 = Instant::now();
        let n = input_ids.len().min(target_ids.len()).min(8);
        let logp_full = self.score_tokens_log_prob_readonly(
            &input_ids[..n],
            &target_ids[..n],
            start_pos,
            weights,
            &engram_hashes[..n],
            ablate_scale,
            None,
        )?;
        let logp_masked = self.score_tokens_log_prob_readonly(
            &input_ids[..n],
            &target_ids[..n],
            start_pos,
            weights,
            &engram_hashes[..n],
            ablate_scale,
            Some(mask),
        )?;
        Ok(dyalith_shield::CounterfactualResult {
            kind_label: mask.kind.as_str(),
            num_tokens: n,
            logp_full,
            logp_masked,
            delta_logp: logp_full - logp_masked,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backbone_tree_inner(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        tree: Option<&SpecTreeMeta>,
        coupled: Option<(&[u32], &[SparseDist])>,
    ) -> Result<(Vec<u32>, Option<(usize, u32)>), String> {
        let (head_m, v_loc, t_hd) = self.run_backbone_to_head_logits(
            input_ids,
            start_pos,
            weights,
            engram_hashes,
            ablate_scale,
            tree,
        )?;

        let has_quarantine = self.active_quarantine.is_some();
        let preds = if sampling.is_greedy() && !has_quarantine {
            // Greedy fast-path: fused GPU top-2 `argmax` writing `16*head_m` bytes directly to sysmem!
            self.push_argmax(head_m, self.sc.head_logits, self.ar_out_va, v_loc, v_loc, true);
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            let v_base = (self.rank * v_loc as usize) as u32;
            self.last_verify_top4.clear();
            let mut out = Vec::with_capacity(head_m);
            if self.token_recycle_enabled {
                let quads: Vec<(f32, u32, f32, u32)> = unsafe {
                    let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                    (0..head_m)
                        .map(|mi| {
                            (
                                f32::from_bits(*p.add(mi * 4)),
                                *p.add(mi * 4 + 1),
                                f32::from_bits(*p.add(mi * 4 + 2)),
                                *p.add(mi * 4 + 3),
                            )
                        })
                        .collect()
                };
                for &(bv, bi, sv, si) in &quads {
                    let (global_id, top4, n_v) = self
                        .hub
                        .all_reduce_top4_from_top2(self.rank, bv, v_base + bi, sv, v_base + si);
                    out.push(global_id);
                    self.last_verify_top4.push((top4, n_v));
                }
            } else {
                let pairs: Vec<(f32, u32)> = unsafe {
                    let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                    (0..head_m).map(|mi| (f32::from_bits(*p.add(mi * 4)), *p.add(mi * 4 + 1))).collect()
                };
                for &(best_v, best_i) in &pairs {
                    let (_, global_id) = self.hub.all_reduce_argmax(self.rank, best_v, v_base + best_i);
                    out.push(global_id);
                }
            }
            out
        // Track 9 (`arXiv:2612.25280`): when Zero-Entropy is active on unfiltered `T > 0`, use exact full-vocab
        // coupled path directly (skips shard Top-64 truncation so drafter & verifier share identical RNG stream).
        } else if coupled.is_some()
            && self.turbo_flags.zero_entropy
            && !sampling.has_penalties()
            && sampling.temperature > 1e-6
            && sampling.top_p >= 0.9999
            && sampling.top_k == 0
            && sampling.min_p <= 0.0
        {
            // Fall straight into the exact full-vocab coupled loop below.
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            let v_loc_u = v_loc as usize;
            self.dev.dma_copy(self.ar_out_va, self.sc.head_logits, head_m * v_loc_u * 4)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, head_m * v_loc_u);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
            let (drafts, _) = coupled.unwrap();
            let req_seed = sampling.seed.unwrap_or(0);
            if self.rank == 0 {
                let mut row_logits = vec![0.0f32; VOCAB_SIZE];
                let mut accepted_drafts = 0usize;
                let mut next_tok = 0u32;
                let mut rejected = false;
                {
                    let flat = self.read_ar_in_f32(self.tp * head_m * v_loc_u);
                    for mi in 0..head_m {
                        for r in 0..self.tp {
                            let s_off = (r * head_m + mi) * v_loc_u;
                            row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                                .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                        }
                        let tok_pos = start_pos + mi;
                        if mi < drafts.len() {
                            match ds4_zero_entropy_verify_step(
                                drafts[mi],
                                &row_logits,
                                sampling.temperature,
                                req_seed,
                                tok_pos,
                            )? {
                                dyalith_spec::zero_entropy_spec::StepVerifyDecision::Accept(_) => {
                                    accepted_drafts += 1;
                                }
                                dyalith_spec::zero_entropy_spec::StepVerifyDecision::Reject { replacement } => {
                                    next_tok = replacement;
                                    rejected = true;
                                    break;
                                }
                            }
                        } else {
                            next_tok = ds4_zero_entropy_draft_sample(
                                &row_logits,
                                sampling.temperature,
                                req_seed,
                                tok_pos,
                            )?;
                        }
                    }
                }
                if !rejected && head_m <= drafts.len() {
                    next_tok = drafts.last().copied().unwrap_or(0);
                }
                let pair = [accepted_drafts as u32, next_tok];
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8]
                    .copy_from_slice(u32_bytes(&pair));
            }
            self.hub.broadcast_from_rank0(self.rank, 8);
            let (acc_n, nt) = unsafe {
                let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                (*p as usize, *p.add(1))
            };
            self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
            return Ok((Vec::new(), Some((acc_n, nt))));
        } else if self.gpu_sample && !has_quarantine && !sampling.has_penalties() && sampling.temperature > 1e-6 {
            // PR #32 Pillar 1: Zero-Bias GPU Vocab-Shard `Top-64 + LogSumExp` (`528 B/row/shard`, 245× less PCIe,
            // 0 `history.to_vec()` clone, single-row `all_gather_f32` fallback ONLY on rare uncertified tail draws!).
            self.last_verify_top4.clear();
            let v_loc_u = v_loc as usize;
            let v_base = (self.rank * v_loc_u) as u32;
            let qids_va = if let Some((drafts, _)) = coupled {
                let mut qids = vec![u32::MAX; head_m];
                for mi in 0..head_m {
                    if let Some(&dt) = drafts.get(mi) {
                        qids[mi] = dt;
                    }
                }
                self.write_sys_ctrl(CTRL_MKV_OFF, u32_bytes(&qids));
                self.sys_ctrl_va(CTRL_MKV_OFF)
            } else {
                0u64
            };
            self.push_vocab_shard_topk64_lse(
                head_m,
                self.sc.head_logits,
                self.ar_out_va,
                qids_va,
                v_loc,
                v_base,
                v_loc,
                sampling.temperature,
                true,
            );
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, head_m * VOCAB_SHARD_RECORD_U32S);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            // Parse all `(head_m, tp)` shard summaries on Rank 0 BEFORE any rare single-row fallback touches `ar_in`.
            let row_shards: Vec<Vec<ShardTopK64Summary>> = if self.rank == 0 {
                let words = unsafe {
                    std::slice::from_raw_parts(
                        self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                        self.tp * head_m * VOCAB_SHARD_RECORD_U32S,
                    )
                };
                (0..head_m)
                    .map(|mi| {
                        (0..self.tp)
                            .map(|r| {
                                let off = (r * head_m + mi) * VOCAB_SHARD_RECORD_U32S;
                                parse_shard_topk64_record(&words[off..off + VOCAB_SHARD_RECORD_U32S])
                            })
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };

            if let Some((drafts, draft_dists)) = coupled {
                let mut accepted_drafts = 0usize;
                let mut next_tok = 0u32;
                let mut rejected = false;
                let mut cur_mi = 0usize;
                let mut row_logits = if self.rank == 0 { vec![0.0f32; VOCAB_SIZE] } else { Vec::new() };
                loop {
                    let mut req_fb = u32::MAX;
                    let mut fb_kind = 0u8; // 0 = full verify/sample, 1 = already-rejected residual, 2 = conditional tail
                    let mut fb_tail_floor = f32::NEG_INFINITY;
                    if self.rank == 0 {
                        while cur_mi < head_m {
                            let mi = cur_mi;
                            if mi < drafts.len() {
                                let fallback_pm;
                                let q = if let Some(d) = draft_dists.get(mi) {
                                    d
                                } else {
                                    fallback_pm = SparseDist::point_mass(drafts[mi]);
                                    &fallback_pm
                                };
                                match coupled_verify_from_shards(&row_shards[mi], drafts[mi], q, sampling, rng) {
                                    ShardVerifyResult::Accepted(_) => {
                                        accepted_drafts += 1;
                                        cur_mi += 1;
                                    }
                                    ShardVerifyResult::Rejected(out_tok) => {
                                        next_tok = out_tok;
                                        rejected = true;
                                        cur_mi = head_m;
                                        break;
                                    }
                                    ShardVerifyResult::RejectedNeedResidualFallback => {
                                        req_fb = mi as u32;
                                        fb_kind = 1;
                                        break;
                                    }
                                    ShardVerifyResult::NeedFullFallback => {
                                        req_fb = mi as u32;
                                        fb_kind = 0;
                                        break;
                                    }
                                }
                            } else {
                                match sample_from_shards(&row_shards[mi], sampling, rng) {
                                    ShardSampleResult::Sampled(tok) => {
                                        next_tok = tok;
                                        cur_mi = head_m;
                                        break;
                                    }
                                    ShardSampleResult::NeedTailFallback { cert_floor } => {
                                        req_fb = mi as u32;
                                        fb_kind = 2;
                                        fb_tail_floor = cert_floor;
                                        break;
                                    }
                                    ShardSampleResult::NeedFullFallback => {
                                        req_fb = mi as u32;
                                        fb_kind = 0;
                                        break;
                                    }
                                }
                            }
                        }
                        if req_fb == u32::MAX && !rejected && head_m <= drafts.len() {
                            next_tok = drafts.last().copied().unwrap_or(0);
                        }
                        let msg = [accepted_drafts as u32, next_tok, req_fb];
                        self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..12]
                            .copy_from_slice(u32_bytes(&msg));
                    }
                    self.hub.broadcast_from_rank0(self.rank, 12);
                    let (acc_n, nt, fb_row) = unsafe {
                        let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                        (*p as usize, *p.add(1), *p.add(2))
                    };
                    if fb_row == u32::MAX {
                        self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
                        return Ok((Vec::new(), Some((acc_n, nt))));
                    }
                    // Rare single-row exact fallback (`129 KB/GPU` instead of `776 KB/GPU`!):
                    let mi = fb_row as usize;
                    let row_va = self.sc.head_logits + (mi * v_loc_u * 4) as u64;
                    self.dev.dma_copy(self.ar_out_va, row_va, v_loc_u * 4)?;
                    let t_ar2 = Instant::now();
                    self.hub.all_gather_f32(self.rank, v_loc_u);
                    self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
                    if self.rank == 0 {
                        let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                        row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                        if mi < drafts.len() {
                            let target_p = build_target_distribution(&mut row_logits, sampling, &[]);
                            let fallback_pm;
                            let q = if let Some(d) = draft_dists.get(mi) {
                                d
                            } else {
                                fallback_pm = SparseDist::point_mass(drafts[mi]);
                                &fallback_pm
                            };
                            if fb_kind == 1 {
                                // Rejection ALREADY decided (`u * q_x > p_x`) -> sample strictly from exact residual!
                                next_tok = coupled_sample_residual(q, &target_p, rng);
                                rejected = true;
                                cur_mi = head_m;
                            } else {
                                let (acc, out_tok) = coupled_verify_step(drafts[mi], q, &target_p, rng);
                                if acc {
                                    accepted_drafts += 1;
                                    cur_mi = mi + 1;
                                } else {
                                    next_tok = out_tok;
                                    rejected = true;
                                    cur_mi = head_m;
                                }
                            }
                        } else if fb_kind == 2 {
                            next_tok = sample_from_tail_logits(&row_logits, sampling, fb_tail_floor, rng);
                            cur_mi = head_m;
                        } else {
                            let target_p = build_target_distribution(&mut row_logits, sampling, &[]);
                            next_tok = sample_from_sparse_dist(&target_p, rng);
                            cur_mi = head_m;
                        }
                    }
                }
            }

            let mut sampled = if self.rank == 0 { vec![0u32; head_m] } else { Vec::new() };
            let mut cur_mi = 0usize;
            let mut row_logits = if self.rank == 0 { vec![0.0f32; VOCAB_SIZE] } else { Vec::new() };
            loop {
                let mut req_fb = u32::MAX;
                let mut fb_tail: Option<f32> = None;
                if self.rank == 0 {
                    while cur_mi < head_m {
                        match sample_from_shards(&row_shards[cur_mi], sampling, rng) {
                            ShardSampleResult::Sampled(tid) => {
                                sampled[cur_mi] = tid;
                                cur_mi += 1;
                            }
                            ShardSampleResult::NeedTailFallback { cert_floor } => {
                                req_fb = cur_mi as u32;
                                fb_tail = Some(cert_floor);
                                break;
                            }
                            ShardSampleResult::NeedFullFallback => {
                                req_fb = cur_mi as u32;
                                break;
                            }
                        }
                    }
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4]
                        .copy_from_slice(&req_fb.to_le_bytes());
                }
                self.hub.broadcast_from_rank0(self.rank, 4);
                let fb_row = unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32) };
                if fb_row == u32::MAX {
                    break;
                }
                let mi = fb_row as usize;
                let row_va = self.sc.head_logits + (mi * v_loc_u * 4) as u64;
                self.dev.dma_copy(self.ar_out_va, row_va, v_loc_u * 4)?;
                let t_ar2 = Instant::now();
                self.hub.all_gather_f32(self.rank, v_loc_u);
                self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
                if self.rank == 0 {
                    let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                    row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                    sampled[mi] = if let Some(floor) = fb_tail {
                        sample_from_tail_logits(&row_logits, sampling, floor, rng)
                    } else {
                        sample_from_logits(&mut row_logits, sampling, &[], rng)
                    };
                    cur_mi = mi + 1;
                }
            }
            if self.rank == 0 {
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..head_m * 4]
                    .copy_from_slice(u32_bytes(&sampled));
            }
            self.hub.broadcast_from_rank0(self.rank, head_m * 4);
            unsafe {
                let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                std::slice::from_raw_parts(p, head_m).to_vec()
            }
        } else {
            self.last_verify_top4.clear();
            // Full-vocab fallback path (penalties active or `VOLTA_GPU_SAMPLE=0`): compact trailing-512 history!
            if self.deferred_promo.is_some() {
                let hd_sem = self.cmd.kick_async(&mut self.dev)?;
                self.run_deferred_promo(weights)?;
                if let Some(sem) = hd_sem {
                    self.dev.compute_wait(sem)?;
                }
            } else {
                self.cmd.exec(&mut self.dev)?;
            }
            let v_loc_u = v_loc as usize;
            self.dev.dma_copy(self.ar_out_va, self.sc.head_logits, head_m * v_loc_u * 4)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, head_m * v_loc_u);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            if let Some((drafts, draft_dists)) = coupled {
                // Track 9 (`arXiv:2612.25280`): Deterministic Zero-Entropy Gumbel-max coupled verification
                // on exact unfiltered `T > 0` sampling (`DYALITH_DS4_ZERO_ENTROPY=0` restores legacy path).
                let use_zero_entropy = self.turbo_flags.zero_entropy
                    && !sampling.has_penalties()
                    && sampling.temperature > 1e-6
                    && sampling.top_p >= 0.9999
                    && sampling.top_k == 0
                    && sampling.min_p <= 0.0;
                if use_zero_entropy {
                    let req_seed = sampling.seed.unwrap_or(0);
                    if self.rank == 0 {
                        let mut row_logits = vec![0.0f32; VOCAB_SIZE];
                        let mut accepted_drafts = 0usize;
                        let mut next_tok = 0u32;
                        let mut rejected = false;
                        {
                            let flat = self.read_ar_in_f32(self.tp * head_m * v_loc_u);
                            for mi in 0..head_m {
                                for r in 0..self.tp {
                                    let s_off = (r * head_m + mi) * v_loc_u;
                                    row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                                        .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                                }
                                let tok_pos = start_pos + mi;
                                if mi < drafts.len() {
                                    match ds4_zero_entropy_verify_step(
                                        drafts[mi],
                                        &row_logits,
                                        sampling.temperature,
                                        req_seed,
                                        tok_pos,
                                    )? {
                                        dyalith_spec::zero_entropy_spec::StepVerifyDecision::Accept(_) => {
                                            accepted_drafts += 1;
                                        }
                                        dyalith_spec::zero_entropy_spec::StepVerifyDecision::Reject { replacement } => {
                                            next_tok = replacement;
                                            rejected = true;
                                            break;
                                        }
                                    }
                                } else {
                                    next_tok = ds4_zero_entropy_draft_sample(
                                        &row_logits,
                                        sampling.temperature,
                                        req_seed,
                                        tok_pos,
                                    )?;
                                }
                            }
                        }
                        if !rejected && head_m <= drafts.len() {
                            next_tok = drafts.last().copied().unwrap_or(0);
                        }
                        let pair = [accepted_drafts as u32, next_tok];
                        self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8]
                            .copy_from_slice(u32_bytes(&pair));
                    }
                    self.hub.broadcast_from_rank0(self.rank, 8);
                    let (acc_n, nt) = unsafe {
                        let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                        (*p as usize, *p.add(1))
                    };
                    self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
                    return Ok((Vec::new(), Some((acc_n, nt))));
                }
                if self.rank == 0 {
                    let flat = self.read_ar_in_f32(self.tp * head_m * v_loc_u);
                    let mut ext_hist = compact_penalty_history(history, sampling, head_m);
                    let mut row_logits = vec![0.0f32; VOCAB_SIZE];
                    let mut accepted_drafts = 0usize;
                    let mut next_tok = 0u32;
                    let mut rejected = false;
                    for mi in 0..head_m {
                        for r in 0..self.tp {
                            let s_off = (r * head_m + mi) * v_loc_u;
                            row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                                .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                        }
                        let target_p = build_target_distribution(&mut row_logits, sampling, &ext_hist);
                        if mi < drafts.len() {
                            let fallback_pm;
                            let q = if let Some(d) = draft_dists.get(mi) {
                                d
                            } else {
                                fallback_pm = SparseDist::point_mass(drafts[mi]);
                                &fallback_pm
                            };
                            let (acc, out_tok) = coupled_verify_step(drafts[mi], q, &target_p, rng);
                            if acc {
                                accepted_drafts += 1;
                                if sampling.has_penalties() {
                                    ext_hist.push(drafts[mi]);
                                }
                            } else {
                                next_tok = out_tok;
                                rejected = true;
                                break;
                            }
                        } else {
                            next_tok = sample_from_sparse_dist(&target_p, rng);
                        }
                    }
                    if !rejected && head_m <= drafts.len() {
                        next_tok = drafts.last().copied().unwrap_or(0);
                    }
                    let pair = [accepted_drafts as u32, next_tok];
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8]
                        .copy_from_slice(u32_bytes(&pair));
                }
                self.hub.broadcast_from_rank0(self.rank, 8);
                let (acc_n, nt) = unsafe {
                    let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                    (*p as usize, *p.add(1))
                };
                self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
                return Ok((Vec::new(), Some((acc_n, nt))));
            }

            if self.rank == 0 {
                let flat = self.read_ar_in_f32(self.tp * head_m * v_loc_u);
                let mut sampled = Vec::with_capacity(head_m);
                let mut ext_hist = compact_penalty_history(history, sampling, head_m);
                let mut row_logits = vec![0.0f32; VOCAB_SIZE];
                for mi in 0..head_m {
                    if mi > 0 && mi < input_ids.len() && sampling.has_penalties() {
                        ext_hist.push(input_ids[mi]);
                    }
                    for r in 0..self.tp {
                        let s_off = (r * head_m + mi) * v_loc_u;
                        row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                            .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                    }
                    if let Some((ref q_spec, ref q_state, ref q_tok)) = self.active_quarantine {
                        dyalith_shield::apply_quarantine_logit_mask(
                            &mut row_logits,
                            q_spec,
                            q_state,
                            q_tok.id_to_bytes(),
                            q_tok.is_special(),
                            EOS_TOKEN_ID,
                            EOT_TOKEN_ID,
                        );
                    }
                    let tid = sample_from_logits(&mut row_logits, sampling, &ext_hist, rng);
                    sampled.push(tid);
                }
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..head_m * 4]
                    .copy_from_slice(u32_bytes(&sampled));
            }
            self.hub.broadcast_from_rank0(self.rank, head_m * 4);
            unsafe {
                let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                std::slice::from_raw_parts(p, head_m).to_vec()
            }
        };
        self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
        Ok((preds, None))
    }

    /// PR #34 Pillar 1: True Shared-MoE Continuous Batching Forward Pass (`1 <= B <= 4`, `1 <= M_tot <= 32`).
    /// Executes Embed, Engram (L1/L14), FP8 dense trunk, ALL 40 layers of Exact Associative `MXFP4` MoE
    /// (`W1/W3/W2` VRAM + AVX-512 cold + `ColdCoop` Auto-Gate), AllReduce, and `lm_head` ONCE across all
    /// concurrent active slots, while Attention/KV/Compressor/Indexer run independently per slot on disjoint
    /// `(live_ring_idx, kv_base_pos)` slices (`0 ULP` Exact MoE parity vs sequential `B = 1`!).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_backbone_cont_batch(
        &mut self,
        cb: &ContBatchAttnSpec,
        flat_input_ids: &[u32],
        flat_engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        weights: &SafeTensorsSet,
        slot_samplings: &[&SamplingParams],
        slot_histories: &[&[u32]],
        slot_rngs: &mut [&mut Rng64],
    ) -> Result<Vec<Vec<u32>>, String> {
        let m = cb.total_m;
        self.drain_async_dspark_prefire()?;
        debug_assert!(m >= 1 && m <= EXACT_MOE_MAX_M);
        debug_assert_eq!(flat_input_ids.len(), m);
        debug_assert_eq!(flat_engram_hashes.len(), m);
        debug_assert_eq!(cb.slices.len(), slot_samplings.len());

        // 1. Batched BF16 Embed (`<= 320 KiB` via coherent sysmem) + `bf16_broadcast_hc4` + `pre_in`!
        let mut pre_init = vec![0.0f32; m * HC_MULT];
        for mi in 0..m {
            pre_init[mi * HC_MULT] = 1.0;
        }
        let mut emb_bf16 = vec![0u8; m * HIDDEN_DIM * 2];
        self.copy_embed_rows_bf16(weights, flat_input_ids, &mut emb_bf16)?;
        self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
        self.push_bf16_broadcast_hc4(
            self.sys_ctrl_va(CTRL_EMBED_OFF),
            self.sc.hc_x,
            (HIDDEN_DIM / 4) as u32,
            m as u16,
            true,
        );
        self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
        self.prepare_rope_positions_cont_batch(&cb.row_positions)?;

        // Per-row Focus & Ablate scales (left empty when ALL slots are unsteered -> full-speed BF16/P2P AR!).
        let any_focus = cb.slices.iter().any(|s| s.focus_scale.map_or(false, |v| v.abs() > 1e-6));
        let any_ablate = cb.slices.iter().any(|s| s.ablate_scale.map_or(false, |v| v.abs() > 1e-6));
        self.active_focus_scale = None;
        self.active_focus_row_scales.clear();
        self.active_ablate_row_scales.clear();
        if any_focus {
            self.active_focus_row_scales.resize(m, 0.0);
            for sl in &cb.slices {
                if let Some(sc) = sl.focus_scale {
                    for v in &mut self.active_focus_row_scales[sl.row_off..sl.row_off + sl.m_rows] {
                        *v = sc;
                    }
                }
            }
        }
        if any_ablate {
            self.active_ablate_row_scales.resize(m, 0.0);
            for sl in &cb.slices {
                if let Some(sc) = sl.ablate_scale {
                    for v in &mut self.active_ablate_row_scales[sl.row_off..sl.row_off + sl.m_rows] {
                        *v = sc;
                    }
                }
            }
        }

        self.step_promos_started = 0;
        self.step_boundary_cand = None;
        self.experts.lru_mut().begin_decode_step(self.active_slot);
        if let Some(ref mut tr) = self.expert_trace_bin {
            tr.advance_step();
        }
        if let Some(ref mut ring) = self.staging_ring {
            ring.begin_step();
        }

        // 2. Shared 40-layer backbone (ONE MoE pass across all B active slots!)
        let mut blk_res = Ok(());
        for l in 0..self.num_layers {
            if let Err(e) = self.run_block_inner(
                l,
                false,
                0,
                m,
                weights,
                Some(flat_engram_hashes),
                None,
                None,
                None,
                Some(cb),
            ) {
                blk_res = Err(e);
                break;
            }
        }
        self.active_focus_row_scales.clear();
        self.active_ablate_row_scales.clear();
        blk_res?;
        self.poll_staging_and_promo(self.num_layers, self.num_layers)?;

        // 3. ONE shared Final Norm + LM Head across all `m` rows!
        let t_hd = Instant::now();
        if self.fused_ops {
            self.push_hc_pre_rms_f16(m, self.sc.hc_x, self.sc.pre_in, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        } else {
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x);
            pu64(&mut p, self.sc.pre_in);
            pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
            self.push_rms_f32(m, self.sc.sub_f32, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        }
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_loc_u = v_loc as usize;
        self.push_bf16(m, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);

        let all_greedy = slot_samplings.iter().all(|s| s.is_greedy());
        let flat_preds = if all_greedy {
            self.push_argmax(m, self.sc.head_logits, self.ar_out_va, v_loc, v_loc, true);
            self.cmd.exec(&mut self.dev)?;
            let v_base = (self.rank * v_loc_u) as u32;
            let pairs: Vec<(f32, u32)> = unsafe {
                let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                (0..m).map(|mi| (f32::from_bits(*p.add(mi * 4)), *p.add(mi * 4 + 1))).collect()
            };
            let mut out = Vec::with_capacity(m);
            for &(best_v, best_i) in &pairs {
                let (_, global_id) = self.hub.all_reduce_argmax(self.rank, best_v, v_base + best_i);
                out.push(global_id);
            }
            out
        } else {
            // Exact per-slot stochastic/mixed sampling over gathered `[m, VOCAB_SIZE]` logits on Rank 0!
            self.cmd.exec(&mut self.dev)?;
            self.dev.dma_copy(self.ar_out_va, self.sc.head_logits, m * v_loc_u * 4)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, m * v_loc_u);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
            if self.rank == 0 {
                let flat = self.read_ar_in_f32(self.tp * m * v_loc_u);
                let mut row_logits = vec![0.0f32; VOCAB_SIZE];
                let mut sampled = vec![0u32; m];
                for (b, sl) in cb.slices.iter().enumerate() {
                    let samp = slot_samplings[b];
                    let mut ext_hist = compact_penalty_history(slot_histories[b], samp, sl.m_rows);
                    for local_mi in 0..sl.m_rows {
                        let mi = sl.row_off + local_mi;
                        if local_mi > 0 && samp.has_penalties() {
                            ext_hist.push(flat_input_ids[mi]);
                        }
                        for r in 0..self.tp {
                            let s_off = (r * m + mi) * v_loc_u;
                            row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                                .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                        }
                        sampled[mi] = sample_from_logits(&mut row_logits, samp, &ext_hist, slot_rngs[b]);
                    }
                }
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..m * 4]
                    .copy_from_slice(u32_bytes(&sampled));
            }
            self.hub.broadcast_from_rank0(self.rank, m * 4);
            unsafe {
                let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                std::slice::from_raw_parts(p, m).to_vec()
            }
        };
        self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;

        let mut per_slot = Vec::with_capacity(cb.slices.len());
        for sl in &cb.slices {
            per_slot.push(flat_preds[sl.row_off..sl.row_off + sl.m_rows].to_vec());
        }
        Ok(per_slot)
    }

    /// PR #43 Pillar 3: Exact lossless Continuous-Batching verification (`B = 1..=4`, `M_tot <= 32`)
    /// supporting per-slot coupled stochastic `DSpark` drafts (`TVD = 0/1`) AND deterministic SAM suffix drafts
    /// AND `T = 0` greedy zero-DMA `argmax` (`100%` byte-identical to `B = 1`!).
    ///
    /// For each slice `b`, `slot_drafts[b]` is `(is_prefill, draft_tokens, coupled_draft_dists)`:
    /// - Returns per-slot `(accepted_drafts, next_tok, edge_outcomes)`.
    /// - For prefill slices (`is_prefill == true`), `accepted_drafts = 0` and `next_tok` is the last row's sampled token.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_backbone_cont_batch_verified(
        &mut self,
        cb: &ContBatchAttnSpec,
        flat_input_ids: &[u32],
        flat_engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        weights: &SafeTensorsSet,
        slot_samplings: &[&SamplingParams],
        slot_histories: &[&[u32]],
        slot_drafts: &[(bool, &[u32], &[SparseDist])],
        slot_rngs: &mut [&mut Rng64],
    ) -> Result<Vec<(usize, u32, Vec<TreeEdgeOutcome>)>, String> {
        let m = cb.total_m;
        self.drain_async_dspark_prefire()?;
        debug_assert!(m >= 1 && m <= EXACT_MOE_MAX_M);
        debug_assert_eq!(cb.slices.len(), slot_drafts.len());

        let has_any_coupled_local = slot_drafts
            .iter()
            .zip(slot_samplings.iter())
            .any(|(&(is_pf, dt, dd), s)| !is_pf && !dt.is_empty() && !dd.is_empty() && !s.is_greedy());
        // `dd` (`SparseDist` proposals) is populated ONLY on Rank 0 — broadcast lockstep to ALL TP ranks!
        let has_any_coupled = self.sync_stop_flag(has_any_coupled_local);
        let all_greedy = slot_samplings.iter().all(|s| s.is_greedy());

        // Fast exact path when greedy OR pure deterministic copy/SAM drafts (0 coupled stochastic dists!):
        if all_greedy || !has_any_coupled {
            let per_slot_preds = self.forward_backbone_cont_batch(
                cb,
                flat_input_ids,
                flat_engram_hashes,
                weights,
                slot_samplings,
                slot_histories,
                slot_rngs,
            )?;
            let mut out = Vec::with_capacity(cb.slices.len());
            for (bi, &(is_pf, drafts, _)) in slot_drafts.iter().enumerate() {
                let preds = &per_slot_preds[bi];
                if is_pf {
                    out.push((0, *preds.last().unwrap_or(&EOS_TOKEN_ID), Vec::new()));
                    continue;
                }
                let mut acc = 0usize;
                let mut next_tok = preds[0];
                let mut outs = Vec::with_capacity(drafts.len());
                for (k, &dt) in drafts.iter().enumerate() {
                    let hit = preds[k] == dt;
                    outs.push(TreeEdgeOutcome {
                        is_suffix: true,
                        from_prediction: false,
                        q_prob: 1.0,
                        suffix_conf: 0.75,
                        accepted: hit,
                    });
                    if hit {
                        acc += 1;
                        next_tok = preds[k + 1];
                    } else {
                        next_tok = preds[k];
                        break;
                    }
                }
                out.push((acc, next_tok, outs));
            }
            return Ok(out);
        }

        // Exact lossless stochastic coupled verification (`TVD = 0/1`) across all `B` concurrent slots!
        let mut pre_init = vec![0.0f32; m * HC_MULT];
        for mi in 0..m {
            pre_init[mi * HC_MULT] = 1.0;
        }
        let mut emb_bf16 = vec![0u8; m * HIDDEN_DIM * 2];
        self.copy_embed_rows_bf16(weights, flat_input_ids, &mut emb_bf16)?;
        self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
        self.push_bf16_broadcast_hc4(
            self.sys_ctrl_va(CTRL_EMBED_OFF),
            self.sc.hc_x,
            (HIDDEN_DIM / 4) as u32,
            m as u16,
            true,
        );
        self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
        self.prepare_rope_positions_cont_batch(&cb.row_positions)?;

        let any_focus = cb.slices.iter().any(|s| s.focus_scale.map_or(false, |v| v.abs() > 1e-6));
        let any_ablate = cb.slices.iter().any(|s| s.ablate_scale.map_or(false, |v| v.abs() > 1e-6));
        self.active_focus_scale = None;
        self.active_focus_row_scales.clear();
        self.active_ablate_row_scales.clear();
        if any_focus {
            self.active_focus_row_scales.resize(m, 0.0);
            for sl in &cb.slices {
                if let Some(sc) = sl.focus_scale {
                    for v in &mut self.active_focus_row_scales[sl.row_off..sl.row_off + sl.m_rows] {
                        *v = sc;
                    }
                }
            }
        }
        if any_ablate {
            self.active_ablate_row_scales.resize(m, 0.0);
            for sl in &cb.slices {
                if let Some(sc) = sl.ablate_scale {
                    for v in &mut self.active_ablate_row_scales[sl.row_off..sl.row_off + sl.m_rows] {
                        *v = sc;
                    }
                }
            }
        }

        self.step_promos_started = 0;
        self.step_boundary_cand = None;
        self.experts.lru_mut().begin_decode_step(self.active_slot);
        if let Some(ref mut tr) = self.expert_trace_bin {
            tr.advance_step();
        }
        if let Some(ref mut ring) = self.staging_ring {
            ring.begin_step();
        }

        let mut blk_res = Ok(());
        for l in 0..self.num_layers {
            if let Err(e) = self.run_block_inner(
                l,
                false,
                0,
                m,
                weights,
                Some(flat_engram_hashes),
                None,
                None,
                None,
                Some(cb),
            ) {
                blk_res = Err(e);
                break;
            }
        }
        self.active_focus_row_scales.clear();
        self.active_ablate_row_scales.clear();
        blk_res?;
        self.poll_staging_and_promo(self.num_layers, self.num_layers)?;

        let t_hd = Instant::now();
        if self.fused_ops {
            self.push_hc_pre_rms_f16(m, self.sc.hc_x, self.sc.pre_in, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        } else {
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x);
            pu64(&mut p, self.sc.pre_in);
            pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
            self.push_rms_f32(m, self.sc.sub_f32, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        }
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_loc_u = v_loc as usize;
        self.push_bf16(m, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);
        self.cmd.exec(&mut self.dev)?;
        self.dev.dma_copy(self.ar_out_va, self.sc.head_logits, m * v_loc_u * 4)?;
        let t_ar = Instant::now();
        self.hub.all_gather_f32(self.rank, m * v_loc_u);
        self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

        let n_slots = cb.slices.len();
        let mut rank0_outcomes: Vec<Vec<TreeEdgeOutcome>> = vec![Vec::new(); n_slots];
        if self.rank == 0 {
            let flat = self.read_ar_in_f32(self.tp * m * v_loc_u);
            let mut row_logits = vec![0.0f32; VOCAB_SIZE];
            let mut bcast = vec![0u32; n_slots * 2];
            for (b, sl) in cb.slices.iter().enumerate() {
                let (is_pf, drafts, draft_dists) = slot_drafts[b];
                let samp = slot_samplings[b];
                let mut ext_hist = compact_penalty_history(slot_histories[b], samp, sl.m_rows);
                if is_pf {
                    let mi = sl.row_off + sl.m_rows - 1;
                    for r in 0..self.tp {
                        let s_off = (r * m + mi) * v_loc_u;
                        row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                            .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                    }
                    let tok = sample_from_logits(&mut row_logits, samp, &ext_hist, slot_rngs[b]);
                    bcast[b * 2] = 0;
                    bcast[b * 2 + 1] = tok;
                    continue;
                }
                let mut acc = 0usize;
                let mut next_tok = 0u32;
                let mut rejected = false;
                let is_coupled_slot = !draft_dists.is_empty() && !samp.is_greedy();
                for (k, &dt) in drafts.iter().enumerate() {
                    let mi = sl.row_off + k;
                    for r in 0..self.tp {
                        let s_off = (r * m + mi) * v_loc_u;
                        row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                            .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                    }
                    if is_coupled_slot && k < draft_dists.len() {
                        let p_dist = build_target_distribution(&mut row_logits, samp, &ext_hist);
                        let (hit, rej_tok) = coupled_verify_step(dt, &draft_dists[k], &p_dist, slot_rngs[b]);
                        rank0_outcomes[b].push(TreeEdgeOutcome {
                            is_suffix: false,
                            from_prediction: false,
                            q_prob: draft_dists[k].prob_of(dt),
                            suffix_conf: 0.0,
                            accepted: hit,
                        });
                        if hit {
                            acc += 1;
                            if samp.has_penalties() {
                                ext_hist.push(dt);
                            }
                        } else {
                            next_tok = rej_tok;
                            rejected = true;
                            break;
                        }
                    } else {
                        let sampled = sample_from_logits(&mut row_logits, samp, &ext_hist, slot_rngs[b]);
                        let hit = sampled == dt;
                        rank0_outcomes[b].push(TreeEdgeOutcome {
                            is_suffix: true,
                            from_prediction: false,
                            q_prob: 1.0,
                            suffix_conf: 0.75,
                            accepted: hit,
                        });
                        if hit {
                            acc += 1;
                            if samp.has_penalties() {
                                ext_hist.push(dt);
                            }
                        } else {
                            next_tok = sampled;
                            rejected = true;
                            break;
                        }
                    }
                }
                if !rejected {
                    let mi = sl.row_off + drafts.len();
                    for r in 0..self.tp {
                        let s_off = (r * m + mi) * v_loc_u;
                        row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                            .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                    }
                    next_tok = sample_from_logits(&mut row_logits, samp, &ext_hist, slot_rngs[b]);
                }
                bcast[b * 2] = acc as u32;
                bcast[b * 2 + 1] = next_tok;
            }
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..n_slots * 8]
                .copy_from_slice(u32_bytes(&bcast));
        }
        self.hub.broadcast_from_rank0(self.rank, n_slots * 8);
        let pairs: Vec<(usize, u32)> = unsafe {
            let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
            (0..n_slots).map(|b| (*p.add(b * 2) as usize, *p.add(b * 2 + 1))).collect()
        };
        self.t_head_us += t_hd.elapsed().as_secs_f64() * 1e6;
        Ok(pairs
            .into_iter()
            .zip(rank0_outcomes)
            .map(|((a, t), o)| (a, t, o))
            .collect())
    }

    /// PR #43 Pillar 3: Seed `DSpark` (`mtp.0..2`) window KV rings for ragged committed slices of ALL
    /// active `ContBatch` slots from `self.sc.main_hid_f32` in ONE shared `main_proj` pass (0 extra VRAM!).
    /// Each slice tuple is `(row_off, count, start_pos, live_ring_idx)`.
    pub(in crate::ds4_engine) fn dspark_seed_cont_batch_slices(
        &mut self,
        slices: &[(usize, usize, usize, usize)],
    ) -> Result<(), String> {
        let total_rows: usize = slices.iter().map(|&(_, c, _, _)| c).sum();
        if total_rows == 0 {
            return Ok(());
        }
        let Some(ref ds) = self.dspark else { return Ok(()); };
        let (mp_w, mp_s, mnorm) = (ds.main_proj_w, ds.main_proj_s, ds.main_norm);
        let mtp_wkv: [(u64, u64, u64); NUM_MTP_LAYERS] = [
            (ds.layers[0].wkv_w, ds.layers[0].wkv_s, ds.layers[0].kv_norm),
            (ds.layers[1].wkv_w, ds.layers[1].wkv_s, ds.layers[1].kv_norm),
            (ds.layers[2].wkv_w, ds.layers[2].wkv_s, ds.layers[2].kv_norm),
        ];

        // Compact committed `main_hid_f32` rows `[row_off .. row_off + count]` into contiguous `sc.main_hid_f16`!
        let mut flat_pos: Vec<usize> = Vec::with_capacity(total_rows);
        let mut dst_row = 0usize;
        for &(row_off, count, start_pos, _live_ring) in slices {
            if count == 0 {
                continue;
            }
            let src_va = self.sc.main_hid_f32 + (row_off * 3 * HIDDEN_DIM * 4) as u64;
            let dst_va = self.sc.main_hid_f16 + (dst_row * 3 * HIDDEN_DIM * 2) as u64;
            self.push_f32_scaled_to_f16(src_va, dst_va, (count * 3 * HIDDEN_DIM) as u32, 1.0 / 256.0, dst_row == 0);
            for i in 0..count {
                flat_pos.push(start_pos + i);
            }
            dst_row += count;
        }
        if slices.len() == 1 {
            self.prepare_rope_positions(slices[0].2, slices[0].1)?;
        } else {
            self.prepare_rope_positions_cont_batch(&flat_pos)?;
        }
        let cs_win = if self.dyn_rope_active { self.sc.rope_dyn_win } else { self.sc.cos_sin_win };

        // ONE shared `main_proj -> main_norm -> 3× mtp wkv/kv_norm/RoPE` across all `total_rows`!
        self.push_fp8(total_rows, self.sc.main_hid_f16, mp_w, mp_s, self.sc.main_x_f32, HIDDEN_DIM as u32, (3 * HIDDEN_DIM) as u32, 256.0, 0.0, true);
        self.push_rms_f32(total_rows, self.sc.main_x_f32, mnorm, self.sc.main_x_f16, HIDDEN_DIM as u32, true);
        for s in 0..NUM_MTP_LAYERS {
            let (wkv_w, wkv_s, kvnorm) = mtp_wkv[s];
            self.push_fp8(total_rows, self.sc.main_x_f16, wkv_w, wkv_s, self.sc.kv_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
            self.push_rms_f32(total_rows, self.sc.kv_f32, kvnorm, self.sc.kv_f16, HEAD_DIM as u32, true);
            self.push_rope(total_rows, self.sc.kv_f16, cs_win, self.sc.pos_ids, 1, HEAD_DIM as u32, 0, true);
            let mut off = 0usize;
            for &(_, count, start_pos, live_ring_idx) in slices {
                if count == 0 {
                    continue;
                }
                let src_kv = self.sc.kv_f16 + (off * HEAD_DIM * 2) as u64;
                let win_va = self.kv.window_kv_va_slot(live_ring_idx, NUM_BACKBONE_LAYERS + s);
                let ring_mask = (self.kv.window_ring_cap_slot(live_ring_idx) - 1) as u32;
                self.push_kv_scatter_ring_masked(count, src_kv, win_va, start_pos, ring_mask, off == 0);
                off += count;
            }
        }
        self.cmd.exec(&mut self.dev)?;
        Ok(())
    }

    /// PR #43 Pillar 3: Shared Batched `DSpark` Drafter for `ContBatch` (`B >= 2`):
    /// Executes ONE `M_draft = B * DSPARK_BLOCK <= 20` pass through `mtp.0..2` + `final_norm` + `head_w`
    /// (100% VRAM-resident Q2 weights read ONCE for all concurrent sessions!), then runs the Markov head
    /// per slot to produce exact coupled `(draft_tokens, draft_dists, marginal_probs)` for **TETRIS**!
    ///
    /// Each entry in `specs` is `(slot_id, live_ring_idx, cur_tok, pos, sampling, history)`.
    #[allow(clippy::type_complexity)]
    pub(in crate::ds4_engine) fn draft_dspark_cont_batch_on_rank(
        &mut self,
        specs: &[(usize, usize, u32, usize, &SamplingParams, &[u32])],
        slot_rngs: &mut [&mut Rng64],
        weights: &SafeTensorsSet,
    ) -> Result<Vec<(Vec<u32>, Vec<SparseDist>, Vec<f32>)>, String> {
        let b_cnt = specs.len();
        if b_cnt == 0 || self.dspark.is_none() || b_cnt * DSPARK_BLOCK > EXACT_MOE_MAX_M {
            return Ok(vec![(Vec::new(), Vec::new(), Vec::new()); b_cnt]);
        }
        let (fnorm, mhead_w) = {
            let ds = self.dspark.as_ref().unwrap();
            (ds.final_norm, ds.markov_head_w)
        };
        let m_draft = b_cnt * DSPARK_BLOCK;
        let row_b = HIDDEN_DIM * 2;
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_loc_u = v_loc as usize;
        let v_base = (self.rank * v_loc_u) as u32;

        // 1. Pack `[cur_tok_b, NOISE, NOISE, NOISE, NOISE]` for each slot `b` into ONE shared `m_draft` batch!
        let mut emb_bf16 = vec![0u8; m_draft * row_b];
        let mut noise_row = vec![0u8; row_b];
        self.copy_embed_rows_bf16(weights, &[DSPARK_NOISE_TOKEN_ID], &mut noise_row)?;
        let mut slices = Vec::with_capacity(b_cnt);
        let mut row_positions = Vec::with_capacity(m_draft);
        for (b, &(slot_id, live_ring_idx, cur_tok, pos, _, _)) in specs.iter().enumerate() {
            let off = b * DSPARK_BLOCK;
            self.copy_embed_rows_bf16(weights, &[cur_tok], &mut emb_bf16[off * row_b..(off + 1) * row_b])?;
            for k in 1..DSPARK_BLOCK {
                emb_bf16[(off + k) * row_b..(off + k + 1) * row_b].copy_from_slice(&noise_row);
            }
            for k in 0..DSPARK_BLOCK {
                row_positions.push(pos + 1 + k);
            }
            slices.push(ContBatchSlotSlice {
                slot_id,
                live_ring_idx,
                kv_base_pos: 0,
                start_pos: pos,
                row_off: off,
                m_rows: DSPARK_BLOCK,
                ablate_scale: None,
                focus_scale: None,
            });
        }
        let cb_draft = ContBatchAttnSpec {
            slices,
            total_m: m_draft,
            row_positions,
        };
        let mut pre_init = vec![0.0f32; m_draft * HC_MULT];
        for mi in 0..m_draft {
            pre_init[mi * HC_MULT] = 1.0;
        }
        self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
        self.push_bf16_broadcast_hc4(self.sys_ctrl_va(CTRL_EMBED_OFF), self.sc.hc_x, (HIDDEN_DIM / 4) as u32, m_draft as u16, true);
        self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
        self.prepare_rope_positions_cont_batch(&cb_draft.row_positions)?;

        // 2. ONE shared 3-layer MTP pass (`mtp.0..2`, 100% VRAM-resident!) + Final Norm + LM Head!
        for s in 0..NUM_MTP_LAYERS {
            self.run_block_inner(s, true, 0, m_draft, weights, None, None, None, None, Some(&cb_draft))?;
        }
        if self.fused_ops {
            self.push_hc_pre_rms_f16(m_draft, self.sc.hc_x, self.sc.pre_in, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        } else {
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x);
            pu64(&mut p, self.sc.pre_in);
            pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m_draft as u16, 1), p, true);
            self.push_rms_f32(m_draft, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        }
        self.push_bf16(m_draft, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);
        self.cmd.exec(&mut self.dev)?;

        // 3. Per-slot 5-step Markov-head chain using zero-DMA shard Top-64 (exact coupled `SparseDist` when T>0!)
        let mut results = Vec::with_capacity(b_cnt);
        let mut row_logits = if self.rank == 0 { vec![0.0f32; VOCAB_SIZE] } else { Vec::new() };
        for (b, &(_, _, cur_tok, _, sampling, history)) in specs.iter().enumerate() {
            let is_greedy = sampling.is_greedy();
            let eff_temp = if is_greedy { 1.0f32 } else { sampling.temperature.max(1e-4) };
            let use_gpu_samp = self.gpu_sample && !sampling.has_penalties();
            let draft_hist = if self.rank == 0 && !use_gpu_samp {
                compact_penalty_history(history, sampling, DSPARK_BLOCK)
            } else {
                Vec::new()
            };
            let mut d_toks = Vec::with_capacity(DSPARK_BLOCK);
            let mut d_dists = Vec::with_capacity(DSPARK_BLOCK);
            let mut d_probs = Vec::with_capacity(DSPARK_BLOCK);
            let mut prev_tok = cur_tok;

            for k in 0..DSPARK_BLOCK {
                let row_idx = b * DSPARK_BLOCK + k;
                let logit_row_va = self.sc.head_logits + (row_idx * v_loc_u * 4) as u64;
                let mut emb_f16 = [0u16; DSPARK_MARKOV_RANK];
                self.copy_markov_emb_row_f16(weights, prev_tok, &mut emb_f16)?;
                self.write_sys_ctrl(CTRL_MKV_OFF, u16_bytes(&emb_f16));
                self.push_copy_f32_vec4(
                    self.sys_ctrl_va(CTRL_MKV_OFF),
                    self.sc.markov_emb_f16,
                    (DSPARK_MARKOV_RANK * 2 / 16) as u32,
                    true,
                );
                self.push_bf16(1, self.sc.markov_emb_f16, mhead_w, logit_row_va, v_loc, DSPARK_MARKOV_RANK as u32, 1.0, 1.0, true);

                let (gid, tok_prob) = if is_greedy {
                    self.push_argmax(1, logit_row_va, self.ar_out_va, v_loc, v_loc, true);
                    self.cmd.exec(&mut self.dev)?;
                    let (best_v, best_i) = unsafe {
                        let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                        (f32::from_bits(*p), *p.add(1))
                    };
                    let (_, global_id) = self.hub.all_reduce_argmax(self.rank, best_v, v_base + best_i);
                    (global_id, 0.72f32)
                } else if use_gpu_samp {
                    self.push_vocab_shard_topk64_lse(1, logit_row_va, self.ar_out_va, 0, v_loc, v_base, v_loc, eff_temp, true);
                    self.cmd.exec(&mut self.dev)?;
                    self.hub.all_gather_f32(self.rank, VOCAB_SHARD_RECORD_U32S);
                    let mut fb_need = 0u32;
                    if self.rank == 0 {
                        let words = unsafe {
                            std::slice::from_raw_parts(
                                self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                                self.tp * VOCAB_SHARD_RECORD_U32S,
                            )
                        };
                        let shards: Vec<ShardTopK64Summary> = (0..self.tp)
                            .map(|r| parse_shard_topk64_record(&words[r * VOCAB_SHARD_RECORD_U32S..(r + 1) * VOCAB_SHARD_RECORD_U32S]))
                            .collect();
                        if let Some(q) = build_draft_dist_from_shards(&shards, 1.0, sampling) {
                            let g = sample_from_sparse_dist(&q, slot_rngs[b]);
                            let tp_p = q.prob_of(g).max(q.top1_prob * 0.5);
                            d_dists.push(q);
                            let msg = [0u32, g, tp_p.to_bits()];
                            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..12].copy_from_slice(u32_bytes(&msg));
                        } else {
                            fb_need = 1;
                            let msg = [1u32, 0u32, 0u32];
                            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..12].copy_from_slice(u32_bytes(&msg));
                        }
                    }
                    self.hub.broadcast_from_rank0(self.rank, 12);
                    let (fb_flag, mut g_id, mut t_p) = unsafe {
                        let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                        (*p, *p.add(1), f32::from_bits(*p.add(2)))
                    };
                    if fb_flag != 0 || fb_need != 0 {
                        self.dev.dma_copy(self.ar_out_va, logit_row_va, v_loc_u * 4)?;
                        self.hub.all_gather_f32(self.rank, v_loc_u);
                        if self.rank == 0 {
                            let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                            row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                            let q = build_draft_distribution(&mut row_logits, 1.0, sampling, &draft_hist);
                            let g = sample_from_sparse_dist(&q, slot_rngs[b]);
                            let tp_p = q.prob_of(g).max(q.top1_prob * 0.5);
                            d_dists.push(q);
                            let pair = [g, tp_p.to_bits()];
                            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8].copy_from_slice(u32_bytes(&pair));
                        }
                        self.hub.broadcast_from_rank0(self.rank, 8);
                        unsafe {
                            let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                            g_id = *p;
                            t_p = f32::from_bits(*p.add(1));
                        }
                    }
                    (g_id, t_p)
                } else {
                    self.cmd.exec(&mut self.dev)?;
                    self.dev.dma_copy(self.ar_out_va, logit_row_va, v_loc_u * 4)?;
                    self.hub.all_gather_f32(self.rank, v_loc_u);
                    if self.rank == 0 {
                        let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                        row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                        let q = build_draft_distribution(&mut row_logits, 1.0, sampling, &draft_hist);
                        let g = sample_from_sparse_dist(&q, slot_rngs[b]);
                        let tp_p = q.prob_of(g).max(q.top1_prob * 0.5);
                        d_dists.push(q);
                        let pair = [g, tp_p.to_bits()];
                        self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8].copy_from_slice(u32_bytes(&pair));
                    }
                    self.hub.broadcast_from_rank0(self.rank, 8);
                    unsafe {
                        let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                        (*p, f32::from_bits(*p.add(1)))
                    }
                };
                d_toks.push(gid);
                d_probs.push(tok_prob.clamp(0.05, 0.98));
                prev_tok = gid;
                if gid == EOS_TOKEN_ID || gid == EOT_TOKEN_ID {
                    break;
                }
            }
            results.push((d_toks, d_dists, d_probs));
        }
        Ok(results)
    }

    /// Batched `DSpark` (`mtp.0..2`) window KV seeding for `count ∈ 1..=128` consecutive tokens at `start_pos`:
    /// runs `main_proj` (`78.6 MB`) ONCE + all 3 MTP `wkv/kv_norm/RoPE` concurrently!
    /// When `flush == false` (decode fast path), uses disjoint `CTRL_COMP_POS_OFF -> sc.comp_pos_id` and leaves
    /// all kernels queued in `self.cmd` so `Seed + Rollback + next Draft(mtp.0)` execute in ONE GPU doorbell!
    pub(in crate::ds4_engine) fn dspark_seed_batch(&mut self, count: usize, start_pos: usize) -> Result<(), String> {
        self.dspark_seed_batch_queued(count, start_pos, true)
    }

    pub(in crate::ds4_engine) fn dspark_seed_batch_queued(&mut self, count: usize, start_pos: usize, flush: bool) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let Some(ref ds) = self.dspark else { return Ok(()); };
        let (mp_w, mp_s, mnorm) = (ds.main_proj_w, ds.main_proj_s, ds.main_norm);
        let mtp_wkv: [(u64, u64, u64); NUM_MTP_LAYERS] = [
            (ds.layers[0].wkv_w, ds.layers[0].wkv_s, ds.layers[0].kv_norm),
            (ds.layers[1].wkv_w, ds.layers[1].wkv_s, ds.layers[1].kv_norm),
            (ds.layers[2].wkv_w, ds.layers[2].wkv_s, ds.layers[2].kv_norm),
        ];

        let fast_queued = !flush && count <= 32 && !self.dyn_rope_active && start_pos + count <= self.sc.rope_cap;
        let (pos_va, cs_win) = if fast_queued {
            let pos_vec: Vec<u32> = (0..count).map(|i| (start_pos + i) as u32).collect();
            self.push_ctrl_upload(CTRL_COMP_POS_OFF, self.sc.comp_pos_id, u32_bytes(&pos_vec), 16 * 1024, false)?;
            (self.sc.comp_pos_id, self.sc.cos_sin_win)
        } else {
            self.prepare_rope_positions(start_pos, count)?;
            let cs = if self.dyn_rope_active { self.sc.rope_dyn_win } else { self.sc.cos_sin_win };
            (self.sc.pos_ids, cs)
        };

        // Exact `2^-8` prescale avoids FP16 `>65504` overflow on BOS/sink residual outliers (`>200k`)!
        self.push_f32_scaled_to_f16(self.sc.main_hid_f32, self.sc.main_hid_f16, (count * 3 * HIDDEN_DIM) as u32, 1.0 / 256.0, true);
        self.push_fp8(count, self.sc.main_hid_f16, mp_w, mp_s, self.sc.main_x_f32, HIDDEN_DIM as u32, (3 * HIDDEN_DIM) as u32, 256.0, 0.0, true);
        self.push_rms_f32(count, self.sc.main_x_f32, mnorm, self.sc.main_x_f16, HIDDEN_DIM as u32, true);

        if count <= 32 {
            // Run all 3 MTP layers' independent `wkv -> kv_norm -> RoPE -> scatter` waves CONCURRENTLY!
            let kv_f32_stride = (count * HEAD_DIM * 4) as u64;
            let kv_f16_stride = (count * HEAD_DIM * 2) as u64;
            let sk_k = if (4..=32).contains(&count) {
                Self::choose_hmma16_split_k_fp8(count, HEAD_DIM as u32, HIDDEN_DIM as u32)
            } else {
                1
            };
            if sk_k > 1 {
                let mut parts = [0u64; NUM_MTP_LAYERS];
                for s in 0..NUM_MTP_LAYERS {
                    let (wkv_w, wkv_s, _) = mtp_wkv[s];
                    parts[s] = self.push_fp8_sk_phase1(count, self.sc.main_x_f16, wkv_w, wkv_s, HEAD_DIM as u32, HIDDEN_DIM as u32, sk_k, s == 0);
                }
                if self.fused_ops {
                    for s in 0..NUM_MTP_LAYERS {
                        let dst_f16 = self.sc.o_f16 + (s as u64) * kv_f16_stride;
                        self.push_splitk_reduce_rms_f16(parts[s], mtp_wkv[s].2, dst_f16, count, HEAD_DIM as u32, sk_k, 0.25, s == 0);
                    }
                    for s in 0..NUM_MTP_LAYERS {
                        let dst_f16 = self.sc.o_f16 + (s as u64) * kv_f16_stride;
                        self.push_rope(count, dst_f16, cs_win, pos_va, 1, HEAD_DIM as u32, 0, s == 0);
                    }
                    for s in 0..NUM_MTP_LAYERS {
                        let dst_f16 = self.sc.o_f16 + (s as u64) * kv_f16_stride;
                        self.push_kv_scatter_ring(count, dst_f16, self.kv.window_kv_va(NUM_BACKBONE_LAYERS + s), start_pos, s == 0);
                    }
                    if !fast_queued {
                        self.cmd.exec(&mut self.dev)?;
                    }
                    return Ok(());
                }
                for s in 0..NUM_MTP_LAYERS {
                    let dst_f32 = self.sc.q_f32 + (s as u64) * kv_f32_stride;
                    self.push_splitk_reduce_mode(SplitKOut::F32, parts[s], count, dst_f32, HEAD_DIM as u32, (HEAD_DIM * 4) as u32, sk_k, 0.25, 0.0, s == 0);
                }
            } else {
                for s in 0..NUM_MTP_LAYERS {
                    let (wkv_w, wkv_s, _) = mtp_wkv[s];
                    let dst_f32 = self.sc.q_f32 + (s as u64) * kv_f32_stride;
                    self.push_fp8(count, self.sc.main_x_f16, wkv_w, wkv_s, dst_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, s == 0);
                }
            }
            if count == 1 {
                for s in 0..NUM_MTP_LAYERS {
                    let src_f32 = self.sc.q_f32 + (s as u64) * kv_f32_stride;
                    let dst = self.kv.window_slot_va(NUM_BACKBONE_LAYERS + s, start_pos);
                    self.push_rms_f32(1, src_f32, mtp_wkv[s].2, dst, HEAD_DIM as u32, s == 0);
                }
                for s in 0..NUM_MTP_LAYERS {
                    let dst = self.kv.window_slot_va(NUM_BACKBONE_LAYERS + s, start_pos);
                    self.push_rope(1, dst, cs_win, pos_va, 1, HEAD_DIM as u32, 0, s == 0);
                }
            } else {
                for s in 0..NUM_MTP_LAYERS {
                    let src_f32 = self.sc.q_f32 + (s as u64) * kv_f32_stride;
                    let dst_f16 = self.sc.o_f16 + (s as u64) * kv_f16_stride;
                    self.push_rms_f32(count, src_f32, mtp_wkv[s].2, dst_f16, HEAD_DIM as u32, s == 0);
                }
                for s in 0..NUM_MTP_LAYERS {
                    let dst_f16 = self.sc.o_f16 + (s as u64) * kv_f16_stride;
                    self.push_rope(count, dst_f16, cs_win, pos_va, 1, HEAD_DIM as u32, 0, s == 0);
                }
                for s in 0..NUM_MTP_LAYERS {
                    let dst_f16 = self.sc.o_f16 + (s as u64) * kv_f16_stride;
                    self.push_kv_scatter_ring(count, dst_f16, self.kv.window_kv_va(NUM_BACKBONE_LAYERS + s), start_pos, s == 0);
                }
            }
            if !fast_queued {
                self.cmd.exec(&mut self.dev)?;
            }
        } else {
            // Prefill tail (`count > 32`): sequential single-doorbell GPU scatter!
            for s in 0..NUM_MTP_LAYERS {
                let (wkv_w, wkv_s, kvnorm) = mtp_wkv[s];
                self.push_fp8(count, self.sc.main_x_f16, wkv_w, wkv_s, self.sc.kv_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                self.push_rms_f32(count, self.sc.kv_f32, kvnorm, self.sc.kv_f16, HEAD_DIM as u32, true);
                self.push_rope(count, self.sc.kv_f16, cs_win, pos_va, 1, HEAD_DIM as u32, 0, true);
                self.push_kv_scatter_ring(count, self.sc.kv_f16, self.kv.window_kv_va(NUM_BACKBONE_LAYERS + s), start_pos, true);
            }
            self.cmd.exec(&mut self.dev)?;
        }
        Ok(())
    }

    /// Run Adaptive Multi-Round Chained `DSpark` (`mtp.0..2`, `1..=3` rounds = `5..=15` drafts -> `M <= 16` verify!):
    /// Returns `(drafts, rounds_used, r1_probs, r1_sec_ids)` where `r1_probs` & `r1_sec_ids` give exact
    /// zero-DMA Top-2 runner-up tokens from Round 1 for lossless Speculative Tree branching!
    pub(in crate::ds4_engine) fn dspark_draft(
        &mut self,
        cur_tok: u32,
        pos: usize,
        max_drafts: usize,
        dspark_conf: f32,
        r1_cut_prob_override: f32,
        chain_ok: bool,
        weights: &SafeTensorsSet,
    ) -> Result<(Vec<u32>, u8, [f32; DSPARK_BLOCK], [u32; DSPARK_BLOCK]), String> {
        let max_d = max_drafts.clamp(1, DSPARK_BLOCK * 3);
        let eff_rounds = if chain_ok && max_d > DSPARK_BLOCK {
            self.dspark_max_rounds.min((max_d + DSPARK_BLOCK - 1) / DSPARK_BLOCK)
        } else {
            1
        };
        let (fnorm, mhead_w) = {
            let ds = self.dspark.as_ref().unwrap();
            (ds.final_norm, ds.markov_head_w)
        };
        let row_b = HIDDEN_DIM * 2;
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_base = (self.rank * v_loc as usize) as u32;

        let mut drafts = Vec::with_capacity(max_d);
        let mut rounds_used: u8 = 0;
        let mut r1_probs = [1.0f32; DSPARK_BLOCK];
        let mut r1_sec_ids = [0u32; DSPARK_BLOCK];

        for round in 0..eff_rounds {
            let prefix_len = drafts.len();
            let m_round = prefix_len + DSPARK_BLOCK;
            let want_this = {
                let base = (max_d - prefix_len).min(DSPARK_BLOCK);
                if round == 0 { base.min(self.dspark_r1_max_drafts) } else { base }
            };
            rounds_used = (round + 1) as u8;

            // 1. Zero-sync BF16 embed (from RAM-pinned `embed_bf16`, 0 disk faults!):
            let mut round_ids = Vec::with_capacity(prefix_len + 2);
            for i in 0..prefix_len {
                round_ids.push(if i == 0 { cur_tok } else { drafts[i - 1] });
            }
            let anchor_tok = if prefix_len == 0 { cur_tok } else { drafts[prefix_len - 1] };
            round_ids.push(anchor_tok);
            round_ids.push(DSPARK_NOISE_TOKEN_ID);
            let mut emb_bf16 = vec![0u8; m_round * row_b];
            self.copy_embed_rows_bf16(weights, &round_ids, &mut emb_bf16[..round_ids.len() * row_b])?;
            let n0 = (prefix_len + 1) * row_b;
            for mi in (prefix_len + 2)..m_round {
                emb_bf16.copy_within(n0..n0 + row_b, mi * row_b);
            }
            let mut pre_init = vec![0.0f32; m_round * HC_MULT];
            for mi in 0..m_round {
                pre_init[mi * HC_MULT] = 1.0;
            }
            self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
            self.push_bf16_broadcast_hc4(self.sys_ctrl_va(CTRL_EMBED_OFF), self.sc.hc_x, (HIDDEN_DIM / 4) as u32, m_round as u16, true);
            self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
            self.prepare_rope_positions(pos + 1, m_round)?;

            // 2. Run 3 MTP layers (`mtp.0..2`, 100% VRAM-resident experts, causal prefix + bidirectional block!)
            let t_dm = Instant::now();
            self.dspark_prefix = prefix_len;
            for s in 0..NUM_MTP_LAYERS {
                self.run_block(s, true, pos, m_round, weights, None, None, None, None)?;
            }
            self.dspark_prefix = 0;
            if self.dprof.enabled {
                self.dprof.draft_mtp_us += t_dm.elapsed().as_secs_f64() * 1e6;
            }

            // 3. `mtp.2` head ONLY on the 5 new block rows `prefix_len .. m_round` (`bf16_hmma16` = ~522 µs!)
            let t_dh = Instant::now();
            let hc_x_blk = self.sc.hc_x + (prefix_len * HC_MULT * HIDDEN_DIM * 4) as u64;
            let pre_blk = self.sc.pre_in + (prefix_len * HC_MULT * 4) as u64;
            if self.fused_ops {
                self.push_hc_pre_rms_f16(DSPARK_BLOCK, hc_x_blk, pre_blk, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
            } else {
                let k_hp = self.kb.hc_pre.clone();
                let mut p = Vec::with_capacity(28);
                pu64(&mut p, hc_x_blk);
                pu64(&mut p, pre_blk);
                pu64(&mut p, self.sc.sub_f32);
                pu32(&mut p, HIDDEN_DIM as u32);
                self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, DSPARK_BLOCK as u16, 1), p, true);
                self.push_rms_f32(DSPARK_BLOCK, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
            }
            self.push_bf16(DSPARK_BLOCK, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);
            self.cmd.exec(&mut self.dev)?;
            if self.dprof.enabled {
                self.dprof.draft_head_us += t_dh.elapsed().as_secs_f64() * 1e6;
            }

            // 4. Sequential `markov_head` refinement:
            //    - Default (`fused_markov && dspark_conf == 0.0`): ONE 160-CTA fused `markov_gemv_top2` kernel
            //      per token (0 copy_f32_vec4, 0 8080-CTA gemv, 0 1-CTA argmax, 0 logit writeback, bit-exact!)
            //    - Fallback (`!fused_markov || dspark_conf > 0.0`): legacy 3-kernel path.
            let t_dmk = Instant::now();
            let mut prev_tok = anchor_tok;
            let mut added = 0usize;
            let mut block_prob = 1.0f32;
            let mut hit_stop = false;
            let use_fused_mkv = self.fused_markov && dspark_conf <= 0.0;
            for i in 0..want_this {
                let mut emb_f16 = [0u16; DSPARK_MARKOV_RANK];
                self.copy_markov_emb_row_f16(weights, prev_tok, &mut emb_f16)?;
                self.write_sys_ctrl(CTRL_MKV_OFF, u16_bytes(&emb_f16));
                let logit_row_va = self.sc.head_logits + (i * v_loc as usize * 4) as u64;
                let (best_v, best_i, sec_v, sec_i) = if use_fused_mkv {
                    let g_cta = self.push_markov_gemv_top2(
                        self.sys_ctrl_va(CTRL_MKV_OFF),
                        mhead_w,
                        logit_row_va,
                        self.ar_out_va,
                        v_loc,
                        true,
                    );
                    self.cmd.exec(&mut self.dev)?;
                    self.reduce_top2_from_ar_out(g_cta)
                } else {
                    self.push_copy_f32_vec4(
                        self.sys_ctrl_va(CTRL_MKV_OFF),
                        self.sc.markov_emb_f16,
                        (DSPARK_MARKOV_RANK * 2 / 16) as u32,
                        true,
                    );
                    self.push_bf16(1, self.sc.markov_emb_f16, mhead_w, logit_row_va, v_loc, DSPARK_MARKOV_RANK as u32, 1.0, 1.0, true);
                    self.push_argmax(1, logit_row_va, self.ar_out_va, v_loc, v_loc, true);
                    self.cmd.exec(&mut self.dev)?;
                    unsafe {
                        let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                        (f32::from_bits(*p), *p.add(1), f32::from_bits(*p.add(2)), *p.add(3))
                    }
                };
                let (global_best_v, gid, global_sec_v, global_sec_id) =
                    self.hub.all_reduce_argmax2(self.rank, best_v, v_base + best_i, sec_v, v_base + sec_i);
                let margin = (global_best_v - global_sec_v).max(0.0);
                let tok_prob = 1.0 / (1.0 + (-margin).exp());
                if dspark_conf > 0.0 {
                    let v_loc_u = v_loc as usize;
                    self.dev.dma_copy(self.ar_out_va, logit_row_va, v_loc_u * 4)?;
                    let loc_logits = self.read_ar_out_f32(v_loc_u);
                    let mut sum_exp = 0.0f32;
                    for &x in loc_logits {
                        let d = x - global_best_v;
                        if d > -20.0 {
                            sum_exp += d.exp();
                        }
                    }
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4].copy_from_slice(&sum_exp.to_le_bytes());
                    self.ar_sum(1);
                    let global_denom = self.read_ar_in_f32(1)[0].max(1.0);
                    let conf = 1.0 / global_denom;
                    if conf < dspark_conf {
                        break;
                    }
                }
                if round == 0 {
                    r1_probs[i] = tok_prob;
                    r1_sec_ids[i] = global_sec_id;
                }
                drafts.push(gid);
                prev_tok = gid;
                added += 1;
                block_prob *= tok_prob;
                if gid == EOS_TOKEN_ID || gid == EOT_TOKEN_ID {
                    hit_stop = true;
                    break;
                }
                // Adaptive lossless Round-1 confidence cutoff (`VOLTA_DSPARK_R1_CUT_PROB` or PR #29 low-accept `ema_acc < 2.8`):
                // stops wasting markov_head + 40-layer MoE cold misses / 250K indexer rows on uncertain tail drafts!
                let eff_r1_cut = self.dspark_r1_cut_prob.max(r1_cut_prob_override);
                let min_d = if r1_cut_prob_override > 0.0 { 1 } else { self.dspark_r1_min_drafts };
                if round == 0
                    && eff_r1_cut > 0.0
                    && added >= min_d
                    && block_prob < eff_r1_cut
                {
                    break;
                }
            }
            if self.dprof.enabled {
                self.dprof.draft_markov_us += t_dmk.elapsed().as_secs_f64() * 1e6;
            }

            // Lockstep calibrated joint-block probability gate for Round 2 / Round 3 (`0` extra syncs!):
            // Round 1 -> Round 2 requires `>= dspark_chain_prob` (0.74); Round 2 -> Round 3 requires `>= 0.72`!
            let p_thresh = if round == 0 {
                self.dspark_chain_prob
            } else {
                (self.dspark_chain_prob - 0.02).max(0.68)
            };
            let can_chain = (round + 1 < eff_rounds)
                && !hit_stop
                && added == DSPARK_BLOCK
                && drafts.len() < max_d
                && block_prob >= p_thresh;
            if !can_chain {
                break;
            }
        }
        Ok((drafts, rounds_used, r1_probs, r1_sec_ids))
    }

    /// PR #30 Pillar 1 (`COUPLED_DRAFTS`): Exact stochastic `DSpark` drafting (`draft_temp = coupled_draft_temp * T`,
    /// default `0.7 * T`) returning `(drafts, draft_dists_on_rank0, rounds_used)` for exact lossless
    /// Leviathan-Chen coupled verification in [`Self::forward_backbone_coupled`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn dspark_draft_coupled(
        &mut self,
        cur_tok: u32,
        pos: usize,
        max_drafts: usize,
        coupled_draft_temp: f32,
        sampling: &SamplingParams,
        history: &[u32],
        draft_rng: &mut Rng64,
        r1_cut_prob_override: f32,
        chain_ok: bool,
        weights: &SafeTensorsSet,
    ) -> Result<(Vec<u32>, Vec<SparseDist>, u8), String> {
        let max_d = max_drafts.clamp(1, DSPARK_BLOCK * 3);
        let eff_rounds = if chain_ok && max_d > DSPARK_BLOCK {
            self.dspark_max_rounds.min((max_d + DSPARK_BLOCK - 1) / DSPARK_BLOCK)
        } else {
            1
        };
        let (fnorm, mhead_w) = {
            let ds = self.dspark.as_ref().unwrap();
            (ds.final_norm, ds.markov_head_w)
        };
        let row_b = HIDDEN_DIM * 2;
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_loc_u = v_loc as usize;

        let use_zero_entropy = self.turbo_flags.zero_entropy
            && !sampling.has_penalties()
            && sampling.temperature > 1e-6
            && sampling.top_p >= 0.9999
            && sampling.top_k == 0
            && sampling.min_p <= 0.0;
        let use_gpu_draft_sample = self.gpu_sample
            && !use_zero_entropy
            && !sampling.has_penalties()
            && sampling.temperature > 1e-6;
        let eff_draft_temp = (sampling.temperature * coupled_draft_temp.clamp(0.05, 2.0)).max(1e-4);
        let v_base = (self.rank * v_loc_u) as u32;

        let mut drafts = Vec::with_capacity(max_d);
        let mut draft_dists = Vec::with_capacity(if self.rank == 0 { max_d } else { 0 });
        let mut draft_hist = if self.rank == 0 {
            compact_penalty_history(history, sampling, max_d)
        } else {
            Vec::new()
        };
        let mut row_logits = if self.rank == 0 && !use_gpu_draft_sample {
            vec![0.0f32; VOCAB_SIZE]
        } else {
            Vec::new()
        };
        let mut rounds_used: u8 = 0;

        for round in 0..eff_rounds {
            let prefix_len = drafts.len();
            let m_round = prefix_len + DSPARK_BLOCK;
            let want_this = {
                let base = (max_d - prefix_len).min(DSPARK_BLOCK);
                if round == 0 { base.min(self.dspark_r1_max_drafts) } else { base }
            };
            rounds_used = (round + 1) as u8;

            let mut round_ids = Vec::with_capacity(prefix_len + 2);
            for i in 0..prefix_len {
                round_ids.push(if i == 0 { cur_tok } else { drafts[i - 1] });
            }
            let anchor_tok = if prefix_len == 0 { cur_tok } else { drafts[prefix_len - 1] };
            round_ids.push(anchor_tok);
            round_ids.push(DSPARK_NOISE_TOKEN_ID);
            let mut emb_bf16 = vec![0u8; m_round * row_b];
            self.copy_embed_rows_bf16(weights, &round_ids, &mut emb_bf16[..round_ids.len() * row_b])?;
            let n0 = (prefix_len + 1) * row_b;
            for mi in (prefix_len + 2)..m_round {
                emb_bf16.copy_within(n0..n0 + row_b, mi * row_b);
            }
            let mut pre_init = vec![0.0f32; m_round * HC_MULT];
            for mi in 0..m_round {
                pre_init[mi * HC_MULT] = 1.0;
            }
            self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
            self.push_bf16_broadcast_hc4(self.sys_ctrl_va(CTRL_EMBED_OFF), self.sc.hc_x, (HIDDEN_DIM / 4) as u32, m_round as u16, true);
            self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
            self.prepare_rope_positions(pos + 1, m_round)?;

            let t_dm = Instant::now();
            self.dspark_prefix = prefix_len;
            for s in 0..NUM_MTP_LAYERS {
                self.run_block(s, true, pos, m_round, weights, None, None, None, None)?;
            }
            self.dspark_prefix = 0;
            if self.dprof.enabled {
                self.dprof.draft_mtp_us += t_dm.elapsed().as_secs_f64() * 1e6;
            }

            let t_dh = Instant::now();
            let hc_x_blk = self.sc.hc_x + (prefix_len * HC_MULT * HIDDEN_DIM * 4) as u64;
            let pre_blk = self.sc.pre_in + (prefix_len * HC_MULT * 4) as u64;
            if self.fused_ops {
                self.push_hc_pre_rms_f16(DSPARK_BLOCK, hc_x_blk, pre_blk, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
            } else {
                let k_hp = self.kb.hc_pre.clone();
                let mut p = Vec::with_capacity(28);
                pu64(&mut p, hc_x_blk);
                pu64(&mut p, pre_blk);
                pu64(&mut p, self.sc.sub_f32);
                pu32(&mut p, HIDDEN_DIM as u32);
                self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, DSPARK_BLOCK as u16, 1), p, true);
                self.push_rms_f32(DSPARK_BLOCK, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
            }
            self.push_bf16(DSPARK_BLOCK, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);
            self.cmd.exec(&mut self.dev)?;
            if self.dprof.enabled {
                self.dprof.draft_head_us += t_dh.elapsed().as_secs_f64() * 1e6;
            }

            let t_dmk = Instant::now();
            let mut prev_tok = anchor_tok;
            let mut added = 0usize;
            let mut block_prob = 1.0f32;
            let mut hit_stop = false;
            for i in 0..want_this {
                let mut emb_f16 = [0u16; DSPARK_MARKOV_RANK];
                self.copy_markov_emb_row_f16(weights, prev_tok, &mut emb_f16)?;
                self.write_sys_ctrl(CTRL_MKV_OFF, u16_bytes(&emb_f16));
                let logit_row_va = self.sc.head_logits + (i * v_loc_u * 4) as u64;
                self.push_copy_f32_vec4(
                    self.sys_ctrl_va(CTRL_MKV_OFF),
                    self.sc.markov_emb_f16,
                    (DSPARK_MARKOV_RANK * 2 / 16) as u32,
                    true,
                );
                self.push_bf16(1, self.sc.markov_emb_f16, mhead_w, logit_row_va, v_loc, DSPARK_MARKOV_RANK as u32, 1.0, 1.0, true);
                if use_gpu_draft_sample {
                    // PR #32 Pillar 1: fused GPU shard `Top-64 + LogSumExp` (`528 B/shard` -> 245× less PCIe, 0 DMA!)
                    self.push_vocab_shard_topk64_lse(
                        1,
                        logit_row_va,
                        self.ar_out_va,
                        0,
                        v_loc,
                        v_base,
                        v_loc,
                        eff_draft_temp,
                        true,
                    );
                    self.cmd.exec(&mut self.dev)?;
                    let t_ar = Instant::now();
                    self.hub.all_gather_f32(self.rank, VOCAB_SHARD_RECORD_U32S);
                    self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

                    let mut fb_need = 0u32;
                    if self.rank == 0 {
                        let words = unsafe {
                            std::slice::from_raw_parts(
                                self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                                self.tp * VOCAB_SHARD_RECORD_U32S,
                            )
                        };
                        let shards: Vec<ShardTopK64Summary> = (0..self.tp)
                            .map(|r| {
                                parse_shard_topk64_record(
                                    &words[r * VOCAB_SHARD_RECORD_U32S..(r + 1) * VOCAB_SHARD_RECORD_U32S],
                                )
                            })
                            .collect();
                        if let Some(q) = build_draft_dist_from_shards(&shards, coupled_draft_temp, sampling) {
                            let gid = sample_from_sparse_dist(&q, draft_rng);
                            let tok_p = q.prob_of(gid).max(q.top1_prob * 0.5);
                            draft_dists.push(q);
                            let msg = [0u32, gid, tok_p.to_bits()];
                            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..12]
                                .copy_from_slice(u32_bytes(&msg));
                        } else {
                            fb_need = 1;
                            let msg = [1u32, 0u32, 0u32];
                            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..12]
                                .copy_from_slice(u32_bytes(&msg));
                        }
                    }
                    self.hub.broadcast_from_rank0(self.rank, 12);
                    let (fb_flag, mut gid, mut tok_prob) = unsafe {
                        let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                        (*p, *p.add(1), f32::from_bits(*p.add(2)))
                    };
                    if fb_flag != 0 || fb_need != 0 {
                        self.dev.dma_copy(self.ar_out_va, logit_row_va, v_loc_u * 4)?;
                        self.hub.all_gather_f32(self.rank, v_loc_u);
                        if self.rank == 0 {
                            if row_logits.len() < VOCAB_SIZE {
                                row_logits.resize(VOCAB_SIZE, 0.0);
                            }
                            let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                            row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                            let q = build_draft_distribution(&mut row_logits, coupled_draft_temp, sampling, &draft_hist);
                            let g = sample_from_sparse_dist(&q, draft_rng);
                            let tp_p = q.prob_of(g).max(q.top1_prob * 0.5);
                            draft_dists.push(q);
                            let pair = [g, tp_p.to_bits()];
                            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8]
                                .copy_from_slice(u32_bytes(&pair));
                        }
                        self.hub.broadcast_from_rank0(self.rank, 8);
                        unsafe {
                            let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                            gid = *p;
                            tok_prob = f32::from_bits(*p.add(1));
                        }
                    }
                    drafts.push(gid);
                    prev_tok = gid;
                    added += 1;
                    block_prob *= tok_prob.clamp(0.05, 1.0);
                    if gid == EOS_TOKEN_ID || gid == EOT_TOKEN_ID {
                        hit_stop = true;
                        break;
                    }
                    let eff_r1_cut = self.dspark_r1_cut_prob.max(r1_cut_prob_override);
                    let min_d = if r1_cut_prob_override > 0.0 { 1 } else { self.dspark_r1_min_drafts };
                    if round == 0 && eff_r1_cut > 0.0 && added >= min_d && block_prob < eff_r1_cut {
                        break;
                    }
                    continue;
                }
                self.cmd.exec(&mut self.dev)?;
                self.dev.dma_copy(self.ar_out_va, logit_row_va, v_loc_u * 4)?;
                let t_ar = Instant::now();
                self.hub.all_gather_f32(self.rank, v_loc_u);
                self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

                if self.rank == 0 {
                    let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                    row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                    let (gid, tok_p) = if use_zero_entropy {
                        let req_seed = sampling.seed.unwrap_or(0);
                        let tok_pos = pos + 1 + drafts.len();
                        let picked = if let Some(ref pv) = self.pruned_draft_vocab {
                            let pl = gather_pruned_logits(&row_logits, pv)?;
                            let d_idx = ds4_zero_entropy_draft_sample(&pl, sampling.temperature, req_seed, tok_pos)?;
                            pv.to_full(d_idx)?
                        } else {
                            ds4_zero_entropy_draft_sample(&row_logits, sampling.temperature, req_seed, tok_pos)?
                        };
                        draft_dists.push(SparseDist::point_mass(picked));
                        (picked, 1.0f32)
                    } else {
                        let q = build_draft_distribution(&mut row_logits, coupled_draft_temp, sampling, &draft_hist);
                        let picked = sample_from_sparse_dist(&q, draft_rng);
                        let p = q.prob_of(picked).max(q.top1_prob * 0.5);
                        if sampling.has_penalties() {
                            draft_hist.push(picked);
                        }
                        draft_dists.push(q);
                        (picked, p)
                    };
                    let pair = [gid, tok_p.to_bits()];
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8]
                        .copy_from_slice(u32_bytes(&pair));
                }
                self.hub.broadcast_from_rank0(self.rank, 8);
                let (gid, tok_prob) = unsafe {
                    let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                    (*p, f32::from_bits(*p.add(1)))
                };
                drafts.push(gid);
                prev_tok = gid;
                added += 1;
                block_prob *= tok_prob.clamp(0.05, 1.0);
                if gid == EOS_TOKEN_ID || gid == EOT_TOKEN_ID {
                    hit_stop = true;
                    break;
                }
                let eff_r1_cut = self.dspark_r1_cut_prob.max(r1_cut_prob_override);
                let min_d = if r1_cut_prob_override > 0.0 { 1 } else { self.dspark_r1_min_drafts };
                if round == 0 && eff_r1_cut > 0.0 && added >= min_d && block_prob < eff_r1_cut {
                    break;
                }
            }
            if self.dprof.enabled {
                self.dprof.draft_markov_us += t_dmk.elapsed().as_secs_f64() * 1e6;
            }
            let p_thresh = if round == 0 {
                self.dspark_chain_prob
            } else {
                (self.dspark_chain_prob - 0.02).max(0.68)
            };
            let can_chain = (round + 1 < eff_rounds)
                && !hit_stop
                && added == DSPARK_BLOCK
                && drafts.len() < max_d
                && block_prob >= p_thresh;
            if !can_chain {
                break;
            }
        }
        Ok((drafts, draft_dists, rounds_used))
    }

    /// Track 9 (`DFlash-2` / `Plasm` `B=8` single-read verify + batched BAR1 AllReduce helper):
    /// Executes one single-read `B=8` BF16 projection (`gemm_b8_bf16_sm70`) + optional batched BAR1
    /// AllReduce (`allreduce_b8_bar1_sm70`) when `p2p` mesh is ready, then verifies rollback positions
    /// deterministically via [`verify_ds4_draft_block_b8`].
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn verify_draft_block_b8_on_rank(
        &mut self,
        request_seed: u64,
        base_pos: usize,
        temperature: f32,
        draft_tokens: &[u32],
        target_logits: &[&[f32]],
        b8_proj_addrs: Option<(u64, u64, u64, u32, u32)>, // (w_va, x_va, y_va, n, k)
    ) -> Result<dyalith_spec::zero_entropy_spec::BlockVerifyOutcome, String> {
        if self.turbo_flags.b8_verify && draft_tokens.len() <= 8 {
            if let Some((w_va, x_va, y_va, n, k)) = b8_proj_addrs {
                self.push_gemm_b8_bf16(w_va, x_va, y_va, n, k, true);
                if let Some(ref mut p2p) = self.p2p {
                    if self.tp >= 2 && (n as usize) % 4 == 0 {
                        p2p.epoch = p2p.epoch.wrapping_add(1).max(1);
                        let ep = p2p.epoch;
                        let peer_vas = p2p.rx_vas[self.rank];
                        let out_va = p2p.out_va;
                        let sem_va = p2p.sig_vas[self.rank];
                        let status_va = self.ar_out_va;
                        let n_vec4 = n / 4;
                        self.push_allreduce_b8_bar1(
                            peer_vas,
                            out_va,
                            sem_va,
                            status_va,
                            ep,
                            n_vec4,
                            50_000_000,
                            true,
                        );
                    }
                }
                self.cmd.exec(&mut self.dev)?;
            }
        }
        verify_ds4_draft_block_b8(request_seed, base_pos, temperature, draft_tokens, target_logits)
    }

    /// Track 9 (`Basalt-Ada` scalar residual tree sibling verifier guarded by `self.margin_protection`).
    pub(in crate::ds4_engine) fn verify_tree_siblings_protected(
        &self,
        siblings: &[(u32, f64)],
        target_probs: &[f64],
        margin_eps: f64,
        uniforms: &[f64],
    ) -> Result<(Option<u32>, dyalith_spec::zero_entropy_spec::ScalarResidualState, usize), String> {
        verify_ds4_tree_siblings_scalar_protected(
            siblings,
            target_probs,
            &self.margin_protection,
            margin_eps,
            uniforms,
        )
    }

    /// PR #37 helper: Evaluate parent-conditioned `DSpark` Markov distribution `q_{d}(· | x_p) = softmax(U_d + B(x_p, ·))`
    /// across ALL TP ranks in lockstep WITHOUT mutating read-only `U_0..U_4` in `self.sc.head_logits[0..5]`!
    /// Uses scratch row `5` (`self.sc.head_logits + 5 * v_loc * 4`) + `528 B/shard` AllGather (`~45 µs/parent`).
    #[allow(clippy::too_many_arguments)]
    fn eval_dspark_markov_dist_all_ranks(
        &mut self,
        depth: usize,
        parent_tok: u32,
        mhead_w: u64,
        eff_samp: &SamplingParams,
        eff_scale: f32,
        eff_draft_temp: f32,
        use_gpu_draft_sample: bool,
        draft_hist: &[u32],
        row_logits: &mut Vec<f32>,
        weights: &SafeTensorsSet,
    ) -> Result<Option<SparseDist>, String> {
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_loc_u = v_loc as usize;
        let v_base = (self.rank * v_loc_u) as u32;
        let d_clamped = depth.min(DSPARK_BLOCK - 1);
        let u_row_va = self.sc.head_logits + (d_clamped * v_loc_u * 4) as u64;
        let scratch_va = self.sc.head_logits + (DSPARK_BLOCK * v_loc_u * 4) as u64;

        let mut emb_f16 = [0u16; DSPARK_MARKOV_RANK];
        self.copy_markov_emb_row_f16(weights, parent_tok, &mut emb_f16)?;
        self.write_sys_ctrl(CTRL_MKV_OFF, u16_bytes(&emb_f16));
        self.push_copy_f32_vec4(u_row_va, scratch_va, (v_loc_u / 4) as u32, true);
        self.push_copy_f32_vec4(
            self.sys_ctrl_va(CTRL_MKV_OFF),
            self.sc.markov_emb_f16,
            (DSPARK_MARKOV_RANK * 2 / 16) as u32,
            false,
        );
        self.push_bf16(
            1,
            self.sc.markov_emb_f16,
            mhead_w,
            scratch_va,
            v_loc,
            DSPARK_MARKOV_RANK as u32,
            1.0,
            1.0,
            true,
        );

        if use_gpu_draft_sample {
            self.push_vocab_shard_topk64_lse(
                1,
                scratch_va,
                self.ar_out_va,
                0,
                v_loc,
                v_base,
                v_loc,
                eff_draft_temp,
                true,
            );
            self.cmd.exec(&mut self.dev)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, VOCAB_SHARD_RECORD_U32S);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            let mut dist_r0: Option<SparseDist> = None;
            if self.rank == 0 {
                let words = unsafe {
                    std::slice::from_raw_parts(
                        self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                        self.tp * VOCAB_SHARD_RECORD_U32S,
                    )
                };
                let shards: Vec<ShardTopK64Summary> = (0..self.tp)
                    .map(|r| {
                        parse_shard_topk64_record(
                            &words[r * VOCAB_SHARD_RECORD_U32S..(r + 1) * VOCAB_SHARD_RECORD_U32S],
                        )
                    })
                    .collect();
                dist_r0 = build_draft_dist_from_shards(&shards, eff_scale, eff_samp);
                let fb_flag: u32 = if dist_r0.is_none() { 1 } else { 0 };
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4]
                    .copy_from_slice(&fb_flag.to_le_bytes());
            }
            self.hub.broadcast_from_rank0(self.rank, 4);
            let fb_flag = unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32) };
            if fb_flag != 0 {
                self.dev.dma_copy(self.ar_out_va, scratch_va, v_loc_u * 4)?;
                let t_ar2 = Instant::now();
                self.hub.all_gather_f32(self.rank, v_loc_u);
                self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
                if self.rank == 0 {
                    if row_logits.len() < VOCAB_SIZE {
                        row_logits.resize(VOCAB_SIZE, 0.0);
                    }
                    let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                    row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                    dist_r0 = Some(build_draft_distribution(row_logits, eff_scale, eff_samp, draft_hist));
                }
            }
            return Ok(dist_r0);
        }

        self.cmd.exec(&mut self.dev)?;
        self.dev.dma_copy(self.ar_out_va, scratch_va, v_loc_u * 4)?;
        let t_ar = Instant::now();
        self.hub.all_gather_f32(self.rank, v_loc_u);
        self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
        if self.rank == 0 {
            if row_logits.len() < VOCAB_SIZE {
                row_logits.resize(VOCAB_SIZE, 0.0);
            }
            let flat = self.read_ar_in_f32(self.tp * v_loc_u);
            row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
            Ok(Some(build_draft_distribution(row_logits, eff_scale, eff_samp, draft_hist)))
        } else {
            Ok(None)
        }
    }

    /// PR #45 Pillar 1 (`PCTree` `arXiv:2608.02123`): Single-pass batched Markov-head evaluation for
    /// `n_p ∈ 1..=8` frontier parents at the same tree `depth` in ONE `push_bf16(n_p)` + ONE
    /// `push_vocab_shard_topk64_lse(n_p)` + ONE `all_gather_f32` (`3–4×` fewer GPU kicks & TP=4 barriers!).
    #[allow(clippy::too_many_arguments)]
    fn eval_dspark_markov_dist_batch_all_ranks(
        &mut self,
        depth: usize,
        parent_toks: &[u32],
        mhead_w: u64,
        eff_samp: &SamplingParams,
        eff_scale: f32,
        eff_draft_temp: f32,
        use_gpu_draft_sample: bool,
        draft_hist: &[u32],
        row_logits: &mut Vec<f32>,
        weights: &SafeTensorsSet,
    ) -> Result<Option<Vec<SparseDist>>, String> {
        let n_p = parent_toks.len();
        if n_p == 0 {
            return Ok(if self.rank == 0 { Some(Vec::new()) } else { None });
        }
        if n_p == 1 {
            let one = self.eval_dspark_markov_dist_all_ranks(
                depth,
                parent_toks[0],
                mhead_w,
                eff_samp,
                eff_scale,
                eff_draft_temp,
                use_gpu_draft_sample,
                draft_hist,
                row_logits,
                weights,
            )?;
            return Ok(one.map(|d| vec![d]));
        }
        debug_assert!(n_p <= 8);
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_loc_u = v_loc as usize;
        let v_base = (self.rank * v_loc_u) as u32;
        let d_clamped = depth.min(DSPARK_BLOCK - 1);
        let u_row_va = self.sc.head_logits + (d_clamped * v_loc_u * 4) as u64;
        let scratch_base_va = self.sc.head_logits + (DSPARK_BLOCK * v_loc_u * 4) as u64;

        // 1. Pack all `n_p` Markov embeddings into `CTRL_MKV_OFF` (16 KiB slot) -> `sc.markov_emb_f16` (4 KiB VRAM)
        let mut emb_batch = vec![0u16; n_p * DSPARK_MARKOV_RANK];
        for (i, &pt) in parent_toks.iter().enumerate() {
            let dst_arr: &mut [u16; DSPARK_MARKOV_RANK] = (&mut emb_batch
                [i * DSPARK_MARKOV_RANK..(i + 1) * DSPARK_MARKOV_RANK])
                .try_into()
                .unwrap();
            self.copy_markov_emb_row_f16(weights, pt, dst_arr)?;
        }
        self.write_sys_ctrl(CTRL_MKV_OFF, u16_bytes(&emb_batch));
        for i in 0..n_p {
            let dst_row = scratch_base_va + (i * v_loc_u * 4) as u64;
            self.push_copy_f32_vec4(u_row_va, dst_row, (v_loc_u / 4) as u32, i == 0);
        }
        self.push_copy_f32_vec4(
            self.sys_ctrl_va(CTRL_MKV_OFF),
            self.sc.markov_emb_f16,
            (n_p * DSPARK_MARKOV_RANK * 2 / 16) as u32,
            false,
        );
        self.push_bf16(
            n_p,
            self.sc.markov_emb_f16,
            mhead_w,
            scratch_base_va,
            v_loc,
            DSPARK_MARKOV_RANK as u32,
            1.0,
            1.0,
            true,
        );

        if use_gpu_draft_sample {
            self.push_vocab_shard_topk64_lse(
                n_p,
                scratch_base_va,
                self.ar_out_va,
                0,
                v_loc,
                v_base,
                v_loc,
                eff_draft_temp,
                true,
            );
            self.cmd.exec(&mut self.dev)?;
            let t_ar = Instant::now();
            self.hub.all_gather_f32(self.rank, n_p * VOCAB_SHARD_RECORD_U32S);
            self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;

            let mut dists_r0: Vec<Option<SparseDist>> = vec![None; n_p];
            let mut fb_mask: u32 = 0;
            if self.rank == 0 {
                let words = unsafe {
                    std::slice::from_raw_parts(
                        self.dev.buf(self.ar_in_id).cpu_ptr as *const u32,
                        self.tp * n_p * VOCAB_SHARD_RECORD_U32S,
                    )
                };
                for i in 0..n_p {
                    let shards: Vec<ShardTopK64Summary> = (0..self.tp)
                        .map(|r| {
                            let off = (r * n_p + i) * VOCAB_SHARD_RECORD_U32S;
                            parse_shard_topk64_record(&words[off..off + VOCAB_SHARD_RECORD_U32S])
                        })
                        .collect();
                    if let Some(d) = build_draft_dist_from_shards(&shards, eff_scale, eff_samp) {
                        dists_r0[i] = Some(d);
                    } else {
                        fb_mask |= 1u32 << i;
                    }
                }
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4]
                    .copy_from_slice(&fb_mask.to_le_bytes());
            }
            self.hub.broadcast_from_rank0(self.rank, 4);
            let fb_mask_all = unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32) };
            if fb_mask_all != 0 {
                for i in 0..n_p {
                    if ((fb_mask_all >> i) & 1) == 0 {
                        continue;
                    }
                    let row_va = scratch_base_va + (i * v_loc_u * 4) as u64;
                    self.dev.dma_copy(self.ar_out_va, row_va, v_loc_u * 4)?;
                    let t_ar2 = Instant::now();
                    self.hub.all_gather_f32(self.rank, v_loc_u);
                    self.allreduce_us += t_ar2.elapsed().as_secs_f64() * 1e6;
                    if self.rank == 0 {
                        if row_logits.len() < VOCAB_SIZE {
                            row_logits.resize(VOCAB_SIZE, 0.0);
                        }
                        let flat = self.read_ar_in_f32(self.tp * v_loc_u);
                        row_logits.copy_from_slice(&flat[..VOCAB_SIZE]);
                        dists_r0[i] = Some(build_draft_distribution(row_logits, eff_scale, eff_samp, draft_hist));
                    }
                }
            }
            return Ok(if self.rank == 0 {
                Some(dists_r0.into_iter().map(|d| d.expect("Rank 0 PCTree dist")).collect())
            } else {
                None
            });
        }

        self.cmd.exec(&mut self.dev)?;
        self.dev.dma_copy(self.ar_out_va, scratch_base_va, n_p * v_loc_u * 4)?;
        let t_ar = Instant::now();
        self.hub.all_gather_f32(self.rank, n_p * v_loc_u);
        self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
        if self.rank == 0 {
            if row_logits.len() < VOCAB_SIZE {
                row_logits.resize(VOCAB_SIZE, 0.0);
            }
            let flat = self.read_ar_in_f32(self.tp * n_p * v_loc_u);
            let mut out = Vec::with_capacity(n_p);
            for i in 0..n_p {
                for r in 0..self.tp {
                    let s_off = (r * n_p + i) * v_loc_u;
                    row_logits[r * v_loc_u..(r + 1) * v_loc_u]
                        .copy_from_slice(&flat[s_off..s_off + v_loc_u]);
                }
                out.push(build_draft_distribution(row_logits, eff_scale, eff_samp, draft_hist));
            }
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    /// PR #45 Pillar 2 (`SwiftSpec` `arXiv:2506.11309`): Safely drain any in-flight pipelined async `DSpark`
    /// semaphore before slot switch, exit, cancel, or non-hybrid forward pass (`0` leaked semaphores!).
    pub(in crate::ds4_engine) fn drain_async_dspark_prefire(&mut self) -> Result<(), String> {
        if let Some(sem) = self.async_dspark_tracker.take_drain() {
            self.dev.compute_wait(sem)?;
        }
        Ok(())
    }

    /// PR #45 Pillar 2 (`SwiftSpec` `arXiv:2506.11309`): Pre-fire next step's `DSpark` `mtp.0..2` + non-blocking
    /// `kick_async` `final_norm + lm_head` immediately behind `dspark_seed_batch_queued` so GPU `lm_head`
    /// overlaps 100% with CPU `engram_state + BPE + SSE + shared_tq.rollback + sam_drafter.ingest`!
    /// Strictly `B2.6` lossless history-only (`next_tok` and `pos_prev` are already verified & committed!).
    pub(in crate::ds4_engine) fn prefire_dspark_mtp_async(
        &mut self,
        next_tok: u32,
        pos_prev: usize,
        weights: &SafeTensorsSet,
    ) -> Result<(), String> {
        self.drain_async_dspark_prefire()?;
        let Some(ref ds) = self.dspark else { return Ok(()); };
        let fnorm = ds.final_norm;
        let row_b = HIDDEN_DIM * 2;
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let m_round = DSPARK_BLOCK;

        let mut emb_bf16 = vec![0u8; m_round * row_b];
        self.copy_embed_rows_bf16(weights, &[next_tok, DSPARK_NOISE_TOKEN_ID], &mut emb_bf16[..2 * row_b])?;
        for mi in 2..m_round {
            emb_bf16.copy_within(row_b..2 * row_b, mi * row_b);
        }
        let mut pre_init = vec![0.0f32; m_round * HC_MULT];
        for mi in 0..m_round {
            pre_init[mi * HC_MULT] = 1.0;
        }
        self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
        self.push_bf16_broadcast_hc4(
            self.sys_ctrl_va(CTRL_EMBED_OFF),
            self.sc.hc_x,
            (HIDDEN_DIM / 4) as u32,
            m_round as u16,
            true,
        );
        self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
        self.prepare_rope_positions(pos_prev + 1, m_round)?;

        let t_dm = Instant::now();
        self.dspark_prefix = 0;
        for s in 0..NUM_MTP_LAYERS {
            self.run_block(s, true, pos_prev, m_round, weights, None, None, None, None)?;
        }
        if self.dprof.enabled {
            self.dprof.draft_mtp_us += t_dm.elapsed().as_secs_f64() * 1e6;
        }

        if self.fused_ops {
            self.push_hc_pre_rms_f16(
                DSPARK_BLOCK,
                self.sc.hc_x,
                self.sc.pre_in,
                fnorm,
                self.sc.norm_f16,
                HIDDEN_DIM as u32,
                true,
            );
        } else {
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, self.sc.hc_x);
            pu64(&mut p, self.sc.pre_in);
            pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, DSPARK_BLOCK as u16, 1), p, true);
            self.push_rms_f32(DSPARK_BLOCK, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        }
        self.push_bf16(
            DSPARK_BLOCK,
            self.sc.norm_f16,
            self.head_w,
            self.sc.head_logits,
            v_loc,
            HIDDEN_DIM as u32,
            1.0,
            0.0,
            true,
        );
        if let Some(sem) = self.cmd.kick_async(&mut self.dev)? {
            self.async_dspark_tracker.record_prefire(next_tok, pos_prev, sem);
        }
        Ok(())
    }

    /// PR #37: Calibrated Hybrid `DSpark + Suffix` Tree Drafter (`TreeSpark` Proposition 1 + `INV-T1`/`INV-T2`):
    /// - Runs `mtp.0..2` + `lm_head` **ONCE** -> stores read-only `U_0..U_4` in `self.sc.head_logits[0..5]`.
    /// - Rank 0 runs heap-driven [`expand_hybrid_draft_tree`] lazily computing parent-conditioned
    ///   `U_d + B(x_p, ·)` ONLY for internal parents (0 extra `mtp.0..2` passes!), keeping Ranks 1..3 in lockstep.
    /// - Returns `(tree_toks, tree_parent, hybrid_tree_on_rank0)` synchronized across all TP ranks!
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn dspark_draft_hybrid_tree(
        &mut self,
        cur_tok: u32,
        pos_prev: usize,
        max_nodes: usize,
        max_depth: usize,
        max_siblings_k: usize,
        theta: f32,
        coupled_draft_temp: f32,
        sampling: &SamplingParams,
        history: &[u32],
        sam_drafter: &mut SamDrafter,
        use_suffix_cands: bool,
        draft_rng: &mut Rng64,
        weights: &SafeTensorsSet,
    ) -> Result<(Vec<u32>, Vec<i16>, Option<HybridDraftTree>), String> {
        let (fnorm, mhead_w) = {
            let ds = self.dspark.as_ref().unwrap();
            (ds.final_norm, ds.markov_head_w)
        };
        let row_b = HIDDEN_DIM * 2;
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let m_round = DSPARK_BLOCK;

        // 1. Check PR #45 Pillar 2 (`SwiftSpec`) pipelined async pre-fire (`U_0..U_4` already computing in parallel!)
        let (prefire_hit, prefire_sem) = self.async_dspark_tracker.take_for_step(cur_tok, pos_prev);
        if let Some(sem) = prefire_sem {
            let t_dh = Instant::now();
            self.dev.compute_wait(sem)?;
            if prefire_hit && self.dprof.enabled {
                self.dprof.draft_head_us += t_dh.elapsed().as_secs_f64() * 1e6;
            }
        }
        if !prefire_hit {
            // Run `mtp.0..2` + `lm_head` ONCE to populate read-only unigram logits `U_0..U_4` in `head_logits[0..5]`!
            let mut emb_bf16 = vec![0u8; m_round * row_b];
            self.copy_embed_rows_bf16(weights, &[cur_tok, DSPARK_NOISE_TOKEN_ID], &mut emb_bf16[..2 * row_b])?;
            for mi in 2..m_round {
                emb_bf16.copy_within(row_b..2 * row_b, mi * row_b);
            }
            let mut pre_init = vec![0.0f32; m_round * HC_MULT];
            for mi in 0..m_round {
                pre_init[mi * HC_MULT] = 1.0;
            }
            self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
            self.push_bf16_broadcast_hc4(
                self.sys_ctrl_va(CTRL_EMBED_OFF),
                self.sc.hc_x,
                (HIDDEN_DIM / 4) as u32,
                m_round as u16,
                true,
            );
            self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
            self.prepare_rope_positions(pos_prev + 1, m_round)?;

            let t_dm = Instant::now();
            self.dspark_prefix = 0;
            for s in 0..NUM_MTP_LAYERS {
                self.run_block(s, true, pos_prev, m_round, weights, None, None, None, None)?;
            }
            if self.dprof.enabled {
                self.dprof.draft_mtp_us += t_dm.elapsed().as_secs_f64() * 1e6;
            }

            let t_dh = Instant::now();
            if self.fused_ops {
                self.push_hc_pre_rms_f16(
                    DSPARK_BLOCK,
                    self.sc.hc_x,
                    self.sc.pre_in,
                    fnorm,
                    self.sc.norm_f16,
                    HIDDEN_DIM as u32,
                    true,
                );
            } else {
                let k_hp = self.kb.hc_pre.clone();
                let mut p = Vec::with_capacity(28);
                pu64(&mut p, self.sc.hc_x);
                pu64(&mut p, self.sc.pre_in);
                pu64(&mut p, self.sc.sub_f32);
                pu32(&mut p, HIDDEN_DIM as u32);
                self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, DSPARK_BLOCK as u16, 1), p, true);
                self.push_rms_f32(DSPARK_BLOCK, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
            }
            self.push_bf16(
                DSPARK_BLOCK,
                self.sc.norm_f16,
                self.head_w,
                self.sc.head_logits,
                v_loc,
                HIDDEN_DIM as u32,
                1.0,
                0.0,
                true,
            );
            self.cmd.exec(&mut self.dev)?;
            if self.dprof.enabled {
                self.dprof.draft_head_us += t_dh.elapsed().as_secs_f64() * 1e6;
            }
        }

        // 2. Heap-ordered tree expansion on Rank 0 with lockstep parent-conditioned Markov eval on all ranks!
        let t_dmk = Instant::now();
        let is_greedy = sampling.is_greedy();
        let (eff_samp, eff_scale, eff_draft_temp) = if is_greedy {
            let mut g_samp = SamplingParams::default();
            g_samp.temperature = 1.0;
            (g_samp, 1.0f32, 1.0f32)
        } else {
            let sc = coupled_draft_temp.clamp(0.05, 2.0);
            (sampling.clone(), sc, (sampling.temperature * sc).max(1e-4))
        };
        let use_gpu_draft_sample = self.gpu_sample && !eff_samp.has_penalties();
        let draft_hist = if self.rank == 0 {
            compact_penalty_history(history, &eff_samp, max_nodes)
        } else {
            Vec::new()
        };
        let mut row_logits = if self.rank == 0 && !use_gpu_draft_sample {
            vec![0.0f32; VOCAB_SIZE]
        } else {
            Vec::new()
        };
        let stop_toks = [EOS_TOKEN_ID, EOT_TOKEN_ID];
        let eff_depth = max_depth.clamp(1, DSPARK_BLOCK);
        let eff_nodes = max_nodes.clamp(2, 32);

        let hybrid_r0 = if self.rank == 0 {
            if use_suffix_cands {
                sam_drafter.ingest(history);
            }
            let in_think_mode = history
                .iter()
                .rev()
                .take(4096)
                .find(|&&t| t == THINK_START_ID || t == THINK_END_ID)
                .map(|&t| t == THINK_START_ID)
                .unwrap_or(false);
            let use_caltree = self.caltree_enabled;
            let ct_snap = if use_caltree { Some(self.caltree_calibrator.clone()) } else { None };
            let cadd_snap = if use_caltree && self.caddtree_enabled {
                Some(self.caddtree_cost.clone())
            } else {
                None
            };
            let cal_snap = if !use_caltree { Some(self.tree_calibrator.clone()) } else { None };
            let mut get_suf = |path: &[u32]| {
                if !use_suffix_cands {
                    return Vec::new();
                }
                // `history` ALREADY ends with `cur_tok == path[0]` -> pass `&path[1..]`!
                sam_drafter.query_tree_suffix_continuations(history, &path[1..], max_siblings_k.min(2))
            };
            let use_pctree = self.pctree_enabled && use_caltree;
            let tree_res = if use_pctree {
                let ct = ct_snap.as_ref().expect("caltree snapshot");
                let mut eval_batch = |depth: usize, parent_toks: &[u32]| {
                    let n_p = parent_toks.len().min(8);
                    let mut cmd = [0u32; 11];
                    cmd[0] = 2u32; // PR #45 batched PCTree Markov command
                    cmd[1] = depth as u32;
                    cmd[2] = n_p as u32;
                    for (idx, &pt) in parent_toks[..n_p].iter().enumerate() {
                        cmd[3 + idx] = pt;
                    }
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..44].copy_from_slice(u32_bytes(&cmd));
                    self.hub.broadcast_from_rank0(0, 44);
                    let dists = self
                        .eval_dspark_markov_dist_batch_all_ranks(
                            depth,
                            &parent_toks[..n_p],
                            mhead_w,
                            &eff_samp,
                            eff_scale,
                            eff_draft_temp,
                            use_gpu_draft_sample,
                            &draft_hist,
                            &mut row_logits,
                            weights,
                        )?
                        .expect("Rank 0 must receive PCTree batch dists");
                    Ok(dists)
                };
                expand_hybrid_draft_tree_pctree(
                    cur_tok,
                    eff_nodes,
                    eff_depth,
                    max_siblings_k,
                    8,
                    theta,
                    ct,
                    cadd_snap.as_ref(),
                    2,
                    sampling.temperature,
                    is_greedy,
                    in_think_mode,
                    &stop_toks,
                    draft_rng,
                    &mut get_suf,
                    &mut eval_batch,
                )?
                .0
            } else if let Some(ref ct) = ct_snap {
                let mut eval_dist = |depth: usize, parent_tok: u32, _path: &[u32]| {
                    let mut cmd = [0u32; 11];
                    cmd[0] = 1u32;
                    cmd[1] = depth as u32;
                    cmd[2] = parent_tok;
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..44].copy_from_slice(u32_bytes(&cmd));
                    self.hub.broadcast_from_rank0(0, 44);
                    let dist = self
                        .eval_dspark_markov_dist_all_ranks(
                            depth,
                            parent_tok,
                            mhead_w,
                            &eff_samp,
                            eff_scale,
                            eff_draft_temp,
                            use_gpu_draft_sample,
                            &draft_hist,
                            &mut row_logits,
                            weights,
                        )?
                        .expect("Rank 0 must receive SparseDist");
                    Ok(dist)
                };
                expand_hybrid_draft_tree_caddtree(
                    cur_tok,
                    eff_nodes,
                    eff_depth,
                    max_siblings_k,
                    theta,
                    ct,
                    cadd_snap.as_ref(),
                    2,
                    sampling.temperature,
                    is_greedy,
                    in_think_mode,
                    &stop_toks,
                    draft_rng,
                    &mut get_suf,
                    &mut eval_dist,
                )?
            } else {
                let mut eval_dist = |depth: usize, parent_tok: u32, _path: &[u32]| {
                    let mut cmd = [0u32; 11];
                    cmd[0] = 1u32;
                    cmd[1] = depth as u32;
                    cmd[2] = parent_tok;
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..44].copy_from_slice(u32_bytes(&cmd));
                    self.hub.broadcast_from_rank0(0, 44);
                    let dist = self
                        .eval_dspark_markov_dist_all_ranks(
                            depth,
                            parent_tok,
                            mhead_w,
                            &eff_samp,
                            eff_scale,
                            eff_draft_temp,
                            use_gpu_draft_sample,
                            &draft_hist,
                            &mut row_logits,
                            weights,
                        )?
                        .expect("Rank 0 must receive SparseDist");
                    Ok(dist)
                };
                expand_hybrid_draft_tree(
                    cur_tok,
                    eff_nodes,
                    eff_depth,
                    max_siblings_k,
                    theta,
                    cal_snap.as_ref().expect("tree_calibrator snapshot"),
                    is_greedy,
                    &stop_toks,
                    draft_rng,
                    &mut get_suf,
                    &mut eval_dist,
                )?
            };
            let done_cmd = [0u32; 11];
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..44].copy_from_slice(u32_bytes(&done_cmd));
            self.hub.broadcast_from_rank0(0, 44);
            Some(tree_res)
        } else {
            loop {
                self.hub.broadcast_from_rank0(self.rank, 44);
                let cmd_buf: [u32; 11] = unsafe {
                    let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                    std::array::from_fn(|i| *p.add(i))
                };
                let cmd = cmd_buf[0];
                if cmd == 0 {
                    break;
                } else if cmd == 2 {
                    let depth = cmd_buf[1] as usize;
                    let n_p = (cmd_buf[2] as usize).min(8);
                    let _ = self.eval_dspark_markov_dist_batch_all_ranks(
                        depth,
                        &cmd_buf[3..3 + n_p],
                        mhead_w,
                        &eff_samp,
                        eff_scale,
                        eff_draft_temp,
                        use_gpu_draft_sample,
                        &draft_hist,
                        &mut row_logits,
                        weights,
                    )?;
                } else {
                    let depth = cmd_buf[1] as usize;
                    let parent_tok = cmd_buf[2];
                    let _ = self.eval_dspark_markov_dist_all_ranks(
                        depth,
                        parent_tok,
                        mhead_w,
                        &eff_samp,
                        eff_scale,
                        eff_draft_temp,
                        use_gpu_draft_sample,
                        &draft_hist,
                        &mut row_logits,
                        weights,
                    )?;
                }
            }
            None
        };
        if self.dprof.enabled {
            self.dprof.draft_markov_us += t_dmk.elapsed().as_secs_f64() * 1e6;
        }

        // 3. Broadcast compact topology `(m, tokens[0..m], parent[0..m])` (`260 B`) to all TP ranks!
        if self.rank == 0 {
            let ht = hybrid_r0.as_ref().unwrap();
            let m = ht.len().min(32);
            let mut pkt = [0u32; 65];
            pkt[0] = m as u32;
            for i in 0..m {
                pkt[1 + i] = ht.nodes[i].token;
                pkt[33 + i] = (ht.nodes[i].parent as i32) as u32;
            }
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..260].copy_from_slice(u32_bytes(&pkt));
        }
        self.hub.broadcast_from_rank0(self.rank, 260);
        let (tree_toks, tree_parent) = unsafe {
            let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
            let m = (*p as usize).clamp(1, 32);
            let toks: Vec<u32> = (0..m).map(|i| *p.add(1 + i)).collect();
            let pars: Vec<i16> = (0..m).map(|i| (*p.add(33 + i) as i32) as i16).collect();
            (toks, pars)
        };
        Ok((tree_toks, tree_parent, hybrid_r0))
    }

    /// Draft an alternate speculative tree branch `[b1..b_want]` following `[cur_tok, trunk_prefix.., alt0]`
    /// using ONE fast `mtp.0..2` pass (`m_round = 1 + trunk_prefix.len() + 5 ∈ 6..=10`, 100% VRAM experts!).
    pub(in crate::ds4_engine) fn dspark_draft_branch(
        &mut self,
        cur_tok: u32,
        trunk_prefix: &[u32],
        alt0: u32,
        pos: usize,
        want_branch: usize,
        weights: &SafeTensorsSet,
    ) -> Result<Vec<u32>, String> {
        let want = want_branch.min(DSPARK_BLOCK);
        if want == 0 || alt0 == EOS_TOKEN_ID || alt0 == EOT_TOKEN_ID {
            return Ok(Vec::new());
        }
        let prefix_len = 1 + trunk_prefix.len();
        let m_round = prefix_len + DSPARK_BLOCK;
        let (fnorm, mhead_w) = {
            let ds = self.dspark.as_ref().unwrap();
            (ds.final_norm, ds.markov_head_w)
        };
        let row_b = HIDDEN_DIM * 2;
        let v_loc = (VOCAB_SIZE / self.tp) as u32;
        let v_base = (self.rank * v_loc as usize) as u32;

        let mut br_ids = Vec::with_capacity(prefix_len + 2);
        br_ids.push(cur_tok);
        br_ids.extend_from_slice(trunk_prefix);
        br_ids.push(alt0);
        br_ids.push(DSPARK_NOISE_TOKEN_ID);
        let mut emb_bf16 = vec![0u8; m_round * row_b];
        self.copy_embed_rows_bf16(weights, &br_ids, &mut emb_bf16[..br_ids.len() * row_b])?;
        let n0 = (prefix_len + 1) * row_b;
        for mi in (prefix_len + 2)..m_round {
            emb_bf16.copy_within(n0..n0 + row_b, mi * row_b);
        }
        let mut pre_init = vec![0.0f32; m_round * HC_MULT];
        for mi in 0..m_round {
            pre_init[mi * HC_MULT] = 1.0;
        }
        self.write_sys_ctrl(CTRL_EMBED_OFF, &emb_bf16);
        self.push_bf16_broadcast_hc4(self.sys_ctrl_va(CTRL_EMBED_OFF), self.sc.hc_x, (HIDDEN_DIM / 4) as u32, m_round as u16, true);
        self.push_ctrl_upload(CTRL_PRE_OFF, self.sc.pre_in, f32_bytes(&pre_init), 16 * 1024, false)?;
        self.prepare_rope_positions(pos + 1, m_round)?;

        let t_dm = Instant::now();
        self.dspark_prefix = prefix_len;
        for s in 0..NUM_MTP_LAYERS {
            self.run_block(s, true, pos, m_round, weights, None, None, None, None)?;
        }
        self.dspark_prefix = 0;
        if self.dprof.enabled {
            self.dprof.draft_mtp_us += t_dm.elapsed().as_secs_f64() * 1e6;
        }

        let t_dh = Instant::now();
        let hc_x_blk = self.sc.hc_x + (prefix_len * HC_MULT * HIDDEN_DIM * 4) as u64;
        let pre_blk = self.sc.pre_in + (prefix_len * HC_MULT * 4) as u64;
        if self.fused_ops {
            self.push_hc_pre_rms_f16(DSPARK_BLOCK, hc_x_blk, pre_blk, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        } else {
            let k_hp = self.kb.hc_pre.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, hc_x_blk);
            pu64(&mut p, pre_blk);
            pu64(&mut p, self.sc.sub_f32);
            pu32(&mut p, HIDDEN_DIM as u32);
            self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, DSPARK_BLOCK as u16, 1), p, true);
            self.push_rms_f32(DSPARK_BLOCK, self.sc.sub_f32, fnorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        }
        self.push_bf16(DSPARK_BLOCK, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);
        self.cmd.exec(&mut self.dev)?;
        if self.dprof.enabled {
            self.dprof.draft_head_us += t_dh.elapsed().as_secs_f64() * 1e6;
        }

        let t_dmk = Instant::now();
        let mut out = Vec::with_capacity(want);
        let mut prev_tok = alt0;
        for i in 0..want {
            let mut emb_f16 = [0u16; DSPARK_MARKOV_RANK];
            self.copy_markov_emb_row_f16(weights, prev_tok, &mut emb_f16)?;
            self.write_sys_ctrl(CTRL_MKV_OFF, u16_bytes(&emb_f16));
            let logit_row_va = self.sc.head_logits + (i * v_loc as usize * 4) as u64;
            let (best_v, best_i) = if self.fused_markov {
                let g_cta = self.push_markov_gemv_top2(
                    self.sys_ctrl_va(CTRL_MKV_OFF),
                    mhead_w,
                    logit_row_va,
                    self.ar_out_va,
                    v_loc,
                    true,
                );
                self.cmd.exec(&mut self.dev)?;
                let (v1, i1, _, _) = self.reduce_top2_from_ar_out(g_cta);
                (v1, i1)
            } else {
                self.push_copy_f32_vec4(
                    self.sys_ctrl_va(CTRL_MKV_OFF),
                    self.sc.markov_emb_f16,
                    (DSPARK_MARKOV_RANK * 2 / 16) as u32,
                    true,
                );
                self.push_bf16(1, self.sc.markov_emb_f16, mhead_w, logit_row_va, v_loc, DSPARK_MARKOV_RANK as u32, 1.0, 1.0, true);
                self.push_argmax(1, logit_row_va, self.ar_out_va, v_loc, v_loc, true);
                self.cmd.exec(&mut self.dev)?;
                unsafe {
                    let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                    (f32::from_bits(*p), *p.add(1))
                }
            };
            let (_, gid) = self.hub.all_reduce_argmax(self.rank, best_v, v_base + best_i);
            out.push(gid);
            prev_tok = gid;
            if gid == EOS_TOKEN_ID || gid == EOT_TOKEN_ID {
                break;
            }
        }
        if self.dprof.enabled {
            self.dprof.draft_markov_us += t_dmk.elapsed().as_secs_f64() * 1e6;
        }
        Ok(out)
    }

    /// Race-free in-place GPU compaction of winning Speculative Tree path `win_nodes` onto contiguous
    /// logical slots `start_pos .. start_pos + win_nodes.len()` across ALL 40 layers' `window_kv`,
    /// `compress_kv[0..4]`, `index_k[0..4]`, `main_hid_f32`, and odd-position `comp_state[0..3]`!
    /// PR #37: Supports BOTH FP16 resident AND `fp4_native` (1M streaming on `z8`) by compacting
    /// `fp4_native`'s FP16 staging rows at base `0` and re-ingesting ONLY the compacted winning path
    /// into `fp4_kv_q_va` / `ik_w_va` in the SAME GPU doorbell!
    /// Safe because `win_nodes` is strictly increasing (`win_nodes[d] >= d` and `src_pidx >= k`) with WFI between steps.
    pub(in crate::ds4_engine) fn commit_tree_state(
        &mut self,
        start_pos: usize,
        tm: &SpecTreeMeta,
        win_nodes: &[usize],
    ) -> Result<(), String> {
        let step_toks = win_nodes.len();
        let new_pos = start_pos + step_toks;
        let trunk_identity = win_nodes.iter().enumerate().all(|(d, &n)| n == d);
        let is_fp4_native = self.tq_gpu.as_ref().map(|tq| tq.fp4_native).unwrap_or(false);

        if !trunk_identity {
            let hid_vec4 = (3 * HIDDEN_DIM / 4) as u32;
            let kv_vec4 = (HEAD_DIM * 2 / 16) as u32;
            let ik_vec4 = (INDEX_HEAD_DIM * 2 / 16) as u32;
            let r1_base = if is_fp4_native { 0usize } else { start_pos };
            let mut moved_r1 = false;

            // Compact window_kv[0..40], compress_kv[3], index_k[3], and main_hid_f32 in ascending `d` waves!
            for (d, &src_n) in win_nodes.iter().enumerate() {
                if src_n == d {
                    continue;
                }
                for l in 0..self.num_layers {
                    let src_va = self.kv.window_slot_va(l, start_pos + src_n);
                    let dst_va = self.kv.window_slot_va(l, start_pos + d);
                    self.push_copy_f32_vec4(src_va, dst_va, kv_vec4, l == 0);
                }
                let c3_src = self.kv.compress_slot_va(3, r1_base + src_n);
                let c3_dst = self.kv.compress_slot_va(3, r1_base + d);
                self.push_copy_f32_vec4(c3_src, c3_dst, kv_vec4, false);
                let ik3_src = self.kv.index_k_slot_va(3, r1_base + src_n);
                let ik3_dst = self.kv.index_k_slot_va(3, r1_base + d);
                self.push_copy_f32_vec4(ik3_src, ik3_dst, ik_vec4, false);
                moved_r1 = true;
                if self.dspark.is_some() {
                    let h_src = self.sc.main_hid_f32 + (src_n * 3 * HIDDEN_DIM * 4) as u64;
                    let h_dst = self.sc.main_hid_f32 + (d * 3 * HIDDEN_DIM * 4) as u64;
                    self.push_copy_f32_vec4(h_src, h_dst, hid_vec4, false);
                }
            }
            if is_fp4_native && moved_r1 {
                self.tq_ingest_new_slots(3, start_pos, step_toks, 0)?;
            }

            // Compact ratio-2 compressed KV & index_k (`src_idx 0..3`) in ascending `k` waves!
            let base_cpos = start_pos / 2;
            let r2_base = if is_fp4_native { 0usize } else { base_cpos };
            let mut moved_r2 = false;
            let mut k = 0usize;
            for (d, &src_n) in win_nodes.iter().enumerate() {
                if (start_pos + d) % 2 == 1 {
                    let src_pidx = tm.r2_pair_idx[src_n].expect("odd winning node must have r2_pair_idx");
                    if src_pidx != k {
                        for s in 0..3 {
                            let c_src = self.kv.compress_slot_va(s, r2_base + src_pidx);
                            let c_dst = self.kv.compress_slot_va(s, r2_base + k);
                            self.push_copy_f32_vec4(c_src, c_dst, kv_vec4, s == 0);
                            let ik_src = self.kv.index_k_slot_va(s, r2_base + src_pidx);
                            let ik_dst = self.kv.index_k_slot_va(s, r2_base + k);
                            self.push_copy_f32_vec4(ik_src, ik_dst, ik_vec4, false);
                        }
                        moved_r2 = true;
                    }
                    k += 1;
                }
            }
            if is_fp4_native && moved_r2 && k > 0 {
                for s in 0..3 {
                    self.tq_ingest_new_slots(s, base_cpos, k, 0)?;
                }
            }
        }

        // Restore exact odd-position ratio-2 compressor state from the LAST winning node!
        if new_pos % 2 == 1 && step_toks >= 1 {
            let last_node = win_nodes[step_toks - 1];
            let row_off = (last_node * HEAD_DIM * 4) as u64;
            let v4 = (HEAD_DIM / 4) as u32;
            for s in 0..3 {
                let (kv_va, sc_va) = self.kv.compressor_state_va(s);
                self.push_copy_f32_vec4(self.sc.comp_hist_kv[s] + row_off, kv_va, v4, s == 0);
                self.push_copy_f32_vec4(self.sc.comp_hist_sc[s] + row_off, sc_va, v4, false);
            }
        }

        if !self.cmd.items.is_empty() {
            self.cmd.exec(&mut self.dev)?;
        }
        Ok(())
    }

    /// Restore exact ratio-2 compressor state after a speculative `m<=6` pass accepted `step_toks`
    /// ending at logical `new_pos`: if `new_pos % 2 == 1`, slot 0 MUST hold token `new_pos - 1` (`mi = step_toks - 1`)!
    /// Uses zero-sync GPU `copy_f32_vec4`; when `flush == false`, stays queued in `self.cmd` for next-step fusion!
    pub(in crate::ds4_engine) fn rollback_comp_states(&mut self, step_toks: usize, new_pos: usize) -> Result<(), String> {
        self.rollback_comp_states_queued(step_toks, new_pos, true)
    }

    pub(in crate::ds4_engine) fn rollback_comp_states_queued(&mut self, step_toks: usize, new_pos: usize, flush: bool) -> Result<(), String> {
        if new_pos % 2 == 1 && step_toks >= 1 {
            let mi = step_toks - 1;
            let row_off = (mi * HEAD_DIM * 4) as u64;
            let v4 = (HEAD_DIM / 4) as u32;
            for s in 0..3 {
                let (kv_va, sc_va) = self.kv.compressor_state_va(s);
                self.push_copy_f32_vec4(self.sc.comp_hist_kv[s] + row_off, kv_va, v4, s == 0);
                self.push_copy_f32_vec4(self.sc.comp_hist_sc[s] + row_off, sc_va, v4, false);
            }
            if flush {
                self.cmd.exec(&mut self.dev)?;
            }
        }
        Ok(())
    }

    /// Broadcast a single boolean control flag from Rank 0 to all TP ranks in lockstep (used for cooperative cancel!).
    pub(in crate::ds4_engine) fn sync_stop_flag(&mut self, rank0_flag: bool) -> bool {
        if self.rank == 0 {
            let b = if rank0_flag { 1u8 } else { 0u8 };
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[0] = b;
        }
        self.hub.broadcast_from_rank0(self.rank, 1);
        self.dev.buf(self.ar_in_id).as_slice()[0] != 0
    }

    /// Broadcast a 4-element `u32` array from Rank 0 to all TP ranks in lockstep (`16 B`, e.g. `TETRIS` allocs!).
    pub(in crate::ds4_engine) fn sync_u32x4(&mut self, rank0_vals: [u32; 4]) -> [u32; 4] {
        if self.rank == 0 {
            self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..16]
                .copy_from_slice(u32_bytes(&rank0_vals));
        }
        self.hub.broadcast_from_rank0(self.rank, 16);
        let mut out = [0u32; 4];
        let sl = self.dev.buf(self.ar_in_id).as_slice();
        for i in 0..4 {
            out[i] = u32::from_le_bytes(sl[i * 4..i * 4 + 4].try_into().unwrap());
        }
        out
    }
}
