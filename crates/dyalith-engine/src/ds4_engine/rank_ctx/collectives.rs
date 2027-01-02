use std::time::Instant;
use dyalith_runtime::multi_volta::{
    GPU_AR_SIG_ATTN_OFF, GPU_AR_SIG_MOE_BCAST_OFF, GPU_AR_SIG_MOE_CPU_MASK_OFF, GPU_AR_SIG_MOE_CPU_OFF,
    GPU_AR_SIG_MOE_GPU_OFF, GPU_AR_SIG_MOE_STAGE1_OFF, P2pArMode,
};

use super::RankCtx;
use super::super::constants::{
    ds4_vocab_max, ds4_vocab_shard, AR_PING_STRIDE, HIDDEN_DIM, VOCAB_SIZE,
};
use super::super::weight_loader::{pu32, pu64};

impl RankCtx {
    #[inline]
    pub(in crate::ds4_engine) fn ar_sum(&mut self, len: usize) {
        let t0 = Instant::now();
        if len >= 65_536 {
            self.hub.all_reduce_sum_f32_parallel(self.rank, len, &self.cpu_pool);
        } else {
            self.hub.all_reduce_sum_f32(self.rank, len);
        }
        self.allreduce_us += t0.elapsed().as_secs_f64() * 1e6;
    }

    /// Gather a single row of sharded `[v_loc]` FP32 logits (`row_va`) into Rank 0's `row_logits[0..VOCAB_SIZE]`.
    /// Zero padding overhead when `VOCAB_SIZE % tp == 0`; pads to `ds4_vocab_max(tp)` when uneven (`TP = 3`).
    pub(super) fn gather_vocab_logits_row(
        &mut self,
        row_va: u64,
        row_logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        let (_, v_loc_u) = ds4_vocab_shard(self.rank, self.tp);
        let v_stride = ds4_vocab_max(self.tp);
        self.dev.dma_copy(self.ar_out_va, row_va, v_loc_u * 4)?;
        let t_ar = Instant::now();
        self.hub.all_gather_f32(self.rank, v_stride);
        self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
        if self.rank == 0 {
            if row_logits.len() < VOCAB_SIZE {
                row_logits.resize(VOCAB_SIZE, 0.0);
            }
            let flat = self.read_ar_in_f32(self.tp * v_stride);
            if VOCAB_SIZE % self.tp == 0 {
                row_logits[..VOCAB_SIZE].copy_from_slice(&flat[..VOCAB_SIZE]);
            } else {
                for r in 0..self.tp {
                    let (rs, rl) = ds4_vocab_shard(r, self.tp);
                    let src = r * v_stride;
                    row_logits[rs..rs + rl].copy_from_slice(&flat[src..src + rl]);
                }
            }
        }
        Ok(())
    }

    /// Gather `n_rows` contiguous rows of sharded `[n_rows, v_loc]` FP32 logits (`src_va`) into `ar_in`
    /// with per-rank row stride `v_stride = ds4_vocab_max(tp)` (zero padding when `VOCAB_SIZE % tp == 0`).
    pub(super) fn gather_vocab_logits_batch(
        &mut self,
        src_va: u64,
        n_rows: usize,
    ) -> Result<usize, String> {
        let (_, v_loc_u) = ds4_vocab_shard(self.rank, self.tp);
        let v_stride = ds4_vocab_max(self.tp);
        if v_loc_u == v_stride {
            self.dev.dma_copy(self.ar_out_va, src_va, n_rows * v_loc_u * 4)?;
        } else {
            let xfers: Vec<(u64, u64, usize)> = (0..n_rows)
                .map(|mi| {
                    (
                        self.ar_out_va + (mi * v_stride * 4) as u64,
                        src_va + (mi * v_loc_u * 4) as u64,
                        v_loc_u * 4,
                    )
                })
                .collect();
            self.dev.dma_copy_batch_sync(&xfers)?;
        }
        let t_ar = Instant::now();
        self.hub.all_gather_f32(self.rank, n_rows * v_stride);
        self.allreduce_us += t_ar.elapsed().as_secs_f64() * 1e6;
        Ok(v_stride)
    }

    /// Unpack row `mi` from a buffer produced by [`Self::gather_vocab_logits_batch`] into `out[0..VOCAB_SIZE]`.
    #[inline]
    pub(super) fn unpack_gathered_vocab_row(
        flat: &[f32],
        n_rows: usize,
        mi: usize,
        v_stride: usize,
        tp: usize,
        out: &mut [f32],
    ) {
        for r in 0..tp {
            let (rs, rl) = ds4_vocab_shard(r, tp);
            let s_off = (r * n_rows + mi) * v_stride;
            out[rs..rs + rl].copy_from_slice(&flat[s_off..s_off + rl]);
        }
    }

    #[inline]
    pub(super) fn ar_sum_bf16(&mut self, len: usize) {
        let t0 = Instant::now();
        self.hub.all_reduce_sum_bf16_parallel(self.rank, len, &self.cpu_pool);
        self.allreduce_us += t0.elapsed().as_secs_f64() * 1e6;
    }

    #[inline]
    pub(super) fn ar_sum_bf16_offset(&mut self, byte_off: usize, len: usize) {
        let t0 = Instant::now();
        self.hub.all_reduce_sum_bf16_offset(self.rank, byte_off, len, &self.cpu_pool);
        self.allreduce_us += t0.elapsed().as_secs_f64() * 1e6;
    }

    /// Zero-CUDA PCIe BAR1 P2P BF16 AllReduce for `M ∈ 2..=32` (`n_bf16 * 2 <= 512 KiB`):
    /// - `Full4Gpu`: 100% GPU-side in ONE uninterrupted pushbuffer (ZERO CPU sync, ZERO non-posted PCIe read,
    ///   canonical `(0,1,2,3)` pairwise RNE sum -> BIT-FOR-BIT IDENTICAL to CPU `sum4_bf16_avx512`!).
    /// - `IntraSocket`: Follower (0/2) stays 100% GPU-side; Leader (1/3) reduces intra-socket pair on GPU ->
    ///   2-leader CPU cross-UPI sum -> BAR1 P2P broadcast back to Follower!
    /// Returns the local VRAM VA holding the reduced BF16 result (`p2p.out_va`).
    pub(super) fn run_p2p_bf16_ar(&mut self, n_bf16: usize, is_attn: bool, is_mtp: bool) -> Result<u64, String> {
        const SLOT_STRIDE: u64 = 512 * 1024; // 4-slot ring inside 2 MiB huge page (fits M <= 32 = 320 KiB!)
        let (mode, src_va, out_va, rx_vas, sig_vas, out_vas, ep) = {
            let p2p = self.p2p.as_mut().expect("run_p2p_bf16_ar called with p2p=None");
            p2p.epoch = p2p.epoch.wrapping_add(1).max(1);
            (p2p.mode, p2p.src_va, p2p.out_va, p2p.rx_vas, p2p.sig_vas, p2p.out_vas, p2p.epoch)
        };
        let slot_off = ((ep & 3) as u64) * SLOT_STRIDE;
        let out_slot_va = out_va + slot_off;
        let n_vec4 = (n_bf16 / 8) as u32;
        let grid = (((n_vec4 + 255) / 256) as u32, 1u16, 1u16);
        let r = self.rank;

        match mode {
            P2pArMode::Full4Gpu => {
                let peers: [usize; 3] = match r {
                    0 => [1, 2, 3],
                    1 => [0, 2, 3],
                    2 => [0, 1, 3],
                    _ => [0, 1, 2],
                };
                let k_p3 = self.kb.p2p_bf16_push3.clone();
                let mut pp = Vec::with_capacity(36);
                pu64(&mut pp, src_va);
                pu64(&mut pp, rx_vas[peers[0]][r] + slot_off);
                pu64(&mut pp, rx_vas[peers[1]][r] + slot_off);
                pu64(&mut pp, rx_vas[peers[2]][r] + slot_off);
                pu32(&mut pp, n_vec4);
                self.cmd.push(&k_p3, grid, pp, true);
                self.cmd.push_sys_membar();
                for &p in &peers {
                    self.cmd.push_sem_release(sig_vas[p] + (r as u64) * 16, ep);
                }
                for &p in &peers {
                    self.cmd.push_sem_acquire_geq(sig_vas[r] + (p as u64) * 16, ep);
                }
                self.cmd.push_invalidate_l1();
                let k_r4 = self.kb.p2p_bf16_reduce4.clone();
                let mut pr = Vec::with_capacity(44);
                pu64(&mut pr, out_slot_va);
                for k in 0..4 {
                    let va = if k == r { src_va } else { rx_vas[r][k] + slot_off };
                    pu64(&mut pr, va);
                }
                pu32(&mut pr, n_vec4);
                self.cmd.push(&k_r4, grid, pr, false);
                // Async doorbell flush (zero CPU wait, deadlock-free across any downstream CPU barrier!)
                let _ = self.cmd.kick_async(&mut self.dev)?;
                Ok(out_slot_va)
            }
            P2pArMode::IntraSocket => {
                let peer = r ^ 1;
                let is_leader = (r & 1) == 1;
                if !is_leader {
                    let k_p1 = self.kb.p2p_bf16_push1.clone();
                    let mut pp = Vec::with_capacity(36);
                    pu64(&mut pp, src_va);
                    pu64(&mut pp, rx_vas[peer][r] + slot_off);
                    pu64(&mut pp, 0);
                    pu64(&mut pp, 0);
                    pu32(&mut pp, n_vec4);
                    self.cmd.push(&k_p1, grid, pp, true);
                    self.cmd.push_sys_membar();
                    self.cmd.push_sem_release(sig_vas[peer] + (r as u64) * 16, ep);
                    self.cmd.push_sem_acquire_geq(sig_vas[r] + (peer as u64) * 16, ep);
                    self.cmd.push_invalidate_l1();
                    // Async doorbell flush so GPU immediately pushes to Leader (zero bubble, zero deadlock!)
                    let _ = self.cmd.kick_async(&mut self.dev)?;
                    Ok(out_slot_va)
                } else {
                    self.cmd.push_sys_membar();
                    self.cmd.push_sem_acquire_geq(sig_vas[r] + (peer as u64) * 16, ep);
                    self.cmd.push_invalidate_l1();
                    let k_r2 = self.kb.p2p_bf16_reduce2.clone();
                    let mut pr = Vec::with_capacity(44);
                    pu64(&mut pr, self.ar_out_va);
                    pu64(&mut pr, rx_vas[r][peer] + slot_off);
                    pu64(&mut pr, src_va);
                    pu64(&mut pr, 0);
                    pu64(&mut pr, 0);
                    pu32(&mut pr, n_vec4);
                    self.cmd.push(&k_r2, grid, pr, false);
                    self.cmd.exec(&mut self.dev)?;

                    let t_ar = Instant::now();
                    self.hub.leader_sum2_bf16(r, n_bf16);
                    let ar_us = t_ar.elapsed().as_secs_f64() * 1e6;
                    self.allreduce_us += ar_us;
                    if !is_mtp && self.dprof.enabled {
                        if is_attn {
                            self.dprof.attn_ar_us += ar_us;
                        } else {
                            self.dprof.moe_ar_us += ar_us;
                        }
                    }

                    // Single-read dual-write broadcast: `ar_in_va -> (local out_slot_va, peer out_vas[peer] + slot_off)`!
                    let k_p2 = self.kb.p2p_bf16_push2.clone();
                    let mut pb = Vec::with_capacity(36);
                    pu64(&mut pb, self.ar_in_va);
                    pu64(&mut pb, out_slot_va);
                    pu64(&mut pb, out_vas[peer] + slot_off);
                    pu64(&mut pb, 0);
                    pu32(&mut pb, n_vec4);
                    self.cmd.push(&k_p2, grid, pb, false);
                    self.cmd.push_sys_membar();
                    self.cmd.push_sem_release(sig_vas[peer] + (r as u64) * 16, ep);
                    let _ = self.cmd.kick_async(&mut self.dev)?;
                    Ok(out_slot_va)
                }
            }
            P2pArMode::Off => unreachable!("run_p2p_bf16_ar called with P2pArMode::Off"),
        }
    }

    /// PR #36 Pillar 1: Zero-Host GPU-Resident Attention AllReduce (`BF16` for `M ∈ 2..=32`, `F32` for `M == 1`).
    /// Producer (`wo_b`) ALREADY wrote into `gpu_ar.attn_src_va(rank, attn_slot)`.
    /// Appends `SysMembar -> SemRelease -> 3× SemAcquireGeq -> InvalidateL1 -> reduce4` directly into `self.cmd`
    /// so Attention AR fuses straight into `hc_post -> hc_mixes -> gate -> sh13` with ZERO CPU sync!
    /// Reduction order `(g0 + g1) + (g2 + g3)` is **100% `0 ULP` BIT-IDENTICAL** to CPU AVX-512 `AllReduceHub`!
    pub(super) fn append_gpu_ar_attn_steps(
        &mut self,
        attn_seq: u32,
        attn_slot: usize,
        n_elems: usize,
        is_bf16: bool,
        local_self_va: Option<u64>,
    ) -> u64 {
        let (mut src_vas, sig_vas) = {
            let ga = self.gpu_ar.as_ref().expect("append_gpu_ar_attn_steps called with gpu_ar=None");
            (
                [
                    ga.attn_src_va(0, attn_slot),
                    ga.attn_src_va(1, attn_slot),
                    ga.attn_src_va(2, attn_slot),
                    ga.attn_src_va(3, attn_slot),
                ],
                [
                    ga.sig_va(0, GPU_AR_SIG_ATTN_OFF),
                    ga.sig_va(1, GPU_AR_SIG_ATTN_OFF),
                    ga.sig_va(2, GPU_AR_SIG_ATTN_OFF),
                    ga.sig_va(3, GPU_AR_SIG_ATTN_OFF),
                ],
            )
        };
        let r = self.rank;
        if let Some(self_vram) = local_self_va {
            // Read THIS rank's own partial from 900 GB/s local HBM2 VRAM instead of PCIe sysmem (-25% PCIe reads!)
            src_vas[r] = self_vram;
        }
        self.cmd.push_sys_membar();
        self.cmd.push_sem_release(sig_vas[r], attn_seq);
        for p in 0..4usize {
            if p != r {
                self.cmd.push_sem_acquire_geq(sig_vas[p], attn_seq);
            }
        }
        self.cmd.push_invalidate_l1();

        if is_bf16 {
            let dst_va = if local_self_va == Some(self.sc.o_f16) {
                self.sc.q_f16
            } else {
                self.sc.o_f16
            };
            let n_vec4 = (n_elems / 8) as u32;
            let k_r4 = self.kb.p2p_bf16_reduce4.clone();
            let mut pr = Vec::with_capacity(44);
            pu64(&mut pr, dst_va);
            for va in src_vas {
                pu64(&mut pr, va);
            }
            pu32(&mut pr, n_vec4);
            self.cmd.push(&k_r4, (((n_vec4 + 255) / 256) as u32, 1, 1), pr, false);
            dst_va
        } else {
            let dst_va = if local_self_va == Some(self.sc.sub_f32) {
                self.sc.q_f32
            } else {
                self.sc.sub_f32
            };
            let n_vec4 = (n_elems / 4) as u32;
            let k_r4 = self.kb.gpu_ar_f32_reduce4.clone();
            let mut pr = Vec::with_capacity(44);
            pu64(&mut pr, dst_va);
            for va in src_vas {
                pu64(&mut pr, va);
            }
            pu32(&mut pr, n_vec4);
            self.cmd.push(&k_r4, (((n_vec4 + 255) / 256) as u32, 1, 1), pr, false);
            dst_va
        }
    }

    /// PR #36 Pillar 2: Zero-Host GPU-Resident 2-Stage Hierarchical `BinnedAcc16` + CPU-as-5th-Rank AllReduce!
    /// Producer (`exact_moe_p4_dn_reduce_b16_hmma`) ALREADY wrote `BinnedAcc16` into `gpu_ar.moe_gpu_va(rank, moe_slot)`.
    /// Appends the entire hierarchical reduction directly into `self.cmd` BEFORE `kick_async`:
    /// - All 4 ranks: `SysMembar -> SemRelease(MOE_GPU_SIG)`.
    /// - Odd leaders (`R1` Node 0, `R3` Node 1): wait `(peer_even GPU + even CPU + odd CPU) -> Stage 1
    ///   (4-input exact radix-2^40) -> single cross-UPI exchange -> Stage 2 (exact 320-bit + 8-input fallback)
    ///   -> SemRelease(MOE_BCAST_SIG)`.
    /// - Even followers (`R0` Node 0, `R2` Node 1): `SemAcquireGeq(MOE_BCAST_SIG) -> InvalidateL1` and consume
    ///   NUMA-local `node_out_va(node, moe_slot)` directly in `hc_post`!
    /// **100.000% `0 ULP` BIT-EXACT** against CPU `ExactDyadicSum` + `AllReduceHub` (ZERO host AR barrier, ZERO H2D DMA!).
    pub(super) fn append_gpu_ar_moe_steps(
        &mut self,
        moe_seq: u32,
        moe_slot: usize,
        m: usize,
        out_bf16: bool,
    ) -> u64 {
        let r = self.rank;
        let node = r / 2;
        let is_leader = (r & 1) == 1;
        let ga = self.gpu_ar.as_ref().expect("append_gpu_ar_moe_steps called with gpu_ar=None");
        let my_gpu_sig = ga.sig_va(r, GPU_AR_SIG_MOE_GPU_OFF);
        let out_va = ga.node_out_va(node, moe_slot);

        let leader_cfg = if is_leader {
            let peer_even = r ^ 1;
            let other_leader = r ^ 2;
            Some((
                ga.sig_va(peer_even, GPU_AR_SIG_MOE_GPU_OFF),
                ga.sig_va(peer_even, GPU_AR_SIG_MOE_CPU_OFF),
                ga.sig_va(r, GPU_AR_SIG_MOE_CPU_OFF),
                ga.moe_gpu_va(peer_even, moe_slot),
                ga.moe_gpu_va(r, moe_slot),
                ga.moe_cpu_va(peer_even, moe_slot),
                ga.moe_cpu_va(r, moe_slot),
                ga.sig_va(peer_even, GPU_AR_SIG_MOE_CPU_MASK_OFF),
                ga.sig_va(r, GPU_AR_SIG_MOE_CPU_MASK_OFF),
                ga.node_pre_va(node, moe_slot),
                ga.node_fb_va(node, moe_slot),
                ga.sig_va(r, GPU_AR_SIG_MOE_STAGE1_OFF),
                ga.sig_va(other_leader, GPU_AR_SIG_MOE_STAGE1_OFF),
                ga.node_pre_va(0, moe_slot),
                ga.node_pre_va(1, moe_slot),
                ga.node_fb_va(0, moe_slot),
                ga.node_fb_va(1, moe_slot),
                ga.raw_desc_va(node, moe_slot),
                ga.sig_va(r, GPU_AR_SIG_MOE_BCAST_OFF),
            ))
        } else {
            None
        };
        let follower_bcast_sig = if !is_leader {
            ga.sig_va(r | 1, GPU_AR_SIG_MOE_BCAST_OFF)
        } else {
            0
        };

        self.cmd.push_sys_membar();
        self.cmd.push_sem_release(my_gpu_sig, moe_seq);

        if let Some((
            peer_gpu_sig,
            even_cpu_sig,
            odd_cpu_sig,
            g0_va,
            g1_va,
            c0_va,
            c1_va,
            m0_va,
            m1_va,
            pre_loc_va,
            fb_loc_va,
            my_s1_sig,
            other_s1_sig,
            pre0_va,
            pre1_va,
            fb0_va,
            fb1_va,
            raw_desc_va,
            my_bcast_sig,
        )) = leader_cfg
        {
            self.cmd.push_sem_acquire_geq(peer_gpu_sig, moe_seq);
            self.cmd.push_sem_acquire_geq(even_cpu_sig, moe_seq);
            self.cmd.push_sem_acquire_geq(odd_cpu_sig, moe_seq);
            self.cmd.push_invalidate_l1();

            let k_s1 = self.kb.gpu_ar_binned16_stage1.clone();
            let mut ps1 = Vec::with_capacity(68);
            pu64(&mut ps1, g0_va);
            pu64(&mut ps1, g1_va);
            pu64(&mut ps1, c0_va);
            pu64(&mut ps1, c1_va);
            pu64(&mut ps1, m0_va);
            pu64(&mut ps1, m1_va);
            pu64(&mut ps1, pre_loc_va);
            pu64(&mut ps1, fb_loc_va);
            pu32(&mut ps1, HIDDEN_DIM as u32);
            self.cmd.push(&k_s1, ((HIDDEN_DIM / 256) as u32, m as u16, 1), ps1, false);

            self.cmd.push_sys_membar();
            self.cmd.push_sem_release(my_s1_sig, moe_seq);
            self.cmd.push_sem_acquire_geq(other_s1_sig, moe_seq);
            self.cmd.push_invalidate_l1();

            let k_s2 = if out_bf16 {
                self.kb.gpu_ar_binned16_stage2_bf16.clone()
            } else {
                self.kb.gpu_ar_binned16_stage2_f32.clone()
            };
            let mut ps2 = Vec::with_capacity(52);
            pu64(&mut ps2, pre0_va);
            pu64(&mut ps2, pre1_va);
            pu64(&mut ps2, fb0_va);
            pu64(&mut ps2, fb1_va);
            pu64(&mut ps2, out_va);
            pu64(&mut ps2, raw_desc_va);
            pu32(&mut ps2, HIDDEN_DIM as u32);
            self.cmd.push(&k_s2, ((HIDDEN_DIM / 256) as u32, m as u16, 1), ps2, false);

            self.cmd.push_sys_membar();
            self.cmd.push_sem_release(my_bcast_sig, moe_seq);
        } else {
            self.cmd.push_sem_acquire_geq(follower_bcast_sig, moe_seq);
            self.cmd.push_invalidate_l1();
        }
        out_va
    }

    /// PR #44 Pillar 1: **Early Reduction + Zero-Host `Bfp64I32` (`4 B/elem`) MoE AllReduce!**
    /// Producer (`exact_moe_p4_dn_reduce_b16_hmma`) ALREADY wrote `BinnedAcc16` into `gpu_ar.moe_gpu_va(rank, moe_slot)`.
    /// Key improvements over PR #36 `16 B` `BinnedAcc16`:
    /// 1. Every GPU immediately encodes `BinnedAcc16 -> Bfp64I32` (`4.03 B/elem`, `3.97×` less PCIe/UPI payload!).
    /// 2. **Early Reduction (Stage 1 — GPU-only, ZERO CPU wait!):** Odd leaders (`R1`, `R3`) wait ONLY on
    ///    `peer_even MOE_GPU_SIG` and reduce `(g0 + g1)` / `(g2 + g3)` **in parallel with ongoing Xeon CPU cold MoE**!
    /// 3. **Zero-Host Finalize (Stage 2):** Leaders wait for `other_leader MOE_STAGE1_SIG` + all 4 `MOE_CPU_SIG`,
    ///    merge `[node0_gpu, node1_gpu, cpu0..3]` via exact 320-bit interval certification, and pull `16 B`
    ///    `BinnedAcc16` ONLY on escaped lanes (`~10^-5`). **100.000% `0 ULP` BIT-EXACT!**
    pub(super) fn append_gpu_ar_bfp64_early_moe_steps(
        &mut self,
        moe_seq: u32,
        moe_slot: usize,
        m: usize,
        out_bf16: bool,
    ) -> u64 {
        let r = self.rank;
        let node = r / 2;
        let is_leader = (r & 1) == 1;
        let ga = self.gpu_ar.as_ref().expect("append_gpu_ar_bfp64_early_moe_steps called with gpu_ar=None");
        let my_b16_va = ga.moe_gpu_va(r, moe_slot);
        let my_bfp_w = ga.moe_gpu_bfp_words_va(r, moe_slot);
        let my_bfp_e = ga.moe_gpu_bfp_exps_va(r, moe_slot);
        let my_gpu_sig = ga.sig_va(r, GPU_AR_SIG_MOE_GPU_OFF);
        let out_va = ga.node_out_va(node, moe_slot);

        let leader_cfg = if is_leader {
            let peer_even = r ^ 1;
            let other_leader = r ^ 2;
            Some((
                ga.sig_va(peer_even, GPU_AR_SIG_MOE_GPU_OFF),
                ga.moe_gpu_bfp_words_va(peer_even, moe_slot),
                ga.moe_gpu_bfp_exps_va(peer_even, moe_slot),
                ga.moe_gpu_bfp_words_va(r, moe_slot),
                ga.moe_gpu_bfp_exps_va(r, moe_slot),
                ga.node_pre_bfp_words_va(node, moe_slot),
                ga.node_pre_bfp_exps_va(node, moe_slot),
                ga.node_fb_va(node, moe_slot),
                ga.sig_va(r, GPU_AR_SIG_MOE_STAGE1_OFF),
                ga.sig_va(other_leader, GPU_AR_SIG_MOE_STAGE1_OFF),
                [
                    ga.sig_va(0, GPU_AR_SIG_MOE_CPU_OFF),
                    ga.sig_va(1, GPU_AR_SIG_MOE_CPU_OFF),
                    ga.sig_va(2, GPU_AR_SIG_MOE_CPU_OFF),
                    ga.sig_va(3, GPU_AR_SIG_MOE_CPU_OFF),
                ],
                ga.bfp_desc_va(node, moe_slot),
                ga.node_fb_va(0, moe_slot),
                ga.node_fb_va(1, moe_slot),
                ga.raw_desc_va(node, moe_slot),
                ga.sig_va(r, GPU_AR_SIG_MOE_BCAST_OFF),
            ))
        } else {
            None
        };
        let follower_bcast_sig = if !is_leader {
            ga.sig_va(r | 1, GPU_AR_SIG_MOE_BCAST_OFF)
        } else {
            0
        };

        // 0. Encode THIS rank's `BinnedAcc16 -> Bfp64I32` (`4 B/elem` words + `2 B/64` exps)
        let k_enc = self.kb.bfp64_encode_from_binned16.clone();
        let mut pe = Vec::with_capacity(28);
        pu64(&mut pe, my_b16_va);
        pu64(&mut pe, my_bfp_w);
        pu64(&mut pe, my_bfp_e);
        pu32(&mut pe, HIDDEN_DIM as u32);
        self.cmd.push(&k_enc, ((HIDDEN_DIM / 64) as u32, m as u16, 1), pe, true);

        self.cmd.push_sys_membar();
        self.cmd.push_sem_release(my_gpu_sig, moe_seq);

        if let Some((
            peer_gpu_sig,
            g0_w,
            g0_e,
            g1_w,
            g1_e,
            pre_w,
            pre_e,
            fb_loc,
            my_s1_sig,
            other_s1_sig,
            cpu_sigs,
            bfp_desc,
            fb0_va,
            fb1_va,
            raw_desc,
            my_bcast_sig,
        )) = leader_cfg
        {
            // 1. EARLY REDUCTION (Stage 1 — GPU-only, ZERO wait for CPU cold MoE!)
            self.cmd.push_sem_acquire_geq(peer_gpu_sig, moe_seq);
            self.cmd.push_invalidate_l1();

            let k_s1 = self.kb.gpu_ar_bfp64_early_stage1.clone();
            let mut ps1 = Vec::with_capacity(60);
            pu64(&mut ps1, g0_w);
            pu64(&mut ps1, g0_e);
            pu64(&mut ps1, g1_w);
            pu64(&mut ps1, g1_e);
            pu64(&mut ps1, pre_w);
            pu64(&mut ps1, pre_e);
            pu64(&mut ps1, fb_loc);
            pu32(&mut ps1, HIDDEN_DIM as u32);
            self.cmd.push(&k_s1, ((HIDDEN_DIM / 64) as u32, m as u16, 1), ps1, false);

            self.cmd.push_sys_membar();
            self.cmd.push_sem_release(my_s1_sig, moe_seq);

            // 2. ZERO-HOST FINALIZE (Stage 2 — wait for remote GPU Stage 1 + all 4 CPU signals)
            self.cmd.push_sem_acquire_geq(other_s1_sig, moe_seq);
            for csig in cpu_sigs {
                self.cmd.push_sem_acquire_geq(csig, moe_seq);
            }
            self.cmd.push_invalidate_l1();

            let k_s2 = if out_bf16 {
                self.kb.gpu_ar_bfp64_finalize_bf16.clone()
            } else {
                self.kb.gpu_ar_bfp64_finalize_f32.clone()
            };
            let mut ps2 = Vec::with_capacity(44);
            pu64(&mut ps2, bfp_desc);
            pu64(&mut ps2, fb0_va);
            pu64(&mut ps2, fb1_va);
            pu64(&mut ps2, out_va);
            pu64(&mut ps2, raw_desc);
            pu32(&mut ps2, HIDDEN_DIM as u32);
            self.cmd.push(&k_s2, ((HIDDEN_DIM / 64) as u32, m as u16, 1), ps2, false);

            self.cmd.push_sys_membar();
            self.cmd.push_sem_release(my_bcast_sig, moe_seq);
        } else {
            self.cmd.push_sem_acquire_geq(follower_bcast_sig, moe_seq);
            self.cmd.push_invalidate_l1();
        }
        out_va
    }

    /// 3-stage full-duplex Dual-CE in-place BF16 AllReduce for `[c_off..c_off+c_m]` of `pf_fout`:
    /// `COPY2 D2H(s+1) || CPU 2-Stage NUMA BF16 AR(s) || COPY3 H2D(s-1)` in `step_a12` (`128`-tok) DDIO slices!
    /// Overwrites `pf_fout[c_off..c_off+c_m]` in-place AFTER each slice's D2H completes (0 extra VRAM, 100% hidden in A1.1!).
    pub(super) fn run_a1_ar_inplace(&mut self, pf_fout: u64, c_off: usize, c_m: usize, step_a12: usize) -> Result<(), String> {
        if c_m == 0 {
            return Ok(());
        }
        let n_slices = (c_m + step_a12 - 1) / step_a12;
        let m0 = c_m.min(step_a12);
        let mut pending_d2h: Option<u32> = Some(self.dev.dma_copy_async(
            self.ar_out_va,
            pf_fout + (c_off * HIDDEN_DIM * 2) as u64,
            m0 * HIDDEN_DIM * 2,
        ));
        let mut pending_h2d: Option<u32> = None;
        for s in 0..n_slices {
            let s_off = c_off + s * step_a12;
            let m_s = (c_off + c_m - s_off).min(step_a12);
            let byte_off = (s & 1) * AR_PING_STRIDE;
            if let Some(d) = pending_d2h.take() {
                self.dev.dma_wait(d)?;
            }
            if s + 1 < n_slices {
                let n_off = c_off + (s + 1) * step_a12;
                let m_n = (c_off + c_m - n_off).min(step_a12);
                let n_byte_off = ((s + 1) & 1) * AR_PING_STRIDE;
                pending_d2h = Some(self.dev.dma_copy_async(
                    self.ar_out_va + n_byte_off as u64,
                    pf_fout + (n_off * HIDDEN_DIM * 2) as u64,
                    m_n * HIDDEN_DIM * 2,
                ));
            }
            self.ar_sum_bf16_offset(byte_off, m_s * HIDDEN_DIM);
            if let Some(h) = pending_h2d.take() {
                self.dev.dma2_wait(h)?;
            }
            pending_h2d = Some(self.dev.dma_copy_async_ch2(
                pf_fout + (s_off * HIDDEN_DIM * 2) as u64,
                self.ar_in_va + byte_off as u64,
                m_s * HIDDEN_DIM * 2,
            ));
        }
        if let Some(h) = pending_h2d.take() {
            self.dev.dma2_wait(h)?;
        }
        Ok(())
    }

    /// 3-stage full-duplex Dual-CE in-place BF16 Phase C AllReduce + AVX-512 CPU cold-MoE delta merge
    /// for `[c_off..c_off+c_m]` of `pf_fnorm`: runs 100% concurrently inside layer `l+1`'s `Phase A1.1`!
    pub(super) fn run_phase_c_ar_inplace(
        &mut self,
        pf_fnorm: u64,
        c_off: usize,
        c_m: usize,
        step_c: usize,
        cpu_uniq_toks: &[u32],
        cpu_delta: &[f32],
        cpu_cursor: &mut usize,
    ) -> Result<(), String> {
        if c_m == 0 {
            return Ok(());
        }
        let n_slices = (c_m + step_c - 1) / step_c;
        let m0 = c_m.min(step_c);
        let mut pending_d2h: Option<u32> = Some(self.dev.dma_copy_async(
            self.ar_out_va,
            pf_fnorm + (c_off * HIDDEN_DIM * 2) as u64,
            m0 * HIDDEN_DIM * 2,
        ));
        let mut pending_h2d: Option<u32> = None;
        for s in 0..n_slices {
            let s_off = c_off + s * step_c;
            let m_s = (c_off + c_m - s_off).min(step_c);
            let byte_off = (s & 1) * AR_PING_STRIDE;
            if let Some(d) = pending_d2h.take() {
                self.dev.dma_wait(d)?;
            }
            if s + 1 < n_slices {
                let n_off = c_off + (s + 1) * step_c;
                let m_n = (c_off + c_m - n_off).min(step_c);
                let n_byte_off = ((s + 1) & 1) * AR_PING_STRIDE;
                pending_d2h = Some(self.dev.dma_copy_async(
                    self.ar_out_va + n_byte_off as u64,
                    pf_fnorm + (n_off * HIDDEN_DIM * 2) as u64,
                    m_n * HIDDEN_DIM * 2,
                ));
            }
            let hi_tok = (s_off + m_s) as u32;
            let cpu_start = *cpu_cursor;
            while *cpu_cursor < cpu_uniq_toks.len() && cpu_uniq_toks[*cpu_cursor] < hi_tok {
                *cpu_cursor += 1;
            }
            let cpu_cnt = *cpu_cursor - cpu_start;
            if cpu_cnt > 0 {
                let out_addr = (self.dev.buf(self.ar_out_id).cpu_ptr as usize) + byte_off;
                let tok_addr = cpu_uniq_toks.as_ptr() as usize;
                let del_addr = cpu_delta.as_ptr() as usize;
                let apply_range = |lo: usize, hi: usize| {
                    for rel in lo..hi {
                        let ci = cpu_start + rel;
                        let local_r = unsafe { (*(tok_addr as *const u32).add(ci) as usize) - s_off };
                        unsafe {
                            dyalith_cpu::cpu_moe_avx512::add_f32_to_bf16_inplace_avx512(
                                (out_addr as *mut u16).add(local_r * HIDDEN_DIM),
                                (del_addr as *const f32).add(ci * HIDDEN_DIM),
                                HIDDEN_DIM,
                            );
                        }
                    }
                };
                if cpu_cnt <= 8 {
                    apply_range(0, cpu_cnt);
                } else {
                    self.cpu_pool.parallel_for_numa(self.rank, Some(self.numa_node), cpu_cnt, 8, apply_range);
                }
            }
            self.ar_sum_bf16_offset(byte_off, m_s * HIDDEN_DIM);
            if let Some(h) = pending_h2d.take() {
                self.dev.dma2_wait(h)?;
            }
            pending_h2d = Some(self.dev.dma_copy_async_ch2(
                pf_fnorm + (s_off * HIDDEN_DIM * 2) as u64,
                self.ar_in_va + byte_off as u64,
                m_s * HIDDEN_DIM * 2,
            ));
        }
        if let Some(h) = pending_h2d.take() {
            self.dev.dma2_wait(h)?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn has_any_ablate(&self, scalar_scale: Option<f32>) -> bool {
        if self.ablation.is_none() {
            return false;
        }
        if !self.active_ablate_row_scales.is_empty() {
            return self.active_ablate_row_scales.iter().any(|&s| s.abs() > 1e-6);
        }
        scalar_scale.map_or(false, |s| s.abs() > 1e-6)
    }

    #[inline]
    pub(super) fn apply_ablation_inplace_on_ar_in(&self, m: usize, ablate_scale: Option<f32>) {
        let Some(ref ab) = self.ablation else {
            return;
        };
        let len = m * HIDDEN_DIM;
        if self.active_ablate_row_scales.len() == m {
            if self.active_ablate_row_scales.iter().any(|&s| s.abs() > 1e-6) {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(self.dev.buf(self.ar_in_id).cpu_ptr as *mut f32, len)
                };
                for (ri, &sc) in self.active_ablate_row_scales.iter().enumerate() {
                    if sc.abs() > 1e-6 {
                        ab.apply_rows_inplace(
                            &mut dst[ri * HIDDEN_DIM..(ri + 1) * HIDDEN_DIM],
                            1,
                            sc,
                        );
                    }
                }
            }
        } else if let Some(scale) = ablate_scale {
            if scale.abs() > 1e-6 {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(self.dev.buf(self.ar_in_id).cpu_ptr as *mut f32, len)
                };
                ab.apply_rows_inplace(dst, m, scale);
            }
        }
    }

    #[inline]
    pub(super) fn ar_sum_ablate(&mut self, len: usize, m: usize, ablate_scale: Option<f32>) {
        self.ar_sum(len);
        if len == m * HIDDEN_DIM {
            self.apply_ablation_inplace_on_ar_in(m, ablate_scale);
        }
    }

    #[inline]
    pub(super) fn layer_focus_active(&self, layer_id: usize) -> bool {
        let Some(ref fv) = self.focus else {
            return false;
        };
        if !fv.has_layer(layer_id) {
            return false;
        }
        if !self.active_focus_row_scales.is_empty() {
            return self.active_focus_row_scales.iter().any(|&s| s.abs() > 1e-6);
        }
        self.active_focus_scale.map_or(false, |s| s.abs() > 1e-6)
    }

    /// PR #52 Pillar 2 (`CounterSteer`): Returns `true` ONLY for encoder layers (`0..20`) during
    /// prefill chunks containing at least one `SPAN_TOOL` token when `shield_countersteer_scale > 0`.
    /// Always `false` on decode tokens (`SPAN_ASSISTANT`/`SPAN_THINK`), clean prompts, or default
    /// `scale == 0.0` — preserving `Zero-Host GPU-AR` and `0 ULP` parity!
    #[inline]
    pub(super) fn layer_countersteer_active_for_range(
        &self,
        layer_id: usize,
        start_pos: usize,
        m: usize,
    ) -> bool {
        if m == 0
            || layer_id >= dyalith_kv::kv_store::CED_DECODER_START_LAYER
            || self.shield_countersteer_scale <= 1e-6
        {
            return false;
        }
        let Some(ref cs) = self.shield_countersteer else {
            return false;
        };
        if !cs.has_layer(layer_id) {
            return false;
        }
        let prov = &self.slots[self.active_slot].provenance;
        if !prov.has_tool_tokens() {
            return false;
        }
        (start_pos..start_pos + m).any(|p| prov.is_tool_tok(p))
    }

    /// PR #52 Pillar 2 (`CounterSteer`): Orthogonally suppress `h <- h - beta * (h · u) * u`
    /// in-place on FP32 `ar_in_id` strictly for `SPAN_TOOL` rows in `[start_pos .. start_pos + m]`.
    /// Non-tool rows get `scale = 0.0` (`0 ULP` bit-exact invariance!).
    #[inline]
    pub(super) fn apply_countersteer_inplace_on_ar_in(
        &self,
        layer_id: usize,
        start_pos: usize,
        m: usize,
    ) {
        if !self.layer_countersteer_active_for_range(layer_id, start_pos, m) {
            return;
        }
        let Some(ref cs) = self.shield_countersteer else {
            return;
        };
        let prov = &self.slots[self.active_slot].provenance;
        let beta = self.shield_countersteer_scale;
        let mut row_scales = vec![0.0f32; m];
        let mut any = false;
        for ri in 0..m {
            if prov.is_tool_tok(start_pos + ri) {
                row_scales[ri] = beta;
                any = true;
            }
        }
        if any {
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.dev.buf(self.ar_in_id).cpu_ptr as *mut f32,
                    m * HIDDEN_DIM,
                )
            };
            cs.suppress_layer_rows_per_row(layer_id, dst, &row_scales);
        }
    }

    #[inline]
    pub(super) fn ar_sum_ablate_focus(
        &mut self,
        len: usize,
        m: usize,
        ablate_scale: Option<f32>,
        focus_layer: Option<usize>,
    ) {
        self.ar_sum_ablate(len, m, ablate_scale);
        if let (Some(ref fv), Some(l_id)) = (&self.focus, focus_layer) {
            if len == m * HIDDEN_DIM && fv.has_layer(l_id) {
                if self.active_focus_row_scales.len() == m {
                    if self.active_focus_row_scales.iter().any(|&s| s.abs() > 1e-6) {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.dev.buf(self.ar_in_id).cpu_ptr as *mut f32,
                                len,
                            )
                        };
                        fv.apply_layer_rows_per_row(l_id, dst, &self.active_focus_row_scales);
                    }
                } else if let Some(scale) = self.active_focus_scale {
                    if scale.abs() > 1e-6 {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.dev.buf(self.ar_in_id).cpu_ptr as *mut f32,
                                len,
                            )
                        };
                        fv.apply_layer_rows_inplace(l_id, dst, m, scale);
                    }
                }
            }
        }
    }
}
