use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use dyalith_runtime::multi_volta::{
    EXP_IQ2_W_BYTES, EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES, VramExpertPool,
    download_vram_chunked, upload_vram_chunked,
};
use dyalith_config::maya_config::SamplingParams;
use dyalith_cpu::cpu_moe_avx512::{CpuExact2BitJob, CpuExpertJob, CpuIq2ExpertJob};
use dyalith_exact_moe::exact_moe::{BinnedAcc16, exact_sum_binned16_fast_to_f32_rne};
use dyalith_kv::kv_store::{
    CED_DECODER_START_LAYER, CED_DECODER_TAIL_MIN, HEAD_DIM, INDEX_HEAD_DIM, INDEX_TOPK, KvStore,
    WINDOW_SIZE, build_window_topk_idxs_ring, layer_compress_ratio, layer_kv_source_idx,
};
use dyalith_sampling::sampling::{
    Rng64, ShardSampleResult, ShardTopK64Summary, VOCAB_SHARD_RECORD_U32S, compact_penalty_history,
    parse_shard_topk64_record, sample_from_logits, sample_from_shards, sample_from_tail_logits,
};
use dyalith_tokenizer::ds4_tokenizer::{ENGRAM_HASH_COLS, ENGRAM_HEAD_DIM, EOS_TOKEN_ID, EOT_TOKEN_ID};
use dyalith_formats::safetensors::SafeTensorsSet;

use crate::engram_par::lookup_engram_embed_f16_parallel;
use super::{ExpertPoolKind, OwnedSocketCpuMoeGuard, RankCtx};
use super::super::constants::{
    ds4_engram_max, ds4_engram_shard, ds4_group_shard, ds4_head_shard, ds4_index_head_shard,
    ds4_sh_inter_shard, ds4_vocab_shard,
    AR_PING_STRIDE, CTRL_COMP_POS_OFF, DECODE_MAX_M, HC_MULT, HIDDEN_DIM, MAX_BATCH_M, MOE_INTER,
    N_INDEX_HEADS, N_ROUTED_EXPERTS, O_LORA_RANK, PF_MOE_MAX_BATCH, PF_MULTI_MAX_C,
    PF_ROUTER_RW_DELTA, Q_LORA_RANK, ROUTER_SYSMEM_OFF, TOP_K,
};
use super::super::planners::{
    OBS23_WARM_DELTA_MIN_TOKENS, hc_split_chunk_bound, plan_tail_borrowed_prefill,
    plan_warm_delta_cpu_pcie_split, plan_wayb_indexer_batch_cm, resolve_effective_pf_max_c,
    resolve_pr38_warm_delta_flags, resolve_prefill_2bit_schedule_v2,
    validate_topk_indices_bounds_ring,
};
use super::super::scratch::{PrefillBufGpu, TqShardedIndexGpu};
use super::super::spec_tree::select_topk_bf16_hist;
use super::super::weight_loader::{
    embed_row_to_bf16_bytes, f32_bytes, i32_bytes, pf32, pu32, pu64, u16_bytes, u32_bytes,
};

impl RankCtx {
    /// Exact 3-tier silicon-optimal Direct-Acc `IQ2_XXS` `HMMA.884` dispatch:
    /// - `M = 64, 128`: `64x64` (`4` CTAs/SM -> `72..160` CTAs across 80 SMs!)
    /// - `M = 256, 384` (and `W2 M >= 512`): `128x64` (`2` CTAs/SM -> `72..320` CTAs!)
    /// - `M >= 512, N == 2304`: `128x128` (`256` HMMAs/K32 = peak Tensor Core TF!)
    #[allow(clippy::too_many_arguments)]
    fn push_iq2_hmma(&mut self, m_pad: usize, x: u64, w: u64, y: u64, n: u32, k: u32, wb: bool) {
        let mut p = Vec::with_capacity(52);
        pu64(&mut p, x);
        pu64(&mut p, w);
        pu64(&mut p, self.kb.iq2_lut_va);
        pu64(&mut p, y);
        pu32(&mut p, n);
        pu32(&mut p, k);
        pf32(&mut p, 1.0);
        pf32(&mut p, 0.0);
        pu32(&mut p, m_pad as u32);
        if m_pad >= 512 && m_pad % 128 == 0 && n == 2304 {
            let k_cl = self.kb.iq2_hmma128x128.clone();
            self.cmd.push(&k_cl, (n / 128, (m_pad / 128) as u16, 1), p, wb);
        } else if m_pad >= 256 && m_pad % 128 == 0 && n % 64 == 0 {
            let k_cl = self.kb.iq2_hmma128x64.clone();
            self.cmd.push(&k_cl, (n / 64, (m_pad / 128) as u16, 1), p, wb);
        } else {
            let k_cl = self.kb.iq2_hmma64.clone();
            self.cmd.push(&k_cl, (n / 64, (m_pad / 64) as u16, 1), p, wb);
        }
    }

    /// Push `mxfp4_hmma_128x128x32`, `128x64x32`, or `64x64x32` for Expert-Grouped Super-Chunk Prefill!
    #[allow(clippy::too_many_arguments)]
    fn push_mxfp4_hmma(&mut self, m_pad: usize, x: u64, w: u64, s: u64, y: u64, n: u32, k: u32, wb: bool) {
        let mut p = Vec::with_capacity(52);
        pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
        pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, 1.0); pf32(&mut p, 0.0); pu32(&mut p, m_pad as u32);
        if m_pad >= 512 && m_pad % 128 == 0 && n == 2304 {
            let k_cl = self.kb.mxfp4_hmma128x128.clone();
            self.cmd.push(&k_cl, (n / 128, (m_pad / 128) as u16, 1), p, wb);
        } else if m_pad >= 128 && m_pad % 128 == 0 {
            let k_cl = self.kb.mxfp4_hmma128.clone();
            self.cmd.push(&k_cl, (n / 64, (m_pad / 128) as u16, 1), p, wb);
        } else {
            let k_cl = self.kb.mxfp4_hmma64.clone();
            self.cmd.push(&k_cl, (n / 64, (m_pad / 64) as u16, 1), p, wb);
        }
    }

    /// PR #24 Lossless GPU reconstruction of one `2-bit` VRAM slot -> raw MXFP4 `(tmp_w1, tmp_s1, tmp_w3, tmp_s3, tmp_w2, tmp_s2)` (`~10 us`!).
    fn push_reconstruct_2bit_expert(&mut self, slot: u32, tmp: (u64, u64, u64, u64, u64, u64)) {
        let (tmp_w1, tmp_s1, tmp_w3, tmp_s3, tmp_w2, tmp_s2) = tmp;
        let su = slot as u64;
        let (lay, w1_src, s1_src, w3_src, s3_src, w2_src, s2_src, meta_va) = {
            let p2 = self.experts.as_2bit();
            let l = p2.layout;
            (
                l,
                p2.w1_va + su * (l.w1_bytes as u64),
                p2.s1_va + su * (l.s1_bytes as u64),
                p2.w3_va + su * (l.w1_bytes as u64),
                p2.s3_va + su * (l.s1_bytes as u64),
                p2.w2_va + su * (l.w2_bytes as u64),
                p2.s2_va + su * (l.s2_bytes as u64),
                p2.slot_meta_va + su * 64,
            )
        };
        // Wave 1 (all 3 concurrent!): single-pass `W_hmma + S_hmma` -> row-major `(tmp_w, tmp_s)` (`~1.6 us`/mat)!
        let k_unp = self.kb.unpack_hmma16_to_rowmajor.clone();
        let nb1 = (HIDDEN_DIM / 32) as u32;
        let nb2 = (lay.inter_loc / 32) as u32;
        for (idx, &(w_va, s_va, w_out, s_out, nr, nb, srstr, msh)) in [
            (w1_src, s1_src, tmp_w1, tmp_s1, lay.inter_loc as u32, nb1, lay.s1_row_stride as u32, 0u32),
            (w3_src, s3_src, tmp_w3, tmp_s3, lay.inter_loc as u32, nb1, lay.s1_row_stride as u32, 8u32),
            (w2_src, s2_src, tmp_w2, tmp_s2, HIDDEN_DIM as u32, nb2, lay.s2_row_stride as u32, 16u32),
        ]
        .iter()
        .enumerate()
        {
            let mut pu = Vec::with_capacity(52);
            pu64(&mut pu, w_va);
            pu64(&mut pu, s_va);
            pu64(&mut pu, w_out);
            pu64(&mut pu, s_out);
            pu64(&mut pu, meta_va);
            pu32(&mut pu, nb);
            pu32(&mut pu, srstr);
            pu32(&mut pu, msh);
            self.cmd.push(&k_unp, ((nb + 15) / 16, (nr / 16) as u16, 1), pu, idx == 0);
        }
        // Wave 2 (after 1 WFI, all 3 concurrent!): patch RareBlock24 verbatim back into `(tmp_w, tmp_s)`!
        let k_pat = self.kb.patch_rare_blocks_mxfp4.clone();
        for (idx, &(w_out, s_out, nr, nb, moff)) in [
            (tmp_w1, tmp_s1, lay.inter_loc as u32, nb1, 0u32),
            (tmp_w3, tmp_s3, lay.inter_loc as u32, nb1, 16u32),
            (tmp_w2, tmp_s2, HIDDEN_DIM as u32, nb2, 32u32),
        ]
        .iter()
        .enumerate()
        {
            let mut pp = Vec::with_capacity(36);
            pu64(&mut pp, w_out);
            pu64(&mut pp, s_out);
            pu64(&mut pp, meta_va);
            pu32(&mut pp, nr);
            pu32(&mut pp, nb);
            pu32(&mut pp, moff);
            self.cmd.push(&k_pat, (1, 1, 1), pp, idx == 0);
        }
    }

    /// PR #27 Pillar 5: **Zero-Unpack, Zero-`pad_m=64`, Batched `W_hmma` Direct Prefill MoE**!
    ///
    /// Executes ANY slice of `(vram_slot, &[(global_tok, rw)])` experts (`1 <= toks.len() <= 64`)
    /// directly on `W_hmma + S_hmma` in `<= 160`-active-pair chunks (keeping every expert whole so its
    /// weights are read ONCE across the entire prefill chunk!), reusing `PrefillBufGpu` (`0` extra VRAM!)
    /// and accumulating exact 320-bit RNE F32 results straight into `pf_fout[global_tok, 5120]`!
    /// Eliminates `push_reconstruct_2bit_expert` (`6` launches + `9.6 MB` unpack/expert) and `pad_m = 64`
    /// waste on medium `C = 64..1,536` Hermes tool turns (`5.45 s -> ~1.2 s` TTFT!).
    #[allow(clippy::too_many_arguments)]
    fn run_2bit_direct_prefill_chunks(
        &mut self,
        experts: &[(u32, &[(u32, f32)])],
        pf_fnorm: u64,
        pf_fout: u64,
        pf_mx: u64,
        pf_mg: u64,
        pf_mu: u64,
        pf_mh: u64,
        pf_my: u64,
        pf_tmp_base: u64,
        async_last: bool,
    ) -> Result<Option<u32>, String> {
        if experts.is_empty() {
            return Ok(None);
        }
        const MAX_DIRECT_ACT: usize = 160;
        const CTRL_SLAB_OFF: u64 = 12_455_936; // after X_i8(3.28M) + sp_x(3.28M) + H_planes(2.95M) + sp_h(2.95M) + scalars(4K)
        const CTRL_SLAB_CAP: usize = 6_000_000; // < 6,344,704 B remaining in 18.8 MiB contiguous pf_tmp!

        let (lay, base_w1, base_s1, base_w3, base_s3, base_w2, base_s2, slot_meta_va) = {
            let p2 = self.experts.as_2bit();
            (p2.layout, p2.w1_va, p2.s1_va, p2.w3_va, p2.s3_va, p2.w2_va, p2.s2_va, p2.slot_meta_va)
        };
        let inter_loc = lay.inter_loc;
        let xpl_va = pf_tmp_base;                      // [160, 5120] * 4 B = 3,276,800 B (`act_split_p4_i8_f16`!)
        let spx_va = pf_tmp_base + 3_276_800;          // [160, 5120] * 4 B = 3,276,800 B (full `u_toks * K * 4`, 0 overflow!)
        let hpl_va = pf_tmp_base + 6_553_600;          // [160, 2304] * 8 B = 2,949,120 B
        let sph_va = pf_tmp_base + 9_502_720;          // [160, 2304] * 8 B = 2,949,120 B
        let qex_va = pf_tmp_base + 12_451_840;
        let scx_va = pf_tmp_base + 12_452_864;
        let qeh_va = pf_tmp_base + 12_453_888;
        let sch_va = pf_tmp_base + 12_454_912;
        let ctrl_slab_base = pf_tmp_base + CTRL_SLAB_OFF;

        // Partition experts into whole-expert chunks with `sum(toks.len()) <= MAX_DIRECT_ACT`.
        let mut chunk_spans: Vec<(usize, usize)> = Vec::new();
        let mut ci = 0usize;
        while ci < experts.len() {
            let start = ci;
            let mut sum_a = 0usize;
            while ci < experts.len() {
                let n = experts[ci].1.len();
                if sum_a > 0 && sum_a + n > MAX_DIRECT_ACT {
                    break;
                }
                sum_a += n;
                ci += 1;
                if sum_a >= MAX_DIRECT_ACT {
                    break;
                }
            }
            chunk_spans.push((start, ci));
        }

        struct BuiltChunk {
            u_toks: usize,
            n_act: usize,
            n_g1: usize,
            n_g2: usize,
            n_g4: usize,
            gtok_off: usize,
            desc_off: usize,
            sw_off: usize,
            dn_off: usize,
            kl_off: usize,
        }

        let mut ctrl_host: Vec<u8> = Vec::with_capacity(262_144);
        let mut wave_chunks: Vec<BuiltChunk> = Vec::with_capacity(32);

        let flush_wave = |ctx: &mut RankCtx,
                          ctrl_host: &mut Vec<u8>,
                          wave_chunks: &mut Vec<BuiltChunk>,
                          do_async: bool|
         -> Result<Option<u32>, String> {
            if wave_chunks.is_empty() {
                return Ok(None);
            }
            let up_len = ctrl_host.len();
            if up_len <= ctx.dev.buf(ctx.ar_out_id).size {
                ctx.dev.buf_mut(ctx.ar_out_id).as_mut_slice()[..up_len].copy_from_slice(ctrl_host);
                ctx.dev.dma_copy(ctrl_slab_base, ctx.ar_out_va, up_len)?;
            } else {
                upload_vram_chunked(&mut ctx.dev, ctx.stg_id, ctrl_slab_base, ctrl_host)?;
            }
            let k_g = ctx.kb.gather_rows_f16.clone();
            let k_s1 = ctx.kb.act_split_p4_i8_f16.clone();
            let k_w13_g1 = ctx.kb.exmoe_idp4a_w13_g1.clone();
            let k_w13_g2 = ctx.kb.exmoe_idp4a_w13_g2.clone();
            let k_w13_g4 = ctx.kb.exmoe_idp4a_w13_g4.clone();
            let k_sw = ctx.kb.exact_moe_p4_swiglu.clone();
            let k_s2 = ctx.kb.act_split_p4_bf16.clone();
            let k_w2 = ctx.kb.exact_moe_hmma_p4_w2_hmma.clone();
            let k_dn = ctx.kb.exact_moe_p4_dn_reduce_f32_add_hmma.clone();

            for ch in wave_chunks.iter() {
                let gtok_va = ctrl_slab_base + ch.gtok_off as u64;
                let desc_va = ctrl_slab_base + ch.desc_off as u64;
                let sw_va = ctrl_slab_base + ch.sw_off as u64;
                let dn_va = ctrl_slab_base + ch.dn_off as u64;
                let kl_va = ctrl_slab_base + ch.kl_off as u64;
                let n_groups = ch.n_g1 + ch.n_g2 + ch.n_g4;

                // 1) Gather `pf_fnorm[chunk_gtoks[0..u_toks], 5120] -> pf_mx[0..u_toks, 5120]`
                let mut pg = Vec::with_capacity(32);
                pu64(&mut pg, pf_fnorm); pu64(&mut pg, pf_mx); pu64(&mut pg, gtok_va);
                pu32(&mut pg, (HIDDEN_DIM / 8) as u32); pu32(&mut pg, ch.u_toks as u32);
                ctx.cmd.push(&k_g, (((HIDDEN_DIM / 8) + 255) as u32 / 256, ch.u_toks as u16, 1), pg, true);

                // 2) `act_split_p4_i8_f16`: `pf_mx -> xpl_va` (4-plane balanced i8 + exact `spx_va` hi-list!)
                let mut ps1 = Vec::with_capacity(56);
                pu64(&mut ps1, pf_mx); pu64(&mut ps1, xpl_va);
                pu64(&mut ps1, qex_va); pu64(&mut ps1, scx_va); pu64(&mut ps1, spx_va);
                pu32(&mut ps1, HIDDEN_DIM as u32); pu32(&mut ps1, HIDDEN_DIM as u32); pu32(&mut ps1, HIDDEN_DIM as u32);
                ctx.cmd.push(&k_s1, (ch.u_toks as u32, 1, 1), ps1, true);

                // 3) Zero-SMEM `EXMOE-IDP4A W13` (`g1/g2/g4` concurrent, 100% integer-exact across all K=5120 & faster than W13 HMMA!)
                let g2_va = desc_va + (ch.n_g1 * 256) as u64;
                let g4_va = desc_va + ((ch.n_g1 + ch.n_g2) * 256) as u64;
                let mut w13_first = true;
                for &(n_b, d_va, ref kb_k) in &[
                    (ch.n_g1, desc_va, &k_w13_g1),
                    (ch.n_g2, g2_va, &k_w13_g2),
                    (ch.n_g4, g4_va, &k_w13_g4),
                ] {
                    if n_b == 0 { continue; }
                    let mut pw13 = Vec::with_capacity(108);
                    pu64(&mut pw13, xpl_va);
                    pu64(&mut pw13, base_w1); pu64(&mut pw13, base_s1);
                    pu64(&mut pw13, base_w3); pu64(&mut pw13, base_s3);
                    pu64(&mut pw13, pf_mg); pu64(&mut pw13, pf_mu);
                    pu64(&mut pw13, d_va);
                    pu32(&mut pw13, inter_loc as u32); pu32(&mut pw13, HIDDEN_DIM as u32);
                    pu32(&mut pw13, lay.w1_bytes as u32); pu32(&mut pw13, lay.s1_bytes as u32);
                    pu32(&mut pw13, lay.s1_row_stride as u32); pu32(&mut pw13, HIDDEN_DIM as u32);
                    pu64(&mut pw13, scx_va); pu64(&mut pw13, spx_va);
                    pu32(&mut pw13, HIDDEN_DIM as u32);
                    ctx.cmd.push(kb_k, ((inter_loc / 16) as u32, n_b as u16, 2), pw13, w13_first);
                    w13_first = false;
                }

                // 4) Exact `P = 4` `SwiGLU` + RareBlock24 -> `pf_mh` (BF16)
                let mut psw = Vec::with_capacity(80);
                pu64(&mut psw, pf_mg); pu64(&mut psw, pf_mu);
                pu64(&mut psw, pf_mx); pu64(&mut psw, qex_va);
                pu64(&mut psw, pf_mh); pu64(&mut psw, ctx.kb.silu_lut_va);
                pu64(&mut psw, sw_va); pu64(&mut psw, slot_meta_va);
                pu32(&mut psw, inter_loc as u32); pu32(&mut psw, HIDDEN_DIM as u32);
                pf32(&mut psw, 10.0); pf32(&mut psw, -10.0);
                ctx.cmd.push(&k_sw, (((inter_loc + 63) / 64) as u32, ch.n_act as u16, 1), psw, true);

                // 5) `act_split_p4_bf16`: `pf_mh -> hpl_va`
                let mut ps2 = Vec::with_capacity(56);
                pu64(&mut ps2, pf_mh); pu64(&mut ps2, hpl_va);
                pu64(&mut ps2, qeh_va); pu64(&mut ps2, sch_va); pu64(&mut ps2, sph_va);
                pu32(&mut ps2, inter_loc as u32); pu32(&mut ps2, inter_loc as u32); pu32(&mut ps2, inter_loc as u32);
                ctx.cmd.push(&k_s2, (ch.n_act as u32, 1, 1), ps2, true);

                // 6) `W2` coalesced `HMMA.884` on `W_hmma + S_hmma` (ZERO unpack, 1 launch across all `g1+g2+g4`!)
                let mut pw2 = Vec::with_capacity(64);
                pu64(&mut pw2, hpl_va);
                pu64(&mut pw2, base_w2); pu64(&mut pw2, base_s2);
                pu64(&mut pw2, pf_my); pu64(&mut pw2, desc_va);
                pu32(&mut pw2, HIDDEN_DIM as u32); pu32(&mut pw2, inter_loc as u32);
                pu32(&mut pw2, lay.w2_bytes as u32); pu32(&mut pw2, lay.s2_bytes as u32);
                pu32(&mut pw2, lay.s2_row_stride as u32); pu32(&mut pw2, inter_loc as u32);
                ctx.cmd.push(&k_w2, ((HIDDEN_DIM / 32) as u32, n_groups as u16, 1), pw2, true);

                // 7) Exact 320-bit RNE F32 scatter-add directly into `pf_fout[global_tok[ui], 5120]`!
                let mut pdn = Vec::with_capacity(136);
                pu64(&mut pdn, pf_fout); pu64(&mut pdn, pf_my);
                pu64(&mut pdn, base_w2); pu64(&mut pdn, base_s2);
                pu64(&mut pdn, pf_mh); pu64(&mut pdn, qeh_va);
                pu64(&mut pdn, sch_va); pu64(&mut pdn, sph_va);
                pu64(&mut pdn, dn_va); pu64(&mut pdn, kl_va);
                pu64(&mut pdn, slot_meta_va); pu64(&mut pdn, pf_fout);
                pu32(&mut pdn, HIDDEN_DIM as u32); pu32(&mut pdn, inter_loc as u32);
                pu32(&mut pdn, TOP_K as u32);
                pu32(&mut pdn, lay.w2_bytes as u32); pu32(&mut pdn, lay.s2_bytes as u32);
                pu32(&mut pdn, lay.s2_row_stride as u32); pu32(&mut pdn, inter_loc as u32);
                pu32(&mut pdn, 0u32); // pad 0x1DC..0x1E0 for 8B-aligned P_GTOK!
                pu64(&mut pdn, gtok_va);
                ctx.cmd.push(&k_dn, ((HIDDEN_DIM / 256) as u32, ch.u_toks as u16, 1), pdn, true);
            }
            ctrl_host.clear();
            wave_chunks.clear();
            if do_async {
                ctx.cmd.kick_async(&mut ctx.dev)
            } else {
                ctx.cmd.exec(&mut ctx.dev)?;
                Ok(None)
            }
        };

        for (span_idx, &(s_lo, s_hi)) in chunk_spans.iter().enumerate() {
            let mut gtoks: Vec<u32> = Vec::with_capacity(MAX_DIRECT_ACT);
            let mut n_act = 0usize;
            let mut n_g1 = 0usize;
            let mut n_g2 = 0usize;
            let mut n_g4 = 0usize;
            for &(_, toks) in &experts[s_lo..s_hi] {
                n_act += toks.len();
                let mut rem = toks.len();
                while rem > 0 {
                    if rem >= 3 {
                        n_g4 += 1;
                        rem = rem.saturating_sub(4);
                    } else if rem == 2 {
                        n_g2 += 1;
                        rem = 0;
                    } else {
                        n_g1 += 1;
                        rem = 0;
                    }
                }
                for &(gt, _) in toks {
                    gtoks.push(gt);
                }
            }
            gtoks.sort_unstable();
            gtoks.dedup();
            let u_toks = gtoks.len();
            let n_groups = n_g1 + n_g2 + n_g4;

            let gtok_b = (u_toks * 4 + 255) & !255;
            let desc_b = n_groups * 256;
            let sw_b = (n_act * 16 + 255) & !255;
            let dn_b = (u_toks * TOP_K * 16 + 255) & !255;
            let kl_b = (u_toks * 4 + 255) & !255;
            let chunk_b = gtok_b + desc_b + sw_b + dn_b + kl_b;

            if !wave_chunks.is_empty()
                && (ctrl_host.len() + chunk_b > CTRL_SLAB_CAP || wave_chunks.len() >= 64)
            {
                let _ = flush_wave(self, &mut ctrl_host, &mut wave_chunks, false)?;
            }

            let base = ctrl_host.len();
            ctrl_host.resize(base + chunk_b, 0);
            let gtok_off = base;
            let desc_off = gtok_off + gtok_b;
            let g2_desc_off = desc_off + n_g1 * 256;
            let g4_desc_off = desc_off + (n_g1 + n_g2) * 256;
            let sw_off = desc_off + desc_b;
            let dn_off = sw_off + sw_b;
            let kl_off = dn_off + dn_b;

            ctrl_host[gtok_off..gtok_off + u_toks * 4].copy_from_slice(u32_bytes(&gtoks));

            let mut k_loc = vec![0u32; u_toks];
            let mut dst_slot = 0u32;
            let mut gi1 = 0usize;
            let mut gi2 = 0usize;
            let mut gi4 = 0usize;
            for &(slot, toks) in &experts[s_lo..s_hi] {
                let mut rem = toks;
                while !rem.is_empty() {
                    let take = if rem.len() >= 3 { rem.len().min(4) } else { rem.len() };
                    let grp = &rem[..take];
                    rem = &rem[take..];
                    let doff = if take >= 3 {
                        let o = g4_desc_off + gi4 * 256;
                        gi4 += 1;
                        o
                    } else if take == 2 {
                        let o = g2_desc_off + gi2 * 256;
                        gi2 += 1;
                        o
                    } else {
                        let o = desc_off + gi1 * 256;
                        gi1 += 1;
                        o
                    };
                    ctrl_host[doff..doff + 4].copy_from_slice(&slot.to_le_bytes());
                    ctrl_host[doff + 4..doff + 8].copy_from_slice(&(take as u32).to_le_bytes());
                    for (r, &(gt, rw)) in grp.iter().enumerate() {
                        let ui = gtoks.binary_search(&gt).unwrap();
                        let ui_u32 = ui as u32;
                        let ds = dst_slot;
                        dst_slot += 1;
                        ctrl_host[doff + 8 + r * 4..doff + 12 + r * 4].copy_from_slice(&ui_u32.to_le_bytes());
                        ctrl_host[doff + 72 + r * 4..doff + 76 + r * 4].copy_from_slice(&ds.to_le_bytes());

                        let swo = sw_off + (ds as usize) * 16;
                        ctrl_host[swo..swo + 4].copy_from_slice(&slot.to_le_bytes());
                        ctrl_host[swo + 4..swo + 8].copy_from_slice(&ui_u32.to_le_bytes());
                        ctrl_host[swo + 8..swo + 12].copy_from_slice(&ds.to_le_bytes());

                        let j = k_loc[ui] as usize;
                        debug_assert!(j < TOP_K);
                        k_loc[ui] += 1;
                        let dno = dn_off + (ui * TOP_K + j) * 16;
                        ctrl_host[dno..dno + 4].copy_from_slice(&slot.to_le_bytes());
                        ctrl_host[dno + 4..dno + 8].copy_from_slice(&ds.to_le_bytes());
                        ctrl_host[dno + 8..dno + 12].copy_from_slice(&rw.to_bits().to_le_bytes());
                    }
                }
            }
            debug_assert_eq!(dst_slot as usize, n_act);
            debug_assert_eq!(gi1, n_g1);
            debug_assert_eq!(gi2, n_g2);
            debug_assert_eq!(gi4, n_g4);
            ctrl_host[kl_off..kl_off + u_toks * 4].copy_from_slice(u32_bytes(&k_loc));

            wave_chunks.push(BuiltChunk {
                u_toks,
                n_act,
                n_g1,
                n_g2,
                n_g4,
                gtok_off,
                desc_off,
                sw_off,
                dn_off,
                kl_off,
            });
            if span_idx + 1 == chunk_spans.len() {
                return flush_wave(self, &mut ctrl_host, &mut wave_chunks, async_last);
            }
        }
        Ok(None)
    }

    /// Pack one expert into pinned `stg_id` during super-chunk prefill (supports both `Exact2Bit` and `Legacy`!).
    #[allow(clippy::too_many_arguments)]
    fn pack_expert_prefill(
        &mut self,
        stg_id: usize,
        weights: &SafeTensorsSet,
        numa_node: Option<usize>,
        layer_id: usize,
        eid: u16,
        slot: u32,
    ) -> Result<(), String> {
        match (&self.experts, &self.numa_store_2bit) {
            (ExpertPoolKind::Exact2Bit(p2), Some(ns2)) => {
                p2.pack_to_staging_parallel(
                    &mut self.dev,
                    stg_id,
                    ns2,
                    numa_node,
                    layer_id,
                    eid,
                    slot,
                    &self.cpu_pool,
                    self.rank,
                )
            }
            (ExpertPoolKind::Legacy(_), _) => {
                VramExpertPool::pack_expert_to_staging_parallel_numa(
                    &mut self.dev,
                    stg_id,
                    weights,
                    self.numa_store.as_deref(),
                    numa_node,
                    layer_id,
                    eid,
                    &self.cpu_pool,
                    self.rank,
                )
            }
            _ => Err("Exact2Bit prefill requires NumaExpertStore2Bit".to_string()),
        }
    }

    #[inline]
    fn kick_expert_dma_prefill(&mut self, stg_id: usize, slot: u32) -> u32 {
        match &self.experts {
            ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_dma_async(&mut self.dev, stg_id, slot),
            ExpertPoolKind::Legacy(pl) => pl.kick_expert_dma_async(&mut self.dev, stg_id, slot),
        }
    }

    /// PR #35 (`OBS-23`): Direct row-major raw-MXFP4 pack for ephemeral streaming prefill slots (`slot >= cap`)!
    #[allow(clippy::too_many_arguments)]
    fn pack_expert_prefill_raw(
        &mut self,
        stg_id: usize,
        numa_node: Option<usize>,
        layer_id: usize,
        eid: u16,
    ) -> Result<(), String> {
        match (&self.experts, &self.numa_store_2bit) {
            (ExpertPoolKind::Exact2Bit(p2), Some(ns2)) => p2.pack_to_raw_mxfp4_staging_parallel(
                &mut self.dev,
                stg_id,
                ns2,
                numa_node,
                layer_id,
                eid,
                &self.cpu_pool,
                self.rank,
            ),
            _ => Err("pack_expert_prefill_raw requires Exact2Bit + NumaExpertStore2Bit".to_string()),
        }
    }

    /// PR #35 (`OBS-23`): Batched async `COPY2` DMA for direct row-major raw-MXFP4 streaming slot!
    #[inline]
    fn kick_expert_dma_prefill_raw(&mut self, stg_id: usize, slot: u32, raw_s_va: u64) -> u32 {
        match &self.experts {
            ExpertPoolKind::Exact2Bit(p2) => p2.kick_raw_mxfp4_dma_async(&mut self.dev, stg_id, slot, raw_s_va),
            ExpertPoolKind::Legacy(pl) => pl.kick_expert_dma_async(&mut self.dev, stg_id, slot),
        }
    }

    /// PR #32 Pillar 2: Maximum multi-chunk prefill super-batch size (`<= 65,536` on `Exact2Bit`, `16,384` on static legacy).
    pub(in crate::ds4_engine) fn effective_pf_max_c(&self, fast_prefill: bool) -> usize {
        if let Some(ref pf) = self.pf_buf {
            return if fast_prefill { pf.max_c } else { 0 };
        }
        match &self.experts {
            ExpertPoolKind::Exact2Bit(p2) => resolve_effective_pf_max_c(
                fast_prefill,
                true,
                p2.lru.capacity(),
                p2.layout.w1_bytes,
                false,
            ),
            ExpertPoolKind::Legacy(_) => 0,
        }
    }

    /// Layer-by-Layer Multi-Chunk Expert-Grouped `HMMA.884` Prefill (`C <= 65,536` tokens = `8 × 8,192` chunks!).
    ///
    /// - On `ExpertPoolKind::Exact2Bit` (PR #32 Pillar 2 & 3): dynamically borrows contiguous tail slots
    ///   `[cap - n_borrow .. cap)` of `VramExpertPool2Bit` ONLY for the duration of this prefill call and
    ///   UNCONDITIONALLY releases them back to decode SLRU upon return (even on cancel or error!) — zero
    ///   static prefill VRAM (`+423` decode slots/GPU) AND `2×–4×` fewer cold expert PCIe transfers on
    ///   `32K–128K` prompts!
    /// - Executes Attention + Engram + Compressor/Indexer + Shared FFN in `<= 512`-token sub-chunks,
    ///   then groups ALL `C` tokens by local expert so every cold expert streams ONCE across the entire
    ///   multi-chunk super-batch!
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_prefill_superchunk(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        cancel: &AtomicBool,
        ced_prefix_only: bool,
        ced_tail_min_pos: Option<usize>,
        ced_inline_tail_start: Option<usize>,
        pf_progress: Option<(&AtomicU64, &AtomicU64)>,
    ) -> Result<Option<u32>, String> {
        self.forward_prefill_superchunk_at(
            input_ids,
            start_pos,
            weights,
            engram_hashes,
            sampling,
            history,
            rng,
            ablate_scale,
            cancel,
            ced_prefix_only,
            ced_tail_min_pos,
            ced_inline_tail_start,
            0,
            0,
            pf_progress,
        )
    }

    /// PR #40 (`OBS-27`): Generalized tail-borrowed multi-chunk prefill supporting ANY
    /// `(live_ring_idx, kv_base_pos)`! Eliminates the 10× micro-chunk crawl (`~150 tok/s`) on secondary
    /// concurrent Hermes sessions (`live_ring_idx > 0`) while clamping Phase A1 attention sub-chunks to
    /// `ring_cap - WINDOW_SIZE` (`128` for `256`-slot extra rings) so ring wrap-around is impossible!
    #[allow(clippy::too_many_arguments)]
    pub(in crate::ds4_engine) fn forward_prefill_superchunk_at(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        cancel: &AtomicBool,
        ced_prefix_only: bool,
        ced_tail_min_pos: Option<usize>,
        ced_inline_tail_start: Option<usize>,
        live_ring_idx: usize,
        kv_base_pos: usize,
        pf_progress: Option<(&AtomicU64, &AtomicU64)>,
    ) -> Result<Option<u32>, String> {
        self.drain_staging_prefetch()?;
        self.drain_pending_promo()?;
        let c_len = input_ids.len();
        if let Some(pf) = self.pf_buf {
            return self.forward_prefill_superchunk_inner_at(
                pf,
                input_ids,
                start_pos,
                weights,
                engram_hashes,
                sampling,
                history,
                rng,
                ablate_scale,
                cancel,
                ced_prefix_only,
                ced_tail_min_pos,
                ced_inline_tail_start,
                live_ring_idx,
                kv_base_pos,
                pf_progress,
            );
        }
        // PR #32 Pillar 2 & 3: Dynamically borrow tail slots of `VramExpertPool2Bit`!
        let (pf, borrowed) = match &mut self.experts {
            ExpertPoolKind::Exact2Bit(p2) => {
                let cap = p2.lru.capacity();
                let w1_b = p2.layout.w1_bytes;
                let (plan_c, n_borrow, hc_split) =
                    plan_tail_borrowed_prefill(c_len, cap, w1_b, true).ok_or_else(|| {
                        format!(
                            "VramExpertPool2Bit (cap={cap}, w1_b={w1_b}) cannot borrow tail slots for prefill c_len={c_len}"
                        )
                    })?;
                let (actual_borrowed, _evicted) = p2.lru.borrow_tail_slots(n_borrow);
                if let Some(ref mut tr) = self.expert_trace_bin {
                    tr.log_prefill_borrow(self.active_slot, actual_borrowed);
                }
                self.gpu_slot_dirty = true;
                let (w1_t, w3_t, w2_t, slab_b) =
                    p2.tail_scratch_slabs(actual_borrowed).ok_or_else(|| {
                        p2.lru.release_tail_slots();
                        format!("tail_scratch_slabs failed for n_borrow={actual_borrowed}")
                    })?;
                let raw_s_stride = p2.layout.raw_s_slot_stride();
                match PrefillBufGpu::from_borrowed_slabs_with_raw_s(
                    w1_t,
                    w3_t,
                    w2_t,
                    slab_b,
                    plan_c,
                    hc_split,
                    true,
                    raw_s_stride,
                ) {
                    Ok(buf) => (buf, true),
                    Err(e) => {
                        p2.lru.release_tail_slots();
                        return Err(e);
                    }
                }
            }
            ExpertPoolKind::Legacy(_) => {
                return Err("PrefillBufGpu required for Legacy expert pool".to_string());
            }
        };
        let res = self.forward_prefill_superchunk_inner_at(
            pf,
            input_ids,
            start_pos,
            weights,
            engram_hashes,
            sampling,
            history,
            rng,
            ablate_scale,
            cancel,
            ced_prefix_only,
            ced_tail_min_pos,
            ced_inline_tail_start,
            live_ring_idx,
            kv_base_pos,
            pf_progress,
        );
        if borrowed {
            self.experts.lru_mut().release_tail_slots();
            self.gpu_slot_dirty = true;
        }
        res
    }

    /// PR #39 (`OBS-24`): Unconditional O(1) structural VA & sizing guard run at the entry of every
    /// `forward_prefill_superchunk_inner` call (`< 1 µs`, `0` GPU syncs) — proves EVERY slab pointer
    /// lies strictly within allocated GPU VRAM before ANY kernel launches!
    fn validate_prefill_buf_bounds(&self, pf: &PrefillBufGpu, c_len: usize) -> Result<(), String> {
        if c_len == 0 || c_len > pf.max_c {
            return Err(format!(
                "PR39 prefill bounds: c_len={c_len} out of range 1..={}",
                pf.max_c
            ));
        }
        if pf.hc_split > pf.max_c || (pf.hc_split < pf.max_c && pf.hc_split % 512 != 0) {
            return Err(format!(
                "PR39 prefill bounds: invalid hc_split={} for max_c={}",
                pf.hc_split, pf.max_c
            ));
        }
        let hi_rows = pf.max_c.saturating_sub(pf.hc_split);
        let pad_c = pf.max_c + 8;
        let topk_cols_max = WINDOW_SIZE + INDEX_TOPK + 16;
        let checks: [(&str, u64, usize); 15] = [
            ("hc_x_lo", pf.hc_x_lo, pf.hc_split * HC_MULT * HIDDEN_DIM * 4),
            ("hc_x_hi", pf.hc_x_hi, hi_rows * HC_MULT * HIDDEN_DIM * 4),
            ("pre_in", pf.pre_in, pf.max_c * HC_MULT * 4),
            ("ffn_pre", pf.ffn_pre, pf.max_c * HC_MULT * 4),
            ("ffn_post", pf.ffn_post, pf.max_c * HC_MULT * 4),
            ("ffn_comb", pf.ffn_comb, pf.max_c * 16 * 4),
            ("ffn_norm_f16", pf.ffn_norm_f16, pad_c * HIDDEN_DIM * 2),
            ("ffn_out_f32", pf.ffn_out_f32, pad_c * HIDDEN_DIM * 4),
            ("moe_x_f16", pf.moe_x_f16, PF_MOE_MAX_BATCH * HIDDEN_DIM * 2),
            ("moe_g_f32", pf.moe_g_f32, PF_MOE_MAX_BATCH * MOE_INTER * 4),
            ("moe_u_f32", pf.moe_u_f32, PF_MOE_MAX_BATCH * MOE_INTER * 4),
            ("moe_h_f16", pf.moe_h_f16, PF_MOE_MAX_BATCH * MOE_INTER * 2),
            ("moe_y_f32", pf.moe_y_f32, PF_MOE_MAX_BATCH * HIDDEN_DIM * 4),
            ("tok_idx", pf.tok_idx, pf.tok_buf_cap * 4),
            ("topk_idxs", pf.topk_idxs, pf.max_c * topk_cols_max * 4),
        ];
        for (name, va, len) in checks {
            if len > 0 && !self.dev.va_bounds_ok(va, len) {
                return Err(format!(
                    "PR39 prefill VA guard failed on {name} (R={}, c_len={c_len}, max_c={}): {}",
                    self.rank,
                    pf.max_c,
                    self.dev.describe_va(va, len)
                ));
            }
        }
        if !self.dev.va_bounds_ok(pf.tok_rw, pf.tok_buf_cap * 4) {
            return Err(format!(
                "PR39 prefill VA guard failed on tok_rw (R={}): {}",
                self.rank,
                self.dev.describe_va(pf.tok_rw, pf.tok_buf_cap * 4)
            ));
        }
        if pf.tmp_w1 != 0 {
            for (name, va, len) in [
                ("tmp_w1", pf.tmp_w1, EXP_W1_BYTES),
                ("tmp_s1", pf.tmp_s1, EXP_S1_BYTES),
                ("tmp_w3", pf.tmp_w3, EXP_W1_BYTES),
                ("tmp_s3", pf.tmp_s3, EXP_S1_BYTES),
                ("tmp_w2", pf.tmp_w2, EXP_W2_BYTES),
                ("tmp_s2", pf.tmp_s2, EXP_S2_BYTES),
            ] {
                if !self.dev.va_bounds_ok(va, len) {
                    return Err(format!(
                        "PR39 prefill VA guard failed on {name} (R={}): {}",
                        self.rank,
                        self.dev.describe_va(va, len)
                    ));
                }
            }
        }
        if pf.stream_raw_s_va != 0 && pf.stream_raw_s_stride > 0 {
            let need = dyalith_runtime::multi_volta::STREAM_POOL_SLOTS * pf.stream_raw_s_stride;
            if !self.dev.va_bounds_ok(pf.stream_raw_s_va, need) {
                return Err(format!(
                    "PR39 prefill VA guard failed on stream_raw_s_va (R={}): {}",
                    self.rank,
                    self.dev.describe_va(pf.stream_raw_s_va, need)
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_superchunk_inner_at(
        &mut self,
        pf: PrefillBufGpu,
        input_ids: &[u32],
        start_pos: usize,
        weights: &SafeTensorsSet,
        engram_hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
        sampling: &SamplingParams,
        history: &[u32],
        rng: &mut Rng64,
        ablate_scale: Option<f32>,
        cancel: &AtomicBool,
        ced_prefix_only: bool,
        ced_tail_min_pos: Option<usize>,
        ced_inline_tail_start: Option<usize>,
        live_ring_idx: usize,
        kv_base_pos: usize,
        pf_progress: Option<(&AtomicU64, &AtomicU64)>,
    ) -> Result<Option<u32>, String> {
        let c_len = input_ids.len();
        self.validate_prefill_buf_bounds(&pf, c_len)?;
        let ring_cap = self.kv.window_ring_cap_slot(live_ring_idx);
        let ring_mask = (ring_cap - 1) as u32;
        let a1_max_m = MAX_BATCH_M.min(ring_cap.saturating_sub(WINDOW_SIZE).max(1));
        // PR #54: Enable exact lossless CED 20-layer prefix skip on ANY `(live_ring_idx, kv_base_pos)`
        // (whenever `kv_base_pos == 0` or native FP4 KV is active) for 2× faster concurrent giant prefills!
        let kv_ced_ok = kv_base_pos == 0 || self.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(true);
        let ced_prefix_only = ced_prefix_only && kv_ced_ok;
        let (_warm_ced_skip_on, warm_cpu_split_on, warm_nstar_override) = resolve_pr38_warm_delta_flags();
        let inline_tail = if ced_prefix_only {
            None
        } else {
            ced_inline_tail_start.filter(|&t| {
                t > 0 && t < c_len && (t % 128 == 0) && c_len.saturating_sub(t) >= CED_DECODER_TAIL_MIN
            })
        };
        let eff_ced_tail_min_pos = if let Some(toff) = inline_tail {
            Some(start_pos + toff)
        } else {
            ced_tail_min_pos
        };
        self.last_pf_inline_ced_skipped_toks = inline_tail.unwrap_or(0);
        self.last_pf_cpu_split_experts = 0;
        let (pf_pre_in, pf_ffn_pre, pf_ffn_post, pf_ffn_comb) =
            (pf.pre_in, pf.ffn_pre, pf.ffn_post, pf.ffn_comb);
        let (pf_fnorm, pf_fout) = (pf.ffn_norm_f16, pf.ffn_out_f32);
        let (pf_mx, pf_mg, pf_mu, pf_mh, pf_my, pf_tidx, pf_trw, pf_topk) = (
            pf.moe_x_f16, pf.moe_g_f32, pf.moe_u_f32, pf.moe_h_f16, pf.moe_y_f32, pf.tok_idx, pf.tok_rw, pf.topk_idxs,
        );
        let pf_tmp = (pf.tmp_w1, pf.tmp_s1, pf.tmp_w3, pf.tmp_s3, pf.tmp_w2, pf.tmp_s2);

        let prof_pf = std::env::var("VOLTA_PROF_PREFILL").is_ok();
        let t_pf_all = Instant::now();
        let (mut pf_embed_us, mut pf_engram_us, mut pf_attn_us, mut pf_comp_idx_us, mut pf_tq_dec_us) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut pf_mla_wo_us, mut pf_ar_attn_us, mut pf_gate_sh_us) = (0.0f64, 0.0f64, 0.0f64);
        let (mut pf_moe_res_us, mut pf_pre_us, mut pf_pack_us, mut pf_dma_wait_us, mut pf_moe_cold_us, mut pf_cpu_wait_us, mut pf_phase_c_us) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut pf_res_cnt, mut pf_cold_cnt, mut pf_cold_le32, mut pf_cold_le64, mut pf_cold_toks, mut pf_cpu_cold_cnt) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);

        // 1. Ultra-fast 8× smaller BF16 embed upload (`127 MB` vs `1,020 MB`!) + GPU HBM2 `bf16_broadcast_hc4` (`~20 ms` total!)
        let t_emb = Instant::now();
        let (emb_info, emb_b) = weights.bytes("embed.weight")?;
        let emb_dtype = emb_info.dtype;
        let emb_len = emb_b.len();
        let emb_addr = emb_b.as_ptr() as usize;
        let ids_addr = input_ids.as_ptr() as usize;
        let mut emb_bf16 = vec![0u8; c_len * HIDDEN_DIM * 2];
        let dst_addr = emb_bf16.as_mut_ptr() as usize;
        self.cpu_pool.parallel_for(self.rank, c_len, 32, |lo, hi| {
            let emb_sl = unsafe { std::slice::from_raw_parts(emb_addr as *const u8, emb_len) };
            for mi in lo..hi {
                let tid = unsafe { *(ids_addr as *const u32).add(mi) as usize };
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((dst_addr as *mut u8).add(mi * HIDDEN_DIM * 2), HIDDEN_DIM * 2)
                };
                embed_row_to_bf16_bytes(emb_dtype, emb_sl, tid, dst);
            }
        });
        upload_vram_chunked(&mut self.dev, self.stg_id, pf_fnorm, &emb_bf16)?;
        // Tile `bf16_broadcast_hc4` in `<= 8,192`-row slices respecting `pf.hc_split` (avoids `u16` grid-Y overflow at `65,536`!)
        let mut b_off = 0usize;
        while b_off < c_len {
            let bound = hc_split_chunk_bound(b_off, c_len, pf.hc_split);
            let bm = (bound - b_off).min(8_192);
            self.push_bf16_broadcast_hc4(
                pf_fnorm + (b_off * HIDDEN_DIM * 2) as u64,
                pf.hc_x_va(b_off),
                (HIDDEN_DIM / 4) as u32,
                bm as u16,
                true,
            );
            b_off += bm;
        }
        let mut pre_all = vec![0.0f32; c_len * HC_MULT];
        for mi in 0..c_len {
            pre_all[mi * HC_MULT] = 1.0;
        }
        upload_vram_chunked(&mut self.dev, self.stg_id, pf_pre_in, f32_bytes(&pre_all))?;
        self.cmd.exec(&mut self.dev)?;
        if prof_pf { pf_embed_us += t_emb.elapsed().as_secs_f64() * 1e6; }

        let (_, h_loc_u) = ds4_head_shard(self.rank, self.tp);
        let (_, g_loc) = ds4_group_shard(self.rank, self.tp);
        let (_, sh_loc_u) = ds4_sh_inter_shard(self.rank, self.tp);
        let (_, ih_loc_u) = ds4_index_head_shard(self.rank, self.tp);
        let h_loc = h_loc_u as u32;
        let sh_loc = sh_loc_u as u32;
        let ih_loc = ih_loc_u as u32;
        let e_loc = self.e_loc;
        let e_start = self.e_start as u32;
        let e_end = e_start + e_loc as u32;
        let dspark_tail_start = c_len.saturating_sub(WINDOW_SIZE.min(DECODE_MAX_M));
        let n_subchunks = (c_len / 64) + 32;
        // Per-sub-chunk sparse attention slices `(total_cols, Vec<(s0, s1, sub_cmb, tq_f16)>)` shared from
        // index-source layers (`2, 8, 14, 20, 24, 28, 32, 36`) to follower layers (ZERO follower WHT re-decode!).
        let mut saved_topk_chunks: Vec<(usize, Vec<(usize, usize, Vec<i32>, Vec<u16>)>)> =
            vec![(0, Vec::new()); n_subchunks];

        // Deferred Inter-Layer Phase C state (`37/40` layers hide 97% of Phase C PCIe+CPU AR inside layer `l+1`'s Phase A1.1!)
        struct DeferredPhaseC {
            cpu_uniq_toks: Vec<u32>,
            cpu_delta: Vec<f32>,
            cpu_cursor: usize,
            step_c: usize,
        }
        #[inline]
        fn pf_a1_chunk_m(rem_c: usize, max_m: usize) -> usize {
            let r = rem_c.min(max_m);
            if r >= 512 {
                512
            } else if r >= 256 {
                256
            } else if r >= 128 {
                128
            } else if r >= 64 {
                64
            } else {
                r.min(16)
            }
        }
        let mut pending_phase_c: Option<DeferredPhaseC> = None;
        let pf_total_layers = if ced_prefix_only {
            (CED_DECODER_START_LAYER + 1).min(self.num_layers).max(1)
        } else {
            self.num_layers.max(1)
        };
        let mut pf_reported_toks: usize = 0;

        // 2. Layer-by-layer loop across all `0..num_layers`
        for l in 0..self.num_layers {
            if self.sync_stop_flag(cancel.load(Ordering::Relaxed)) {
                return Ok(None);
            }
            let lw = &self.layers[l];
            let layer_id = lw.layer_id;
            let (hc_afn, hc_asc, hc_abs) = (lw.hc_attn_fn, lw.hc_attn_sc, lw.hc_attn_bs);
            let (hc_ffn, hc_fsc, hc_fbs) = (lw.hc_ffn_fn, lw.hc_ffn_sc, lw.hc_ffn_bs);
            let (anorm, qnorm, kvnorm, fnorm, sink) = (lw.attn_norm, lw.q_norm, lw.kv_norm, lw.ffn_norm, lw.attn_sink);
            let (wqa_w, wqa_s, wqb_w, wqb_s) = (lw.wq_a_w, lw.wq_a_s, lw.wq_b_w, lw.wq_b_s);
            let (wkv_w, wkv_s, woa_w, woa_s, wob_w, wob_s) = (lw.wkv_w, lw.wkv_s, lw.wo_a_w, lw.wo_a_s, lw.wo_b_w, lw.wo_b_s);
            let (gate_w, gate_b) = (lw.gate_w, lw.gate_b);
            let (sh1_w, sh1_s, sh3_w, sh3_s, sh2_w, sh2_s) = (lw.sh_w1_w, lw.sh_w1_s, lw.sh_w3_w, lw.sh_w3_s, lw.sh_w2_w, lw.sh_w2_s);
            let comp_meta = lw.compressor.as_ref().map(|c| (c.ratio, c.wkv, c.wgate, c.norm));
            let idx_meta = lw.indexer.as_ref().map(|x| (x.wq_b_w, x.wq_b_s, x.weights_proj, x.wk, x.k_norm));
            let eng_meta = lw.engram.as_ref().map(|e| (e.engram_idx, e.wkv_w, e.wkv_s, e.q_weight, e.k_weight));
            let ratio = layer_compress_ratio(layer_id);

            // In `4M TurboQuant` mode: if this bank's total compressed length exceeds `TQ_GPU_GATHER_SLOTS`,
            // flush any deferred ingest BEFORE invalidating `direct_vram_valid` so early slots are preserved losslessly!
            if ratio > 0 && comp_meta.is_some() {
                if let Some(src_idx) = layer_kv_source_idx(layer_id) {
                    let bank_cap = self.kv.compress_cap(src_idx);
                    let will_overflow = kv_base_pos == 0
                        && self
                            .tq_gpu
                            .as_ref()
                            .map(|tq| tq.direct_vram_valid[src_idx] && (start_pos + c_len) / ratio > bank_cap)
                            .unwrap_or(false);
                    if will_overflow {
                        self.tq_flush_pending_ingest(src_idx)?;
                        if let Some(ref mut tq) = self.tq_gpu {
                            tq.direct_vram_valid[src_idx] = false;
                        }
                    }
                }
            }

            // Exact Lossless CED Decoder Skip (PR #25 + PR #38 Inline Single-Chunk CED):
            // - `ced_prefix_only`: project `Compressor(20) + Indexer.wk(20)` on `[0..c_len)` and `break`.
            // - PR #38 `inline_tail = Some(tail_off)`: inside ONE single superchunk, `L0..19` already ran ONCE
            //   over `[0..c_len)`. At `L20`, Step 2a projects ONLY `Compressor(20) + Indexer.wk(20)` on dead prefix
            //   `[0..tail_off)` (advancing deferred `pending_phase_c` cleanly up to `tail_off`), then `L20..39`
            //   continue strictly on `[tail_off..c_len)` (`>= 2,668` tokens -> `0 ULP` exact, 0 double `L0..19` streaming!).
            let tok_start = if !ced_prefix_only && layer_id >= CED_DECODER_START_LAYER {
                inline_tail.unwrap_or(0)
            } else {
                0
            };
            let active_c_len = c_len - tok_start;
            let ced_proj_end = if ced_prefix_only && layer_id == CED_DECODER_START_LAYER {
                Some(c_len)
            } else if !ced_prefix_only && layer_id == CED_DECODER_START_LAYER {
                inline_tail
            } else {
                None
            };
            if let Some(proj_end) = ced_proj_end {
                if let Some((c_ratio, c_wkv, _c_wgate, c_norm)) = comp_meta {
                    debug_assert_eq!(c_ratio, 1);
                    let src_idx = layer_kv_source_idx(layer_id).unwrap();
                    let bank_cap = self.kv.compress_cap(src_idx);
                    let (_, _, _, i_wk, i_knorm) = idx_meta.unwrap();
                    let wk_va = i_wk.unwrap();
                    let knorm_va = i_knorm.unwrap();
                    let is_tq_mode = self.tq_gpu.is_some();
                    let is_fp4_native = self.tq_gpu.as_ref().map(|tq| tq.fp4_native).unwrap_or(false);
                    let tq_direct_ok = |tq_opt: &Option<TqShardedIndexGpu>, end_c: usize| -> bool {
                        kv_base_pos == 0
                            && tq_opt
                                .as_ref()
                                .map(|tq| tq.direct_vram_valid[src_idx] && end_c <= bank_cap)
                                .unwrap_or(false)
                    };
                    if let Some(ref mut def) = pending_phase_c {
                        let t_pc0 = Instant::now();
                        let m0 = pf_a1_chunk_m(hc_split_chunk_bound(0, proj_end, pf.hc_split), a1_max_m);
                        self.run_phase_c_ar_inplace(
                            pf_fnorm,
                            0,
                            m0,
                            def.step_c,
                            &def.cpu_uniq_toks,
                            &def.cpu_delta,
                            &mut def.cpu_cursor,
                        )?;
                        if prof_pf { pf_phase_c_us += t_pc0.elapsed().as_secs_f64() * 1e6; }
                    }
                    let mut sub_off = 0usize;
                    while sub_off < proj_end {
                        let t_ci = Instant::now();
                        let bound = hc_split_chunk_bound(sub_off, proj_end, pf.hc_split);
                        let m = pf_a1_chunk_m(bound - sub_off, a1_max_m);
                        let next_off = sub_off + m;
                        let next_m = if next_off < proj_end {
                            let n_bound = hc_split_chunk_bound(next_off, proj_end, pf.hc_split);
                            pf_a1_chunk_m(n_bound - next_off, a1_max_m)
                        } else {
                            0
                        };
                        let sub_pos = start_pos + sub_off;
                        let abs_first = kv_base_pos + sub_pos;
                        let dst_slot = if !is_tq_mode {
                            abs_first
                        } else if tq_direct_ok(&self.tq_gpu, sub_pos + m) {
                            sub_pos
                        } else {
                            if kv_base_pos == 0 {
                                self.tq_flush_pending_ingest(src_idx)?;
                                if let Some(ref mut tq) = self.tq_gpu { tq.direct_vram_valid[src_idx] = false; }
                            }
                            0usize
                        };
                        let hc_slice_va = pf.hc_x_va(sub_off);
                        let pre_slice_va = if pending_phase_c.is_some() {
                            pf_ffn_pre + (sub_off * HC_MULT * 4) as u64
                        } else {
                            pf_pre_in + (sub_off * HC_MULT * 4) as u64
                        };
                        if pending_phase_c.is_some() {
                            let k_hcb = self.kb.hc_post_bf16.clone();
                            let mut p = Vec::with_capacity(44);
                            pu64(&mut p, pf_fnorm + (sub_off * HIDDEN_DIM * 2) as u64);
                            pu64(&mut p, hc_slice_va);
                            pu64(&mut p, pf_ffn_post + (sub_off * HC_MULT * 4) as u64);
                            pu64(&mut p, pf_ffn_comb + (sub_off * 16 * 4) as u64);
                            pu64(&mut p, hc_slice_va);
                            pu32(&mut p, HIDDEN_DIM as u32);
                            self.cmd.push(&k_hcb, ((HIDDEN_DIM / 1024) as u32, m as u16, 1), p, true);
                        }
                        self.prepare_rope_positions(sub_pos, m)?;
                        let cs_va = if self.dyn_rope_active {
                            self.sc.rope_dyn_cmp
                        } else {
                            self.sc.cos_sin_cmp
                        };
                        let k_hp = self.kb.hc_pre.clone();
                        let mut p = Vec::with_capacity(28);
                        pu64(&mut p, hc_slice_va); pu64(&mut p, pre_slice_va); pu64(&mut p, self.sc.sub_f32);
                        pu32(&mut p, HIDDEN_DIM as u32);
                        self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
                        self.push_rms_f32(m, self.sc.sub_f32, anorm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
                        let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                        let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                        self.push_bf16(m, self.sc.norm_f16, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                        self.push_rms_f32(m, self.sc.comp_kv, c_norm, cmp_dst, HEAD_DIM as u32, true);
                        self.push_bf16(m, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                        self.push_rms_f32(m, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                        self.push_rope(m, cmp_dst, cs_va, self.sc.pos_ids, 1, HEAD_DIM as u32, 0, false);
                        self.push_rope(m, ik_dst, cs_va, self.sc.pos_ids, 1, INDEX_HEAD_DIM as u32, 0, true);
                        if is_tq_mode && is_fp4_native {
                            self.tq_ingest_new_slots(src_idx, abs_first, m, dst_slot)?;
                        }
                        if next_m > 0 && pending_phase_c.is_some() {
                            let gpu_sem = self.cmd.kick_async(&mut self.dev)?;
                            if let Some(ref mut def) = pending_phase_c {
                                self.run_phase_c_ar_inplace(
                                    pf_fnorm,
                                    next_off,
                                    next_m,
                                    def.step_c,
                                    &def.cpu_uniq_toks,
                                    &def.cpu_delta,
                                    &mut def.cpu_cursor,
                                )?;
                            }
                            if let Some(gs) = gpu_sem {
                                self.dev.compute_wait(gs)?;
                            }
                        } else {
                            self.cmd.exec(&mut self.dev)?;
                        }
                        if is_tq_mode && !is_fp4_native {
                            let lazy_direct = self.tq_gpu.as_ref()
                                .map(|tq| tq.direct_vram_valid[src_idx] && sub_pos + m <= bank_cap)
                                .unwrap_or(false);
                            if lazy_direct {
                                if let Some(ref mut tq) = self.tq_gpu {
                                    tq.logical_clen[src_idx] = tq.logical_clen[src_idx].max(sub_pos + m);
                                }
                            } else {
                                self.tq_ingest_new_slots(src_idx, sub_pos, m, dst_slot)?;
                            }
                        }
                        if prof_pf { pf_comp_idx_us += t_ci.elapsed().as_secs_f64() * 1e6; }
                        sub_off += m;
                    }
                    if ced_prefix_only {
                        if let Some(def) = pending_phase_c.take() {
                            debug_assert_eq!(def.cpu_cursor, def.cpu_uniq_toks.len());
                        }
                        break;
                    } else if let Some(ref def) = pending_phase_c {
                        debug_assert!(
                            def.cpu_cursor == def.cpu_uniq_toks.len()
                                || def.cpu_uniq_toks[def.cpu_cursor] >= proj_end as u32
                        );
                    }
                }
            }

            let mut local_buckets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); e_loc];

            // ---- Phase A0: Whole-Batch Engram Gated Residual (layers 1 & 14) ----
            // Runs BEFORE Phase A1.1 so `pf_fout` stays 100% free during A1.1!
            // When `tp == 4 && c_len >= 2048`, uses a 2-pass overlapped full-duplex pipeline:
            //   Pass 1 (`me=384`): overlaps CPU `Q6_K lookup(s+1)` + `broadcast` with GPU `fp8_hmma128x128(s)` -> `pf_fout`!
            //   Pass 2 (`me=128`): 4-stage `COPY2 D2H || NUMA AllGatherTranspose || COPY3 H2D || GR engram_gate_add`!
            if !self.ram_skip_engram {
                if let Some((e_idx, ewkv_w, ewkv_s, eqw, ekw)) = eng_meta {
                    let t_en = Instant::now();
                    let total_n = 5 * HIDDEN_DIM;
                    let (_, n_loc_u) = ds4_engram_shard(self.rank, self.tp);
                    let n_loc = n_loc_u as u32;
                    let pf_eng_o_bytes = ((c_len * n_loc_u * 2) + 4095) & !4095;
                    let pf_fout_cap = pf.max_c * HIDDEN_DIM * 4;
                    let can_pipe_eng = self.tp == 4
                        && c_len >= 2048
                        && pf_eng_o_bytes + 128 * total_n * 4 <= pf_fout_cap;
                    if can_pipe_eng {
                        let mut chunks: Vec<(usize, usize, usize)> = Vec::new();
                        let mut e_off = 0usize;
                        while e_off < c_len {
                            let rem_e = c_len - e_off;
                            let me = if rem_e >= 384 {
                                384
                            } else if rem_e >= 256 {
                                256
                            } else if rem_e >= 128 {
                                128
                            } else if rem_e >= 64 {
                                64
                            } else {
                                rem_e.min(16)
                            };
                            let me_pad = if me % 128 == 0 || me % 64 == 0 || me <= 16 {
                                me
                            } else {
                                self.kb.fp8_for_m(me).1
                            };
                            chunks.push((e_off, me, me_pad));
                            e_off += me;
                        }
                        let prep_eng_chunk = |ctx: &mut RankCtx, off: usize, me: usize, me_pad: usize| -> Result<usize, String> {
                            let n_elems = me * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
                            let n_elems_pad = me_pad * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
                            if ctx.rank == 0 {
                                let ar_u16 = unsafe {
                                    std::slice::from_raw_parts_mut(ctx.dev.buf_mut(ctx.ar_out_id).cpu_ptr as *mut u16, n_elems_pad)
                                };
                                lookup_engram_embed_f16_parallel(
                                    weights,
                                    layer_id,
                                    &engram_hashes[off..off + me],
                                    e_idx,
                                    &mut ar_u16[..n_elems],
                                    &ctx.cpu_pool,
                                )?;
                                if n_elems_pad > n_elems {
                                    ar_u16[n_elems..n_elems_pad].fill(0);
                                }
                            }
                            ctx.hub.broadcast_from_rank0_parallel(ctx.rank, n_elems_pad * 2, &ctx.cpu_pool);
                            Ok(n_elems_pad * 2)
                        };
                        let mut cur_bytes = prep_eng_chunk(self, chunks[0].0, chunks[0].1, chunks[0].2)?;
                        let mut prev_gpu_sem: Option<u32> = None;
                        for ci in 0..chunks.len() {
                            let (off, me, _) = chunks[ci];
                            if let Some(gs) = prev_gpu_sem.take() {
                                self.dev.compute_wait(gs)?;
                            }
                            let h2d_sem = self.dev.dma_copy_async_ch2(self.sc.eng_in_f16, self.ar_in_va, cur_bytes);
                            self.dev.dma2_wait(h2d_sem)?;
                            self.push_fp8(me, self.sc.eng_in_f16, ewkv_w, ewkv_s, self.sc.q_f32, n_loc, (ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM) as u32, 1.0, 0.0, true);
                            self.push_f32_to_bf16_pack(
                                self.sc.q_f32,
                                pf_fout + (off * n_loc_u * 2) as u64,
                                (me * n_loc_u / 4) as u32,
                                true,
                            );
                            prev_gpu_sem = self.cmd.kick_async(&mut self.dev)?;
                            if ci + 1 < chunks.len() {
                                cur_bytes = prep_eng_chunk(self, chunks[ci + 1].0, chunks[ci + 1].1, chunks[ci + 1].2)?;
                            }
                        }
                        if let Some(gs) = prev_gpu_sem.take() {
                            self.dev.compute_wait(gs)?;
                        }

                        // Pass 2 (`STEP_ENG = 128`): 4-stage full-duplex `COPY2 D2H || NUMA AllGatherTranspose || COPY3 H2D || GR gate_add`!
                        const STEP_ENG: usize = 128;
                        const PF_MY_ENG_SLOT_B: u64 = (STEP_ENG * 5 * HIDDEN_DIM * 2) as u64;
                        let pf_eng_f32 = pf_fout + pf_eng_o_bytes as u64;
                        let n_slices = (c_len + STEP_ENG - 1) / STEP_ENG;
                        let m0 = c_len.min(STEP_ENG);
                        let mut pending_d2h: Option<u32> = Some(self.dev.dma_copy_async(
                            self.ar_out_va,
                            pf_fout,
                            m0 * n_loc_u * 2,
                        ));
                        let mut pending_h2d: Option<(usize, usize, u32)> = None;
                        let mut prev_gr_sem: Option<u32> = None;
                        let push_eng_gr = |ctx: &mut RankCtx, sl: usize, m_sl: usize| {
                            let s_off = sl * STEP_ENG;
                            let vram_in_va = pf_my + ((sl & 1) as u64) * PF_MY_ENG_SLOT_B;
                            ctx.push_bf16_to_f32_unpack(vram_in_va, pf_eng_f32, (m_sl * total_n / 4) as u32, true);
                            let k_eng = ctx.kb.engram_gate_add.clone();
                            let mut pe = Vec::with_capacity(52);
                            pu64(&mut pe, pf.hc_x_va(s_off));
                            pu64(&mut pe, pf_eng_f32);
                            pu64(&mut pe, eqw); pu64(&mut pe, ekw);
                            pu32(&mut pe, HIDDEN_DIM as u32);
                            pf32(&mut pe, 1.0 / (HIDDEN_DIM as f32));
                            pf32(&mut pe, (HIDDEN_DIM as f32).powf(-0.5));
                            pf32(&mut pe, 1e-20); pf32(&mut pe, 1e-6);
                            ctx.cmd.push(&k_eng, (HC_MULT as u32, m_sl as u16, 1), pe, true);
                        };
                        for s in 0..n_slices {
                            let s_off = s * STEP_ENG;
                            let m_s = (c_len - s_off).min(STEP_ENG);
                            let byte_off = (s & 1) * AR_PING_STRIDE;
                            if let Some(d) = pending_d2h.take() {
                                self.dev.dma_wait(d)?;
                            }
                            if s + 1 < n_slices {
                                let n_off = (s + 1) * STEP_ENG;
                                let m_n = (c_len - n_off).min(STEP_ENG);
                                let n_byte_off = ((s + 1) & 1) * AR_PING_STRIDE;
                                pending_d2h = Some(self.dev.dma_copy_async(
                                    self.ar_out_va + n_byte_off as u64,
                                    pf_fout + (n_off * n_loc_u * 2) as u64,
                                    m_n * n_loc_u * 2,
                                ));
                            }
                            self.hub.all_gather_transpose_bf16_offset(self.rank, byte_off, m_s, n_loc_u, &self.cpu_pool);
                            if let Some(gs) = prev_gr_sem.take() {
                                self.dev.compute_wait(gs)?;
                            }
                            if let Some((ps, pm, h2d_sem)) = pending_h2d.take() {
                                self.dev.dma2_wait(h2d_sem)?;
                                push_eng_gr(self, ps, pm);
                                prev_gr_sem = self.cmd.kick_async(&mut self.dev)?;
                            }
                            let dst_vram = pf_my + ((s & 1) as u64) * PF_MY_ENG_SLOT_B;
                            let h2d_sem = self.dev.dma_copy_async_ch2(
                                dst_vram,
                                self.ar_in_va + byte_off as u64,
                                m_s * total_n * 2,
                            );
                            pending_h2d = Some((s, m_s, h2d_sem));
                        }
                        if let Some(gs) = prev_gr_sem.take() {
                            self.dev.compute_wait(gs)?;
                        }
                        if let Some((ps, pm, h2d_sem)) = pending_h2d.take() {
                            self.dev.dma2_wait(h2d_sem)?;
                            push_eng_gr(self, ps, pm);
                            self.cmd.exec(&mut self.dev)?;
                        }
                    } else {
                        let mut e_off = 0usize;
                        while e_off < c_len {
                            let rem_e = hc_split_chunk_bound(e_off, c_len, pf.hc_split) - e_off;
                            let me = if rem_e >= 384 {
                                384
                            } else if rem_e >= 256 {
                                256
                            } else if rem_e >= 128 {
                                128
                            } else if rem_e >= 64 {
                                64
                            } else {
                                rem_e.min(16)
                            };
                            let me_pad = if me % 128 == 0 || me % 64 == 0 || me <= 16 { me } else { self.kb.fp8_for_m(me).1 };
                            let n_elems = me * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
                            let n_elems_pad = me_pad * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
                            if self.rank == 0 {
                                let ar_u16 = unsafe {
                                    std::slice::from_raw_parts_mut(self.dev.buf_mut(self.ar_out_id).cpu_ptr as *mut u16, n_elems_pad)
                                };
                                lookup_engram_embed_f16_parallel(
                                    weights,
                                    layer_id,
                                    &engram_hashes[e_off..e_off + me],
                                    e_idx,
                                    &mut ar_u16[..n_elems],
                                    &self.cpu_pool,
                                )?;
                                if n_elems_pad > n_elems {
                                    ar_u16[n_elems..n_elems_pad].fill(0);
                                }
                            }
                            self.hub.broadcast_from_rank0_parallel(self.rank, n_elems_pad * 2, &self.cpu_pool);
                            self.dev.dma_copy(self.sc.eng_in_f16, self.ar_in_va, n_elems_pad * 2)?;
                            self.push_fp8(me, self.sc.eng_in_f16, ewkv_w, ewkv_s, self.sc.q_f32, n_loc, (ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM) as u32, 1.0, 0.0, true);
                            self.push_f32_to_bf16_pack(self.sc.q_f32, self.sc.o_f16, (me * n_loc_u / 4) as u32, true);
                            self.cmd.exec(&mut self.dev)?;
                            if self.tp == 1 {
                                self.dev.dma_copy(self.ar_out_va, self.sc.o_f16, me * n_loc_u * 2)?;
                                self.dev.dma_copy(pf_my, self.ar_out_va, me * total_n * 2)?;
                            } else if total_n % self.tp == 0 {
                                self.dev.dma_copy(self.ar_out_va, self.sc.o_f16, me * n_loc_u * 2)?;
                                self.hub.all_gather_transpose_bf16_parallel(self.rank, me, n_loc_u, &self.cpu_pool);
                                self.dev.dma_copy(pf_my, self.ar_in_va, me * total_n * 2)?;
                            } else {
                                // Uneven 64-aligned Engram `wkv` shard (e.g. `TP=3` -> `[8576, 8512, 8512]`).
                                let eng_max = ds4_engram_max(self.tp);
                                self.push_copy_2d_u32(
                                    self.sc.o_f16,
                                    self.ar_out_va,
                                    n_loc / 2,
                                    (eng_max / 2) as u32,
                                    n_loc / 2,
                                    me as u32,
                                    true,
                                );
                                self.cmd.exec(&mut self.dev)?;
                                self.hub.all_gather_f32(self.rank, me * (eng_max / 2));
                                let flat_u16 = unsafe {
                                    std::slice::from_raw_parts(
                                        self.dev.buf(self.ar_in_id).cpu_ptr as *const u16,
                                        self.tp * me * eng_max,
                                    )
                                };
                                let mut reord = vec![0u16; me * total_n];
                                for r in 0..self.tp {
                                    let (r_start, r_len) = ds4_engram_shard(r, self.tp);
                                    for mi in 0..me {
                                        let s_off = (r * me + mi) * eng_max;
                                        let d_off = mi * total_n + r_start;
                                        reord[d_off..d_off + r_len]
                                            .copy_from_slice(&flat_u16[s_off..s_off + r_len]);
                                    }
                                }
                                upload_vram_chunked(&mut self.dev, self.stg_id, pf_my, u16_bytes(&reord))?;
                            }
                            self.push_bf16_to_f32_unpack(pf_my, pf_fout, (me * total_n / 4) as u32, true);
                            let k_eng = self.kb.engram_gate_add.clone();
                            let mut pe = Vec::with_capacity(52);
                            pu64(&mut pe, pf.hc_x_va(e_off));
                            pu64(&mut pe, pf_fout);
                            pu64(&mut pe, eqw); pu64(&mut pe, ekw);
                            pu32(&mut pe, HIDDEN_DIM as u32);
                            pf32(&mut pe, 1.0 / (HIDDEN_DIM as f32));
                            pf32(&mut pe, (HIDDEN_DIM as f32).powf(-0.5));
                            pf32(&mut pe, 1e-20); pf32(&mut pe, 1e-6);
                            self.cmd.push(&k_eng, (HC_MULT as u32, me as u16, 1), pe, true);
                            self.cmd.exec(&mut self.dev)?;
                            e_off += me;
                        }
                    }
                    if prof_pf { pf_engram_us += t_en.elapsed().as_secs_f64() * 1e6; }
                }
            }

            // ---- Phase A1.1: Decoupled Wide `m <= 512` Attention Sub-Chunks + 100% Overlapped Full-Duplex BF16 AR! ----
            // When `ablate_scale.is_none() && !layer_focus`, packs `wo_b` BF16 into lower half of `pf_fout` (`[0..167.8 MiB]`, HBM2 speed!)
            // and runs `COPY2 D2H || CPU AR || COPY3 H2D` in-place on `pf_fout[prev_chunk]` WHILE the GPU computes the NEXT chunk!
            let layer_focus = self.layer_focus_active(layer_id);
            let layer_countersteer = self.layer_countersteer_active_for_range(
                layer_id,
                start_pos + tok_start,
                c_len.saturating_sub(tok_start),
            );
            let use_pipelined_a1 = ablate_scale.is_none() && !layer_focus && !layer_countersteer;
            let step_a12: usize = std::env::var("VOLTA_PF_STEP")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&s| s == 64 || s == 128 || s == 256 || s == 512)
                .unwrap_or(128);
            let is_source_idx_layer = ratio > 0 && idx_meta.is_some();
            let mut ready_for_ar: Option<(usize, usize)> = None;
            let idx_scratch_va = pf_fout + (pf.max_c * HIDDEN_DIM * 2) as u64; // Upper half of `pf_fout`!
            if let Some(ref mut def) = pending_phase_c {
                // Prime ONLY chunk 0 (`1/32` of tokens) of previous layer's deferred Phase C AR;
                // chunks `1..31` (`97%`!) will run 100% overlapped with this layer's Phase A1.1 GPU compute!
                let t_pc0 = Instant::now();
                let rem0 = hc_split_chunk_bound(tok_start, c_len, pf.hc_split) - tok_start;
                let m0 = pf_a1_chunk_m(rem0, a1_max_m);
                self.run_phase_c_ar_inplace(
                    pf_fnorm,
                    tok_start,
                    m0,
                    def.step_c,
                    &def.cpu_uniq_toks,
                    &def.cpu_delta,
                    &mut def.cpu_cursor,
                )?;
                if prof_pf { pf_phase_c_us += t_pc0.elapsed().as_secs_f64() * 1e6; }
            }
            let mut sub_off = tok_start;
            let mut chunk_idx = 0usize;
            while sub_off < c_len {
                let rem_c = hc_split_chunk_bound(sub_off, c_len, pf.hc_split) - sub_off;
                let m = pf_a1_chunk_m(rem_c, a1_max_m);
                let next_off = sub_off + m;
                let next_m = if next_off < c_len {
                    let rem_next = hc_split_chunk_bound(next_off, c_len, pf.hc_split) - next_off;
                    pf_a1_chunk_m(rem_next, a1_max_m)
                } else {
                    0
                };
                let m_u32 = m as u32;
                let sub_pos = start_pos + sub_off;
                let hc_slice_va = pf.hc_x_va(sub_off);
                // When previous layer's Phase C is deferred, `pf_ffn_pre` holds `pre_in` directly (ZERO copy!)
                // and `hc_post_bf16` applies previous layer's reduced MoE BF16 from `pf_fnorm` right before `attn`!
                let pre_slice_va = if pending_phase_c.is_some() {
                    pf_ffn_pre + (sub_off * HC_MULT * 4) as u64
                } else {
                    pf_pre_in + (sub_off * HC_MULT * 4) as u64
                };
                if pending_phase_c.is_some() {
                    let k_hcb = self.kb.hc_post_bf16.clone();
                    let mut p = Vec::with_capacity(44);
                    pu64(&mut p, pf_fnorm + (sub_off * HIDDEN_DIM * 2) as u64);
                    pu64(&mut p, hc_slice_va);
                    pu64(&mut p, pf_ffn_post + (sub_off * HC_MULT * 4) as u64);
                    pu64(&mut p, pf_ffn_comb + (sub_off * 16 * 4) as u64);
                    pu64(&mut p, hc_slice_va);
                    pu32(&mut p, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hcb, ((HIDDEN_DIM / 1024) as u32, m as u16, 1), p, true);
                }

                self.prepare_rope_positions(sub_pos, m)?;
                let cs_va = if self.dyn_rope_active {
                    if ratio > 0 { self.sc.rope_dyn_cmp } else { self.sc.rope_dyn_win }
                } else if ratio > 0 {
                    self.sc.cos_sin_cmp
                } else {
                    self.sc.cos_sin_win
                };

                // Capture DSpark target hidden states for the final `WINDOW_SIZE` tokens (layers 37..39, ANY `live_ring_idx`!)
                if self.dspark.is_some() && matches!(layer_id, 37 | 38 | 39) && sub_off + m > dspark_tail_start {
                    let ov_s = dspark_tail_start.max(sub_off);
                    let ov_e = sub_off + m;
                    let ov_cnt = ov_e - ov_s;
                    let slot = layer_id - 37;
                    let k_hp = self.kb.hc_pre.clone();
                    let mut p = Vec::with_capacity(28);
                    pu64(&mut p, hc_slice_va + ((ov_s - sub_off) * HC_MULT * HIDDEN_DIM * 4) as u64);
                    pu64(&mut p, self.sc.pre_mean);
                    pu64(&mut p, self.sc.sub_f32);
                    pu32(&mut p, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, ov_cnt as u16, 1), p, true);
                    self.push_copy_2d_u32(
                        self.sc.sub_f32,
                        self.sc.main_hid_f32 + (((ov_s - dspark_tail_start) * 3 + slot) * HIDDEN_DIM * 4) as u64,
                        HIDDEN_DIM as u32,
                        (3 * HIDDEN_DIM) as u32,
                        HIDDEN_DIM as u32,
                        ov_cnt as u32,
                        true,
                    );
                }

                // Attention sublayer on `m <= 512` tokens (`fp8_hmma128` saturates ALL 80 SMs!)
                let t_at = Instant::now();
                self.push_hc_mixes_proj(m, hc_slice_va, hc_afn, true);
                let k_hp = self.kb.hc_pre.clone();
                let mut p = Vec::with_capacity(28);
                pu64(&mut p, hc_slice_va); pu64(&mut p, pre_slice_va); pu64(&mut p, self.sc.sub_f32);
                pu32(&mut p, HIDDEN_DIM as u32);
                self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, false);

                let (apre_dst, apost_dst, acomb_dst) = if use_pipelined_a1 {
                    (
                        pf_ffn_pre + (sub_off * HC_MULT * 4) as u64,
                        pf_ffn_post + (sub_off * HC_MULT * 4) as u64,
                        pf_ffn_comb + (sub_off * 16 * 4) as u64,
                    )
                } else {
                    (self.sc.attn_pre, self.sc.attn_post, self.sc.attn_comb)
                };
                self.push_hc_mixes_sinkhorn(m, hc_asc, hc_abs, apre_dst, apost_dst, acomb_dst, true);
                self.push_rms_f32(m, self.sc.sub_f32, anorm, self.sc.norm_f16, HIDDEN_DIM as u32, false);
                self.push_fp8(m, self.sc.norm_f16, wqa_w, wqa_s, self.sc.qr_f32, Q_LORA_RANK as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                self.push_fp8(m, self.sc.norm_f16, wkv_w, wkv_s, self.sc.kv_f32, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_rms_f32(m, self.sc.qr_f32, qnorm, self.sc.qr_f16, Q_LORA_RANK as u32, true);
                self.push_rms_f32(m, self.sc.kv_f32, kvnorm, self.sc.kv_f16, HEAD_DIM as u32, false);
                self.push_fp8(m, self.sc.qr_f16, wqb_w, wqb_s, self.sc.q_f32, h_loc * HEAD_DIM as u32, Q_LORA_RANK as u32, 1.0, 0.0, true);
                self.push_rope(m, self.sc.kv_f16, cs_va, self.sc.pos_ids, 1, HEAD_DIM as u32, 0, false);
                self.push_f32_to_f16(self.sc.q_f32, self.sc.q_f16, m_u32 * h_loc * HEAD_DIM as u32, true);
                self.push_rope(m, self.sc.q_f16, cs_va, self.sc.pos_ids, h_loc, HEAD_DIM as u32, 0, true);
                let win_va_layer = self.kv.window_kv_va_slot(live_ring_idx, layer_id);
                self.push_kv_scatter_ring_masked(m, self.sc.kv_f16, win_va_layer, sub_pos, ring_mask, false);
                if use_pipelined_a1 && (is_source_idx_layer || prof_pf) {
                    if let Some((ar_off, ar_m)) = ready_for_ar.take() {
                        // On source layers (8/40) and profiled follower layers: hide prev chunk's 0.60 ms A1 AR inside this chunk's `attn`!
                        let attn_sem = self.cmd.kick_async(&mut self.dev)?;
                        self.run_a1_ar_inplace(pf_fout, ar_off, ar_m, step_a12)?;
                        if let Some(gs) = attn_sem {
                            self.dev.compute_wait(gs)?;
                        }
                        if prof_pf {
                            pf_attn_us += t_at.elapsed().as_secs_f64() * 1e6;
                        }
                    } else if prof_pf {
                        self.cmd.exec(&mut self.dev)?;
                        pf_attn_us += t_at.elapsed().as_secs_f64() * 1e6;
                    }
                } else if prof_pf {
                    self.cmd.exec(&mut self.dev)?;
                    pf_attn_us += t_at.elapsed().as_secs_f64() * 1e6;
                }

                // Compressor + Indexer (`indexer_fp16_hmma` for FP16 KV; zero-drop `tq_index_and_gather_prefill` for 4M TQ!)
                let t_ci = Instant::now();
                let mut attn_slices: Vec<(usize, usize, Vec<i32>, Vec<u16>)> = Vec::new();
                let (win_kv_va, cmp_kv_va, win_offset, topk_cols) = if ratio == 0 {
                    let min_win = if layer_id >= CED_DECODER_START_LAYER {
                        eff_ced_tail_min_pos.unwrap_or(0)
                    } else {
                        0
                    };
                    let widxs = build_window_topk_idxs_ring(sub_pos, m, ring_cap, min_win);
                    attn_slices.push((0, m, widxs, Vec::new()));
                    (win_va_layer, 0u64, 0x7FFF_FFFFu32, WINDOW_SIZE)
                } else {
                    let src_idx = layer_kv_source_idx(layer_id).unwrap();
                    let bank_cap = self.kv.compress_cap(src_idx);
                    let base_c = kv_base_pos / ratio;
                    let new_clen = (sub_pos + m) / ratio;
                    let is_tq_mode = self.tq_gpu.is_some();
                    let tq_direct_ok = |tq_opt: &Option<TqShardedIndexGpu>, end_c: usize| -> bool {
                        kv_base_pos == 0
                            && tq_opt.as_ref().map(|tq| tq.direct_vram_valid[src_idx] && end_c <= bank_cap).unwrap_or(false)
                    };
                    if let Some((c_ratio, c_wkv, c_wgate, c_norm)) = comp_meta {
                        let (_, _, _, i_wk, i_knorm) = idx_meta.unwrap();
                        let wk_va = i_wk.unwrap();
                        let knorm_va = i_knorm.unwrap();
                        let (kv_st_va, sc_st_va) = self.kv.compressor_state_va_slot(live_ring_idx, src_idx);
                        let mut tq_written: Option<(usize, usize, usize)> = None;
                        if c_ratio == 1 {
                            let abs_first = base_c + sub_pos;
                            let dst_slot = if !is_tq_mode {
                                abs_first
                            } else if tq_direct_ok(&self.tq_gpu, sub_pos + m) {
                                sub_pos
                            } else {
                                if kv_base_pos == 0 {
                                    self.tq_flush_pending_ingest(src_idx)?;
                                    if let Some(ref mut tq) = self.tq_gpu { tq.direct_vram_valid[src_idx] = false; }
                                }
                                0usize
                            };
                            let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                            let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                            self.push_bf16(m, self.sc.norm_f16, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                            self.push_rms_f32(m, self.sc.comp_kv, c_norm, cmp_dst, HEAD_DIM as u32, true);
                            self.push_bf16(m, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                            self.push_rms_f32(m, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                            self.push_rope(m, cmp_dst, cs_va, self.sc.pos_ids, 1, HEAD_DIM as u32, 0, false);
                            self.push_rope(m, ik_dst, cs_va, self.sc.pos_ids, 1, INDEX_HEAD_DIM as u32, 0, true);
                            if is_tq_mode {
                                tq_written = Some((abs_first, m, dst_slot));
                            }
                        } else {
                            self.push_bf16(m, self.sc.norm_f16, c_wkv, self.sc.comp_kv, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                            if let Some(wg_va) = c_wgate {
                                self.push_bf16(m, self.sc.norm_f16, wg_va, self.sc.comp_sc, HEAD_DIM as u32, HIDDEN_DIM as u32, 1.0, 0.0, false);
                            }
                            let mut rope_pos_vec = [0u32; MAX_BATCH_M];
                            let mut first_cpos = 0usize;
                            let mut n_pairs = 0usize;
                            for mi in 0..m {
                                let pos = sub_pos + mi;
                                if pos % 2 == 1 {
                                    if n_pairs == 0 {
                                        first_cpos = pos / 2;
                                    }
                                    rope_pos_vec[n_pairs] = (((pos / 2) * 2).saturating_sub(self.dyn_rope_base)) as u32;
                                    n_pairs += 1;
                                }
                            }
                            if n_pairs > 0 {
                                let k_p2 = self.kb.compress_pool2.clone();
                                let row_b = (HEAD_DIM * 4) as u64;
                                if sub_pos % 2 == 1 {
                                    // First pair bridges previous odd state (`kv_st_va`, `sc_st_va`) with `mi = 0`.
                                    let mut pp0 = Vec::with_capacity(40);
                                    pu64(&mut pp0, kv_st_va); pu64(&mut pp0, self.sc.comp_kv);
                                    pu64(&mut pp0, sc_st_va); pu64(&mut pp0, self.sc.comp_sc);
                                    pu64(&mut pp0, self.sc.comp_pool);
                                    self.cmd.push(&k_p2, (2, 1, 1), pp0, true);
                                    if n_pairs > 1 {
                                        let mut ppb = Vec::with_capacity(40);
                                        pu64(&mut ppb, self.sc.comp_kv + row_b);
                                        pu64(&mut ppb, self.sc.comp_kv + 2 * row_b);
                                        pu64(&mut ppb, self.sc.comp_sc + row_b);
                                        pu64(&mut ppb, self.sc.comp_sc + 2 * row_b);
                                        pu64(&mut ppb, self.sc.comp_pool + row_b);
                                        self.cmd.push(&k_p2, (2, (n_pairs - 1) as u16, 1), ppb, false);
                                    }
                                } else {
                                    // Single batched launch for ALL `n_pairs` pairs (eliminates 256× kernel launches + CmdList split!).
                                    let mut ppb = Vec::with_capacity(40);
                                    pu64(&mut ppb, self.sc.comp_kv);
                                    pu64(&mut ppb, self.sc.comp_kv + row_b);
                                    pu64(&mut ppb, self.sc.comp_sc);
                                    pu64(&mut ppb, self.sc.comp_sc + row_b);
                                    pu64(&mut ppb, self.sc.comp_pool);
                                    self.cmd.push(&k_p2, (2, n_pairs as u16, 1), ppb, true);
                                }
                                self.push_ctrl_upload(CTRL_COMP_POS_OFF, self.sc.comp_pos_id, u32_bytes(&rope_pos_vec[..n_pairs]), 4096, false)?;
                                let abs_first = base_c + first_cpos;
                                let dst_slot = if !is_tq_mode {
                                    abs_first
                                } else if tq_direct_ok(&self.tq_gpu, first_cpos + n_pairs) {
                                    first_cpos
                                } else {
                                    if kv_base_pos == 0 {
                                        self.tq_flush_pending_ingest(src_idx)?;
                                        if let Some(ref mut tq) = self.tq_gpu { tq.direct_vram_valid[src_idx] = false; }
                                    }
                                    0usize
                                };
                                let cmp_dst = self.kv.compress_slot_va(src_idx, dst_slot);
                                let ik_dst = self.kv.index_k_slot_va(src_idx, dst_slot);
                                self.push_rms_f32(n_pairs, self.sc.comp_pool, c_norm, cmp_dst, HEAD_DIM as u32, true);
                                self.push_bf16(n_pairs, cmp_dst, wk_va, self.sc.idx_k_f32, INDEX_HEAD_DIM as u32, HEAD_DIM as u32, 1.0, 0.0, true);
                                self.push_rms_f32(n_pairs, self.sc.idx_k_f32, knorm_va, ik_dst, INDEX_HEAD_DIM as u32, true);
                                self.push_rope(n_pairs, cmp_dst, cs_va, self.sc.comp_pos_id, 1, HEAD_DIM as u32, 0, false);
                                self.push_rope(n_pairs, ik_dst, cs_va, self.sc.comp_pos_id, 1, INDEX_HEAD_DIM as u32, 0, true);
                                if is_tq_mode {
                                    tq_written = Some((abs_first, n_pairs, dst_slot));
                                }
                            }
                            self.cmd.exec(&mut self.dev)?;
                            if (sub_pos + m) % 2 == 1 {
                                let last_off = ((m - 1) * HEAD_DIM * 4) as u64;
                                self.dev.dma_copy_batch_sync(&[
                                    (kv_st_va, self.sc.comp_kv + last_off, HEAD_DIM * 4),
                                    (sc_st_va, self.sc.comp_sc + last_off, HEAD_DIM * 4),
                                ])?;
                            }
                        }
                        if let Some((fc, nn, vbase)) = tq_written {
                            let is_fp4_native = self.tq_gpu.as_ref().map(|tq| tq.fp4_native).unwrap_or(false);
                            let lazy_direct = kv_base_pos == 0
                                && !is_fp4_native
                                && self.tq_gpu.as_ref()
                                    .map(|tq| tq.direct_vram_valid[src_idx] && fc + nn <= bank_cap)
                                    .unwrap_or(false);
                            if lazy_direct {
                                if let Some(ref mut tq) = self.tq_gpu {
                                    tq.logical_clen[src_idx] = tq.logical_clen[src_idx].max(fc + nn);
                                }
                            } else {
                                if !is_fp4_native {
                                    self.cmd.exec(&mut self.dev)?;
                                }
                                self.tq_ingest_new_slots(src_idx, fc, nn, vbase)?;
                            }
                        }
                    }

                    let c_topk = new_clen.min(INDEX_TOPK);
                    let total_cols = ((WINDOW_SIZE + c_topk + 7) / 8) * 8;
                    if let Some((iwqb_w, iwqb_s, iwp, _, _)) = idx_meta {
                        let min_win = if layer_id >= CED_DECODER_START_LAYER {
                            eff_ced_tail_min_pos.unwrap_or(0)
                        } else {
                            0
                        };
                        let widxs = build_window_topk_idxs_ring(sub_pos, m, ring_cap, min_win);
                        let tq_fast_fp16_idx = is_tq_mode && tq_direct_ok(&self.tq_gpu, new_clen) && ih_loc == 8;
                        if is_tq_mode && !tq_fast_fp16_idx {
                            if new_clen > INDEX_TOPK {
                                self.push_fp8(m, self.sc.qr_f16, iwqb_w, iwqb_s, self.sc.idx_q_f32, ih_loc * INDEX_HEAD_DIM as u32, Q_LORA_RANK as u32, 1.0, 0.0, true);
                                let w_scale = (INDEX_HEAD_DIM as f32).powf(-0.5) * (N_INDEX_HEADS as f32).powf(-0.5);
                                self.push_bf16(m, self.sc.norm_f16, iwp, self.sc.idx_w_f32, ih_loc, HIDDEN_DIM as u32, w_scale, 0.0, false);
                                self.push_f32_to_f16(self.sc.idx_q_f32, self.sc.idx_q_f16, m_u32 * ih_loc * INDEX_HEAD_DIM as u32, true);
                                self.push_rope(m, self.sc.idx_q_f16, cs_va, self.sc.pos_ids, ih_loc, INDEX_HEAD_DIM as u32, 0, true);
                                self.cmd.exec(&mut self.dev)?;
                            }
                            let tq_slices = self.tq_index_and_gather_prefill_at(
                                src_idx, layer_id, sub_pos, m, ratio, new_clen, &widxs, total_cols, base_c, ring_cap,
                            )?;
                            self.shared_topk_cols = total_cols;
                            saved_topk_chunks[chunk_idx] = (total_cols, tq_slices);
                        } else {
                            let mut combined = vec![-1i32; m * total_cols];
                            for mi in 0..m {
                                combined[mi * total_cols..mi * total_cols + WINDOW_SIZE]
                                    .copy_from_slice(&widxs[mi * WINDOW_SIZE..(mi + 1) * WINDOW_SIZE]);
                            }
                            if new_clen <= INDEX_TOPK {
                                for mi in 0..m {
                                    let reach = (sub_pos + mi + 1) / ratio;
                                    for t in 0..reach.min(new_clen) {
                                        combined[mi * total_cols + WINDOW_SIZE + t] = (ring_cap + t) as i32;
                                    }
                                }
                            } else {
                                self.push_fp8(m, self.sc.qr_f16, iwqb_w, iwqb_s, self.sc.idx_q_f32, ih_loc * INDEX_HEAD_DIM as u32, Q_LORA_RANK as u32, 1.0, 0.0, true);
                                let w_scale = (INDEX_HEAD_DIM as f32).powf(-0.5) * (N_INDEX_HEADS as f32).powf(-0.5);
                                self.push_bf16(m, self.sc.norm_f16, iwp, self.sc.idx_w_f32, ih_loc, HIDDEN_DIM as u32, w_scale, 0.0, false);
                                self.push_f32_to_f16(self.sc.idx_q_f32, self.sc.idx_q_f16, m_u32 * ih_loc * INDEX_HEAD_DIM as u32, true);
                                self.push_rope(m, self.sc.idx_q_f16, cs_va, self.sc.pos_ids, ih_loc, INDEX_HEAD_DIM as u32, 0, true);
                                if ih_loc == 8 && self.tp == 4 && self.gpu_topk && new_clen > 4096 {
                                    // Way B: Time-Sharded Exact-FP16 32-Head `HMMA.884` + GPU Radix Top-512!
                                    // 4× fewer HBM2 reads/GPU, 0 BF16 truncation, 28× less PCIe traffic, 80× less CPU work!
                                    self.cmd.exec(&mut self.dev)?;
                                    let q_words_rank = m * 8 * (INDEX_HEAD_DIM / 2);
                                    self.dev.dma_copy(self.ar_out_va, self.sc.idx_q_f16, q_words_rank * 4)?;
                                    self.hub.all_gather_transpose_bf16_parallel(self.rank, m, 8 * INDEX_HEAD_DIM, &self.cpu_pool);
                                    let q_all_va = pf_mx; // 10 MiB free during Phase A1 (`m<=512` -> `<=4 MiB`)
                                    let w_all_va = pf_mx + (8 * 1024 * 1024) as u64; // `<=64 KiB`
                                    self.dev.dma_copy(q_all_va, self.ar_in_va, m * N_INDEX_HEADS * INDEX_HEAD_DIM * 2)?;

                                    let w_floats_rank = m * 8;
                                    self.dev.dma_copy(self.ar_out_va, self.sc.idx_w_f32, w_floats_rank * 4)?;
                                    self.hub.all_gather_f32(self.rank, w_floats_rank);
                                    let w_flat = self.read_ar_in_f32(4 * w_floats_rank).to_vec();
                                    let mut w_all = vec![0.0f32; m * N_INDEX_HEADS];
                                    for r in 0..4usize {
                                        for mi in 0..m {
                                            let s_off = (r * m + mi) * 8;
                                            let d_off = mi * N_INDEX_HEADS + r * 8;
                                            w_all[d_off..d_off + 8].copy_from_slice(&w_flat[s_off..s_off + 8]);
                                        }
                                    }
                                    upload_vram_chunked(&mut self.dev, self.stg_id, w_all_va, f32_bytes(&w_all))?;

                                    let q_chunk = (new_clen + 3) / 4;
                                    let q_start = (self.rank * q_chunk).min(new_clen);
                                    let q_end = ((self.rank + 1) * q_chunk).min(new_clen);
                                    let q_cnt = q_end.saturating_sub(q_start);
                                    let k_slice_va = self.kv.index_k_va(src_idx) + ((base_c + q_start) * INDEX_HEAD_DIM * 2) as u64;
                                    let pair_floats = INDEX_TOPK * 2;
                                    let max_ar_floats = (15 * 1024 * 1024) / 4;
                                    let max_ag_cm = (max_ar_floats / (4 * pair_floats)).max(1);
                                    let idx_scratch_cap_floats = (pf.max_c * HIDDEN_DIM * 2) / 4;
                                    // PR #39: Rank-invariant Way-B `batch_cm` from `q_chunk = ceil(new_clen / 4)`!
                                    let batch_cm = plan_wayb_indexer_batch_cm(
                                        new_clen,
                                        4,
                                        idx_scratch_cap_floats,
                                        max_ag_cm,
                                        m,
                                    );
                                    let mut im0 = 0usize;
                                    while im0 < m {
                                        let cm = (m - im0).min(batch_cm);
                                        if q_cnt > 0 {
                                            let k_h32 = self.kb.indexer_fp16_hmma_32h.clone();
                                            let mut pi = Vec::with_capacity(36);
                                            pu64(&mut pi, q_all_va + (im0 * N_INDEX_HEADS * INDEX_HEAD_DIM * 2) as u64);
                                            pu64(&mut pi, k_slice_va);
                                            pu64(&mut pi, w_all_va + (im0 * N_INDEX_HEADS * 4) as u64);
                                            pu64(&mut pi, idx_scratch_va);
                                            pu32(&mut pi, q_cnt as u32);
                                            self.cmd.push(&k_h32, (((q_cnt + 63) / 64) as u32, cm as u16, 1), pi, true);
                                            self.push_topk512_f32_rows(
                                                idx_scratch_va,
                                                self.ar_out_va,
                                                cm,
                                                q_cnt,
                                                sub_pos + im0,
                                                ratio,
                                                0,
                                                q_start as u32,
                                                true,
                                            );
                                            self.cmd.exec(&mut self.dev)?;
                                        } else {
                                            let out_f32 = unsafe {
                                                std::slice::from_raw_parts_mut(
                                                    self.dev.buf_mut(self.ar_out_id).cpu_ptr as *mut f32,
                                                    cm * pair_floats,
                                                )
                                            };
                                            for i in 0..(cm * INDEX_TOPK) {
                                                out_f32[2 * i] = f32::from_bits(u32::MAX);
                                                out_f32[2 * i + 1] = f32::NEG_INFINITY;
                                            }
                                        }
                                        self.hub.all_gather_f32(self.rank, cm * pair_floats);
                                        let gathered_ptr = self.dev.buf(self.ar_in_id).cpu_ptr as usize;
                                        let cmb_ptr = combined.as_mut_ptr() as usize;
                                        self.cpu_pool.parallel_for_numa(self.rank, Some(self.numa_node), cm, 2, |lo, hi| {
                                            let mut global_cands: Vec<(usize, f32)> = Vec::with_capacity(4 * INDEX_TOPK);
                                            let mut top: Vec<usize> = Vec::with_capacity(INDEX_TOPK);
                                            for ri in lo..hi {
                                                let mi = im0 + ri;
                                                let reach = (sub_pos + mi + 1) / ratio;
                                                global_cands.clear();
                                                for r in 0..4usize {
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
                                                top.clear();
                                                for &(t, _) in &global_cands {
                                                    top.push(t);
                                                }
                                                top.sort_unstable();
                                                let dst = unsafe {
                                                    std::slice::from_raw_parts_mut((cmb_ptr as *mut i32).add(mi * total_cols), total_cols)
                                                };
                                                for (si, &t) in top.iter().enumerate() {
                                                    dst[WINDOW_SIZE + si] = (ring_cap + t) as i32;
                                                }
                                            }
                                        });
                                        im0 += cm;
                                    }
                                } else if ih_loc == 8 {
                                    // Ping-Pong Overlapped `HMMA.884` FP16 Tensor Core Indexer (`<= 256` slices):
                                    // GPU computes `indexer(si+1) + pack_bf16(si+1)` 100% CONCURRENTLY with `COPY2 D2H(si)` + `CPU AR(si) + top-k(si)`!
                                    const PF_IDX_SCRATCH_HALF: u64 = 40 * 1024 * 1024;
                                    const PF_IDX_MY_HALF: u64 = 10 * 1024 * 1024;
                                    let max_im = (10_000_000usize / (2 * new_clen.max(1))).clamp(1, 256).min(m);
                                    let n_idx_sl = (m + max_im - 1) / max_im;
                                    let push_idx_slice = |ctx: &mut RankCtx, sl: usize| -> Result<Option<u32>, String> {
                                        let im0 = sl * max_im;
                                        let cm = (m - im0).min(max_im);
                                        let p = sl & 1;
                                        let scr_va = idx_scratch_va + (p as u64) * PF_IDX_SCRATCH_HALF;
                                        let my_va = pf_my + (p as u64) * PF_IDX_MY_HALF;
                                        let k_hm = ctx.kb.indexer_fp16_hmma.clone();
                                        let mut pi = Vec::with_capacity(40);
                                        pu64(&mut pi, ctx.sc.idx_q_f16 + (im0 * 8 * INDEX_HEAD_DIM * 2) as u64);
                                        pu64(&mut pi, ctx.kv.index_k_va(src_idx) + (base_c * INDEX_HEAD_DIM * 2) as u64);
                                        pu64(&mut pi, ctx.sc.idx_w_f32 + (im0 * 8 * 4) as u64);
                                        pu64(&mut pi, scr_va);
                                        pu32(&mut pi, new_clen as u32);
                                        pu32(&mut pi, cm as u32);
                                        ctx.cmd.push(&k_hm, (((new_clen + 63) / 64) as u32, ((cm + 3) / 4) as u16, 1), pi, true);
                                        ctx.push_f32_to_bf16_pack(scr_va, my_va, ((cm * new_clen + 3) / 4) as u32, true);
                                        ctx.cmd.kick_async(&mut ctx.dev)
                                    };
                                    let mut prev_idx_gpu = push_idx_slice(self, 0)?;
                                    for sl in 0..n_idx_sl {
                                        let im0 = sl * max_im;
                                        let cm = (m - im0).min(max_im);
                                        let p = sl & 1;
                                        let byte_off = p * AR_PING_STRIDE;
                                        let my_va = pf_my + (p as u64) * PF_IDX_MY_HALF;
                                        if let Some(gs) = prev_idx_gpu.take() {
                                            self.dev.compute_wait(gs)?;
                                        }
                                        let d2h_sem = self.dev.dma_copy_async(
                                            self.ar_out_va + byte_off as u64,
                                            my_va,
                                            cm * new_clen * 2,
                                        );
                                        if sl + 1 < n_idx_sl {
                                            prev_idx_gpu = push_idx_slice(self, sl + 1)?;
                                        }
                                        self.dev.dma_wait(d2h_sem)?;
                                        self.ar_sum_bf16_offset(byte_off, cm * new_clen);
                                        let sc_u16_ptr = (self.dev.buf(self.ar_in_id).cpu_ptr as usize) + byte_off;
                                        if self.tp == 4 && cm >= 8 {
                                            // 4× sharded NUMA-local top-k: each rank computes `cm/4` rows on its local socket
                                            // (eliminates 4× duplicate work & cross-socket pool contention!), then 1 tiny AllGather!
                                            let r_chunk = (cm + 3) / 4;
                                            let r_lo = (self.rank * r_chunk).min(cm);
                                            let r_hi = ((self.rank + 1) * r_chunk).min(cm);
                                            let r_cnt = r_hi.saturating_sub(r_lo);
                                            let out_i32_ptr = self.dev.buf_mut(self.ar_out_id).cpu_ptr as usize;
                                            unsafe {
                                                std::slice::from_raw_parts_mut(out_i32_ptr as *mut i32, r_chunk * INDEX_TOPK).fill(-1);
                                            }
                                            if r_cnt > 0 {
                                                self.cpu_pool.parallel_for_numa(self.rank, Some(self.numa_node), r_cnt, 2, |lo, hi| {
                                                    let mut ords: Vec<u16> = Vec::with_capacity(new_clen);
                                                    let mut eq_hi: Vec<(u16, u32)> = Vec::with_capacity(1024);
                                                    let mut top: Vec<usize> = Vec::with_capacity(INDEX_TOPK);
                                                    for rel in lo..hi {
                                                        let ri = r_lo + rel;
                                                        let mi = im0 + ri;
                                                        let reach = (sub_pos + mi + 1) / ratio;
                                                        let lim = reach.min(new_clen);
                                                        let row = unsafe {
                                                            std::slice::from_raw_parts((sc_u16_ptr as *const u16).add(ri * new_clen), lim)
                                                        };
                                                        select_topk_bf16_hist(row, INDEX_TOPK, &mut ords, &mut eq_hi, &mut top);
                                                        let dst = unsafe {
                                                            std::slice::from_raw_parts_mut(
                                                                (out_i32_ptr as *mut i32).add(rel * INDEX_TOPK),
                                                                INDEX_TOPK,
                                                            )
                                                        };
                                                        for (si, &t) in top.iter().enumerate() {
                                                            dst[si] = (ring_cap + t) as i32;
                                                        }
                                                    }
                                                });
                                            }
                                            self.hub.all_gather_f32(self.rank, r_chunk * INDEX_TOPK);
                                            let gathered = unsafe {
                                                std::slice::from_raw_parts(
                                                    self.dev.buf(self.ar_in_id).cpu_ptr as *const i32,
                                                    4 * r_chunk * INDEX_TOPK,
                                                )
                                            };
                                            for ri in 0..cm {
                                                let src_off = ri * INDEX_TOPK;
                                                let dst_off = (im0 + ri) * total_cols + WINDOW_SIZE;
                                                combined[dst_off..dst_off + INDEX_TOPK]
                                                    .copy_from_slice(&gathered[src_off..src_off + INDEX_TOPK]);
                                            }
                                        } else {
                                            let cmb_ptr = combined.as_mut_ptr() as usize;
                                            self.cpu_pool.parallel_for(self.rank, cm, 4, |lo, hi| {
                                                let mut ords: Vec<u16> = Vec::with_capacity(new_clen);
                                                let mut eq_hi: Vec<(u16, u32)> = Vec::with_capacity(1024);
                                                let mut top: Vec<usize> = Vec::with_capacity(INDEX_TOPK);
                                                for ri in lo..hi {
                                                    let mi = im0 + ri;
                                                    let reach = (sub_pos + mi + 1) / ratio;
                                                    let lim = reach.min(new_clen);
                                                    let row = unsafe {
                                                        std::slice::from_raw_parts((sc_u16_ptr as *const u16).add(ri * new_clen), lim)
                                                    };
                                                    select_topk_bf16_hist(row, INDEX_TOPK, &mut ords, &mut eq_hi, &mut top);
                                                    let dst = unsafe {
                                                        std::slice::from_raw_parts_mut((cmb_ptr as *mut i32).add(mi * total_cols), total_cols)
                                                    };
                                                    for (si, &t) in top.iter().enumerate() {
                                                        dst[WINDOW_SIZE + si] = (ring_cap + t) as i32;
                                                    }
                                                }
                                            });
                                        }
                                    }
                                } else {
                                    let max_im = ((15 * 1024 * 1024) / (4 * new_clen.max(1))).clamp(1, m);
                                    let mut im0 = 0usize;
                                    while im0 < m {
                                        let cm = (m - im0).min(max_im);
                                        let k_isc = self.kb.indexer_score.clone();
                                        let mut pi = Vec::with_capacity(40);
                                        pu64(&mut pi, self.sc.idx_q_f16 + (im0 * ih_loc as usize * INDEX_HEAD_DIM * 2) as u64);
                                        pu64(&mut pi, self.kv.index_k_va(src_idx) + (base_c * INDEX_HEAD_DIM * 2) as u64);
                                        pu64(&mut pi, self.sc.idx_w_f32 + (im0 * ih_loc as usize * 4) as u64);
                                        pu64(&mut pi, self.ar_out_va);
                                        pu32(&mut pi, ih_loc); pu32(&mut pi, new_clen as u32);
                                        self.cmd.push(&k_isc, (((new_clen + 7) / 8) as u32, cm as u16, 1), pi, true);
                                        self.cmd.exec(&mut self.dev)?;
                                        self.ar_sum(cm * new_clen);
                                        let sc_ptr = self.dev.buf(self.ar_in_id).cpu_ptr as usize;
                                        let cmb_ptr = combined.as_mut_ptr() as usize;
                                        self.cpu_pool.parallel_for(self.rank, cm, 4, |lo, hi| {
                                            for ri in lo..hi {
                                                let mi = im0 + ri;
                                                let reach = (sub_pos + mi + 1) / ratio;
                                                let lim = reach.min(new_clen);
                                                let row = unsafe {
                                                    std::slice::from_raw_parts((sc_ptr as *const f32).add(ri * new_clen), lim)
                                                };
                                                let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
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
                                                for (si, &t) in top.iter().enumerate() {
                                                    dst[WINDOW_SIZE + si] = (ring_cap + t) as i32;
                                                }
                                            }
                                        });
                                        im0 += cm;
                                    }
                                }
                            }
                            self.shared_topk_cols = total_cols;
                            saved_topk_chunks[chunk_idx] = (total_cols, vec![(0, m, combined, Vec::new())]);
                        }
                    } else {
                        self.shared_topk_cols = saved_topk_chunks[chunk_idx].0;
                    }
                    (
                        win_va_layer,
                        self.kv.compress_kv_va(src_idx) + (base_c * HEAD_DIM * 2) as u64,
                        ring_cap as u32,
                        self.shared_topk_cols,
                    )
                };
                if prof_pf {
                    self.cmd.exec(&mut self.dev)?;
                    pf_comp_idx_us += t_ci.elapsed().as_secs_f64() * 1e6;
                }

                // MLA Sparse Attention via `HMMA.884` FlashMLA Tensor Cores (`~15×` faster!) across 1+ zero-drop slices!
                let t_mw = Instant::now();
                let is_foll_tq = ratio > 0 && idx_meta.is_none() && self.tq_gpu.is_some();
                let slices_ref: &[(usize, usize, Vec<i32>, Vec<u16>)] = if ratio == 0 {
                    &attn_slices
                } else {
                    &saved_topk_chunks[chunk_idx].1
                };
                for (si, (s0, s1, ref scmb, ref stq_f16)) in slices_ref.iter().enumerate() {
                    let sm = s1 - s0;
                    if !stq_f16.is_empty() {
                        let t_td = Instant::now();
                        upload_vram_chunked(&mut self.dev, self.stg_id, cmp_kv_va, u16_bytes(stq_f16))?;
                        if prof_pf && is_foll_tq { pf_tq_dec_us += t_td.elapsed().as_secs_f64() * 1e6; }
                    }
                    // VRAM-resident `pf_topk`: source layers upload ONCE, all 32 follower layers read VRAM (`-320 ms`!)
                    let can_cache_topk_vram = ratio > 0 && slices_ref.len() == 1 && stq_f16.is_empty();
                    let topk_va_use = if can_cache_topk_vram {
                        let v_off = (sub_off * (WINDOW_SIZE + INDEX_TOPK + 16) * 4) as u64;
                        if idx_meta.is_some() {
                            upload_vram_chunked(&mut self.dev, self.stg_id, pf_topk + v_off, i32_bytes(scmb))?;
                        }
                        pf_topk + v_off
                    } else {
                        upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.topk_idxs, i32_bytes(scmb))?;
                        self.sc.topk_idxs
                    };
                    let q_sl = self.sc.q_f16 + (*s0 * h_loc as usize * HEAD_DIM * 2) as u64;
                    let o_sl = self.sc.o_f16 + (*s0 * h_loc as usize * HEAD_DIM * 2) as u64;
                    let (cmp_kv_va_use, cmp_kv_s_va) = if ratio > 0 {
                        let base_c = kv_base_pos / ratio;
                        if let Some(ref tq) = self.tq_gpu {
                            if tq.fp4_native {
                                let s_idx = layer_kv_source_idx(layer_id).unwrap();
                                (
                                    tq.fp4_kv_q_va[s_idx] + (base_c * (HEAD_DIM / 2)) as u64,
                                    Some(tq.fp4_kv_s_va[s_idx] + (base_c * (HEAD_DIM / 16)) as u64),
                                )
                            } else {
                                (cmp_kv_va, None)
                            }
                        } else {
                            (cmp_kv_va, None)
                        }
                    } else {
                        (cmp_kv_va, None)
                    };
                    // PR #39 (`OBS-24`) + PR #40 (`OBS-27`): Unconditionally validate `scmb` indices against
                    // `ring_cap` + remaining `fp4_cap` from `base_c` BEFORE launching MLA!
                    let fp4_cap_opt = if ratio > 0 && cmp_kv_s_va.is_some() {
                        let base_c = kv_base_pos / ratio;
                        self.tq_gpu
                            .as_ref()
                            .map(|tq| tq.fp4_kv_cap[layer_kv_source_idx(layer_id).unwrap()].saturating_sub(base_c))
                    } else {
                        None
                    };
                    if ratio == 0 || idx_meta.is_some() {
                        if let Err((bad_i, bad_v)) = validate_topk_indices_bounds_ring(scmb, ratio, ring_cap, fp4_cap_opt) {
                            return Err(format!(
                                "PR39 topk_idxs bounds guard tripped (R={} L={layer_id} ring={live_ring_idx} cap={ring_cap} sub_off={sub_off} sub_pos={sub_pos} sm={sm} topk_cols={topk_cols} idx={bad_i} val={bad_v} (0x{:08x}) fp4_cap={fp4_cap_opt:?})",
                                self.rank,
                                bad_v as u32,
                            ));
                        }
                    }
                    if !self.dev.va_bounds_ok(topk_va_use, sm * topk_cols * 4) {
                        return Err(format!(
                            "PR39 topk_va_use VA guard tripped (R={} L={layer_id} sub_off={sub_off} sm={sm}): {}",
                            self.rank,
                            self.dev.describe_va(topk_va_use, sm * topk_cols * 4),
                        ));
                    }
                    if std::env::var_os("VOLTA_TRACE_SYNC").is_some() {
                        let fp4_cap_s = fp4_cap_opt.unwrap_or(0);
                        let mut bad_vram: Option<(usize, i32, i32)> = None;
                        let mut rb = vec![0u8; scmb.len() * 4];
                        if download_vram_chunked(&mut self.dev, self.stg_id, topk_va_use, &mut rb).is_ok() {
                            for (ii, &hv) in scmb.iter().enumerate() {
                                let vv = i32::from_le_bytes(rb[ii * 4..ii * 4 + 4].try_into().unwrap());
                                if vv != hv {
                                    bad_vram = Some((ii, hv, vv));
                                    break;
                                }
                            }
                        }
                        let q_ok = self.dev.va_bounds_ok(q_sl, sm * h_loc as usize * HEAD_DIM * 2);
                        let o_ok = self.dev.va_bounds_ok(o_sl, sm * h_loc as usize * HEAD_DIM * 2);
                        let win_ok = self.dev.va_bounds_ok(win_kv_va, ring_cap * HEAD_DIM * 2);
                        let cmp_ok = cmp_kv_va_use == 0
                            || self.dev.va_bounds_ok(
                                cmp_kv_va_use,
                                if cmp_kv_s_va.is_some() { fp4_cap_s * (HEAD_DIM / 2) } else { 1024 },
                            );
                        let cmps_ok = cmp_kv_s_va
                            .map(|sv| self.dev.va_bounds_ok(sv, fp4_cap_s * (HEAD_DIM / 16)))
                            .unwrap_or(true);
                        if bad_vram.is_some() || !(q_ok && o_ok && win_ok && cmp_ok && cmps_ok) {
                            return Err(format!(
                                "[PR39-TRACE R={} L={layer_id} sub_off={sub_off} sub_pos={sub_pos} sm={sm} c_len={c_len} bad_vram={bad_vram:?} q_ok={q_ok} o_ok={o_ok} win_ok={win_ok} cmp_ok={cmp_ok}({}) cmps_ok={cmps_ok}]",
                                self.rank,
                                self.dev.describe_va(cmp_kv_va_use, 256),
                            ));
                        }
                    }
                    self.push_mla_attn(q_sl, win_kv_va, o_sl, sink, topk_va_use, h_loc, topk_cols, sm, win_offset, cmp_kv_va_use, cmp_kv_s_va, true);
                    if si + 1 < slices_ref.len() {
                        self.cmd.exec(&mut self.dev)?;
                    }
                }
                self.push_rope(m, self.sc.o_f16, cs_va, self.sc.pos_ids, h_loc, HEAD_DIM as u32, 1, true);

                // Grouped `wo_a` (`fp8_hmma128` CONCURRENT across all `g_loc` groups!) -> `wo_b` -> `BF16` AllReduce
                if m >= 64 && m % 64 == 0 {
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
                } else {
                    let xs = (g_loc * 4096 * 2) as u32;
                    let ys = (g_loc * O_LORA_RANK * 4) as u32;
                    for g in 0..g_loc {
                        let x_va = self.sc.o_f16 + (g * 4096 * 2) as u64;
                        let w_va = woa_w + (g * O_LORA_RANK * 4096) as u64;
                        let s_va = woa_s + (g * (O_LORA_RANK / 32) * (4096 / 32)) as u64;
                        let y_va = self.sc.olora_f32 + (g * O_LORA_RANK * 4) as u64;
                        self.push_fp8_strided(m, x_va, w_va, s_va, y_va, O_LORA_RANK as u32, 4096, xs, ys, 1.0, 0.0, g == 0);
                    }
                }
                let olora_k = (g_loc * O_LORA_RANK) as u32;
                self.push_f32_to_f16(self.sc.olora_f32, self.sc.olora_f16, m_u32 * olora_k, true);
                self.push_fp8(m, self.sc.olora_f16, wob_w, wob_s, self.sc.sub_f32, HIDDEN_DIM as u32, olora_k, 1.0, 0.0, true);
                if use_pipelined_a1 {
                    // Pack `wo_b` FP32 -> BF16 into lower half of VRAM `pf_fout` (900 GB/s HBM2, 0 PCIe stalls inside A1.1!)
                    self.push_f32_to_bf16_pack(
                        self.sc.sub_f32,
                        pf_fout + (sub_off * HIDDEN_DIM * 2) as u64,
                        (m * HIDDEN_DIM / 4) as u32,
                        true,
                    );
                    let has_a1_ar = !is_source_idx_layer && ready_for_ar.is_some();
                    let has_c_ar = next_m > 0 && pending_phase_c.is_some();
                    if has_a1_ar || has_c_ar {
                        // Overlap prev chunk's A1 AR + NEXT chunk's deferred Phase C AR (`0.6–1.2 ms`) inside GPU `attn+mla_wo` (`1.25–2.2 ms`)!
                        let mla_sem = self.cmd.kick_async(&mut self.dev)?;
                        if has_a1_ar {
                            if let Some((ar_off, ar_m)) = ready_for_ar.take() {
                                self.run_a1_ar_inplace(pf_fout, ar_off, ar_m, step_a12)?;
                            }
                        }
                        if has_c_ar {
                            if let Some(ref mut def) = pending_phase_c {
                                self.run_phase_c_ar_inplace(
                                    pf_fnorm,
                                    next_off,
                                    next_m,
                                    def.step_c,
                                    &def.cpu_uniq_toks,
                                    &def.cpu_delta,
                                    &mut def.cpu_cursor,
                                )?;
                            }
                        }
                        if let Some(gs) = mla_sem {
                            self.dev.compute_wait(gs)?;
                        }
                    } else {
                        self.cmd.exec(&mut self.dev)?;
                    }
                    ready_for_ar = Some((sub_off, m));
                    if prof_pf { pf_mla_wo_us += t_mw.elapsed().as_secs_f64() * 1e6; }
                } else {
                    self.push_copy_f32_vec4(self.sc.sub_f32, self.ar_out_va, (m * HIDDEN_DIM / 4) as u32, true);
                    self.cmd.exec(&mut self.dev)?;
                    if prof_pf { pf_mla_wo_us += t_mw.elapsed().as_secs_f64() * 1e6; }
                    let t_aa = Instant::now();
                    self.ar_sum_ablate_focus(m * HIDDEN_DIM, m, ablate_scale, Some(layer_id));
                    if layer_countersteer {
                        self.apply_countersteer_inplace_on_ar_in(layer_id, sub_pos, m);
                    }
                    if prof_pf { pf_ar_attn_us += t_aa.elapsed().as_secs_f64() * 1e6; }
                    let t_gs = Instant::now();
                    self.push_copy_f32_vec4(self.ar_in_va, self.sc.sub_f32, (m * HIDDEN_DIM / 4) as u32, true);
                    let k_hcp = self.kb.hc_post.clone();
                    let mut p = Vec::with_capacity(44);
                    pu64(&mut p, self.sc.sub_f32); pu64(&mut p, hc_slice_va); pu64(&mut p, self.sc.attn_post);
                    pu64(&mut p, self.sc.attn_comb); pu64(&mut p, hc_slice_va); pu32(&mut p, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hcp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
                    let fnorm_slice = pf_fnorm + (sub_off * HIDDEN_DIM * 2) as u64;
                    let fpre_slice = pf_ffn_pre + (sub_off * HC_MULT * 4) as u64;
                    let fpost_slice = pf_ffn_post + (sub_off * HC_MULT * 4) as u64;
                    let fcomb_slice = pf_ffn_comb + (sub_off * 16 * 4) as u64;
                    self.push_hc_mixes_proj(m, hc_slice_va, hc_ffn, true);
                    let k_hp = self.kb.hc_pre.clone();
                    let mut p = Vec::with_capacity(28);
                    pu64(&mut p, hc_slice_va); pu64(&mut p, self.sc.attn_pre); pu64(&mut p, self.sc.sub_f32);
                    pu32(&mut p, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, false);
                    self.push_hc_mixes_sinkhorn(m, hc_fsc, hc_fbs, fpre_slice, fpost_slice, fcomb_slice, true);
                    self.push_rms_f32(m, self.sc.sub_f32, fnorm, fnorm_slice, HIDDEN_DIM as u32, false);
                    self.cmd.exec(&mut self.dev)?;
                    if prof_pf { pf_gate_sh_us += t_gs.elapsed().as_secs_f64() * 1e6; }
                }
                sub_off += m;
                chunk_idx += 1;
            }

            // All `c_len` tokens of previous layer's deferred Phase C are now applied in `pf_hc_x`!
            if let Some(def) = pending_phase_c.take() {
                debug_assert_eq!(def.cpu_cursor, def.cpu_uniq_toks.len());
            }

            // ---- Phase A1.2: Drain Final Chunk AR (`1/32` of tokens!) + Single Pure-HBM2 `hc_post_bf16/hc_ffn/rms` Batch! ----
            if use_pipelined_a1 {
                let t_a12 = Instant::now();
                if let Some((ar_off, ar_m)) = ready_for_ar.take() {
                    self.run_a1_ar_inplace(pf_fout, ar_off, ar_m, step_a12)?;
                }
                let mut s_off = tok_start;
                while s_off < c_len {
                    let bound = hc_split_chunk_bound(s_off, c_len, pf.hc_split);
                    let hm = (bound - s_off).min(MAX_BATCH_M);
                    let vram_in_va = pf_fout + (s_off * HIDDEN_DIM * 2) as u64;
                    let h_hc = pf.hc_x_va(s_off);
                    let h_fn = pf_fnorm + (s_off * HIDDEN_DIM * 2) as u64;
                    let h_pre = pf_ffn_pre + (s_off * HC_MULT * 4) as u64;
                    let h_post = pf_ffn_post + (s_off * HC_MULT * 4) as u64;
                    let h_comb = pf_ffn_comb + (s_off * 16 * 4) as u64;
                    if self.cmd.items.len() >= 900 {
                        self.cmd.exec(&mut self.dev)?;
                    }
                    let k_hcb = self.kb.hc_post_bf16.clone();
                    let mut p = Vec::with_capacity(44);
                    pu64(&mut p, vram_in_va);
                    pu64(&mut p, h_hc);
                    pu64(&mut p, h_post);
                    pu64(&mut p, h_comb);
                    pu64(&mut p, h_hc);
                    pu32(&mut p, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hcb, ((HIDDEN_DIM / 1024) as u32, hm as u16, 1), p, true);

                    self.push_hc_mixes_proj(hm, h_hc, hc_ffn, true);
                    let k_hp = self.kb.hc_pre.clone();
                    let mut p2 = Vec::with_capacity(28);
                    pu64(&mut p2, h_hc); pu64(&mut p2, h_pre); pu64(&mut p2, self.sc.sub_f32);
                    pu32(&mut p2, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, hm as u16, 1), p2, false);
                    self.push_hc_mixes_sinkhorn(hm, hc_fsc, hc_fbs, h_pre, h_post, h_comb, true);
                    self.push_rms_f32(hm, self.sc.sub_f32, fnorm, h_fn, HIDDEN_DIM as u32, false);
                    s_off += hm;
                }
                self.cmd.exec(&mut self.dev)?;
                if prof_pf { pf_ar_attn_us += t_a12.elapsed().as_secs_f64() * 1e6; }
            }

            // ---- Phase A2: Whole-Batch (`m_b <= 1024`) `bf16_hmma64` Gate + `fp8_hmma128` Shared FFN + Ping-Pong CPU Bucketing! ----
            let t_gs2 = Instant::now();
            let mut g_off = tok_start;
            let mut g_idx = 0usize;
            let mut prev_a2: Option<(usize, usize, usize, Option<u32>)> = None;
            while g_off < c_len {
                let rem = c_len - g_off;
                let m_b = if rem >= PF_MOE_MAX_BATCH {
                    PF_MOE_MAX_BATCH
                } else if rem >= 128 {
                    (rem / 128) * 128
                } else if rem >= 64 {
                    64
                } else {
                    rem.min(16)
                };
                let mb_u32 = m_b as u32;
                let fnorm_slice = pf_fnorm + (g_off * HIDDEN_DIM * 2) as u64;
                let fout_slice = pf_fout + (g_off * HIDDEN_DIM * 4) as u64;
                let cur_slot_off = ROUTER_SYSMEM_OFF + (g_idx & 1) * (PF_ROUTER_RW_DELTA * 2);

                // Wait for previous GPU chunk BEFORE overwriting shared `pf_my/mg/mu/mh`, then immediately kick NEXT chunk
                // while CPU buckets previous chunk's `(eids, rw)` from the disjoint ping-pong router slot!
                let prev_done = if let Some((pg_off, pm_b, pslot_off, psem)) = prev_a2.take() {
                    if let Some(gs) = psem {
                        self.dev.compute_wait(gs)?;
                    }
                    Some((pg_off, pm_b, pslot_off))
                } else {
                    None
                };

                self.push_bf16(m_b, fnorm_slice, gate_w, pf_my, N_ROUTED_EXPERTS as u32, HIDDEN_DIM as u32, 1.0, 0.0, true);
                self.push_fp8(m_b, fnorm_slice, sh1_w, sh1_s, pf_mg, sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);
                self.push_fp8(m_b, fnorm_slice, sh3_w, sh3_s, pf_mu, sh_loc, HIDDEN_DIM as u32, 1.0, 0.0, false);

                let eids_sys_va = self.ar_out_va + cur_slot_off as u64;
                let rw_sys_va = self.ar_out_va + (cur_slot_off + PF_ROUTER_RW_DELTA) as u64;
                let k_gt = self.kb.moe_gate_topk.clone();
                let mut pg = Vec::with_capacity(48);
                pu64(&mut pg, pf_my); pu64(&mut pg, gate_b);
                pu64(&mut pg, eids_sys_va); pu64(&mut pg, rw_sys_va);
                pu32(&mut pg, N_ROUTED_EXPERTS as u32); pu32(&mut pg, TOP_K as u32);
                pf32(&mut pg, 1.0); pf32(&mut pg, 1.5);
                self.cmd.push(&k_gt, (mb_u32, 1, 1), pg, true);

                let k_sw = self.kb.swiglu_clamp.clone();
                let mut ps = Vec::with_capacity(36);
                pu64(&mut ps, pf_mg); pu64(&mut ps, pf_mu); pu64(&mut ps, pf_mh);
                pu32(&mut ps, mb_u32 * sh_loc); pf32(&mut ps, 10.0); pf32(&mut ps, -10.0);
                self.cmd.push(&k_sw, ((mb_u32 * sh_loc + 255) / 256, 1, 1), ps, false);

                self.push_fp8(m_b, pf_mh, sh2_w, sh2_s, fout_slice, HIDDEN_DIM as u32, sh_loc, 1.0, 0.0, true);
                let cur_sem = self.cmd.kick_async(&mut self.dev)?;

                if let Some((pg_off, pm_b, pslot_off)) = prev_done {
                    let (sub_eids, sub_rw): (&[u32], &[f32]) = unsafe {
                        let base = self.dev.buf(self.ar_out_id).cpu_ptr;
                        (
                            std::slice::from_raw_parts(base.add(pslot_off) as *const u32, pm_b * TOP_K),
                            std::slice::from_raw_parts(base.add(pslot_off + PF_ROUTER_RW_DELTA) as *const f32, pm_b * TOP_K),
                        )
                    };
                    for mi in 0..pm_b {
                        let tok_global = (pg_off + mi) as u32;
                        for k in 0..TOP_K {
                            let eid = sub_eids[mi * TOP_K + k];
                            if eid >= e_start && eid < e_end {
                                local_buckets[(eid - e_start) as usize].push((tok_global, sub_rw[mi * TOP_K + k]));
                            }
                        }
                    }
                }
                prev_a2 = Some((g_off, m_b, cur_slot_off, cur_sem));
                g_off += m_b;
                g_idx += 1;
            }
            if let Some((pg_off, pm_b, pslot_off, psem)) = prev_a2.take() {
                if let Some(gs) = psem {
                    self.dev.compute_wait(gs)?;
                }
                let (sub_eids, sub_rw): (&[u32], &[f32]) = unsafe {
                    let base = self.dev.buf(self.ar_out_id).cpu_ptr;
                    (
                        std::slice::from_raw_parts(base.add(pslot_off) as *const u32, pm_b * TOP_K),
                        std::slice::from_raw_parts(base.add(pslot_off + PF_ROUTER_RW_DELTA) as *const f32, pm_b * TOP_K),
                    )
                };
                for mi in 0..pm_b {
                    let tok_global = (pg_off + mi) as u32;
                    for k in 0..TOP_K {
                        let eid = sub_eids[mi * TOP_K + k];
                        if eid >= e_start && eid < e_end {
                            local_buckets[(eid - e_start) as usize].push((tok_global, sub_rw[mi * TOP_K + k]));
                        }
                    }
                }
            }
            if prof_pf { pf_gate_sh_us += t_gs2.elapsed().as_secs_f64() * 1e6; }

            // ---- Phase B: TRUE 3-Stage `pack(i+2) || DMA(i+1) || HMMA(i)` + Concurrent AVX-512 CPU Offload of Tiny Cold Experts! ----
            let mut resident_e: Vec<(usize, u32)> = Vec::new();
            let mut cold_e: Vec<usize> = Vec::new();
            for le in 0..e_loc {
                if local_buckets[le].is_empty() {
                    continue;
                }
                let eid = (e_start as usize + le) as u16;
                if let Some(slot) = self.experts.lru().lookup_resident(layer_id as u16, eid) {
                    resident_e.push((le, slot));
                } else {
                    cold_e.push(le);
                }
            }
            resident_e.sort_by(|a, b| local_buckets[b.0].len().cmp(&local_buckets[a.0].len()));
            cold_e.sort_by(|&a, &b| local_buckets[b].len().cmp(&local_buckets[a].len()));

            let rem_layers = (self.num_layers - l).max(1);
            let free_slots_total = self.experts.lru().active_capacity().saturating_sub(self.experts.lru().resident_count());
            let mut lru_admit_budget = free_slots_total / rem_layers;
            let mut gpu_cold_e: Vec<usize> = Vec::with_capacity(cold_e.len());
            let mut gpu_cold_slots: Vec<u32> = Vec::with_capacity(cold_e.len());
            let mut cpu_cold_e: Vec<usize> = Vec::new();
            let mut stream_parity = 0usize;

            let is_iq2_pf = self.is_iq2;
            let is_2bit_pf = self.experts.is_2bit();
            let inter_loc_pf = self.moe_inter_loc;
            let use_pf_2bit_direct = is_2bit_pf
                && self.pf_2bit_direct
                && self.pf_2bit_direct_max_n > 0
                && (inter_loc_pf & 63) == 0;
            let is_warm_layer = cold_e.len() < 32;
            let med_eligible = use_pf_2bit_direct
                && self.mxfp4_tp
                && self.cpu_cold_moe
                && self.numa_store_2bit.is_some();
            let has_raw_stream = is_2bit_pf && pf.stream_raw_s_va != 0 && self.numa_store_2bit.is_some();
            // PR #35 (`OBS-23`) + PR #38 Pillar 2:
            // - For `active_c_len <= 1,536`, preserve PR #29/35 schedule untouched.
            // - For `active_c_len > 1,536` with raw-MXFP4 streaming, use makespan-balanced per-expert
            //   `plan_warm_delta_cpu_pcie_split` (`n_tok < n*` on 40-core NUMA Xeon AVX-512 strictly
            //   underneath GPU+PCIe wall time; `n_tok >= n*` streamed zero-repack raw-MXFP4 to Volta!).
            let (pf_2bit_med_cpu, cpu_tok_limit, cpu_max_exp, cpu_tok_budget, eff_direct_max_n) =
                resolve_prefill_2bit_schedule_v2(
                    active_c_len,
                    is_warm_layer,
                    med_eligible,
                    has_raw_stream,
                    self.pf_2bit_direct_max_n,
                    self.pf_2bit_direct_max_n_from_env,
                );
            let use_pr38_split =
                med_eligible && has_raw_stream && active_c_len > 1_536 && active_c_len <= PF_MULTI_MAX_C;
            let pf_tp4_cold_dedup = if use_pr38_split {
                warm_cpu_split_on && self.tp4_cold_dedup
            } else {
                pf_2bit_med_cpu && self.tp4_cold_dedup
            };
            let mut cpu_tok_used = 0usize;
            if use_pr38_split {
                let mut rem_cold_e: Vec<usize> = Vec::with_capacity(cold_e.len());
                for &le in &cold_e {
                    let eid = (e_start as usize + le) as u16;
                    if active_c_len >= 1024 && lru_admit_budget > 0 {
                        if let Some(sl) = self.experts.lru_mut().try_admit_into_free_slot(layer_id as u16, eid) {
                            self.gpu_slot_dirty = true;
                            gpu_cold_e.push(le);
                            gpu_cold_slots.push(sl);
                            lru_admit_budget -= 1;
                            continue;
                        }
                    }
                    rem_cold_e.push(le);
                }
                let cold_counts: Vec<usize> = rem_cold_e.iter().map(|&le| local_buckets[le].len()).collect();
                let res_toks: usize = resident_e.iter().map(|&(le, _)| local_buckets[le].len()).sum();
                let split_plan = plan_warm_delta_cpu_pcie_split(
                    &cold_counts,
                    active_c_len,
                    resident_e.len(),
                    res_toks,
                    self.tp,
                    warm_cpu_split_on,
                    warm_nstar_override,
                );
                for (idx, &le) in rem_cold_e.iter().enumerate() {
                    if split_plan.picked_cpu[idx] {
                        cpu_cold_e.push(le);
                        cpu_tok_used += local_buckets[le].len();
                    } else {
                        gpu_cold_e.push(le);
                        gpu_cold_slots.push(self.experts.stream_slot(stream_parity));
                        stream_parity += 1;
                    }
                }
                self.last_pf_cpu_split_experts += split_plan.cpu_experts;
            } else if pf_2bit_med_cpu {
                let mut rem_cold_e: Vec<usize> = Vec::with_capacity(cold_e.len());
                for &le in &cold_e {
                    let eid = (e_start as usize + le) as u16;
                    if active_c_len >= 1024 && lru_admit_budget > 0 {
                        if let Some(sl) = self.experts.lru_mut().try_admit_into_free_slot(layer_id as u16, eid) {
                            self.gpu_slot_dirty = true;
                            gpu_cold_e.push(le);
                            gpu_cold_slots.push(sl);
                            lru_admit_budget -= 1;
                            continue;
                        }
                    }
                    rem_cold_e.push(le);
                }
                // Offload smallest-token (`<= 8`) cold experts FIRST to AVX-512 (worst PCIe DMA amortization!).
                let mut picked_cpu = vec![false; rem_cold_e.len()];
                for idx in (0..rem_cold_e.len()).rev() {
                    let le = rem_cold_e[idx];
                    let n_tok = local_buckets[le].len();
                    if n_tok <= cpu_tok_limit
                        && cpu_cold_e.len() < cpu_max_exp
                        && cpu_tok_used + n_tok <= cpu_tok_budget
                    {
                        cpu_cold_e.push(le);
                        cpu_tok_used += n_tok;
                        picked_cpu[idx] = true;
                    }
                }
                for (idx, &le) in rem_cold_e.iter().enumerate() {
                    if !picked_cpu[idx] {
                        gpu_cold_e.push(le);
                        gpu_cold_slots.push(self.experts.stream_slot(stream_parity));
                        stream_parity += 1;
                    }
                }
            } else {
                for &le in &cold_e {
                    let eid = (e_start as usize + le) as u16;
                    if active_c_len >= 1024 && lru_admit_budget > 0 {
                        if let Some(sl) = self.experts.lru_mut().try_admit_into_free_slot(layer_id as u16, eid) {
                            self.gpu_slot_dirty = true;
                            gpu_cold_e.push(le);
                            gpu_cold_slots.push(sl);
                            lru_admit_budget -= 1;
                            continue;
                        }
                    }
                    let n_tok = local_buckets[le].len();
                    if self.cpu_cold_moe
                        && n_tok <= cpu_tok_limit
                        && cpu_cold_e.len() < cpu_max_exp
                        && cpu_tok_used + n_tok <= cpu_tok_budget
                        && (!gpu_cold_e.is_empty() || !resident_e.is_empty())
                    {
                        cpu_cold_e.push(le);
                        cpu_tok_used += n_tok;
                    } else {
                        gpu_cold_e.push(le);
                        gpu_cold_slots.push(self.experts.stream_slot(stream_parity));
                        stream_parity += 1;
                    }
                }
            }
            // Heterogeneous Xeon AVX-512 co-execution on large IQ2_XXS prefills (`c_len >= 4096`):
            // offload smallest `<= 64`-token resident experts (low GPU HMMA utilization!) to idle NUMA-local
            // AVX-512 cores (0 VRAM eviction, 100% overlapped with `moe_res`, cuts slowest-rank MoE tail!).
            if self.cpu_cold_moe
                && self.is_iq2
                && self.numa_store.is_some()
                && c_len >= 4096
                && resident_e.len() >= 20
                && cpu_tok_used < cpu_tok_budget
                && cpu_cold_e.len() < cpu_max_exp
            {
                resident_e.sort_by_key(|&(le, _)| local_buckets[le].len());
                let mut steal = 0usize;
                while steal < resident_e.len()
                    && resident_e.len() - steal > 16
                    && cpu_cold_e.len() < cpu_max_exp
                {
                    let le = resident_e[steal].0;
                    let n_tok = local_buckets[le].len();
                    if n_tok <= 64 && cpu_tok_used + n_tok <= cpu_tok_budget {
                        cpu_cold_e.push(le);
                        cpu_tok_used += n_tok;
                        steal += 1;
                    } else {
                        break;
                    }
                }
                if steal > 0 {
                    resident_e.drain(..steal);
                }
            }

            // PR #27 Pillar 5B: Lockstep intra-socket CPU cold deduplication for `TP=4` medium prefills!
            // Odd ranks (`R1`, `R3`) hand off their `cpu_cold_e` eids to socket leaders (`R0`, `R2`) and skip CPU work.
            let mut pf_peer_cold_eids: Vec<u16> = Vec::new();
            if pf_tp4_cold_dedup {
                self.socket_cold_seq = self.socket_cold_seq.wrapping_add(1).max(1);
                let seq = self.socket_cold_seq;
                if (self.rank & 1) == 1 {
                    let odd_eids: Vec<u16> = cpu_cold_e.iter().map(|&le| (e_start as usize + le) as u16).collect();
                    self.hub.handoff_socket_cold_send(self.rank, seq, &odd_eids);
                    cpu_cold_e.clear();
                } else {
                    self.hub.handoff_socket_cold_recv(self.rank, seq, &mut pf_peer_cold_eids);
                }
            }

            // Prepare compact gathered `cpu_x_f16` (`~0.2 ms` GPU gather + D2H!) and `cpu_jobs` for concurrent Xeon execution!
            let mut cpu_uniq_toks: Vec<u32> = Vec::new();
            let mut cpu_x_f16: Vec<u16> = Vec::new();
            let mut cpu_jobs: Vec<CpuExpertJob<'_>> = Vec::new();
            let mut cpu_2bit_jobs: Vec<CpuExact2BitJob<'_>> = Vec::new();
            let mut cpu_iq2_jobs: Vec<CpuIq2ExpertJob<'_>> = Vec::new();
            let mut cpu_delta: Vec<f32> = Vec::new();
            let numa_arc = self.numa_store.clone();
            let numa_2bit_arc = self.numa_store_2bit.clone();
            let peer_numa_2bit_arc = self.peer_numa_store_2bit.clone();
            if !cpu_cold_e.is_empty() || !pf_peer_cold_eids.is_empty() {
                for &le in &cpu_cold_e {
                    for &(t, _) in &local_buckets[le] {
                        cpu_uniq_toks.push(t);
                    }
                }
                for &peid in &pf_peer_cold_eids {
                    let le = (peid as usize).saturating_sub(e_start as usize);
                    if le < local_buckets.len() {
                        for &(t, _) in &local_buckets[le] {
                            cpu_uniq_toks.push(t);
                        }
                    }
                }
                cpu_uniq_toks.sort_unstable();
                cpu_uniq_toks.dedup();
                let n_u = cpu_uniq_toks.len();
                let mut tok_map: std::collections::HashMap<u32, usize> = std::collections::HashMap::with_capacity(n_u);
                for (ui, &tg) in cpu_uniq_toks.iter().enumerate() {
                    tok_map.insert(tg, ui);
                }
                cpu_x_f16.resize(n_u * HIDDEN_DIM, 0u16);
                let mut u_off = 0usize;
                while u_off < n_u {
                    let ch = (n_u - u_off).min(PF_MOE_MAX_BATCH);
                    let tids = &cpu_uniq_toks[u_off..u_off + ch];
                    self.write_sys_ctrl(ROUTER_SYSMEM_OFF, u32_bytes(tids));
                    let v4_cnt = ((ch + 3) / 4) as u32;
                    self.push_copy_f32_vec4(self.sys_ctrl_va(ROUTER_SYSMEM_OFF), pf_tidx, v4_cnt, true);
                    let k_g = self.kb.gather_rows_f16.clone();
                    let mut pg = Vec::with_capacity(32);
                    pu64(&mut pg, pf_fnorm); pu64(&mut pg, pf_mx); pu64(&mut pg, pf_tidx);
                    pu32(&mut pg, (HIDDEN_DIM / 8) as u32); pu32(&mut pg, ch as u32);
                    self.cmd.push(&k_g, (((HIDDEN_DIM / 8) + 255) as u32 / 256, ch as u16, 1), pg, true);
                    self.cmd.exec(&mut self.dev)?;
                    let dst_b = unsafe {
                        std::slice::from_raw_parts_mut(cpu_x_f16.as_mut_ptr().add(u_off * HIDDEN_DIM) as *mut u8, ch * HIDDEN_DIM * 2)
                    };
                    download_vram_chunked(&mut self.dev, self.stg_id, pf_mx, dst_b)?;
                    u_off += ch;
                }
                for &le in &cpu_cold_e {
                    let eid = (e_start as usize + le) as u16;
                    let occs: Vec<(usize, f32)> = local_buckets[le].iter().map(|&(tg, rw)| (tok_map[&tg], rw)).collect();
                    if is_iq2_pf {
                        let (w1, w3, w2) = if let Some((a, b, c)) =
                            numa_arc.as_deref().and_then(|ns| ns.iq2_slices(layer_id, eid))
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
                        cpu_iq2_jobs.push(CpuIq2ExpertJob { w1, w3, w2, occs });
                    } else if is_2bit_pf {
                        let (w1, w3, w2) = numa_2bit_arc
                            .as_deref()
                            .and_then(|ns2| ns2.expert_view(layer_id, eid))
                            .ok_or_else(|| format!("NumaExpertStore2Bit prefill missing (L{layer_id}, E{eid})"))?;
                        cpu_2bit_jobs.push(CpuExact2BitJob { w1, w3, w2, occs });
                    } else {
                        let (w1, s1, w3, s3, w2, s2) = if let Some((a, b, c, d, e, f)) =
                            numa_arc.as_deref().and_then(|ns| ns.mxfp4_slices(layer_id, eid))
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
                }
                if !pf_peer_cold_eids.is_empty() {
                    let p_ns2 = peer_numa_2bit_arc
                        .as_deref()
                        .ok_or_else(|| "Prefill TP4 cold dedup missing peer_numa_store_2bit".to_string())?;
                    for &peid in &pf_peer_cold_eids {
                        let le = (peid as usize).saturating_sub(e_start as usize);
                        if le >= local_buckets.len() || local_buckets[le].is_empty() {
                            continue;
                        }
                        let occs: Vec<(usize, f32)> = local_buckets[le].iter().map(|&(tg, rw)| (tok_map[&tg], rw)).collect();
                        let (w1, w3, w2) = p_ns2
                            .expert_view(layer_id, peid)
                            .ok_or_else(|| format!("Peer NumaExpertStore2Bit prefill missing (L{layer_id}, E{peid})"))?;
                        cpu_2bit_jobs.push(CpuExact2BitJob { w1, w3, w2, occs });
                    }
                }
                cpu_delta.resize(n_u * HIDDEN_DIM, 0.0f32);
                pf_cpu_cold_cnt += cpu_cold_e.len() + pf_peer_cold_eids.len();
            }

            let (ew1, es1, ew3, es3, ew2, es2, e2_w1_b, e2_w2_b, e2_raw_s1_b) = match &self.experts {
                ExpertPoolKind::Exact2Bit(p2) => (
                    p2.w1_va,
                    p2.s1_va,
                    p2.w3_va,
                    p2.s3_va,
                    p2.w2_va,
                    p2.s2_va,
                    p2.layout.w1_bytes as u64,
                    p2.layout.w2_bytes as u64,
                    p2.layout.raw_s1_u8_bytes() as u64,
                ),
                ExpertPoolKind::Legacy(pl) => (
                    pl.w1_va,
                    pl.s1_va,
                    pl.w3_va,
                    pl.s3_va,
                    pl.w2_va,
                    pl.s2_va,
                    EXP_W1_BYTES as u64,
                    EXP_W2_BYTES as u64,
                    EXP_S1_BYTES as u64,
                ),
            };
            let lru_cap_u32 = self.experts.lru().capacity() as u32;
            // PR #35 (`OBS-23`) + PR #38 Pillar 2: For ephemeral streaming cold experts (`slot >= lru_cap`),
            // stream direct row-major raw MXFP4 (`0` CPU `W_hmma` repack, `0` GPU 6-kernel unpack!).
            // When Xeon AVX-512 cold-MoE offload is active alongside `active_c_len >= 2K`, route ALL
            // ephemeral GPU streaming slots through zero-repack raw MXFP4 so the main thread never fights
            // the 20-core NUMA AVX-512 workers for CPU repack cycles!
            let force_raw_stream_when_cpu_busy =
                use_pr38_split && active_c_len >= OBS23_WARM_DELTA_MIN_TOKENS && !cpu_2bit_jobs.is_empty();
            let cold_raw_s_va: Vec<Option<u64>> = gpu_cold_e
                .iter()
                .zip(gpu_cold_slots.iter())
                .map(|(&le, &slot)| {
                    if has_raw_stream
                        && slot >= lru_cap_u32
                        && (force_raw_stream_when_cpu_busy
                            || !use_pf_2bit_direct
                            || local_buckets[le].len() > eff_direct_max_n)
                    {
                        pf.raw_s_va_for_stream_idx((slot - lru_cap_u32) as usize)
                    } else {
                        None
                    }
                })
                .collect();
            let push_expert_chunk_with_vram_idx =
                |ctx: &mut RankCtx, slot: u32, raw_s_va_opt: Option<u64>, tidx_va: u64, trw_va: u64, n_val: usize| {
                let su = slot as u64;
                // Exact 3-tier padding: `<= 128` -> 64-aligned (`64x64`, 4 CTAs/SM); `> 128` -> 128-aligned (`128x64`/`128x128`)!
                let pad_m = if ctx.is_iq2 && n_val > 128 {
                    ((n_val + 127) / 128) * 128
                } else {
                    ((n_val + 63) / 64) * 64
                };

                let need_reconstruct = is_2bit_pf && raw_s_va_opt.is_none();
                if need_reconstruct {
                    ctx.push_reconstruct_2bit_expert(slot, pf_tmp);
                }

                let k_g = ctx.kb.gather_rows_f16.clone();
                let mut pg = Vec::with_capacity(32);
                pu64(&mut pg, pf_fnorm); pu64(&mut pg, pf_mx); pu64(&mut pg, tidx_va);
                pu32(&mut pg, (HIDDEN_DIM / 8) as u32); pu32(&mut pg, n_val as u32);
                ctx.cmd.push(&k_g, (((HIDDEN_DIM / 8) + 255) as u32 / 256, pad_m as u16, 1), pg, !need_reconstruct);

                if ctx.is_iq2 {
                    let wb = EXP_IQ2_W_BYTES as u64;
                    ctx.push_iq2_hmma(pad_m, pf_mx, ew1 + su * wb, pf_mg, MOE_INTER as u32, HIDDEN_DIM as u32, true);
                    ctx.push_iq2_hmma(pad_m, pf_mx, ew3 + su * wb, pf_mu, MOE_INTER as u32, HIDDEN_DIM as u32, false);
                } else if let Some(rs_va) = raw_s_va_opt {
                    let w1_va = ew1 + su * e2_w1_b;
                    let w3_va = ew3 + su * e2_w1_b;
                    ctx.push_mxfp4_hmma(pad_m, pf_mx, w1_va, rs_va, pf_mg, inter_loc_pf as u32, HIDDEN_DIM as u32, true);
                    ctx.push_mxfp4_hmma(pad_m, pf_mx, w3_va, rs_va + e2_raw_s1_b, pf_mu, inter_loc_pf as u32, HIDDEN_DIM as u32, false);
                } else if is_2bit_pf {
                    ctx.push_mxfp4_hmma(pad_m, pf_mx, pf_tmp.0, pf_tmp.1, pf_mg, inter_loc_pf as u32, HIDDEN_DIM as u32, true);
                    ctx.push_mxfp4_hmma(pad_m, pf_mx, pf_tmp.2, pf_tmp.3, pf_mu, inter_loc_pf as u32, HIDDEN_DIM as u32, false);
                } else {
                    let w1_va = ew1 + su * EXP_W1_BYTES as u64;
                    let s1_va = es1 + su * EXP_S1_BYTES as u64;
                    let w3_va = ew3 + su * EXP_W1_BYTES as u64;
                    let s3_va = es3 + su * EXP_S1_BYTES as u64;
                    ctx.push_mxfp4_hmma(pad_m, pf_mx, w1_va, s1_va, pf_mg, MOE_INTER as u32, HIDDEN_DIM as u32, true);
                    ctx.push_mxfp4_hmma(pad_m, pf_mx, w3_va, s3_va, pf_mu, MOE_INTER as u32, HIDDEN_DIM as u32, false);
                }

                let k_sw = ctx.kb.swiglu_clamp.clone();
                let mut ps = Vec::with_capacity(36);
                pu64(&mut ps, pf_mg); pu64(&mut ps, pf_mu); pu64(&mut ps, pf_mh);
                pu32(&mut ps, (pad_m * inter_loc_pf) as u32); pf32(&mut ps, 10.0); pf32(&mut ps, -10.0);
                ctx.cmd.push(&k_sw, ((((pad_m * inter_loc_pf) + 255) / 256) as u32, 1, 1), ps, true);

                if ctx.is_iq2 {
                    let wb = EXP_IQ2_W_BYTES as u64;
                    ctx.push_iq2_hmma(pad_m, pf_mh, ew2 + su * wb, pf_my, HIDDEN_DIM as u32, MOE_INTER as u32, true);
                } else if let Some(rs_va) = raw_s_va_opt {
                    let w2_va = ew2 + su * e2_w2_b;
                    ctx.push_mxfp4_hmma(pad_m, pf_mh, w2_va, rs_va + 2 * e2_raw_s1_b, pf_my, HIDDEN_DIM as u32, inter_loc_pf as u32, true);
                } else if is_2bit_pf {
                    ctx.push_mxfp4_hmma(pad_m, pf_mh, pf_tmp.4, pf_tmp.5, pf_my, HIDDEN_DIM as u32, inter_loc_pf as u32, true);
                } else {
                    let w2_va = ew2 + su * EXP_W2_BYTES as u64;
                    let s2_va = es2 + su * EXP_S2_BYTES as u64;
                    ctx.push_mxfp4_hmma(pad_m, pf_mh, w2_va, s2_va, pf_my, HIDDEN_DIM as u32, MOE_INTER as u32, true);
                }

                let k_sc = ctx.kb.scatter_add_weighted_f32.clone();
                let mut psc = Vec::with_capacity(36);
                pu64(&mut psc, pf_my); pu64(&mut psc, pf_fout); pu64(&mut psc, tidx_va); pu64(&mut psc, trw_va);
                pu32(&mut psc, (HIDDEN_DIM / 4) as u32);
                ctx.cmd.push(&k_sc, (((HIDDEN_DIM / 4) + 255) as u32 / 256, n_val as u16, 1), psc, true);
            };
            let kick_one_expert_hmma_async =
                |ctx: &mut RankCtx, slot: u32, raw_s_va_opt: Option<u64>, toks: &[(u32, f32)]| -> Result<Option<u32>, String> {
                if raw_s_va_opt.is_none() && use_pf_2bit_direct && toks.len() <= eff_direct_max_n {
                    return ctx.run_2bit_direct_prefill_chunks(
                        &[(slot, toks)],
                        pf_fnorm,
                        pf_fout,
                        pf_mx,
                        pf_mg,
                        pf_mu,
                        pf_mh,
                        pf_my,
                        pf_tmp.0,
                        true,
                    );
                }
                let n_chunks = (toks.len() + PF_MOE_MAX_BATCH - 1) / PF_MOE_MAX_BATCH;
                let mut last_sem = None;
                for (ci, ch) in toks.chunks(PF_MOE_MAX_BATCH).enumerate() {
                    let n_val = ch.len();
                    let tids: Vec<u32> = ch.iter().map(|&(t, _)| t).collect();
                    let rws: Vec<f32> = ch.iter().map(|&(_, w)| w).collect();
                    let tidx_off = ROUTER_SYSMEM_OFF;
                    let trw_off = ROUTER_SYSMEM_OFF + PF_MOE_MAX_BATCH * 4;
                    ctx.write_sys_ctrl(tidx_off, u32_bytes(&tids));
                    ctx.write_sys_ctrl(trw_off, f32_bytes(&rws));
                    let v4_cnt = ((n_val + 3) / 4) as u32;
                    ctx.push_copy_f32_vec4(ctx.sys_ctrl_va(tidx_off), pf_tidx, v4_cnt, true);
                    ctx.push_copy_f32_vec4(ctx.sys_ctrl_va(trw_off), pf_trw, v4_cnt, false);
                    push_expert_chunk_with_vram_idx(ctx, slot, raw_s_va_opt, pf_tidx, pf_trw, n_val);
                    if ci + 1 < n_chunks {
                        ctx.cmd.exec(&mut ctx.dev)?;
                    } else {
                        last_sem = ctx.cmd.kick_async(&mut ctx.dev)?;
                    }
                }
                Ok(last_sem)
            };

            if self.numa_store.is_none() && self.numa_store_2bit.is_none() {
                for &le in gpu_cold_e.iter().take(4) {
                    let pfx = format!("layers.{layer_id}.ffn.experts.{}", e_start as usize + le);
                    weights.prefetch(&format!("{pfx}.w1.weight"));
                    weights.prefetch(&format!("{pfx}.w3.weight"));
                    weights.prefetch(&format!("{pfx}.w2.weight"));
                }
            }
            let stg_pair = [self.stg_id, self.stg2_id];
            pf_res_cnt += resident_e.len();
            pf_cold_cnt += gpu_cold_e.len();
            for &le in &gpu_cold_e {
                let n = local_buckets[le].len();
                pf_cold_toks += n;
                if n <= 32 { pf_cold_le32 += 1; }
                if n <= 64 { pf_cold_le64 += 1; }
            }

            let pool_bg = Arc::clone(&self.cpu_pool);
            let rank_bg = self.rank;
            let numa_bg = if self.numa_store.is_some() || self.numa_store_2bit.is_some() {
                Some(self.numa_node)
            } else {
                None
            };
            let n_u_bg = cpu_uniq_toks.len();
            let gpu_res: Result<(), String> = std::thread::scope(|scope| {
                // Spawn concurrent AVX-512 CPU offload for tiny cold experts on slot `4 + rank`!
                let bg_handle = if !cpu_iq2_jobs.is_empty() {
                    let pool_c = Arc::clone(&pool_bg);
                    let hub_c = Arc::clone(&self.hub);
                    let node_c = self.numa_node;
                    let x_ref = &cpu_x_f16;
                    let jobs_ref = &cpu_iq2_jobs;
                    let delta_ref = &mut cpu_delta;
                    Some(scope.spawn(move || {
                        let _guard = OwnedSocketCpuMoeGuard::enter(hub_c, node_c);
                        pool_c.exec_cold_iq2_experts_numa(4 + rank_bg, numa_bg, n_u_bg, x_ref, jobs_ref, delta_ref);
                    }))
                } else if !cpu_2bit_jobs.is_empty() {
                    let pool_c = Arc::clone(&pool_bg);
                    let hub_c = Arc::clone(&self.hub);
                    let node_c = self.numa_node;
                    let x_ref = &cpu_x_f16;
                    let jobs2_ref = &cpu_2bit_jobs;
                    let delta_ref = &mut cpu_delta;
                    Some(scope.spawn(move || {
                        let _guard = OwnedSocketCpuMoeGuard::enter(hub_c, node_c);
                        let mut b16_tmp = vec![BinnedAcc16::ZERO; n_u_bg * HIDDEN_DIM];
                        pool_c.exec_cold_experts_exact_2bit_dims_numa(
                            4 + rank_bg,
                            numa_bg,
                            HIDDEN_DIM,
                            n_u_bg,
                            x_ref,
                            jobs2_ref,
                            &mut b16_tmp,
                        );
                        let tot_elems = b16_tmp.len();
                        let b16_p = b16_tmp.as_ptr() as usize;
                        let del_p = delta_ref.as_mut_ptr() as usize;
                        if tot_elems >= 10_240 {
                            pool_c.parallel_for_numa(4 + rank_bg, numa_bg, tot_elems, 4_096, |lo, hi| unsafe {
                                let bp = b16_p as *const BinnedAcc16;
                                let dp = del_p as *mut f32;
                                for i in lo..hi {
                                    *dp.add(i) = exact_sum_binned16_fast_to_f32_rne(&[*bp.add(i)]);
                                }
                            });
                        } else {
                            for i in 0..tot_elems {
                                delta_ref[i] = exact_sum_binned16_fast_to_f32_rne(&[b16_tmp[i]]);
                            }
                        }
                    }))
                } else if !cpu_jobs.is_empty() {
                    let pool_c = Arc::clone(&pool_bg);
                    let hub_c = Arc::clone(&self.hub);
                    let node_c = self.numa_node;
                    let x_ref = &cpu_x_f16;
                    let jobs_ref = &cpu_jobs;
                    let delta_ref = &mut cpu_delta;
                    Some(scope.spawn(move || {
                        let _guard = OwnedSocketCpuMoeGuard::enter(hub_c, node_c);
                        pool_c.exec_cold_experts_numa(4 + rank_bg, numa_bg, n_u_bg, x_ref, jobs_ref, delta_ref);
                    }))
                } else {
                    None
                };

                // 1. Resident experts:
                //    - PR #27 Pillar 5A (`use_pf_2bit_direct`): ALL small resident experts (`n_val <= pf_2bit_direct_max_n`,
                //      `99%` of experts on `C = 64..1,536` Hermes tool turns!) run ZERO-UNPACK batched `W_hmma` HMMA
                //      with ZERO `push_reconstruct_2bit_expert` and ZERO `pad_m = 64` waste!
                //    - Any heavy resident experts (`n_val > pf_2bit_direct_max_n`) run on `64x64` HMMA first, then `res_direct`
                //      kicks ASYNC so ALL `0..pre_n` cold experts pack + COPY2 DMA 100% concurrently!
                let t_mr = Instant::now();
                let mut prev_gpu_sem: Option<u32> = None;
                let mut prev_is_res = !resident_e.is_empty();
                if !resident_e.is_empty() {
                    let mut res_direct: Vec<(u32, &[(u32, f32)])> = Vec::new();
                    let mut res_heavy: Vec<(usize, u32)> = Vec::new();
                    if use_pf_2bit_direct {
                        for &(le, slot) in &resident_e {
                            let toks = local_buckets[le].as_slice();
                            if toks.len() <= eff_direct_max_n {
                                res_direct.push((slot, toks));
                            } else {
                                res_heavy.push((le, slot));
                            }
                        }
                    } else {
                        res_heavy.extend_from_slice(&resident_e);
                    }
                    if !res_heavy.is_empty() {
                        let tot_res_toks: usize = res_heavy.iter().map(|&(le, _)| local_buckets[le].len()).sum();
                        let ar_out_cap = self.dev.buf(self.ar_out_id).size;
                        if tot_res_toks <= pf.tok_buf_cap && tot_res_toks.saturating_mul(8) <= ar_out_cap {
                            let mut res_tids: Vec<u32> = Vec::with_capacity(tot_res_toks);
                            let mut res_rws: Vec<f32> = Vec::with_capacity(tot_res_toks);
                            let mut res_slices: Vec<(u32, usize, usize)> = Vec::with_capacity(res_heavy.len());
                            for &(le, slot) in &res_heavy {
                                let off = res_tids.len();
                                for &(t, w) in &local_buckets[le] {
                                    res_tids.push(t);
                                    res_rws.push(w);
                                }
                                res_slices.push((slot, off, local_buckets[le].len()));
                            }
                            let n_b = res_tids.len() * 4;
                            let ar_out_slice = self.dev.buf_mut(self.ar_out_id).as_mut_slice();
                            ar_out_slice[..n_b].copy_from_slice(u32_bytes(&res_tids));
                            ar_out_slice[n_b..n_b * 2].copy_from_slice(f32_bytes(&res_rws));
                            self.dev.dma_copy_batch_sync(&[
                                (pf_tidx, self.ar_out_va, n_b),
                                (pf_trw, self.ar_out_va + n_b as u64, n_b),
                            ])?;
                            for (slot, base_off, len) in res_slices {
                                let mut c_off = 0usize;
                                while c_off < len {
                                    let n_val = (len - c_off).min(PF_MOE_MAX_BATCH);
                                    let t_va = pf_tidx + ((base_off + c_off) * 4) as u64;
                                    let w_va = pf_trw + ((base_off + c_off) * 4) as u64;
                                    if self.cmd.items.len() >= 900 {
                                        self.cmd.exec(&mut self.dev)?;
                                    }
                                    push_expert_chunk_with_vram_idx(self, slot, None, t_va, w_va, n_val);
                                    c_off += n_val;
                                }
                            }
                            if res_direct.is_empty() {
                                prev_gpu_sem = self.cmd.kick_async(&mut self.dev)?;
                            } else {
                                // Finish `res_heavy` BEFORE `res_direct` reuses `pf_tmp`!
                                self.cmd.exec(&mut self.dev)?;
                            }
                        } else {
                            for &(le, slot) in &res_heavy {
                                if let Some(gs) = prev_gpu_sem.take() {
                                    self.dev.compute_wait(gs)?;
                                }
                                prev_gpu_sem = kick_one_expert_hmma_async(self, slot, None, &local_buckets[le])?;
                            }
                            if !res_direct.is_empty() {
                                if let Some(gs) = prev_gpu_sem.take() {
                                    self.dev.compute_wait(gs)?;
                                }
                            }
                        }
                    }
                    if !res_direct.is_empty() {
                        prev_gpu_sem = self.run_2bit_direct_prefill_chunks(
                            &res_direct,
                            pf_fnorm,
                            pf_fout,
                            pf_mx,
                            pf_mg,
                            pf_mu,
                            pf_mh,
                            pf_my,
                            pf_tmp.0,
                            true,
                        )?;
                    }
                }

                // Count maximal prefix `0..pre_n` of `gpu_cold_e` whose VRAM slots are mutually disjoint
                // (and disjoint from ALL `resident_e` slots): up to `STREAM_POOL_SLOTS (28)` + free LRU slots!
                let mut pre_n = 0usize;
                if prev_is_res && !gpu_cold_e.is_empty() {
                    let mut seen_slots: Vec<u32> = Vec::with_capacity(gpu_cold_e.len().min(64));
                    while pre_n < gpu_cold_e.len() {
                        let sl = gpu_cold_slots[pre_n];
                        if seen_slots.contains(&sl) {
                            break;
                        }
                        seen_slots.push(sl);
                        pre_n += 1;
                    }
                }

                // 2A. FULL `moe_res` OVERLAP: stream ALL `0..pre_n` cold experts via double-buffered
                //     parallel `pack(i+1) || COPY2 DMA(i)` WHILE `resident_e` (`~48 ms/layer`) runs on Volta HBM2!
                if pre_n > 0 {
                    let t_pre = Instant::now();
                    let eid0 = (e_start as usize + gpu_cold_e[0]) as u16;
                    let mut pre_dma = if let Some(rs_va) = cold_raw_s_va[0] {
                        self.pack_expert_prefill_raw(stg_pair[0], numa_bg, layer_id, eid0)?;
                        Some(self.kick_expert_dma_prefill_raw(stg_pair[0], gpu_cold_slots[0], rs_va))
                    } else {
                        self.pack_expert_prefill(stg_pair[0], weights, numa_bg, layer_id, eid0, gpu_cold_slots[0])?;
                        Some(self.kick_expert_dma_prefill(stg_pair[0], gpu_cold_slots[0]))
                    };
                    for i in 1..pre_n {
                        if self.numa_store.is_none() && self.numa_store_2bit.is_none() && i + 2 < gpu_cold_e.len() {
                            let pf_pfx = format!("layers.{layer_id}.ffn.experts.{}", e_start as usize + gpu_cold_e[i + 2]);
                            weights.prefetch(&format!("{pf_pfx}.w1.weight"));
                            weights.prefetch(&format!("{pf_pfx}.w3.weight"));
                            weights.prefetch(&format!("{pf_pfx}.w2.weight"));
                        }
                        let eidi = (e_start as usize + gpu_cold_e[i]) as u16;
                        if cold_raw_s_va[i].is_some() {
                            self.pack_expert_prefill_raw(stg_pair[i & 1], numa_bg, layer_id, eidi)?;
                        } else {
                            self.pack_expert_prefill(stg_pair[i & 1], weights, numa_bg, layer_id, eidi, gpu_cold_slots[i])?;
                        }
                        if let Some(sem) = pre_dma.take() {
                            self.dev.dma_wait(sem)?;
                        }
                        pre_dma = if let Some(rs_va) = cold_raw_s_va[i] {
                            Some(self.kick_expert_dma_prefill_raw(stg_pair[i & 1], gpu_cold_slots[i], rs_va))
                        } else {
                            Some(self.kick_expert_dma_prefill(stg_pair[i & 1], gpu_cold_slots[i]))
                        };
                    }
                    if prof_pf { pf_pre_us += t_pre.elapsed().as_secs_f64() * 1e6; }
                    if let Some(gs) = prev_gpu_sem.take() {
                        self.dev.compute_wait(gs)?;
                        if prof_pf { pf_moe_res_us += t_mr.elapsed().as_secs_f64() * 1e6; }
                    }
                    prev_is_res = false;
                    if let Some(sem) = pre_dma.take() {
                        let td = Instant::now();
                        self.dev.dma_wait(sem)?;
                        if prof_pf { pf_dma_wait_us += td.elapsed().as_secs_f64() * 1e6; }
                    }
                    // ALL `0..pre_n` cold experts are ALREADY in VRAM!
                    // Split into zero-unpack `W_hmma` direct (`n_val <= eff_direct_max_n`) + heavy `64x64` HMMA (0-unpack raw when streaming)!
                    let mut pre_direct: Vec<(u32, &[(u32, f32)])> = Vec::new();
                    let mut pre_heavy: Vec<usize> = Vec::new();
                    if use_pf_2bit_direct {
                        for i in 0..pre_n {
                            let toks = local_buckets[gpu_cold_e[i]].as_slice();
                            if toks.len() <= eff_direct_max_n && cold_raw_s_va[i].is_none() {
                                pre_direct.push((gpu_cold_slots[i], toks));
                            } else {
                                pre_heavy.push(i);
                            }
                        }
                    } else {
                        pre_heavy.extend(0..pre_n);
                    }
                    if !pre_heavy.is_empty() {
                        let tot_pre_toks: usize = pre_heavy.iter().map(|&i| local_buckets[gpu_cold_e[i]].len()).sum();
                        let ar_out_cap = self.dev.buf(self.ar_out_id).size;
                        if tot_pre_toks <= pf.tok_buf_cap && tot_pre_toks.saturating_mul(8) <= ar_out_cap {
                            let mut p_tids: Vec<u32> = Vec::with_capacity(tot_pre_toks);
                            let mut p_rws: Vec<f32> = Vec::with_capacity(tot_pre_toks);
                            let mut p_slices: Vec<(u32, Option<u64>, usize, usize)> = Vec::with_capacity(pre_heavy.len());
                            for &i in &pre_heavy {
                                let off = p_tids.len();
                                for &(t, w) in &local_buckets[gpu_cold_e[i]] {
                                    p_tids.push(t);
                                    p_rws.push(w);
                                }
                                p_slices.push((gpu_cold_slots[i], cold_raw_s_va[i], off, local_buckets[gpu_cold_e[i]].len()));
                            }
                            let n_b = p_tids.len() * 4;
                            let ar_out_slice = self.dev.buf_mut(self.ar_out_id).as_mut_slice();
                            ar_out_slice[..n_b].copy_from_slice(u32_bytes(&p_tids));
                            ar_out_slice[n_b..n_b * 2].copy_from_slice(f32_bytes(&p_rws));
                            self.dev.dma_copy_batch_sync(&[
                                (pf_tidx, self.ar_out_va, n_b),
                                (pf_trw, self.ar_out_va + n_b as u64, n_b),
                            ])?;
                            for (slot, raw_s_opt, base_off, len) in p_slices {
                                let mut c_off = 0usize;
                                while c_off < len {
                                    let n_val = (len - c_off).min(PF_MOE_MAX_BATCH);
                                    let t_va = pf_tidx + ((base_off + c_off) * 4) as u64;
                                    let w_va = pf_trw + ((base_off + c_off) * 4) as u64;
                                    if self.cmd.items.len() >= 900 {
                                        self.cmd.exec(&mut self.dev)?;
                                    }
                                    push_expert_chunk_with_vram_idx(self, slot, raw_s_opt, t_va, w_va, n_val);
                                    c_off += n_val;
                                }
                            }
                            if pre_direct.is_empty() {
                                prev_gpu_sem = self.cmd.kick_async(&mut self.dev)?;
                            } else {
                                self.cmd.exec(&mut self.dev)?;
                            }
                        } else {
                            for &i in &pre_heavy {
                                if let Some(gs) = prev_gpu_sem.take() {
                                    let tc = Instant::now();
                                    self.dev.compute_wait(gs)?;
                                    if prof_pf { pf_moe_cold_us += tc.elapsed().as_secs_f64() * 1e6; }
                                }
                                prev_gpu_sem = kick_one_expert_hmma_async(
                                    self,
                                    gpu_cold_slots[i],
                                    cold_raw_s_va[i],
                                    &local_buckets[gpu_cold_e[i]],
                                )?;
                            }
                            if !pre_direct.is_empty() {
                                if let Some(gs) = prev_gpu_sem.take() {
                                    self.dev.compute_wait(gs)?;
                                }
                            }
                        }
                    }
                    if !pre_direct.is_empty() {
                        prev_gpu_sem = self.run_2bit_direct_prefill_chunks(
                            &pre_direct,
                            pf_fnorm,
                            pf_fout,
                            pf_mx,
                            pf_mg,
                            pf_mu,
                            pf_mh,
                            pf_my,
                            pf_tmp.0,
                            true,
                        )?;
                    }
                }

                // 2B. Any remaining cold experts `pre_n..gpu_cold_e.len()` (Pass 1 cold prefill or >28 cold/layer):
                //     3-stage `pack(idx+2) || COPY2 DMA(idx+1) || HMMA(idx)` ring (0-unpack raw-MXFP4 for heavy streaming)!
                let rem_cold = gpu_cold_e.len() - pre_n;
                let mut pending_dma: Option<u32> = None;
                if rem_cold > 0 {
                    // Wait for prior pre_n batch BEFORE overwriting any ring streaming slot!
                    if pre_n > 0 {
                        if let Some(gs) = prev_gpu_sem.take() {
                            let tc = Instant::now();
                            self.dev.compute_wait(gs)?;
                            if prof_pf { pf_moe_cold_us += tc.elapsed().as_secs_f64() * 1e6; }
                        }
                    }
                    let eid0 = (e_start as usize + gpu_cold_e[pre_n]) as u16;
                    let tp0 = Instant::now();
                    if cold_raw_s_va[pre_n].is_some() {
                        self.pack_expert_prefill_raw(stg_pair[0], numa_bg, layer_id, eid0)?;
                    } else {
                        self.pack_expert_prefill(stg_pair[0], weights, numa_bg, layer_id, eid0, gpu_cold_slots[pre_n])?;
                    }
                    if prof_pf { pf_pack_us += tp0.elapsed().as_secs_f64() * 1e6; }
                    pending_dma = if let Some(rs_va) = cold_raw_s_va[pre_n] {
                        Some(self.kick_expert_dma_prefill_raw(stg_pair[0], gpu_cold_slots[pre_n], rs_va))
                    } else {
                        Some(self.kick_expert_dma_prefill(stg_pair[0], gpu_cold_slots[pre_n]))
                    };
                    if rem_cold >= 2 {
                        let eid1 = (e_start as usize + gpu_cold_e[pre_n + 1]) as u16;
                        let tp1 = Instant::now();
                        if cold_raw_s_va[pre_n + 1].is_some() {
                            self.pack_expert_prefill_raw(stg_pair[1], numa_bg, layer_id, eid1)?;
                        } else {
                            self.pack_expert_prefill(stg_pair[1], weights, numa_bg, layer_id, eid1, gpu_cold_slots[pre_n + 1])?;
                        }
                        if prof_pf { pf_pack_us += tp1.elapsed().as_secs_f64() * 1e6; }
                    }
                    for r_idx in 0..rem_cold {
                        let idx = pre_n + r_idx;
                        if let Some(sem) = pending_dma.take() {
                            let td = Instant::now();
                            self.dev.dma_wait(sem)?;
                            if prof_pf { pf_dma_wait_us += td.elapsed().as_secs_f64() * 1e6; }
                        }
                        if let Some(gs) = prev_gpu_sem.take() {
                            let tc = Instant::now();
                            self.dev.compute_wait(gs)?;
                            if prof_pf {
                                if prev_is_res { pf_moe_res_us += t_mr.elapsed().as_secs_f64() * 1e6; }
                                else { pf_moe_cold_us += tc.elapsed().as_secs_f64() * 1e6; }
                            }
                            prev_is_res = false;
                        }
                        if r_idx + 1 < rem_cold {
                            pending_dma = if let Some(rs_va) = cold_raw_s_va[idx + 1] {
                                Some(self.kick_expert_dma_prefill_raw(
                                    stg_pair[(r_idx + 1) & 1],
                                    gpu_cold_slots[idx + 1],
                                    rs_va,
                                ))
                            } else {
                                Some(self.kick_expert_dma_prefill(
                                    stg_pair[(r_idx + 1) & 1],
                                    gpu_cold_slots[idx + 1],
                                ))
                            };
                        }
                        prev_gpu_sem = kick_one_expert_hmma_async(
                            self,
                            gpu_cold_slots[idx],
                            cold_raw_s_va[idx],
                            &local_buckets[gpu_cold_e[idx]],
                        )?;
                        if r_idx + 2 < rem_cold {
                            let next2_eid = (e_start as usize + gpu_cold_e[idx + 2]) as u16;
                            if self.numa_store.is_none() && self.numa_store_2bit.is_none() && idx + 4 < gpu_cold_e.len() {
                                let pf_pfx = format!("layers.{layer_id}.ffn.experts.{}", e_start as usize + gpu_cold_e[idx + 4]);
                                weights.prefetch(&format!("{pf_pfx}.w1.weight"));
                                weights.prefetch(&format!("{pf_pfx}.w3.weight"));
                                weights.prefetch(&format!("{pf_pfx}.w2.weight"));
                            }
                            let tp = Instant::now();
                            if cold_raw_s_va[idx + 2].is_some() {
                                self.pack_expert_prefill_raw(stg_pair[r_idx & 1], numa_bg, layer_id, next2_eid)?;
                            } else {
                                self.pack_expert_prefill(stg_pair[r_idx & 1], weights, numa_bg, layer_id, next2_eid, gpu_cold_slots[idx + 2])?;
                            }
                            if prof_pf { pf_pack_us += tp.elapsed().as_secs_f64() * 1e6; }
                        }
                    }
                }
                if let Some(gs) = prev_gpu_sem.take() {
                    let tc = Instant::now();
                    self.dev.compute_wait(gs)?;
                    if prof_pf {
                        if prev_is_res { pf_moe_res_us += t_mr.elapsed().as_secs_f64() * 1e6; }
                        else { pf_moe_cold_us += tc.elapsed().as_secs_f64() * 1e6; }
                    }
                }
                if let Some(sem) = pending_dma.take() {
                    self.dev.dma_wait(sem)?;
                }
                // Kick Phase C BF16 pack ASYNC BEFORE joining `bg_handle` so HBM2 pack hides behind any CPU tail!
                let pack_sem_opt = if ablate_scale.is_none() {
                    self.push_f32_to_bf16_pack(
                        pf_fout + (tok_start * HIDDEN_DIM * 4) as u64,
                        pf_fnorm + (tok_start * HIDDEN_DIM * 2) as u64,
                        (active_c_len * HIDDEN_DIM / 4) as u32,
                        true,
                    );
                    self.cmd.kick_async(&mut self.dev)?
                } else {
                    None
                };
                if let Some(h) = bg_handle {
                    let tw = Instant::now();
                    h.join().map_err(|_| "cpu cold MoE prefill thread panicked".to_string())?;
                    if prof_pf { pf_cpu_wait_us += tw.elapsed().as_secs_f64() * 1e6; }
                }
                if let Some(ps) = pack_sem_opt {
                    self.dev.compute_wait(ps)?;
                }
                Ok(())
            });
            gpu_res?;

            // ---- Phase C: Deferred Inter-Layer Overlap (`37/40` layers!) or Eager 4-Stage Full-Duplex (`0, 13, 39`) ----
            // `pf_fnorm` ALREADY holds packed BF16 `pf_fout` (packed concurrently above!). On all 37 non-Engram transitions,
            // defer Phase C into layer `l+1`'s `Phase A1.1` so `97%` of PCIe+CPU AR hides behind layer `l+1` GPU compute!
            let t_pc = Instant::now();
            let use_bf16_c = ablate_scale.is_none();
            let next_has_engram = l + 1 < self.num_layers && self.layers[l + 1].engram.is_some();
            if use_bf16_c && l + 1 < self.num_layers && !next_has_engram && active_c_len > MAX_BATCH_M {
                let step_c: usize = std::env::var("VOLTA_PF_STEP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&s| s == 64 || s == 128 || s == 256 || s == 512)
                    .unwrap_or(128);
                pending_phase_c = Some(DeferredPhaseC {
                    cpu_uniq_toks,
                    cpu_delta,
                    cpu_cursor: 0,
                    step_c,
                });
            } else if use_bf16_c {
                // Default `step_c = 128` (`1.31 MB/GPU` -> `2.62 MB/socket` < `6.5 MiB` Intel Xeon 2-way DDIO LLC = 0 DRAM thrash!)
                let step_c: usize = std::env::var("VOLTA_PF_STEP")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&s| s == 64 || s == 128 || s == 256 || s == 512)
                    .unwrap_or(128);
                let pf_my_slot_b: u64 = (step_c * HIDDEN_DIM * 2) as u64;
                // Build explicit `pf.hc_split`-safe slices covering strictly `[tok_start .. c_len)`!
                let mut c_slices: Vec<(usize, usize)> = Vec::new();
                let mut c_off = tok_start;
                while c_off < c_len {
                    let bound = hc_split_chunk_bound(c_off, c_len, pf.hc_split);
                    let m_s = (bound - c_off).min(step_c);
                    c_slices.push((c_off, m_s));
                    c_off += m_s;
                }
                let n_slices = c_slices.len();
                let mut cpu_cursor = 0usize;
                let (off0, m0) = c_slices[0];
                let mut pending_d2h: Option<u32> = Some(self.dev.dma_copy_async(
                    self.ar_out_va,
                    pf_fnorm + (off0 * HIDDEN_DIM * 2) as u64,
                    m0 * HIDDEN_DIM * 2,
                ));
                let mut pending_h2d: Option<(usize, usize, usize, u32)> = None;
                let mut prev_gpu_sem: Option<u32> = None;
                let push_c_gr = |ctx: &mut RankCtx, sl: usize, s_off: usize, m_sl: usize, is_last: bool| {
                    let vram_in_va = pf_my + ((sl & 1) as u64) * pf_my_slot_b;
                    let hc_slice_va = pf.hc_x_va(s_off);
                    let fpost_slice = pf_ffn_post + (s_off * HC_MULT * 4) as u64;
                    let fcomb_slice = pf_ffn_comb + (s_off * 16 * 4) as u64;
                    let k_hcb = ctx.kb.hc_post_bf16.clone();
                    let mut p = Vec::with_capacity(44);
                    pu64(&mut p, vram_in_va);
                    pu64(&mut p, hc_slice_va);
                    pu64(&mut p, fpost_slice);
                    pu64(&mut p, fcomb_slice);
                    pu64(&mut p, hc_slice_va);
                    pu32(&mut p, HIDDEN_DIM as u32);
                    ctx.cmd.push(&k_hcb, ((HIDDEN_DIM / 1024) as u32, m_sl as u16, 1), p, true);
                    if is_last {
                        ctx.push_copy_f32_vec4(
                            pf_ffn_pre + (tok_start * HC_MULT * 4) as u64,
                            pf_pre_in + (tok_start * HC_MULT * 4) as u64,
                            (active_c_len * HC_MULT / 4) as u32,
                            false,
                        );
                    }
                };
                for s in 0..n_slices {
                    let (s_off, m_s) = c_slices[s];
                    let byte_off = (s & 1) * AR_PING_STRIDE;
                    if let Some(d) = pending_d2h.take() {
                        self.dev.dma_wait(d)?;
                    }
                    if s + 1 < n_slices {
                        let (n_off, m_n) = c_slices[s + 1];
                        let n_byte_off = ((s + 1) & 1) * AR_PING_STRIDE;
                        pending_d2h = Some(self.dev.dma_copy_async(
                            self.ar_out_va + n_byte_off as u64,
                            pf_fnorm + (n_off * HIDDEN_DIM * 2) as u64,
                            m_n * HIDDEN_DIM * 2,
                        ));
                    }
                    let hi_tok = (s_off + m_s) as u32;
                    let cpu_start = cpu_cursor;
                    while cpu_cursor < cpu_uniq_toks.len() && cpu_uniq_toks[cpu_cursor] < hi_tok {
                        cpu_cursor += 1;
                    }
                    let cpu_cnt = cpu_cursor - cpu_start;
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
                    if let Some(gs) = prev_gpu_sem.take() {
                        self.dev.compute_wait(gs)?;
                    }
                    if let Some((ps, p_off, pm, h2d_sem)) = pending_h2d.take() {
                        self.dev.dma2_wait(h2d_sem)?;
                        push_c_gr(self, ps, p_off, pm, false);
                        prev_gpu_sem = self.cmd.kick_async(&mut self.dev)?;
                    }
                    let dst_vram = pf_my + ((s & 1) as u64) * pf_my_slot_b;
                    let h2d_sem = self.dev.dma_copy_async_ch2(
                        dst_vram,
                        self.ar_in_va + byte_off as u64,
                        m_s * HIDDEN_DIM * 2,
                    );
                    pending_h2d = Some((s, s_off, m_s, h2d_sem));
                }
                if let Some(gs) = prev_gpu_sem.take() {
                    self.dev.compute_wait(gs)?;
                }
                if let Some((ps, p_off, pm, h2d_sem)) = pending_h2d.take() {
                    self.dev.dma2_wait(h2d_sem)?;
                    push_c_gr(self, ps, p_off, pm, true);
                    self.cmd.exec(&mut self.dev)?;
                }
            } else {
                let mut cpu_cursor = 0usize;
                let mut sub_off = tok_start;
                while sub_off < c_len {
                    let bound = hc_split_chunk_bound(sub_off, c_len, pf.hc_split);
                    let m = (bound - sub_off).min(512usize);
                    let hc_slice_va = pf.hc_x_va(sub_off);
                    let fout_slice = pf_fout + (sub_off * HIDDEN_DIM * 4) as u64;
                    let fpost_slice = pf_ffn_post + (sub_off * HC_MULT * 4) as u64;
                    let fcomb_slice = pf_ffn_comb + (sub_off * 16 * 4) as u64;
                    self.push_copy_f32_vec4(fout_slice, self.ar_out_va, (m * HIDDEN_DIM / 4) as u32, true);
                    self.cmd.exec(&mut self.dev)?;
                    let hi_tok = (sub_off + m) as u32;
                    let cpu_start = cpu_cursor;
                    while cpu_cursor < cpu_uniq_toks.len() && cpu_uniq_toks[cpu_cursor] < hi_tok {
                        cpu_cursor += 1;
                    }
                    if cpu_cursor > cpu_start {
                        let ar_out_f32 = unsafe {
                            std::slice::from_raw_parts_mut(self.dev.buf(self.ar_out_id).cpu_ptr as *mut f32, m * HIDDEN_DIM)
                        };
                        for ci in cpu_start..cpu_cursor {
                            let local_r = (cpu_uniq_toks[ci] as usize) - sub_off;
                            let dst = &mut ar_out_f32[local_r * HIDDEN_DIM..(local_r + 1) * HIDDEN_DIM];
                            let src = &cpu_delta[ci * HIDDEN_DIM..(ci + 1) * HIDDEN_DIM];
                            for d in 0..HIDDEN_DIM {
                                dst[d] += src[d];
                            }
                        }
                    }
                    self.ar_sum_ablate(m * HIDDEN_DIM, m, ablate_scale);
                    self.push_copy_f32_vec4(self.ar_in_va, pf_my, (m * HIDDEN_DIM / 4) as u32, true);
                    let k_hcp = self.kb.hc_post.clone();
                    let mut p = Vec::with_capacity(44);
                    pu64(&mut p, pf_my); pu64(&mut p, hc_slice_va); pu64(&mut p, fpost_slice);
                    pu64(&mut p, fcomb_slice); pu64(&mut p, hc_slice_va); pu32(&mut p, HIDDEN_DIM as u32);
                    self.cmd.push(&k_hcp, ((HIDDEN_DIM / 256) as u32, m as u16, 1), p, true);
                    sub_off += m;
                }
                self.push_copy_f32_vec4(
                    pf_ffn_pre + (tok_start * HC_MULT * 4) as u64,
                    pf_pre_in + (tok_start * HC_MULT * 4) as u64,
                    (active_c_len * HC_MULT / 4) as u32,
                    true,
                );
                self.cmd.exec(&mut self.dev)?;
            }
            if prof_pf { pf_phase_c_us += t_pc.elapsed().as_secs_f64() * 1e6; }
            if self.rank == 0 {
                if let Some((done_a, cum_a)) = pf_progress {
                    let new_prog = ((l + 1).min(pf_total_layers) * c_len) / pf_total_layers;
                    let delta = new_prog.saturating_sub(pf_reported_toks) as u64;
                    if delta > 0 {
                        done_a.fetch_add(delta, Ordering::Relaxed);
                        cum_a.fetch_add(delta, Ordering::Relaxed);
                        pf_reported_toks = new_prog;
                    }
                }
            }
        }
        if self.rank == 0 {
            if let Some((done_a, cum_a)) = pf_progress {
                let rem_delta = c_len.saturating_sub(pf_reported_toks) as u64;
                if rem_delta > 0 {
                    done_a.fetch_add(rem_delta, Ordering::Relaxed);
                    cum_a.fetch_add(rem_delta, Ordering::Relaxed);
                }
            }
        }

        if prof_pf && self.rank == 0 {
            let tot_ms = t_pf_all.elapsed().as_secs_f64() * 1e3;
            let avg_cold_tok = if pf_cold_cnt > 0 { pf_cold_toks as f64 / pf_cold_cnt as f64 } else { 0.0 };
            let pf_step: usize = std::env::var("VOLTA_PF_STEP")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&s| s == 64 || s == 128 || s == 256 || s == 512)
                .unwrap_or(128);
            let ced_tag = if ced_prefix_only {
                " CED-PREFIX 20/40".to_string()
            } else if let Some(toff) = inline_tail {
                format!(" INLINE-CED skip={toff} tail={}", c_len - toff)
            } else {
                String::new()
            };
            println!(
                "  [PREFILL PROF{ced_tag}] C={c_len} total={tot_ms:.1}ms ({:.1} tok/s) [ce2={} step={pf_step}] | emb={:.0}ms eng={:.0}ms attn={:.0}ms comp_idx={:.0}ms(tq_foll={:.0}ms) mla_wo={:.0}ms ar_a={:.0}ms gate_sh={:.0}ms | moe_res={:.0}ms({pf_res_cnt},pre={:.0}ms) pack={:.0}ms dma_w={:.0}ms moe_cold={:.0}ms cpu_w={:.0}ms(gpu={pf_cold_cnt}, cpu={pf_cpu_cold_cnt}, avg={avg_cold_tok:.0}t, <=32:{pf_cold_le32}, <=64:{pf_cold_le64}) | phase_c={:.0}ms",
                c_len as f64 / (tot_ms * 1e-3),
                self.dev.has_dual_ce(),
                pf_embed_us / 1e3, pf_engram_us / 1e3, pf_attn_us / 1e3, pf_comp_idx_us / 1e3, pf_tq_dec_us / 1e3,
                pf_mla_wo_us / 1e3, pf_ar_attn_us / 1e3, pf_gate_sh_us / 1e3,
                pf_moe_res_us / 1e3, pf_pre_us / 1e3, pf_pack_us / 1e3, pf_dma_wait_us / 1e3, pf_moe_cold_us / 1e3, pf_cpu_wait_us / 1e3,
                pf_phase_c_us / 1e3
            );
        }

        if ced_prefix_only {
            return Ok(Some(0));
        }

        // 3. Final LM Head on ONLY the last token (`c_len - 1`)!
        let last = c_len - 1;
        let k_hp = self.kb.hc_pre.clone();
        let mut p = Vec::with_capacity(28);
        pu64(&mut p, pf.hc_x_va(last));
        pu64(&mut p, pf_pre_in + (last * HC_MULT * 4) as u64);
        pu64(&mut p, self.sc.sub_f32);
        pu32(&mut p, HIDDEN_DIM as u32);
        self.cmd.push(&k_hp, ((HIDDEN_DIM / 256) as u32, 1, 1), p, true);
        self.push_rms_f32(1, self.sc.sub_f32, self.final_norm, self.sc.norm_f16, HIDDEN_DIM as u32, true);
        let (v_start_u, v_loc_u) = ds4_vocab_shard(self.rank, self.tp);
        let v_loc = v_loc_u as u32;
        let v_base = v_start_u as u32;
        self.push_bf16(1, self.sc.norm_f16, self.head_w, self.sc.head_logits, v_loc, HIDDEN_DIM as u32, 1.0, 0.0, true);

        let has_quarantine = self.active_quarantine.is_some();
        let pred = if sampling.is_greedy() && !has_quarantine {
            self.push_argmax(1, self.sc.head_logits, self.ar_out_va, v_loc, v_loc, true);
            self.cmd.exec(&mut self.dev)?;
            let (bv, bi, sv, si) = unsafe {
                let ptr = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
                (f32::from_bits(*ptr), *ptr.add(1), f32::from_bits(*ptr.add(2)), *ptr.add(3))
            };
            if self.token_recycle_enabled {
                let (gid, top4, n_v) = self.hub.all_reduce_top4_from_top2(self.rank, bv, v_base + bi, sv, v_base + si);
                if n_v > 0 {
                    self.token_recycler.update(input_ids[last], &top4[..n_v]);
                }
                gid
            } else {
                self.hub.all_reduce_argmax(self.rank, bv, v_base + bi).1
            }
        } else if self.gpu_sample && !has_quarantine && !sampling.has_penalties() && sampling.temperature > 1e-6 {
            self.push_vocab_shard_topk64_lse(
                1,
                self.sc.head_logits,
                self.ar_out_va,
                0,
                v_loc,
                v_base,
                v_loc,
                sampling.temperature,
                true,
            );
            self.cmd.exec(&mut self.dev)?;
            self.hub.all_gather_f32(self.rank, VOCAB_SHARD_RECORD_U32S);
            let mut fb_mode = 0u32; // 0 = done, 1 = full fallback, 2 = conditional tail fallback
            let mut tail_floor = f32::NEG_INFINITY;
            let mut picked = 0u32;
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
                match sample_from_shards(&shards, sampling, rng) {
                    ShardSampleResult::Sampled(tid) => picked = tid,
                    ShardSampleResult::NeedTailFallback { cert_floor } => {
                        fb_mode = 2;
                        tail_floor = cert_floor;
                    }
                    ShardSampleResult::NeedFullFallback => fb_mode = 1,
                }
                let pair = [fb_mode, picked];
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..8].copy_from_slice(u32_bytes(&pair));
            }
            self.hub.broadcast_from_rank0(self.rank, 8);
            let (fb_flag, tok_fast) = unsafe {
                let p = self.dev.buf(self.ar_in_id).cpu_ptr as *const u32;
                (*p, *p.add(1))
            };
            if fb_flag == 0 {
                tok_fast
            } else {
                let mut row_logits = Vec::new();
                self.gather_vocab_logits_row(self.sc.head_logits, &mut row_logits)?;
                if self.rank == 0 {
                    let tid = if fb_mode == 2 {
                        sample_from_tail_logits(&row_logits, sampling, tail_floor, rng)
                    } else {
                        let hist_tail = compact_penalty_history(history, sampling, 0);
                        sample_from_logits(&mut row_logits, sampling, &hist_tail, rng)
                    };
                    self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4].copy_from_slice(&tid.to_le_bytes());
                }
                self.hub.broadcast_from_rank0(self.rank, 4);
                unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32) }
            }
        } else {
            self.cmd.exec(&mut self.dev)?;
            let mut row_logits = Vec::new();
            self.gather_vocab_logits_row(self.sc.head_logits, &mut row_logits)?;
            if self.rank == 0 {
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
                let hist_tail = compact_penalty_history(history, sampling, 0);
                let tid = sample_from_logits(&mut row_logits, sampling, &hist_tail, rng);
                self.dev.buf_mut(self.ar_out_id).as_mut_slice()[..4].copy_from_slice(&tid.to_le_bytes());
            }
            self.hub.broadcast_from_rank0(self.rank, 4);
            unsafe { *(self.dev.buf(self.ar_in_id).cpu_ptr as *const u32) }
        };
        Ok(Some(pred))
    }
}
