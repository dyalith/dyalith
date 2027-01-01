use dyalith_runtime::multi_volta::{GPU_AR_SIG_ATTN_OFF, upload_vram_chunked};
use dyalith_isa_sm70::ops_sm70::SplitKOut;
use dyalith_kv::kv_store::{HEAD_DIM, WINDOW_RING_CAP, precompute_yarn_rope_window};
use dyalith_formats::safetensors::{SafeTensorsSet, bf16_to_f32, f32_to_f16};

use super::RankCtx;
use super::super::constants::{
    CTRL_POS_OFF, CTRL_ROPE_CMP_OFF, CTRL_ROPE_WIN_OFF, DSPARK_MARKOV_RANK, EXACT_MOE_MAX_M, HC_MULT,
    HIDDEN_DIM,
};
use super::super::spec_tree::SpecTreeMeta;
use super::super::weight_loader::{embed_row_to_bf16_bytes, f32_bytes, pf32, pu32, pu64, u16_bytes, u32_bytes};

impl RankCtx {
    #[inline]
    pub(super) fn write_ar_in_f32(&mut self, data: &[f32]) {
        let dst = self.dev.buf_mut(self.ar_in_id).as_mut_slice();
        dst[..data.len() * 4].copy_from_slice(f32_bytes(data));
    }

    #[inline]
    pub(super) fn write_sys_ctrl(&mut self, off: usize, bytes: &[u8]) {
        let dst = self.dev.buf_mut(self.ar_in_id).as_mut_slice();
        dst[off..off + bytes.len()].copy_from_slice(bytes);
    }

    #[inline]
    pub(super) fn sys_ctrl_va(&self, off: usize) -> u64 {
        self.ar_in_va + off as u64
    }

    #[inline]
    pub(super) fn read_ar_out_f32(&self, len: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.dev.buf(self.ar_out_id).cpu_ptr as *const f32, len) }
    }

    #[inline]
    pub(in crate::ds4_engine) fn read_ar_in_f32(&self, len: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.dev.buf(self.ar_in_id).cpu_ptr as *const f32, len) }
    }

    /// Select deterministic Split-K factor (`20x = 0`) for `HMMA.884 16×32×64` decode shapes (`BF16` & `FP8 K%128!=0`).
    #[inline]
    pub(super) fn choose_hmma16_split_k(m: usize, n: u32, k: u32) -> u32 {
        let m_tiles = ((m + 15) / 16) as u32;
        let n_ctas = (n / 32) * m_tiles;
        let k_tiles = k / 64;
        if n_ctas >= 256 || k_tiles < 8 {
            return 1;
        }
        let target_ctas = 288u32;
        let ideal = (target_ctas + n_ctas - 1) / n_ctas;
        let max_sk = ideal.min(16);
        let mut best = 1u32;
        for sk in 2..=max_sk {
            if k_tiles % sk == 0
                && k_tiles / sk >= 5
                && (sk as usize) * m * (n as usize) * 4 <= 2 * 1024 * 1024
            {
                best = sk;
            }
        }
        best
    }

    /// PR #26 silicon-verified GV100 selector: `16x16x128` (`6` CTAs/SM, 128B full-cacheline coalesced,
    /// `2×` fewer W ALU insns, `2×` N-CTAs) beats `16x32x128` on every `K%128==0, N<8192` decode shape
    /// (`wq_a`, `wkv`, `wo_a`, `wo_b`, `sh13`, `ewkv`), while `16x32x128` stays slightly faster on `wq_b (N>=8192)`.
    #[inline]
    pub(super) fn use_fp8_16128(n: u32, k: u32) -> bool {
        k % 128 == 0 && n % 16 == 0 && n < 8192
    }

    /// Select deterministic Split-K factor (`20x = 0`) for FP8 `HMMA.884` decode (`16×16×128` when
    /// `use_fp8_16128`, else `16×32×128` for `K%128==0`, else `16×32×64` for `K%128!=0`).
    #[inline]
    pub(super) fn choose_hmma16_split_k_fp8(m: usize, n: u32, k: u32) -> u32 {
        if k % 128 != 0 {
            return Self::choose_hmma16_split_k(m, n, k);
        }
        let m_tiles = ((m + 15) / 16) as u32;
        let use_16 = Self::use_fp8_16128(n, k);
        let n_ctas = (n / if use_16 { 16 } else { 32 }) * m_tiles;
        let k_tiles = k / 128;
        let sat_ctas = if use_16 { 320u32 } else { 256u32 };
        if n_ctas >= sat_ctas || k_tiles < 8 {
            return 1;
        }
        let target_ctas = if use_16 { 480u32 } else { 320u32 };
        let ideal = (target_ctas + n_ctas - 1) / n_ctas;
        let max_sk = ideal.min(16);
        let mut best = 1u32;
        for sk in 2..=max_sk {
            if k_tiles % sk == 0
                && k_tiles / sk >= 4
                && (sk as usize) * m * (n as usize) * 4 <= 2 * 1024 * 1024
            {
                best = sk;
            }
        }
        best
    }

    /// Allocate the next disjoint 2 MiB slot inside `self.sc.splitk_part` (`8 MiB` total).
    #[inline]
    fn next_splitk_part_va(&mut self) -> u64 {
        let va = self.sc.splitk_part + (self.splitk_slot as u64) * (2 * 1024 * 1024);
        self.splitk_slot = (self.splitk_slot + 1) & 3;
        va
    }

    /// Push deterministic L2-resident Split-K reduction (`F32`, fused `F16`, or fused `BF16`, `20x = 0`!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_splitk_reduce_mode(
        &mut self,
        out_mode: SplitKOut,
        part_va: u64,
        m: usize,
        y_dst: u64,
        n: u32,
        y_row_bytes: u32,
        sk: u32,
        alpha: f32,
        beta: f32,
        wb: bool,
    ) {
        let k_cl = match out_mode {
            SplitKOut::F32 => self.kb.splitk_reduce_f32.clone(),
            SplitKOut::F16 => self.kb.splitk_reduce_f16.clone(),
            SplitKOut::BF16 => self.kb.splitk_reduce_bf16.clone(),
        };
        let n_vec4 = n / 4;
        let part_stride_bytes = (m as u32) * n * 4;
        let mut p = Vec::with_capacity(40);
        pu64(&mut p, part_va);
        pu64(&mut p, y_dst);
        pu32(&mut p, n_vec4);
        pu32(&mut p, part_stride_bytes);
        pu32(&mut p, y_row_bytes);
        pu32(&mut p, sk);
        pf32(&mut p, alpha);
        pf32(&mut p, beta);
        self.cmd.push(&k_cl, ((n_vec4 + 63) / 64, m as u16, 1), p, wb);
    }

    /// Push deterministic L2-resident Split-K FP32 reduction (`wb = true`).
    #[allow(clippy::too_many_arguments)]
    fn push_splitk_reduce(&mut self, part_va: u64, m: usize, y_dst: u64, n: u32, y_row_bytes: u32, sk: u32, alpha: f32, beta: f32) {
        self.push_splitk_reduce_mode(SplitKOut::F32, part_va, m, y_dst, n, y_row_bytes, sk, alpha, beta, true);
    }

    /// Phase 1 of Split-K FP8 `HMMA16`: automatically uses `16×16×128` (`6 CTAs/SM`) when `use_fp8_16128`,
    /// else `16×32×128` when `K % 128 == 0`, else `16×32×64`, writing unscaled partials into a disjoint 2 MiB slot!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_fp8_sk_phase1(&mut self, m: usize, x: u64, w: u64, s: u64, n: u32, k: u32, sk: u32, wb: bool) -> u64 {
        let (k_cl, k_step, n_tile) = if Self::use_fp8_16128(n, k) {
            (self.kb.fp8_hmma16x16x128_sk.clone(), 128u32, 16u32)
        } else if k % 128 == 0 {
            (self.kb.fp8_hmma16x128_sk.clone(), 128u32, 32u32)
        } else {
            (self.kb.fp8_hmma16_sk.clone(), 64u32, 32u32)
        };
        let part_va = self.next_splitk_part_va();
        let mut p = Vec::with_capacity(56);
        pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, part_va);
        pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, 1.0); pf32(&mut p, 0.0);
        pu32(&mut p, m as u32); pu32(&mut p, (k / k_step) / sk);
        self.cmd.push(&k_cl, (n / n_tile, ((m + 15) / 16) as u16, sk as u16), p, wb);
        part_va
    }

    /// Phase 1 of Split-K BF16 `HMMA16`: writes unscaled partials into a disjoint 2 MiB slot!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_bf16_sk_phase1(&mut self, m: usize, x: u64, w: u64, n: u32, k: u32, sk: u32, wb: bool) -> u64 {
        let part_va = self.next_splitk_part_va();
        let mut p = Vec::with_capacity(48);
        pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, part_va);
        pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, 1.0); pf32(&mut p, 0.0);
        pu32(&mut p, m as u32); pu32(&mut p, (k / 64) / sk);
        let k_cl = self.kb.bf16_hmma16_sk.clone();
        self.cmd.push(&k_cl, (n / 32, ((m + 15) / 16) as u16, sk as u16), p, wb);
        part_va
    }

    /// Phase 1 of Split-K Strided FP8 `HMMA16` (`wo_a`): uses `16×16×128` when `use_fp8_16128`, else `16×32×128`!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_fp8_strided_sk_phase1(
        &mut self, m: usize, x: u64, w: u64, s: u64, n: u32, k: u32, x_row_bytes: u32, y_row_bytes: u32, sk: u32, wb: bool,
    ) -> u64 {
        let (k_cl, k_step, n_tile) = if Self::use_fp8_16128(n, k) {
            (self.kb.fp8_hmma16x16x128_strided_sk.clone(), 128u32, 16u32)
        } else if k % 128 == 0 {
            (self.kb.fp8_hmma16x128_strided_sk.clone(), 128u32, 32u32)
        } else {
            (self.kb.fp8_hmma16_strided_sk.clone(), 64u32, 32u32)
        };
        let part_va = self.next_splitk_part_va();
        let mut p = Vec::with_capacity(64);
        pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, part_va);
        pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, 1.0); pf32(&mut p, 0.0);
        pu32(&mut p, m as u32); pu32(&mut p, x_row_bytes); pu32(&mut p, y_row_bytes);
        pu32(&mut p, (k / k_step) / sk);
        self.cmd.push(&k_cl, (n / n_tile, ((m + 15) / 16) as u16, sk as u16), p, wb);
        part_va
    }

    /// Push FP8 projection: automatically selects:
    /// - `HMMA.884 128×64×32` for `M >= 128` (`% 128 == 0`) prefill super-chunks
    /// - `HMMA.884  64×64×32` for `M >= 64`  (`% 64 == 0`) prefill chunks
    /// - `HMMA.884  16×32×128` (`4×`-K-split, `K % 128 == 0`) or `16×32×64` (+ deterministic Split-K) for `M ∈ 4..=32`!
    /// - Zero-SMEM coalesced `fp8_gemv` for `M <= 3`!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_fp8(&mut self, m: usize, x: u64, w: u64, s: u64, y: u64, n: u32, k: u32, alpha: f32, beta: f32, wb: bool) {
        // Silicon-verified GV100 dispatch: Direct-Acc `128x64` (`regs=96`, 2 CTAs/SM = 16 warps/SM, `38–41 TF`!)
        // beats `128x128` (`regs=160`, 1 CTA/SM) on ALL DS4 shapes (`wqb`, `wo_b`, `ewkv`, `sh1/2/3`, `wo_a`, `wqa`, `wkv`)!
        if m >= 128 && m % 128 == 0 && n % 64 == 0 && k % 32 == 0 && (n / 64) * ((m / 128) as u32) >= 32 {
            let mut p = Vec::with_capacity(48);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            let k_cl = self.kb.fp8_hmma128.clone();
            self.cmd.push(&k_cl, (n / 64, (m / 128) as u16, 1), p, wb);
        } else if m >= 64 && m % 64 == 0 && n % 64 == 0 && k % 32 == 0 {
            let mut p = Vec::with_capacity(48);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            let k_cl = self.kb.fp8_hmma64.clone();
            self.cmd.push(&k_cl, (n / 64, (m / 64) as u16, 1), p, wb);
        } else if (4..=32).contains(&m) && n % 32 == 0 && k % 64 == 0 {
            let gy = ((m + 15) / 16) as u16;
            let sk = Self::choose_hmma16_split_k_fp8(m, n, k);
            if sk > 1 {
                let part_va = self.push_fp8_sk_phase1(m, x, w, s, n, k, sk, wb);
                self.push_splitk_reduce(part_va, m, y, n, n * 4, sk, alpha * 0.25, beta);
            } else {
                let mut p = Vec::with_capacity(52);
                pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
                pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
                pu32(&mut p, m as u32);
                let (k_cl, n_tile) = if Self::use_fp8_16128(n, k) {
                    (self.kb.fp8_hmma16x16x128.clone(), 16u32)
                } else if k % 128 == 0 {
                    (self.kb.fp8_hmma16x128.clone(), 32u32)
                } else {
                    (self.kb.fp8_hmma16.clone(), 32u32)
                };
                self.cmd.push(&k_cl, (n / n_tile, gy, 1), p, wb);
            }
        } else {
            let mut p = Vec::with_capacity(48);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            let (kern, _) = self.kb.fp8_for_m(m);
            let k_cl = kern.clone();
            self.cmd.push(&k_cl, (n / 4, 1, 1), p, wb);
        }
    }

    /// Push fused coalesced 128-bit (`vec4`) VRAM -> VRAM/sysmem copy directly inside `self.cmd`!
    pub(super) fn push_copy_f32_vec4(&mut self, src: u64, dst: u64, count_vec4: u32, wb: bool) {
        let k_cl = self.kb.copy_f32_vec4.clone();
        let mut p = Vec::with_capacity(20);
        pu64(&mut p, src); pu64(&mut p, dst); pu32(&mut p, count_vec4);
        self.cmd.push(&k_cl, ((count_vec4 + 255) / 256, 1, 1), p, wb);
    }

    /// Push zero-sync 2D strided GPU copy (`rows x cols_u32` u32 words).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_copy_2d_u32(&mut self, src: u64, dst: u64, src_stride_u32: u32, dst_stride_u32: u32, cols_u32: u32, rows: u32, wb: bool) {
        let k_cl = self.kb.copy_2d_u32.clone();
        let mut p = Vec::with_capacity(28);
        pu64(&mut p, src); pu64(&mut p, dst);
        pu32(&mut p, src_stride_u32); pu32(&mut p, dst_stride_u32); pu32(&mut p, cols_u32);
        self.cmd.push(&k_cl, ((cols_u32 + 255) / 256, rows as u16, 1), p, wb);
    }

    /// Push strided batched FP8 projection (`wo_a`): uses `HMMA.884 16×32×32` strided for `M ∈ 2..=16`!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_fp8_strided(
        &mut self,
        m: usize,
        x: u64,
        w: u64,
        s: u64,
        y: u64,
        n: u32,
        k: u32,
        x_row_bytes: u32,
        y_row_bytes: u32,
        alpha: f32,
        beta: f32,
        wb: bool,
    ) {
        if (4..=32).contains(&m) && n % 32 == 0 && k % 64 == 0 {
            let gy = ((m + 15) / 16) as u16;
            let sk = Self::choose_hmma16_split_k_fp8(m, n, k);
            if sk > 1 {
                let part_va = self.push_fp8_strided_sk_phase1(m, x, w, s, n, k, x_row_bytes, y_row_bytes, sk, wb);
                self.push_splitk_reduce(part_va, m, y, n, y_row_bytes, sk, alpha * 0.25, beta);
            } else {
                let (k_cl, n_tile) = if Self::use_fp8_16128(n, k) {
                    (self.kb.fp8_hmma16x16x128_strided.clone(), 16u32)
                } else if k % 128 == 0 {
                    (self.kb.fp8_hmma16x128_strided.clone(), 32u32)
                } else {
                    (self.kb.fp8_hmma16_strided.clone(), 32u32)
                };
                let mut p = Vec::with_capacity(60);
                pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
                pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
                pu32(&mut p, m as u32); pu32(&mut p, x_row_bytes); pu32(&mut p, y_row_bytes);
                self.cmd.push(&k_cl, (n / n_tile, gy, 1), p, wb);
            }
        } else {
            let k_cl = self.kb.fp8_strided_for_m(m).clone();
            let mut p = Vec::with_capacity(56);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, s); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            pu32(&mut p, x_row_bytes); pu32(&mut p, y_row_bytes);
            self.cmd.push(&k_cl, (n / 4, 1, 1), p, wb);
        }
    }

    /// Push parallel GPU row-wise `argmax` (`[m, v]` FP32 -> `16 * m` bytes `(v1, i1, v2, i2)` directly into sysmem!).
    pub(super) fn push_argmax(&mut self, m: usize, logits_va: u64, out_va: u64, v: u32, row_stride_elems: u32, wb: bool) {
        let k_cl = self.kb.argmax_f32.clone();
        let mut p = Vec::with_capacity(24);
        pu64(&mut p, logits_va); pu64(&mut p, out_va);
        pu32(&mut p, v); pu32(&mut p, row_stride_elems);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    /// PR #32 Pillar 1: Push GPU row-wise exact vocab-shard `Top-64 + LogSumExp + DraftLogit` (`528 B/row` directly
    /// into coherent sysmem -> `245×` less PCIe than `all_gather_f32`!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_vocab_shard_topk64_lse(
        &mut self,
        m: usize,
        logits_va: u64,
        out_va: u64,
        query_ids_va: u64,
        v_loc: u32,
        v_base: u32,
        row_stride_elems: u32,
        temperature: f32,
        wb: bool,
    ) {
        let k_cl = self.kb.vocab_shard_topk64_lse.clone();
        let inv_temp_l2e = (1.0f32 / temperature.max(1e-6)) * std::f32::consts::LOG2_E;
        let mut p = Vec::with_capacity(40);
        pu64(&mut p, logits_va);
        pu64(&mut p, out_va);
        pu64(&mut p, query_ids_va);
        pu32(&mut p, v_loc);
        pu32(&mut p, v_base);
        pu32(&mut p, row_stride_elems);
        pf32(&mut p, inv_temp_l2e);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    /// Push fused 160-CTA `DSpark` Markov Head GEMV (`[v, 256]` BF16 × `[256]` FP16) + Logit Add + Top-2 Argmax!
    /// Returns `g_cta` (number of 16-byte `(v1, i1, v2, i2)` records written to `out_va`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_markov_gemv_top2(&mut self, x_va: u64, w_va: u64, logits_va: u64, out_va: u64, v_rows: u32, wb: bool) -> usize {
        let g_cta = (((v_rows as usize) + 7) / 8).min(160).max(1);
        let row_stride = (g_cta * 8) as u32;
        let k_cl = self.kb.markov_gemv_top2.clone();
        let mut p = Vec::with_capacity(40);
        pu64(&mut p, x_va);
        pu64(&mut p, w_va);
        pu64(&mut p, logits_va);
        pu64(&mut p, out_va);
        pu32(&mut p, v_rows);
        pu32(&mut p, row_stride);
        self.cmd.push(&k_cl, (g_cta as u32, 1, 1), p, wb);
        g_cta
    }

    /// Fast host-side reduction of `g_cta` (`<= 160`, `~150 ns`) `(v1, i1, v2, i2)` records from `ar_out_id`
    /// with exact lowest-index tie-breaking!
    #[inline]
    pub(super) fn reduce_top2_from_ar_out(&self, n_ctas: usize) -> (f32, u32, f32, u32) {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        let mut sec_v = f32::NEG_INFINITY;
        let mut sec_i = 0u32;
        let mut consider = |v: f32, id: u32| {
            if v > best_v || (v == best_v && id < best_i) {
                sec_v = best_v;
                sec_i = best_i;
                best_v = v;
                best_i = id;
            } else if v > sec_v || (v == sec_v && id < sec_i) {
                sec_v = v;
                sec_i = id;
            }
        };
        unsafe {
            let p = self.dev.buf(self.ar_out_id).cpu_ptr as *const u32;
            for c in 0..n_ctas {
                let v1 = f32::from_bits(*p.add(c * 4));
                let i1 = *p.add(c * 4 + 1);
                let v2 = f32::from_bits(*p.add(c * 4 + 2));
                let i2 = *p.add(c * 4 + 3);
                if v1 > f32::NEG_INFINITY {
                    consider(v1, i1);
                }
                if v2 > f32::NEG_INFINITY {
                    consider(v2, i2);
                }
            }
        }
        (best_v, best_i, sec_v, sec_i)
    }

    /// Copy `ids` BF16 embedding rows from RAM-pinned `embed_bf16` (0 disk faults, 0 Q8_0 dequant!)
    /// or fall back to mmap `SafeTensorsSet`.
    #[inline]
    pub(super) fn copy_embed_rows_bf16(&self, weights: &SafeTensorsSet, ids: &[u32], dst: &mut [u8]) -> Result<(), String> {
        let row_b = HIDDEN_DIM * 2;
        if let Some(ref pinned) = self.embed_bf16 {
            for (mi, &tid) in ids.iter().enumerate() {
                let r = (tid as usize) * HIDDEN_DIM;
                dst[mi * row_b..(mi + 1) * row_b].copy_from_slice(u16_bytes(&pinned[r..r + HIDDEN_DIM]));
            }
            return Ok(());
        }
        let (emb_info, emb_b) = weights.bytes("embed.weight")?;
        for (mi, &tid) in ids.iter().enumerate() {
            embed_row_to_bf16_bytes(emb_info.dtype, emb_b, tid as usize, &mut dst[mi * row_b..(mi + 1) * row_b]);
        }
        Ok(())
    }

    /// Copy ONE `markov_head.embed` row (`256` FP16) from RAM-pinned `markov_emb_f16` (0 disk faults, 0 BF16->FP16 loop!)
    /// or fall back to mmap `SafeTensorsSet`.
    #[inline]
    pub(super) fn copy_markov_emb_row_f16(&self, weights: &SafeTensorsSet, tid: u32, dst: &mut [u16; DSPARK_MARKOV_RANK]) -> Result<(), String> {
        if let Some(ref pinned) = self.markov_emb_f16 {
            let off = (tid as usize) * DSPARK_MARKOV_RANK;
            dst.copy_from_slice(&pinned[off..off + DSPARK_MARKOV_RANK]);
            return Ok(());
        }
        let (_, m_emb_b) = weights.bytes("mtp.2.markov_head.embed.weight")?;
        let off = (tid as usize) * DSPARK_MARKOV_RANK * 2;
        for d in 0..DSPARK_MARKOV_RANK {
            let bv = u16::from_le_bytes([m_emb_b[off + d * 2], m_emb_b[off + d * 2 + 1]]);
            dst[d] = f32_to_f16(bf16_to_f32(bv));
        }
        Ok(())
    }

    /// Push `hc_mixes` Stage 1 (`M=1`: 192-CTA `s32`; `M=2..=7`: 192-CTA `m6_s32`; `M>=8`: `wide` 16-split SMEM-X).
    pub(super) fn push_hc_mixes_proj(&mut self, m: usize, x_va: u64, w_va: u64, wb: bool) {
        if m == 1 {
            let k_cl = self.kb.hc_mixes_proj_s32.clone();
            let mut p = Vec::with_capacity(28);
            pu64(&mut p, x_va); pu64(&mut p, w_va); pu64(&mut p, self.sc.hc_part);
            pu32(&mut p, (HC_MULT * HIDDEN_DIM) as u32);
            self.cmd.push(&k_cl, (32, 6, 1), p, wb);
        } else if m >= 8 {
            let k_cl = self.kb.hc_mixes_proj_wide.clone();
            let mut p = Vec::with_capacity(32);
            pu64(&mut p, x_va); pu64(&mut p, w_va); pu64(&mut p, self.sc.hc_part);
            pu32(&mut p, (HC_MULT * HIDDEN_DIM) as u32);
            pu32(&mut p, m as u32);
            self.cmd.push(&k_cl, (16, ((m + 3) / 4) as u16, 1), p, wb);
        } else {
            let k_cl = self.kb.hc_mixes_proj_m6_s32.clone();
            let mut p = Vec::with_capacity(32);
            pu64(&mut p, x_va); pu64(&mut p, w_va); pu64(&mut p, self.sc.hc_part);
            pu32(&mut p, (HC_MULT * HIDDEN_DIM) as u32);
            pu32(&mut p, m as u32);
            self.cmd.push(&k_cl, (32, 6, ((m + 5) / 6) as u16), p, wb);
        }
    }

    /// Push 1-warp `hc_mixes` Stage 2 (`sinkhorn_s32` for `M<8`, `sinkhorn` 16-split for `M>=8`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_hc_mixes_sinkhorn(&mut self, m: usize, sc_va: u64, bs_va: u64, pre_va: u64, post_va: u64, comb_va: u64, wb: bool) {
        let k_cl = if m >= 8 {
            self.kb.hc_mixes_sinkhorn.clone()
        } else {
            self.kb.hc_mixes_sinkhorn_s32.clone()
        };
        let mut p = Vec::with_capacity(64);
        pu64(&mut p, self.sc.hc_part); pu64(&mut p, sc_va); pu64(&mut p, bs_va);
        pu64(&mut p, pre_va); pu64(&mut p, post_va); pu64(&mut p, comb_va);
        pf32(&mut p, 1.0 / ((HC_MULT * HIDDEN_DIM) as f32));
        pf32(&mut p, 1e-20); pf32(&mut p, 1e-6); pu32(&mut p, 20);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    /// Push zero-sync GPU ring scatter (`src_kv_f16[0..m]` -> `win_kv_base[(start_pos+mi) & ring_mask]`, `0.5 µs`!).
    pub(super) fn push_kv_scatter_ring_masked(
        &mut self,
        m: usize,
        src_kv_va: u64,
        win_kv_va: u64,
        start_pos: usize,
        ring_mask: u32,
        wb: bool,
    ) {
        let k_cl = self.kb.kv_scatter_ring.clone();
        let mut p = Vec::with_capacity(24);
        pu64(&mut p, src_kv_va);
        pu64(&mut p, win_kv_va);
        pu32(&mut p, start_pos as u32);
        pu32(&mut p, ring_mask);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    pub(super) fn push_kv_scatter_ring(&mut self, m: usize, src_kv_va: u64, win_kv_va: u64, start_pos: usize, wb: bool) {
        self.push_kv_scatter_ring_masked(m, src_kv_va, win_kv_va, start_pos, (WINDOW_RING_CAP - 1) as u32, wb);
    }

    /// Push BF16 projection:
    /// - `M >= 64` (`% 64 == 0`), `N % 64 == 0`, `K % 32 == 0`: `bf16_hmma_64x64x32` Tensor Core GEMM (`36×` faster!)
    /// - `M ∈ 4..=16`, `N % 32 == 0`, `K % 64 == 0`: Direct-Acc `bf16_hmma_16x32x64` (`2.4×` faster on `lm_head` & `gate_w`!)
    /// - `M == 1`: `bf16_m1`, otherwise chunked `bf16_m6`!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_bf16(&mut self, m: usize, x: u64, w: u64, y: u64, n: u32, k: u32, alpha: f32, beta: f32, wb: bool) {
        if m >= 64 && m % 64 == 0 && n % 64 == 0 && k % 32 == 0 {
            let k_cl = self.kb.bf16_hmma64.clone();
            let mut p = Vec::with_capacity(40);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            self.cmd.push(&k_cl, (n / 64, (m / 64) as u16, 1), p, wb);
        } else if (4..=32).contains(&m) && n % 32 == 0 && k % 64 == 0 {
            let gy = ((m + 15) / 16) as u16;
            let sk = Self::choose_hmma16_split_k(m, n, k);
            if sk > 1 {
                let part_va = self.next_splitk_part_va();
                let k_cl = self.kb.bf16_hmma16_sk.clone();
                let mut p = Vec::with_capacity(48);
                pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, part_va);
                pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, 1.0); pf32(&mut p, 0.0);
                pu32(&mut p, m as u32); pu32(&mut p, (k / 64) / sk);
                self.cmd.push(&k_cl, (n / 32, gy, sk as u16), p, wb);
                self.push_splitk_reduce(part_va, m, y, n, n * 4, sk, alpha, beta);
            } else {
                let k_cl = self.kb.bf16_hmma16.clone();
                let mut p = Vec::with_capacity(44);
                pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, y);
                pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
                pu32(&mut p, m as u32);
                self.cmd.push(&k_cl, (n / 32, gy, 1), p, wb);
            }
        } else if m == 1 {
            let k_cl = self.kb.bf16_m1.clone();
            let mut p = Vec::with_capacity(40);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            self.cmd.push(&k_cl, (n / 4, 1, 1), p, wb);
        } else {
            // Single-launch `grid.y = ceil(m / 6)` batching: turns 86 sequential launches (`weights_proj N=8, M=512`)
            // into ONE 172-CTA launch saturating all 80 SMs from L2 cache (`86×` faster, `-500 ms` in comp_idx)!
            let k_cl = self.kb.bf16_m6.clone();
            let mut p = Vec::with_capacity(40);
            pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, y);
            pu32(&mut p, n); pu32(&mut p, k); pf32(&mut p, alpha); pf32(&mut p, beta);
            self.cmd.push(&k_cl, (n / 4, ((m + 5) / 6) as u16, 1), p, wb);
        }
    }

    pub(super) fn push_rms_f32(&mut self, m: usize, x: u64, w: u64, y: u64, d: u32, wb: bool) {
        // Track 9 single-pass register-fused RMSNorm (`LDG.E.128 -> STG.E.64`, BF16 weights, D <= 6144).
        // Toggle via `DYALITH_DS4_FUSED=0` for instant A/B silicon parity checks.
        let k_cl = if self.turbo_flags.fused_kernels && d >= 4 && d <= 6144 && d % 4 == 0 {
            self.kb.ds4_fused_rmsnorm_f32.clone()
        } else {
            self.kb.rms_f32.clone()
        };
        let mut p = Vec::with_capacity(36);
        pu64(&mut p, x); pu64(&mut p, w); pu64(&mut p, y);
        pu32(&mut p, d); pf32(&mut p, 1.0 / (d as f32)); pf32(&mut p, 1e-20);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    /// Track 9: Fused `hc_post + hc_pre + RMSNorm(BF16 w -> FP16)` (`ar_mode = 0`, `D = 5120`),
    /// collapsing `2 -> 1` kernel launches and removing 80 KiB/row HBM2 round-trips.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_ds4_fused_hc_post_pre_rms_f16(
        &mut self,
        m: usize,
        sub_va: u64,
        res_va: u64,
        post_va: u64,
        comb_va: u64,
        pre_va: u64,
        out_va: u64,
        w_va: u64,
        y_va: u64,
        sub_is_bf16: bool,
        wb: bool,
    ) {
        debug_assert_eq!(HIDDEN_DIM, 5120);
        let k_cl = if sub_is_bf16 {
            self.kb.ds4_fused_hc_post_bf16_pre_rms_f16.clone()
        } else {
            self.kb.ds4_fused_hc_post_f32_pre_rms_f16.clone()
        };
        let mut p = Vec::with_capacity(76);
        pu64(&mut p, sub_va);
        pu64(&mut p, res_va);
        pu64(&mut p, post_va);
        pu64(&mut p, comb_va);
        pu64(&mut p, pre_va);
        pu64(&mut p, out_va);
        pu64(&mut p, w_va);
        pu64(&mut p, y_va);
        pu32(&mut p, HIDDEN_DIM as u32);
        pf32(&mut p, 1.0 / (HIDDEN_DIM as f32));
        pf32(&mut p, 1e-20);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    /// Track 9: Fused 4-GPU Zero-Host BAR1/GPU-AR `(s0+s1)+(s2+s3) + hc_post + hc_pre + RMSNorm -> FP16`
    /// (`ar_mode = 4`, `D = 5120`), collapsing `3 -> 1` kernel launches in one pushbuffer!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_ds4_fused_ar4_hc_post_pre_rms_f16(
        &mut self,
        attn_seq: u32,
        attn_slot: usize,
        m: usize,
        is_bf16: bool,
        local_self_va: Option<u64>,
        res_va: u64,
        post_va: u64,
        comb_va: u64,
        pre_va: u64,
        out_va: u64,
        w_va: u64,
        y_va: u64,
    ) {
        debug_assert_eq!(self.tp, 4);
        debug_assert_eq!(HIDDEN_DIM, 5120);
        let (mut src_vas, sig_vas) = {
            let ga = self
                .gpu_ar
                .as_ref()
                .expect("push_ds4_fused_ar4_hc_post_pre_rms_f16 called with gpu_ar=None");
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

        let k_cl = if is_bf16 {
            self.kb.ds4_fused_ar4_bf16_hc_post_pre_rms_f16.clone()
        } else {
            self.kb.ds4_fused_ar4_f32_hc_post_pre_rms_f16.clone()
        };
        let mut p = Vec::with_capacity(100);
        for va in src_vas {
            pu64(&mut p, va);
        }
        pu64(&mut p, res_va);
        pu64(&mut p, post_va);
        pu64(&mut p, comb_va);
        pu64(&mut p, pre_va);
        pu64(&mut p, out_va);
        pu64(&mut p, w_va);
        pu64(&mut p, y_va);
        pu32(&mut p, HIDDEN_DIM as u32);
        pf32(&mut p, 1.0 / (HIDDEN_DIM as f32));
        pf32(&mut p, 1e-20);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, false);
    }

    /// Track 6/9: `DFlash-2` / `Plasm` single-read `B=8` native BF16 GEMM (`[8, K] x [N, K]^T -> [8, N]`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_gemm_b8_bf16(&mut self, w_va: u64, x_va: u64, y_va: u64, n: u32, k: u32, wb: bool) {
        let k_cl = self.kb.gemm_b8_bf16.clone();
        let mut p = Vec::with_capacity(32);
        pu64(&mut p, w_va);
        pu64(&mut p, x_va);
        pu64(&mut p, y_va);
        pu32(&mut p, n);
        pu32(&mut p, k);
        self.cmd.push(&k_cl, ((n + 7) / 8, 1, 1), p, wb);
    }

    /// Track 6/9: Batched `B=8` Zero-Host PCIe BAR1 P2P AllReduce (`tp = 2..=4`, 8× barrier amortization).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_allreduce_b8_bar1(
        &mut self,
        peer_vas: [u64; 4],
        out_va: u64,
        sem_va: u64,
        status_va: u64,
        epoch: u32,
        n_vec4_per_tok: u32,
        timeout_ns: u64,
        wb: bool,
    ) {
        let k_cl = match self.tp {
            2 => self.kb.allreduce_b8_bar1_tp2.clone(),
            3 => self.kb.allreduce_b8_bar1_tp3.clone(),
            _ => self.kb.allreduce_b8_bar1_tp4.clone(),
        };
        let mut p = Vec::with_capacity(72);
        for va in peer_vas {
            pu64(&mut p, va);
        }
        pu64(&mut p, out_va);
        pu64(&mut p, sem_va);
        pu64(&mut p, status_va);
        pu32(&mut p, epoch);
        pu32(&mut p, n_vec4_per_tok);
        pu64(&mut p, timeout_ns);
        self.cmd.push(&k_cl, (1, 1, 1), p, wb);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_hc_pre_rms_f16(&mut self, m: usize, hc_x: u64, pre_in: u64, w: u64, y: u64, d: u32, wb: bool) {
        let k_cl = if d == 5120 {
            self.kb.hc_pre_rms_f16_fast.clone()
        } else {
            self.kb.hc_pre_rms_f16.clone()
        };
        let mut p = Vec::with_capacity(44);
        pu64(&mut p, hc_x); pu64(&mut p, pre_in); pu64(&mut p, w); pu64(&mut p, y);
        pu32(&mut p, d); pf32(&mut p, 1.0 / (d as f32)); pf32(&mut p, 1e-20);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_splitk_reduce_rms_f16(&mut self, part_va: u64, w: u64, y: u64, m: usize, d: u32, sk: u32, alpha: f32, wb: bool) {
        let k_cl = if d <= 1536 && d % 2 == 0 {
            self.kb.splitk_reduce_rms_f16_fast.clone()
        } else {
            self.kb.splitk_reduce_rms_f16.clone()
        };
        let mut p = Vec::with_capacity(48);
        pu64(&mut p, part_va); pu64(&mut p, w); pu64(&mut p, y);
        pu32(&mut p, d); pu32(&mut p, (m as u32) * d * 4); pu32(&mut p, sk);
        pf32(&mut p, alpha); pf32(&mut p, 1.0 / (d as f32)); pf32(&mut p, 1e-20);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    /// PR #26 1-pass fused `splitk_reduce (sk>=1) + RMSNorm (D=512) + Warp-7 RoPE + Ring/Linear Scatter`!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_splitk_rms_kv_rope_ring(
        &mut self,
        part_va: u64,
        w_va: u64,
        dst_ring: u64,
        dst_lin: u64,
        cs_va: u64,
        pos_va: u64,
        m: usize,
        sk: u32,
        alpha: f32,
        start_pos: u32,
        ring_mask: u32,
        wb: bool,
    ) {
        let k_cl = self.kb.splitk_rms_kv_rope_ring.clone();
        let mut p = Vec::with_capacity(72);
        pu64(&mut p, part_va);
        pu64(&mut p, w_va);
        pu64(&mut p, dst_ring);
        pu64(&mut p, dst_lin);
        pu64(&mut p, cs_va);
        pu64(&mut p, pos_va);
        pu32(&mut p, (m as u32) * (HEAD_DIM as u32) * 4);
        pu32(&mut p, sk);
        pf32(&mut p, alpha);
        pf32(&mut p, 1e-20);
        pu32(&mut p, start_pos);
        pu32(&mut p, ring_mask);
        self.cmd.push(&k_cl, (m as u32, 1, 1), p, wb);
    }

    pub(super) fn push_rope(&mut self, m: usize, x: u64, cs: u64, pos_va: u64, h: u32, hd: u32, inv: u32, wb: bool) {
        let k_cl = self.kb.rope.clone();
        let mut p = Vec::with_capacity(40);
        pu64(&mut p, x); pu64(&mut p, cs); pu64(&mut p, pos_va);
        pu32(&mut p, h); pu32(&mut p, hd); pu32(&mut p, inv);
        self.cmd.push(&k_cl, (m as u32, ((h + 7) / 8) as u16, 1), p, wb);
    }

    pub(super) fn push_q_f32_to_f16_rope(&mut self, m: usize, src_f32: u64, dst_f16: u64, cs: u64, pos_va: u64, h: u32, hd: u32, wb: bool) {
        let k_cl = self.kb.rope_f32_to_f16.clone();
        let mut p = Vec::with_capacity(40);
        pu64(&mut p, src_f32); pu64(&mut p, dst_f16); pu64(&mut p, cs); pu64(&mut p, pos_va);
        pu32(&mut p, h); pu32(&mut p, hd / 2);
        self.cmd.push(&k_cl, (m as u32, h as u16, 1), p, wb);
    }

    pub(super) fn push_f32_to_f16(&mut self, src: u64, dst: u64, n: u32, wb: bool) {
        let k_cl = self.kb.f32_to_f16.clone();
        let mut p = Vec::with_capacity(20);
        pu64(&mut p, src); pu64(&mut p, dst); pu32(&mut p, n);
        self.cmd.push(&k_cl, (((n / 2) + 255) / 256, 1, 1), p, wb);
    }

    pub(super) fn push_f32_scaled_to_f16(&mut self, src: u64, dst: u64, n: u32, scale: f32, wb: bool) {
        let k_cl = self.kb.f32_scaled_to_f16.clone();
        let mut p = Vec::with_capacity(24);
        pu64(&mut p, src); pu64(&mut p, dst); pu32(&mut p, n); pf32(&mut p, scale);
        self.cmd.push(&k_cl, (((n / 2) + 255) / 256, 1, 1), p, wb);
    }

    pub(super) fn push_f32_to_bf16_pack(&mut self, src: u64, dst: u64, n_vec4: u32, wb: bool) {
        let k_cl = self.kb.f32_to_bf16_pack.clone();
        let mut p = Vec::with_capacity(20);
        pu64(&mut p, src); pu64(&mut p, dst); pu32(&mut p, n_vec4);
        self.cmd.push(&k_cl, ((n_vec4 + 255) / 256, 1, 1), p, wb);
    }

    pub(super) fn push_bf16_to_f32_unpack(&mut self, src: u64, dst: u64, n_vec4: u32, wb: bool) {
        let k_cl = self.kb.bf16_to_f32_unpack.clone();
        let mut p = Vec::with_capacity(20);
        pu64(&mut p, src); pu64(&mut p, dst); pu32(&mut p, n_vec4);
        self.cmd.push(&k_cl, ((n_vec4 + 255) / 256, 1, 1), p, wb);
    }

    pub(super) fn push_bf16_broadcast_hc4(&mut self, src: u64, dst: u64, d_vec4: u32, c_len: u16, wb: bool) {
        let k_cl = self.kb.bf16_broadcast_hc4.clone();
        let mut p = Vec::with_capacity(20);
        pu64(&mut p, src); pu64(&mut p, dst); pu32(&mut p, d_vec4);
        self.cmd.push(&k_cl, ((d_vec4 + 255) / 256, c_len, 1), p, wb);
    }

    /// Zero-sync small host -> VRAM copy (`bytes.len() <= max_bytes`) via disjoint coherent sysmem slot
    /// + GPU `copy_f32_vec4` queued in the CURRENT doorbell (falls back to `upload_vram_chunked` if larger).
    pub(super) fn push_ctrl_upload(&mut self, ctrl_off: usize, dst_va: u64, bytes: &[u8], max_bytes: usize, wb: bool) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let pad = (bytes.len() + 15) & !15;
        if pad <= max_bytes {
            self.write_sys_ctrl(ctrl_off, bytes);
            if pad > bytes.len() {
                let z = [0u8; 16];
                self.write_sys_ctrl(ctrl_off + bytes.len(), &z[..pad - bytes.len()]);
            }
            self.push_copy_f32_vec4(self.sys_ctrl_va(ctrl_off), dst_va, (pad / 16) as u32, wb);
            Ok(())
        } else {
            upload_vram_chunked(&mut self.dev, self.stg_id, dst_va, bytes)
        }
    }

    /// Push MLA sparse attention (supports BOTH FP16 Bank-1 and official `288 B/slot` `E2M1 + E4M3FN/16` Bank-1!):
    /// - `h_loc == 16 && m >= 64`: single-pass `HMMA.884` FlashMLA (`mla_prefill_hmma[_fp4]`, 0 merge overhead!)
    /// - `h_loc == 16 && m < 64 && topk_cols >= 64`: Split-KV `HMMA.884` FlashMLA (`mla_split_hmma[_fp4]` -> `mla_merge`)
    /// - Fallback (`h_loc != 16` e.g. TP=1, or tiny `topk_cols < 64`): scalar `mla_split[_fp4]` / `mla_dir[_fp4]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_mla_attn(
        &mut self,
        q_va: u64,
        win_kv_va: u64,
        o_va: u64,
        sink_va: u64,
        topk_va: u64,
        h_loc: u32,
        topk_cols: usize,
        m: usize,
        win_offset: u32,
        cmp_kv_va: u64,
        cmp_kv_s_va: Option<u64>,
        wb: bool,
    ) {
        let scale = (HEAD_DIM as f32).powf(-0.5);
        let m_u32 = m as u32;
        let is_fp4 = cmp_kv_s_va.is_some();
        let cap = if is_fp4 { 88 } else { 80 };
        if h_loc == 16 && m >= 64 {
            let k_hm = if is_fp4 { self.kb.mla_prefill_hmma_fp4.clone() } else { self.kb.mla_prefill_hmma.clone() };
            let mut p1 = Vec::with_capacity(cap);
            pu64(&mut p1, q_va); pu64(&mut p1, win_kv_va); pu64(&mut p1, o_va);
            pu64(&mut p1, sink_va); pu64(&mut p1, topk_va); pu64(&mut p1, 0);
            pu32(&mut p1, h_loc); pu32(&mut p1, topk_cols as u32); pf32(&mut p1, scale);
            pu32(&mut p1, m_u32); pu32(&mut p1, topk_cols as u32); pu32(&mut p1, win_offset); pu64(&mut p1, cmp_kv_va);
            if let Some(s_va) = cmp_kv_s_va { pu64(&mut p1, s_va); }
            self.cmd.push(&k_hm, (m_u32, 1, 1), p1, wb);
        } else if h_loc == 16 && topk_cols >= 64 {
            let max_ns_cap = if m == 1 { 32u32 } else { 24u32 };
            let max_ns_by_kv = ((topk_cols as u32) / 32).clamp(1, max_ns_cap);
            let target_ctas = 160u32; // 2 CTAs/SM * 80 SMs (`regs=96, smem=42 KiB`)!
            let ideal_ns = ((target_ctas + m_u32 - 1) / m_u32).min(512 / m_u32);
            let ns_raw = ideal_ns.min(max_ns_by_kv).max(1);
            let kv_per_split = (((topk_cols as u32 + ns_raw - 1) / ns_raw + 15) / 16) * 16;
            let eff_ns = ((topk_cols as u32 + kv_per_split - 1) / kv_per_split).max(1);
            if eff_ns > 1 {
                let k_spl = if is_fp4 { self.kb.mla_split_hmma_fp4.clone() } else { self.kb.mla_split_hmma.clone() };
                let mut p1 = Vec::with_capacity(cap);
                pu64(&mut p1, q_va); pu64(&mut p1, win_kv_va); pu64(&mut p1, self.sc.o_part);
                pu64(&mut p1, sink_va); pu64(&mut p1, topk_va); pu64(&mut p1, self.sc.ml_part);
                pu32(&mut p1, h_loc); pu32(&mut p1, topk_cols as u32); pf32(&mut p1, scale);
                pu32(&mut p1, m_u32); pu32(&mut p1, kv_per_split); pu32(&mut p1, win_offset); pu64(&mut p1, cmp_kv_va);
                if let Some(s_va) = cmp_kv_s_va { pu64(&mut p1, s_va); }
                self.cmd.push(&k_spl, (m_u32, 1, eff_ns as u16), p1, wb);

                let k_mrg = self.kb.mla_merge.clone();
                let mut p2 = Vec::with_capacity(44);
                pu64(&mut p2, self.sc.o_part); pu64(&mut p2, self.sc.ml_part); pu64(&mut p2, sink_va);
                pu64(&mut p2, o_va); pu32(&mut p2, m_u32); pu32(&mut p2, h_loc); pu32(&mut p2, eff_ns);
                self.cmd.push(&k_mrg, (m_u32, h_loc as u16, 1), p2, true);
            } else {
                let k_hm = if is_fp4 { self.kb.mla_prefill_hmma_fp4.clone() } else { self.kb.mla_prefill_hmma.clone() };
                let mut p1 = Vec::with_capacity(cap);
                pu64(&mut p1, q_va); pu64(&mut p1, win_kv_va); pu64(&mut p1, o_va);
                pu64(&mut p1, sink_va); pu64(&mut p1, topk_va); pu64(&mut p1, 0);
                pu32(&mut p1, h_loc); pu32(&mut p1, topk_cols as u32); pf32(&mut p1, scale);
                pu32(&mut p1, m_u32); pu32(&mut p1, topk_cols as u32); pu32(&mut p1, win_offset); pu64(&mut p1, cmp_kv_va);
                if let Some(s_va) = cmp_kv_s_va { pu64(&mut p1, s_va); }
                self.cmd.push(&k_hm, (m_u32, 1, 1), p1, wb);
            }
        } else if topk_cols >= 128 && m < 64 {
            let ns: u32 = if m == 1 { 16 } else if m <= 16 { 8 } else { 4 };
            let kv_per_split = (((topk_cols as u32 + ns - 1) / ns + 7) / 8) * 8;
            let k_spl = if is_fp4 { self.kb.mla_split_fp4.clone() } else { self.kb.mla_split.clone() };
            let mut p1 = Vec::with_capacity(cap);
            pu64(&mut p1, q_va); pu64(&mut p1, win_kv_va); pu64(&mut p1, self.sc.o_part);
            pu64(&mut p1, sink_va); pu64(&mut p1, topk_va); pu64(&mut p1, self.sc.ml_part);
            pu32(&mut p1, h_loc); pu32(&mut p1, topk_cols as u32); pf32(&mut p1, scale);
            pu32(&mut p1, m_u32); pu32(&mut p1, kv_per_split); pu32(&mut p1, win_offset); pu64(&mut p1, cmp_kv_va);
            if let Some(s_va) = cmp_kv_s_va { pu64(&mut p1, s_va); }
            self.cmd.push(&k_spl, (m_u32, (h_loc / 8) as u16, ns as u16), p1, wb);

            let k_mrg = self.kb.mla_merge.clone();
            let mut p2 = Vec::with_capacity(44);
            pu64(&mut p2, self.sc.o_part); pu64(&mut p2, self.sc.ml_part); pu64(&mut p2, sink_va);
            pu64(&mut p2, o_va); pu32(&mut p2, m_u32); pu32(&mut p2, h_loc); pu32(&mut p2, ns);
            self.cmd.push(&k_mrg, (m_u32, h_loc as u16, 1), p2, true);
        } else {
            let k_dir = if is_fp4 { self.kb.mla_dir_fp4.clone() } else { self.kb.mla_dir.clone() };
            let mut p1 = Vec::with_capacity(cap);
            pu64(&mut p1, q_va); pu64(&mut p1, win_kv_va); pu64(&mut p1, o_va);
            pu64(&mut p1, sink_va); pu64(&mut p1, topk_va); pu64(&mut p1, 0);
            pu32(&mut p1, h_loc); pu32(&mut p1, topk_cols as u32); pf32(&mut p1, scale);
            pu32(&mut p1, m_u32); pu32(&mut p1, topk_cols as u32); pu32(&mut p1, win_offset); pu64(&mut p1, cmp_kv_va);
            if let Some(s_va) = cmp_kv_s_va { pu64(&mut p1, s_va); }
            self.cmd.push(&k_dir, (m_u32, (h_loc / 8) as u16, 1), p1, wb);
        }
    }

    /// Push bit-exact Volta `sm_70` GPU Radix Top-512 row selector (`0` atomics, `0` bank conflicts, `20x=0`!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_topk512_f32_rows(
        &mut self,
        scores_va: u64,
        out_va: u64,
        m: usize,
        loc_len: usize,
        base_pos: usize,
        ratio: usize,
        slot_shift: u32,
        slot_add: u32,
        wb: bool,
    ) {
        self.push_topk512_f32_rows_strided(
            scores_va, out_va, m, loc_len, loc_len, base_pos, ratio, slot_shift, slot_add, wb,
        );
    }

    /// Push bit-exact Volta `sm_70` GPU Radix Top-512 with explicit `row_stride` (powers concurrent
    /// `S`-slice parallel Top-512 across all 80 Volta SMs at `64K–1M` decode!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_topk512_f32_rows_strided(
        &mut self,
        scores_va: u64,
        out_va: u64,
        m: usize,
        loc_len: usize,
        row_stride: usize,
        base_pos: usize,
        ratio: usize,
        slot_shift: u32,
        slot_add: u32,
        wb: bool,
    ) {
        let k = self.kb.topk512_f32_rows.clone();
        let mut p = Vec::with_capacity(40);
        pu64(&mut p, scores_va);
        pu64(&mut p, out_va);
        pu32(&mut p, loc_len as u32);
        pu32(&mut p, base_pos as u32);
        pu32(&mut p, if ratio == 2 { 1 } else { 0 });
        pu32(&mut p, slot_shift);
        pu32(&mut p, slot_add);
        pu32(&mut p, row_stride as u32);
        self.cmd.push(&k, (m as u32, 1, 1), p, wb);
    }

    /// Prepare `pos_ids` (supporting optional Speculative Tree `depth`!) and dynamic YaRN RoPE window.
    /// Above `262,144` (`280K` live sessions .. `10M`), uses ZERO-SYNC coherent `push_ctrl_upload`
    /// for decode (`win_len <= 48`), eliminating 6–9 blocking DMAs per decode step!
    pub(super) fn prepare_rope_positions_tree(&mut self, start_pos: usize, m: usize, tree: Option<&SpecTreeMeta>) -> Result<(), String> {
        let max_end = if let Some(tm) = tree {
            start_pos + tm.depth.iter().copied().max().unwrap_or(0) + 1
        } else {
            start_pos + m
        };
        if max_end <= self.sc.rope_cap {
            self.dyn_rope_active = false;
            self.dyn_rope_base = 0;
            let pos_vec: Vec<u32> = if let Some(tm) = tree {
                tm.depth.iter().map(|&d| (start_pos + d) as u32).collect()
            } else {
                (0..m).map(|i| (start_pos + i) as u32).collect()
            };
            self.push_ctrl_upload(CTRL_POS_OFF, self.sc.pos_ids, u32_bytes(&pos_vec), 16 * 1024, false)?;
        } else {
            let base = start_pos.saturating_sub(1);
            let win_len = max_end - base;
            self.dyn_rope_active = true;
            self.dyn_rope_base = base;
            let rel_pos: Vec<u32> = if let Some(tm) = tree {
                tm.depth.iter().map(|&d| ((start_pos + d) - base) as u32).collect()
            } else {
                (0..m).map(|i| ((start_pos + i) - base) as u32).collect()
            };
            let win_cs = precompute_yarn_rope_window(base, win_len, 64, 0, 10000.0, 1.0, 32.0, 1.0);
            let cmp_cs = precompute_yarn_rope_window(
                base,
                win_len,
                64,
                65536,
                160000.0,
                self.sc.yarn_factor,
                32.0,
                1.0,
            );
            if win_len <= 48 {
                self.push_ctrl_upload(CTRL_POS_OFF, self.sc.pos_ids, u32_bytes(&rel_pos), 16 * 1024, true)?;
                self.push_ctrl_upload(CTRL_ROPE_WIN_OFF, self.sc.rope_dyn_win, f32_bytes(&win_cs), 32 * 1024, false)?;
                self.push_ctrl_upload(CTRL_ROPE_CMP_OFF, self.sc.rope_dyn_cmp, f32_bytes(&cmp_cs), 32 * 1024, false)?;
            } else {
                upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.pos_ids, u32_bytes(&rel_pos))?;
                upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.rope_dyn_win, f32_bytes(&win_cs))?;
                upload_vram_chunked(&mut self.dev, self.stg_id, self.sc.rope_dyn_cmp, f32_bytes(&cmp_cs))?;
            }
        }
        Ok(())
    }

    pub(super) fn prepare_rope_positions(&mut self, start_pos: usize, m: usize) -> Result<(), String> {
        self.prepare_rope_positions_tree(start_pos, m, None)
    }

    /// PR #34 Pillar 1: Per-row RoPE preparation for heterogeneous continuous batches (`B = 1..=4`,
    /// mixing e.g. a `510K` Hermes slot with a `128`-token slot in the SAME shared MoE pass!).
    /// When any row exceeds `sc.rope_cap`, populates `rope_dyn_cmp[0..m]` with `row_positions[i]` AND
    /// `rope_dyn_cmp[m..2*m]` with `(row_positions[i] / 2) * 2` so ratio-2 compressors are 100% bit-exact!
    pub(super) fn prepare_rope_positions_cont_batch(&mut self, row_positions: &[usize]) -> Result<(), String> {
        let m = row_positions.len();
        debug_assert!(m >= 1 && m <= EXACT_MOE_MAX_M);
        let max_pos = row_positions.iter().copied().max().unwrap_or(0);
        if max_pos < self.sc.rope_cap {
            self.dyn_rope_active = false;
            self.dyn_rope_base = 0;
            let pos_vec: Vec<u32> = row_positions.iter().map(|&p| p as u32).collect();
            self.push_ctrl_upload(CTRL_POS_OFF, self.sc.pos_ids, u32_bytes(&pos_vec), 16 * 1024, false)?;
        } else {
            self.dyn_rope_active = true;
            self.dyn_rope_base = 0;
            let rel_pos: Vec<u32> = (0..m).map(|i| i as u32).collect();
            let mut win_cs = Vec::with_capacity(m * 64);
            let mut cmp_cs = Vec::with_capacity(2 * m * 64);
            for &p in row_positions {
                win_cs.extend_from_slice(&precompute_yarn_rope_window(p, 1, 64, 0, 10000.0, 1.0, 32.0, 1.0));
                cmp_cs.extend_from_slice(&precompute_yarn_rope_window(
                    p,
                    1,
                    64,
                    65536,
                    160000.0,
                    self.sc.yarn_factor,
                    32.0,
                    1.0,
                ));
            }
            for &p in row_positions {
                let even_p = (p / 2) * 2;
                cmp_cs.extend_from_slice(&precompute_yarn_rope_window(
                    even_p,
                    1,
                    64,
                    65536,
                    160000.0,
                    self.sc.yarn_factor,
                    32.0,
                    1.0,
                ));
            }
            self.push_ctrl_upload(CTRL_POS_OFF, self.sc.pos_ids, u32_bytes(&rel_pos), 16 * 1024, true)?;
            self.push_ctrl_upload(CTRL_ROPE_WIN_OFF, self.sc.rope_dyn_win, f32_bytes(&win_cs), 32 * 1024, false)?;
            self.push_ctrl_upload(CTRL_ROPE_CMP_OFF, self.sc.rope_dyn_cmp, f32_bytes(&cmp_cs), 32 * 1024, false)?;
        }
        Ok(())
    }
}
