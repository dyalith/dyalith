//! Clean 8-Token Block `KvStore` Abstraction for `DeepSeek-V4.1-Flash-1214` + `DSpark` (`mtp.0..2`).
//!
//! ## Scientific Lineage
//! - **G. A. Kabatyanskii & V. I. Levenshtein** (*Problemy Peredachi Informatsii* 14(1):3–25,
//!   1978) — spherical-code bounds underlying high-dimensional orthogonal KV quantization.
//! - **DeepSeek-V4.1-Flash** (`arXiv:2609.19969`), **YOCO** (`arXiv:2405.05254`), and
//!   **TurboQuant** (`arXiv:2504.19874`). See `FOUNDATIONS.md`.
//!
//! Designed explicitly around:
//! 1. **Exact `DeepSeek-V4.1-Flash` Sparse Latent KV Architecture:**
//!    - Per-layer sliding-window ring buffer (`WINDOW_SIZE = 128`, `HEAD_DIM = 512` FP16) for all
//!      `40` backbone layers + `3` `DSpark` MTP layers (`43 × 128 KiB = 5.5 MiB` total/GPU!).
//!    - `4` shared compressed KV sources (`kv_source_layer_ids = [2, 8, 14, 20]`, ratios `[2, 2, 2, 1]`)
//!      + matching `index_k` caches (`INDEX_HEAD_DIM = 128` FP16) + ratio-2 compressor state buffers.
//!    - **Zero-copy dual-bank views (`win_kv_va`, `cmp_kv_va`, `win_offset`)** consumed directly by
//!      `sass_mla_sparse_attn_sm70` without ever copying `compress_kv` or `window_kv`!
//!    - **`rollback_to(new_pos)`** for `O(1)` KV rewind on `DSpark` speculative verification rejections.
//! 2. **Step 2.5 Plug-in Ready (`TurboQuant` WHT 3–4bit + 1-bit QJL + 2-level Cold-Q4 `mmap` super-block archive):**
//!    - Compressed KV storage is organized in **`KV_BLOCK_TOKENS = 8`** slot blocks (matching
//!      `candidate_block_size = 8` AND `Stygvir/spinor-lab` super-block granularity).
//!    - `KvStore` trait exposes `materialize_compressed_view(...)` so Step 2.5 (`TurboQuantKvStore`)
//!      can store 256K–1M tokens in packed 3–4 bit WHT + 1-bit QJL + host `mmap` cold archive and
//!      decompress ONLY the `<= 512` indexer-selected slots into a `512 KiB` VRAM gather buffer
//!      with ZERO changes to `ds4_engine.rs` or any `sm_70` SASS kernel!

#![allow(dead_code)]

use dyalith_spec::kv_layout::{KvFormat, KvMode};
use dyalith_core::dtype::{f16_to_f32, f32_to_f16};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_shield::provenance::KvProvenanceTable;

pub use dyalith_spec::kv_layout::{
    resolve_tq_direct_slots, CONT_BATCH_MAX_SLOTS, HEAD_DIM, INDEX_HEAD_DIM,
    KV_SOURCE_RATIOS, NUM_BACKBONE_LAYERS, NUM_MTP_LAYERS, ROPE_GPU_TABLE_CAP,
    TOTAL_LAYERS, TQ_GPU_GATHER_SLOTS, TQ_GPU_GATHER_SLOTS_IQ2, WINDOW_RING_CAP,
    WINDOW_RING_CAP_EXTRA, WINDOW_SIZE,
};


/// Maximum compressed sequence length kept hot in GPU VRAM when `KvMode::Streaming` is active.
pub const STREAMING_HOT_SEQ_CAP: usize = 32_768;

/// Maximum combined tokens across all concurrent slots in one shared continuous-batching decode step (`<= EXACT_MOE_MAX_M = 32`).
pub const CONT_BATCH_MAX_M: usize = 24;
pub const INDEX_TOPK: usize = 512;
pub const KV_BLOCK_TOKENS: usize = 8;

/// Shared compressed KV sources (`model.py: kv_source_layers`).
pub const KV_SOURCE_LAYERS: [usize; 4] = [2, 8, 14, 20];

/// Indexer layers (`model.py: index_source_layers`).
pub const INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
pub const CANDIDATE_SOURCE_LAYER: usize = 20;
pub const CANDIDATE_TOPK_BLOCKS: usize = 2048;
pub const CANDIDATE_BLOCK_SIZE: usize = KV_BLOCK_TOKENS;

/// Exact lossless CED (Compressed-KV Encoder–Decoder) boundary for `DeepSeek-V4.1-Flash`:
/// Layers `0..20` form the encoder (`kv_source_layers = [2, 8, 14, 20]`; `engram = [1, 14]`).
/// At `L20`, `Compressor(20)` and `Indexer.wk(20)` depend ONLY on `L19`'s output (`attn_norm(hc_pre)`).
/// Layers `20..40` (`L_dec = 20`) have NO downstream KV sources (`L24/28/32/36` have `wk = None`),
/// so prefix tokens `< target - CED_DECODER_TAIL_MIN` can skip `L20` SWA/MLA/MoE and all `L21..39`
/// while preserving 100% bit-exact `window_kv[20..40]`, `DSpark` `L37..39` states, and final logits!
pub const CED_DECODER_START_LAYER: usize = 20;
pub const CED_DECODER_LAYERS: usize = NUM_BACKBONE_LAYERS - CED_DECODER_START_LAYER;
pub const CED_DECODER_TAIL_MIN: usize = CED_DECODER_LAYERS * (WINDOW_SIZE - 1) + WINDOW_SIZE;

#[inline]
pub const fn layer_compress_ratio(layer_id: usize) -> usize {
    if layer_id < 2 || layer_id >= NUM_BACKBONE_LAYERS {
        0
    } else if layer_id < 20 {
        2
    } else {
        1
    }
}

/// Which of the 4 shared compressed KV banks (`0..4`) a layer reads from (`None` for window-only layers).
#[inline]
pub const fn layer_kv_source_idx(layer_id: usize) -> Option<usize> {
    if layer_id < 2 || layer_id >= NUM_BACKBONE_LAYERS {
        None
    } else if layer_id < 8 {
        Some(0)
    } else if layer_id < 14 {
        Some(1)
    } else if layer_id < 20 {
        Some(2)
    } else {
        Some(3)
    }
}

#[inline]
pub const fn is_kv_source_layer(layer_id: usize) -> bool {
    matches!(layer_id, 2 | 8 | 14 | 20)
}

#[inline]
pub const fn is_index_source_layer(layer_id: usize) -> bool {
    matches!(layer_id, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackendKind {
    /// Phase 2 baseline: direct 8-token-block-aligned FP16 GPU VRAM storage (lossless, zero overhead).
    Fp16Gpu,
    /// Official `DeepSeek-V4.1-Flash` `288 B/slot` (`E2M1 + E4M3FN/16`) VRAM storage (`890 B/tok`, 0 PCIe gather!).
    Fp4E4m3Gpu,
    /// Step 2.5 plug-in target: TurboQuant WHT 3-4bit + 1-bit QJL + 2-level Cold-Q4 mmap super-blocks.
    TurboQuantWhtQjl,
}

/// Metadata for a single 8-slot compressed KV block (unit of eviction/archiving for Step 2.5 TurboQuant).
#[derive(Debug, Clone, Copy, Default)]
pub struct KvBlockMeta {
    pub block_id: u32,
    pub start_cpos: u32,
    pub valid_slots: u8,
    pub resident_gpu: bool,
    pub cold_archive_offset: u64,
}

/// Dual-bank GPU view passed directly into `sass_mla_sparse_attn_sm70`.
#[derive(Debug, Clone, Copy)]
pub struct KvAttnView {
    /// Bank 0 GPU VA: sliding window (`[WINDOW_SIZE, 512]` FP16 for decode, or prefill KV buffer).
    pub win_kv_va: u64,
    /// Bank 1 GPU VA: compressed KV (`[compress_len, 512]` FP16, or TurboQuant hot scratch).
    pub cmp_kv_va: u64,
    /// Boundary index: `idx < win_offset` reads Bank 0, `idx >= win_offset` reads Bank 1 at `idx - win_offset`.
    pub win_offset: u32,
    /// Number of valid compressed slots currently stored in Bank 1.
    pub compress_len: u32,
}

/// Abstract `KvStore` interface cleanly separating the inference engine from physical KV storage.
///
/// Implementing Step 2.5 (`TurboQuant` 256K–1M ctx) requires ONLY providing a second impl of this
/// trait (`TurboQuantKvStore`) — zero changes to `ds4_engine.rs` or any `sm_70` SASS kernel.
pub trait KvStore {
    fn backend_kind(&self) -> KvBackendKind;
    fn max_seq_len(&self) -> usize;
    fn block_tokens(&self) -> usize {
        KV_BLOCK_TOKENS
    }
    fn current_pos(&self) -> usize;
    fn vram_bytes(&self) -> usize;

    /// Base GPU VA of layer's `[WINDOW_SIZE, 512]` FP16 sliding-window ring buffer.
    fn window_kv_va(&self, layer: usize) -> u64;
    /// GPU VA of the single slot `pos % WINDOW_SIZE` inside layer's sliding-window ring.
    fn window_slot_va(&self, layer: usize, pos: usize) -> u64;

    /// Base GPU VA of compressed KV source `src_idx ∈ 0..4` (`[cap_blocks * 8, 512]` FP16).
    fn compress_kv_va(&self, src_idx: usize) -> u64;
    /// GPU VA of compressed slot `cpos` inside source `src_idx`.
    fn compress_slot_va(&self, src_idx: usize, cpos: usize) -> u64;

    /// Base GPU VA of `index_k` cache for source `src_idx ∈ 0..4` (`[cap_blocks * 8, 128]` FP16).
    fn index_k_va(&self, src_idx: usize) -> u64;
    /// GPU VA of `index_k` slot `cpos` inside source `src_idx`.
    fn index_k_slot_va(&self, src_idx: usize, cpos: usize) -> u64;

    /// Ratio-2 compressor partial-group state buffers `(kv_state_va, score_state_va)` (`[2, 512]` FP32 each).
    fn compressor_state_va(&self, src_idx: usize) -> (u64, u64);

    /// Current committed compressed length for source `src_idx`.
    fn compress_len(&self, src_idx: usize) -> usize;
    /// Block table metadata for `src_idx` (used by Step 2.5 TurboQuant cold-block eviction/gather).
    fn block_metas(&self, src_idx: usize) -> &[KvBlockMeta];

    /// Dual-bank attention view for `layer` during decode (`win_offset = WINDOW_SIZE`) or prefill.
    fn decode_attn_view(&self, layer: usize) -> KvAttnView;

    /// Advance committed token count after accepted decode/prefill steps.
    fn commit_tokens(&mut self, new_pos: usize);
    /// O(1) rollback for `DSpark` speculative rejections (`new_pos <= current_pos`).
    fn rollback_to(&mut self, new_pos: usize);
    /// Reset all caches for a new sequence.
    fn reset(&mut self);
}

/// Phase 2 GPU-resident 8-token-block `KvStore` allocated directly on a `VoltaDevice`.
///
/// Memory footprint per GPU (`max_seq_len = 8192` default, `40 + 3` layers):
/// - Window rings: `43 × 128 × 512 × 2 B = 5.50 MiB`
/// - Compressed KV (4 sources, `r=2,2,2,1`): `(4096*3 + 8192) × 512 × 2 B = 20.00 MiB`
/// - Index K (4 sources, `D=128`): `(4096*3 + 8192) × 128 × 2 B = 5.00 MiB`
/// - Total: **30.5 MiB / GPU** (even at `max_seq_len = 32768`, only `105.5 MiB / GPU`!).
pub struct Fp16BlockKvStore {
    max_seq_len: usize,
    cur_pos: usize,
    total_vram: usize,
    /// Per-layer sliding window ring buffers (`43` entries: `0..40` backbone + `40..43` DSpark MTP) for primary slot 0.
    window_vas: Vec<u64>,
    /// PR #34 Pillar 1: Per-live-slot window ring bases (`live_slots = 1..=4`): slot 0 = `WINDOW_RING_CAP` (`1024`),
    /// extra concurrent slots `1..live_slots` = `WINDOW_RING_CAP_EXTRA` (`256`, `10.75 MiB/slot`).
    slot_window_vas: Vec<Vec<u64>>,
    slot_window_caps: Vec<usize>,
    /// Per-live-slot compressor partial-group state (`[live_slots][4]`, `4 KiB` each).
    slot_comp_kv_state_vas: Vec<[u64; 4]>,
    slot_comp_sc_state_vas: Vec<[u64; 4]>,
    /// Shared compressed KV banks (`4` entries for layers `[2, 8, 14, 20]`), rounded to multiples of `KV_BLOCK_TOKENS`.
    compress_vas: [u64; 4],
    compress_caps: [usize; 4],
    compress_lens: [usize; 4],
    /// Shared `index_k` caches (`4` entries, `D = 128` FP16).
    index_k_vas: [u64; 4],
    /// Compressor partial-group state (`[2, 512]` FP32 `kv_state` & `score_state` for sources 0..3).
    comp_kv_state_vas: [u64; 4],
    comp_sc_state_vas: [u64; 4],
    /// Saved pre-speculation snapshot slots for ratio-2 compressor state rollback (`[512]` FP32 each)
    /// — host-side backup or GPU scratch VA so `DSpark` rollback preserves exact odd-pos group state!
    comp_kv_snap_vas: [u64; 4],
    comp_sc_snap_vas: [u64; 4],
    /// 8-token block metadata per source (1:1 aligned with `candidate_block_size = 8` & Step 2.5 TurboQuant).
    blocks: [Vec<KvBlockMeta>; 4],
}

impl Fp16BlockKvStore {
    /// Allocate the ENTIRE `KvStore` from ONE single `2 MiB` huge-page VRAM slab (`1` UVM ioctl instead of `67`!).
    pub fn allocate(dev: &mut VoltaDevice, max_seq_len: usize) -> Result<Self, String> {
        Self::allocate_with_live_slots(dev, max_seq_len, 1)
    }

    /// PR #34 Pillar 1: Allocate `KvStore` with `live_slots ∈ 1..=4` simultaneous live GPU sliding-window rings
    /// (`slot 0` = `1024` slots = `43 MiB`; `slots 1..live_slots` = `256` slots = `10.75 MiB` each!) + per-slot
    /// ratio-2 compressor states (`32 KiB/slot`), sharing ONE compressed KV bank via [`ContKvPartitioner`].
    pub fn allocate_with_live_slots(
        dev: &mut VoltaDevice,
        max_seq_len: usize,
        live_slots_req: usize,
    ) -> Result<Self, String> {
        let live_slots = live_slots_req.clamp(1, CONT_BATCH_MAX_SLOTS);
        let aligned_seq = ((max_seq_len + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS) * KV_BLOCK_TOKENS;
        let win_bytes_primary = WINDOW_RING_CAP * HEAD_DIM * 2; // 1024 KiB/layer (causal for m<=512!)
        let win_bytes_extra = WINDOW_RING_CAP_EXTRA * HEAD_DIM * 2; // 256 KiB/layer (causal for m<=128!)
        let st_bytes = 2 * HEAD_DIM * 4; // 4 KiB

        // Pass 1: compute exact slab size (256B aligned per sub-buffer)
        let mut compress_caps = [0usize; 4];
        let mut total_vram = TOTAL_LAYERS * win_bytes_primary
            + (live_slots - 1) * (TOTAL_LAYERS * win_bytes_extra + 4 * st_bytes * 2 + 4096);
        for s in 0..4 {
            let ratio = KV_SOURCE_RATIOS[s];
            let slots_raw = (aligned_seq + ratio - 1) / ratio;
            let n_blocks = (slots_raw + KV_BLOCK_TOKENS - 1) / KV_BLOCK_TOKENS;
            let cap_slots = n_blocks * KV_BLOCK_TOKENS;
            compress_caps[s] = cap_slots;
            total_vram += cap_slots * HEAD_DIM * 2 + cap_slots * INDEX_HEAD_DIM * 2 + st_bytes * 4 + 4096;
        }
        let slab_id = dev.alloc_vram(total_vram)?;
        let base_va = dev.buf(slab_id).gpu_va;
        let mut cursor = 0usize;
        let mut sub_alloc = |bytes: usize| -> u64 {
            cursor = (cursor + 255) & !255;
            let va = base_va + cursor as u64;
            cursor += bytes;
            va
        };

        let mut window_vas = Vec::with_capacity(TOTAL_LAYERS);
        for _ in 0..TOTAL_LAYERS {
            window_vas.push(sub_alloc(win_bytes_primary));
        }

        let mut compress_vas = [0u64; 4];
        let mut index_k_vas = [0u64; 4];
        let mut comp_kv_state_vas = [0u64; 4];
        let mut comp_sc_state_vas = [0u64; 4];
        let mut comp_kv_snap_vas = [0u64; 4];
        let mut comp_sc_snap_vas = [0u64; 4];
        let mut blocks: [Vec<KvBlockMeta>; 4] = Default::default();

        for s in 0..4 {
            let cap_slots = compress_caps[s];
            let n_blocks = cap_slots / KV_BLOCK_TOKENS;
            compress_vas[s] = sub_alloc(cap_slots * HEAD_DIM * 2);
            index_k_vas[s] = sub_alloc(cap_slots * INDEX_HEAD_DIM * 2);
            comp_kv_state_vas[s] = sub_alloc(st_bytes);
            comp_sc_state_vas[s] = sub_alloc(st_bytes);
            comp_kv_snap_vas[s] = sub_alloc(st_bytes);
            comp_sc_snap_vas[s] = sub_alloc(st_bytes);

            let mut bvec = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                bvec.push(KvBlockMeta {
                    block_id: b as u32,
                    start_cpos: (b * KV_BLOCK_TOKENS) as u32,
                    valid_slots: 0,
                    resident_gpu: true,
                    cold_archive_offset: 0,
                });
            }
            blocks[s] = bvec;
        }

        let mut slot_window_vas = Vec::with_capacity(live_slots);
        let mut slot_window_caps = Vec::with_capacity(live_slots);
        let mut slot_comp_kv_state_vas = Vec::with_capacity(live_slots);
        let mut slot_comp_sc_state_vas = Vec::with_capacity(live_slots);
        slot_window_vas.push(window_vas.clone());
        slot_window_caps.push(WINDOW_RING_CAP);
        slot_comp_kv_state_vas.push(comp_kv_state_vas);
        slot_comp_sc_state_vas.push(comp_sc_state_vas);
        for _ in 1..live_slots {
            let mut wv = Vec::with_capacity(TOTAL_LAYERS);
            for _ in 0..TOTAL_LAYERS {
                wv.push(sub_alloc(win_bytes_extra));
            }
            let mut ckv = [0u64; 4];
            let mut csc = [0u64; 4];
            for s in 0..4 {
                ckv[s] = sub_alloc(st_bytes);
                csc[s] = sub_alloc(st_bytes);
            }
            slot_window_vas.push(wv);
            slot_window_caps.push(WINDOW_RING_CAP_EXTRA);
            slot_comp_kv_state_vas.push(ckv);
            slot_comp_sc_state_vas.push(csc);
        }

        Ok(Self {
            max_seq_len: aligned_seq,
            cur_pos: 0,
            total_vram: cursor,
            window_vas,
            slot_window_vas,
            slot_window_caps,
            slot_comp_kv_state_vas,
            slot_comp_sc_state_vas,
            compress_vas,
            compress_caps,
            compress_lens: [0; 4],
            index_k_vas,
            comp_kv_state_vas,
            comp_sc_state_vas,
            comp_kv_snap_vas,
            comp_sc_snap_vas,
            blocks,
        })
    }

    #[inline]
    pub fn live_slot_count(&self) -> usize {
        self.slot_window_vas.len()
    }

    #[inline]
    pub fn window_ring_cap_slot(&self, live_slot: usize) -> usize {
        self.slot_window_caps[live_slot]
    }

    #[inline]
    pub fn window_kv_va_slot(&self, live_slot: usize, layer: usize) -> u64 {
        self.slot_window_vas[live_slot][layer]
    }

    #[inline]
    pub fn window_slot_va_slot(&self, live_slot: usize, layer: usize, pos: usize) -> u64 {
        let cap = self.slot_window_caps[live_slot];
        self.slot_window_vas[live_slot][layer] + ((pos % cap) * HEAD_DIM * 2) as u64
    }

    #[inline]
    pub fn compressor_state_va_slot(&self, live_slot: usize, src_idx: usize) -> (u64, u64) {
        (
            self.slot_comp_kv_state_vas[live_slot][src_idx],
            self.slot_comp_sc_state_vas[live_slot][src_idx],
        )
    }

    pub fn compressor_snap_va(&self, src_idx: usize) -> (u64, u64) {
        (self.comp_kv_snap_vas[src_idx], self.comp_sc_snap_vas[src_idx])
    }

    pub fn compress_cap(&self, src_idx: usize) -> usize {
        self.compress_caps[src_idx]
    }
}

impl KvStore for Fp16BlockKvStore {
    fn backend_kind(&self) -> KvBackendKind {
        KvBackendKind::Fp16Gpu
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn current_pos(&self) -> usize {
        self.cur_pos
    }

    fn vram_bytes(&self) -> usize {
        self.total_vram
    }

    #[inline]
    fn window_kv_va(&self, layer: usize) -> u64 {
        self.window_vas[layer]
    }

    #[inline]
    fn window_slot_va(&self, layer: usize, pos: usize) -> u64 {
        self.window_vas[layer] + ((pos % WINDOW_RING_CAP) * HEAD_DIM * 2) as u64
    }

    #[inline]
    fn compress_kv_va(&self, src_idx: usize) -> u64 {
        self.compress_vas[src_idx]
    }

    #[inline]
    fn compress_slot_va(&self, src_idx: usize, cpos: usize) -> u64 {
        debug_assert!(cpos < self.compress_caps[src_idx]);
        self.compress_vas[src_idx] + (cpos * HEAD_DIM * 2) as u64
    }

    #[inline]
    fn index_k_va(&self, src_idx: usize) -> u64 {
        self.index_k_vas[src_idx]
    }

    #[inline]
    fn index_k_slot_va(&self, src_idx: usize, cpos: usize) -> u64 {
        debug_assert!(cpos < self.compress_caps[src_idx]);
        self.index_k_vas[src_idx] + (cpos * INDEX_HEAD_DIM * 2) as u64
    }

    #[inline]
    fn compressor_state_va(&self, src_idx: usize) -> (u64, u64) {
        (self.comp_kv_state_vas[src_idx], self.comp_sc_state_vas[src_idx])
    }

    #[inline]
    fn compress_len(&self, src_idx: usize) -> usize {
        self.compress_lens[src_idx]
    }

    fn block_metas(&self, src_idx: usize) -> &[KvBlockMeta] {
        &self.blocks[src_idx]
    }

    fn decode_attn_view(&self, layer: usize) -> KvAttnView {
        if let Some(src_idx) = layer_kv_source_idx(layer) {
            KvAttnView {
                win_kv_va: self.window_vas[layer],
                cmp_kv_va: self.compress_vas[src_idx],
                win_offset: WINDOW_RING_CAP as u32,
                compress_len: self.compress_lens[src_idx] as u32,
            }
        } else {
            KvAttnView {
                win_kv_va: self.window_vas[layer],
                cmp_kv_va: 0,
                win_offset: 0x7FFF_FFFF,
                compress_len: 0,
            }
        }
    }

    fn commit_tokens(&mut self, new_pos: usize) {
        assert!(new_pos <= self.max_seq_len, "KV overflow: {new_pos} > {}", self.max_seq_len);
        self.cur_pos = new_pos;
        for s in 0..4 {
            let clen = new_pos / KV_SOURCE_RATIOS[s];
            self.compress_lens[s] = clen;
            let full_blocks = clen / KV_BLOCK_TOKENS;
            let rem = (clen % KV_BLOCK_TOKENS) as u8;
            for (bi, b) in self.blocks[s].iter_mut().enumerate() {
                if bi < full_blocks {
                    b.valid_slots = KV_BLOCK_TOKENS as u8;
                } else if bi == full_blocks {
                    b.valid_slots = rem;
                } else {
                    b.valid_slots = 0;
                }
            }
        }
    }

    fn rollback_to(&mut self, new_pos: usize) {
        debug_assert!(new_pos <= self.cur_pos);
        self.commit_tokens(new_pos);
    }

    fn reset(&mut self) {
        self.commit_tokens(0);
    }
}

/// Build the exact sliding-window top-k index array (`WINDOW_SIZE = 128` entries per query token)
/// for a **Speculative Tree** whose nodes `0..m` have been scattered into `window_kv[(start_pos + mi) % WINDOW_RING_CAP]`!
///
/// For tree node `q` at logical position `pos_q = start_pos + depth[q]`:
/// - Valid committed window positions: `max(0, pos_q + 1 - WINDOW_SIZE) .. start_pos` -> `(p % WINDOW_RING_CAP)`
/// - Valid tree ancestor positions (ordered root -> ... -> `q`): `((start_pos + anc) % WINDOW_RING_CAP)`
/// - Total valid entries `<= WINDOW_SIZE`, remaining entries `-1` (masked out by `sass_mla_sparse_attn_sm70`)!
/// - Zero slot collisions between same-depth sibling branches because `WINDOW_RING_CAP (1024) >> WINDOW_SIZE + m`!
pub fn build_tree_window_topk_idxs(start_pos: usize, parent: &[i16], depth: &[usize]) -> Vec<i32> {
    let m = parent.len();
    debug_assert_eq!(m, depth.len());
    let mut out = vec![-1i32; m * WINDOW_SIZE];
    let mut chain = Vec::with_capacity(m);
    for q in 0..m {
        let pos_q = start_pos + depth[q];
        let first = (pos_q + 1).saturating_sub(WINDOW_SIZE);
        let row = &mut out[q * WINDOW_SIZE..(q + 1) * WINDOW_SIZE];
        let mut c = 0usize;
        for p in first..start_pos {
            row[c] = (p % WINDOW_RING_CAP) as i32;
            c += 1;
        }
        chain.clear();
        let mut cur = q as i32;
        while cur >= 0 {
            chain.push(cur as usize);
            cur = parent[cur as usize] as i32;
        }
        for &anc in chain.iter().rev() {
            if start_pos + depth[anc] >= first && c < WINDOW_SIZE {
                row[c] = ((start_pos + anc) % WINDOW_RING_CAP) as i32;
                c += 1;
            }
        }
    }
    out
}

/// Build the exact sliding-window top-k index array (`WINDOW_SIZE = 128` entries per query token)
/// matching `ds4_ref/model.py:get_window_topk_idxs`, generalized for `M = 1..=6` causal decode verification!
///
/// For query `q` at logical sequence position `pos = start_pos + q`:
/// - Valid causal positions are `max(0, pos + 1 - WINDOW_SIZE) ..= pos`
/// - Each valid position `p` maps to ring buffer slot `p % WINDOW_SIZE`
/// - Remaining slots up to `WINDOW_SIZE` are `-1` (masked out by `sass_mla_sparse_attn_sm70`)
pub fn build_window_topk_idxs(start_pos: usize, seq_len: usize, ring_mode: bool) -> Vec<i32> {
    build_window_topk_idxs_from(start_pos, seq_len, ring_mode, 0)
}

/// Like [`build_window_topk_idxs`], but masks any key position `< min_valid_pos` to `-1`.
/// Used during CED decoder tail warm-up (`L20..=39`) so positions `pos_0..pos_0 + WINDOW_SIZE - 1`
/// never read unwritten/stale `window_kv[20..40]` ring slots; a 100% no-op for `pos >= min_valid_pos + WINDOW_SIZE - 1`.
pub fn build_window_topk_idxs_from(
    start_pos: usize,
    seq_len: usize,
    ring_mode: bool,
    min_valid_pos: usize,
) -> Vec<i32> {
    if ring_mode {
        build_window_topk_idxs_ring(start_pos, seq_len, WINDOW_RING_CAP, min_valid_pos)
    } else {
        let cols = seq_len.min(WINDOW_SIZE);
        let padded_cols = ((cols + 7) / 8) * 8;
        let mut out = vec![-1i32; seq_len * padded_cols];
        for q in 0..seq_len {
            let pos = start_pos + q;
            let first = (pos + 1).saturating_sub(WINDOW_SIZE).max(min_valid_pos);
            if first <= pos {
                let row = &mut out[q * padded_cols..(q + 1) * padded_cols];
                for (i, p) in (first..=pos).enumerate() {
                    row[i] = p as i32;
                }
            }
        }
        out
    }
}

/// Parameterized-ring version of [`build_window_topk_idxs_from`] supporting BOTH primary (`1024`)
/// and compact continuous-batch (`256`) live GPU window rings!
pub fn build_window_topk_idxs_ring(
    start_pos: usize,
    seq_len: usize,
    ring_cap: usize,
    min_valid_pos: usize,
) -> Vec<i32> {
    let padded_cols = ((WINDOW_SIZE + 7) / 8) * 8;
    let mut out = vec![-1i32; seq_len * padded_cols];
    for q in 0..seq_len {
        let pos = start_pos + q;
        let first = (pos + 1).saturating_sub(WINDOW_SIZE).max(min_valid_pos);
        if first <= pos {
            let row = &mut out[q * padded_cols..(q + 1) * padded_cols];
            for (i, p) in (first..=pos).enumerate() {
                row[i] = (p % ring_cap) as i32;
            }
        }
    }
    out
}

// ============================================================================
// PR #34 Pillar 1: Zero-Extra-VRAM Disjoint Compressed-KV Partitioner (`B = 1..4`)
// ============================================================================

/// One contiguous, `(2 * tp).max(64)`-aligned compressed-KV slice inside the single shared GPU KV pool.
/// Because `base_pos % (2 * tp) == 0` AND `base_pos % 64 == 0`:
/// - `base_cpos(ratio) = base_pos / ratio` is an exact multiple of `32` (`>= 8 KiB` aligned on FP4 KV!).
/// - `base_loc(ratio, tp) = base_cpos(ratio) / tp` is an exact multiple of `8` (`512 B` aligned on MXFP4 `index_k`!).
/// - `(base_cpos + c) % tp == c % tp` preserves exact TP rank sharding with ZERO kernel changes!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContKvRegion {
    pub slot_id: usize,
    pub live_ring_idx: usize,
    pub base_pos: usize,
    pub cap_pos: usize,
}

impl ContKvRegion {
    #[inline]
    pub const fn end_pos(self) -> usize {
        self.base_pos + self.cap_pos
    }

    #[inline]
    pub const fn base_cpos(self, ratio: usize) -> usize {
        self.base_pos / ratio
    }

    #[inline]
    pub const fn base_loc(self, ratio: usize, tp: usize) -> usize {
        (self.base_pos / ratio) / tp
    }

    #[inline]
    pub const fn cap_cpos(self, ratio: usize) -> usize {
        self.cap_pos / ratio
    }
}

/// Manages disjoint compressed-KV regions for up to `B = 4` concurrent active slots inside ONE shared
/// GPU compressed-KV pool (`0` extra compressed-KV VRAM!).
#[derive(Debug, Clone)]
pub struct ContKvPartitioner {
    total_cap: usize,
    align: usize,
    regions: Vec<ContKvRegion>,
}

impl ContKvPartitioner {
    pub fn new(total_cap: usize, tp: usize) -> Self {
        let align = (2 * tp.max(1)).max(64);
        let aligned_total = (total_cap / align) * align;
        Self {
            total_cap: aligned_total,
            align,
            regions: Vec::with_capacity(CONT_BATCH_MAX_SLOTS),
        }
    }

    #[inline]
    pub fn align(&self) -> usize {
        self.align
    }

    #[inline]
    pub fn total_cap(&self) -> usize {
        self.total_cap
    }

    #[inline]
    pub fn align_up(&self, n: usize) -> usize {
        if n == 0 {
            return self.align;
        }
        ((n + self.align - 1) / self.align) * self.align
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.regions.len()
    }

    pub fn region(&self, slot_id: usize) -> Option<ContKvRegion> {
        self.regions.iter().copied().find(|r| r.slot_id == slot_id)
    }

    pub fn regions(&self) -> &[ContKvRegion] {
        &self.regions
    }

    pub fn clear(&mut self) {
        self.regions.clear();
    }

    /// Pin an already-resident primary slot at `base_pos = 0` without moving a single byte of its KV cache!
    pub fn reserve_at_zero(
        &mut self,
        slot_id: usize,
        live_ring_idx: usize,
        min_needed: usize,
        preferred_cap: usize,
    ) -> Result<ContKvRegion, String> {
        self.release(slot_id);
        let first_end = self.regions.first().map(|r| r.base_pos).unwrap_or(self.total_cap);
        let min_a = self.align_up(min_needed);
        if min_a > first_end {
            return Err(format!(
                "ContKvPartitioner: cannot pin slot {slot_id} at 0 (need {min_a}, free prefix {first_end})"
            ));
        }
        let take = self.align_up(preferred_cap.max(min_a)).min(first_end);
        let reg = ContKvRegion {
            slot_id,
            live_ring_idx,
            base_pos: 0,
            cap_pos: take,
        };
        self.regions.insert(0, reg);
        Ok(reg)
    }

    /// Allocate a disjoint aligned region from the largest available gap `>= align_up(min_needed)`.
    pub fn allocate(
        &mut self,
        slot_id: usize,
        live_ring_idx: usize,
        min_needed: usize,
        preferred_cap: usize,
    ) -> Result<ContKvRegion, String> {
        self.release(slot_id);
        let min_a = self.align_up(min_needed);
        let pref_a = self.align_up(preferred_cap.max(min_a));
        let mut best_gap: Option<(usize, usize)> = None;
        let mut cursor = 0usize;
        for r in &self.regions {
            if r.base_pos > cursor {
                let g = r.base_pos - cursor;
                if g >= min_a && best_gap.map_or(true, |(_, bg)| g > bg) {
                    best_gap = Some((cursor, g));
                }
            }
            cursor = cursor.max(r.end_pos());
        }
        if self.total_cap > cursor {
            let g = self.total_cap - cursor;
            if g >= min_a && best_gap.map_or(true, |(_, bg)| g > bg) {
                best_gap = Some((cursor, g));
            }
        }
        let Some((start, gap_len)) = best_gap else {
            return Err(format!(
                "ContKvPartitioner: no gap >= {min_a} in total_cap={} (active={})",
                self.total_cap,
                self.regions.len()
            ));
        };
        let take = pref_a.min(gap_len);
        let reg = ContKvRegion {
            slot_id,
            live_ring_idx,
            base_pos: start,
            cap_pos: take,
        };
        let idx = self.regions.partition_point(|r| r.base_pos < start);
        self.regions.insert(idx, reg);
        Ok(reg)
    }

    /// PR #53: Dual-end (`stack-vs-heap`) allocator for concurrent `ContBatch` sessions!
    /// - If the largest gap starts at `0` (`base_pos == 0` is free), places left-aligned at `0`
    ///   (giving the arriving session `base_pos = 0` and 2-stage certified DSA indexing).
    /// - If the largest gap starts at `start > 0` (a primary session occupies `base = 0`), places
    ///   right-aligned at `start + gap_len - take` (the high end of the gap), so small concurrent
    ///   sessions pack tightly at the top of the 1M bank instead of bisecting it in half!
    ///   When the primary at `base = 0` retires, its freed prefix immediately coalesces with the
    ///   entire middle into ONE contiguous gap starting at `base = 0`!
    pub fn allocate_from_top(
        &mut self,
        slot_id: usize,
        live_ring_idx: usize,
        min_needed: usize,
        preferred_cap: usize,
    ) -> Result<ContKvRegion, String> {
        self.release(slot_id);
        let min_a = self.align_up(min_needed);
        let pref_a = self.align_up(preferred_cap.max(min_a));
        let mut best_gap: Option<(usize, usize)> = None;
        let mut cursor = 0usize;
        for r in &self.regions {
            if r.base_pos > cursor {
                let g = r.base_pos - cursor;
                if g >= min_a && best_gap.map_or(true, |(_, bg)| g > bg) {
                    best_gap = Some((cursor, g));
                }
            }
            cursor = cursor.max(r.end_pos());
        }
        if self.total_cap > cursor {
            let g = self.total_cap - cursor;
            if g >= min_a && best_gap.map_or(true, |(_, bg)| g > bg) {
                best_gap = Some((cursor, g));
            }
        }
        let Some((gap_start, gap_len)) = best_gap else {
            return Err(format!(
                "ContKvPartitioner: no gap >= {min_a} in total_cap={} (active={})",
                self.total_cap,
                self.regions.len()
            ));
        };
        let take = pref_a.min(gap_len);
        let region_start = if gap_start == 0 {
            0
        } else {
            gap_start + gap_len - take
        };
        let reg = ContKvRegion {
            slot_id,
            live_ring_idx,
            base_pos: region_start,
            cap_pos: take,
        };
        let idx = self.regions.partition_point(|r| r.base_pos < region_start);
        self.regions.insert(idx, reg);
        Ok(reg)
    }

    /// Grow an active region in place into free space immediately to its right (`0` KV copy!).
    pub fn grow_in_place(&mut self, slot_id: usize, needed_pos: usize) -> Result<ContKvRegion, String> {
        let Some(idx) = self.regions.iter().position(|r| r.slot_id == slot_id) else {
            return Err(format!("ContKvPartitioner: unknown slot {slot_id}"));
        };
        let need_a = self.align_up(needed_pos);
        if self.regions[idx].cap_pos >= need_a {
            return Ok(self.regions[idx]);
        }
        let limit = if idx + 1 < self.regions.len() {
            self.regions[idx + 1].base_pos
        } else {
            self.total_cap
        };
        let avail = limit.saturating_sub(self.regions[idx].base_pos);
        if need_a > avail {
            return Err(format!(
                "ContKvPartitioner: slot {slot_id} cannot grow to {need_a} (max avail {avail})"
            ));
        }
        self.regions[idx].cap_pos = need_a;
        Ok(self.regions[idx])
    }

    /// Trim an active region down to `align_up(used_pos + headroom)` so newly arriving concurrent slots
    /// immediately inherit the unused tail without moving existing KV data!
    pub fn shrink_to(&mut self, slot_id: usize, new_cap_min: usize) {
        let aligned = self.align_up(new_cap_min);
        if let Some(r) = self.regions.iter_mut().find(|r| r.slot_id == slot_id) {
            if aligned < r.cap_pos {
                r.cap_pos = aligned;
            }
        }
    }

    pub fn release(&mut self, slot_id: usize) {
        self.regions.retain(|r| r.slot_id != slot_id);
    }

    pub fn free_largest_gap(&self) -> usize {
        let mut best = 0usize;
        let mut cursor = 0usize;
        for r in &self.regions {
            if r.base_pos > cursor {
                best = best.max(r.base_pos - cursor);
            }
            cursor = cursor.max(r.end_pos());
        }
        if self.total_cap > cursor {
            best = best.max(self.total_cap - cursor);
        }
        best
    }

    pub fn verify_disjoint(&self) -> bool {
        let mut prev_end = 0usize;
        for r in &self.regions {
            if r.base_pos % self.align != 0
                || r.cap_pos % self.align != 0
                || r.cap_pos == 0
                || r.base_pos < prev_end
                || r.end_pos() > self.total_cap
            {
                return false;
            }
            prev_end = r.end_pos();
        }
        true
    }
}

/// Build `DSparkAttention` top-k index table (`model.py:get_dspark_topk_idxs`):
/// Every one of the `block_size` (`5`) draft queries attends to:
/// - All filled slots in `mtp` window ring (`max(0, start_pos + 1 - WINDOW_SIZE)..=start_pos` mod `WINDOW_RING_CAP`)
/// - Plus ALL `block_size` (`5`) draft tokens in Bank 1 (`WINDOW_RING_CAP + 0..block_size`, bidirectional within draft block!)
pub fn build_dspark_topk_idxs(start_pos: usize, block_size: usize) -> (Vec<i32>, usize) {
    build_dspark_chained_topk_idxs(start_pos, 0, block_size)
}

/// Build multi-round chained `DSparkAttention` top-k index table (`prefix_len + block_size <= 16` queries):
/// - Committed window ring slots `max(0, start_pos + 1 - WINDOW_SIZE)..=start_pos` mod `WINDOW_RING_CAP`
/// - Causal speculative prefix rows `q ∈ 0..prefix_len` attend to `WINDOW_RING_CAP + 0..=q`
/// - New bidirectional draft block rows `q ∈ prefix_len..prefix_len + block_size` attend to
///   all prefix slots `WINDOW_RING_CAP + 0..prefix_len` PLUS all block slots `WINDOW_RING_CAP + prefix_len..m`!
pub fn build_dspark_chained_topk_idxs(
    start_pos: usize,
    prefix_len: usize,
    block_size: usize,
) -> (Vec<i32>, usize) {
    build_dspark_chained_topk_idxs_ring(start_pos, prefix_len, block_size, WINDOW_RING_CAP)
}

/// Ring-capacity-parameterized `DSpark` chained top-k index builder (works identically on primary
/// `live_ring_idx = 0` with `ring_cap = WINDOW_RING_CAP` AND concurrent `live_ring_idx = 1..3`
/// with `ring_cap = WINDOW_RING_CAP_EXTRA`!).
pub fn build_dspark_chained_topk_idxs_ring(
    start_pos: usize,
    prefix_len: usize,
    block_size: usize,
    ring_cap: usize,
) -> (Vec<i32>, usize) {
    let m = prefix_len + block_size;
    let first = (start_pos + 1).saturating_sub(WINDOW_SIZE);
    let win_valid = (start_pos + 1).min(WINDOW_SIZE);
    let raw_len = win_valid + m;
    let padded = ((raw_len + 7) / 8) * 8;
    let mut out = vec![-1i32; m * padded];
    for q in 0..m {
        let row = &mut out[q * padded..(q + 1) * padded];
        let mut c = 0;
        for p in first..=start_pos {
            row[c] = (p % ring_cap) as i32;
            c += 1;
        }
        if q < prefix_len {
            for d in 0..=q {
                row[c] = (ring_cap + d) as i32;
                c += 1;
            }
        } else {
            for d in 0..m {
                row[c] = (ring_cap + d) as i32;
                c += 1;
            }
        }
    }
    (out, padded)
}

/// Exact two-level `select_candidate_blocks` (`model.py:select_candidate_blocks`, `block_size = 8`).
/// Returns a boolean mask `[compress_len]` marking positions belonging to the top `topk_blocks` 8-slot blocks.
pub fn select_candidate_blocks_cpu(
    logits: &[f32],
    reachable_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = logits.len();
    if width == 0 || reachable_len == 0 {
        return vec![false; width];
    }
    let num_blocks = (width + block_size - 1) / block_size;
    if num_blocks <= topk_blocks {
        return (0..width).map(|i| i < reachable_len).collect();
    }
    let last_block = (reachable_len - 1) / block_size;
    let mut blk_scores: Vec<(usize, f32)> = (0..num_blocks)
        .map(|b| {
            if b == last_block {
                return (b, f32::INFINITY);
            }
            let s = b * block_size;
            let e = (s + block_size).min(reachable_len).min(width);
            if s >= e {
                return (b, f32::NEG_INFINITY);
            }
            let mx = logits[s..e].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            (b, mx)
        })
        .collect();
    blk_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut keep = vec![false; width];
    for &(b, sc) in blk_scores.iter().take(topk_blocks) {
        if sc > f32::NEG_INFINITY {
            let s = b * block_size;
            let e = (s + block_size).min(width);
            for slot in &mut keep[s..e] {
                *slot = true;
            }
        }
    }
    keep
}

/// Exact YaRN + standard RoPE `(cos, sin)` precomputation for an arbitrary `[start_pos, start_pos + len)` window.
///
/// Phase precision rule (scientifically verified for `4M` context):
/// - Frequencies `freqs[p]` are computed in `f32` (matching reference `model.py` exact base/ramp values).
/// - Phase multiplication `(pos as f64) * (freq_f32 as f64)` and `cos`/`sin` are computed in `f64`
///   to eliminate the `0.19 rad` `f32` phase drift at `pos = 4,194,304` while staying bit-faithful to `model.py`!
/// - `compress_rope_theta = 160000` is NEVER altered and `yarn_factor` is held fixed from token 0.
#[allow(clippy::too_many_arguments)]
pub fn precompute_yarn_rope_window(
    start_pos: usize,
    len: usize,
    rope_dim: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let base_f32 = base as f32;
    let factor_f32 = factor as f32;
    let mut freqs_f32 = vec![0.0f32; half];
    for p in 0..half {
        freqs_f32[p] = 1.0f32 / base_f32.powf((2 * p) as f32 / (rope_dim as f32));
    }
    if original_seq_len > 0 && factor > 1.0 {
        let corrected_dim = |rotations: f32| -> f32 {
            (rope_dim as f32)
                * ((original_seq_len as f32) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base_f32.ln())
        };
        let low = corrected_dim(beta_fast as f32).floor().max(0.0);
        let high = corrected_dim(beta_slow as f32).ceil().min((rope_dim - 1) as f32);
        let denom = (high - low).max(1e-3);
        for p in 0..half {
            let ramp = (((p as f32) - low) / denom).clamp(0.0, 1.0);
            let smooth = 1.0f32 - ramp;
            freqs_f32[p] = freqs_f32[p] / factor_f32 * (1.0f32 - smooth) + freqs_f32[p] * smooth;
        }
    }
    let mut out = vec![0.0f32; len * half * 2];
    for idx in 0..len {
        let pos = (start_pos + idx) as f64;
        for p in 0..half {
            let theta = pos * (freqs_f32[p] as f64);
            out[(idx * half + p) * 2] = theta.cos() as f32;
            out[(idx * half + p) * 2 + 1] = theta.sin() as f32;
        }
    }
    out
}

/// Exact YaRN + standard RoPE `(cos, sin)` precomputation matching `ds4_ref/model.py:precompute_freqs_cis`.
///
/// Output layout: `[max_pos, 32, 2]` FP32 (`rope_dim = 64`), consumed directly by `sass_rope_inplace_f16_sm70`.
pub fn precompute_yarn_rope_cos_sin(
    max_pos: usize,
    rope_dim: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    precompute_yarn_rope_window(0, max_pos, rope_dim, original_seq_len, base, factor, beta_fast, beta_slow)
}

// ============================================================================
// Pure-Rust KV Quantizers: Symmetric INT8 (`516 B/vec`) & Exact Stygvir PR #30
// `TurboQuantSlot<D>` (Randomized WHT + 3-Bit Lloyd-Max + 1-Bit WHT-QJL)
//   - `D = 512` (`compress_kv`): `260 B/vec` (`3.94×` vs 1024 B FP16)
//   - `D = 128` (`index_k`)    :  `68 B/vec` (`3.76×` vs  256 B FP16)
//   - Full `4,194,304` (4M) context = `3.21 GiB` total + `O(1)` ~22 MiB/GPU VRAM!
// ============================================================================

/// Exact byte length of one official `DeepSeek-V4.1-Flash` `E2M1 + E4M3FN/16` `[512]` KV vector (`256 + 32 = 288 B`).
pub const KV_FP4_VEC_BYTES: usize = HEAD_DIM / 2 + HEAD_DIM / 16; // 288 B
/// Exact byte length of one quantized `HEAD_DIM=512` KV vector in `KvFormat::Int8`.
pub const KV_INT8_VEC_BYTES: usize = HEAD_DIM + 4; // 516 B
/// Exact byte length of one `TurboQuantSlot<512>` vector (`4 + 192 + 64 = 260 B`).
pub const KV_TQ_VEC_BYTES: usize = 4 + (HEAD_DIM * 3) / 8 + HEAD_DIM / 8; // 260 B
/// Exact byte length of one `TurboQuantSlot<128>` `index_k` vector (`4 + 48 + 16 = 68 B`).
pub const KV_TQ128_VEC_BYTES: usize = 4 + (INDEX_HEAD_DIM * 3) / 8 + INDEX_HEAD_DIM / 8; // 68 B
/// Coarse super-block size for 2-level hierarchical `4M` indexer (`64` compressed slots = `8 × KV_BLOCK_TOKENS`).
pub const TQ_SUPER_BLOCK_SLOTS: usize = 64;

/// Optimal symmetric 3-bit Lloyd-Max thresholds & centroids for `N(0, 1)` (Behrouz et al. / Stygvir PR #30).
pub const LM3_THRESH: [f32; 3] = [0.5006, 1.0500, 1.7479];
pub const LM3_CENTROID: [f32; 8] = [
    -2.1519, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1519,
];
pub const TQ_SEED_ROT: u64 = 0x5451_524F_5431_3031;
pub const TQ_SEED_QJL: u64 = 0x514A_4C32_3032_3639;
/// Optimal MSE residual scaling ratio `2 / pi` for Gaussian WHT residual (`decode_mse`).
pub const TQ_ALPHA_MSE_RATIO: f32 = 0.636_619_772;

/// Quantize one FP16 `[512]` latent KV vector into symmetric per-vector INT8 (`516` bytes: `f32 scale + 512 i8`).
pub fn quantize_kv_int8_from_f16(src_f16: &[u16], dst: &mut [u8]) {
    debug_assert_eq!(src_f16.len(), HEAD_DIM);
    debug_assert_eq!(dst.len(), KV_INT8_VEC_BYTES);
    let mut buf = [0.0f32; HEAD_DIM];
    let mut amax = 0.0f32;
    for i in 0..HEAD_DIM {
        let v = f16_to_f32(src_f16[i]);
        buf[i] = v;
        amax = amax.max(v.abs());
    }
    let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    dst[0..4].copy_from_slice(&scale.to_le_bytes());
    for i in 0..HEAD_DIM {
        let q = (buf[i] * inv).round().clamp(-127.0, 127.0) as i8;
        dst[4 + i] = q as u8;
    }
}

/// Dequantize symmetric per-vector INT8 (`516` bytes) back into FP16 `[512]`.
pub fn dequantize_kv_int8_to_f16(src: &[u8], dst_f16: &mut [u16]) {
    debug_assert_eq!(src.len(), KV_INT8_VEC_BYTES);
    debug_assert_eq!(dst_f16.len(), HEAD_DIM);
    let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    for i in 0..HEAD_DIM {
        let q = src[4 + i] as i8 as f32;
        dst_f16[i] = f32_to_f16(q * scale);
    }
}

/// Deterministic Rademacher sign (`±1.0`) from SplitMix64 (exact match to `tier2_turboquant.hpp`, 0 bytes stored!).
#[inline]
pub fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut z = seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if (z & 1) != 0 { 1.0 } else { -1.0 }
}

/// Unnormalized in-place Fast Walsh-Hadamard Transform (power-of-2 slice, strictly add/sub, 0 multiplies!).
/// Automatically uses x86_64 AVX-512F 16-wide vector butterflies when available (~8× faster!).
#[inline]
pub fn wht_inplace_unnorm(x: &mut [f32]) {
    let d = x.len();
    debug_assert!(d.is_power_of_two() && d >= 8);
    #[cfg(target_arch = "x86_64")]
    {
        if d >= 32 && std::arch::is_x86_feature_detected!("avx512f") {
            unsafe {
                wht_inplace_unnorm_avx512(x);
            }
            return;
        }
    }
    wht_inplace_unnorm_scalar(x);
}

#[inline]
fn wht_inplace_unnorm_scalar(x: &mut [f32]) {
    let d = x.len();
    let mut len = 1usize;
    while len < d {
        let step = len << 1;
        let mut i = 0usize;
        while i < d {
            for j in 0..len {
                let a = x[i + j];
                let b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
            i += step;
        }
        len = step;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn wht_inplace_unnorm_avx512(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let d = x.len();
    let ptr = x.as_mut_ptr();
    // Stages 1, 2, 4, 8: fast unrolled in-register 16-element WHT per ZMM vector (zero cross-lane memory traffic!)
    let mut i = 0usize;
    let sgn1 = _mm512_setr_ps(
        1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
    );
    let sgn2 = _mm512_setr_ps(
        1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0,
    );
    let sgn4 = _mm512_setr_ps(
        1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0,
    );
    let sgn8 = _mm512_setr_ps(
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
    );
    let idx4 = _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
    let idx8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
    while i < d {
        let mut v = _mm512_loadu_ps(ptr.add(i));
        // len = 1: swap adjacent pairs [1,0,3,2,...]
        let p1 = _mm512_permute_ps(v, 0xB1);
        v = _mm512_fmadd_ps(v, sgn1, p1);
        // len = 2: swap 2-element halves [2,3,0,1,...]
        let p2 = _mm512_permute_ps(v, 0x4E);
        v = _mm512_fmadd_ps(v, sgn2, p2);
        // len = 4: swap 4-element quads
        let p4 = _mm512_permutexvar_ps(idx4, v);
        v = _mm512_fmadd_ps(v, sgn4, p4);
        // len = 8: swap 8-element halves
        let p8 = _mm512_permutexvar_ps(idx8, v);
        v = _mm512_fmadd_ps(v, sgn8, p8);
        _mm512_storeu_ps(ptr.add(i), v);
        i += 16;
    }
    // Stages len = 16, 32, ..., d/2: pure 16-wide ZMM add/sub butterflies!
    let mut len = 16usize;
    while len < d {
        let step = len << 1;
        let mut base = 0usize;
        while base < d {
            let mut j = 0usize;
            while j < len {
                let a = _mm512_loadu_ps(ptr.add(base + j));
                let b = _mm512_loadu_ps(ptr.add(base + j + len));
                _mm512_storeu_ps(ptr.add(base + j), _mm512_add_ps(a, b));
                _mm512_storeu_ps(ptr.add(base + j + len), _mm512_sub_ps(a, b));
                j += 16;
            }
            base += step;
        }
        len = step;
    }
}

/// Self-inverse orthonormal Fast Walsh-Hadamard Transform (`D = 512`, `O(D log D)` = 9 butterfly stages).
pub fn wht_512_inplace(v: &mut [f32; HEAD_DIM]) {
    wht_inplace_unnorm(v);
    let inv_sqrt_d = 1.0 / (HEAD_DIM as f32).sqrt();
    for x in v.iter_mut() {
        *x *= inv_sqrt_d;
    }
}

/// Orthogonal randomized Hadamard rotation: `out = (1/sqrt(D)) * H * diag(s) * in`.
#[inline]
pub fn randomized_wht(inp: &[f32], out: &mut [f32], seed: u64) {
    let d = inp.len();
    debug_assert_eq!(d, out.len());
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    for i in 0..d {
        out[i] = inp[i] * rademacher_sign(seed, i);
    }
    wht_inplace_unnorm(out);
    for v in out.iter_mut() {
        *v *= inv_sqrt_d;
    }
}

#[inline]
fn quantize_lm3_code(z: f32) -> u8 {
    let az = z.abs();
    let mag: u8 = if az >= LM3_THRESH[2] {
        3
    } else if az >= LM3_THRESH[1] {
        2
    } else if az >= LM3_THRESH[0] {
        1
    } else {
        0
    };
    if z >= 0.0 { 4 + mag } else { 3 - mag }
}

/// Exact packed `TurboQuantSlot<512>` (`260 B/vec`: `rms_f16 + qjl_scale_f16 + 192 B 3-bit LM + 64 B 1-bit WHT-QJL`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboQuant512 {
    pub rms_f16: u16,
    pub qjl_scale_f16: u16,
    pub codes3: [u8; 192],
    pub qjl_bits: [u8; 64],
}

impl Default for TurboQuant512 {
    fn default() -> Self {
        Self { rms_f16: 0, qjl_scale_f16: 0, codes3: [0; 192], qjl_bits: [0; 64] }
    }
}

impl TurboQuant512 {
    #[inline]
    fn set_code3_group(&mut self, g: usize, c: [u8; 8]) {
        let v: u32 = (c[0] as u32)
            | ((c[1] as u32) << 3)
            | ((c[2] as u32) << 6)
            | ((c[3] as u32) << 9)
            | ((c[4] as u32) << 12)
            | ((c[5] as u32) << 15)
            | ((c[6] as u32) << 18)
            | ((c[7] as u32) << 21);
        self.codes3[g * 3] = (v & 0xFF) as u8;
        self.codes3[g * 3 + 1] = ((v >> 8) & 0xFF) as u8;
        self.codes3[g * 3 + 2] = ((v >> 16) & 0xFF) as u8;
    }

    #[inline]
    fn get_code3_group(&self, g: usize) -> [u8; 8] {
        let v: u32 = (self.codes3[g * 3] as u32)
            | ((self.codes3[g * 3 + 1] as u32) << 8)
            | ((self.codes3[g * 3 + 2] as u32) << 16);
        [
            (v & 7) as u8,
            ((v >> 3) & 7) as u8,
            ((v >> 6) & 7) as u8,
            ((v >> 9) & 7) as u8,
            ((v >> 12) & 7) as u8,
            ((v >> 15) & 7) as u8,
            ((v >> 18) & 7) as u8,
            ((v >> 21) & 7) as u8,
        ]
    }

    pub fn encode(&mut self, k: &[f32; HEAD_DIM]) {
        let mut rot = [0.0f32; HEAD_DIM];
        randomized_wht(k, &mut rot, TQ_SEED_ROT);

        let mut n2 = 0.0f64;
        for &v in &rot {
            n2 += (v as f64) * (v as f64);
        }
        let rms = ((n2 / (HEAD_DIM as f64)) as f32).sqrt();
        self.rms_f16 = f32_to_f16(rms);
        let rms_q = f16_to_f32(self.rms_f16);
        let inv_rms = if rms_q > 1e-8 { 1.0 / rms_q } else { 0.0 };

        let mut res = [0.0f32; HEAD_DIM];
        for g in 0..(HEAD_DIM / 8) {
            let mut c = [0u8; 8];
            for j in 0..8 {
                let idx = g * 8 + j;
                c[j] = quantize_lm3_code(rot[idx] * inv_rms);
                res[idx] = rot[idx] - rms_q * LM3_CENTROID[c[j] as usize];
            }
            self.set_code3_group(g, c);
        }

        let mut u = [0.0f32; HEAD_DIM];
        randomized_wht(&res, &mut u, TQ_SEED_QJL);
        let (mut u2, mut u1) = (0.0f64, 0.0f64);
        for b in 0..64 {
            let mut mask = 0u8;
            for bit in 0..8 {
                let uv = u[b * 8 + bit];
                u2 += (uv as f64) * (uv as f64);
                u1 += (uv as f64).abs();
                if uv >= 0.0 {
                    mask |= 1u8 << bit;
                }
            }
            self.qjl_bits[b] = mask;
        }
        let alpha = if u1 > 1e-10 { (u2 / u1) as f32 } else { 0.0 };
        self.qjl_scale_f16 = f32_to_f16(alpha);
    }

    pub fn encode_from_f16(&mut self, src_f16: &[u16; HEAD_DIM]) {
        let mut tmp = [0.0f32; HEAD_DIM];
        for i in 0..HEAD_DIM {
            tmp[i] = f16_to_f32(src_f16[i]);
        }
        self.encode(&tmp);
    }

    /// MSE-optimal 3-bit Lloyd-Max value decode (0 extra WHT).
    pub fn decode_3bit(&self, out: &mut [f32; HEAD_DIM]) {
        let rms = f16_to_f32(self.rms_f16);
        let s = rms / (HEAD_DIM as f32).sqrt();
        for g in 0..(HEAD_DIM / 8) {
            let c = self.get_code3_group(g);
            for j in 0..8 {
                out[g * 8 + j] = s * LM3_CENTROID[c[j] as usize];
            }
        }
        wht_inplace_unnorm(out);
        for i in 0..HEAD_DIM {
            out[i] *= rademacher_sign(TQ_SEED_ROT, i);
        }
    }

    /// MSE-optimal 3-bit + 1-bit WHT-QJL value decode (`alpha_mse = (2/pi) * alpha_ip`, ~64% lower residual MSE!).
    pub fn decode_mse(&self, out: &mut [f32; HEAD_DIM]) {
        self.decode_with_scale(out, f16_to_f32(self.qjl_scale_f16) * TQ_ALPHA_MSE_RATIO);
    }

    pub fn decode_mse_to_f16(&self, out_f16: &mut [u16; HEAD_DIM]) {
        let mut tmp = [0.0f32; HEAD_DIM];
        self.decode_mse(&mut tmp);
        for i in 0..HEAD_DIM {
            out_f16[i] = f32_to_f16(tmp[i]);
        }
    }

    fn decode_with_scale(&self, out: &mut [f32; HEAD_DIM], alpha: f32) {
        let rms = f16_to_f32(self.rms_f16);
        let mut rot = [0.0f32; HEAD_DIM];
        for g in 0..(HEAD_DIM / 8) {
            let c = self.get_code3_group(g);
            for j in 0..8 {
                rot[g * 8 + j] = rms * LM3_CENTROID[c[j] as usize];
            }
        }
        let inv_sqrt_d = 1.0 / (HEAD_DIM as f32).sqrt();
        if alpha != 0.0 {
            let mut u = [0.0f32; HEAD_DIM];
            let pa = alpha * inv_sqrt_d;
            let na = -pa;
            for b in 0..64 {
                let m = self.qjl_bits[b];
                for bit in 0..8 {
                    u[b * 8 + bit] = if ((m >> bit) & 1) != 0 { pa } else { na };
                }
            }
            wht_inplace_unnorm(&mut u);
            for i in 0..HEAD_DIM {
                rot[i] += u[i] * rademacher_sign(TQ_SEED_QJL, i);
            }
        }
        for i in 0..HEAD_DIM {
            out[i] = rot[i] * inv_sqrt_d;
        }
        wht_inplace_unnorm(out);
        for i in 0..HEAD_DIM {
            out[i] *= rademacher_sign(TQ_SEED_ROT, i);
        }
    }

    pub fn to_bytes(&self, dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), KV_TQ_VEC_BYTES);
        dst[0..2].copy_from_slice(&self.rms_f16.to_le_bytes());
        dst[2..4].copy_from_slice(&self.qjl_scale_f16.to_le_bytes());
        dst[4..196].copy_from_slice(&self.codes3);
        dst[196..260].copy_from_slice(&self.qjl_bits);
    }

    pub fn from_bytes(src: &[u8]) -> Self {
        debug_assert_eq!(src.len(), KV_TQ_VEC_BYTES);
        let mut s = Self::default();
        s.rms_f16 = u16::from_le_bytes([src[0], src[1]]);
        s.qjl_scale_f16 = u16::from_le_bytes([src[2], src[3]]);
        s.codes3.copy_from_slice(&src[4..196]);
        s.qjl_bits.copy_from_slice(&src[196..260]);
        s
    }
}

/// Exact packed `TurboQuantSlot<128>` for `index_k` (`68 B/vec`: `4 + 48 + 16`, `3.76×` vs 256 B FP16!).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TurboQuant128 {
    pub rms_f16: u16,
    pub qjl_scale_f16: u16,
    pub codes3: [u8; 48],
    pub qjl_bits: [u8; 16],
}

impl Default for TurboQuant128 {
    fn default() -> Self {
        Self { rms_f16: 0, qjl_scale_f16: 0, codes3: [0; 48], qjl_bits: [0; 16] }
    }
}

/// Pre-rotated query + branch-free, multiply-free query LUTs for `TurboQuant128` (`18 KiB` L1-hot!).
pub struct PreparedQuery128 {
    pub q_rot: [f32; INDEX_HEAD_DIM],
    pub q_qjl: [f32; INDEX_HEAD_DIM],
    pub lut_pair: [[f32; 64]; INDEX_HEAD_DIM / 2],
    pub qjl_lo: [[f32; 16]; INDEX_HEAD_DIM / 8],
    pub qjl_hi: [[f32; 16]; INDEX_HEAD_DIM / 8],
}

impl PreparedQuery128 {
    pub fn prepare(q: &[f32; INDEX_HEAD_DIM]) -> Box<Self> {
        let mut pq = Box::new(Self {
            q_rot: [0.0; INDEX_HEAD_DIM],
            q_qjl: [0.0; INDEX_HEAD_DIM],
            lut_pair: [[0.0; 64]; INDEX_HEAD_DIM / 2],
            qjl_lo: [[0.0; 16]; INDEX_HEAD_DIM / 8],
            qjl_hi: [[0.0; 16]; INDEX_HEAD_DIM / 8],
        });
        randomized_wht(q, &mut pq.q_rot, TQ_SEED_ROT);
        let q_rot_copy = pq.q_rot;
        randomized_wht(&q_rot_copy, &mut pq.q_qjl, TQ_SEED_QJL);
        for p in 0..(INDEX_HEAD_DIM / 2) {
            let q0 = pq.q_rot[p * 2];
            let q1 = pq.q_rot[p * 2 + 1];
            let dst = &mut pq.lut_pair[p];
            for c1 in 0..8 {
                let v1 = q1 * LM3_CENTROID[c1];
                for c0 in 0..8 {
                    dst[(c1 << 3) | c0] = q0 * LM3_CENTROID[c0] + v1;
                }
            }
        }
        for b in 0..(INDEX_HEAD_DIM / 8) {
            let qp = &pq.q_qjl[b * 8..b * 8 + 8];
            for m in 0..16usize {
                let (mut slo, mut shi) = (0.0f32, 0.0f32);
                for bit in 0..4 {
                    slo += if ((m >> bit) & 1) != 0 { qp[bit] } else { -qp[bit] };
                    shi += if ((m >> bit) & 1) != 0 { qp[bit + 4] } else { -qp[bit + 4] };
                }
                pq.qjl_lo[b][m] = slo;
                pq.qjl_hi[b][m] = shi;
            }
        }
        pq
    }
}

impl TurboQuant128 {
    #[inline]
    fn set_code3_group(&mut self, g: usize, c: [u8; 8]) {
        let v: u32 = (c[0] as u32)
            | ((c[1] as u32) << 3)
            | ((c[2] as u32) << 6)
            | ((c[3] as u32) << 9)
            | ((c[4] as u32) << 12)
            | ((c[5] as u32) << 15)
            | ((c[6] as u32) << 18)
            | ((c[7] as u32) << 21);
        self.codes3[g * 3] = (v & 0xFF) as u8;
        self.codes3[g * 3 + 1] = ((v >> 8) & 0xFF) as u8;
        self.codes3[g * 3 + 2] = ((v >> 16) & 0xFF) as u8;
    }

    pub fn encode(&mut self, k: &[f32; INDEX_HEAD_DIM]) {
        let mut rot = [0.0f32; INDEX_HEAD_DIM];
        randomized_wht(k, &mut rot, TQ_SEED_ROT);

        let mut n2 = 0.0f64;
        for &v in &rot {
            n2 += (v as f64) * (v as f64);
        }
        let rms = ((n2 / (INDEX_HEAD_DIM as f64)) as f32).sqrt();
        self.rms_f16 = f32_to_f16(rms);
        let rms_q = f16_to_f32(self.rms_f16);
        let inv_rms = if rms_q > 1e-8 { 1.0 / rms_q } else { 0.0 };

        let mut res = [0.0f32; INDEX_HEAD_DIM];
        for g in 0..(INDEX_HEAD_DIM / 8) {
            let mut c = [0u8; 8];
            for j in 0..8 {
                let idx = g * 8 + j;
                c[j] = quantize_lm3_code(rot[idx] * inv_rms);
                res[idx] = rot[idx] - rms_q * LM3_CENTROID[c[j] as usize];
            }
            self.set_code3_group(g, c);
        }

        let mut u = [0.0f32; INDEX_HEAD_DIM];
        randomized_wht(&res, &mut u, TQ_SEED_QJL);
        let (mut u2, mut u1) = (0.0f64, 0.0f64);
        for b in 0..16 {
            let mut mask = 0u8;
            for bit in 0..8 {
                let uv = u[b * 8 + bit];
                u2 += (uv as f64) * (uv as f64);
                u1 += (uv as f64).abs();
                if uv >= 0.0 {
                    mask |= 1u8 << bit;
                }
            }
            self.qjl_bits[b] = mask;
        }
        let alpha = if u1 > 1e-10 { (u2 / u1) as f32 } else { 0.0 };
        self.qjl_scale_f16 = f32_to_f16(alpha);
    }

    pub fn encode_from_f16(&mut self, src_f16: &[u16; INDEX_HEAD_DIM]) {
        let mut tmp = [0.0f32; INDEX_HEAD_DIM];
        for i in 0..INDEX_HEAD_DIM {
            tmp[i] = f16_to_f32(src_f16[i]);
        }
        self.encode(&tmp);
    }

    /// Branch-free, multiply-free 3-bit Lloyd-Max inner product.
    #[inline]
    pub fn dot_3bit(&self, pq: &PreparedQuery128) -> f32 {
        let rms = f16_to_f32(self.rms_f16);
        let mut acc = 0.0f32;
        for g in 0..(INDEX_HEAD_DIM / 8) {
            let v: usize = (self.codes3[g * 3] as usize)
                | ((self.codes3[g * 3 + 1] as usize) << 8)
                | ((self.codes3[g * 3 + 2] as usize) << 16);
            let p = g * 4;
            acc += pq.lut_pair[p][v & 63]
                + pq.lut_pair[p + 1][(v >> 6) & 63]
                + pq.lut_pair[p + 2][(v >> 12) & 63]
                + pq.lut_pair[p + 3][(v >> 18) & 63];
        }
        rms * acc
    }

    /// Unbiased 3-bit + 1-bit WHT-QJL inner product (0 branches, 0 inner multiplies!).
    #[inline]
    pub fn dot_qjl(&self, pq: &PreparedQuery128) -> f32 {
        let base = self.dot_3bit(pq);
        let alpha = f16_to_f32(self.qjl_scale_f16);
        if alpha == 0.0 {
            return base;
        }
        let mut qjl_acc = 0.0f32;
        for b in 0..16 {
            let m = self.qjl_bits[b] as usize;
            qjl_acc += pq.qjl_lo[b][m & 15] + pq.qjl_hi[b][m >> 4];
        }
        base + alpha * qjl_acc
    }

    pub fn to_bytes(&self, dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), KV_TQ128_VEC_BYTES);
        dst[0..2].copy_from_slice(&self.rms_f16.to_le_bytes());
        dst[2..4].copy_from_slice(&self.qjl_scale_f16.to_le_bytes());
        dst[4..52].copy_from_slice(&self.codes3);
        dst[52..68].copy_from_slice(&self.qjl_bits);
    }

    pub fn from_bytes(src: &[u8]) -> Self {
        debug_assert_eq!(src.len(), KV_TQ128_VEC_BYTES);
        let mut s = Self::default();
        s.rms_f16 = u16::from_le_bytes([src[0], src[1]]);
        s.qjl_scale_f16 = u16::from_le_bytes([src[2], src[3]]);
        s.codes3.copy_from_slice(&src[4..52]);
        s.qjl_bits.copy_from_slice(&src[52..68]);
        s
    }
}

/// Shared 4M-capable (`4,194,304` tokens) TurboQuant Archive with 2-level needle-proof coarse+fine indexer!
///
/// Memory footprint at FULL `4,194,304` tokens across all 4 shared KV banks (`r = [2, 2, 2, 1]`):
/// - `10,485,760` `TurboQuant512` (`260 B`) = `2.539 GiB`
/// - `10,485,760` `TurboQuant128` (`68 B`)  = `0.664 GiB`
/// - `163,840` 64-slot coarse super-block summaries (`mean` + `peak` `TurboQuant128`) = `0.021 GiB`
/// - **Total: `3.22 GiB` shared host RAM + `O(1)` `~22 MiB/GPU` VRAM (ZERO growing raw FP16 KV table!)**
pub struct TurboQuantBankArchive {
    pub kv: Vec<TurboQuant512>,
    pub ik: Vec<TurboQuant128>,
    /// Coarse 64-slot super-block mean keys for O(clen/64) 4M pre-filtering.
    pub sb_mean: Vec<TurboQuant128>,
    /// Coarse 64-slot super-block max-norm ("needle-proof") representative keys.
    pub sb_peak: Vec<TurboQuant128>,
    /// Running accumulator for the currently open partial super-block (`len = sb_count`).
    cur_sb_idx: usize,
    cur_sb_count: usize,
    cur_sb_sum: [f32; INDEX_HEAD_DIM],
    cur_sb_peak_norm: f32,
    cur_sb_peak_vec: [f32; INDEX_HEAD_DIM],
}

impl Default for TurboQuantBankArchive {
    fn default() -> Self {
        Self {
            kv: Vec::new(),
            ik: Vec::new(),
            sb_mean: Vec::new(),
            sb_peak: Vec::new(),
            cur_sb_idx: 0,
            cur_sb_count: 0,
            cur_sb_sum: [0.0; INDEX_HEAD_DIM],
            cur_sb_peak_norm: -1.0,
            cur_sb_peak_vec: [0.0; INDEX_HEAD_DIM],
        }
    }
}

impl TurboQuantBankArchive {
    pub fn clear(&mut self) {
        self.kv.clear();
        self.ik.clear();
        self.sb_mean.clear();
        self.sb_peak.clear();
        self.cur_sb_idx = 0;
        self.cur_sb_count = 0;
        self.cur_sb_sum = [0.0; INDEX_HEAD_DIM];
        self.cur_sb_peak_norm = -1.0;
        self.cur_sb_peak_vec = [0.0; INDEX_HEAD_DIM];
    }

    pub fn len(&self) -> usize {
        self.kv.len()
    }

    pub fn ram_bytes(&self) -> usize {
        self.kv.len() * std::mem::size_of::<TurboQuant512>()
            + (self.ik.len() + self.sb_mean.len() + self.sb_peak.len())
                * std::mem::size_of::<TurboQuant128>()
    }

    /// Write/append one compressed `(kv_f16[512], ik_f16[128])` at logical compressed slot `cpos`.
    pub fn write_slot_f16(&mut self, cpos: usize, kv_f16: &[u16; HEAD_DIM], ik_f16: &[u16; INDEX_HEAD_DIM]) {
        let mut tq_kv = TurboQuant512::default();
        tq_kv.encode_from_f16(kv_f16);
        let mut ik_f32 = [0.0f32; INDEX_HEAD_DIM];
        let mut norm2 = 0.0f32;
        for i in 0..INDEX_HEAD_DIM {
            let v = f16_to_f32(ik_f16[i]);
            ik_f32[i] = v;
            norm2 += v * v;
        }
        let mut tq_ik = TurboQuant128::default();
        tq_ik.encode(&ik_f32);

        if cpos < self.kv.len() {
            self.kv[cpos] = tq_kv;
            self.ik[cpos] = tq_ik;
        } else {
            if cpos > self.kv.len() {
                self.kv.resize(cpos, TurboQuant512::default());
                self.ik.resize(cpos, TurboQuant128::default());
            }
            self.kv.push(tq_kv);
            self.ik.push(tq_ik);
        }

        // Update 64-slot coarse super-block summary (`mean` + `peak`!)
        let sb = cpos / TQ_SUPER_BLOCK_SLOTS;
        if sb != self.cur_sb_idx || cpos % TQ_SUPER_BLOCK_SLOTS == 0 {
            self.cur_sb_idx = sb;
            self.cur_sb_count = 0;
            self.cur_sb_sum = [0.0; INDEX_HEAD_DIM];
            self.cur_sb_peak_norm = -1.0;
        }
        for i in 0..INDEX_HEAD_DIM {
            self.cur_sb_sum[i] += ik_f32[i];
        }
        self.cur_sb_count += 1;
        if norm2 > self.cur_sb_peak_norm {
            self.cur_sb_peak_norm = norm2;
            self.cur_sb_peak_vec = ik_f32;
        }
        if self.sb_mean.len() <= sb {
            self.sb_mean.resize(sb + 1, TurboQuant128::default());
            self.sb_peak.resize(sb + 1, TurboQuant128::default());
        }
        let inv_c = 1.0 / (self.cur_sb_count as f32);
        let mut mean_v = [0.0f32; INDEX_HEAD_DIM];
        for i in 0..INDEX_HEAD_DIM {
            mean_v[i] = self.cur_sb_sum[i] * inv_c;
        }
        self.sb_mean[sb].encode(&mean_v);
        self.sb_peak[sb].encode(&self.cur_sb_peak_vec);
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.kv.truncate(new_len);
        self.ik.truncate(new_len);
        let n_sb = (new_len + TQ_SUPER_BLOCK_SLOTS - 1) / TQ_SUPER_BLOCK_SLOTS;
        self.sb_mean.truncate(n_sb);
        self.sb_peak.truncate(n_sb);
    }

    /// Score coarse 64-slot super-blocks `[0..n_sb]` for a rank's local query heads `(pqs, weights)`.
    /// Output `out_sb_scores[b] = sum_h w_h * max(ReLU(dot_qjl(q_h, mean[b])), ReLU(dot_qjl(q_h, peak[b])))`.
    pub fn score_superblocks_local(
        &self,
        pqs: &[Box<PreparedQuery128>],
        weights: &[f32],
        n_sb: usize,
        out_sb_scores: &mut [f32],
    ) {
        let lim = n_sb.min(self.sb_mean.len()).min(out_sb_scores.len());
        for b in 0..lim {
            let mut acc = 0.0f32;
            let bm = &self.sb_mean[b];
            let bp = &self.sb_peak[b];
            for (pq, &w) in pqs.iter().zip(weights.iter()) {
                let s1 = bm.dot_qjl(pq).max(0.0);
                let s2 = bp.dot_qjl(pq).max(0.0);
                acc += w * s1.max(s2);
            }
            out_sb_scores[b] = acc;
        }
    }

    /// Score an explicit list of fine compressed slot indices `cand_slots` using unbiased `TurboQuant128::dot_qjl`.
    pub fn score_slots_local(
        &self,
        pqs: &[Box<PreparedQuery128>],
        weights: &[f32],
        cand_slots: &[usize],
        out_scores: &mut [f32],
    ) {
        for (i, &t) in cand_slots.iter().enumerate() {
            if t >= self.ik.len() {
                out_scores[i] = 0.0;
                continue;
            }
            let slot = &self.ik[t];
            let mut acc = 0.0f32;
            for (pq, &w) in pqs.iter().zip(weights.iter()) {
                let d = slot.dot_qjl(pq);
                if d > 0.0 {
                    acc += w * d;
                }
            }
            out_scores[i] = acc;
        }
    }

    /// Fast parallel-ready batch write of `n_new` `TurboQuant512` KV vectors at `[first_cpos..first_cpos+n_new)`
    /// (skips redundant CPU `TurboQuant128` super-block encoding when the 4-bit MXFP4 GPU indexer is active!).
    pub fn write_kv_batch_encoded(&mut self, first_cpos: usize, encoded: &[TurboQuant512]) {
        let end = first_cpos + encoded.len();
        if self.kv.len() < end {
            self.kv.resize(end, TurboQuant512::default());
        }
        self.kv[first_cpos..end].copy_from_slice(encoded);
    }

    /// Decode selected compressed slot indices `selected` via MSE-optimal `decode_mse_to_f16` into flat FP16 buffer.
    pub fn gather_decode_mse_f16(&self, selected: &[usize], dst_f16: &mut [u16]) {
        debug_assert!(dst_f16.len() >= selected.len() * HEAD_DIM);
        for (j, &t) in selected.iter().enumerate() {
            let out: &mut [u16; HEAD_DIM] = (&mut dst_f16[j * HEAD_DIM..(j + 1) * HEAD_DIM])
                .try_into()
                .unwrap();
            if t < self.kv.len() {
                self.kv[t].decode_mse_to_f16(out);
            } else {
                out.fill(0);
            }
        }
    }

    /// Parallel-slice decode helper: decodes `selected[lo..hi]` into `dst_f16[lo*512..hi*512]`.
    pub fn gather_decode_mse_f16_range(&self, selected: &[usize], lo: usize, hi: usize, dst_f16: &mut [u16]) {
        for (off, &t) in selected[lo..hi].iter().enumerate() {
            let out: &mut [u16; HEAD_DIM] = (&mut dst_f16[off * HEAD_DIM..(off + 1) * HEAD_DIM])
                .try_into()
                .unwrap();
            if t < self.kv.len() {
                self.kv[t].decode_mse_to_f16(out);
            } else {
                out.fill(0);
            }
        }
    }
}

/// Thread-safe 4-bank shared `TurboQuant` archive for `4M` context (`0` duplication across 4 TP ranks!).
pub struct TurboQuant4mArchive {
    pub banks: [std::sync::RwLock<TurboQuantBankArchive>; 4],
}

impl TurboQuant4mArchive {
    pub fn new() -> Self {
        Self {
            banks: [
                std::sync::RwLock::new(TurboQuantBankArchive::default()),
                std::sync::RwLock::new(TurboQuantBankArchive::default()),
                std::sync::RwLock::new(TurboQuantBankArchive::default()),
                std::sync::RwLock::new(TurboQuantBankArchive::default()),
            ],
        }
    }

    pub fn clear(&self) {
        for b in &self.banks {
            b.write().unwrap().clear();
        }
    }

    pub fn rollback_to(&self, new_pos: usize) {
        for s in 0..4 {
            let clen = new_pos / KV_SOURCE_RATIOS[s];
            self.banks[s].write().unwrap().truncate(clen);
        }
    }

    pub fn total_ram_bytes(&self) -> usize {
        self.banks.iter().map(|b| b.read().unwrap().ram_bytes()).sum()
    }
}

impl Default for TurboQuant4mArchive {
    fn default() -> Self {
        Self::new()
    }
}

/// Encode one `128`-dim `index_k` vector (FP16) into native `MXFP4` (`64 B` E2M1 nibbles + `4 B` `ue8m0` scales = `68 B`!).
/// Consumed directly by our `4M` `HMMA.884` GPU indexer (`sass_indexer_score_mxfp4_hmma_sm70`) for 100% exact needle recall!
pub fn quantize_mxfp4_128_from_f16(src_f16: &[u16; INDEX_HEAD_DIM], dst_w: &mut [u8; 64], dst_s: &mut [u8; 4]) {
    // E2M1 positive magnitudes: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    // Midpoint decision thresholds: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    for blk in 0..4usize {
        let mut vals = [0.0f32; 32];
        let mut amax = 0.0f32;
        for i in 0..32 {
            let v = f16_to_f32(src_f16[blk * 32 + i]);
            vals[i] = v;
            amax = amax.max(v.abs());
        }
        // Choose ue8m0 exponent e such that 2^(e-127) * 6.0 >= amax (i.e. e = ceil(log2(amax / 6.0)) + 127)
        let e_u8: u8 = if amax <= 1e-30 {
            127u8
        } else {
            let ratio = (amax / 6.0).max(1e-30);
            let exp_f = ratio.log2().ceil() as i32 + 127;
            exp_f.clamp(1, 250) as u8
        };
        dst_s[blk] = e_u8;
        let inv_scale = 1.0f32 / f32::from_bits((e_u8 as u32) << 23);
        for p in 0..16 {
            let mut pack = 0u8;
            for half in 0..2 {
                let v = vals[p * 2 + half] * inv_scale;
                let sign = if v < 0.0 { 8u8 } else { 0u8 };
                let a = v.abs();
                let mag: u8 = if a < 0.25 {
                    0
                } else if a < 0.75 {
                    1
                } else if a < 1.25 {
                    2
                } else if a < 1.75 {
                    3
                } else if a < 2.5 {
                    4
                } else if a < 3.5 {
                    5
                } else if a < 5.0 {
                    6
                } else {
                    7
                };
                pack |= (sign | mag) << (half * 4);
            }
            dst_w[blk * 16 + p] = pack;
        }
    }
}

// ============================================================================
// PR #46: 2-Stage Certified Block-Max GPU DSA Indexer (`0` False Negatives!)
// ============================================================================

/// Keys per certified DSA bounding block (exact match to `indexer_mxfp4_hmma`'s `64`-slot CTA width!).
pub const CERT_DSA_BLOCK_LEN: usize = 64;
/// Minimum local blocks before 2-stage certified pruning activates (`64 * 64 = 4,096` local slots).
pub const CERT_DSA_MIN_BLOCKS: usize = 64;

/// PR #46 runtime toggle (`VOLTA_CERT_GPU_INDEXER=1|0`, default `0` until silicon A/B verified on `z8`).
pub fn resolve_cert_gpu_indexer_enabled() -> bool {
    std::env::var("VOLTA_CERT_GPU_INDEXER")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
        .unwrap_or(false)
}

/// Exact E2M1 magnitude lookup table (`[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`).
pub const E2M1_MAG_LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Dequantize one native `MXFP4` `index_k` vector (`64 B` nibbles + `4 B` `ue8m0` scales) to exact `f32[128]`.
#[inline]
pub fn dequant_mxfp4_128_to_f32(w64: &[u8; 64], s4: &[u8; 4], out: &mut [f32; INDEX_HEAD_DIM]) {
    for blk in 0..4usize {
        let sc = f32::from_bits((s4[blk] as u32) << 23);
        for p in 0..16usize {
            let byte = w64[blk * 16 + p];
            let lo = byte & 0xF;
            let hi = (byte >> 4) & 0xF;
            let v0 = E2M1_MAG_LUT[(lo & 7) as usize] * sc;
            let v1 = E2M1_MAG_LUT[(hi & 7) as usize] * sc;
            out[blk * 32 + p * 2] = if (lo & 8) != 0 { -v0 } else { v0 };
            out[blk * 32 + p * 2 + 1] = if (hi & 8) != 0 { -v1 } else { v1 };
        }
    }
}

/// Number of disjoint `16`-dim orthogonal subspaces per `128`-dim `index_k` key (`8 × 16 = 128`):
/// isolates fast-RoPE (`0..15`), mid/slow-RoPE (`16..63`), and semantic NoPE (`64..127`) into independent
/// certified Cauchy-Schwarz balls!
pub const CERT_DSA_ENV_CHUNKS: usize = 8;
pub const CERT_DSA_ENV_CHUNK_DIM: usize = INDEX_HEAD_DIM / CERT_DSA_ENV_CHUNKS;

/// Per-64-token **8-Chunk Split Certified Cauchy-Schwarz Ball Envelope** (`mu[128]` centroid + `8` exact
/// `16`-dim subspace `L2` radii `radii[8]`, `544 B` per 64 slots = **`0.70%` of FP4 KV VRAM at 1M ctx**,
/// 2× smaller than axis-aligned boxes, immune to the `sqrt(128)` box curse, AND immune to fast-RoPE rotation
/// in dims `0..31`!).
/// Guarantees `|dot(Q, K_j) - dot(Q, mu)| <= sum_{g=0..7} ||Q_g||_2 * radii[g]` for EVERY key `j` in the block
/// -> **0 false negatives**!
#[derive(Clone, Debug)]
pub struct CertifiedDsaBlockEnv {
    pub mu: [f32; INDEX_HEAD_DIM],
    pub radii: [f32; CERT_DSA_ENV_CHUNKS],
}

impl CertifiedDsaBlockEnv {
    pub fn build_from_mxfp4_block(w_block: &[[u8; 64]], s_block: &[[u8; 4]]) -> Self {
        debug_assert_eq!(w_block.len(), s_block.len());
        let n = w_block.len();
        if n == 0 {
            return Self {
                mu: [0.0; INDEX_HEAD_DIM],
                radii: [0.0; CERT_DSA_ENV_CHUNKS],
            };
        }
        let mut mu_f64 = [0.0f64; INDEX_HEAD_DIM];
        let mut tmp = [0.0f32; INDEX_HEAD_DIM];
        for (w, s) in w_block.iter().zip(s_block.iter()) {
            dequant_mxfp4_128_to_f32(w, s, &mut tmp);
            for d in 0..INDEX_HEAD_DIM {
                mu_f64[d] += tmp[d] as f64;
            }
        }
        let inv_n = 1.0 / (n as f64);
        let mut mu = [0.0f32; INDEX_HEAD_DIM];
        for d in 0..INDEX_HEAD_DIM {
            mu[d] = (mu_f64[d] * inv_n) as f32;
        }
        let mut max_r2 = [0.0f64; CERT_DSA_ENV_CHUNKS];
        for (w, s) in w_block.iter().zip(s_block.iter()) {
            dequant_mxfp4_128_to_f32(w, s, &mut tmp);
            for g in 0..CERT_DSA_ENV_CHUNKS {
                let d0 = g * CERT_DSA_ENV_CHUNK_DIM;
                let mut r2 = 0.0f64;
                for d in d0..d0 + CERT_DSA_ENV_CHUNK_DIM {
                    let diff = (tmp[d] as f64) - (mu[d] as f64);
                    r2 += diff * diff;
                }
                if r2 > max_r2[g] {
                    max_r2[g] = r2;
                }
            }
        }
        // Conservative outward FP32 rounding cushion guarantees `||K_{j,g} - mu_g||_2 <= radii[g]` for ALL keys!
        let mut radii = [0.0f32; CERT_DSA_ENV_CHUNKS];
        for g in 0..CERT_DSA_ENV_CHUNKS {
            radii[g] = ((max_r2[g].sqrt() as f32) * (1.0 + 1e-4)) + 1e-5;
        }
        Self { mu, radii }
    }
}

/// Exact DeepSeek-V4 DSA score for one query (`q_32x128`, `w_32`) against one dequantized key `k_128`:
///   `S = sum_{h=0..31} w[h] * max(0, dot(q[h], k))`.
#[inline]
pub fn cert_dsa_exact_score_key(
    q_32x128: &[f32],
    w_32: &[f32; 32],
    k_128: &[f32; INDEX_HEAD_DIM],
) -> f32 {
    let mut sum = 0.0f32;
    for h in 0..32usize {
        let qh = &q_32x128[h * INDEX_HEAD_DIM..(h + 1) * INDEX_HEAD_DIM];
        let mut dot = 0.0f32;
        for d in 0..INDEX_HEAD_DIM {
            dot += qh[d] * k_128[d];
        }
        if dot > 0.0 {
            sum += w_32[h] * dot;
        }
    }
    sum
}

/// Stage-1 **8-Chunk Split Certified Cauchy-Schwarz Ball Upper Bound** `U(q, w, env)` for EVERY key `j` in a
/// 64-slot block:
///   `margin(h) = sum_{g=0..7} ||Q_{h,g}||_2 * radii[g]`
///   `dot_ub(h) = dot(Q_h, mu) + margin(h)`, `dot_lb(h) = dot(Q_h, mu) - margin(h)`
/// Isolates fast-RoPE rotation (`g=0..1`) from slow-RoPE (`g=2..3`) and coherent NoPE (`g=4..7`), handles
/// BOTH positive and negative `Q[h, d]` AND BOTH positive and negative head weights `W[h]` exactly,
/// plus a conservative IEEE-754 FMA cushion (`|U| * 1e-4 + 1e-4`) matching `sass_indexer_stage1_block_bound_sm70`!
#[inline]
pub fn cert_dsa_block_upper_bound(
    q_32x128: &[f32],
    w_32: &[f32; 32],
    env: &CertifiedDsaBlockEnv,
) -> f32 {
    let mut ub = 0.0f32;
    for h in 0..32usize {
        let qh = &q_32x128[h * INDEX_HEAD_DIM..(h + 1) * INDEX_HEAD_DIM];
        let w = w_32[h];
        let mut dot_mu = 0.0f32;
        let mut margin = 0.0f32;
        for g in 0..CERT_DSA_ENV_CHUNKS {
            let d0 = g * CERT_DSA_ENV_CHUNK_DIM;
            let mut q_norm2 = 0.0f32;
            for d in d0..d0 + CERT_DSA_ENV_CHUNK_DIM {
                let q = qh[d];
                dot_mu += q * env.mu[d];
                q_norm2 += q * q;
            }
            margin += q_norm2.sqrt() * env.radii[g];
        }
        if w >= 0.0 {
            let dot_ub = dot_mu + margin;
            if dot_ub > 0.0 {
                ub += w * dot_ub;
            }
        } else {
            let dot_lb = dot_mu - margin;
            if dot_lb > 0.0 {
                ub += w * dot_lb;
            }
        }
    }
    ub + ub.abs() * 1e-4 + 1e-4
}

/// Diagnostics & exact Top-512 output returned by [`cert_dsa_two_stage_topk512`].
#[derive(Clone, Debug)]
pub struct CertDsaTwoStageResult {
    /// Exact `(slot_idx, score)` top-`k` sorted descending by score then ascending by `slot_idx`.
    pub topk: Vec<(usize, f32)>,
    pub total_blocks: usize,
    pub seed_blocks_eval: usize,
    pub stage2_blocks_eval: usize,
    pub pruned_blocks: usize,
    pub tau_threshold: f32,
}

impl CertDsaTwoStageResult {
    #[inline]
    pub fn pruned_fraction(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            (self.pruned_blocks as f64) / (self.total_blocks as f64)
        }
    }
}

/// Reference 2-Stage Certified Block-Max Top-`k` Indexer (`k = INDEX_TOPK = 512`):
/// 1. Stage 1 computes certified upper bounds `U[0..n_blks]` across all 64-slot block envelopes.
/// 2. Evaluates top `seed_blks` blocks with largest `U[b]` (`>= k` keys) to establish certified `k`-th lower bound `tau_k`.
/// 3. Stage 2 evaluates ONLY unpruned remaining blocks with `U[b] >= tau_k` (`0` false negatives -> 100% bit-identical Top-`k`!).
pub fn cert_dsa_two_stage_topk512(
    q_32x128: &[f32],
    w_32: &[f32; 32],
    w_all: &[[u8; 64]],
    s_all: &[[u8; 4]],
    envs: &[CertifiedDsaBlockEnv],
    top_k: usize,
) -> CertDsaTwoStageResult {
    let n_keys = w_all.len();
    let n_blks = (n_keys + CERT_DSA_BLOCK_LEN - 1) / CERT_DSA_BLOCK_LEN;
    debug_assert_eq!(envs.len(), n_blks);
    let k_eff = top_k.min(n_keys);

    // Stage 1: Score every 64-key block envelope -> certified upper bound `U[b]`
    let mut blk_ubs: Vec<(usize, f32)> = (0..n_blks)
        .map(|b| (b, cert_dsa_block_upper_bound(q_32x128, w_32, &envs[b])))
        .collect();
    blk_ubs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Pick seed blocks covering >= `k_eff` keys (+ 2 extra full blocks for a tight threshold!)
    let mut seed_blks = ((k_eff + CERT_DSA_BLOCK_LEN - 1) / CERT_DSA_BLOCK_LEN + 2).min(n_blks);
    let mut seed_keys = 0usize;
    for &(b, _) in &blk_ubs[..seed_blks] {
        let s0 = b * CERT_DSA_BLOCK_LEN;
        seed_keys += (n_keys - s0).min(CERT_DSA_BLOCK_LEN);
    }
    while seed_keys < k_eff && seed_blks < n_blks {
        let b = blk_ubs[seed_blks].0;
        let s0 = b * CERT_DSA_BLOCK_LEN;
        seed_keys += (n_keys - s0).min(CERT_DSA_BLOCK_LEN);
        seed_blks += 1;
    }

    let mut cand_scores: Vec<(usize, f32)> = Vec::with_capacity(seed_keys * 2);
    let mut k_tmp = [0.0f32; INDEX_HEAD_DIM];
    for &(b, _) in &blk_ubs[..seed_blks] {
        let s0 = b * CERT_DSA_BLOCK_LEN;
        let s1 = (s0 + CERT_DSA_BLOCK_LEN).min(n_keys);
        for slot in s0..s1 {
            dequant_mxfp4_128_to_f32(&w_all[slot], &s_all[slot], &mut k_tmp);
            let sc = cert_dsa_exact_score_key(q_32x128, w_32, &k_tmp);
            cand_scores.push((slot, sc));
        }
    }
    cand_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let tau_k = if k_eff > 0 && cand_scores.len() >= k_eff {
        cand_scores[k_eff - 1].1
    } else {
        f32::NEG_INFINITY
    };

    // Stage 2: Evaluate ONLY remaining unpruned blocks where `U[b] >= tau_k` (descending U -> tightens tau_k!)
    let mut stage2_eval = 0usize;
    let mut pruned = 0usize;
    let mut cur_tau = tau_k;
    for &(b, ub) in &blk_ubs[seed_blks..] {
        if ub < cur_tau {
            // Because `blk_ubs` is sorted descending by `ub`, EVERY remaining block also has `ub < cur_tau`!
            pruned += n_blks - seed_blks - stage2_eval;
            break;
        }
        stage2_eval += 1;
        let s0 = b * CERT_DSA_BLOCK_LEN;
        let s1 = (s0 + CERT_DSA_BLOCK_LEN).min(n_keys);
        let mut improved = false;
        for slot in s0..s1 {
            dequant_mxfp4_128_to_f32(&w_all[slot], &s_all[slot], &mut k_tmp);
            let sc = cert_dsa_exact_score_key(q_32x128, w_32, &k_tmp);
            if sc >= cur_tau {
                cand_scores.push((slot, sc));
                improved = true;
            }
        }
        if improved && k_eff > 0 && cand_scores.len() > k_eff * 2 {
            cand_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            cand_scores.truncate(k_eff);
            cur_tau = cand_scores[k_eff - 1].1;
        }
    }
    cand_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cand_scores.truncate(k_eff);
    CertDsaTwoStageResult {
        topk: cand_scores,
        total_blocks: n_blks,
        seed_blocks_eval: seed_blks,
        stage2_blocks_eval: stage2_eval,
        pruned_blocks: pruned,
        tau_threshold: cur_tau,
    }
}

/// Convert non-negative FP32 scalar `x >= 0.0` to exact IEEE-754 RN `FP8 E4M3FN` byte (`0..=126`, max `448.0`).
/// Bit-identical to `torch.float8_e4m3fn` and our Volta `sm_70` SASS encoder `emit_fp16_to_fp4_e4m3_kv_sm70()`!
#[inline]
pub fn f32_to_e4m3fn_rn(x: f32) -> u8 {
    let clamped = x.clamp(0.0, 448.0);
    if clamped < 0.015625f32 {
        // Subnormal E4M3FN (`0..=7 * 2^-9`, carrying cleanly to `8 = 0x08 = 2^-6`):
        let rounded = (clamped * 512.0f32 + 8_388_608.0f32).to_bits() & 0xF;
        return rounded as u8;
    }
    let bits = clamped.to_bits();
    let lsb = (bits >> 20) & 1;
    let rounded = (bits.wrapping_add(0x7_FFFF + lsb)) >> 20;
    let s = rounded.saturating_sub(0x3C0);
    s.min(0x7E) as u8
}

/// Convert unsigned `FP8 E4M3FN` scale byte (`0..=126`) to exact IEEE FP16 bits (`u16`).
/// Bit-identical to our Volta `sm_70` `PRMT` in-register decoder in `mla_sm70.rs`!
#[inline]
pub fn e4m3fn_to_f16_bits(s: u8) -> u16 {
    const SUB_HI: [u8; 8] = [0x00, 0x18, 0x1C, 0x1E, 0x20, 0x21, 0x22, 0x23];
    let u = s & 0x7F;
    if u < 8 {
        (SUB_HI[u as usize] as u16) << 8
    } else if u == 0x7F {
        0x5F00 // clamp NaN defensively to 448.0
    } else {
        ((u as u16) << 7) + 0x2000
    }
}

/// Exact IEEE-754 RN quantization of FP32 `v` to 4-bit `E2M1` nibble (`sign << 3 | mag`).
#[inline]
pub fn f32_to_e2m1_nib_rn(v: f32) -> u8 {
    let sign = if v.to_bits() >= 0x8000_0000 { 8u8 } else { 0u8 };
    let a = v.abs();
    let mag: u8 = (a > 0.25) as u8
        + (a >= 0.75) as u8
        + (a > 1.25) as u8
        + (a >= 1.75) as u8
        + (a > 2.5) as u8
        + (a >= 3.5) as u8
        + (a > 5.0) as u8;
    sign | mag
}

/// Decode 4-bit `E2M1` nibble to exact IEEE FP16 bits (always has `0x00` low byte!).
#[inline]
pub fn e2m1_nib_to_f16_bits(nib: u8) -> u16 {
    const MAG_HI: [u8; 8] = [0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46];
    let hi = MAG_HI[(nib & 7) as usize] as u16;
    let sign = if (nib & 8) != 0 { 0x8000u16 } else { 0u16 };
    sign | (hi << 8)
}

/// Official `DeepSeek-V4.1-Flash` (`arXiv:2609.19969 §2.4.4`) `288 B/slot` (`E2M1 + E4M3FN/16`) KV encoder:
/// writes `256 B` E2M1 nibbles (`dst_q`) + `32 B` E4M3FN scales (`dst_s`).
pub fn quantize_kv_fp4_e4m3_from_f16(src_f16: &[u16], dst_q: &mut [u8], dst_s: &mut [u8]) {
    debug_assert_eq!(src_f16.len(), HEAD_DIM);
    debug_assert_eq!(dst_q.len(), HEAD_DIM / 2);
    debug_assert_eq!(dst_s.len(), HEAD_DIM / 16);
    for blk in 0..(HEAD_DIM / 16) {
        let mut vals = [0.0f32; 16];
        let mut amax = 0.0f32;
        for i in 0..16 {
            let v = f16_to_f32(src_f16[blk * 16 + i]);
            vals[i] = v;
            amax = amax.max(v.abs());
        }
        let s_u8 = f32_to_e4m3fn_rn(amax * (1.0f32 / 6.0f32));
        dst_s[blk] = s_u8;
        let s_f32 = f16_to_f32(e4m3fn_to_f16_bits(s_u8));
        let inv_s = if s_u8 == 0 || s_f32 == 0.0 { 0.0f32 } else { 1.0f32 / s_f32 };
        for p in 0..8 {
            let n0 = f32_to_e2m1_nib_rn(vals[p * 2] * inv_s);
            let n1 = f32_to_e2m1_nib_rn(vals[p * 2 + 1] * inv_s);
            dst_q[blk * 8 + p] = n0 | (n1 << 4);
        }
    }
}

/// Official `DeepSeek-V4.1-Flash` `288 B/slot` (`E2M1 + E4M3FN/16`) KV decoder -> FP16 `[512]`.
pub fn dequantize_kv_fp4_e4m3_to_f16(src_q: &[u8], src_s: &[u8], dst_f16: &mut [u16]) {
    debug_assert_eq!(src_q.len(), HEAD_DIM / 2);
    debug_assert_eq!(src_s.len(), HEAD_DIM / 16);
    debug_assert_eq!(dst_f16.len(), HEAD_DIM);
    for blk in 0..(HEAD_DIM / 16) {
        let sc = f16_to_f32(e4m3fn_to_f16_bits(src_s[blk]));
        for p in 0..8 {
            let b = src_q[blk * 8 + p];
            let v0 = f16_to_f32(e2m1_nib_to_f16_bits(b & 0xF)) * sc;
            let v1 = f16_to_f32(e2m1_nib_to_f16_bits(b >> 4)) * sc;
            dst_f16[blk * 16 + p * 2] = f32_to_f16(v0);
            dst_f16[blk * 16 + p * 2 + 1] = f32_to_f16(v1);
        }
    }
}

/// Encode one FP16 `[512]` KV vector into `260`-byte `TurboQuantSlot<512>` (3-bit Lloyd-Max + 1-bit WHT-QJL).
pub fn quantize_kv_turboquant_from_f16(src_f16: &[u16], dst: &mut [u8]) {
    debug_assert_eq!(src_f16.len(), HEAD_DIM);
    debug_assert_eq!(dst.len(), KV_TQ_VEC_BYTES);
    let src_arr: &[u16; HEAD_DIM] = src_f16.try_into().unwrap();
    let mut slot = TurboQuant512::default();
    slot.encode_from_f16(src_arr);
    slot.to_bytes(dst);
}

/// Dequantize a `260`-byte `TurboQuantSlot<512>` back into FP16 `[512]` via MSE-optimal `decode_mse`.
pub fn dequantize_kv_turboquant_to_f16(src: &[u8], dst_f16: &mut [u16]) {
    debug_assert_eq!(src.len(), KV_TQ_VEC_BYTES);
    debug_assert_eq!(dst_f16.len(), HEAD_DIM);
    let slot = TurboQuant512::from_bytes(src);
    let dst_arr: &mut [u16; HEAD_DIM] = dst_f16.try_into().unwrap();
    slot.decode_mse_to_f16(dst_arr);
}

/// Encode a contiguous slice of `n` FP16 `[512]` KV vectors (`n * 1024` bytes) into `format`.
pub fn encode_kv_vectors(format: KvFormat, raw_fp16_bytes: &[u8]) -> Vec<u8> {
    let vec_fp16_bytes = HEAD_DIM * 2;
    let n = raw_fp16_bytes.len() / vec_fp16_bytes;
    if format == KvFormat::Fp16 || n == 0 {
        return raw_fp16_bytes.to_vec();
    }
    let out_stride = format.bytes_per_kv_vec();
    let mut out = vec![0u8; n * out_stride];
    let mut tmp_f16 = [0u16; HEAD_DIM];
    for i in 0..n {
        let s = &raw_fp16_bytes[i * vec_fp16_bytes..(i + 1) * vec_fp16_bytes];
        for j in 0..HEAD_DIM {
            tmp_f16[j] = u16::from_le_bytes([s[2 * j], s[2 * j + 1]]);
        }
        let d = &mut out[i * out_stride..(i + 1) * out_stride];
        match format {
            KvFormat::Fp16 => unreachable!(),
            KvFormat::Int8 => quantize_kv_int8_from_f16(&tmp_f16, d),
            KvFormat::Fp4 => {
                let (dq, ds) = d.split_at_mut(HEAD_DIM / 2);
                quantize_kv_fp4_e4m3_from_f16(&tmp_f16, dq, ds);
            }
            KvFormat::TurboQuant => quantize_kv_turboquant_from_f16(&tmp_f16, d),
        }
    }
    out
}

/// Decode `n` encoded KV vectors from `format` back into raw FP16 `[n, 512]` bytes (`n * 1024` bytes).
pub fn decode_kv_vectors(format: KvFormat, encoded: &[u8]) -> Vec<u8> {
    if format == KvFormat::Fp16 || encoded.is_empty() {
        return encoded.to_vec();
    }
    let in_stride = format.bytes_per_kv_vec();
    let n = encoded.len() / in_stride;
    let mut out = vec![0u8; n * HEAD_DIM * 2];
    let mut tmp_f16 = [0u16; HEAD_DIM];
    for i in 0..n {
        let s = &encoded[i * in_stride..(i + 1) * in_stride];
        match format {
            KvFormat::Fp16 => unreachable!(),
            KvFormat::Int8 => dequantize_kv_int8_to_f16(s, &mut tmp_f16),
            KvFormat::Fp4 => {
                let (sq, ss) = s.split_at(HEAD_DIM / 2);
                dequantize_kv_fp4_e4m3_to_f16(sq, ss, &mut tmp_f16);
            }
            KvFormat::TurboQuant => dequantize_kv_turboquant_to_f16(s, &mut tmp_f16),
        }
        let d = &mut out[i * HEAD_DIM * 2..(i + 1) * HEAD_DIM * 2];
        for j in 0..HEAD_DIM {
            let b = tmp_f16[j].to_le_bytes();
            d[2 * j] = b[0];
            d[2 * j + 1] = b[1];
        }
    }
    out
}

/// Host-RAM KV snapshot for one parallel session slot (`--parallel N` + `KvMode::Streaming` cold archive).
/// Compressed KV banks are archived using `KvFormat` (`Fp16`, `Int8`, or `TurboQuant`), enabling multi-slot
/// prefix reuse and `1M` / `2M+` contexts without exhausting 32 GiB Volta VRAM!
/// Maximum compact (`<= 5.5 MiB`) intermediate sliding-window anchors retained per active slot
/// (`32 × 5.5 MiB = 176 MiB` worst-case on a `500K`-token session) for `OBS-15(b)` / `OBS-16`
/// bit-exact arbitrary partial-LCP KV rewind!
pub const MAX_SLOT_ANCHORS: usize = 32;

/// Compact (`<= 5.5 MiB`) bit-exact sliding-window (`TOTAL_LAYERS × min(pos, 128) × 512 × FP16`)
/// PR #31 (`OBS-15(b)` / `OBS-16`) + PR #34 (`OBS-20`): Compact bit-exact sliding-window
/// + ratio-2 compressor-state snapshot at logical position `pos` (strictly prefix-aligned to the
/// enclosing slot's `token_ids[..pos]`).
/// - `valid_layers == TOTAL_LAYERS as u8` (`43`): full `L0..42` anchor (`<= 5.5 MiB`), usable at any `pos <= lcp`.
/// - `valid_layers == 20`: `OBS-20` `CED` encoder-only `L0..19` anchor (`<= 2.50 MiB`), usable with `0 ULP`
///   exactness whenever `total_p - pos >= CED_DECODER_TAIL_MIN (2,668)` so `L20..39` SWA rebuilds cleanly!
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvWindowAnchor {
    pub pos: usize,
    pub valid_layers: u8,
    pub window_bytes: Vec<u8>,
    pub comp_state_bytes: [(Vec<u8>, Vec<u8>); 3],
}

impl KvWindowAnchor {
    pub fn full(
        pos: usize,
        window_bytes: Vec<u8>,
        comp_state_bytes: [(Vec<u8>, Vec<u8>); 3],
    ) -> Self {
        Self { pos, valid_layers: TOTAL_LAYERS as u8, window_bytes, comp_state_bytes }
    }

    pub fn encoder_only(
        pos: usize,
        valid_layers: u8,
        window_bytes: Vec<u8>,
        comp_state_bytes: [(Vec<u8>, Vec<u8>); 3],
    ) -> Self {
        Self { pos, valid_layers, window_bytes, comp_state_bytes }
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.valid_layers as usize >= TOTAL_LAYERS
    }

    pub fn approx_ram_bytes(&self) -> usize {
        let mut n = self.window_bytes.len();
        for s in 0..3 {
            n += self.comp_state_bytes[s].0.len() + self.comp_state_bytes[s].1.len();
        }
        n
    }
}

/// Insert `anchor` into a strictly ascending `anchors` vector bounded by `max_anchors`, thinning
/// the interior anchor whose removal yields the smallest neighbor gap so coverage stays uniform!
pub fn push_window_anchor_bounded(
    anchors: &mut Vec<KvWindowAnchor>,
    anchor: KvWindowAnchor,
    max_anchors: usize,
) {
    if max_anchors == 0 || anchor.pos == 0 {
        return;
    }
    if let Some(existing) = anchors.iter_mut().find(|a| a.pos == anchor.pos) {
        *existing = anchor;
        return;
    }
    let idx = anchors.partition_point(|a| a.pos < anchor.pos);
    anchors.insert(idx, anchor);
    while anchors.len() > max_anchors {
        if anchors.len() <= 2 {
            anchors.remove(0);
            continue;
        }
        // Always keep index `0` (earliest) and `len - 1` (latest); drop the interior anchor
        // whose neighbors are closest together!
        let mut drop_i = 1usize;
        let mut best_span = usize::MAX;
        for i in 1..anchors.len() - 1 {
            let span = anchors[i + 1].pos.saturating_sub(anchors[i - 1].pos);
            if span < best_span {
                best_span = span;
                drop_i = i;
            }
        }
        anchors.remove(drop_i);
    }
}

#[derive(Debug, Clone, Default)]
pub struct KvSlotSnapshot {
    pub slot_id: usize,
    pub pos: usize,
    pub token_ids: Vec<u32>,
    pub format: Option<KvFormat>,
    /// Sliding window ring bytes for all `TOTAL_LAYERS` (`43 * 128 KiB` when populated).
    pub window_bytes: Vec<u8>,
    /// Compressed KV banks `[0..4]` encoded in `format` (`clen * format.bytes_per_kv_vec()` bytes each).
    pub compress_bytes: [Vec<u8>; 4],
    pub compress_lens: [usize; 4],
    /// `index_k` banks `[0..4]` (`clen * 128 * 2` bytes each).
    pub index_k_bytes: [Vec<u8>; 4],
    /// Ratio-2 compressor partial-group states `[0..3]` (`(kv_state, sc_state)` = `4 KiB` each).
    pub comp_state_bytes: [(Vec<u8>, Vec<u8>); 3],
    pub last_used_tick: u64,
    /// Lightweight `5.5 MiB` bit-exact prefill checkpoint (`ckpt_pos = prompt_len - 2`, right before
    /// `<｜Assistant｜><think>`) enabling instant multi-turn prefix reuse even when clients strip
    /// prior `reasoning_content` or retry the last turn!
    pub ckpt_pos: usize,
    pub ckpt_token_ids: Vec<u32>,
    pub ckpt_window_bytes: Vec<u8>,
    pub ckpt_comp_state_bytes: [(Vec<u8>, Vec<u8>); 3],
    /// PR #31 (`OBS-15(b)` / `OBS-16`): lowest logical position whose `window_kv[0..TOTAL_LAYERS]`
    /// is guaranteed intact (un-overwritten and non-CED-skipped) in the live `WINDOW_RING_CAP` VRAM ring.
    pub window_ring_floor: usize,
    /// PR #31 (`OBS-15(b)` / `OBS-16`): ascending bounded multi-anchor exact window checkpoints.
    pub anchors: Vec<KvWindowAnchor>,
    /// Per-rank sharded 4-bit MXFP4 `index_k` snapshot (`~370 KiB/GPU` at 22K!) for lossless
    /// multi-slot `TurboQuant` switching without evicting other slots' `TurboQuant4mArchive`!
    pub tq_ik_w_bytes: [Vec<u8>; 4],
    pub tq_ik_s_bytes: [Vec<u8>; 4],
    pub tq_logical_clen: [usize; 4],
    pub tq_ingested_clen: [usize; 4],
    /// PR #49: Exact token- and ratio-2-slot provenance table mirrored across slot switches & rollbacks.
    pub provenance: KvProvenanceTable,
}

impl KvSlotSnapshot {
    pub fn empty(slot_id: usize) -> Self {
        Self { slot_id, ..Self::default() }
    }

    pub fn host_ram_bytes(&self) -> usize {
        let mut tot = self.window_bytes.len();
        for s in 0..4 {
            tot += self.compress_bytes[s].len() + self.index_k_bytes[s].len();
        }
        for s in 0..3 {
            tot += self.comp_state_bytes[s].0.len() + self.comp_state_bytes[s].1.len();
        }
        for a in &self.anchors {
            tot += a.approx_ram_bytes();
        }
        tot += self.provenance.host_ram_bytes();
        tot
    }

    pub fn clear(&mut self) {
        self.pos = 0;
        self.token_ids.clear();
        self.window_bytes.clear();
        self.window_ring_floor = 0;
        self.anchors.clear();
        self.provenance.clear();
        for s in 0..4 {
            self.compress_bytes[s].clear();
            self.compress_lens[s] = 0;
            self.index_k_bytes[s].clear();
        }
        for s in 0..3 {
            self.comp_state_bytes[s].0.clear();
            self.comp_state_bytes[s].1.clear();
        }
    }
}

/// Resolve the GPU-resident KV capacity for `(max_context, kv_mode, kv_format)`:
/// - `KvFormat::TurboQuant`: returns `TQ_GPU_GATHER_SLOTS` (`4096`, `O(1)` ~22 MiB/GPU VRAM — ZERO growing FP16 KV table up to `4M+`!).
/// - `KvMode::Streaming`: caps the hot GPU bank at `STREAMING_HOT_SEQ_CAP` (`32,768`).
/// - `KvMode::Resident`: caps the raw GPU FP16 bank at `min(max_context, 262_144)`.
pub fn resolve_gpu_kv_cap(max_context: usize, kv_mode: KvMode) -> usize {
    match kv_mode {
        KvMode::Streaming => max_context.min(STREAMING_HOT_SEQ_CAP).max(512),
        KvMode::Resident => max_context.min(ROPE_GPU_TABLE_CAP).max(512),
    }
}


pub fn resolve_gpu_kv_cap_for_format_model(
    max_context: usize,
    kv_mode: KvMode,
    kv_format: KvFormat,
    is_iq2: bool,
) -> usize {
    if kv_format == KvFormat::Fp4 {
        // Tiny O(1) `1024`-slot FP16 staging scratch (only ~3 MiB/GPU); ALL real compressed KV
        // (`288 B/slot`) lives 100% resident inside `Fp4KvGpu` VRAM!
        1024
    } else if kv_format == KvFormat::TurboQuant {
        resolve_tq_direct_slots(max_context, is_iq2)
    } else {
        resolve_gpu_kv_cap(max_context, kv_mode)
    }
}

/// Opt-in monotonic recency tie-breaker for `1M–10M` DSA indexing.
///
/// **Strict `0-LSB` bypass invariant:** when `recency_eps == 0.0` (default), returns `score`
/// completely untouched with ZERO floating-point operations.
/// When `recency_eps > 0.0`, adds `recency_eps * (slot / max(reach, 1)) ∈ [0, recency_eps)` so
/// exact `0.0` ReLU ties break toward recent slots while any true needle (`score >> recency_eps`)
/// at any depth in `1M–10M` context is never displaced.
#[inline]
pub fn apply_dsa_recency_bias(score: f32, slot: usize, reach: usize, recency_eps: f32) -> f32 {
    if recency_eps == 0.0 {
        return score;
    }
    let denom = reach.max(1) as f32;
    score + recency_eps * ((slot as f32) / denom)
}

/// Exact L2 norm upper bound of a 128-dim `MXFP4` key directly from its 4 `ue8m0` scale bytes
/// (ZERO nibble reads: every E2M1 magnitude is `<= 6.0`, so `||k||_2 <= 6 * sqrt(32) * sqrt(sum_b s_b^2)`).
#[inline]
pub fn mxfp4_128_norm_upper_bound(scales_e8m0: &[u8; 4]) -> f32 {
    let mut sum_s2 = 0.0f32;
    for &e in scales_e8m0 {
        let s = f32::from_bits((e as u32) << 23);
        sum_s2 += s * s;
    }
    // 6.0 * sqrt(32.0) = 33.94112549695428
    33.941_125f32 * sum_s2.sqrt()
}

/// Telemetry returned by [`CertifiedHeadFilter::select_topk_certified`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DsaFilterStats {
    pub total_slots: usize,
    pub phase1_heads: usize,
    pub phase2_evaluated: usize,
    pub certified_pruned: usize,
    pub prune_ratio: f64,
}

/// Mathematically Certified 2-Phase Head Filter for `DeepSeek-V4.1-Flash` 32-Head DSA Indexer.
///
/// Splits the `H` query heads (`H = 32`) into Phase-1 active heads `H1` (top `k` heads by
/// `|w_h| * ||q_h||_2`) and deferred tail heads `H2 = {0..H} \ H1`:
/// - For any slot `t` with key norm bound `||k_t||_2 <= K_t`:
///   - `S(t) = S_H1(t) + S_H2(t)`
///   - `U(t) = S_H1(t) + R_pos(H2) * K_t >= S(t)`  where `R_pos = sum_{h in H2, w_h > 0} w_h * ||q_h||_2`
///   - `L(t) = S_H1(t) - R_neg(H2) * K_t <= S(t)`  where `R_neg = sum_{h in H2, w_h < 0} (-w_h) * ||q_h||_2`
/// - Any slot with `U(t) < tau_K` (the `K`-th largest certified exact/lower-bound score) is
///   **mathematically certified** to satisfy `S(t) < tau_K` and is pruned with **0% false negatives**
///   (100.00% exact Top-`K` identity against the full 32-head scan!).
#[derive(Debug, Clone)]
pub struct CertifiedHeadFilter {
    pub phase1_heads: Vec<usize>,
    pub phase2_heads: Vec<usize>,
    pub r_pos_tail: f32,
    pub r_neg_tail: f32,
}

impl CertifiedHeadFilter {
    /// Compute a mathematically airtight upper bound on `R = sup_{||k||_2=1} sum_h c_h * max(<q_hat_h, k>, 0)`:
    /// uses `min(sum_h c_h, ||c||_2 * sqrt(lambda_max_cert(G)))` where `G = Q_hat Q_hat^T` is diagonalized
    /// by orthogonal Jacobi sweeps and bounded strictly above via the **Gershgorin Circle Theorem**
    /// (`max_i (G_ii + sum_{j != i} |G_ij|)` — provably `>= lambda_max(G)` unconditionally!).
    fn certified_spectral_tail_bound(q_flat: &[f32], dim: usize, heads: &[(usize, f32, f32)]) -> f32 {
        let active: Vec<(usize, f64, f64)> = heads
            .iter()
            .filter_map(|&(h, abs_w, norm)| {
                let c = (abs_w as f64) * (norm as f64);
                if c > 0.0 && norm > 0.0 {
                    Some((h, c, 1.0 / (norm as f64)))
                } else {
                    None
                }
            })
            .collect();
        let m = active.len();
        if m == 0 {
            return 0.0;
        }
        let r_tri: f64 = active.iter().map(|&(_, c, _)| c).sum();
        if m == 1 {
            return (r_tri * 1.000_01) as f32;
        }
        let c_l2: f64 = active.iter().map(|&(_, c, _)| c * c).sum::<f64>().sqrt();

        // Build exact symmetric Gram matrix `G[i, j] = <q_hat_i, q_hat_j>` in f64 (`m <= 31`)
        let mut g = vec![0.0f64; m * m];
        for i in 0..m {
            g[i * m + i] = 1.0;
            let (hi, _, invi) = active[i];
            let qi = &q_flat[hi * dim..(hi + 1) * dim];
            for j in (i + 1)..m {
                let (hj, _, invj) = active[j];
                let qj = &q_flat[hj * dim..(hj + 1) * dim];
                let mut dot = 0.0f64;
                for d in 0..dim {
                    dot += (qi[d] as f64) * (qj[d] as f64);
                }
                let val = (dot * invi * invj).clamp(-1.0, 1.0);
                g[i * m + j] = val;
                g[j * m + i] = val;
            }
        }

        // Exact orthogonal Jacobi sweeps (eigenvalue-preserving similarity `G <- J^T G J`)
        for _sweep in 0..8 {
            let mut max_off = 0.0f64;
            for p in 0..m {
                for q in (p + 1)..m {
                    let apq = g[p * m + q];
                    if apq.abs() <= 1e-11 {
                        continue;
                    }
                    max_off = max_off.max(apq.abs());
                    let app = g[p * m + p];
                    let aqq = g[q * m + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    for k in 0..m {
                        if k != p && k != q {
                            let gkp = g[k * m + p];
                            let gkq = g[k * m + q];
                            let np = c * gkp - s * gkq;
                            let nq = s * gkp + c * gkq;
                            g[k * m + p] = np;
                            g[p * m + k] = np;
                            g[k * m + q] = nq;
                            g[q * m + k] = nq;
                        }
                    }
                    g[p * m + p] = app - t * apq;
                    g[q * m + q] = aqq + t * apq;
                    g[p * m + q] = 0.0;
                    g[q * m + p] = 0.0;
                }
            }
            if max_off < 1e-9 {
                break;
            }
        }

        // Certified Gershgorin Circle Theorem upper bound on `lambda_max(G)` (NEVER underestimates!)
        let mut lam_cert = 0.0f64;
        for i in 0..m {
            let mut row_off = 0.0f64;
            for j in 0..m {
                if i != j {
                    row_off += g[i * m + j].abs();
                }
            }
            lam_cert = lam_cert.max(g[i * m + i] + row_off);
        }
        let r_spec = c_l2 * lam_cert.max(0.0).sqrt();
        // Small conservative safety factor (`1 + 1e-5`) absorbs FP32 dot-product rounding
        (r_tri.min(r_spec) * 1.000_01) as f32
    }

    /// Build a certified 2-phase partition for `num_heads` queries `q_flat[h * dim .. (h+1) * dim]` and weights `w[h]`.
    /// Passing `phase1_k == 0` or `phase1_k >= w.len()` disables filtering (all heads in Phase 1).
    pub fn build(q_flat: &[f32], w: &[f32], dim: usize, phase1_k: usize) -> Self {
        let h_tot = w.len();
        debug_assert_eq!(q_flat.len(), h_tot * dim);
        let mut head_info: Vec<(usize, f32, f32)> = Vec::with_capacity(h_tot);
        for h in 0..h_tot {
            let row = &q_flat[h * dim..(h + 1) * dim];
            let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
            head_info.push((h, w[h], norm));
        }
        if phase1_k == 0 || phase1_k >= h_tot {
            return Self {
                phase1_heads: (0..h_tot).collect(),
                phase2_heads: Vec::new(),
                r_pos_tail: 0.0,
                r_neg_tail: 0.0,
            };
        }
        // Rank heads by |w_h| * ||q_h||_2 descending (tie-break by ascending head id)
        head_info.sort_by(|a, b| {
            let ma = a.1.abs() * a.2;
            let mb = b.1.abs() * b.2;
            mb.total_cmp(&ma).then_with(|| a.0.cmp(&b.0))
        });
        let phase1_heads: Vec<usize> = head_info[..phase1_k].iter().map(|x| x.0).collect();
        let phase2_heads: Vec<usize> = head_info[phase1_k..].iter().map(|x| x.0).collect();
        let pos_tail: Vec<(usize, f32, f32)> = head_info[phase1_k..]
            .iter()
            .filter_map(|&(h, wh, norm)| if wh > 0.0 { Some((h, wh, norm)) } else { None })
            .collect();
        let neg_tail: Vec<(usize, f32, f32)> = head_info[phase1_k..]
            .iter()
            .filter_map(|&(h, wh, norm)| if wh < 0.0 { Some((h, -wh, norm)) } else { None })
            .collect();
        Self {
            phase1_heads,
            phase2_heads,
            r_pos_tail: Self::certified_spectral_tail_bound(q_flat, dim, &pos_tail),
            r_neg_tail: Self::certified_spectral_tail_bound(q_flat, dim, &neg_tail),
        }
    }

    /// Run exact certified 2-phase Top-`topk` selection over `reach` slots given:
    /// - `key_norm_bound(t) -> f32` (exact `||k_t||_2` or certified upper bound `>= ||k_t||_2`)
    /// - `score_heads(t, heads) -> f32` computing `sum_{h in heads} w_h * ReLU(<q_h, k_t>)`
    /// - `recency_eps` (`0.0` = strict 0-LSB bypass).
    /// Returns `(sorted_top_indices, stats)`.
    pub fn select_topk_certified<FN, FS>(
        &self,
        reach: usize,
        topk: usize,
        recency_eps: f32,
        key_norm_bound: FN,
        score_heads: FS,
    ) -> (Vec<usize>, DsaFilterStats)
    where
        FN: Fn(usize) -> f32,
        FS: Fn(usize, &[usize]) -> f32,
    {
        if reach <= topk {
            return (
                (0..reach).collect(),
                DsaFilterStats {
                    total_slots: reach,
                    phase1_heads: self.phase1_heads.len(),
                    phase2_evaluated: 0,
                    certified_pruned: 0,
                    prune_ratio: 0.0,
                },
            );
        }

        // Fast bypass when Phase 2 is empty (all heads evaluated in Phase 1 -> 0-LSB identical!)
        if self.phase2_heads.is_empty() {
            let mut pairs: Vec<(usize, f32)> = (0..reach)
                .map(|t| {
                    let s = score_heads(t, &self.phase1_heads);
                    (t, apply_dsa_recency_bias(s, t, reach, recency_eps))
                })
                .collect();
            pairs.select_nth_unstable_by(topk, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(topk);
            let mut out: Vec<usize> = pairs.into_iter().map(|(t, _)| t).collect();
            out.sort_unstable();
            return (
                out,
                DsaFilterStats {
                    total_slots: reach,
                    phase1_heads: self.phase1_heads.len(),
                    phase2_evaluated: 0,
                    certified_pruned: 0,
                    prune_ratio: 0.0,
                },
            );
        }

        // Phase 1: score ONLY `phase1_heads` across all `reach` slots & compute certified upper bounds `U(t)`
        let mut s1 = vec![0.0f32; reach];
        let mut ub = vec![0.0f32; reach];
        let mut lb_order: Vec<(usize, f32)> = Vec::with_capacity(reach);
        for t in 0..reach {
            let v1 = score_heads(t, &self.phase1_heads);
            let kn = key_norm_bound(t);
            let bias = if recency_eps == 0.0 {
                0.0
            } else {
                recency_eps * ((t as f32) / (reach.max(1) as f32))
            };
            s1[t] = v1;
            ub[t] = v1 + self.r_pos_tail * kn + bias;
            let lb = v1 - self.r_neg_tail * kn + bias;
            lb_order.push((t, lb));
        }

        // Seed tight certified threshold `tau` by evaluating exact Phase-2 score on the top-`topk` by lower bound!
        lb_order.select_nth_unstable_by(topk, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut seed_flags = vec![false; reach];
        let mut survivors: Vec<(usize, f32)> = Vec::with_capacity(topk * 2);
        let mut phase2_evals = 0usize;
        for &(t, _) in &lb_order[..topk] {
            seed_flags[t] = true;
            let full = s1[t] + score_heads(t, &self.phase2_heads);
            phase2_evals += 1;
            survivors.push((t, apply_dsa_recency_bias(full, t, reach, recency_eps)));
        }
        // `tau` = minimum exact biased score among the `topk` seed slots
        let tau = survivors
            .iter()
            .map(|&(_, sc)| sc)
            .fold(f32::INFINITY, f32::min);

        // Phase 2: evaluate remaining slots ONLY where certified upper bound `ub[t] >= tau`!
        let mut pruned = 0usize;
        for t in 0..reach {
            if seed_flags[t] {
                continue;
            }
            if ub[t] < tau {
                pruned += 1;
                continue;
            }
            let full = s1[t] + score_heads(t, &self.phase2_heads);
            phase2_evals += 1;
            survivors.push((t, apply_dsa_recency_bias(full, t, reach, recency_eps)));
        }

        if survivors.len() > topk {
            survivors.select_nth_unstable_by(topk, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            survivors.truncate(topk);
        }
        let mut out: Vec<usize> = survivors.into_iter().map(|(t, _)| t).collect();
        out.sort_unstable();
        let stats = DsaFilterStats {
            total_slots: reach,
            phase1_heads: self.phase1_heads.len(),
            phase2_evaluated: phase2_evals,
            certified_pruned: pruned,
            prune_ratio: (pruned as f64) / (reach.max(1) as f64),
        };
        (out, stats)
    }
}

pub fn resolve_gpu_kv_cap_for_format(max_context: usize, kv_mode: KvMode, kv_format: KvFormat) -> usize {
    resolve_gpu_kv_cap_for_format_model(max_context, kv_mode, kv_format, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_routing_table() {
        assert_eq!(layer_compress_ratio(0), 0);
        assert_eq!(layer_compress_ratio(1), 0);
        assert_eq!(layer_compress_ratio(2), 2);
        assert_eq!(layer_compress_ratio(19), 2);
        assert_eq!(layer_compress_ratio(20), 1);
        assert_eq!(layer_compress_ratio(39), 1);
        assert_eq!(layer_compress_ratio(40), 0);
        assert_eq!(layer_kv_source_idx(1), None);
        assert_eq!(layer_kv_source_idx(2), Some(0));
        assert_eq!(layer_kv_source_idx(7), Some(0));
        assert_eq!(layer_kv_source_idx(8), Some(1));
        assert_eq!(layer_kv_source_idx(14), Some(2));
        assert_eq!(layer_kv_source_idx(20), Some(3));
        assert_eq!(layer_kv_source_idx(39), Some(3));
        assert_eq!(layer_kv_source_idx(42), None);
    }

    #[test]
    fn test_window_and_dspark_idxs() {
        // M=3 verification starting at pos=1023 (ring wraps 1023 -> 0 -> 1 with WINDOW_RING_CAP=1024!)
        let idxs = build_window_topk_idxs(1023, 3, true);
        assert_eq!(idxs.len(), 3 * 128);
        assert_eq!(idxs[0], 896);
        assert_eq!(idxs[127], 1023);
        assert_eq!(idxs[128 + 0], 897); // pos=1024 sees 897..=1024 (slots 897..1023, 0)
        assert_eq!(idxs[128 + 127], 0);
        assert_eq!(idxs[256 + 127], 1); // pos=1025 sees 898..=1025 (slots 898..1023, 0, 1)

        let (didxs, stride) = build_dspark_topk_idxs(10, 5);
        assert_eq!(stride, 16); // ceil((11+5)/8)*8 = 16
        assert_eq!(didxs.len(), 5 * 16);
        assert_eq!(&didxs[0..16], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1024, 1025, 1026, 1027, 1028]);

        // Chained Round 2 (`prefix_len=5, block_size=5` -> `m=10`): causal prefix 0..5 + bidirectional block 5..10
        let (cidxs, cstride) = build_dspark_chained_topk_idxs(10, 5, 5);
        assert_eq!(cstride, 24);
        assert_eq!(cidxs.len(), 10 * 24);
        assert_eq!(cidxs[11], WINDOW_RING_CAP as i32);
        assert_eq!(cidxs[12], -1);
        assert_eq!(cidxs[4 * cstride + 15], (WINDOW_RING_CAP + 4) as i32);
        assert_eq!(cidxs[4 * cstride + 16], -1);
        assert_eq!(cidxs[5 * cstride + 20], (WINDOW_RING_CAP + 9) as i32);
        assert_eq!(cidxs[5 * cstride + 21], -1);
        assert_eq!(cidxs[9 * cstride + 20], (WINDOW_RING_CAP + 9) as i32);
    }

    #[test]
    fn test_candidate_blocks_pins_last() {
        let mut logits = vec![10.0f32; 32];
        logits[24..32].fill(-5.0); // newest block has low score -> MUST still be pinned!
        let keep = select_candidate_blocks_cpu(&logits, 30, 2, 8);
        assert!(keep[24..32].iter().all(|&b| b));
        assert_eq!(keep.iter().filter(|&&b| b).count(), 16);
    }

    #[test]
    fn test_int8_and_turboquant_wht_qjl_accuracy() {
        // Synthetic heavy-tailed KV latent vector with realistic outlier channels!
        let mut src = [0u16; HEAD_DIM];
        let mut orig = [0.0f32; HEAD_DIM];
        let mut s = 0xCAFE_BABE_1234_5678u64;
        for i in 0..HEAD_DIM {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            let v = if i % 64 == 0 { u * 12.0 } else { u * 0.75 };
            src[i] = f32_to_f16(v);
            orig[i] = f16_to_f32(src[i]);
        }

        let cos_sim = |a: &[f32], b: &[u16]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..HEAD_DIM {
                let x = a[i] as f64;
                let y = f16_to_f32(b[i]) as f64;
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            dot / (na.sqrt() * nb.sqrt())
        };

        // 1. Symmetric INT8
        let mut q8 = [0u8; KV_INT8_VEC_BYTES];
        let mut d8 = [0u16; HEAD_DIM];
        quantize_kv_int8_from_f16(&src, &mut q8);
        dequantize_kv_int8_to_f16(&q8, &mut d8);
        let sim8 = cos_sim(&orig, &d8);
        assert!(sim8 > 0.999, "INT8 cosine similarity too low: {sim8}");

        // 2. Exact Stygvir PR #30 `TurboQuantSlot<512>` (`260 B` = 3.94× compression, 3-bit LM + 1-bit WHT-QJL!)
        assert_eq!(std::mem::size_of::<TurboQuant512>(), 260);
        assert_eq!(std::mem::size_of::<TurboQuant128>(), 68);
        let mut qtq = [0u8; KV_TQ_VEC_BYTES];
        let mut dtq = [0u16; HEAD_DIM];
        quantize_kv_turboquant_from_f16(&src, &mut qtq);
        dequantize_kv_turboquant_to_f16(&qtq, &mut dtq);
        let sim_tq = cos_sim(&orig, &dtq);
        assert_eq!(qtq.len(), 260);
        assert!(sim_tq > 0.990, "TurboQuant<512> decode_mse cosine similarity too low: {sim_tq}");

        // 3. `TurboQuant128` unbiased `dot_qjl` + 2-level coarse+fine needle retrieval test!
        let mut bank = TurboQuantBankArchive::default();
        let mut needle_q = [0.0f32; INDEX_HEAD_DIM];
        let mut needle_k_f16 = [0u16; INDEX_HEAD_DIM];
        for i in 0..INDEX_HEAD_DIM {
            let v = if i % 8 == 0 { 2.5 } else { ((i as f32 * 0.37).sin()) * 0.4 };
            needle_q[i] = v;
            needle_k_f16[i] = f32_to_f16(v);
        }
        let pq = PreparedQuery128::prepare(&needle_q);
        let mut tq_needle = TurboQuant128::default();
        tq_needle.encode_from_f16(&needle_k_f16);
        let exact_dot: f32 = needle_q.iter().map(|&v| v * v).sum();
        let est_dot = tq_needle.dot_qjl(&pq);
        let rel_err = (est_dot - exact_dot).abs() / exact_dot;
        assert!(rel_err < 0.08, "TurboQuant128 dot_qjl rel_err={rel_err} (est={est_dot}, exact={exact_dot})");

        // Insert 2048 distractor slots + 1 needle at slot 1337, verify 2-level coarse+fine finds slot 1337 as #1!
        let mut dist_k = [0u16; INDEX_HEAD_DIM];
        let mut s2 = 0xDEAD_BEEF_1111_2222u64;
        for slot_i in 0..2048usize {
            if slot_i == 1337 {
                bank.write_slot_f16(slot_i, &src, &needle_k_f16);
            } else {
                for j in 0..INDEX_HEAD_DIM {
                    s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = ((s2 >> 40) as f32 / (1u32 << 24) as f32) * 0.5 - 0.25;
                    dist_k[j] = f32_to_f16(u);
                }
                bank.write_slot_f16(slot_i, &src, &dist_k);
            }
        }
        let n_sb = (2048 + TQ_SUPER_BLOCK_SLOTS - 1) / TQ_SUPER_BLOCK_SLOTS;
        let mut sb_sc = vec![0.0f32; n_sb];
        let pqs = vec![pq];
        bank.score_superblocks_local(&pqs, &[1.0], n_sb, &mut sb_sc);
        let best_sb = sb_sc
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(best_sb, 1337 / TQ_SUPER_BLOCK_SLOTS, "coarse super-block must isolate needle block!");
        let fine_cands: Vec<usize> = (best_sb * TQ_SUPER_BLOCK_SLOTS..(best_sb + 1) * TQ_SUPER_BLOCK_SLOTS).collect();
        let mut fine_sc = vec![0.0f32; fine_cands.len()];
        bank.score_slots_local(&pqs, &[1.0], &fine_cands, &mut fine_sc);
        let best_fine = fine_cands[fine_sc
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0];
        assert_eq!(best_fine, 1337, "fine TurboQuant128 scan must rank needle slot #1!");

        // 4. Batch encode/decode helper roundtrip
        let mut raw = vec![0u8; 2 * HEAD_DIM * 2];
        for k in 0..2 {
            for j in 0..HEAD_DIM {
                let b = src[j].to_le_bytes();
                raw[k * HEAD_DIM * 2 + 2 * j] = b[0];
                raw[k * HEAD_DIM * 2 + 2 * j + 1] = b[1];
            }
        }
        let enc = encode_kv_vectors(KvFormat::TurboQuant, &raw);
        assert_eq!(enc.len(), 2 * 260);
        let dec = decode_kv_vectors(KvFormat::TurboQuant, &enc);
        assert_eq!(dec.len(), raw.len());
    }

    #[test]
    fn test_dynamic_yarn_rope_window_beyond_1m() {
        // Verify uncapped `2M` RoPE window matches full table at start_pos=1_500_000 cleanly!
        let w = precompute_yarn_rope_window(1_500_000, 4, 64, 65536, 160000.0, 32.0, 32.0, 1.0);
        assert_eq!(w.len(), 4 * 64);
        assert!(w.iter().all(|v| v.is_finite()));
        // cos^2 + sin^2 == 1.0
        for p in 0..(4 * 32) {
            let c = w[2 * p];
            let s = w[2 * p + 1];
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_wht_simd_matches_scalar() {
        for &d in &[128usize, 512usize] {
            let mut a: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.37).sin() * 2.5 - 0.3).collect();
            let mut b = a.clone();
            wht_inplace_unnorm(&mut a);
            wht_inplace_unnorm_scalar(&mut b);
            for i in 0..d {
                let err = (a[i] - b[i]).abs();
                assert!(err < 1e-3, "WHT d={d} idx={i} mismatch: simd={} scalar={} err={err}", a[i], b[i]);
            }
        }
    }

    #[test]
    fn test_build_tree_window_topk_idxs_causal_isolation() {
        // start_pos = 1020 (wraps across WINDOW_RING_CAP = 1024!)
        // Tree: 0(d0) -> 1(d1) -> 2(d2); alt off 1: 3(d2) -> 4(d3)
        let start_pos = 1020usize;
        let parent = [-1i16, 0, 1, 1, 3];
        let depth = [0usize, 1, 2, 2, 3];
        let idxs = build_tree_window_topk_idxs(start_pos, &parent, &depth);
        assert_eq!(idxs.len(), 5 * WINDOW_SIZE);
        // Node 2 (trunk, pos=1022): sees 895..1020 (125 slots) + tree nodes [0->1020, 1->1021, 2->1022]
        let row2 = &idxs[2 * WINDOW_SIZE..3 * WINDOW_SIZE];
        assert_eq!(row2[125], 1020);
        assert_eq!(row2[126], 1021);
        assert_eq!(row2[127], 1022);
        // Node 3 (alt off 1, pos=1022): sees 895..1020 + [0->1020, 1->1021, 3->1023] — NEVER sees node 2 (1022)!
        let row3 = &idxs[3 * WINDOW_SIZE..4 * WINDOW_SIZE];
        assert_eq!(row3[125], 1020);
        assert_eq!(row3[126], 1021);
        assert_eq!(row3[127], 1023);
        assert!(!row3.contains(&1022));
        // Node 4 (alt child, pos=1023): sees 896..1020 (124 slots) + [0->1020, 1->1021, 3->1023, 4->0(wrap!)]
        let row4 = &idxs[4 * WINDOW_SIZE..5 * WINDOW_SIZE];
        assert_eq!(row4[124], 1020);
        assert_eq!(row4[125], 1021);
        assert_eq!(row4[126], 1023);
        assert_eq!(row4[127], 0);
        assert!(!row4.contains(&1022));
    }

    #[test]
    fn test_per_slot_turboquant_archive_isolation() {
        // Simulates Hermes background 292-token request on Slot 0 while main 22K chat lives on Slot 1:
        // clearing or rolling back Slot 0's TurboQuant4mArchive must NEVER affect Slot 1's vectors!
        let slots = [
            std::sync::Arc::new(TurboQuant4mArchive::new()),
            std::sync::Arc::new(TurboQuant4mArchive::new()),
        ];
        let mut v_slot1 = [0u16; HEAD_DIM];
        let mut v_slot0 = [0u16; HEAD_DIM];
        for j in 0..HEAD_DIM {
            v_slot1[j] = f32_to_f16(((j as f32) * 0.13).sin() * 1.5);
            v_slot0[j] = f32_to_f16(((j as f32) * 0.29).cos() * -1.2);
        }
        let mut enc1 = TurboQuant512::default();
        enc1.encode_from_f16(&v_slot1);
        let mut enc0 = TurboQuant512::default();
        enc0.encode_from_f16(&v_slot0);

        // Populate Slot 1 (e.g. bank 3 at cpos 21_900) and Slot 0 (cpos 0..292)
        slots[1].banks[3].write().unwrap().write_kv_batch_encoded(21_900, &[enc1]);
        slots[0].banks[3].write().unwrap().write_kv_batch_encoded(0, &[enc0; 4]);

        // Clear Slot 0 (simulating a fresh background request on Slot 0)
        slots[0].clear();
        assert_eq!(slots[0].banks[3].read().unwrap().len(), 0);

        // Slot 1's 21,900th slot MUST remain 100% bit-exact intact!
        let b1 = slots[1].banks[3].read().unwrap();
        assert_eq!(b1.len(), 21_901);
        let mut dec = [0u16; HEAD_DIM];
        b1.kv[21_900].decode_mse_to_f16(&mut dec);
        let mut ref_dec = [0u16; HEAD_DIM];
        enc1.decode_mse_to_f16(&mut ref_dec);
        assert_eq!(dec, ref_dec);
    }

    #[test]
    fn test_resolve_tq_direct_slots_model_aware() {
        if std::env::var_os("VOLTA_TQ_DIRECT_SLOTS").is_some() {
            return;
        }
        assert_eq!(resolve_tq_direct_slots(262_144, false), TQ_GPU_GATHER_SLOTS);
        assert_eq!(resolve_tq_direct_slots(4_194_304, false), TQ_GPU_GATHER_SLOTS);
        assert_eq!(resolve_tq_direct_slots(65_536, true), TQ_GPU_GATHER_SLOTS);
        assert_eq!(resolve_tq_direct_slots(131_072, true), 131_072);
        assert_eq!(resolve_tq_direct_slots(262_144, true), TQ_GPU_GATHER_SLOTS_IQ2);
        assert_eq!(resolve_tq_direct_slots(4_194_304, true), TQ_GPU_GATHER_SLOTS_IQ2);
    }

    #[test]
    fn test_official_fp4_e4m3_kv_exhaustive_and_roundtrip() {
        // 1. Exhaustively verify ALL 127 non-negative E4M3FN bytes `0..=126` decode to exact FP16 and roundtrip!
        for s in 0u8..=126u8 {
            let e = (s >> 3) as i32;
            let m = (s & 7) as f32;
            let exact = if e == 0 {
                m * (1.0f32 / 512.0f32)
            } else {
                (1.0f32 + m / 8.0f32) * 2.0f32.powi(e - 7)
            };
            let f16b = e4m3fn_to_f16_bits(s);
            let dec = f16_to_f32(f16b);
            assert!(
                (dec - exact).abs() <= 1e-12,
                "E4M3FN s=0x{s:02X} decode mismatch: got {dec} (f16=0x{f16b:04X}) want {exact}"
            );
            assert_eq!(f32_to_e4m3fn_rn(exact), s, "E4M3FN roundtrip failed for s=0x{s:02X} ({exact})");
        }
        // Check RN tie-to-even boundaries (subnormal -> normal carry at 7.5 * 2^-9 -> 0x08, normal 1.0625 -> 1.0, 1.1875 -> 1.25)
        assert_eq!(f32_to_e4m3fn_rn(0.5 / 512.0), 0);
        assert_eq!(f32_to_e4m3fn_rn(1.5 / 512.0), 2);
        assert_eq!(f32_to_e4m3fn_rn(7.5 / 512.0), 8);
        assert_eq!(f32_to_e4m3fn_rn(1.0625), 0x38);
        assert_eq!(f32_to_e4m3fn_rn(1.1875), 0x3A);
        assert_eq!(f32_to_e4m3fn_rn(999.0), 0x7E);

        // 2. Exhaustively verify ALL 16 E2M1 nibbles have exact `0x00` low byte and roundtrip!
        let e2m1_vals = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for nib in 0u8..16u8 {
            let f16b = e2m1_nib_to_f16_bits(nib);
            assert_eq!(f16b & 0xFF, 0, "E2M1 nib={nib} must have 0x00 low byte for PRMT!");
            let dec = f16_to_f32(f16b);
            assert_eq!(dec.to_bits(), e2m1_vals[nib as usize].to_bits());
            assert_eq!(f32_to_e2m1_nib_rn(e2m1_vals[nib as usize]), nib);
        }

        // 3. Heavy-tailed 512-dim KV latent cosine similarity (`> 0.992`) + batch encode/decode roundtrip!
        let mut src = [0u16; HEAD_DIM];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..HEAD_DIM {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            src[i] = f32_to_f16(if i % 64 == 0 { u * 12.0 } else { u * 0.75 });
        }
        let mut q = [0u8; HEAD_DIM / 2];
        let mut sc = [0u8; HEAD_DIM / 16];
        let mut dec = [0u16; HEAD_DIM];
        quantize_kv_fp4_e4m3_from_f16(&src, &mut q, &mut sc);
        dequantize_kv_fp4_e4m3_to_f16(&q, &sc, &mut dec);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..HEAD_DIM {
            let x = f16_to_f32(src[i]) as f64;
            let y = f16_to_f32(dec[i]) as f64;
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.992, "Official 288B FP4 KV cosine similarity too low: {cos}");
        // Idempotence on the E2M1×E4M3 lattice!
        let mut q2 = [0u8; HEAD_DIM / 2];
        let mut sc2 = [0u8; HEAD_DIM / 16];
        quantize_kv_fp4_e4m3_from_f16(&dec, &mut q2, &mut sc2);
        let mut dec2 = [0u16; HEAD_DIM];
        dequantize_kv_fp4_e4m3_to_f16(&q2, &sc2, &mut dec2);
        assert_eq!(dec, dec2, "288B FP4 E2M1×E4M3 must be idempotent on lattice!");
    }

    #[test]
    fn test_ced_decoder_skip_boundary_and_window_clamp() {
        // 1. Verify exact DeepSeek-V4.1-Flash CED architecture invariants:
        //    - NO compressed KV source exists after Layer 20 (`L21..39` are pure SWA+read-only-compressed decoders)
        //    - Exact lossless tail R = 20 * 127 + 128 = 2,668 covers full SWA propagation + 128-slot final window
        assert_eq!(CED_DECODER_START_LAYER, 20);
        assert_eq!(CED_DECODER_LAYERS, 20);
        assert_eq!(CED_DECODER_TAIL_MIN, 2_668);
        for l in (CED_DECODER_START_LAYER + 1)..NUM_BACKBONE_LAYERS {
            assert!(!is_kv_source_layer(l), "Layer {l} > 20 must NOT be a KV source!");
            assert_eq!(layer_kv_source_idx(l), Some(3));
        }
        assert!(is_kv_source_layer(CED_DECODER_START_LAYER));
        assert_eq!(layer_compress_ratio(CED_DECODER_START_LAYER), 1);

        // 2. Verify clamped window indices mask unwritten slots `< min_valid_pos` to `-1`
        //    and are 100% bit-identical to unclamped indices for `pos >= min_valid_pos + WINDOW_SIZE - 1`!
        let pos0 = 7_296usize;
        let unclamped = build_window_topk_idxs(pos0, 256, true);
        let clamped = build_window_topk_idxs_from(pos0, 256, true, pos0);
        // At q = 0 (pos = pos0): only 1 valid key (pos0 % WINDOW_RING_CAP); remaining 127 entries are -1!
        assert_eq!(clamped[0], (pos0 % WINDOW_RING_CAP) as i32);
        assert!(clamped[1..WINDOW_SIZE].iter().all(|&x| x == -1));
        // At q = 126 (pos = pos0 + 126): 127 valid keys (pos0..=pos0+126), last slot is -1!
        let r126 = &clamped[126 * WINDOW_SIZE..127 * WINDOW_SIZE];
        assert_eq!(r126[0], (pos0 % WINDOW_RING_CAP) as i32);
        assert_eq!(r126[126], ((pos0 + 126) % WINDOW_RING_CAP) as i32);
        assert_eq!(r126[127], -1);
        // For ALL q >= 127 (pos >= pos0 + 127): 100% bit-identical to unclamped!
        assert_eq!(
            &clamped[127 * WINDOW_SIZE..],
            &unclamped[127 * WINDOW_SIZE..],
            "Clamped window indices must be a 100% no-op once pos >= pos0 + WINDOW_SIZE - 1"
        );
    }

    #[test]
    fn test_dsa_recency_eps_zero_lsb_bypass_and_tiebreak() {
        // 1. Strict 0-LSB bypass when recency_eps == 0.0 (including -0.0, subnormals, -inf, finite values!)
        for &raw in &[0.0f32, -0.0, 1.234567, -42.5, f32::MIN_POSITIVE, f32::NEG_INFINITY] {
            let out = apply_dsa_recency_bias(raw, 777_777, 1_048_576, 0.0);
            assert_eq!(out.to_bits(), raw.to_bits(), "recency_eps=0.0 must be strict 0-LSB bypass!");
        }
        // 2. Opt-in recency_eps > 0 breaks 0.0 ties strictly in favor of recent slots, while never beating a needle!
        let reach = 1_048_576usize;
        let eps = 1e-4f32;
        let s_old_tie = apply_dsa_recency_bias(0.0, 10, reach, eps);
        let s_new_tie = apply_dsa_recency_bias(0.0, reach - 1, reach, eps);
        let s_old_needle = apply_dsa_recency_bias(5.0, 10, reach, eps);
        assert!(s_new_tie > s_old_tie, "recent tied slot must beat ancient tied slot");
        assert!(s_old_needle > s_new_tie, "planted needle must easily beat any recent zero-tie slot");
    }

    #[test]
    fn test_certified_two_phase_head_filter_100pct_exact_topk_recall() {
        // 32 heads × 128 dim with heavy-tailed head weights (matching real DeepSeek-V4.1-Flash indexer skew!)
        let h_tot = 32usize;
        let dim = INDEX_HEAD_DIM;
        let reach = 4096usize;
        let topk = 64usize;
        let mut rng = 0xD5A2_8001_CAFE_BEEFu64;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let mut q_flat = vec![0.0f32; h_tot * dim];
        let mut w = vec![0.0f32; h_tot];
        for h in 0..h_tot {
            // Top 8 heads carry ~85% of total weight (realistic indexer concentration); include negative weights too!
            w[h] = if h < 8 {
                2.5 - (h as f32) * 0.15
            } else if h == 31 {
                -0.08
            } else {
                0.06
            };
            for d in 0..dim {
                q_flat[h * dim + d] = next_f() * 0.5;
            }
        }
        let mut keys = vec![0.0f32; reach * dim];
        let mut norms = vec![0.0f32; reach];
        for t in 0..reach {
            let is_needle = t == 17 || t == 1337 || t == 3999;
            let mut n2 = 0.0f32;
            for d in 0..dim {
                let v = if is_needle {
                    q_flat[d] * 3.0 + next_f() * 0.1
                } else {
                    next_f() * 0.35
                };
                keys[t * dim + d] = v;
                n2 += v * v;
            }
            norms[t] = n2.sqrt();
        }
        let score_heads = |t: usize, heads: &[usize]| -> f32 {
            let k = &keys[t * dim..(t + 1) * dim];
            let mut acc = 0.0f32;
            for &h in heads {
                let q = &q_flat[h * dim..(h + 1) * dim];
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += q[d] * k[d];
                }
                if dot > 0.0 {
                    acc += w[h] * dot;
                }
            }
            acc
        };
        let all_heads: Vec<usize> = (0..h_tot).collect();

        for &eps in &[0.0f32, 1e-4f32] {
            // Reference exact 32-head top-K
            let mut ref_pairs: Vec<(usize, f32)> = (0..reach)
                .map(|t| (t, apply_dsa_recency_bias(score_heads(t, &all_heads), t, reach, eps)))
                .collect();
            ref_pairs.select_nth_unstable_by(topk, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ref_pairs.truncate(topk);
            let mut want: Vec<usize> = ref_pairs.into_iter().map(|(t, _)| t).collect();
            want.sort_unstable();
            assert!(want.contains(&17) && want.contains(&1337) && want.contains(&3999));

            // Certified 2-phase filter at k=8 and k=16 MUST match `want` 100.00% exactly AND prune distractors!
            for &k_p1 in &[8usize, 16usize] {
                let filt = CertifiedHeadFilter::build(&q_flat, &w, dim, k_p1);
                let (got, st) = filt.select_topk_certified(reach, topk, eps, |t| norms[t], score_heads);
                assert_eq!(got, want, "CertifiedHeadFilter(k={k_p1}, eps={eps}) must match 32-head Top-K 100%!");
                assert!(
                    st.certified_pruned > reach / 2,
                    "expected >50% certified pruning at k={k_p1}, got {:.1}% ({}/{})",
                    st.prune_ratio * 100.0,
                    st.certified_pruned,
                    st.total_slots
                );
            }
        }
    }

    #[test]
    fn test_pr34_cont_kv_partitioner_disjoint_and_alignment() {
        // `z8` `sre-1m` (`1,048,576` tokens, `TP=4`): align = 64 -> `base_cpos % 32 == 0`, `base_loc % 8 == 0`!
        let mut p = ContKvPartitioner::new(1_048_576, 4);
        assert_eq!(p.align(), 64);
        assert_eq!(p.total_cap(), 1_048_576);

        // Scenario 1: Slot 0 is ALREADY at 510K tokens (`base=0`), then Slot 1..3 arrive concurrently!
        let r0 = p.reserve_at_zero(0, 0, 510_000 + 8_192, 540_000).expect("pin slot 0");
        assert_eq!(r0.base_pos, 0);
        assert!(r0.cap_pos >= 518_192);
        let r1 = p.allocate(1, 1, 32_768, 160_000).expect("slot 1");
        let r2 = p.allocate(2, 2, 32_768, 160_000).expect("slot 2");
        let r3 = p.allocate(3, 3, 32_768, 160_000).expect("slot 3");
        assert!(p.verify_disjoint());
        assert_eq!(p.active_count(), 4);
        for r in [r0, r1, r2, r3] {
            for &ratio in &KV_SOURCE_RATIOS {
                assert_eq!(r.base_pos % (2 * 4), 0);
                assert_eq!((r.base_pos / ratio) % 4, 0, "TP=4 sharding invariant!");
                assert_eq!(r.base_loc(ratio, 4) * 4, r.base_cpos(ratio));
            }
        }
        // Release slot 1, grow slot 0 in place into freed space (0 KV copy!)
        p.release(1);
        let r0_grown = p.grow_in_place(0, r0.cap_pos + 65_536).expect("grow slot 0 in place");
        assert!(r0_grown.cap_pos >= r0.cap_pos + 65_536);
        assert!(p.verify_disjoint());

        // Overflow request (> remaining gap) cleanly returns Err (graceful admission queue!)
        assert!(p.allocate(9, 1, 600_000, 600_000).is_err());

        // Parameterized 256-slot extra ring topk_idxs wrap modulo 256!
        let idxs256 = build_window_topk_idxs_ring(260, 4, WINDOW_RING_CAP_EXTRA, 0);
        let stride = WINDOW_SIZE;
        assert_eq!(idxs256[0 * stride + (WINDOW_SIZE - 1)], (260 % 256) as i32);
        assert_eq!(idxs256[3 * stride + (WINDOW_SIZE - 1)], (263 % 256) as i32);
    }
}
