use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use dyalith_runtime::multi_volta::{
    AllReduceHub, ColdCoopController, ColdCoopMode, DEFAULT_PROMO_CHUNK_KIB, Ds4KernelBank,
    EXP_IQ2_STRIDE, EXP_IQ2_W_BYTES, EXP_PACKED_STRIDE, EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES,
    EXP_W2_BYTES, Expert2BitLayout, Expert2BitLayoutPackExt, ExpertKey, GpuResidentArMesh, LruExpertTable,
    NumaExpertStore, NumaExpertStore2Bit, P2pMesh, PreemptibleStagingRing, VramArena, VramExpertPool,
    VramExpertPool2Bit, pin_thread_for_gpu, pin_thread_for_gpu_promo,
};
use dyalith_config::maya_config::{
    ENGRAM_RAM_GIB, KvFormat, KvMode, MAYA_IQ2_ENGRAM_RAM_GIB, read_host_ram_info,
    resolve_dspark_q2_enabled, resolve_dspark_vram_experts_schedule, static_arena_exact_bytes,
};
use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
use dyalith_exact_moe::exact_moe::BinnedAcc16;
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_kv::kv_store::{
    CONT_BATCH_MAX_SLOTS, Fp16BlockKvStore, KvSlotSnapshot, NUM_BACKBONE_LAYERS, NUM_MTP_LAYERS,
    TurboQuant4mArchive, WINDOW_SIZE, resolve_cert_gpu_indexer_enabled,
    resolve_gpu_kv_cap_for_format_model,
};
use dyalith_sampling::sampling::{
    AblationVector, FocusSteerVectors, TokenRecyclingDrafter, TreeCalibrator, resolve_tree_spec_flags,
};
use dyalith_sampling::univer_caltree::{
    AsyncDsparkPrefireTracker, CaDDTreeCostModel, CalTreeLrCalibrator,
    resolve_async_dspark_enabled, resolve_caddtree_enabled, resolve_caltree_enabled,
    resolve_cont_batch_dspark_enabled, resolve_pctree_enabled, resolve_univer_enabled,
};
use dyalith_formats::safetensors::SafeTensorsSet;
use dyalith_spec::mtp_draft::PrunedDraftVocab;
use dyalith_spec::zero_entropy_spec::MarginProtection;

use super::constants::{
    ds4_vocab_shard, DSPARK_BLOCK, DSPARK_EXPERTS, EXACT_MOE_MAX_M, GATE_SEM_SYSMEM_OFF,
    HIDDEN_DIM, MOE_INTER, N_ROUTED_EXPERTS, PF_MAX_C, VOCAB_SIZE,
};
use super::planners::resolve_effective_pf_max_c;
use super::scratch::{PrefillBufGpu, ScratchGpu, TqShardedIndexGpu};
use super::turbo_spec::{Ds4TurboFlags, build_ds4_pruned_draft_vocab};
use super::weight_loader::{
    CmdList, DSparkMtpGpu, LayerWeightsGpu, alloc_up, load_bf16_rows, load_block_weights, load_dspark_mtp,
};

mod collectives;
mod kv_brain;
mod dispatch;
mod block_fwd;
mod tq_gather;
mod prefill;
mod backbone_dspark;

// ============================================================================
// Per-Rank Bare-Metal Worker Context
// ============================================================================

#[derive(Default, Clone, Copy)]
pub(super) struct DecodeProf {
    pub(super) enabled: bool,
    pub(super) attn_comp_us: f64,
    pub(super) attn_ar_us: f64,
    pub(super) moe_gate_us: f64,
    pub(super) moe_prep_us: f64,
    pub(super) moe_gpu_only_us: f64,
    pub(super) moe_cpu_cold_us: f64,
    pub(super) moe_promo_us: f64,
    pub(super) moe_gpu_tail_us: f64,
    pub(super) moe_ar_us: f64,
    pub(super) moe_ar_wait_gpu_us: f64,
    pub(super) moe_ar_wait_cpu_us: f64,
    pub(super) moe_ar_xfer_us: f64,
    pub(super) moe_rank_wait_us: [f64; 4],
    pub(super) moe_laggard_gpu: [u64; 4],
    pub(super) moe_laggard_cpu: [u64; 4],
    pub(super) moe_gpu_only_cnt: u64,
    pub(super) moe_cpu_cnt: u64,
    pub(super) moe_launches: u64,
    pub(super) draft_mtp_us: f64,
    pub(super) draft_head_us: f64,
    pub(super) draft_markov_us: f64,
    pub(super) dspark_r_steps: [u64; 3],
    pub(super) dspark_r_acc: [u64; 3],
    /// Exact `T(M)` decode verify step latency (`M ∈ 1..=16`) & per-draft-slot acceptance `acc_slot[0..5]`!
    pub(super) step_us_by_m: [f64; 17],
    pub(super) step_cnt_by_m: [u64; 17],
    pub(super) acc_slot_hits: [u64; 5],
    pub(super) acc_slot_trials: [u64; 5],
    pub(super) tree_steps: u64,
    pub(super) tree_nodes_sum: u64,
    pub(super) tree_acc_sum: u64,
    pub(super) tree_branch_wins: u64,
    pub(super) tree_leaf_wins: u64,
    pub(super) sam_hits: u64,
    pub(super) recycle_tree_wins: u64,
    pub(super) recycle_chain_hits: u64,
}

impl DecodeProf {
    pub(super) fn reset(&mut self) {
        let en = self.enabled;
        *self = Self::default();
        self.enabled = en;
    }
}

/// Unified VRAM expert pool wrapper:
/// - `Legacy`: `Maya-S` `IQ2_XXS` (100% UNTOUCHED!) and legacy `VOLTA_EXACT_MOE=0` raw MXFP4.
/// - `Exact2Bit`: PR #24 `2-bit {base, base+1, base+2}` zeroed-rare pool (`TP=4` `576` or `EP=4` `2304`).
pub(super) enum ExpertPoolKind {
    Legacy(VramExpertPool),
    Exact2Bit(VramExpertPool2Bit),
}

impl ExpertPoolKind {
    #[inline]
    pub(super) fn lru(&self) -> &LruExpertTable {
        match self {
            Self::Legacy(p) => &p.lru,
            Self::Exact2Bit(p) => &p.lru,
        }
    }

    #[inline]
    pub(super) fn lru_mut(&mut self) -> &mut LruExpertTable {
        match self {
            Self::Legacy(p) => &mut p.lru,
            Self::Exact2Bit(p) => &mut p.lru,
        }
    }

    #[inline]
    fn stream_slot(&self, buf_idx: usize) -> u32 {
        match self {
            Self::Legacy(p) => p.stream_slot(buf_idx),
            Self::Exact2Bit(p) => p.stream_slot(buf_idx),
        }
    }

    #[inline]
    pub(super) fn is_2bit(&self) -> bool {
        matches!(self, Self::Exact2Bit(_))
    }

    #[inline]
    fn as_legacy(&self) -> &VramExpertPool {
        match self {
            Self::Legacy(p) => p,
            Self::Exact2Bit(_) => panic!("expected Legacy VramExpertPool"),
        }
    }

    #[inline]
    fn as_legacy_mut(&mut self) -> &mut VramExpertPool {
        match self {
            Self::Legacy(p) => p,
            Self::Exact2Bit(_) => panic!("expected Legacy VramExpertPool"),
        }
    }

    #[inline]
    fn as_2bit(&self) -> &VramExpertPool2Bit {
        match self {
            Self::Exact2Bit(p) => p,
            Self::Legacy(_) => panic!("expected Exact2Bit VramExpertPool2Bit"),
        }
    }

    #[inline]
    fn as_2bit_mut(&mut self) -> &mut VramExpertPool2Bit {
        match self {
            Self::Exact2Bit(p) => p,
            Self::Legacy(_) => panic!("expected Exact2Bit VramExpertPool2Bit"),
        }
    }
}

/// RAII guard marking a NUMA socket's CPU cold-MoE burst active on [`AllReduceHub`] so background
/// `256 KiB` SLRU promotion packs & `COPY2` DMA kicks immediately yield DDR4 bandwidth!
pub(super) struct SocketCpuMoeGuard<'a> {
    pub(super) hub: &'a AllReduceHub,
    node: usize,
}

impl<'a> SocketCpuMoeGuard<'a> {
    #[inline]
    fn enter(hub: &'a AllReduceHub, node: usize) -> Self {
        hub.enter_socket_cpu_moe(node);
        Self { hub, node }
    }
}

impl Drop for SocketCpuMoeGuard<'_> {
    fn drop(&mut self) {
        self.hub.leave_socket_cpu_moe(self.node);
    }
}

/// Owned RAII guard for scoped background CPU cold-MoE threads (`forward_prefill_superchunk`).
pub(super) struct OwnedSocketCpuMoeGuard {
    pub(super) hub: Arc<AllReduceHub>,
    node: usize,
}

impl OwnedSocketCpuMoeGuard {
    #[inline]
    fn enter(hub: Arc<AllReduceHub>, node: usize) -> Self {
        hub.enter_socket_cpu_moe(node);
        Self { hub, node }
    }
}

impl Drop for OwnedSocketCpuMoeGuard {
    fn drop(&mut self) {
        self.hub.leave_socket_cpu_moe(self.node);
    }
}

/// Zero-stall background SLRU promotion & StagingRing staging packer (runs on the rank's dedicated
/// physical core `{1, 3, 25, 27}`, `0.0%` idle CPU via spin-then-park, `0.00 ms` GPU rank / `Attn(ar)` stall!).
struct PromoPackShared {
    /// `0 = Idle`, `1 = Packing`, `2 = ReadyForDma`
    state: AtomicU8,
    req_layer: AtomicUsize,
    req_eid: AtomicUsize,
    req_vram_slot: AtomicUsize,
    req_to_pref: AtomicBool,
    parked: AtomicBool,
    has_err: AtomicBool,
    pub(super) shutdown: AtomicBool,
    /// Shared per-socket CPU cold-MoE active counter: packer yields DDR4 cleanly during cold bursts!
    cpu_moe_active: Arc<AtomicUsize>,
    mu: Mutex<()>,
    cv: Condvar,
    err: Mutex<Option<String>>,
}

struct AsyncPromoPacker {
    shared: Arc<PromoPackShared>,
    handle: Option<thread::JoinHandle<()>>,
}

impl AsyncPromoPacker {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        gpu_id: usize,
        is_iq2: bool,
        stg2_ptr: usize,
        stg2_len: usize,
        stg_pref_ptr: usize,
        stg_pref_len: usize,
        numa_store: Option<Arc<NumaExpertStore>>,
        numa_store_2bit: Option<Arc<NumaExpertStore2Bit>>,
        pool_2bit_meta: Option<(u64, u64, Expert2BitLayout)>, // (ro_va, all_rb_va, layout)
        weights: Arc<SafeTensorsSet>,
        cpu_moe_active: Arc<AtomicUsize>,
    ) -> Self {
        let shared = Arc::new(PromoPackShared {
            state: AtomicU8::new(0),
            req_layer: AtomicUsize::new(0),
            req_eid: AtomicUsize::new(0),
            req_vram_slot: AtomicUsize::new(0),
            req_to_pref: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            has_err: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            cpu_moe_active,
            mu: Mutex::new(()),
            cv: Condvar::new(),
            err: Mutex::new(None),
        });
        let st = Arc::clone(&shared);
        let handle = thread::spawn(move || {
            pin_thread_for_gpu_promo(gpu_id);
            loop {
                {
                    let mut g = st.mu.lock().unwrap();
                    st.parked.store(true, Ordering::SeqCst);
                    while st.state.load(Ordering::SeqCst) != 1 && !st.shutdown.load(Ordering::SeqCst) {
                        g = st.cv.wait(g).unwrap();
                    }
                    st.parked.store(false, Ordering::SeqCst);
                    if st.shutdown.load(Ordering::SeqCst) && st.state.load(Ordering::SeqCst) != 1 {
                        break;
                    }
                }
                if st.state.load(Ordering::Acquire) == 1 {
                    // PR #30 Pillar 4: Yield DDR4 briefly while AVX-512 CPU cold-MoE is saturating this socket
                    // (capped at `20 × 50 µs = 1 ms` so SLRU promotions NEVER starve!).
                    for _ in 0..20 {
                        if st.cpu_moe_active.load(Ordering::Acquire) == 0
                            || st.shutdown.load(Ordering::Relaxed)
                        {
                            break;
                        }
                        thread::sleep(Duration::from_micros(50));
                    }
                    let layer = st.req_layer.load(Ordering::Relaxed);
                    let eid = st.req_eid.load(Ordering::Relaxed) as u16;
                    let vram_slot = st.req_vram_slot.load(Ordering::Relaxed) as u32;
                    let to_pref = st.req_to_pref.load(Ordering::Relaxed);
                    let (dst_ptr, dst_len) = if to_pref && stg_pref_ptr != 0 {
                        (stg_pref_ptr, stg_pref_len)
                    } else {
                        (stg2_ptr, stg2_len)
                    };
                    let stg = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
                    let res: Result<(), String> = (|| {
                        if let (Some(ref ns2), Some((ro_va, all_rb_va, l))) = (&numa_store_2bit, pool_2bit_meta) {
                            let src = ns2
                                .slot_bytes(layer, eid)
                                .ok_or_else(|| format!("NumaExpertStore2Bit missing (L{layer}, E{eid})"))?;
                            l.pack_slot_to_hmma16_staging(stg, src);
                            let ro_base = ro_va + (vram_slot as u64) * (l.ro_slot_bytes as u64);
                            let ro1_va = ro_base;
                            let ro3_va = ro_base + (l.off_ro3 - l.off_ro1) as u64;
                            let ro2_va = ro_base + (l.off_ro2 - l.off_ro1) as u64;
                            let sp = ns2.rare_span(layer, eid).unwrap_or([0; 6]);
                            let rb1_va = all_rb_va + (sp[0] as u64) * 24;
                            let rb3_va = all_rb_va + (sp[2] as u64) * 24;
                            let rb2_va = all_rb_va + (sp[4] as u64) * 24;
                            let base_packed = ns2.base_packed(layer, eid).unwrap_or(120 | (120 << 8) | (120 << 16));
                            let m = &mut stg[l.off_meta64..l.off_meta64 + 64];
                            m.fill(0);
                            m[0..8].copy_from_slice(&ro1_va.to_le_bytes());
                            m[8..16].copy_from_slice(&rb1_va.to_le_bytes());
                            m[16..24].copy_from_slice(&ro3_va.to_le_bytes());
                            m[24..32].copy_from_slice(&rb3_va.to_le_bytes());
                            m[32..40].copy_from_slice(&ro2_va.to_le_bytes());
                            m[40..48].copy_from_slice(&rb2_va.to_le_bytes());
                            m[48..52].copy_from_slice(&base_packed.to_le_bytes());
                            return Ok(());
                        }
                        if let Some(ref ns) = numa_store {
                            if let Some(packed) = ns.packed_bytes(layer, eid) {
                                if is_iq2 {
                                    for m in 0..3usize {
                                        let o = m * EXP_IQ2_W_BYTES;
                                        dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(
                                            &packed[o..o + EXP_IQ2_W_BYTES],
                                            &mut stg[o..o + EXP_IQ2_W_BYTES],
                                        );
                                    }
                                } else {
                                    dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[..packed.len()], packed);
                                }
                                return Ok(());
                            }
                        }
                        let pfx = format!("layers.{layer}.ffn.experts.{eid}");
                        if is_iq2 {
                            let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
                            let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
                            let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
                            dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(w1, &mut stg[0..EXP_IQ2_W_BYTES]);
                            dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(w3, &mut stg[EXP_IQ2_W_BYTES..2 * EXP_IQ2_W_BYTES]);
                            dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(w2, &mut stg[2 * EXP_IQ2_W_BYTES..3 * EXP_IQ2_W_BYTES]);
                        } else {
                            let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
                            let s1 = weights.bytes(&format!("{pfx}.w1.scale"))?.1;
                            let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
                            let s3 = weights.bytes(&format!("{pfx}.w3.scale"))?.1;
                            let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
                            let s2 = weights.bytes(&format!("{pfx}.w2.scale"))?.1;
                            let mut off = 0usize;
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[off..off + EXP_W1_BYTES], w1); off += EXP_W1_BYTES;
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[off..off + EXP_S1_BYTES], s1); off += EXP_S1_BYTES;
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[off..off + EXP_W1_BYTES], w3); off += EXP_W1_BYTES;
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[off..off + EXP_S1_BYTES], s3); off += EXP_S1_BYTES;
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[off..off + EXP_W2_BYTES], w2); off += EXP_W2_BYTES;
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(&mut stg[off..off + EXP_S2_BYTES], s2);
                        }
                        Ok(())
                    })();
                    if let Err(e) = res {
                        *st.err.lock().unwrap() = Some(e);
                        st.has_err.store(true, Ordering::Release);
                    }
                    st.state.store(2, Ordering::Release);
                }
            }
        });
        Self { shared, handle: Some(handle) }
    }

    #[inline]
    fn is_idle(&self) -> bool {
        self.shared.state.load(Ordering::Acquire) == 0
    }

    #[inline]
    fn submit(&self, layer: usize, eid: u16, vram_slot: u32, to_pref: bool) {
        debug_assert_eq!(self.shared.state.load(Ordering::Acquire), 0);
        self.shared.req_layer.store(layer, Ordering::Relaxed);
        self.shared.req_eid.store(eid as usize, Ordering::Relaxed);
        self.shared.req_vram_slot.store(vram_slot as usize, Ordering::Relaxed);
        self.shared.req_to_pref.store(to_pref, Ordering::Relaxed);
        self.shared.state.store(1, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_one();
        }
    }

    #[inline]
    fn poll_done(&self) -> Result<bool, String> {
        if self.shared.state.load(Ordering::Acquire) != 2 {
            return Ok(false);
        }
        let err = if self.shared.has_err.swap(false, Ordering::AcqRel) {
            self.shared.err.lock().unwrap().take()
        } else {
            None
        };
        self.shared.state.store(0, Ordering::Release);
        if let Some(e) = err {
            return Err(e);
        }
        Ok(true)
    }

    fn wait_done(&self) -> Result<(), String> {
        while self.shared.state.load(Ordering::Acquire) == 1 {
            std::hint::spin_loop();
        }
        let _ = self.poll_done()?;
        Ok(())
    }
}

impl Drop for AsyncPromoPacker {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub(super) enum PendingPromo {
    /// Background `AsyncPromoPacker` is copying/repacking `(key)` into `stg2_id` (`0.00 ms` GPU rank stall!).
    Packing { key: ExpertKey, slot: u32 },
    /// Staging buffer is packed and ready to kick paced chunk `next_chunk` (`<= 256 KiB`) as soon as
    /// CPU cold-MoE is idle on this NUMA socket (or max yield cap is reached).
    ReadyToDma { key: ExpertKey, slot: u32, next_chunk: usize },
    /// Non-blocking `COPY2` DMA (`0xC3B5`) is transferring chunk `next_chunk - 1` of `stg2_id -> VRAM[slot]`.
    Dma { key: ExpertKey, slot: u32, sem: u32, next_chunk: usize },
}

/// Active non-blocking `PreemptibleStagingRing` prefetch state (`<= 1 MB` chunks, strictly isolated from SLRU!).
pub(super) enum ActiveStagingDma {
    Packing {
        ring_idx: usize,
        vram_slot: u32,
        key: ExpertKey,
        deadline_layer: u16,
    },
    ChunkDma {
        ring_idx: usize,
        vram_slot: u32,
        key: ExpertKey,
        deadline_layer: u16,
        chunk_idx: usize,
        sem: u32,
        completes_slice: bool,
        is_full_batch: bool,
    },
}

#[derive(Default, Clone)]
pub(super) struct PrefetchProf {
    pub(super) enabled: bool,
    l1_pred: Vec<u16>,
    l2_queue: [Vec<u16>; 2],
    pub(super) l1_hits: u64,
    pub(super) l1_total_cold: u64,
    pub(super) l2_hits: u64,
    pub(super) l2_total_cold: u64,
    pub(super) staging_full_hits: u64,
    pub(super) staging_partial_hits: u64,
    pub(super) staging_enqueued: u64,
    pub(super) staging_aborted: u64,
}

impl PrefetchProf {
    pub(super) fn reset(&mut self) {
        let en = self.enabled;
        *self = Self::default();
        self.enabled = en;
    }
}

pub(super) struct RankCtx {
    pub(super) rank: usize,
    pub(super) tp: usize,
    gpu_id: usize,
    numa_node: usize,
    e_start: usize,
    e_loc: usize,
    /// Per-rank MoE intermediate width (`576` in PR #24 `TP=4`, `2304` in `EP=4` / `IQ2_XXS`).
    moe_inter_loc: usize,
    pub(super) mxfp4_tp: bool,
    pub(super) is_iq2: bool,
    pub(super) num_layers: usize,
    /// IMPORTANT: Declared BEFORE `dev` so Drop order joins background packer thread BEFORE `stg2_id` is freed!
    promo_packer: Option<AsyncPromoPacker>,
    pub(super) dev: VoltaDevice,
    stg_id: usize,
    stg2_id: usize,
    stg_pref_id: Option<usize>,
    /// Direct GPU-mapped pinned sysmem buffers for Zero-NCCL One-Shot AllReduce (`24 MiB` each!)
    pub(super) ar_out_id: usize,
    ar_in_id: usize,
    ar_out_va: u64,
    ar_in_va: u64,
    kb: Ds4KernelBank,
    pub(super) kv: Fp16BlockKvStore,
    pub(super) tq_gpu: Option<TqShardedIndexGpu>,
    pf_buf: Option<PrefillBufGpu>,
    sc: ScratchGpu,
    layers: Vec<LayerWeightsGpu>,
    final_norm: u64,
    head_w: u64,
    pub(super) dspark: Option<DSparkMtpGpu>,
    pub(super) experts: ExpertPoolKind,
    pub(super) numa_store: Option<Arc<NumaExpertStore>>,
    pub(super) numa_store_2bit: Option<Arc<NumaExpertStore2Bit>>,
    /// PR #27 Pillar 2: zero-copy intra-socket peer `NumaExpertStore2Bit` (`R0` holds `R1`'s `[576..1152]`, `R2` holds `R3`'s `[1728..2304]`)!
    peer_numa_store_2bit: Option<Arc<NumaExpertStore2Bit>>,
    /// PR #24 Preemptible Staging Ring (`STAGING_RING_SLOTS = 8` on `cap_slots..cap_slots+8`, `0 B` extra VRAM!)
    pub(super) staging_ring: Option<PreemptibleStagingRing>,
    staging_prefetch_on: bool,
    active_staging_dma: Option<ActiveStagingDma>,
    pub(super) pref_prof: PrefetchProf,
    /// Non-blocking background SLRU promotion (`Packing` on dedicated core -> paced `256 KiB` `COPY2` `Dma`).
    pending_promo: Option<PendingPromo>,
    /// PR #30 Pillar 4: Paced promo DMA chunk size in bytes (`VOLTA_PROMO_CHUNK_KIB`, default `256 KiB`; `0` = legacy 1-shot).
    promo_chunk_bytes: usize,
    promo_yield_skips: u32,
    promo_yield_events: u64,
    /// PR #30 Pillar 5: Adaptive exact associative CPU+GPU cold-expert splitter (`VOLTA_COLD_COOP_GPU=1` opt-in).
    cold_coop: ColdCoopController,
    /// High-priority SLRU promo waiting on `promo_packer` (preempts StagingRing so SLRU is NEVER starved!).
    queued_slru_promo: Option<(ExpertKey, u32)>,
    /// Legacy synchronous deferred SLRU promotion `(key, slot)` (used only when `VOLTA_ASYNC_PACK=0`).
    deferred_promo: Option<(ExpertKey, u32)>,
    /// Best cold-expert promotion candidate blocked mid-step by `protect_from_layer = Some(l)`;
    /// retried with unrestricted eviction (`protect_from_layer = None`) at the step boundary before LM-head!
    step_boundary_cand: Option<(ExpertKey, u16)>,
    pub(super) hub: Arc<AllReduceHub>,
    /// Optional Zero-CUDA PCIe BAR1 P2P AllReduce mesh (`Full4Gpu` or `IntraSocket`), `None` when disabled/unsupported.
    p2p: Option<P2pMesh>,
    /// PR #36: GPU-Resident Zero-Host AllReduce + CPU-as-5th-Rank `BinnedAcc16` mesh (`VOLTA_GPU_AR=1|0`).
    gpu_ar: Option<GpuResidentArMesh>,
    /// PR #36: Max `M` for GPU-resident Attention AR (`VOLTA_GPU_AR_ATTN_MAX_M`, default `12`).
    gpu_ar_attn_max_m: usize,
    /// PR #36: Enable GPU-resident `BinnedAcc16` + CPU-5th-rank MoE AR (`VOLTA_GPU_AR_MOE=1|0`, default `0`:
    /// on PCIe Gen3 x16 `z8`, Xeon L3 DDIO AVX-512 `SocketBinnedPreSlab` is 6-8× faster for 16 B/elem `BinnedAcc16`!).
    gpu_ar_moe_on: bool,
    /// PR #44 Pillar 1: Early Reduction + Zero-Host `Bfp64I32` (`4 B/elem`) MoE AR (`VOLTA_GPU_BFP64_MOE_AR=1|0`,
    /// default `0` until silicon-benchmarked on `z8`; overlaps GPU Stage-1 with Xeon CPU cold MoE at 4× less PCIe payload!).
    gpu_ar_bfp64_moe_on: bool,
    /// PR #37: Hybrid Calibrated Lossless Tree Speculation (`VOLTA_TREE_SPEC=1|0`, default `1`) + online calibrator!
    pub(super) tree_spec_enabled: bool,
    pub(super) tree_theta_override: Option<f32>,
    pub(super) tree_max_nodes_override: Option<usize>,
    pub(super) tree_calibrator: TreeCalibrator,
    /// PR #42: Exact Rational Multi-Step `UniVer` (`VOLTA_UNIVER=1|0`, default `1`) + `CalTree-LR` (`VOLTA_CALTREE=1|0`, default `1`)!
    pub(super) univer_enabled: bool,
    pub(super) caltree_enabled: bool,
    pub(super) caltree_calibrator: CalTreeLrCalibrator,
    /// PR #43: `CaDDTree` convex cost-aware dynamic tree budget (`VOLTA_CADDTREE=1|0`) + Batched `ContBatch` `DSpark` (`VOLTA_CONT_BATCH_DSPARK=1|0`)!
    pub(super) caddtree_enabled: bool,
    pub(super) caddtree_cost: CaDDTreeCostModel,
    pub(super) cont_batch_dspark_enabled: bool,
    /// PR #45: `PCTree` single-pass batched Markov tree (`VOLTA_PCTREE=1|0`) + `SwiftSpec` pipelined async `DSpark` (`VOLTA_ASYNC_DSPARK=1|0`)!
    pub(super) pctree_enabled: bool,
    pub(super) async_dspark_enabled: bool,
    pub(super) async_dspark_tracker: AsyncDsparkPrefireTracker,
    /// PR #46: 2-Stage Certified Block-Max GPU DSA Indexer (`VOLTA_CERT_GPU_INDEXER=1|0`, `0` false negatives!).
    pub(super) cert_gpu_indexer_enabled: bool,
    /// Track 9 (`ds4_engine` Turbo Pass): runtime feature toggles, `MarginProtection`, and optional `PrunedDraftVocab`.
    pub(super) turbo_flags: Ds4TurboFlags,
    pub(super) margin_protection: MarginProtection,
    pub(super) pruned_draft_vocab: Option<PrunedDraftVocab>,
    /// PR #38: Per-superchunk inline CED dead-prefix tokens skipped & Xeon CPU-split cold expert count.
    pub(super) last_pf_inline_ced_skipped_toks: usize,
    pub(super) last_pf_cpu_split_experts: usize,
    pub(super) cmd: CmdList,
    /// Cached per-layer sparse attention topk_idxs (shared between index_source_layers and followers)
    shared_topk_cols: usize,
    shared_candidates: Vec<bool>,
    /// Maya runtime options
    kv_mode: KvMode,
    kv_format: KvFormat,
    pub(super) max_context: usize,
    candidate_mult: usize,
    dsa_recency_eps: f32,
    dsa_head_filter: usize,
    ram_skip_engram: bool,
    cpu_cold_moe: bool,
    cpu_pool: Arc<SharedCpuMoePool>,
    lru_admit_hits: u16,
    ram_skip_w: f32,
    ablation: Option<Arc<AblationVector>>,
    /// PR #34 Pillar 3: Opt-in per-layer Focus steering vectors (`XOLOTL_STEER` `"STR1"` format, attn output ONLY).
    focus: Option<Arc<FocusSteerVectors>>,
    /// PR #52 Pillar 2: Opt-in encoder-side `CounterSteer` orthogonal projection vectors (`Tool` prefill rows ONLY).
    shield_countersteer: Option<Arc<FocusSteerVectors>>,
    /// PR #52 Pillar 2: Opt-in `CounterSteer` suppression scale (`0.0` = OFF / `0 ULP` bypass).
    shield_countersteer_scale: f32,
    /// Active scalar Focus scale for single-request forward (`None` = OFF, `0 ULP` bit-identical unsteered).
    pub(super) active_focus_scale: Option<f32>,
    /// Active per-row Focus scales for continuous-batched `B = 2..4` heterogeneous requests (empty when uniform/OFF).
    pub(super) active_focus_row_scales: Vec<f32>,
    /// Active per-row refusal-ablation scales for continuous-batched `B = 2..4` heterogeneous requests.
    pub(super) active_ablate_row_scales: Vec<f32>,
    /// PR #34 Pillar 1: Per-concurrent-slot cached `topk_cols` and L20 candidate masks for follower layers!
    cont_slot_topk_cols: [usize; CONT_BATCH_MAX_SLOTS],
    cont_slot_candidates: [Vec<bool>; CONT_BATCH_MAX_SLOTS],
    /// Parallel multi-slot KV host archive (`len == cfg.parallel`)
    pub(super) slots: Vec<KvSlotSnapshot>,
    /// Per-slot shared 4M TurboQuant archives (shared across all TP ranks -> background slot switches NEVER evict active 22K+ chats!)
    tq_archives: Vec<Arc<TurboQuant4mArchive>>,
    pub(super) active_slot: usize,
    /// PR #53: Whether VRAM (`ring=0, base=0`) currently holds a clean copy of `slots[active_slot]`.
    /// Set to `false` if a `ContBatch` session on `base=0` was cancelled/dirtied so the next
    /// `switch_to_slot` reloads from host RAM instead of saving corrupt VRAM over a clean host archive!
    pub(super) vram_slot_valid: bool,
    slot_tick: u64,
    /// Dynamic RoPE active flag & base position for current forward step (`start_pos + m > sc.rope_cap`)
    dyn_rope_active: bool,
    dyn_rope_base: usize,
    /// Active chained `DSpark` causal prefix length (`0` for Round 1, `5` for Round 2, `10` for Round 3)
    dspark_prefix: usize,
    pub(super) dspark_max_rounds: usize,
    dspark_chain_prob: f32,
    dspark_r1_min_drafts: usize,
    dspark_r1_max_drafts: usize,
    pub(super) dspark_r1_cut_prob: f32,
    pub(super) spec_tree_enabled: bool,
    /// PR #19 Fused dense `sm_70` SASS ops (`hc_pre_rms_f16`, `splitk_reduce_{rms,gate_topk,swiglu}`; `VOLTA_FUSED_OPS=0` opt-out!)
    fused_ops: bool,
    /// PR #20 Fused 5th-participant FP32 `cpu_delta` inside `AllReduceHub` (`VOLTA_AR_FUSE_CPU=0` opt-out!)
    ar_fuse_cpu: bool,
    /// PR #20 Fused `markov_gemv_top2` `sm_70` SASS kernel (`VOLTA_FUSED_MARKOV=0` opt-out!)
    fused_markov: bool,
    /// PR #22 Pure-Rust `sm_70` GPU Radix Top-512 + 32h Exact-FP16 Sharded Indexer (`VOLTA_GPU_TOPK=0` opt-out!)
    gpu_topk: bool,
    /// PR #32 Pillar 1: GPU-side Volta `sm_70` SASS Vocab-Shard `Top-64 + LogSumExp` sampling (`VOLTA_GPU_SAMPLE=0` opt-out!)
    gpu_sample: bool,
    /// PR #24 Exact Associative `P=4 + 2-bit` MXFP4 MoE (`CPU == GPU` bit-exact + `M`-invariant + `BinnedAcc16` Hub; `VOLTA_EXACT_MOE=0` opt-out!)
    pub(super) exact_moe: bool,
    /// PR #26 Pillar 3B On-GPU `Gate T[epoch mod 2]` + mid-stream `SemRelease` + fixed-grid MoE (`VOLTA_GPU_ROUTE=0` opt-out!)
    gpu_route_on: bool,
    gpu_slot_epoch: usize,
    gpu_slot_dirty: bool,
    gpu_slot_shadow: Vec<u32>,
    gate_sem_seq: u32,
    /// PR #27 Pillar 2: `TP=4` intra-socket CPU cold deduplication (`R0` owns Node 0 `[0..1152]`, `R2` owns Node 1 `[1152..2304]`)!
    tp4_cold_dedup: bool,
    socket_cold_seq: u64,
    peer_cold_eids_scratch: Vec<u16>,
    /// PR #27 Pillar 3: `W13` Hybrid `HMMA.884` on `W_hmma` (`0`=IDP4A, `1`=always HMMA, `2`=auto `g2/g4` HMMA & `g1` IDP4A).
    w13_hmma_mode: u8,
    /// PR #27 Pillar 5: Zero-unpack `W_hmma` direct prefill (`VOLTA_PF_2BIT_DIRECT=0` opt-out, default ON)
    /// + max tokens/expert threshold (`VOLTA_PF_2BIT_DIRECT_MAX_N`, default `32`) killing 5.4s tool-turn TTFT!
    pf_2bit_direct: bool,
    pf_2bit_direct_max_n: usize,
    pf_2bit_direct_max_n_from_env: bool,
    /// PR #27 Pillar 4: Lossless `SamDrafter` (`VOLTA_SAM_DRAFT=0` opt-out) & `< 2 MiB` `TokenRecyclingDrafter`
    /// (`VOLTA_TOKEN_RECYCLE=0` opt-out), persisting across multi-turn agentic sessions for instant turn-2+ hits!
    pub(super) sam_draft_enabled: bool,
    pub(super) token_recycle_enabled: bool,
    pub(super) token_recycler: TokenRecyclingDrafter,
    pub(super) last_verify_top4: Vec<([u32; 4], usize)>,
    /// PR #20 Pre-allocated zero-alloc cold-MoE FP32 accumulator (`32 * HIDDEN_DIM`, stays L2-warm!)
    cpu_delta_buf: Vec<f32>,
    /// PR #24 Pre-allocated zero-alloc cold-MoE exact `BinnedAcc16` accumulator (`EXACT_MOE_MAX_M * HIDDEN_DIM`)
    cpu_binned16_buf: Vec<BinnedAcc16>,
    /// PR #24 Pre-allocated zero-alloc `use_exact_moe` descriptor/table staging buffer (kills 2–3.5 ms/step prep allocs!)
    exact_pack_buf: Vec<u8>,
    /// PR #20 Shared RAM-pinned `embed.weight` (`BF16 [129280, 5120]`, 1.23 GiB) & `markov_head.embed` (`FP16 [129280, 256]`, 66 MiB)
    /// immune to `evict_expert_page_cache()` & cold-vocab disk faults!
    embed_bf16: Option<Arc<Vec<u16>>>,
    markov_emb_f16: Option<Arc<Vec<u16>>>,
    /// PR #19 Payback-aware MXFP4 SLRU admission hits & per-step promo cap (0 = unlimited).
    mxfp4_admit_hits: u16,
    mxfp4_max_promo_step: usize,
    /// PR #40 Pillar 2: Overlapped `COPY2` per-layer promo cap (`VOLTA_COPY2_PROMO_CAP`, default 3 with `Sess-EWMA`).
    copy2_promo_cap: usize,
    step_promos_started: usize,
    /// Optional per-`(layer, expert)` activation histogram (`40 * 384`, enabled via `VOLTA_DUMP_EXPERT_HIST=1` on Rank 0).
    pub(super) expert_hist: Option<Vec<u32>>,
    /// Optional Deep Research #5 routing trace CSV (`VOLTA_TRACE_EXPERTS=/path/to/trace.csv`, Rank 0, 0 overhead when unset!).
    pub(super) expert_trace: Option<std::io::BufWriter<std::fs::File>>,
    /// PR #40 Pillar 2: Compact `16 B/access` binary expert trace logger (`VOLTA_TRACE_EXPERTS=*.vtrce` or `VOLTA_TRACE_EXPERTS_BIN`).
    pub(super) expert_trace_bin: Option<dyalith_runtime::sess_ewma_cache::ExpertTraceLogger>,
    /// PR #40 Pillar 3: Optional 1%-step TreeSpark log-replay dumper (`VOLTA_TRACE_TREE=<path>` for PR #42 Gate G0).
    pub(super) tree_trace: Option<dyalith_runtime::sess_ewma_cache::TreeTraceLogger>,
    /// PR #49: Observe-only Tier-0 Dyalith Shield telemetry (`VOLTA_SHIELD_TELEMETRY=0` opt-out, Rank 0 only, `0 ULP`).
    pub(super) shield_telemetry_enabled: bool,
    pub(super) shield_telemetry: dyalith_shield::ShieldTelemetryAccumulator,
    /// Optional Kill-Test #2/#3 JSONL dumper (`VOLTA_SHIELD_TRACE=<path>`, Rank 0 only, `None` by default).
    pub(super) shield_trace: Option<dyalith_shield::ShieldTraceWriter>,
    /// Pre-allocated zero-alloc Rank-0 scratch buffer (`4 * INDEX_TOPK`) for DSA Top-512 score observation.
    pub(super) shield_dsa_scratch: Vec<(usize, f32)>,
    /// PR #51: Optional `"SHP1"` linear probe + benign Ledoit–Wolf Mahalanobis pack (Rank 0, `NORM_SYSMEM_OFF`).
    pub(super) shield_probe: Option<Arc<dyalith_shield::ShieldProbePack>>,
    /// PR #51: Transient read-only counterfactual dual-bank mask (`None` on all normal steps = `0 ULP` parity!).
    pub(super) counterfactual_probe: Option<dyalith_shield::CounterfactualMask>,
    /// PR #51: Read-only KV probe flag (routes new K/V writes to scratch, never mutates live KV!).
    pub(super) read_only_probe: bool,
    /// PR #50: Active Quarantined Q-LLM grammar & logit-mask state (`None` on all normal traffic = `0 ULP` parity!).
    pub(super) active_quarantine: Option<(
        dyalith_shield::QuarantineSpec,
        dyalith_shield::QuarantineGrammarState,
        Arc<dyalith_tokenizer::ds4_tokenizer::Ds4Tokenizer>,
    )>,
    trace_step: u64,
    /// 4-slot 2 MiB ping-pong index inside `sc.splitk_part` (`8 MiB`) so concurrent `wb=false` Split-K
    /// projections (`wq_a||wkv`, `c_wkv||c_wgate`, `wo_a g=0||1`, `gate||sh1||sh3||pred1||pred2`) NEVER race!
    splitk_slot: usize,
    /// Telemetry
    pub allreduce_us: f64,
    pub expert_dma_us: f64,
    pub engram_us: f64,
    pub t_attn_us: f64,
    pub t_moe_us: f64,
    pub t_head_us: f64,
    pub t_draft_us: f64,
    pub t_seed_us: f64,
    pub cold_experts_exec: u64,
    pub moe_layer_calls: u64,
    pub(super) dprof: DecodeProf,
}

impl RankCtx {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init(
        rank: usize,
        tp: usize,
        gpu_id: usize,
        e_start: usize,
        e_loc: usize,
        num_layers: usize,
        max_seq: usize,
        yarn_factor: f64,
        kv_mode: KvMode,
        kv_format: KvFormat,
        candidate_mult: usize,
        dsa_recency_eps: f32,
        dsa_head_filter: usize,
        fast_prefill: bool,
        cpu_cold_moe: bool,
        lru_admit_hits: u16,
        ram_skip_w: f32,
        parallel: usize,
        ram_skip_engram: bool,
        mmap_experts: bool,
        expert_slots: usize,
        prewarm_per_layer: usize,
        load_dspark: bool,
        ablation: Option<Arc<AblationVector>>,
        focus: Option<Arc<FocusSteerVectors>>,
        shield_countersteer: Option<Arc<FocusSteerVectors>>,
        shield_countersteer_scale: f32,
        shield_probe: Option<Arc<dyalith_shield::ShieldProbePack>>,
        mtp_pruned_vocab: Option<usize>,
        margin_protection: MarginProtection,
        tq_archives: Vec<Arc<TurboQuant4mArchive>>,
        cpu_pool: Arc<SharedCpuMoePool>,
        weights_arc: Arc<SafeTensorsSet>,
        embed_bf16: Option<Arc<Vec<u16>>>,
        markov_emb_f16: Option<Arc<Vec<u16>>>,
        hub: Arc<AllReduceHub>,
    ) -> Result<Self, String> {
        let weights: &SafeTensorsSet = &weights_arc;
        pin_thread_for_gpu(gpu_id);
        let mut dev = VoltaDevice::open(Some(gpu_id))?;
        let numa_node = dev.card.numa_node();
        let stg_id = dev.alloc_sysmem(32 * 1024 * 1024)?;
        let stg2_id = dev.alloc_sysmem(24 * 1024 * 1024)?;
        let ar_bytes = 24 * 1024 * 1024;
        let ar_out_id = dev.alloc_sysmem(ar_bytes)?;
        let ar_in_id = dev.alloc_sysmem(ar_bytes)?;
        // First-touch zero-fault while pinned to this GPU's local NUMA socket -> 11+ GB/s PCIe H2D!
        for bid in [stg_id, stg2_id, ar_out_id, ar_in_id] {
            dev.buf_mut(bid).as_mut_slice().fill(0);
        }
        let ar_out_va = dev.buf(ar_out_id).gpu_va;
        let ar_in_va = dev.buf(ar_in_id).gpu_va;
        let ar_out_ptr = dev.buf(ar_out_id).cpu_ptr as *mut f32;
        let ar_in_ptr = dev.buf(ar_in_id).cpu_ptr as *mut f32;

        let is_iq2 = weights.is_maya_iq2();
        let mut exact_moe = !is_iq2 && std::env::var("VOLTA_EXACT_MOE").map(|v| v != "0").unwrap_or(true);
        let mut mxfp4_tp = exact_moe
            && tp > 1
            && (MOE_INTER % tp == 0)
            && std::env::var("VOLTA_MXFP4_TP").map(|v| v != "0").unwrap_or(true);
        let want_staging_pref = std::env::var("VOLTA_STAGING_PREFETCH").map(|v| v == "1").unwrap_or(false);
        let stg_pref_id = if exact_moe && want_staging_pref {
            let pid = dev.alloc_sysmem(20 * 1024 * 1024)?;
            dev.buf_mut(pid).as_mut_slice().fill(0);
            Some(pid)
        } else {
            None
        };
        let kb = Ds4KernelBank::upload_all(&mut dev, stg_id)?;
        let gpu_kv_cap = resolve_gpu_kv_cap_for_format_model(max_seq, kv_mode, kv_format, is_iq2);
        let kv = Fp16BlockKvStore::allocate_with_live_slots(
            &mut dev,
            gpu_kv_cap,
            parallel.clamp(1, CONT_BATCH_MAX_SLOTS),
        )?;
        let tq_gpu = if matches!(kv_format, KvFormat::TurboQuant | KvFormat::Fp4) {
            Some(TqShardedIndexGpu::allocate(
                &mut dev,
                max_seq,
                tp,
                Arc::clone(&tq_archives[0]),
                kv_format == KvFormat::Fp4,
            )?)
        } else {
            None
        };
        // Single 2 MiB huge-page VRAM arena sized identically to `compute_resource_budget()` (0 wasted slack!).
        let dspark_sched = resolve_dspark_vram_experts_schedule(tp, is_iq2);
        let dspark_q2 = resolve_dspark_q2_enabled(is_iq2);
        let arena_bytes = static_arena_exact_bytes(
            tp,
            num_layers,
            max_seq,
            is_iq2,
            exact_moe,
            load_dspark && num_layers == NUM_BACKBONE_LAYERS,
            dspark_sched,
            dspark_q2,
        );
        let mut arena = VramArena::new(&mut dev, arena_bytes)?;
        let sc = ScratchGpu::allocate(&mut arena, &mut dev, stg_id, rank, tp, max_seq, yarn_factor, exact_moe)?;

        let t_dense = Instant::now();
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(load_block_weights(
                &mut arena,
                &mut dev,
                stg_id,
                weights,
                &format!("layers.{l}"),
                l,
                rank,
                tp,
                false,
                &cpu_pool,
            )?);
            // Keep all 4 ranks on the same shard/layer so cold reads stay 100% sequential!
            hub.barrier();
            if rank == 0 && ((l + 1) % 10 == 0 || l + 1 == num_layers) {
                println!(
                    "  [LOAD] Dense backbone layers {}/{num_layers} uploaded ({:.1}s, arena={:.2} GiB, fmt={})",
                    l + 1,
                    t_dense.elapsed().as_secs_f64(),
                    (arena.used_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
                    if is_iq2 { "Maya-S IQ2_XXS" } else { "Native MXFP4" },
                );
            }
        }

        weights.prefetch("head.weight");
        let final_norm_b = load_bf16_rows(weights, "norm.weight", 0, 1, HIDDEN_DIM, &cpu_pool, rank)?;
        let final_norm = alloc_up(&mut arena, &mut dev, stg_id, &final_norm_b)?;
        let (v_start, v_loc) = ds4_vocab_shard(rank, tp);
        let head_b = load_bf16_rows(weights, "head.weight", v_start, v_loc, HIDDEN_DIM, &cpu_pool, rank)?;
        let head_w = alloc_up(&mut arena, &mut dev, stg_id, &head_b)?;

        let dspark = if load_dspark && num_layers == NUM_BACKBONE_LAYERS {
            let t_ds = Instant::now();
            if rank == 0 {
                weights.prefetch("mtp.2.markov_head.embed.weight");
            }
            let ds = load_dspark_mtp(&mut arena, &mut dev, stg_id, weights, rank, tp, &hub, &cpu_pool)?;
            if rank == 0 {
                let s0 = if is_iq2 { DSPARK_EXPERTS } else { (ds.hot_loc[0] * tp).min(DSPARK_EXPERTS) };
                let s1 = if is_iq2 { DSPARK_EXPERTS } else { (ds.hot_loc[1] * tp).min(DSPARK_EXPERTS) };
                let s2 = if is_iq2 { DSPARK_EXPERTS } else { (ds.hot_loc[2] * tp).min(DSPARK_EXPERTS) };
                let hot_tot = s0 + s1 + s2;
                let cold_tot = DSPARK_EXPERTS * NUM_MTP_LAYERS - hot_tot;
                let fmt_lbl = if is_iq2 { "IQ2_XXS" } else if ds.use_q2 { "Q2 2.5bpw" } else { "MXFP4 4.25bpw" };
                println!(
                    "  [LOAD] DSpark mtp.0..2 ({s0}/{s1}/{s2} = {hot_tot}/384 {fmt_lbl} VRAM + {cold_tot}/384 pinned-RAM AVX-512) uploaded ({:.1}s, arena={:.2}/{:.2} GiB)",
                    t_ds.elapsed().as_secs_f64(),
                    (arena.used_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
                    (arena_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
                );
            }
            Some(ds)
        } else {
            None
        };

        // CRITICAL: Evict stale expert shard page cache BEFORE first 2 MiB hugepage faults so Node-0 reclaim
        // NEVER evicts the 150-189 GiB Engram shards!
        hub.barrier();
        if rank == 0 {
            weights.evict_expert_page_cache();
        }
        hub.barrier();

        let ram_info = read_host_ram_info();
        let mut e_start_eff = e_start;
        let mut e_loc_eff = e_loc;
        let mut moe_inter_loc = MOE_INTER;
        let mut numa_store: Option<Arc<NumaExpertStore>> = None;
        let mut numa_store_2bit: Option<Arc<NumaExpertStore2Bit>> = None;
        let mut experts: ExpertPoolKind;

        if exact_moe {
            let inter_try = if mxfp4_tp { MOE_INTER / tp } else { MOE_INTER };
            let col_start = if mxfp4_tp { rank * inter_try } else { 0 };
            let (es_try, el_try) = if mxfp4_tp { (0usize, N_ROUTED_EXPERTS) } else { (e_start, e_loc) };
            let lay2 = Expert2BitLayout::new(HIDDEN_DIM, inter_try, col_start);
            let total_numa_slots = if mxfp4_tp { num_layers * N_ROUTED_EXPERTS * tp } else { num_layers * N_ROUTED_EXPERTS };
            let numa_needed_gib = ((total_numa_slots * lay2.slot_stride) as f64) / 1073741824.0
                + if ram_skip_engram { 0.0 } else { ENGRAM_RAM_GIB }
                + 24.0;
            let loaded_2bit = if !mmap_experts && ram_info.total_gib >= numa_needed_gib {
                let t_ns = Instant::now();
                match NumaExpertStore2Bit::load_from_safetensors(
                    numa_node,
                    num_layers,
                    el_try,
                    es_try,
                    lay2,
                    weights,
                    &cpu_pool,
                    rank,
                    &hub,
                ) {
                    Ok(st2) => {
                        hub.barrier();
                        if rank == 0 {
                            weights.evict_expert_page_cache();
                            if embed_bf16.is_none() {
                                weights.prefetch("embed.weight");
                            }
                            if markov_emb_f16.is_none() {
                                weights.prefetch("mtp.2.markov_head.embed.weight");
                            }
                            println!(
                                "  [NUMA-2BIT] Loaded {:.2} GiB/GPU ({:.1} GiB total, {} inter_loc={}, rare_blks={}) into 2 MiB hugepages in {:.2}s (R0 node={}, mbind={}) & evicted source page cache",
                                (st2.total_bytes() as f64) / 1073741824.0,
                                (st2.total_bytes() * tp) as f64 / 1073741824.0,
                                if mxfp4_tp { "MXFP4-TP4-2bit" } else { "MXFP4-EP4-2bit" },
                                inter_try,
                                st2.all_rare_blocks.len(),
                                t_ns.elapsed().as_secs_f64(),
                                st2.numa_node,
                                st2.mbind_ok
                            );
                            if !ram_skip_engram {
                                let avail_now = read_host_ram_info().available_gib;
                                let safe_budget_gib = (avail_now - 48.0).max(0.0);
                                let budget_bytes = (safe_budget_gib * 1073741824.0) as usize;
                                if budget_bytes > 0 {
                                    let (read_b, res_b, tot_b, secs) = weights.prewarm_engram_shards_ram(budget_bytes);
                                    if tot_b > 0 {
                                        println!(
                                            "  [ENGRAM-RAM] Pre-warmed {:.2} GiB missing | resident={:.1}/{:.1} GiB ({:.1}%) in {:.2}s (NUMA-balanced, 0 decode disk faults!)",
                                            (read_b as f64) / 1073741824.0,
                                            (res_b as f64) / 1073741824.0,
                                            (tot_b as f64) / 1073741824.0,
                                            (res_b as f64) * 100.0 / (tot_b.max(1) as f64),
                                            secs
                                        );
                                    }
                                }
                            }
                        }
                        hub.barrier();
                        Some(Arc::new(st2))
                    }
                    Err(e) => {
                        hub.barrier();
                        if rank == 0 {
                            eprintln!("  [NUMA-2BIT] Allocation failed ({e}); falling back to legacy MXFP4 pool");
                        }
                        None
                    }
                }
            } else {
                if rank == 0 {
                    eprintln!(
                        "  [NUMA-2BIT] Host RAM {:.1} GiB < {:.1} GiB (or --mmap-experts); falling back to legacy MXFP4 pool",
                        ram_info.total_gib, numa_needed_gib
                    );
                }
                None
            };

            if let Some(st2) = loaded_2bit {
                e_start_eff = es_try;
                e_loc_eff = el_try;
                moe_inter_loc = inter_try;
                let pool2 = VramExpertPool2Bit::allocate(&mut dev, stg_id, expert_slots, lay2, &st2)?;
                experts = ExpertPoolKind::Exact2Bit(pool2);
                numa_store_2bit = Some(st2);
            } else {
                exact_moe = false;
                mxfp4_tp = false;
                experts = ExpertPoolKind::Legacy(VramExpertPool::allocate(&mut dev, expert_slots)?);
            }
        } else {
            experts = if is_iq2 {
                ExpertPoolKind::Legacy(VramExpertPool::allocate_iq2(&mut dev, expert_slots)?)
            } else {
                ExpertPoolKind::Legacy(VramExpertPool::allocate(&mut dev, expert_slots)?)
            };
            // NUMA-local 2 MiB hugepage cold-expert RAM store (`--no-mmap-experts`, default ON when RAM fits!).
            let (packed_stride, eng_gib) = if is_iq2 {
                (EXP_IQ2_STRIDE, MAYA_IQ2_ENGRAM_RAM_GIB)
            } else {
                (EXP_PACKED_STRIDE, ENGRAM_RAM_GIB)
            };
            let numa_needed_gib = ((num_layers * N_ROUTED_EXPERTS * packed_stride) as f64) / 1073741824.0
                + if ram_skip_engram { 0.0 } else { eng_gib }
                + 32.0;
            numa_store = if !mmap_experts && ram_info.total_gib >= numa_needed_gib {
                let t_ns = Instant::now();
                let load_res = if is_iq2 {
                    NumaExpertStore::load_iq2_from_manifest(
                        numa_node, num_layers, e_loc, e_start, weights, &cpu_pool, rank,
                    )
                } else {
                    NumaExpertStore::load_mxfp4_from_safetensors(
                        numa_node, num_layers, e_loc, e_start, weights, &cpu_pool, rank,
                    )
                };
                match load_res {
                    Ok(store) => {
                        hub.barrier();
                        if rank == 0 {
                            weights.evict_expert_page_cache();
                            if embed_bf16.is_none() {
                                weights.prefetch("embed.weight");
                            }
                            if markov_emb_f16.is_none() {
                                weights.prefetch("mtp.2.markov_head.embed.weight");
                            }
                            println!(
                                "  [NUMA-RAM] Loaded {:.2} GiB/GPU ({:.1} GiB total, {}) into 2 MiB hugepages in {:.2}s (R0 node={}, mbind={}) & evicted source page cache",
                                (store.total_bytes() as f64) / 1073741824.0,
                                (store.total_bytes() * tp) as f64 / 1073741824.0,
                                if is_iq2 { "IQ2_XXS" } else { "MXFP4" },
                                t_ns.elapsed().as_secs_f64(),
                                store.numa_node,
                                store.mbind_ok
                            );
                            if !ram_skip_engram {
                                let avail_now = read_host_ram_info().available_gib;
                                let safe_budget_gib = (avail_now - 48.0).max(0.0);
                                let budget_bytes = (safe_budget_gib * 1073741824.0) as usize;
                                if budget_bytes > 0 {
                                    let (read_b, res_b, tot_b, secs) = weights.prewarm_engram_shards_ram(budget_bytes);
                                    if tot_b > 0 {
                                        println!(
                                            "  [ENGRAM-RAM] Pre-warmed {:.2} GiB missing | resident={:.1}/{:.1} GiB ({:.1}%) in {:.2}s (NUMA-balanced, 0 decode disk faults!)",
                                            (read_b as f64) / 1073741824.0,
                                            (res_b as f64) / 1073741824.0,
                                            (tot_b as f64) / 1073741824.0,
                                            (res_b as f64) * 100.0 / (tot_b.max(1) as f64),
                                            secs
                                        );
                                    }
                                }
                            }
                        }
                        hub.barrier();
                        Some(Arc::new(store))
                    }
                    Err(e) => {
                        hub.barrier();
                        if rank == 0 {
                            eprintln!("  [NUMA-RAM] Allocation failed ({e}); falling back to mmap experts");
                        }
                        None
                    }
                }
            } else {
                if rank == 0 && !mmap_experts {
                    eprintln!(
                        "  [NUMA-RAM] Host RAM {:.1} GiB < {:.1} GiB needed for hugepage store; falling back to mmap experts",
                        ram_info.total_gib, numa_needed_gib
                    );
                }
                None
            };
        }

        // PR #32 Pillar 2 & 3: When `ExpertPoolKind::Exact2Bit` is active, ZERO static `1,830 MiB` `PrefillBufGpu`
        // is allocated — prefill dynamically borrows tail slots of `VramExpertPool2Bit` (`+423` MORE exact decode
        // expert slots/GPU AND up to `65,536`-token multi-chunk prefill!). Legacy pools keep the static `16K` slab.
        let pf_buf = if fast_prefill && !experts.is_2bit() && dev.card.fb_mib >= 24_576 {
            Some(PrefillBufGpu::allocate(&mut dev, PF_MAX_C, false)?)
        } else {
            None
        };
        if rank == 0 && fast_prefill && experts.is_2bit() {
            let p2 = experts.as_2bit();
            let eff_c = resolve_effective_pf_max_c(true, true, p2.lru.capacity(), p2.layout.w1_bytes, false);
            println!(
                "  [PREFILL-POOL] Dynamic tail-borrowed multi-chunk prefill active (max_c={eff_c}, 0 MiB static VRAM -> +423 decode slots/GPU!)"
            );
        }

        if prewarm_per_layer > 0 {
            let t_pw = Instant::now();
            let loaded = match (&mut experts, &numa_store_2bit) {
                (ExpertPoolKind::Exact2Bit(pool2), Some(ns2)) => {
                    let eff_pw = if mxfp4_tp && prewarm_per_layer <= 96 {
                        prewarm_per_layer * tp
                    } else {
                        prewarm_per_layer
                    };
                    pool2.prewarm_with_profile(
                        &mut dev,
                        stg_id,
                        stg2_id,
                        weights,
                        ns2,
                        Some(numa_node),
                        num_layers,
                        eff_pw,
                        rank,
                        e_start_eff,
                        e_loc_eff,
                        &cpu_pool,
                    )?
                }
                (ExpertPoolKind::Legacy(pool_leg), _) => {
                    let numa_opt = if numa_store.is_some() { Some(numa_node) } else { None };
                    pool_leg.prewarm_with_profile(
                        &mut dev,
                        stg_id,
                        stg2_id,
                        weights,
                        numa_store.as_deref(),
                        numa_opt,
                        num_layers,
                        prewarm_per_layer,
                        rank,
                        e_start_eff,
                        e_loc_eff,
                        &cpu_pool,
                    )?
                }
                _ => 0,
            };
            hub.barrier();
            if rank == 0 {
                println!(
                    "  [PREWARM] Pre-loaded {} hot experts/GPU ({:.1}% of R0 local pool={}, profile={}) in {:.2}s",
                    loaded,
                    (loaded as f64) * 100.0 / ((num_layers * e_loc_eff.max(1)) as f64),
                    e_loc_eff,
                    weights.expert_profile.is_some(),
                    t_pw.elapsed().as_secs_f64()
                );
            }
        }

        hub.register_rank(rank, ar_out_ptr, ar_in_ptr);
        let p2p = hub.setup_p2p_mesh(rank, &mut dev, stg_id)?;
        let gpu_ar = hub.setup_gpu_ar_mesh(rank, &mut dev)?;
        let gpu_ar_attn_max_m = std::env::var("VOLTA_GPU_AR_ATTN_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(12)
            .min(EXACT_MOE_MAX_M);
        let gpu_ar_moe_on = std::env::var("VOLTA_GPU_AR_MOE")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false);
        let gpu_ar_bfp64_moe_on = std::env::var("VOLTA_GPU_BFP64_MOE_AR")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false);
        let (tree_spec_enabled, tree_theta_override, tree_max_nodes_override) = resolve_tree_spec_flags();
        let univer_enabled = resolve_univer_enabled();
        let caltree_enabled = resolve_caltree_enabled();
        let caddtree_enabled = resolve_caddtree_enabled();
        let cont_batch_dspark_enabled = resolve_cont_batch_dspark_enabled();
        let pctree_enabled = resolve_pctree_enabled();
        let async_dspark_enabled = resolve_async_dspark_enabled();
        let cert_gpu_indexer_enabled = resolve_cert_gpu_indexer_enabled();
        let turbo_flags = Ds4TurboFlags::from_env(mtp_pruned_vocab);
        let pruned_draft_vocab =
            build_ds4_pruned_draft_vocab(VOCAB_SIZE, turbo_flags.mtp_pruned_vocab, None);
        if rank == 0 {
            let pv_desc = match &pruned_draft_vocab {
                Some(pv) => format!(
                    "{}/{} ({:.2}x)",
                    pv.draft_vocab_size(),
                    pv.full_vocab_size(),
                    pv.compression_ratio()
                ),
                None => format!("full({VOCAB_SIZE})"),
            };
            println!(
                "  [DS4-TURBO] Track 9 active: fused_kernels={}, zero_entropy={}, b8_verify={}, mtp_pruned_vocab={}",
                turbo_flags.fused_kernels,
                turbo_flags.zero_entropy,
                turbo_flags.b8_verify,
                pv_desc
            );
        }

        let slots: Vec<KvSlotSnapshot> = (0..parallel.max(1)).map(KvSlotSnapshot::empty).collect();
        let async_pack_on = std::env::var("VOLTA_ASYNC_PACK").map(|v| v != "0").unwrap_or(true);
        let pool_2bit_meta = if let ExpertPoolKind::Exact2Bit(ref p2) = experts {
            Some((p2.ro_va, p2.all_rb_va, p2.layout))
        } else {
            None
        };
        let (stg_pref_ptr, stg_pref_len) = stg_pref_id
            .map(|pid| (dev.buf(pid).cpu_ptr as usize, dev.buf(pid).size))
            .unwrap_or((0, 0));
        let promo_packer = if async_pack_on && cpu_cold_moe {
            let stg2_ptr = dev.buf(stg2_id).cpu_ptr as usize;
            let stg2_len = dev.buf(stg2_id).size;
            Some(AsyncPromoPacker::spawn(
                gpu_id,
                is_iq2,
                stg2_ptr,
                stg2_len,
                stg_pref_ptr,
                stg_pref_len,
                numa_store.clone(),
                numa_store_2bit.clone(),
                pool_2bit_meta,
                Arc::clone(&weights_arc),
                hub.socket_cpu_moe_counter(numa_node),
            ))
        } else {
            None
        };
        let promo_chunk_kib = std::env::var("VOLTA_PROMO_CHUNK_KIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_PROMO_CHUNK_KIB);
        let promo_chunk_bytes = promo_chunk_kib.saturating_mul(1024);
        let cold_coop_mode = if exact_moe && mxfp4_tp {
            ColdCoopMode::from_env()
        } else {
            ColdCoopMode::Off
        };

        // 4-GPU GV100 A/B silicon default: `VOLTA_MXFP4_TP=1` (`41.86 tok/s` Cold vs `36.59` EP=4) with
        // speculative `PreemptibleStagingRing` opt-in (`VOLTA_STAGING_PREFETCH=1`; `41.00` vs `41.86` off on Cold).
        let staging_prefetch_on = exact_moe
            && experts.is_2bit()
            && stg_pref_id.is_some()
            && promo_packer.is_some()
            && want_staging_pref;
        let staging_ring = if staging_prefetch_on {
            Some(PreemptibleStagingRing::new(expert_slots as u32, 3))
        } else {
            None
        };
        let pref_prof = PrefetchProf {
            enabled: std::env::var_os("VOLTA_PROF_PREFETCH").is_some(),
            ..PrefetchProf::default()
        };

        let slru_v2_on = experts.lru().slru_v2;
        let sess_ewma_on = experts.lru().sess_ewma_enabled();
        let copy2_promo_cap = std::env::var("VOLTA_COPY2_PROMO_CAP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if sess_ewma_on { dyalith_runtime::sess_ewma_cache::DEFAULT_COPY2_PROMO_CAP } else { 1 })
            .clamp(1, 8);
        let mxfp4_admit_hits = std::env::var("VOLTA_MXFP4_ADMIT_HITS")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or_else(|| if slru_v2_on { lru_admit_hits.max(3) } else { lru_admit_hits })
            .max(1);
        let mxfp4_max_promo_step = std::env::var("VOLTA_MXFP4_MAX_PROMO_STEP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                if sess_ewma_on {
                    copy2_promo_cap * num_layers
                } else if slru_v2_on {
                    4
                } else {
                    0
                }
            });

        let fused_ops = std::env::var("VOLTA_FUSED_OPS").map(|v| v != "0").unwrap_or(true);
        let ar_fuse_cpu = std::env::var("VOLTA_AR_FUSE_CPU").map(|v| v != "0").unwrap_or(true);
        let fused_markov = std::env::var("VOLTA_FUSED_MARKOV").map(|v| v != "0").unwrap_or(true);
        let gpu_topk = std::env::var("VOLTA_GPU_TOPK").map(|v| v != "0").unwrap_or(true);
        let gpu_sample = std::env::var("VOLTA_GPU_SAMPLE").map(|v| v != "0").unwrap_or(true);
        let gpu_route_on = std::env::var("VOLTA_GPU_ROUTE").map(|v| v != "0").unwrap_or(true)
            && (ar_out_va + (GATE_SEM_SYSMEM_OFF as u64)) < (1u64 << 40);
        // PR #27 Pillar 2: share NUMA-local `NumaExpertStore2Bit` across socket peers (`R1->R0`, `R3->R2`, 0 extra RAM!)
        if let Some(ref st2) = numa_store_2bit {
            hub.publish_numa_2bit(rank, Arc::clone(st2));
        }
        hub.barrier();
        let peer_numa_store_2bit = if tp == 4 && mxfp4_tp && exact_moe && (rank & 1) == 0 {
            hub.get_peer_numa_2bit(rank + 1)
        } else {
            None
        };
        let any_missing_2bit = hub.any_rank_flag(rank, numa_store_2bit.is_none());
        let tp4_cold_dedup = std::env::var("VOLTA_TP4_COLD_DEDUP").map(|v| v != "0").unwrap_or(true)
            && tp == 4
            && mxfp4_tp
            && exact_moe
            && !any_missing_2bit;
        // Silicon-verified default (`[27C]` on PG500 & V100S): `EXMOE-IDP4A W13` (`0`) beats `W13 HMMA(W_hmma)`
        // at EVERY `M = 1..16` (`0.65x–0.99x` PG500, `0.70x–0.90x` V100S) AND accumulates in exact `i32` across
        // all `K = 5120` (zero FP32 `2^22` quarter-integer drain loss!). Keep `VOLTA_W13_HMMA=1|2` opt-in only.
        let w13_hmma_mode: u8 = match std::env::var("VOLTA_W13_HMMA").ok().as_deref() {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        };
        let pf_2bit_direct = std::env::var("VOLTA_PF_2BIT_DIRECT").map(|v| v != "0").unwrap_or(true);
        let pf_2bit_direct_max_n_from_env = std::env::var_os("VOLTA_PF_2BIT_DIRECT_MAX_N").is_some();
        let pf_2bit_direct_max_n = std::env::var("VOLTA_PF_2BIT_DIRECT_MAX_N")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(0, 64);
        let sam_draft_enabled = std::env::var("VOLTA_SAM_DRAFT").map(|v| v != "0").unwrap_or(true);
        let token_recycle_enabled = std::env::var("VOLTA_TOKEN_RECYCLE").map(|v| v != "0").unwrap_or(true);

        if rank == 0 && cpu_cold_moe {
            let iq2_lbl = match cpu_pool.iq2_mode {
                2 => "AVX512-VNNI-Q15",
                1 => "AVX512-BW-Q15",
                _ => "FP32",
            };
            let mxfp4_lbl = if exact_moe {
                "AVX512-VNNI-2BIT-EXACT"
            } else {
                match cpu_pool.mxfp4_mode {
                    3 => "AVX512-VNNI-Q15",
                    2 => "AVX512-BW-Q15",
                    1 => "AVX512-KTILED",
                    _ => "AVX512-LEGACY",
                }
            };
            println!(
                "  [CPU-MOE] Shared {:?} work-stealing pool enabled ({} physical threads across {} GPUs, fmt={}, kv_fmt={}, gpu_topk={}, gpu_sample={}, gpu_route={}, exact_moe={}, mxfp4_tp={}, tp4_dedup={}, w13_hmma={}, pf_2bit_direct={}({}), sam={}, tok_recycle={}, univer={}, caltree={}, caddtree={}, cb_dspark={}, pctree={}, async_dspark={}, cert_idx={}, bfp64_ar={}, med_delta={}, inter_loc={}, staging_pref={}, iq2_cpu={}, mxfp4_cpu={}, async_pack={}, fused_ops={}, ar_fuse_cpu={}, fused_markov={}, pin_emb=({},{}), slru_v2={}, sess_ewma={}, seqmoe_pf={}, copy2_cap={}, ci64_ar={}, mxfp4_admit={}, mxfp4_promo_cap={}, numa_hugepage={}, admit_hits={}, ram_skip_w={:.2})",
                cpu_pool.simd, cpu_pool.n_workers, tp, if is_iq2 { "IQ2_XXS" } else { "MXFP4" }, kv_format.as_str(), gpu_topk, gpu_sample, gpu_route_on, exact_moe, mxfp4_tp, tp4_cold_dedup, w13_hmma_mode, pf_2bit_direct, pf_2bit_direct_max_n, sam_draft_enabled, token_recycle_enabled, univer_enabled, caltree_enabled, caddtree_enabled, cont_batch_dspark_enabled, pctree_enabled, async_dspark_enabled, cert_gpu_indexer_enabled, gpu_ar_bfp64_moe_on, super::planners::resolve_med_delta_fast_enabled(), moe_inter_loc, staging_prefetch_on, iq2_lbl, mxfp4_lbl, promo_packer.is_some(), fused_ops, ar_fuse_cpu, fused_markov, embed_bf16.is_some(), markov_emb_f16.is_some(), experts.lru().slru_v2, sess_ewma_on, experts.lru().seqmoe_prefetch_enabled(), copy2_promo_cap, hub.compact_i64_ar_enabled(), mxfp4_admit_hits, mxfp4_max_promo_step, numa_store.is_some() || numa_store_2bit.is_some(), lru_admit_hits, ram_skip_w
            );
        }

        let dspark_max_rounds = std::env::var("VOLTA_DSPARK_MAX_ROUNDS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 3);
        let dspark_chain_prob = std::env::var("VOLTA_DSPARK_CHAIN_PROB")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.78)
            .clamp(0.05, 0.99);
        let dspark_r1_min_drafts = std::env::var("VOLTA_DSPARK_R1_MIN_DRAFTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, DSPARK_BLOCK);
        let dspark_r1_max_drafts = std::env::var("VOLTA_DSPARK_R1_MAX_DRAFTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DSPARK_BLOCK)
            .clamp(1, DSPARK_BLOCK);
        let dspark_r1_cut_prob = std::env::var("VOLTA_DSPARK_R1_CUT_PROB")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(0.0, 0.95);
        let spec_tree_enabled = std::env::var("VOLTA_SPEC_TREE")
            .map(|v| v == "1")
            .unwrap_or(false);
        let expert_hist = if rank == 0 && std::env::var_os("VOLTA_DUMP_EXPERT_HIST").is_some() {
            Some(vec![0u32; num_layers * N_ROUTED_EXPERTS])
        } else {
            None
        };
        let shield_telemetry_enabled = rank == 0 && dyalith_shield::resolve_shield_telemetry_enabled();
        let shield_trace = if rank == 0 {
            dyalith_shield::resolve_shield_trace_path().and_then(|p| {
                match dyalith_shield::ShieldTraceWriter::open(&p) {
                    Ok(w) => {
                        println!("  [DYALITH-SHIELD] Writing Kill-Test #2/#3 JSONL trace to {p}");
                        Some(w)
                    }
                    Err(e) => {
                        eprintln!("  [DYALITH-SHIELD] Failed to open VOLTA_SHIELD_TRACE '{p}': {e}");
                        None
                    }
                }
            })
        } else {
            None
        };
        let shield_dsa_scratch = if shield_telemetry_enabled {
            Vec::with_capacity(tp.max(1) * dyalith_kv::kv_store::INDEX_TOPK)
        } else {
            Vec::new()
        };
        let mut expert_trace_bin = if rank == 0 {
            std::env::var("VOLTA_TRACE_EXPERTS_BIN")
                .ok()
                .filter(|p| !p.trim().is_empty())
                .and_then(|p| dyalith_runtime::sess_ewma_cache::ExpertTraceLogger::create(std::path::Path::new(&p)).ok())
        } else {
            None
        };
        let expert_trace = if rank == 0 {
            std::env::var("VOLTA_TRACE_EXPERTS").ok().and_then(|p| {
                let pt = p.trim();
                if pt.is_empty() {
                    return None;
                }
                if pt.ends_with(".vtrce") || pt.ends_with(".bin") {
                    if expert_trace_bin.is_none() {
                        match dyalith_runtime::sess_ewma_cache::ExpertTraceLogger::create(std::path::Path::new(pt)) {
                            Ok(lg) => expert_trace_bin = Some(lg),
                            Err(e) => eprintln!("  [TRACE] Failed to create binary VOLTA_TRACE_EXPERTS '{pt}': {e}"),
                        }
                    }
                    return None;
                }
                match std::fs::File::create(pt) {
                    Ok(f) => {
                        let mut bw = std::io::BufWriter::with_capacity(256 * 1024, f);
                        use std::io::Write;
                        let _ = writeln!(bw, "step,layer,m,tok,eid,owner_rank,r0_hit,weight");
                        Some(bw)
                    }
                    Err(e) => {
                        eprintln!("  [TRACE] Failed to create VOLTA_TRACE_EXPERTS '{pt}': {e}");
                        None
                    }
                }
            })
        } else {
            None
        };
        let tree_trace = dyalith_runtime::sess_ewma_cache::TreeTraceLogger::from_env(rank);

        Ok(Self {
            rank,
            tp,
            gpu_id,
            numa_node,
            e_start: e_start_eff,
            e_loc: e_loc_eff,
            moe_inter_loc,
            mxfp4_tp,
            is_iq2,
            num_layers,
            promo_packer,
            dev,
            stg_id,
            stg2_id,
            stg_pref_id,
            ar_out_id,
            ar_in_id,
            ar_out_va,
            ar_in_va,
            kb,
            kv,
            tq_gpu,
            pf_buf,
            sc,
            layers,
            final_norm,
            head_w,
            dspark,
            experts,
            numa_store,
            numa_store_2bit,
            peer_numa_store_2bit,
            staging_ring,
            staging_prefetch_on,
            active_staging_dma: None,
            pref_prof,
            pending_promo: None,
            promo_chunk_bytes,
            promo_yield_skips: 0,
            promo_yield_events: 0,
            cold_coop: ColdCoopController::new_with_mode(cold_coop_mode),
            queued_slru_promo: None,
            deferred_promo: None,
            step_boundary_cand: None,
            hub,
            p2p,
            gpu_ar,
            gpu_ar_attn_max_m,
            gpu_ar_moe_on,
            gpu_ar_bfp64_moe_on,
            tree_spec_enabled,
            tree_theta_override,
            tree_max_nodes_override,
            tree_calibrator: TreeCalibrator::new(),
            univer_enabled,
            caltree_enabled,
            caltree_calibrator: CalTreeLrCalibrator::new(),
            caddtree_enabled,
            caddtree_cost: CaDDTreeCostModel::new(),
            cont_batch_dspark_enabled,
            pctree_enabled,
            async_dspark_enabled,
            async_dspark_tracker: AsyncDsparkPrefireTracker::default(),
            cert_gpu_indexer_enabled,
            turbo_flags,
            margin_protection,
            pruned_draft_vocab,
            last_pf_inline_ced_skipped_toks: 0,
            last_pf_cpu_split_experts: 0,
            cmd: CmdList::new(),
            shared_topk_cols: 0,
            shared_candidates: Vec::new(),
            kv_mode,
            kv_format,
            max_context: max_seq,
            candidate_mult,
            dsa_recency_eps,
            dsa_head_filter,
            ram_skip_engram,
            cpu_cold_moe,
            cpu_pool,
            lru_admit_hits,
            ram_skip_w,
            ablation,
            focus,
            shield_countersteer,
            shield_countersteer_scale: shield_countersteer_scale.clamp(0.0, 4.0),
            active_focus_scale: None,
            active_focus_row_scales: Vec::new(),
            active_ablate_row_scales: Vec::new(),
            cont_slot_topk_cols: [WINDOW_SIZE; CONT_BATCH_MAX_SLOTS],
            cont_slot_candidates: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            slots,
            tq_archives,
            active_slot: 0,
            vram_slot_valid: true,
            slot_tick: 0,
            dyn_rope_active: false,
            dyn_rope_base: 0,
            dspark_prefix: 0,
            dspark_max_rounds,
            dspark_chain_prob,
            dspark_r1_min_drafts,
            dspark_r1_max_drafts,
            dspark_r1_cut_prob,
            spec_tree_enabled,
            fused_ops,
            ar_fuse_cpu,
            fused_markov,
            gpu_topk,
            gpu_sample,
            exact_moe,
            gpu_route_on,
            gpu_slot_epoch: 0,
            gpu_slot_dirty: true,
            gpu_slot_shadow: vec![u32::MAX; num_layers * N_ROUTED_EXPERTS],
            gate_sem_seq: 0,
            tp4_cold_dedup,
            socket_cold_seq: 0,
            peer_cold_eids_scratch: Vec::with_capacity(64),
            w13_hmma_mode,
            pf_2bit_direct,
            pf_2bit_direct_max_n,
            pf_2bit_direct_max_n_from_env,
            sam_draft_enabled,
            token_recycle_enabled,
            token_recycler: TokenRecyclingDrafter::new(),
            last_verify_top4: Vec::with_capacity(32),
            cpu_delta_buf: vec![0.0f32; 32 * HIDDEN_DIM],
            cpu_binned16_buf: if exact_moe { vec![BinnedAcc16::ZERO; EXACT_MOE_MAX_M * HIDDEN_DIM] } else { Vec::new() },
            exact_pack_buf: if exact_moe { Vec::with_capacity(65_536) } else { Vec::new() },
            embed_bf16,
            markov_emb_f16,
            mxfp4_admit_hits,
            mxfp4_max_promo_step,
            copy2_promo_cap,
            step_promos_started: 0,
            expert_hist,
            expert_trace,
            expert_trace_bin,
            tree_trace,
            shield_telemetry_enabled,
            shield_telemetry: dyalith_shield::ShieldTelemetryAccumulator::new(),
            shield_trace,
            shield_dsa_scratch,
            shield_probe: if rank == 0 { shield_probe } else { None },
            counterfactual_probe: None,
            read_only_probe: false,
            active_quarantine: None,
            trace_step: 0,
            splitk_slot: 0,
            allreduce_us: 0.0,
            expert_dma_us: 0.0,
            engram_us: 0.0,
            t_attn_us: 0.0,
            t_moe_us: 0.0,
            t_head_us: 0.0,
            t_draft_us: 0.0,
            t_seed_us: 0.0,
            cold_experts_exec: 0,
            moe_layer_calls: 0,
            dprof: DecodeProf {
                enabled: std::env::var_os("VOLTA_PROF_DECODE").is_some(),
                ..DecodeProf::default()
            },
        })
    }

    /// Non-blocking ~3 ns progress poll for background `AsyncPromoPacker` -> paced `256 KiB` `COPY2` DMA -> SLRU commit!
    /// Yields DDR4 bandwidth cleanly while CPU cold-MoE is active on the same NUMA socket (`0.0%` sync stalls!).
    #[inline]
    fn poll_pending_promo(&mut self) -> Result<(), String> {
        const PROMO_MAX_YIELD_SKIPS: u32 = 8;
        let cpu_busy = self.hub.is_socket_cpu_moe_active(self.numa_node);

        // 1. If a high-priority SLRU promo was queued behind a StagingRing pack and packer is now idle, launch it first!
        if self.pending_promo.is_none() {
            if let Some((key, slot)) = self.queued_slru_promo {
                let can_submit = self.promo_packer.as_ref().map(|p| p.is_idle()).unwrap_or(false)
                    && !matches!(self.active_staging_dma, Some(ActiveStagingDma::Packing { .. }));
                if can_submit {
                    if cpu_busy && self.promo_yield_skips < PROMO_MAX_YIELD_SKIPS {
                        self.promo_yield_skips += 1;
                        self.promo_yield_events += 1;
                        return Ok(());
                    }
                    self.promo_yield_skips = 0;
                    self.queued_slru_promo = None;
                    if let Some(ref packer) = self.promo_packer {
                        packer.submit(key.layer as usize, key.expert, slot, false);
                        self.pending_promo = Some(PendingPromo::Packing { key, slot });
                    }
                }
            }
        }
        // 2. Advance active SLRU promotion (`Packing` -> `ReadyToDma` -> paced `256 KiB` `Dma` -> `commit_async_promo`)
        if let Some(PendingPromo::Packing { key, slot }) = self.pending_promo {
            if let Some(ref packer) = self.promo_packer {
                if packer.poll_done()? {
                    self.pending_promo = Some(PendingPromo::ReadyToDma { key, slot, next_chunk: 0 });
                }
            }
        }
        if let Some(PendingPromo::Dma { key, slot, sem, next_chunk }) = self.pending_promo {
            if self.dev.dma_is_done(sem) {
                if self.promo_chunk_bytes == 0 {
                    self.pending_promo = None;
                    self.experts.lru_mut().commit_async_promo(key, slot);
                    self.gpu_slot_dirty = true;
                    return Ok(());
                }
                self.pending_promo = Some(PendingPromo::ReadyToDma { key, slot, next_chunk });
            } else {
                return Ok(());
            }
        }
        if let Some(PendingPromo::ReadyToDma { key, slot, next_chunk }) = self.pending_promo {
            if cpu_busy && self.promo_yield_skips < PROMO_MAX_YIELD_SKIPS {
                self.promo_yield_skips += 1;
                self.promo_yield_events += 1;
                return Ok(());
            }
            self.promo_yield_skips = 0;
            let kicked = match &self.experts {
                ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_paced_chunk_dma_async(
                    &mut self.dev,
                    self.stg2_id,
                    slot,
                    next_chunk,
                    self.promo_chunk_bytes,
                ),
                ExpertPoolKind::Legacy(pl) => pl.kick_expert_paced_chunk_dma_async(
                    &mut self.dev,
                    self.stg2_id,
                    slot,
                    next_chunk,
                    self.promo_chunk_bytes,
                ),
            };
            if let Some(sem) = kicked {
                self.pending_promo = Some(PendingPromo::Dma {
                    key,
                    slot,
                    sem,
                    next_chunk: next_chunk + 1,
                });
            } else {
                self.pending_promo = None;
                self.experts.lru_mut().commit_async_promo(key, slot);
                self.gpu_slot_dirty = true;
            }
        }
        Ok(())
    }

    /// Non-blocking `PreemptibleStagingRing` progression (Invariants I1–I5) with STRICT SLRU PRIORITY:
    /// - Advances SLRU promo FIRST (never starved by speculative StagingRing!).
    /// - `min_valid_deadline`: earliest upcoming layer (`layer_id + 1`) whose prefetch is STILL valid!
    ///   (Fixes the off-by-1 bug that aborted every `L+1` prefetch at the end of layer `L`!)
    /// - For `TP=4` (`<= 6 MiB` = `0.38 ms`), fires ONE batched `COPY2` DMA so `L+1` finishes 100% before `MoE(L+1)`!
    fn poll_staging_and_promo(&mut self, min_valid_deadline: usize, min_pop_deadline: usize) -> Result<(), String> {
        self.poll_pending_promo()?;
        // PR #40 Pillar 2 (`OBS-25`/`OBS-26`): When `Sess-EWMA` paced prewarm queue is non-empty OR vacated
        // empty slots exist after `release_tail_slots()`, pipeline overlapped `COPY2` promos whenever socket CPU
        // cold-MoE is idle (`F3-G4 <= 3%` IMC protection!) and strictly respecting `T[epoch & 1]` safety!
        let lru_has_vacated = self.experts.lru().has_free_slots();
        let cap_allows = lru_has_vacated
            || self.mxfp4_max_promo_step == 0
            || self.step_promos_started < self.mxfp4_max_promo_step;
        if (self.copy2_promo_cap > 1 || lru_has_vacated)
            && self.experts.lru().sess_ewma_enabled()
            && self.pending_promo.is_none()
            && self.queued_slru_promo.is_none()
            && self.deferred_promo.is_none()
            && !self.hub.is_socket_cpu_moe_active(self.numa_node)
            && cap_allows
        {
            let prot = if self.gpu_route_on && min_valid_deadline < self.num_layers {
                Some(min_valid_deadline as u16)
            } else {
                None
            };
            let promo_pick = self
                .experts
                .lru_mut()
                .try_pop_paced_promo(prot)
                .or_else(|| self.experts.lru_mut().try_pop_seqmoe_prefetch(prot));
            if let Some((pk, ps)) = promo_pick {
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
        if !self.staging_prefetch_on {
            return Ok(());
        }
        let Some(stg_pref_id) = self.stg_pref_id else { return Ok(()); };

        let min_dl = min_valid_deadline as u16;
        let pop_dl = min_pop_deadline as u16;
        // 1. Advance any active staging prefetch
        match self.active_staging_dma {
            Some(ActiveStagingDma::Packing { ring_idx, vram_slot, key, deadline_layer }) => {
                if let Some(ref packer) = self.promo_packer {
                    if packer.poll_done()? {
                        if deadline_layer < min_dl {
                            // Deadline already passed before DMA started -> cancel & free staging slot immediately!
                            self.active_staging_dma = None;
                            if let Some(ref mut ring) = self.staging_ring {
                                ring.cancel_slot(ring_idx);
                            }
                            if self.pref_prof.enabled { self.pref_prof.staging_aborted += 1; }
                        } else if let ExpertPoolKind::Exact2Bit(ref p2) = self.experts {
                            // Note: `stg_pref_id` is strictly disjoint from `stg2_id` and `vram_slot` is strictly
                            // disjoint from SLRU slots -> safe to issue on FIFO COPY2 even if SLRU DMA is finishing!
                            if p2.layout.slot_total_bytes <= 6 * 1024 * 1024 {
                                let sem = p2.kick_expert_dma_async(&mut self.dev, stg_pref_id, vram_slot);
                                self.active_staging_dma = Some(ActiveStagingDma::ChunkDma {
                                    ring_idx, vram_slot, key, deadline_layer, chunk_idx: 0, sem,
                                    completes_slice: true, is_full_batch: true,
                                });
                            } else if let Some((sem, cs)) = p2.kick_expert_chunk_dma_async(&mut self.dev, stg_pref_id, vram_slot, 0) {
                                self.active_staging_dma = Some(ActiveStagingDma::ChunkDma {
                                    ring_idx, vram_slot, key, deadline_layer, chunk_idx: 0, sem,
                                    completes_slice: cs, is_full_batch: false,
                                });
                            } else {
                                self.active_staging_dma = None;
                            }
                        } else {
                            self.active_staging_dma = None;
                        }
                        // Packer is now idle -> immediately launch any queued high-priority SLRU promo!
                        self.poll_pending_promo()?;
                    }
                }
            }
            Some(ActiveStagingDma::ChunkDma { ring_idx, vram_slot, key, deadline_layer, chunk_idx, sem, completes_slice, is_full_batch }) => {
                if self.dev.dma_is_done(sem) {
                    if is_full_batch {
                        if let Some(ref mut ring) = self.staging_ring {
                            ring.mark_all_ready(ring_idx);
                        }
                        self.active_staging_dma = None;
                    } else {
                        if completes_slice {
                            if let Some(ref mut ring) = self.staging_ring {
                                ring.mark_slice_ready(ring_idx);
                            }
                        }
                        if deadline_layer < min_dl {
                            self.active_staging_dma = None;
                        } else if let ExpertPoolKind::Exact2Bit(ref p2) = self.experts {
                            if let Some((next_sem, next_cs)) = p2.kick_expert_chunk_dma_async(&mut self.dev, stg_pref_id, vram_slot, chunk_idx + 1) {
                                self.active_staging_dma = Some(ActiveStagingDma::ChunkDma {
                                    ring_idx, vram_slot, key, deadline_layer, chunk_idx: chunk_idx + 1, sem: next_sem,
                                    completes_slice: next_cs, is_full_batch: false,
                                });
                            } else {
                                self.active_staging_dma = None;
                            }
                        } else {
                            self.active_staging_dma = None;
                        }
                    }
                }
            }
            None => {}
        }

        // 2. If StagingRing is idle AND no SLRU promo needs `promo_packer`, pop next EDF future request (`>= pop_dl`)!
        let slru_needs_packer = self.queued_slru_promo.is_some()
            || matches!(self.pending_promo, Some(PendingPromo::Packing { .. }));
        if self.active_staging_dma.is_none() && !slru_needs_packer {
            let packer_idle = self.promo_packer.as_ref().map(|p| p.is_idle()).unwrap_or(false);
            if packer_idle {
                let next_req = self.staging_ring.as_mut().and_then(|ring| {
                    let (ridx, key, dl) = ring.pop_next_prefetch_for_layer(pop_dl)?;
                    Some((ridx, ring.slots[ridx].vram_slot, key, dl))
                });
                if let Some((ring_idx, vram_slot, key, deadline_layer)) = next_req {
                    if let Some(ref packer) = self.promo_packer {
                        packer.submit(key.layer as usize, key.expert, vram_slot, true);
                        self.active_staging_dma = Some(ActiveStagingDma::Packing {
                            ring_idx, vram_slot, key, deadline_layer,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Before executing GPU compute on `layer_id`, harvest/fence any in-flight staging DMA for `layer_id`
    /// (typically already done -> `0 us` wait -> marks `Ready` so `lookup_and_pin` scores a full GPU hit!).
    fn fence_staging_for_layer(&mut self, layer_id: usize) -> Result<(), String> {
        let l16 = layer_id as u16;
        match self.active_staging_dma {
            Some(ActiveStagingDma::ChunkDma { ring_idx, key, sem, completes_slice, is_full_batch, .. }) if key.layer <= l16 => {
                self.dev.dma_wait(sem)?;
                if is_full_batch {
                    if let Some(ref mut ring) = self.staging_ring {
                        ring.mark_all_ready(ring_idx);
                    }
                } else if completes_slice {
                    if let Some(ref mut ring) = self.staging_ring {
                        ring.mark_slice_ready(ring_idx);
                    }
                }
                self.active_staging_dma = None;
            }
            Some(ActiveStagingDma::Packing { ring_idx, key, .. }) if key.layer <= l16 => {
                // Expired pack on background core: if already finished, cancel cleanly now so SLRU/next layer can proceed!
                if let Some(ref packer) = self.promo_packer {
                    if packer.poll_done()? {
                        self.active_staging_dma = None;
                        if let Some(ref mut ring) = self.staging_ring {
                            ring.cancel_slot(ring_idx);
                        }
                        if self.pref_prof.enabled { self.pref_prof.staging_aborted += 1; }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Drain any in-flight `PreemptibleStagingRing` background pack/DMA (before prefill reuses `STREAM_POOL_SLOTS`!).
    fn drain_staging_prefetch(&mut self) -> Result<(), String> {
        match self.active_staging_dma.take() {
            Some(ActiveStagingDma::Packing { .. }) => {
                if let Some(ref packer) = self.promo_packer {
                    packer.wait_done()?;
                }
            }
            Some(ActiveStagingDma::ChunkDma { sem, .. }) => {
                self.dev.dma_wait(sem)?;
            }
            None => {}
        }
        if let Some(ref mut ring) = self.staging_ring {
            *ring = PreemptibleStagingRing::new(self.experts.lru().capacity() as u32, 3);
        }
        Ok(())
    }

    /// Run any legacy deferred SLRU promotion pack + async `COPY2` DMA (only when `VOLTA_ASYNC_PACK=0`).
    fn run_deferred_promo(&mut self, weights: &SafeTensorsSet) -> Result<(), String> {
        if let Some((p_key, p_slot)) = self.deferred_promo.take() {
            let t_p = Instant::now();
            match (&self.experts, &self.numa_store_2bit) {
                (ExpertPoolKind::Exact2Bit(p2), Some(ns2)) => {
                    p2.pack_to_staging_parallel(
                        &mut self.dev,
                        self.stg2_id,
                        ns2,
                        Some(self.numa_node),
                        p_key.layer as usize,
                        p_key.expert,
                        p_slot,
                        &self.cpu_pool,
                        self.rank,
                    )?;
                    let sem = p2.kick_expert_dma_async(&mut self.dev, self.stg2_id, p_slot);
                    self.pending_promo = Some(PendingPromo::Dma { key: p_key, slot: p_slot, sem, next_chunk: usize::MAX });
                }
                (ExpertPoolKind::Legacy(pl), _) => {
                    let numa_opt = if self.numa_store.is_some() { Some(self.numa_node) } else { None };
                    VramExpertPool::pack_expert_to_staging_parallel_numa(
                        &mut self.dev,
                        self.stg2_id,
                        weights,
                        self.numa_store.as_deref(),
                        numa_opt,
                        p_key.layer as usize,
                        p_key.expert,
                        &self.cpu_pool,
                        self.rank,
                    )?;
                    let sem = pl.kick_expert_dma_async(&mut self.dev, self.stg2_id, p_slot);
                    self.pending_promo = Some(PendingPromo::Dma { key: p_key, slot: p_slot, sem, next_chunk: usize::MAX });
                }
                _ => {}
            }
            let dt_p = t_p.elapsed().as_secs_f64() * 1e6;
            self.expert_dma_us += dt_p;
            if self.dprof.enabled {
                self.dprof.moe_promo_us += dt_p;
            }
        }
        Ok(())
    }

    /// Wait for any in-flight background `AsyncPromoPacker` + `COPY2` SLRU promotion (before prefill reuses `stg2_id`).
    fn drain_pending_promo(&mut self) -> Result<(), String> {
        if let Some((key, slot)) = self.queued_slru_promo.take() {
            if let Some(ref packer) = self.promo_packer {
                packer.wait_done()?;
                packer.submit(key.layer as usize, key.expert, slot, false);
                packer.wait_done()?;
                let sem = match &self.experts {
                    ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_dma_async(&mut self.dev, self.stg2_id, slot),
                    ExpertPoolKind::Legacy(pl) => pl.kick_expert_dma_async(&mut self.dev, self.stg2_id, slot),
                };
                self.dev.dma_wait(sem)?;
                self.experts.lru_mut().commit_async_promo(key, slot);
                self.gpu_slot_dirty = true;
            }
        }
        match self.pending_promo.take() {
            Some(PendingPromo::Packing { key, slot }) => {
                if let Some(ref packer) = self.promo_packer {
                    packer.wait_done()?;
                }
                let sem = match &self.experts {
                    ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_dma_async(&mut self.dev, self.stg2_id, slot),
                    ExpertPoolKind::Legacy(pl) => pl.kick_expert_dma_async(&mut self.dev, self.stg2_id, slot),
                };
                self.dev.dma_wait(sem)?;
                self.experts.lru_mut().commit_async_promo(key, slot);
                self.gpu_slot_dirty = true;
            }
            Some(PendingPromo::ReadyToDma { key, slot, mut next_chunk }) => {
                if self.promo_chunk_bytes == 0 || next_chunk == 0 {
                    let sem = match &self.experts {
                        ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_dma_async(&mut self.dev, self.stg2_id, slot),
                        ExpertPoolKind::Legacy(pl) => pl.kick_expert_dma_async(&mut self.dev, self.stg2_id, slot),
                    };
                    self.dev.dma_wait(sem)?;
                } else {
                    loop {
                        let kicked = match &self.experts {
                            ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_paced_chunk_dma_async(
                                &mut self.dev,
                                self.stg2_id,
                                slot,
                                next_chunk,
                                self.promo_chunk_bytes,
                            ),
                            ExpertPoolKind::Legacy(pl) => pl.kick_expert_paced_chunk_dma_async(
                                &mut self.dev,
                                self.stg2_id,
                                slot,
                                next_chunk,
                                self.promo_chunk_bytes,
                            ),
                        };
                        let Some(sem) = kicked else { break };
                        self.dev.dma_wait(sem)?;
                        next_chunk += 1;
                    }
                }
                self.experts.lru_mut().commit_async_promo(key, slot);
                self.gpu_slot_dirty = true;
            }
            Some(PendingPromo::Dma { key, slot, sem, mut next_chunk }) => {
                self.dev.dma_wait(sem)?;
                if self.promo_chunk_bytes > 0 && next_chunk != usize::MAX {
                    loop {
                        let kicked = match &self.experts {
                            ExpertPoolKind::Exact2Bit(p2) => p2.kick_expert_paced_chunk_dma_async(
                                &mut self.dev,
                                self.stg2_id,
                                slot,
                                next_chunk,
                                self.promo_chunk_bytes,
                            ),
                            ExpertPoolKind::Legacy(pl) => pl.kick_expert_paced_chunk_dma_async(
                                &mut self.dev,
                                self.stg2_id,
                                slot,
                                next_chunk,
                                self.promo_chunk_bytes,
                            ),
                        };
                        let Some(next_sem) = kicked else { break };
                        self.dev.dma_wait(next_sem)?;
                        next_chunk += 1;
                    }
                }
                self.experts.lru_mut().commit_async_promo(key, slot);
                self.gpu_slot_dirty = true;
            }
            None => {}
        }
        Ok(())
    }

    /// Lazily flush any un-ingested FP16 compressed KV slots `[ingested_clen..logical_clen)` into
    /// `TurboQuant512` archive + sharded 4-bit MXFP4 `index_k` right before VRAM wrap (`>16,384`) or slot save!
    fn tq_flush_pending_ingest(&mut self, src_idx: usize) -> Result<(), String> {
        let pending = self.tq_gpu.as_ref().and_then(|tq| {
            if tq.direct_vram_valid[src_idx] && tq.logical_clen[src_idx] > tq.ingested_clen[src_idx] {
                Some((tq.ingested_clen[src_idx], tq.logical_clen[src_idx] - tq.ingested_clen[src_idx]))
            } else {
                None
            }
        });
        if let Some((first_cpos, n_new)) = pending {
            self.cmd.exec(&mut self.dev)?;
            self.tq_ingest_new_slots(src_idx, first_cpos, n_new, first_cpos)?;
        }
        Ok(())
    }
}
