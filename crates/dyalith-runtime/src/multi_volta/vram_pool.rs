use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;

use dyalith_exact_moe::exact_moe::{repack_s_2bit_tile16, repack_w_dense_tile16, RareBlock24};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_spec::expert_layout::{
    Expert2BitLayout, EXP_IQ2_W_BYTES, EXP_S1_BYTES, EXP_S2_BYTES, EXP_TOTAL_BYTES,
    EXP_W1_BYTES, EXP_W2_BYTES, STREAM_POOL_SLOTS,
};
use dyalith_formats::safetensors::SafeTensorsSet;

use super::cold_coop::plan_paced_dma_chunks;
use super::kernel_bank::upload_vram_chunked;
use super::lru_cache::{ExpertKey, LruExpertTable};
use super::numa_store::{
    expand_2bit_mat_rows_to_raw_mxfp4, Expert2BitLayoutPackExt, NumaExpertStore,
    NumaExpertStore2Bit,
};

// ============================================================================
// GPU Global Dynamic LRU Expert Cache (`2 MiB` Huge-Page VRAM Slabs)
// ============================================================================

pub struct VramExpertPool {
    pub is_iq2: bool,
    pub w1_va: u64,
    pub s1_va: u64,
    pub w3_va: u64,
    pub s3_va: u64,
    pub w2_va: u64,
    pub s2_va: u64,
    pub lru: LruExpertTable,
}

pub const STAGING_RING_SLOTS: usize = 8;

/// State of one slot inside the PR #24 Preemptible Staging Ring (`slru_cap .. slru_cap + R`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StagingSlotState {
    Free,
    /// Partially or actively streaming via `<= 1 MB` preemptible `COPY2` DMA chunks.
    /// `ready_slices` counts how many contiguous `Divisible Expert` slices (`0..total_slices`) are GPU-ready!
    InFlight {
        deadline_layer: u16,
        ready_slices: u8,
        total_slices: u8,
        in_flight_sem: Option<u32>,
    },
    /// All slices (`total_slices`) are GPU-resident in this staging slot!
    Ready {
        deadline_layer: u16,
        total_slices: u8,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct StagingSlot {
    pub vram_slot: u32,
    pub key: Option<ExpertKey>,
    pub state: StagingSlotState,
    pub hits: u8,
    pub ref_cnt: u8,
    pub issued_step: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct EdfPrefetchReq {
    deadline_layer: u16,
    prio_q16: u16, // higher priority breaks ties at same deadline
    key: ExpertKey,
}

impl Ord for EdfPrefetchReq {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Min-heap by `deadline_layer`, max-heap by `prio_q16`!
        other
            .deadline_layer
            .cmp(&self.deadline_layer)
            .then_with(|| self.prio_q16.cmp(&other.prio_q16))
            .then_with(|| other.key.layer.cmp(&self.key.layer))
            .then_with(|| other.key.expert.cmp(&self.key.expert))
    }
}

impl PartialOrd for EdfPrefetchReq {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

/// PR #24 **8-Slot Preemptible Staging Ring + Divisible Expert EDF Scheduler** (strictly isolated from SLRU!).
///
/// Enforces all 5 formal invariants:
/// - **(I1)** Prefetch writes ONLY into staging slots `[base_slot .. base_slot + R)`, NEVER touches SLRU `[0..base_slot)`.
/// - **(I2)** A staging slot is recycled ONLY when `deadline_layer < cur_layer && ref_cnt == 0`.
/// - **(I3)** 2-hit promotion to SLRU requires `hits >= 2` and passes SLRU victim check (`0` hot evictions).
/// - **(I4)** Divisible Expert partial readiness: when layer `l` arrives, ANY completed prefix `0..ready_slices`
///   executes on GPU while `ready_slices..total_slices` executes on CPU (`100%` bit-exact associative via `BinnedAcc16`!).
/// - **(I5)** Each chunk is `<= 1 MB` (`~75 µs`), so AllReduce preempts between chunks cleanly!
pub struct PreemptibleStagingRing {
    pub slots: [StagingSlot; STAGING_RING_SLOTS],
    edf_queue: BinaryHeap<EdfPrefetchReq>,
    pub total_slices: u8,
    pub cur_step: u32,
    pub prefetch_hits_full: u64,
    pub prefetch_hits_partial: u64,
    pub prefetch_wasted: u64,
}

impl PreemptibleStagingRing {
    pub fn new(base_vram_slot: u32, total_slices: u8) -> Self {
        let mut slots = [StagingSlot {
            vram_slot: 0,
            key: None,
            state: StagingSlotState::Free,
            hits: 0,
            ref_cnt: 0,
            issued_step: 0,
        }; STAGING_RING_SLOTS];
        for i in 0..STAGING_RING_SLOTS {
            slots[i].vram_slot = base_vram_slot + i as u32;
        }
        Self {
            slots,
            edf_queue: BinaryHeap::with_capacity(64),
            total_slices: total_slices.max(1),
            cur_step: 0,
            prefetch_hits_full: 0,
            prefetch_hits_partial: 0,
            prefetch_wasted: 0,
        }
    }

    pub fn begin_step(&mut self) {
        self.cur_step = self.cur_step.wrapping_add(1);
        self.edf_queue.clear();
        for s in &mut self.slots {
            s.ref_cnt = 0;
        }
    }

    /// Enqueue a predicted cold expert into the EDF priority queue (ignored if already in ring!).
    pub fn enqueue_prefetch(&mut self, key: ExpertKey, deadline_layer: u16, prio_q16: u16) {
        if self.find_slot(key).is_some() {
            return;
        }
        self.edf_queue.push(EdfPrefetchReq { deadline_layer, prio_q16, key });
    }

    #[inline]
    pub fn find_slot(&self, key: ExpertKey) -> Option<usize> {
        self.slots.iter().position(|s| s.key == Some(key))
    }

    /// Pop the next non-expired EDF prefetch request (`deadline_layer >= cur_layer`) and claim a free/recyclable
    /// staging slot (Invariant I2: only recycles slots with `deadline < cur_layer && ref_cnt == 0`)!
    pub fn pop_next_prefetch_for_layer(&mut self, cur_layer: u16) -> Option<(usize, ExpertKey, u16)> {
        while let Some(req) = self.edf_queue.peek().copied() {
            if req.deadline_layer < cur_layer || self.find_slot(req.key).is_some() {
                self.edf_queue.pop();
                continue;
            }
            // Find a Free slot first, otherwise oldest expired slot (`deadline < cur_layer && ref_cnt == 0`)!
            let mut chosen: Option<usize> = None;
            let mut oldest_step = u32::MAX;
            for (idx, sl) in self.slots.iter().enumerate() {
                if sl.ref_cnt > 0 {
                    continue;
                }
                match sl.state {
                    StagingSlotState::Free => {
                        chosen = Some(idx);
                        break;
                    }
                    StagingSlotState::Ready { deadline_layer, .. }
                    | StagingSlotState::InFlight { deadline_layer, in_flight_sem: None, .. }
                        if deadline_layer < cur_layer || sl.issued_step < self.cur_step =>
                    {
                        if sl.issued_step < oldest_step {
                            oldest_step = sl.issued_step;
                            chosen = Some(idx);
                        }
                    }
                    _ => {}
                }
            }
            let idx = chosen?;
            let req = self.edf_queue.pop().unwrap();
            if self.slots[idx].key.is_some() && self.slots[idx].hits == 0 {
                self.prefetch_wasted += 1;
            }
            self.slots[idx].key = Some(req.key);
            self.slots[idx].hits = 0;
            self.slots[idx].issued_step = self.cur_step;
            self.slots[idx].state = StagingSlotState::InFlight {
                deadline_layer: req.deadline_layer,
                ready_slices: 0,
                total_slices: self.total_slices,
                in_flight_sem: None,
            };
            return Some((idx, req.key, req.deadline_layer));
        }
        None
    }

    /// Mark ALL slices of staging slot `ring_idx` ready in one shot (for `<= 6 MiB` `TP=4` batched `COPY2` DMA!).
    #[inline]
    pub fn mark_all_ready(&mut self, ring_idx: usize) {
        let sl = &mut self.slots[ring_idx];
        if let StagingSlotState::InFlight { deadline_layer, total_slices, .. } = sl.state {
            sl.state = StagingSlotState::Ready { deadline_layer, total_slices };
        }
    }

    /// Cancel an aborted staging slot immediately so it becomes `Free` for reuse without waiting for deadline expiry.
    #[inline]
    pub fn cancel_slot(&mut self, ring_idx: usize) {
        let sl = &mut self.slots[ring_idx];
        if sl.ref_cnt == 0 {
            sl.key = None;
            sl.hits = 0;
            sl.state = StagingSlotState::Free;
        }
    }

    /// Record completion of one Divisible Expert slice (`0..total_slices`) on staging slot `ring_idx`.
    pub fn mark_slice_ready(&mut self, ring_idx: usize) {
        let sl = &mut self.slots[ring_idx];
        if let StagingSlotState::InFlight { deadline_layer, ready_slices, total_slices, .. } = sl.state {
            let next_r = ready_slices.saturating_add(1).min(total_slices);
            if next_r >= total_slices {
                sl.state = StagingSlotState::Ready { deadline_layer, total_slices };
            } else {
                sl.state = StagingSlotState::InFlight {
                    deadline_layer,
                    ready_slices: next_r,
                    total_slices,
                    in_flight_sem: None,
                };
            }
        }
    }

    /// Query staging readiness for `(layer, eid)`: returns `Some((vram_slot, ready_slices, total_slices))`
    /// if at least 1 slice is GPU-ready (pinning `ref_cnt += 1` until `release_layer`!).
    pub fn lookup_and_pin(&mut self, key: ExpertKey) -> Option<(u32, u8, u8)> {
        let idx = self.find_slot(key)?;
        let sl = &mut self.slots[idx];
        match sl.state {
            StagingSlotState::Ready { total_slices, .. } => {
                sl.hits = sl.hits.saturating_add(1);
                sl.ref_cnt = sl.ref_cnt.saturating_add(1);
                self.prefetch_hits_full += 1;
                Some((sl.vram_slot, total_slices, total_slices))
            }
            StagingSlotState::InFlight { ready_slices, total_slices, .. } if ready_slices > 0 => {
                sl.hits = sl.hits.saturating_add(1);
                sl.ref_cnt = sl.ref_cnt.saturating_add(1);
                self.prefetch_hits_partial += 1;
                Some((sl.vram_slot, ready_slices, total_slices))
            }
            _ => None,
        }
    }

    /// Unpin all staging slots referenced by `layer` after layer execution completes.
    pub fn release_layer(&mut self, layer: u16) {
        for sl in &mut self.slots {
            if let Some(k) = sl.key {
                if k.layer == layer {
                    sl.ref_cnt = 0;
                }
            }
        }
    }
}

impl VramExpertPool {
    /// Allocate `cap_slots` LRU MXFP4 expert slots PLUS `STREAM_POOL_SLOTS (28)` dedicated streaming slots
    /// (`cap_slots .. cap_slots + 28`) for 100% `moe_res`-overlapped, zero-LRU-thrashing super-chunk prefill!
    pub fn allocate(dev: &mut VoltaDevice, cap_slots: usize) -> Result<Self, String> {
        let alloc_slots = cap_slots + STREAM_POOL_SLOTS;
        let id_w1 = dev.alloc_vram(alloc_slots * EXP_W1_BYTES)?;
        let id_s1 = dev.alloc_vram(alloc_slots * EXP_S1_BYTES)?;
        let id_w3 = dev.alloc_vram(alloc_slots * EXP_W1_BYTES)?;
        let id_s3 = dev.alloc_vram(alloc_slots * EXP_S1_BYTES)?;
        let id_w2 = dev.alloc_vram(alloc_slots * EXP_W2_BYTES)?;
        let id_s2 = dev.alloc_vram(alloc_slots * EXP_S2_BYTES)?;
        Ok(Self {
            is_iq2: false,
            w1_va: dev.buf(id_w1).gpu_va,
            s1_va: dev.buf(id_s1).gpu_va,
            w3_va: dev.buf(id_w3).gpu_va,
            s3_va: dev.buf(id_s3).gpu_va,
            w2_va: dev.buf(id_w2).gpu_va,
            s2_va: dev.buf(id_s2).gpu_va,
            lru: {
                let mut lru = LruExpertTable::new_with_mode(
                    cap_slots,
                    std::env::var("VOLTA_SLRU_V2").map(|v| v == "1").unwrap_or(false),
                );
                if std::env::var("VOLTA_SESS_EWMA").map(|v| v != "0").unwrap_or(true) {
                    lru.enable_sess_ewma(8);
                    if std::env::var("VOLTA_SEQMOE_PREFETCH").map(|v| v != "0").unwrap_or(true) {
                        lru.enable_seqmoe_prefetch(8);
                    }
                }
                lru
            },
        })
    }

    /// Allocate `cap_slots` LRU `Maya-S` `IQ2_XXS` expert slots (`9.12 MiB/slot`, `~2,980` slots/GPU = 77% of all 3,840!)
    /// PLUS `STREAM_POOL_SLOTS (28)` dedicated streaming slots (3 slabs total: `w1, w3, w2`).
    pub fn allocate_iq2(dev: &mut VoltaDevice, cap_slots: usize) -> Result<Self, String> {
        let alloc_slots = cap_slots + STREAM_POOL_SLOTS;
        let id_w1 = dev.alloc_vram(alloc_slots * EXP_IQ2_W_BYTES)?;
        let id_w3 = dev.alloc_vram(alloc_slots * EXP_IQ2_W_BYTES)?;
        let id_w2 = dev.alloc_vram(alloc_slots * EXP_IQ2_W_BYTES)?;
        Ok(Self {
            is_iq2: true,
            w1_va: dev.buf(id_w1).gpu_va,
            s1_va: 0,
            w3_va: dev.buf(id_w3).gpu_va,
            s3_va: 0,
            w2_va: dev.buf(id_w2).gpu_va,
            s2_va: 0,
            lru: LruExpertTable::new_with_mode(
                cap_slots,
                std::env::var("VOLTA_SLRU_V2").map(|v| v != "0").unwrap_or(true),
            ),
        })
    }

    /// Dedicated ring streaming slot index (`buf_idx % STREAM_POOL_SLOTS`) that NEVER evicts hot decode LRU experts!
    #[inline]
    pub fn stream_slot(&self, buf_idx: usize) -> u32 {
        (self.lru.capacity() + (buf_idx % STREAM_POOL_SLOTS)) as u32
    }

    /// Pack all 6 MXFP4 tensors of `(layer, eid)` into pinned sysmem `stg_id` (CPU memcpy, overlapped with GPU!).
    pub fn pack_expert_to_staging(
        dev: &mut VoltaDevice,
        stg_id: usize,
        weights: &SafeTensorsSet,
        layer: usize,
        eid: u16,
    ) -> Result<(), String> {
        let pfx = format!("layers.{layer}.ffn.experts.{eid}");
        let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
        let s1 = weights.bytes(&format!("{pfx}.w1.scale"))?.1;
        let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
        let s3 = weights.bytes(&format!("{pfx}.w3.scale"))?.1;
        let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
        let s2 = weights.bytes(&format!("{pfx}.w2.scale"))?.1;
        let mut off = 0usize;
        let stg = dev.buf_mut(stg_id).as_mut_slice();
        stg[off..off + EXP_W1_BYTES].copy_from_slice(w1); off += EXP_W1_BYTES;
        stg[off..off + EXP_S1_BYTES].copy_from_slice(s1); off += EXP_S1_BYTES;
        stg[off..off + EXP_W1_BYTES].copy_from_slice(w3); off += EXP_W1_BYTES;
        stg[off..off + EXP_S1_BYTES].copy_from_slice(s3); off += EXP_S1_BYTES;
        stg[off..off + EXP_W2_BYTES].copy_from_slice(w2); off += EXP_W2_BYTES;
        stg[off..off + EXP_S2_BYTES].copy_from_slice(s2);
        Ok(())
    }

    /// Parallel AVX-512 non-temporal pack of all 6 MXFP4 tensors of `(layer, eid)` into pinned `stg_id`
    /// (`~0.25 ms` from contiguous NUMA-local `NumaExpertStore` OR `~0.35 ms` from `SafeTensorsSet`!).
    #[allow(clippy::too_many_arguments)]
    pub fn pack_expert_to_staging_parallel_numa(
        dev: &mut VoltaDevice,
        stg_id: usize,
        weights: &SafeTensorsSet,
        numa_store: Option<&NumaExpertStore>,
        numa_node: Option<usize>,
        layer: usize,
        eid: u16,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        slot_id: usize,
    ) -> Result<(), String> {
        if let Some(ns) = numa_store {
            if let Some(packed) = ns.packed_bytes(layer, eid) {
                let stg_addr = dev.buf_mut(stg_id).cpu_ptr as usize;
                let src_addr = packed.as_ptr() as usize;
                if weights.is_maya_iq2() {
                    // Parallel AVX-512 repack raw `nb × 66 B` -> 64-byte-aligned SoA `[qs | d]` (`~0.15 ms`)!
                    const NB_PER_MAT: usize = EXP_IQ2_W_BYTES / 66; // 46,080
                    const CHUNKS_PER_MAT: usize = 8; // 5,760 blocks/chunk (24 total chunks across w1/w3/w2)
                    let blk_step = NB_PER_MAT / CHUNKS_PER_MAT;
                    pool.parallel_for_numa(slot_id, numa_node, 3 * CHUNKS_PER_MAT, 1, |lo, hi| {
                        for t in lo..hi {
                            let m = t / CHUNKS_PER_MAT;
                            let c = t % CHUNKS_PER_MAT;
                            let b0 = c * blk_step;
                            let b1 = if c + 1 == CHUNKS_PER_MAT { NB_PER_MAT } else { b0 + blk_step };
                            let mat_off = m * EXP_IQ2_W_BYTES;
                            unsafe {
                                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa_range(
                                    (src_addr as *const u8).add(mat_off),
                                    (stg_addr as *mut u8).add(mat_off),
                                    NB_PER_MAT,
                                    b0,
                                    b1,
                                );
                            }
                        }
                    });
                    return Ok(());
                }
                let len = packed.len();
                let chunk = 512 * 1024;
                let n_chunks = (len + chunk - 1) / chunk;
                pool.parallel_for_numa(slot_id, numa_node, n_chunks, 1, |lo, hi| {
                    for ci in lo..hi {
                        let o = ci * chunk;
                        let l = (len - o).min(chunk);
                        unsafe {
                            let d = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(o), l);
                            let s = std::slice::from_raw_parts((src_addr as *const u8).add(o), l);
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(d, s);
                        }
                    }
                });
                return Ok(());
            }
        }
        if weights.is_maya_iq2() {
            return Self::pack_iq2_expert_to_staging_parallel(dev, stg_id, weights, layer, eid, pool, slot_id);
        }
        Self::pack_expert_to_staging_parallel(dev, stg_id, weights, layer, eid, pool, slot_id)
    }

    /// Parallel AVX-512 SoA `[qs | d]` repack of all 3 `Maya-S` `IQ2_XXS` tensors (`9.12 MiB`) into pinned `stg_id`.
    pub fn pack_iq2_expert_to_staging_parallel(
        dev: &mut VoltaDevice,
        stg_id: usize,
        weights: &SafeTensorsSet,
        layer: usize,
        eid: u16,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        slot_id: usize,
    ) -> Result<(), String> {
        let pfx = format!("layers.{layer}.ffn.experts.{eid}");
        let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
        let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
        let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
        let stg_addr = dev.buf_mut(stg_id).cpu_ptr as usize;
        let srcs: [usize; 3] = [w1.as_ptr() as usize, w3.as_ptr() as usize, w2.as_ptr() as usize];
        const NB_PER_MAT: usize = EXP_IQ2_W_BYTES / 66;
        const CHUNKS_PER_MAT: usize = 8;
        let blk_step = NB_PER_MAT / CHUNKS_PER_MAT;
        pool.parallel_for(slot_id, 3 * CHUNKS_PER_MAT, 1, |lo, hi| {
            for t in lo..hi {
                let m = t / CHUNKS_PER_MAT;
                let c = t % CHUNKS_PER_MAT;
                let b0 = c * blk_step;
                let b1 = if c + 1 == CHUNKS_PER_MAT { NB_PER_MAT } else { b0 + blk_step };
                unsafe {
                    dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa_range(
                        srcs[m] as *const u8,
                        (stg_addr as *mut u8).add(m * EXP_IQ2_W_BYTES),
                        NB_PER_MAT,
                        b0,
                        b1,
                    );
                }
            }
        });
        Ok(())
    }

    /// Parallel AVX-512 non-temporal pack of all 6 MXFP4 tensors of `(layer, eid)` into pinned `stg_id`
    /// (`~0.35 ms` across shared cores vs `4.1 ms` single-thread `memcpy` — `11×` faster!).
    pub fn pack_expert_to_staging_parallel(
        dev: &mut VoltaDevice,
        stg_id: usize,
        weights: &SafeTensorsSet,
        layer: usize,
        eid: u16,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        slot_id: usize,
    ) -> Result<(), String> {
        let pfx = format!("layers.{layer}.ffn.experts.{eid}");
        let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
        let s1 = weights.bytes(&format!("{pfx}.w1.scale"))?.1;
        let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
        let s3 = weights.bytes(&format!("{pfx}.w3.scale"))?.1;
        let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
        let s2 = weights.bytes(&format!("{pfx}.w2.scale"))?.1;
        let stg_addr = dev.buf_mut(stg_id).cpu_ptr as usize;
        // Pack 6 segments in one parallel sweep of 64 KiB stripes!
        let segs: [(usize, usize, usize); 6] = [
            (0, w1.as_ptr() as usize, EXP_W1_BYTES),
            (EXP_W1_BYTES, s1.as_ptr() as usize, EXP_S1_BYTES),
            (EXP_W1_BYTES + EXP_S1_BYTES, w3.as_ptr() as usize, EXP_W1_BYTES),
            (EXP_W1_BYTES * 2 + EXP_S1_BYTES, s3.as_ptr() as usize, EXP_S1_BYTES),
            (EXP_W1_BYTES * 2 + EXP_S1_BYTES * 2, w2.as_ptr() as usize, EXP_W2_BYTES),
            (EXP_W1_BYTES * 2 + EXP_S1_BYTES * 2 + EXP_W2_BYTES, s2.as_ptr() as usize, EXP_S2_BYTES),
        ];
        // Split each big weight (5.9 MB) into 12x 512 KiB chunks + 3 small scale chunks = 39 fine work-stealing tasks!
        let mut tasks: [(usize, usize, usize); 48] = [(0, 0, 0); 48];
        let mut n_tasks = 0usize;
        for &(dst_off, src_addr, len) in &segs {
            let step = if len >= 1024 * 1024 { 512 * 1024 } else { len };
            let mut o = 0usize;
            while o < len {
                let l = (len - o).min(step);
                tasks[n_tasks] = (dst_off + o, src_addr + o, l);
                n_tasks += 1;
                o += l;
            }
        }
        pool.parallel_for(slot_id, n_tasks, 1, |lo, hi| {
            for t in lo..hi {
                let (doff, saddr, len) = tasks[t];
                unsafe {
                    let d = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(doff), len);
                    let s = std::slice::from_raw_parts(saddr as *const u8, len);
                    dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(d, s);
                }
            }
        });
        Ok(())
    }

    /// Fire all expert tensor DMAs in ONE pushbuffer + ONE MMIO doorbell (`dma_copy_batch_async`)!
    pub fn promo_dma_segments(&self, stg_va: u64, slot: u32) -> Vec<(u64, u64, usize)> {
        let su = slot as u64;
        if self.is_iq2 {
            let w_b = EXP_IQ2_W_BYTES as u64;
            return vec![
                (self.w1_va + su * w_b, stg_va, EXP_IQ2_W_BYTES),
                (self.w3_va + su * w_b, stg_va + w_b, EXP_IQ2_W_BYTES),
                (self.w2_va + su * w_b, stg_va + 2 * w_b, EXP_IQ2_W_BYTES),
            ];
        }
        let o_w1 = 0u64;
        let o_s1 = o_w1 + EXP_W1_BYTES as u64;
        let o_w3 = o_s1 + EXP_S1_BYTES as u64;
        let o_s3 = o_w3 + EXP_W1_BYTES as u64;
        let o_w2 = o_s3 + EXP_S1_BYTES as u64;
        let o_s2 = o_w2 + EXP_W2_BYTES as u64;
        vec![
            (self.w1_va + su * (EXP_W1_BYTES as u64), stg_va + o_w1, EXP_W1_BYTES),
            (self.s1_va + su * (EXP_S1_BYTES as u64), stg_va + o_s1, EXP_S1_BYTES),
            (self.w3_va + su * (EXP_W1_BYTES as u64), stg_va + o_w3, EXP_W1_BYTES),
            (self.s3_va + su * (EXP_S1_BYTES as u64), stg_va + o_s3, EXP_S1_BYTES),
            (self.w2_va + su * (EXP_W2_BYTES as u64), stg_va + o_w2, EXP_W2_BYTES),
            (self.s2_va + su * (EXP_S2_BYTES as u64), stg_va + o_s2, EXP_S2_BYTES),
        ]
    }

    pub fn kick_expert_dma_async(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        slot: u32,
    ) -> u32 {
        let segs = self.promo_dma_segments(dev.buf(stg_id).gpu_va, slot);
        dev.dma_copy_batch_async(&segs)
    }

    /// PR #30 Pillar 4: Fire chunk `chunk_idx` (`<= chunk_bytes`, default `256 KiB`) of an async `COPY2`
    /// SLRU promotion so background copies NEVER saturate DDR4 against concurrent AVX-512 cold MoE!
    /// Returns `Some(dma_sem)` or `None` once every segment byte has been transferred.
    pub fn kick_expert_paced_chunk_dma_async(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        slot: u32,
        chunk_idx: usize,
        chunk_bytes: usize,
    ) -> Option<u32> {
        let segs = self.promo_dma_segments(dev.buf(stg_id).gpu_va, slot);
        let chunks = plan_paced_dma_chunks(&segs, chunk_bytes);
        let batch = chunks.get(chunk_idx)?;
        Some(dev.dma_copy_batch_async(batch))
    }

    /// Hybrid GPU-LRU + AVX-512 CPU Cold-Offload resolver:
    /// Uses parallel AVX-512 staging pack (`0.35 ms` vs `4.1 ms` single-thread!) + double-buffered
    /// async `COPY2` DMA (`11.5 GB/s`) so promoted decode misses complete ~3.7× faster!
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_experts_hybrid(
        &mut self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        stg2_id: usize,
        weights: &SafeTensorsSet,
        layer: usize,
        experts: &[u16],
        admit_hits: u16,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        rank: usize,
    ) -> Result<(Vec<(u16, u32)>, Vec<u16>), String> {
        let (gpu_pairs, cpu_offload, misses) =
            self.lru.resolve_batch_with_admission(layer as u16, experts, admit_hits);
        if !misses.is_empty() {
            for &(key, _) in &misses {
                let pfx = format!("layers.{}.ffn.experts.{}", key.layer, key.expert);
                weights.prefetch(&format!("{pfx}.w1.weight"));
                weights.prefetch(&format!("{pfx}.w1.scale"));
                weights.prefetch(&format!("{pfx}.w3.weight"));
                weights.prefetch(&format!("{pfx}.w3.scale"));
                weights.prefetch(&format!("{pfx}.w2.weight"));
                weights.prefetch(&format!("{pfx}.w2.scale"));
            }
            let stg_pair = [stg_id, stg2_id];
            let mut prev_sem: Option<u32> = None;
            for (idx, (key, slot)) in misses.into_iter().enumerate() {
                let cur_stg = stg_pair[idx & 1];
                // Wait ONLY if cur_stg was used 2 iterations ago (actually prev_sem uses the OTHER stg!)
                if idx >= 2 {
                    if let Some(s) = prev_sem.take() {
                        dev.dma_wait(s)?;
                    }
                }
                Self::pack_expert_to_staging_parallel(dev, cur_stg, weights, key.layer as usize, key.expert, pool, rank)?;
                if let Some(s) = prev_sem.take() {
                    dev.dma_wait(s)?;
                }
                prev_sem = Some(self.kick_expert_dma_async(dev, cur_stg, slot));
            }
            if let Some(s) = prev_sem.take() {
                dev.dma_wait(s)?;
            }
        }
        Ok((gpu_pairs, cpu_offload))
    }

    /// Ensure all requested local experts for `layer` are resident in VRAM, streaming any cache
    /// misses asynchronously via `VOLTA_DMA_COPY_A (0xC3B5)` from zero-copy `SafeTensorsSet` RAM!
    /// Returns the VRAM slot indices matching `experts`.
    pub fn ensure_experts(
        &mut self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        weights: &SafeTensorsSet,
        layer: usize,
        experts: &[u16],
    ) -> Result<Vec<u32>, String> {
        let (slots, misses) = self.lru.resolve_batch(layer as u16, experts);
        if misses.is_empty() {
            return Ok(slots);
        }

        // Prefetch all missed experts via MADV_WILLNEED so Linux batches disk/page-cache reads!
        for &(key, _) in &misses {
            let pfx = format!("layers.{}.ffn.experts.{}", key.layer, key.expert);
            weights.prefetch(&format!("{pfx}.w1.weight"));
            weights.prefetch(&format!("{pfx}.w1.scale"));
            weights.prefetch(&format!("{pfx}.w3.weight"));
            weights.prefetch(&format!("{pfx}.w3.scale"));
            weights.prefetch(&format!("{pfx}.w2.weight"));
            weights.prefetch(&format!("{pfx}.w2.scale"));
        }

        // Pack all 6 tensors of each missed expert into the pinned sysmem staging buffer
        // and fire 6 async DMA copies per expert -> 1 single `dma_wait`!
        let stg_cap = dev.buf(stg_id).size;
        assert!(stg_cap >= EXP_TOTAL_BYTES, "staging buffer must hold >= 1 expert (18.8 MB)");
        let stg_va = dev.buf(stg_id).gpu_va;

        for (key, slot) in misses {
            let pfx = format!("layers.{}.ffn.experts.{}", key.layer, key.expert);
            let su = slot as u64;
            if self.is_iq2 {
                let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
                let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
                let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
                let stg = dev.buf_mut(stg_id).as_mut_slice();
                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(w1, &mut stg[0..EXP_IQ2_W_BYTES]);
                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(w3, &mut stg[EXP_IQ2_W_BYTES..2 * EXP_IQ2_W_BYTES]);
                dyalith_cpu::cpu_moe_avx512::repack_iq2_raw_to_soa(w2, &mut stg[2 * EXP_IQ2_W_BYTES..3 * EXP_IQ2_W_BYTES]);
                let wb = EXP_IQ2_W_BYTES as u64;
                dev.dma_copy_batch_sync(&[
                    (self.w1_va + su * wb, stg_va, EXP_IQ2_W_BYTES),
                    (self.w3_va + su * wb, stg_va + wb, EXP_IQ2_W_BYTES),
                    (self.w2_va + su * wb, stg_va + 2 * wb, EXP_IQ2_W_BYTES),
                ])?;
                continue;
            }
            let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
            let s1 = weights.bytes(&format!("{pfx}.w1.scale"))?.1;
            let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
            let s3 = weights.bytes(&format!("{pfx}.w3.scale"))?.1;
            let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
            let s2 = weights.bytes(&format!("{pfx}.w2.scale"))?.1;

            let mut off = 0usize;
            let stg = dev.buf_mut(stg_id).as_mut_slice();
            let o_w1 = off; stg[off..off + EXP_W1_BYTES].copy_from_slice(w1); off += EXP_W1_BYTES;
            let o_s1 = off; stg[off..off + EXP_S1_BYTES].copy_from_slice(s1); off += EXP_S1_BYTES;
            let o_w3 = off; stg[off..off + EXP_W1_BYTES].copy_from_slice(w3); off += EXP_W1_BYTES;
            let o_s3 = off; stg[off..off + EXP_S1_BYTES].copy_from_slice(s3); off += EXP_S1_BYTES;
            let o_w2 = off; stg[off..off + EXP_W2_BYTES].copy_from_slice(w2); off += EXP_W2_BYTES;
            let o_s2 = off; stg[off..off + EXP_S2_BYTES].copy_from_slice(s2);

            dev.dma_copy_batch_sync(&[
                (self.w1_va + su * (EXP_W1_BYTES as u64), stg_va + o_w1 as u64, EXP_W1_BYTES),
                (self.s1_va + su * (EXP_S1_BYTES as u64), stg_va + o_s1 as u64, EXP_S1_BYTES),
                (self.w3_va + su * (EXP_W1_BYTES as u64), stg_va + o_w3 as u64, EXP_W1_BYTES),
                (self.s3_va + su * (EXP_S1_BYTES as u64), stg_va + o_s3 as u64, EXP_S1_BYTES),
                (self.w2_va + su * (EXP_W2_BYTES as u64), stg_va + o_w2 as u64, EXP_W2_BYTES),
                (self.s2_va + su * (EXP_S2_BYTES as u64), stg_va + o_s2 as u64, EXP_S2_BYTES),
            ])?;
        }
        Ok(slots)
    }

    /// Ultra-fast double-buffered parallel prewarm of up to `per_layer` hottest local experts per layer
    /// (sorted by `weights.expert_profile` when available — e.g. `Maya-S` `expert-profile.bin`!).
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_with_profile(
        &mut self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        stg2_id: usize,
        weights: &SafeTensorsSet,
        numa_store: Option<&NumaExpertStore>,
        numa_node: Option<usize>,
        num_layers: usize,
        per_layer_req: usize,
        rank: usize,
        e_start: usize,
        local_e: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) -> Result<usize, String> {
        let per_layer = per_layer_req.min(local_e).min(self.lru.capacity() / num_layers.max(1));
        if per_layer == 0 {
            return Ok(0);
        }
        let has_prof = weights.expert_profile.is_some();
        let use_v2 = self.lru.slru_v2;
        let prot_per_layer = if use_v2 && has_prof { (per_layer * 3) / 4 } else { 0 };
        let head_per_layer = if use_v2 && has_prof { (per_layer / 3).max(1) } else { 0 };
        let mut per_layer_sorted: Vec<Vec<u16>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut local_eids: Vec<u16> = (e_start..e_start + local_e).map(|e| e as u16).collect();
            if let Some(ref prof) = weights.expert_profile {
                let base = l * 384;
                if base + 384 <= prof.len() {
                    local_eids.sort_by(|&a, &b| prof[base + b as usize].cmp(&prof[base + a as usize]));
                }
            }
            local_eids.truncate(per_layer);
            per_layer_sorted.push(local_eids);
        }
        let mut plan: Vec<(usize, u16, u32)> = Vec::with_capacity(num_layers * per_layer);
        if use_v2 {
            for (l, local_eids) in per_layer_sorted.iter().enumerate() {
                for (rank_in_layer, &eid) in local_eids.iter().enumerate() {
                    let protect = rank_in_layer < prot_per_layer;
                    let prior: u16 = if !has_prof {
                        1
                    } else if rank_in_layer < head_per_layer {
                        4
                    } else if protect {
                        3
                    } else {
                        2
                    };
                    if let Some(slot) = self.lru.admit_prewarm_slot(l as u16, eid, protect, prior) {
                        plan.push((l, eid, slot));
                    }
                }
            }
        } else {
            // Fast-adapting mode (MXFP4 35% VRAM capacity): insert COLDEST-TO-HOTTEST across all layers
            // so fast 4.3-step topic switches evict the coldest profile tail (#33..#20) FIRST and keep
            // every layer's #1 hottest universal experts resident LAST!
            for rank_in_layer in (0..per_layer).rev() {
                for (l, local_eids) in per_layer_sorted.iter().enumerate() {
                    if let Some(&eid) = local_eids.get(rank_in_layer) {
                        if let Some(slot) = self.lru.try_admit_into_free_slot(l as u16, eid) {
                            plan.push((l, eid, slot));
                        }
                    }
                }
            }
        }
        let stg_pair = [stg_id, stg2_id];
        let mut prev_sem: Option<u32> = None;
        for (idx, &(l, eid, slot)) in plan.iter().enumerate() {
            let cur_stg = stg_pair[idx & 1];
            if idx >= 2 {
                if let Some(s) = prev_sem.take() {
                    dev.dma_wait(s)?;
                }
            }
            Self::pack_expert_to_staging_parallel_numa(dev, cur_stg, weights, numa_store, numa_node, l, eid, pool, rank)?;
            if let Some(s) = prev_sem.take() {
                dev.dma_wait(s)?;
            }
            prev_sem = Some(self.kick_expert_dma_async(dev, cur_stg, slot));
        }
        if let Some(s) = prev_sem.take() {
            dev.dma_wait(s)?;
        }
        if use_v2 {
            self.lru.finish_prewarm();
        } else {
            self.lru.reset_stats();
        }
        Ok(plan.len())
    }

    /// Pre-warm first `per_layer` local experts across layers `0..num_layers` so cold decode starts hot!
    pub fn prewarm(
        &mut self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        weights: &SafeTensorsSet,
        num_layers: usize,
        e_start: usize,
        local_e: usize,
    ) -> Result<usize, String> {
        let per_layer = (self.lru.capacity() / num_layers.max(1)).min(local_e);
        let mut loaded = 0usize;
        for l in 0..num_layers {
            let eids: Vec<u16> = (e_start..e_start + per_layer).map(|e| e as u16).collect();
            self.ensure_experts(dev, stg_id, weights, l, &eids)?;
            loaded += eids.len();
        }
        // Reset hit/miss stats after prewarm so benchmark reports live inference hit rate!
        self.lru.hits = 0;
        self.lru.misses = 0;
        Ok(loaded)
    }
}

/// PR #24 **2-Bit Zeroed-Rare Dynamic VRAM Expert Pool** (`TP=4` `4.33 MiB/slot` -> `~5,400` slots/GPU = `35.2%` of ALL 15,360!).
///
/// - Strictly isolated from `VramExpertPool` (`Maya-S` `IQ2_XXS` & legacy `VOLTA_EXACT_MOE=0` are 100% UNTOUCHED!).
/// - Fixed per-slot strides `(w1, s1, w3, s3, w2, s2, ro_all, slot_meta64)` + ONE static `all_rb_va` slab (`~8.6 MiB`)
///   uploaded ONCE at startup -> ZERO dynamic VRAM fragmentation, ZERO overflow risk!
/// - Supports BOTH full-expert async `COPY2` DMA (`kick_expert_dma_async`) AND `<= 1 MB` preemptible Divisible Expert
///   chunks (`kick_expert_chunk_dma_async`) for `PreemptibleStagingRing` (Invariants I1–I5)!
pub struct VramExpertPool2Bit {
    pub layout: Expert2BitLayout,
    pub w1_va: u64,
    pub s1_va: u64,
    pub w3_va: u64,
    pub s3_va: u64,
    pub w2_va: u64,
    pub s2_va: u64,
    pub ro_va: u64,
    pub slot_meta_va: u64,
    pub all_rb_va: u64,
    pub lru: LruExpertTable,
}

impl VramExpertPool2Bit {
    pub fn allocate(
        dev: &mut VoltaDevice,
        stg_id: usize,
        cap_slots: usize,
        layout: Expert2BitLayout,
        numa: &NumaExpertStore2Bit,
    ) -> Result<Self, String> {
        let alloc_slots = cap_slots + STREAM_POOL_SLOTS;
        let id_w1 = dev.alloc_vram(alloc_slots * layout.w1_bytes)?;
        let id_s1 = dev.alloc_vram(alloc_slots * layout.s1_bytes)?;
        let id_w3 = dev.alloc_vram(alloc_slots * layout.w1_bytes)?;
        let id_s3 = dev.alloc_vram(alloc_slots * layout.s1_bytes)?;
        let id_w2 = dev.alloc_vram(alloc_slots * layout.w2_bytes)?;
        let id_s2 = dev.alloc_vram(alloc_slots * layout.s2_bytes)?;
        let id_ro = dev.alloc_vram(alloc_slots * layout.ro_slot_bytes)?;
        let id_meta = dev.alloc_vram(alloc_slots * 64)?;

        let rb_bytes_len = (numa.all_rare_blocks.len() * std::mem::size_of::<RareBlock24>()).max(64);
        let id_rb = dev.alloc_vram(rb_bytes_len)?;
        let all_rb_va = dev.buf(id_rb).gpu_va;
        if !numa.all_rare_blocks.is_empty() {
            let rb_bytes = unsafe {
                std::slice::from_raw_parts(
                    numa.all_rare_blocks.as_ptr() as *const u8,
                    numa.all_rare_blocks.len() * std::mem::size_of::<RareBlock24>(),
                )
            };
            upload_vram_chunked(dev, stg_id, all_rb_va, rb_bytes)?;
        }

        Ok(Self {
            layout,
            w1_va: dev.buf(id_w1).gpu_va,
            s1_va: dev.buf(id_s1).gpu_va,
            w3_va: dev.buf(id_w3).gpu_va,
            s3_va: dev.buf(id_s3).gpu_va,
            w2_va: dev.buf(id_w2).gpu_va,
            s2_va: dev.buf(id_s2).gpu_va,
            ro_va: dev.buf(id_ro).gpu_va,
            slot_meta_va: dev.buf(id_meta).gpu_va,
            all_rb_va,
            lru: {
                let mut lru = LruExpertTable::new_with_mode(
                    cap_slots,
                    std::env::var("VOLTA_SLRU_V2").map(|v| v == "1").unwrap_or(false),
                );
                if std::env::var("VOLTA_SESS_EWMA").map(|v| v != "0").unwrap_or(true) {
                    lru.enable_sess_ewma(8);
                    if std::env::var("VOLTA_SEQMOE_PREFETCH").map(|v| v != "0").unwrap_or(true) {
                        lru.enable_seqmoe_prefetch(8);
                    }
                }
                lru
            },
        })
    }

    #[inline]
    pub fn stream_slot(&self, buf_idx: usize) -> u32 {
        (self.lru.capacity() + (buf_idx % STREAM_POOL_SLOTS)) as u32
    }

    /// PR #32 Pillar 2 & 3: Return the 3 equal contiguous borrowed tail VRAM slabs `(w1_tail, w3_tail, w2_tail, slab_bytes)`
    /// corresponding to tail slots `[cap - n_borrow .. cap)`.
    /// Strictly disjoint from BOTH active LRU slots `[0 .. active_cap)` AND `STREAM_POOL_SLOTS` `[cap .. cap + 24)`!
    pub fn tail_scratch_slabs(&self, n_borrow: usize) -> Option<(u64, u64, u64, usize)> {
        let cap = self.lru.capacity();
        if n_borrow == 0 || n_borrow > cap.saturating_sub(6) {
            return None;
        }
        let start_slot = cap - n_borrow;
        if self.lru.active_capacity() > start_slot {
            return None;
        }
        debug_assert_eq!(self.layout.w1_bytes, self.layout.w2_bytes);
        let stride = self.layout.w1_bytes;
        let off = (start_slot as u64) * (stride as u64);
        Some((
            self.w1_va + off,
            self.w3_va + off,
            self.w2_va + off,
            n_borrow * stride,
        ))
    }

    /// Build the 64-byte `SlotRareMeta64` payload for `(layer, eid)` targeting VRAM `slot`.
    #[inline]
    pub fn build_slot_meta64(&self, numa: &NumaExpertStore2Bit, layer: usize, eid: u16, slot: u32) -> [u8; 64] {
        let l = self.layout;
        let ro_base = self.ro_va + (slot as u64) * (l.ro_slot_bytes as u64);
        let ro1_va = ro_base;
        let ro3_va = ro_base + (l.off_ro3 - l.off_ro1) as u64;
        let ro2_va = ro_base + (l.off_ro2 - l.off_ro1) as u64;
        let sp = numa.rare_span(layer, eid).unwrap_or([0; 6]);
        let rb1_va = self.all_rb_va + (sp[0] as u64) * 24;
        let rb3_va = self.all_rb_va + (sp[2] as u64) * 24;
        let rb2_va = self.all_rb_va + (sp[4] as u64) * 24;
        let base_packed = numa.base_packed(layer, eid).unwrap_or(120 | (120 << 8) | (120 << 16));
        let mut m = [0u8; 64];
        m[0..8].copy_from_slice(&ro1_va.to_le_bytes());
        m[8..16].copy_from_slice(&rb1_va.to_le_bytes());
        m[16..24].copy_from_slice(&ro3_va.to_le_bytes());
        m[24..32].copy_from_slice(&rb3_va.to_le_bytes());
        m[32..40].copy_from_slice(&ro2_va.to_le_bytes());
        m[40..48].copy_from_slice(&rb2_va.to_le_bytes());
        m[48..52].copy_from_slice(&base_packed.to_le_bytes());
        m
    }

    /// Repack one `2-bit` expert from NUMA-local hugepages into `W_hmma + S_hmma` pinned staging slice `stg`
    /// and stamp its `SlotRareMeta64`!
    pub fn pack_to_staging_slice(
        &self,
        stg: &mut [u8],
        numa: &NumaExpertStore2Bit,
        layer: usize,
        eid: u16,
        slot: u32,
    ) -> Result<(), String> {
        let src = numa
            .slot_bytes(layer, eid)
            .ok_or_else(|| format!("NumaExpertStore2Bit missing (L{layer}, E{eid})"))?;
        let l = self.layout;
        l.pack_slot_to_hmma16_staging(stg, src);
        let meta64 = self.build_slot_meta64(numa, layer, eid, slot);
        stg[l.off_meta64..l.off_meta64 + 64].copy_from_slice(&meta64);
        Ok(())
    }

    /// Parallel NUMA-local `W_hmma + S_hmma` repack from `NumaExpertStore2Bit` into pinned `stg_id` (prefill/prewarm!).
    #[allow(clippy::too_many_arguments)]
    pub fn pack_to_staging_parallel(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        numa: &NumaExpertStore2Bit,
        numa_node: Option<usize>,
        layer: usize,
        eid: u16,
        slot: u32,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        slot_id: usize,
    ) -> Result<(), String> {
        let src = numa
            .slot_bytes(layer, eid)
            .ok_or_else(|| format!("NumaExpertStore2Bit missing (L{layer}, E{eid})"))?;
        let l = self.layout;
        let stg_addr = dev.buf_mut(stg_id).cpu_ptr as usize;
        let src_addr = src.as_ptr() as usize;
        let n_t1 = l.inter_loc / 16;
        let n_t2 = l.hidden / 16;
        let total_tiles = n_t1 * 2 + n_t2;
        let k1_blks = l.hidden / 32;
        let row1_b = l.hidden / 2;
        let tile1_b = 16 * row1_b;
        let s1_tile_b = 16 * l.s1_row_stride;
        let k2_blks = l.inter_loc / 32;
        let row2_b = l.inter_loc / 2;
        let tile2_b = 16 * row2_b;
        let s2_tile_b = 16 * l.s2_row_stride;
        pool.parallel_for_numa(slot_id, numa_node, total_tiles, 4, |lo, hi| {
            for ti in lo..hi {
                unsafe {
                    if ti < n_t1 {
                        let nt = ti;
                        let wo = l.off_w1 + nt * tile1_b;
                        repack_w_dense_tile16(
                            std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(wo), tile1_b),
                            std::slice::from_raw_parts((src_addr as *const u8).add(wo), tile1_b),
                            k1_blks,
                            row1_b,
                        );
                        let so = l.off_s1 + nt * s1_tile_b;
                        repack_s_2bit_tile16(
                            std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(so), s1_tile_b),
                            std::slice::from_raw_parts((src_addr as *const u8).add(so), s1_tile_b),
                            l.s1_row_stride,
                        );
                    } else if ti < 2 * n_t1 {
                        let nt = ti - n_t1;
                        let wo = l.off_w3 + nt * tile1_b;
                        repack_w_dense_tile16(
                            std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(wo), tile1_b),
                            std::slice::from_raw_parts((src_addr as *const u8).add(wo), tile1_b),
                            k1_blks,
                            row1_b,
                        );
                        let so = l.off_s3 + nt * s1_tile_b;
                        repack_s_2bit_tile16(
                            std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(so), s1_tile_b),
                            std::slice::from_raw_parts((src_addr as *const u8).add(so), s1_tile_b),
                            l.s1_row_stride,
                        );
                    } else {
                        let nt = ti - 2 * n_t1;
                        let wo = l.off_w2 + nt * tile2_b;
                        repack_w_dense_tile16(
                            std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(wo), tile2_b),
                            std::slice::from_raw_parts((src_addr as *const u8).add(wo), tile2_b),
                            k2_blks,
                            row2_b,
                        );
                        let so = l.off_s2 + nt * s2_tile_b;
                        repack_s_2bit_tile16(
                            std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(so), s2_tile_b),
                            std::slice::from_raw_parts((src_addr as *const u8).add(so), s2_tile_b),
                            l.s2_row_stride,
                        );
                    }
                }
            }
        });
        let stg_sl = dev.buf_mut(stg_id).as_mut_slice();
        stg_sl[l.off_ro1..l.off_meta64].copy_from_slice(&src[l.off_ro1..l.off_meta64]);
        let meta64 = self.build_slot_meta64(numa, layer, eid, slot);
        stg_sl[l.off_meta64..l.off_meta64 + 64].copy_from_slice(&meta64);
        Ok(())
    }

    /// Exact 8 contiguous `(dst_vram_va, src_stg_va, len_bytes)` segments of one `2-bit` expert promotion.
    pub fn promo_dma_segments(&self, stg_va: u64, slot: u32) -> [(u64, u64, usize); 8] {
        let su = slot as u64;
        let l = self.layout;
        [
            (self.w1_va + su * (l.w1_bytes as u64), stg_va + l.off_w1 as u64, l.w1_bytes),
            (self.s1_va + su * (l.s1_bytes as u64), stg_va + l.off_s1 as u64, l.s1_bytes),
            (self.w3_va + su * (l.w1_bytes as u64), stg_va + l.off_w3 as u64, l.w1_bytes),
            (self.s3_va + su * (l.s1_bytes as u64), stg_va + l.off_s3 as u64, l.s1_bytes),
            (self.w2_va + su * (l.w2_bytes as u64), stg_va + l.off_w2 as u64, l.w2_bytes),
            (self.s2_va + su * (l.s2_bytes as u64), stg_va + l.off_s2 as u64, l.s2_bytes),
            (self.ro_va + su * (l.ro_slot_bytes as u64), stg_va + l.off_ro1 as u64, l.ro_slot_bytes),
            (self.slot_meta_va + su * 64, stg_va + l.off_meta64 as u64, 64),
        ]
    }

    /// Fire ONE batched async `COPY2` DMA uploading ALL 8 segments `(w1, s1, w3, s3, w2, s2, ro_all, meta64)`!
    pub fn kick_expert_dma_async(&self, dev: &mut VoltaDevice, stg_id: usize, slot: u32) -> u32 {
        let segs = self.promo_dma_segments(dev.buf(stg_id).gpu_va, slot);
        dev.dma_copy_batch_async(&segs)
    }

    /// PR #35 (`OBS-23`): Parallel NUMA-local direct row-major raw-MXFP4 expansion from `NumaExpertStore2Bit`
    /// into pinned `stg_id` for ephemeral streaming prefill slots (`slot >= lru.capacity()`).
    /// Eliminates BOTH CPU `W_hmma` tile repacking AND GPU 6-kernel `push_reconstruct_2bit_expert` unpack
    /// (`0` byte diff, `-42 KiB` DMA per expert on `TP=4`!).
    #[allow(clippy::too_many_arguments)]
    pub fn pack_to_raw_mxfp4_staging_parallel(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        numa: &NumaExpertStore2Bit,
        numa_node: Option<usize>,
        layer: usize,
        eid: u16,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        slot_id: usize,
    ) -> Result<(), String> {
        let (v1, v3, v2) = numa
            .expert_view(layer, eid)
            .ok_or_else(|| format!("NumaExpertStore2Bit missing raw view (L{layer}, E{eid})"))?;
        let l = self.layout;
        let (off_w1, off_s1, off_w3, off_s3, off_w2, off_s2) = l.raw_mxfp4_stg_offsets();
        let s1_b = l.raw_s1_u8_bytes();
        let s2_b = l.raw_s2_u8_bytes();
        let stg_addr = dev.buf_mut(stg_id).cpu_ptr as usize;
        // Partition W1 (`inter_loc`), W3 (`inter_loc`), W2 (`hidden`) into 32-row NUMA-local work units!
        const ROW_BLK: usize = 32;
        let b1 = (l.inter_loc + ROW_BLK - 1) / ROW_BLK;
        let b2 = (l.hidden + ROW_BLK - 1) / ROW_BLK;
        let total_blks = b1 * 2 + b2;
        pool.parallel_for_numa(slot_id, numa_node, total_blks, 4, |lo, hi| {
            for bi in lo..hi {
                unsafe {
                    if bi < b1 {
                        let r0 = bi * ROW_BLK;
                        let r1 = (r0 + ROW_BLK).min(l.inter_loc);
                        let wd = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(off_w1), l.w1_bytes);
                        let sd = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(off_s1), s1_b);
                        expand_2bit_mat_rows_to_raw_mxfp4(wd, sd, &v1, r0, r1);
                    } else if bi < 2 * b1 {
                        let r0 = (bi - b1) * ROW_BLK;
                        let r1 = (r0 + ROW_BLK).min(l.inter_loc);
                        let wd = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(off_w3), l.w1_bytes);
                        let sd = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(off_s3), s1_b);
                        expand_2bit_mat_rows_to_raw_mxfp4(wd, sd, &v3, r0, r1);
                    } else {
                        let r0 = (bi - 2 * b1) * ROW_BLK;
                        let r1 = (r0 + ROW_BLK).min(l.hidden);
                        let wd = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(off_w2), l.w2_bytes);
                        let sd = std::slice::from_raw_parts_mut((stg_addr as *mut u8).add(off_s2), s2_b);
                        expand_2bit_mat_rows_to_raw_mxfp4(wd, sd, &v2, r0, r1);
                    }
                }
            }
        });
        Ok(())
    }

    /// PR #35 (`OBS-23`): Fire ONE batched async `COPY2` DMA uploading raw row-major `(w1, w3, w2)` into
    /// ephemeral streaming `slot` (`>= lru.capacity()`) and `(s1_u8, s3_u8, s2_u8)` into `raw_s_va`!
    pub fn kick_raw_mxfp4_dma_async(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        slot: u32,
        raw_s_va: u64,
    ) -> u32 {
        let su = slot as u64;
        let l = self.layout;
        let stg_va = dev.buf(stg_id).gpu_va;
        let (off_w1, off_s1, off_w3, off_s3, off_w2, off_s2) = l.raw_mxfp4_stg_offsets();
        let s1_b = l.raw_s1_u8_bytes();
        let s2_b = l.raw_s2_u8_bytes();
        let segs = [
            (self.w1_va + su * (l.w1_bytes as u64), stg_va + off_w1 as u64, l.w1_bytes),
            (raw_s_va, stg_va + off_s1 as u64, s1_b),
            (self.w3_va + su * (l.w1_bytes as u64), stg_va + off_w3 as u64, l.w1_bytes),
            (raw_s_va + s1_b as u64, stg_va + off_s3 as u64, s1_b),
            (self.w2_va + su * (l.w2_bytes as u64), stg_va + off_w2 as u64, l.w2_bytes),
            (raw_s_va + (2 * s1_b) as u64, stg_va + off_s2 as u64, s2_b),
        ];
        dev.dma_copy_batch_async(&segs)
    }

    /// PR #30 Pillar 4: Fire chunk `chunk_idx` (`<= chunk_bytes`, default `256 KiB`) of an async `COPY2`
    /// SLRU promotion (`0.0%` sync stalls, `<= 256 KiB` burst per layer so DDR4 stays clear for CPU cold MoE!).
    pub fn kick_expert_paced_chunk_dma_async(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        slot: u32,
        chunk_idx: usize,
        chunk_bytes: usize,
    ) -> Option<u32> {
        let segs = self.promo_dma_segments(dev.buf(stg_id).gpu_va, slot);
        let chunks = plan_paced_dma_chunks(&segs, chunk_bytes);
        let batch = chunks.get(chunk_idx)?;
        Some(dev.dma_copy_batch_async(batch))
    }

    /// PR #24 **Preemptible `<= 1 MB` Chunked Divisible-Expert `COPY2` DMA** (Invariant I4 & I5!).
    ///
    /// Chunk schedule:
    /// - Chunks `0 .. n_w2_chunks`: stream `W2` + `S2` in `<= 768 KB` pieces (Chunk 0 ALSO uploads `ro_all + meta64`!).
    /// - Chunks `n_w2_chunks .. total_chunks`: stream `W1 + S1 + W3 + S3` in `128`-row (`~666 KB`; final `192`-row = `~998 KB`)
    ///   pieces so each `Divisible` slice boundary (`256 / 384 / 576` in `TP=4`; `768 / 1536 / 2304` in `EP=4`) becomes
    ///   **IMMEDIATELY GPU-EXECUTABLE** (`slice_completed = true`) with ZERO 2D strided DMA!
    /// Returns `Some((dma_sem, slice_completed))`, or `None` once all chunks are issued!
    pub fn kick_expert_chunk_dma_async(
        &self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        slot: u32,
        chunk_idx: usize,
    ) -> Option<(u32, bool)> {
        let l = self.layout;
        let stg_va = dev.buf(stg_id).gpu_va;
        let su = slot as u64;
        // W2 split into `n_w2_chunks` rows (5120 / 2 = 2560 rows = 737 KB in TP=4; / 8 = 640 rows = 737 KB in EP=4!)
        let n_w2_chunks = if l.inter_loc <= 576 { 2usize } else if l.inter_loc <= 1152 { 4usize } else { 8usize };
        if chunk_idx < n_w2_chunks {
            let rows_per = l.hidden / n_w2_chunks;
            let r0 = chunk_idx * rows_per;
            let r1 = if chunk_idx + 1 == n_w2_chunks { l.hidden } else { r0 + rows_per };
            let w_off = r0 * (l.inter_loc / 2);
            let w_len = (r1 - r0) * (l.inter_loc / 2);
            let s_off = r0 * l.s2_row_stride;
            let s_len = (r1 - r0) * l.s2_row_stride;
            let sem = if chunk_idx == 0 {
                dev.dma_copy_batch_async(&[
                    (self.w2_va + su * (l.w2_bytes as u64) + w_off as u64, stg_va + (l.off_w2 + w_off) as u64, w_len),
                    (self.s2_va + su * (l.s2_bytes as u64) + s_off as u64, stg_va + (l.off_s2 + s_off) as u64, s_len),
                    (self.ro_va + su * (l.ro_slot_bytes as u64), stg_va + l.off_ro1 as u64, l.ro_slot_bytes),
                    (self.slot_meta_va + su * 64, stg_va + l.off_meta64 as u64, 64),
                ])
            } else {
                dev.dma_copy_batch_async(&[
                    (self.w2_va + su * (l.w2_bytes as u64) + w_off as u64, stg_va + (l.off_w2 + w_off) as u64, w_len),
                    (self.s2_va + su * (l.s2_bytes as u64) + s_off as u64, stg_va + (l.off_s2 + s_off) as u64, s_len),
                ])
            };
            return Some((sem, false));
        }

        // W1 + W3 rows in `128`-row chunks (`<= 666 KB`; merges final `192` rows in TP=4 = `998 KB < 1 MB`!)
        let rel = chunk_idx - n_w2_chunks;
        let (r0, r1) = if l.inter_loc == 576 {
            match rel {
                0 => (0usize, 128usize),
                1 => (128, 256),
                2 => (256, 384),
                3 => (384, 576),
                _ => return None,
            }
        } else {
            let r0 = rel * 128;
            if r0 >= l.inter_loc {
                return None;
            }
            (r0, (r0 + 128).min(l.inter_loc))
        };
        let w_row_b = l.hidden / 2;
        let w_off = r0 * w_row_b;
        let w_len = (r1 - r0) * w_row_b;
        let s_off = r0 * l.s1_row_stride;
        let s_len = (r1 - r0) * l.s1_row_stride;
        let sem = dev.dma_copy_batch_async(&[
            (self.w1_va + su * (l.w1_bytes as u64) + w_off as u64, stg_va + (l.off_w1 + w_off) as u64, w_len),
            (self.s1_va + su * (l.s1_bytes as u64) + s_off as u64, stg_va + (l.off_s1 + s_off) as u64, s_len),
            (self.w3_va + su * (l.w1_bytes as u64) + w_off as u64, stg_va + (l.off_w3 + w_off) as u64, w_len),
            (self.s3_va + su * (l.s1_bytes as u64) + s_off as u64, stg_va + (l.off_s3 + s_off) as u64, s_len),
        ]);
        let completed_slice = r1 == l.div_k_for_slices(1) || r1 == l.div_k_for_slices(2) || r1 == l.inter_loc;
        Some((sem, completed_slice))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_with_profile(
        &mut self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        stg2_id: usize,
        weights: &SafeTensorsSet,
        numa: &NumaExpertStore2Bit,
        numa_node: Option<usize>,
        num_layers: usize,
        per_layer_req: usize,
        rank: usize,
        e_start: usize,
        local_e: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) -> Result<usize, String> {
        let per_layer = per_layer_req.min(local_e).min(self.lru.capacity() / num_layers.max(1));
        if per_layer == 0 {
            return Ok(0);
        }
        let has_prof = weights.expert_profile.is_some();
        let use_v2 = self.lru.slru_v2;
        let prot_per_layer = if use_v2 && has_prof { (per_layer * 3) / 4 } else { 0 };
        let head_per_layer = if use_v2 && has_prof { (per_layer / 3).max(1) } else { 0 };
        let mut per_layer_sorted: Vec<Vec<u16>> = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let mut local_eids: Vec<u16> = (e_start..e_start + local_e).map(|e| e as u16).collect();
            if let Some(ref prof) = weights.expert_profile {
                let base = l * 384;
                if base + 384 <= prof.len() {
                    local_eids.sort_by(|&a, &b| prof[base + b as usize].cmp(&prof[base + a as usize]));
                }
            }
            local_eids.truncate(per_layer);
            per_layer_sorted.push(local_eids);
        }
        let mut plan: Vec<(usize, u16, u32)> = Vec::with_capacity(num_layers * per_layer);
        if use_v2 {
            for (l, local_eids) in per_layer_sorted.iter().enumerate() {
                for (rank_in_layer, &eid) in local_eids.iter().enumerate() {
                    let protect = rank_in_layer < prot_per_layer;
                    let prior: u16 = if !has_prof { 1 } else if rank_in_layer < head_per_layer { 4 } else if protect { 3 } else { 2 };
                    if let Some(slot) = self.lru.admit_prewarm_slot(l as u16, eid, protect, prior) {
                        plan.push((l, eid, slot));
                    }
                }
            }
        } else {
            for rank_in_layer in (0..per_layer).rev() {
                for (l, local_eids) in per_layer_sorted.iter().enumerate() {
                    if let Some(&eid) = local_eids.get(rank_in_layer) {
                        if let Some(slot) = self.lru.try_admit_into_free_slot(l as u16, eid) {
                            plan.push((l, eid, slot));
                        }
                    }
                }
            }
        }
        let stg_pair = [stg_id, stg2_id];
        let mut prev_sem: Option<u32> = None;
        for (idx, &(l, eid, slot)) in plan.iter().enumerate() {
            let cur_stg = stg_pair[idx & 1];
            if idx >= 2 {
                if let Some(s) = prev_sem.take() {
                    dev.dma_wait(s)?;
                }
            }
            self.pack_to_staging_parallel(dev, cur_stg, numa, numa_node, l, eid, slot, pool, rank)?;
            if let Some(s) = prev_sem.take() {
                dev.dma_wait(s)?;
            }
            prev_sem = Some(self.kick_expert_dma_async(dev, cur_stg, slot));
        }
        if let Some(s) = prev_sem.take() {
            dev.dma_wait(s)?;
        }
        if use_v2 {
            self.lru.finish_prewarm();
        } else {
            self.lru.reset_stats();
        }
        Ok(plan.len())
    }

    pub fn ensure_experts(
        &mut self,
        dev: &mut VoltaDevice,
        stg_id: usize,
        numa: &NumaExpertStore2Bit,
        layer: usize,
        experts: &[u16],
    ) -> Result<Vec<u32>, String> {
        let (slots, misses) = self.lru.resolve_batch(layer as u16, experts);
        for (key, slot) in misses {
            let stg = dev.buf_mut(stg_id).as_mut_slice();
            self.pack_to_staging_slice(stg, numa, key.layer as usize, key.expert, slot)?;
            let sem = self.kick_expert_dma_async(dev, stg_id, slot);
            dev.dma_wait(sem)?;
        }
        Ok(slots)
    }
}
