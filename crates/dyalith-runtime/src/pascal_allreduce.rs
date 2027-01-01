//! Pascal Multi-GPU AllReduce coordinator (`TP=1` zero-AllReduce fast-path and
//! `TP=2..=8` pinned-memory Host-AR AllReduce fallback).
//!
//! Headless mining cards (P102-100, P104-100, P106-100, P106-090), consumer GTX 10x0
//! cards (GTX 1070 / 1080 / 1080 Ti), and PCIe x1/x4 mining risers do not support
//! direct GPU-to-GPU BAR1 P2P. This module provides:
//! 1. **Zero-AllReduce fast-path (`TP=1`)**: zero host copies, zero synchronization,
//!    zero overhead for single-GPU deployments (GTX 1070 8 GB, Tesla P40 24 GB, Tesla P100 16 GB).
//! 2. **Pinned-memory Host-AR AllReduce (`TP=2..=8`)**: each rank owns a page-locked
//!    `NV1_MEMORY_SYSTEM` staging buffer (`alloc_sysmem`); ranks DMA partial vectors
//!    to pinned host RAM, execute a deterministic `f64`-accumulated sum across all
//!    ranks, and DMA the identical reduced result back to VRAM.
//! 3. **Automatic BAR1 P2P probe + graceful fallback**: if BAR1 P2P setup fails on any
//!    pair (common on consumer BIOS / ACS / riser topologies), the coordinator falls
//!    back cleanly to `PinnedHostAr` without aborting.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_hal_nvrm::volta_dev::{CardSummary, VoltaDevice};

use crate::arch_dispatch::{select_pascal_allreduce_mode, PascalAllReduceMode};

pub const PASCAL_MAX_TP_RANKS: usize = 8;

/// Deterministic host-side f32 AllReduce sum across `rank_bufs` (`1..=8` ranks).
///
/// Accumulates in `f64` in strict rank order `0..tp` so every rank receives bit-identical
/// `f32` outputs regardless of PCIe timing or scheduling order.
pub fn host_allreduce_sum_f32_slices(rank_bufs: &mut [&mut [f32]]) -> Result<(), String> {
    let tp = rank_bufs.len();
    if tp == 0 || tp > PASCAL_MAX_TP_RANKS {
        return Err(format!(
            "Pascal Host-AR rank count {tp} out of supported range 1..={PASCAL_MAX_TP_RANKS}"
        ));
    }
    if tp == 1 {
        return Ok(());
    }
    let n = rank_bufs[0].len();
    for (r, s) in rank_bufs.iter().enumerate() {
        if s.len() != n {
            return Err(format!("rank {r} slice len {} != rank 0 len {n}", s.len()));
        }
    }
    for i in 0..n {
        let mut acc = 0.0f64;
        for s in rank_bufs.iter() {
            acc += s[i] as f64;
        }
        let sum = acc as f32;
        for s in rank_bufs.iter_mut() {
            s[i] = sum;
        }
    }
    Ok(())
}

/// Same deterministic `f64`-accumulated AllReduce operating directly on raw little-endian `f32` byte buffers
/// (e.g. pinned `NV1_MEMORY_SYSTEM` staging slices mapped on each `VoltaDevice`).
pub fn host_allreduce_sum_f32_bytes(rank_bytes: &mut [&mut [u8]], count_f32: usize) -> Result<(), String> {
    let tp = rank_bytes.len();
    if tp == 0 || tp > PASCAL_MAX_TP_RANKS {
        return Err(format!(
            "Pascal Host-AR rank count {tp} out of supported range 1..={PASCAL_MAX_TP_RANKS}"
        ));
    }
    if tp == 1 || count_f32 == 0 {
        return Ok(());
    }
    let req_bytes = count_f32 * 4;
    for (r, b) in rank_bytes.iter().enumerate() {
        if b.len() < req_bytes {
            return Err(format!(
                "rank {r} staging buffer {}B < required {req_bytes}B",
                b.len()
            ));
        }
    }
    for i in 0..count_f32 {
        let off = i * 4;
        let mut acc = 0.0f64;
        for b in rank_bytes.iter() {
            let v = f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
            acc += v as f64;
        }
        let out = (acc as f32).to_le_bytes();
        for b in rank_bytes.iter_mut() {
            b[off..off + 4].copy_from_slice(&out);
        }
    }
    Ok(())
}

/// Live multi-GPU Pascal AllReduce coordinator owning per-rank pinned sysmem staging buffers.
pub struct PascalAllReduceCoordinator {
    mode: PascalAllReduceMode,
    max_elems_f32: usize,
    /// Per-rank `alloc_sysmem` buffer IDs on each corresponding `VoltaDevice`. Empty for `TP=1`.
    staging_sysmem_ids: Vec<usize>,
    /// Total AllReduce calls executed (diagnostic counter).
    allreduce_calls: u64,
}

impl PascalAllReduceCoordinator {
    /// Inspect the live Pascal `devices` (`1..=8`), probe BAR1 P2P only when all cards are
    /// datacenter SKUs on wide PCIe links (`> x4`), and allocate pinned sysmem staging buffers
    /// when `TP >= 2`.
    pub fn init(
        devices: &mut [VoltaDevice],
        max_elems_f32: usize,
        force_host_ar: bool,
    ) -> Result<Self, String> {
        let tp = devices.len();
        if tp == 0 || tp > PASCAL_MAX_TP_RANKS {
            return Err(format!(
                "PascalAllReduceCoordinator requires 1..={PASCAL_MAX_TP_RANKS} GPUs, got {tp}"
            ));
        }
        if tp == 1 {
            return Ok(Self {
                mode: PascalAllReduceMode::ZeroAllReduceTp1,
                max_elems_f32,
                staging_sysmem_ids: Vec::new(),
                allreduce_calls: 0,
            });
        }

        let cards: Vec<CardSummary> = devices.iter().map(|d| d.card.clone()).collect();
        let min_link_width = cards.iter().filter_map(|c| c.pcie_link_width()).min();

        // Only probe RM P2P caps when hardware hints allow BAR1 P2P and link width > x4.
        let mut p2p_hw_ok = !force_host_ar
            && min_link_width.map(|w| w > 4).unwrap_or(true)
            && cards
                .iter()
                .all(|c| !c.is_headless_mining_card() && c.supports_bar1_p2p_hint());

        if p2p_hw_ok {
            'probe: for i in 0..tp {
                for j in (i + 1)..tp {
                    match devices[i].query_p2p_caps_v2(devices[j].card.gpu_id) {
                        Ok(caps) if caps.reads_supported && caps.writes_supported && caps.pci_bar1_supported => {}
                        _ => {
                            p2p_hw_ok = false;
                            break 'probe;
                        }
                    }
                }
            }
        }

        let mode = select_pascal_allreduce_mode(&cards, p2p_hw_ok, min_link_width, force_host_ar);
        let stage_bytes = (max_elems_f32 * 4).max(4096);
        let mut staging_sysmem_ids = Vec::with_capacity(tp);
        for dev in devices.iter_mut() {
            staging_sysmem_ids.push(dev.alloc_sysmem(stage_bytes)?);
        }

        Ok(Self {
            mode,
            max_elems_f32,
            staging_sysmem_ids,
            allreduce_calls: 0,
        })
    }

    #[inline]
    pub fn mode(&self) -> PascalAllReduceMode {
        self.mode
    }

    #[inline]
    pub fn allreduce_calls(&self) -> u64 {
        self.allreduce_calls
    }

    /// Execute in-place `f32` AllReduce across `devices[r]` at VRAM VA `vram_vas[r]` (`count_f32` elements).
    ///
    /// - `ZeroAllReduceTp1`: returns `Ok(())` immediately with zero copies or synchronization.
    /// - `PinnedHostAr` (and safe fallback): async DMA D2H to per-rank pinned sysmem -> wait ->
    ///   deterministic `f64` sum in host RAM -> async DMA H2D back to VRAM -> wait.
    pub fn allreduce_in_place_f32(
        &mut self,
        devices: &mut [VoltaDevice],
        vram_vas: &[u64],
        count_f32: usize,
    ) -> Result<(), String> {
        if self.mode == PascalAllReduceMode::ZeroAllReduceTp1 || devices.len() <= 1 {
            return Ok(());
        }
        let tp = devices.len();
        if vram_vas.len() != tp || self.staging_sysmem_ids.len() != tp {
            return Err(format!(
                "AllReduce rank mismatch: devices={tp}, vram_vas={}, staging={}",
                vram_vas.len(),
                self.staging_sysmem_ids.len()
            ));
        }
        if count_f32 > self.max_elems_f32 {
            return Err(format!(
                "AllReduce count {count_f32} exceeds coordinator capacity {}",
                self.max_elems_f32
            ));
        }
        if count_f32 == 0 {
            return Ok(());
        }
        let bytes = count_f32 * 4;

        // 1. Issue D2H async DMA on all ranks concurrently into their pinned sysmem buffers.
        let mut d2h_seqs = [0u32; PASCAL_MAX_TP_RANKS];
        for r in 0..tp {
            let dst_va = devices[r].buf(self.staging_sysmem_ids[r]).gpu_va;
            d2h_seqs[r] = devices[r].dma_copy_async(dst_va, vram_vas[r], bytes);
        }
        for r in 0..tp {
            devices[r].dma_wait(d2h_seqs[r])?;
        }

        // 2. Deterministic f64-accumulated reduction across pinned host slices.
        //    Borrow disjoint per-rank slices safely via split_at_mut recursion / raw slices.
        let mut host_slices: Vec<&mut [u8]> = Vec::with_capacity(tp);
        for (r, dev) in devices.iter_mut().enumerate() {
            let id = self.staging_sysmem_ids[r];
            let s = &mut dev.buf_mut(id).as_mut_slice()[..bytes];
            host_slices.push(s);
        }
        host_allreduce_sum_f32_bytes(&mut host_slices, count_f32)?;
        drop(host_slices);

        // 3. Issue H2D async DMA back to every rank's VRAM buffer concurrently.
        let mut h2d_seqs = [0u32; PASCAL_MAX_TP_RANKS];
        for r in 0..tp {
            let src_va = devices[r].buf(self.staging_sysmem_ids[r]).gpu_va;
            h2d_seqs[r] = devices[r].dma_copy_async(vram_vas[r], src_va, bytes);
        }
        for r in 0..tp {
            devices[r].dma_wait(h2d_seqs[r])?;
        }

        self.allreduce_calls += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp1_zero_allreduce_leaves_data_untouched() {
        let mut r0 = vec![1.25f32, -3.5, 42.0, 0.0];
        let orig = r0.clone();
        host_allreduce_sum_f32_slices(&mut [&mut r0[..]]).unwrap();
        assert_eq!(r0, orig);
    }

    #[test]
    fn pinned_host_ar_tp2_tp4_tp8_exact_and_bit_identical() {
        for tp in [2usize, 4, 8] {
            let n = 257;
            let mut bufs: Vec<Vec<f32>> = (0..tp)
                .map(|r| {
                    (0..n)
                        .map(|i| ((r as f32 + 1.0) * 0.125) - ((i % 13) as f32 * 0.0625))
                        .collect()
                })
                .collect();
            let expected: Vec<f32> = (0..n)
                .map(|i| bufs.iter().map(|b| b[i] as f64).sum::<f64>() as f32)
                .collect();

            let mut slices: Vec<&mut [f32]> = bufs.iter_mut().map(|v| v.as_mut_slice()).collect();
            host_allreduce_sum_f32_slices(&mut slices).unwrap();
            drop(slices);

            for r in 0..tp {
                assert_eq!(bufs[r], expected, "TP={tp} rank {r} mismatch");
                assert_eq!(
                    bufs[r].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    bufs[0].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "TP={tp} rank {r} must be bit-identical to rank 0"
                );
            }
        }
    }

    #[test]
    fn pinned_host_ar_bytes_matches_f32_slices() {
        let a: Vec<f32> = vec![1.0, -2.5, 3.75, 100.125];
        let b: Vec<f32> = vec![-0.5, 2.5, 0.25, -0.125];
        let mut ba: Vec<u8> = a.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut bb: Vec<u8> = b.iter().flat_map(|x| x.to_le_bytes()).collect();
        host_allreduce_sum_f32_bytes(&mut [&mut ba, &mut bb], 4).unwrap();
        let got_a: Vec<f32> = ba
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let got_b: Vec<f32> = bb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got_a, vec![0.5, 0.0, 4.0, 100.0]);
        assert_eq!(got_b, got_a);
    }

    #[test]
    fn host_ar_rejects_mismatched_lengths_and_invalid_tp() {
        let mut a = vec![1.0f32; 4];
        let mut b = vec![1.0f32; 3];
        assert!(host_allreduce_sum_f32_slices(&mut [&mut a, &mut b]).is_err());
        assert!(host_allreduce_sum_f32_slices(&mut []).is_err());
    }
}
