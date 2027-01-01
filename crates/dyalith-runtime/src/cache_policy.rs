//! Zero-cost static-dispatch trait boundary for expert slot cache policies.

use crate::multi_volta::{ExpertKey, LruExpertTable};

/// Snapshot of real cache counters and slot capacities reported by an [`ExpertCachePolicy`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub cpu_offloads: u64,
    pub async_promos: u64,
    pub resident: usize,
    pub capacity: usize,
    pub active_capacity: usize,
}

/// Static-dispatch contract mirroring [`LruExpertTable`]'s public API with zero runtime overhead.
pub trait ExpertCachePolicy: Send {
    fn capacity(&self) -> usize;

    fn active_capacity(&self) -> usize;

    fn resident_count(&self) -> usize;

    fn lookup_resident(&self, layer: u16, expert: u16) -> Option<u32>;

    fn get_access(&self, key: ExpertKey) -> u16;

    fn admit_prewarm_slot(
        &mut self,
        layer: u16,
        expert: u16,
        protect: bool,
        prior_count: u16,
    ) -> Option<u32>;

    fn finish_prewarm(&mut self);

    fn reset_stats(&mut self);

    fn try_admit_into_free_slot(&mut self, layer: u16, expert: u16) -> Option<u32>;

    fn resolve_decode_async(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
        can_start_async_promo: bool,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Option<(ExpertKey, u32)>);

    fn resolve_decode_async_epoch(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
        can_start_async_promo: bool,
        protect_from_layer: Option<u16>,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Option<(ExpertKey, u32)>);

    fn try_promote_step_boundary(
        &mut self,
        key: ExpertKey,
        admit_hits: u16,
    ) -> Option<(ExpertKey, u32)>;

    fn fill_gpu_slot_table(
        &self,
        num_layers: usize,
        n_experts: usize,
        e_start: usize,
        e_end: usize,
        out: &mut [u32],
    );

    fn commit_async_promo(&mut self, key: ExpertKey, slot: u32);

    fn resolve_batch(&mut self, layer: u16, experts: &[u16]) -> (Vec<u32>, Vec<(ExpertKey, u32)>);

    fn resolve_batch_with_admission(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Vec<(ExpertKey, u32)>);

    fn borrow_tail_slots(&mut self, n_borrow: usize) -> (usize, usize);

    fn release_tail_slots(&mut self);

    fn total_lookups(&self) -> u64;

    fn gpu_hit_rate(&self) -> f64;

    fn cpu_offload_rate(&self) -> f64;

    fn dma_miss_rate(&self) -> f64;

    fn hit_rate(&self) -> f64;

    fn stats(&self) -> ExpertCacheStats;
}

impl ExpertCachePolicy for LruExpertTable {
    #[inline]
    fn capacity(&self) -> usize {
        self.capacity()
    }

    #[inline]
    fn active_capacity(&self) -> usize {
        self.active_capacity()
    }

    #[inline]
    fn resident_count(&self) -> usize {
        self.resident_count()
    }

    #[inline]
    fn lookup_resident(&self, layer: u16, expert: u16) -> Option<u32> {
        self.lookup_resident(layer, expert)
    }

    #[inline]
    fn get_access(&self, key: ExpertKey) -> u16 {
        self.get_access(key)
    }

    #[inline]
    fn admit_prewarm_slot(
        &mut self,
        layer: u16,
        expert: u16,
        protect: bool,
        prior_count: u16,
    ) -> Option<u32> {
        self.admit_prewarm_slot(layer, expert, protect, prior_count)
    }

    #[inline]
    fn finish_prewarm(&mut self) {
        self.finish_prewarm();
    }

    #[inline]
    fn reset_stats(&mut self) {
        self.reset_stats();
    }

    #[inline]
    fn try_admit_into_free_slot(&mut self, layer: u16, expert: u16) -> Option<u32> {
        self.try_admit_into_free_slot(layer, expert)
    }

    #[inline]
    fn resolve_decode_async(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
        can_start_async_promo: bool,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Option<(ExpertKey, u32)>) {
        self.resolve_decode_async(layer, experts, admit_hits, can_start_async_promo)
    }

    #[inline]
    fn resolve_decode_async_epoch(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
        can_start_async_promo: bool,
        protect_from_layer: Option<u16>,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Option<(ExpertKey, u32)>) {
        self.resolve_decode_async_epoch(
            layer,
            experts,
            admit_hits,
            can_start_async_promo,
            protect_from_layer,
        )
    }

    #[inline]
    fn try_promote_step_boundary(
        &mut self,
        key: ExpertKey,
        admit_hits: u16,
    ) -> Option<(ExpertKey, u32)> {
        self.try_promote_step_boundary(key, admit_hits)
    }

    #[inline]
    fn fill_gpu_slot_table(
        &self,
        num_layers: usize,
        n_experts: usize,
        e_start: usize,
        e_end: usize,
        out: &mut [u32],
    ) {
        self.fill_gpu_slot_table(num_layers, n_experts, e_start, e_end, out);
    }

    #[inline]
    fn commit_async_promo(&mut self, key: ExpertKey, slot: u32) {
        self.commit_async_promo(key, slot);
    }

    #[inline]
    fn resolve_batch(&mut self, layer: u16, experts: &[u16]) -> (Vec<u32>, Vec<(ExpertKey, u32)>) {
        self.resolve_batch(layer, experts)
    }

    #[inline]
    fn resolve_batch_with_admission(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Vec<(ExpertKey, u32)>) {
        self.resolve_batch_with_admission(layer, experts, admit_hits)
    }

    #[inline]
    fn borrow_tail_slots(&mut self, n_borrow: usize) -> (usize, usize) {
        self.borrow_tail_slots(n_borrow)
    }

    #[inline]
    fn release_tail_slots(&mut self) {
        self.release_tail_slots();
    }

    #[inline]
    fn total_lookups(&self) -> u64 {
        self.total_lookups()
    }

    #[inline]
    fn gpu_hit_rate(&self) -> f64 {
        self.gpu_hit_rate()
    }

    #[inline]
    fn cpu_offload_rate(&self) -> f64 {
        self.cpu_offload_rate()
    }

    #[inline]
    fn dma_miss_rate(&self) -> f64 {
        self.dma_miss_rate()
    }

    #[inline]
    fn hit_rate(&self) -> f64 {
        self.hit_rate()
    }

    #[inline]
    fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            hits: self.hits,
            misses: self.misses,
            cpu_offloads: self.cpu_offloads,
            async_promos: self.async_promos,
            resident: self.resident_count(),
            capacity: self.capacity(),
            active_capacity: self.active_capacity(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_policy<P: ExpertCachePolicy>(p: &mut P) -> (ExpertCacheStats, f64, Vec<u32>, ExpertCacheStats) {
        assert_eq!(p.capacity(), 8);
        assert_eq!(p.active_capacity(), 8);
        assert_eq!(p.resident_count(), 0);

        let s0 = p.admit_prewarm_slot(0, 1, true, 4).expect("prewarm slot 0");
        let s1 = p.admit_prewarm_slot(0, 2, false, 1).expect("prewarm slot 1");
        assert_eq!((s0, s1), (0, 1));
        p.finish_prewarm();

        assert_eq!(p.lookup_resident(0, 1), Some(0));
        assert_eq!(p.lookup_resident(0, 2), Some(1));
        assert_eq!(p.lookup_resident(0, 99), None);
        assert_eq!(p.get_access(ExpertKey { layer: 0, expert: 1 }), 4);

        let s2 = p.try_admit_into_free_slot(0, 3).expect("free slot");
        assert_eq!(s2, 2);

        let (gpu_pairs, cpu_offload, promo) = p.resolve_decode_async(0, &[1, 4], 1, true);
        assert_eq!(gpu_pairs, vec![(1, 0)]);
        assert_eq!(cpu_offload, vec![4]);
        let (k4, s3) = promo.expect("async promo for (0, 4)");
        assert_eq!((k4, s3), (ExpertKey { layer: 0, expert: 4 }, 3));
        assert_eq!(p.lookup_resident(0, 4), None);
        p.commit_async_promo(k4, s3);
        assert_eq!(p.lookup_resident(0, 4), Some(3));

        let mut slot_table = vec![0u32; 16];
        p.fill_gpu_slot_table(2, 8, 0, 8, &mut slot_table);
        assert_eq!(slot_table[1], 0);
        assert_eq!(slot_table[2], 1);
        assert_eq!(slot_table[3], 2);
        assert_eq!(slot_table[4], 3);
        assert_eq!(slot_table[5], u32::MAX);

        let (gpu_ep, cpu_ep, promo_ep) =
            p.resolve_decode_async_epoch(1, &[5], 1, true, Some(1));
        assert!(gpu_ep.is_empty());
        assert_eq!(cpu_ep, vec![5]);
        let (k5, s4) = promo_ep.expect("epoch async promo for (1, 5)");
        assert_eq!((k5, s4), (ExpertKey { layer: 1, expert: 5 }, 4));
        p.commit_async_promo(k5, s4);

        let (k6, s5) = p
            .try_promote_step_boundary(ExpertKey { layer: 1, expert: 6 }, 1)
            .expect("step-boundary promo for (1, 6)");
        assert_eq!((k6, s5), (ExpertKey { layer: 1, expert: 6 }, 5));
        p.commit_async_promo(k6, s5);

        let (batch_slots, batch_uploads) = p.resolve_batch(1, &[5, 7]);
        assert_eq!(batch_slots, vec![4, 6]);
        assert_eq!(batch_uploads, vec![(ExpertKey { layer: 1, expert: 7 }, 6)]);

        let (adm_pairs, adm_cpu, adm_uploads) = p.resolve_batch_with_admission(1, &[6, 8], 2);
        assert_eq!(adm_pairs, vec![(6, 5), (8, 7)]);
        assert!(adm_cpu.is_empty());
        assert_eq!(adm_uploads, vec![(ExpertKey { layer: 1, expert: 8 }, 7)]);

        let (borrowed, evicted) = p.borrow_tail_slots(2);
        assert_eq!((borrowed, evicted), (2, 2));
        assert_eq!(p.active_capacity(), 6);
        assert_eq!(p.resident_count(), 6);
        p.release_tail_slots();
        assert_eq!(p.active_capacity(), 8);

        let active_stats = p.stats();
        assert_eq!(active_stats.hits, 3);
        assert_eq!(active_stats.misses, 2);
        assert_eq!(active_stats.cpu_offloads, 2);
        assert_eq!(active_stats.async_promos, 3);
        assert_eq!(active_stats.resident, 6);
        assert_eq!(active_stats.capacity, 8);
        assert_eq!(active_stats.active_capacity, 8);
        assert_eq!(p.total_lookups(), 7);
        let active_hit_rate = p.gpu_hit_rate();
        assert!((active_hit_rate - (3.0 / 7.0)).abs() < 1e-12);
        assert!((p.cpu_offload_rate() - (2.0 / 7.0)).abs() < 1e-12);
        assert!((p.dma_miss_rate() - (2.0 / 7.0)).abs() < 1e-12);
        assert_eq!(p.hit_rate(), active_hit_rate);

        p.reset_stats();
        let reset = p.stats();
        assert_eq!(reset.hits, 0);
        assert_eq!(reset.misses, 0);
        assert_eq!(reset.cpu_offloads, 0);
        assert_eq!(reset.async_promos, 0);
        assert_eq!(reset.resident, 6);
        assert_eq!(p.total_lookups(), 0);

        (active_stats, active_hit_rate, slot_table, reset)
    }

    #[test]
    fn static_dispatch_matches_direct_lru_expert_table() {
        let mut via_policy = LruExpertTable::new_with_mode(8, true);
        let (policy_stats, policy_hit_rate, policy_table, policy_reset) = check_policy(&mut via_policy);

        let mut direct = LruExpertTable::new_with_mode(8, true);
        assert_eq!(direct.admit_prewarm_slot(0, 1, true, 4), Some(0));
        assert_eq!(direct.admit_prewarm_slot(0, 2, false, 1), Some(1));
        direct.finish_prewarm();
        assert_eq!(direct.lookup_resident(0, 1), Some(0));
        assert_eq!(direct.lookup_resident(0, 2), Some(1));
        assert_eq!(direct.lookup_resident(0, 99), None);
        assert_eq!(direct.get_access(ExpertKey { layer: 0, expert: 1 }), 4);
        assert_eq!(direct.try_admit_into_free_slot(0, 3), Some(2));

        let (gpu_pairs, cpu_offload, promo) = direct.resolve_decode_async(0, &[1, 4], 1, true);
        assert_eq!(gpu_pairs, vec![(1, 0)]);
        assert_eq!(cpu_offload, vec![4]);
        let (k4, s3) = promo.expect("direct promo (0, 4)");
        direct.commit_async_promo(k4, s3);

        let mut direct_table = vec![0u32; 16];
        direct.fill_gpu_slot_table(2, 8, 0, 8, &mut direct_table);
        assert_eq!(policy_table, direct_table);

        let (_, _, promo_ep) = direct.resolve_decode_async_epoch(1, &[5], 1, true, Some(1));
        let (k5, s4) = promo_ep.expect("direct promo (1, 5)");
        direct.commit_async_promo(k5, s4);

        let (k6, s5) = direct
            .try_promote_step_boundary(ExpertKey { layer: 1, expert: 6 }, 1)
            .expect("direct step-boundary promo");
        direct.commit_async_promo(k6, s5);

        let _ = direct.resolve_batch(1, &[5, 7]);
        let _ = direct.resolve_batch_with_admission(1, &[6, 8], 2);
        assert_eq!(direct.borrow_tail_slots(2), (2, 2));
        direct.release_tail_slots();

        let direct_stats = ExpertCacheStats {
            hits: direct.hits,
            misses: direct.misses,
            cpu_offloads: direct.cpu_offloads,
            async_promos: direct.async_promos,
            resident: direct.resident_count(),
            capacity: direct.capacity(),
            active_capacity: direct.active_capacity(),
        };
        assert_eq!(policy_stats, direct_stats);
        assert_eq!(policy_hit_rate, direct.gpu_hit_rate());

        direct.reset_stats();
        assert_eq!(via_policy.gpu_hit_rate(), direct.gpu_hit_rate());
        let direct_reset = ExpertCacheStats {
            hits: direct.hits,
            misses: direct.misses,
            cpu_offloads: direct.cpu_offloads,
            async_promos: direct.async_promos,
            resident: direct.resident_count(),
            capacity: direct.capacity(),
            active_capacity: direct.active_capacity(),
        };
        assert_eq!(policy_reset, direct_reset);
    }
}
