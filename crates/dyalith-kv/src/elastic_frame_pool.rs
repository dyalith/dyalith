//! Elastic Expert–KV Typed Frame Rebinding Pool (`ReFrame`).
//!
//! ## Scientific Lineage
//! - **`ReFrame` Elastic Expert–KV Frame Rebinding** (2025–2026) — unifies MoE expert cache
//!   pages and paged KV blocks under one typed physical frame allocator so idle expert frames
//!   can be safely loaned to KV bursts and returned without VRAM fragmentation or PCIe thrashing.
//! - **L. V. Kantorovich** (1939/1948) — bounded capacity allocation with hard loan ratios and
//!   private sequence reserves. See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.

use std::collections::{HashMap, HashSet};
use std::fmt;

/// Physical GPU frame identifier inside [`ElasticFramePool`].
pub type FrameId = usize;

/// Typed role assigned to one physical GPU memory frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameRole {
    /// Unassigned frame ready for either an expert weight page or a KV block.
    Free,
    /// Resident MoE expert weight shard/page.
    ResidentExpert { layer: usize, expert_id: usize },
    /// Paged attention KV block owned by sequence `seq_id`.
    KvBlock { seq_id: u64, block_idx: usize },
}

/// Configuration policy for [`ElasticFramePool`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticFrameConfig {
    /// Total physical GPU frames managed by the pool.
    pub total_frames: usize,
    /// Byte size per physical frame (for telemetry and capacity planning).
    pub frame_bytes: usize,
    /// Hard upper bound `[0.0, 1.0]` on fraction of `total_frames` loaned from experts to KV.
    pub max_loan_ratio: f64,
    /// Minimum private KV frames protected per registered sequence when reclaiming surplus KV.
    pub private_kv_reserve_per_seq: usize,
    /// Hit count threshold classifying an expert frame as hot.
    pub hot_expert_min_hits: u64,
    /// Cooldown ticks protecting freshly loaded or accessed expert frames from PCIe thrashing.
    pub rebind_cooldown_ticks: u64,
    /// Floor on resident expert frames kept intact during elastic KV borrowing.
    pub min_resident_experts: usize,
    /// When `true`, hot experts (`access_count >= hot_expert_min_hits`) are never rebound to KV.
    pub protect_hot_experts: bool,
}

impl ElasticFrameConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.total_frames == 0 || self.frame_bytes == 0 {
            return Err("total_frames and frame_bytes must be > 0".to_string());
        }
        if !self.max_loan_ratio.is_finite() || self.max_loan_ratio < 0.0 || self.max_loan_ratio > 1.0
        {
            return Err(format!(
                "max_loan_ratio {} must be finite in [0.0, 1.0]",
                self.max_loan_ratio
            ));
        }
        if self.min_resident_experts > self.total_frames {
            return Err("min_resident_experts exceeds total_frames".to_string());
        }
        Ok(())
    }

    /// Maximum number of frames that may simultaneously be loaned from experts to KV.
    #[inline]
    pub fn max_loan_frames(&self) -> usize {
        ((self.total_frames as f64) * self.max_loan_ratio).floor() as usize
    }
}

/// Failure reason returned when a frame allocation cannot proceed safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElasticPoolError {
    LoanLimitReached,
    AllExpertsProtected,
    OutOfFrames,
    FrameNotFound,
}

impl fmt::Display for ElasticPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LoanLimitReached => write!(f, "elastic expert-to-KV loan limit reached"),
            Self::AllExpertsProtected => {
                write!(f, "all candidate expert frames are pinned, hot, or in cooldown")
            }
            Self::OutOfFrames => write!(f, "no free or reclaimable frames available"),
            Self::FrameNotFound => write!(f, "frame id out of range"),
        }
    }
}

impl std::error::Error for ElasticPoolError {}

#[derive(Debug, Clone, Copy)]
struct FrameMeta {
    role: FrameRole,
    pinned: bool,
    loaned_from_expert: bool,
    last_access_tick: u64,
    last_rebind_tick: u64,
    access_count: u64,
}

/// Telemetry counters for [`ElasticFramePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticPoolStats {
    pub total_frames: usize,
    pub free_frames: usize,
    pub expert_frames: usize,
    pub kv_frames: usize,
    pub loaned_kv_frames: usize,
    pub pinned_frames: usize,
    pub max_loan_frames: usize,
    pub active_sequences: usize,
    pub expert_to_kv_rebinds: u64,
    pub kv_to_free_releases: u64,
    pub expert_evictions: u64,
    pub kv_surplus_reclaims: u64,
    pub loan_cap_rejects: u64,
    pub hot_protected_skips: u64,
    pub total_bytes: usize,
    pub used_bytes: usize,
}

/// Unified physical GPU frame manager supporting elastic MoE-expert to KV-block rebinding.
pub struct ElasticFramePool {
    cfg: ElasticFrameConfig,
    frames: Vec<FrameMeta>,
    free_list: Vec<FrameId>,
    expert_index: HashMap<(usize, usize), FrameId>,
    kv_index: HashMap<(u64, usize), FrameId>,
    seq_counts: HashMap<u64, usize>,
    registered_seqs: HashSet<u64>,
    tick: u64,
    loaned_kv_frames: usize,
    expert_to_kv_rebinds: u64,
    kv_to_free_releases: u64,
    expert_evictions: u64,
    kv_surplus_reclaims: u64,
    loan_cap_rejects: u64,
    hot_protected_skips: u64,
}

impl ElasticFramePool {
    /// Create a new frame pool with all frames initialized to [`FrameRole::Free`].
    pub fn new(cfg: ElasticFrameConfig) -> Result<Self, String> {
        cfg.validate()?;
        let frames = (0..cfg.total_frames)
            .map(|_| FrameMeta {
                role: FrameRole::Free,
                pinned: false,
                loaned_from_expert: false,
                last_access_tick: 0,
                last_rebind_tick: 0,
                access_count: 0,
            })
            .collect();
        let free_list = (0..cfg.total_frames).rev().collect();
        Ok(Self {
            cfg,
            frames,
            free_list,
            expert_index: HashMap::new(),
            kv_index: HashMap::new(),
            seq_counts: HashMap::new(),
            registered_seqs: HashSet::new(),
            tick: 0,
            loaned_kv_frames: 0,
            expert_to_kv_rebinds: 0,
            kv_to_free_releases: 0,
            expert_evictions: 0,
            kv_surplus_reclaims: 0,
            loan_cap_rejects: 0,
            hot_protected_skips: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &ElasticFrameConfig {
        &self.cfg
    }

    #[inline]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Advance the logical scheduler clock explicitly (useful for cooldown simulation/tests).
    pub fn advance_ticks(&mut self, delta: u64) {
        self.tick = self.tick.saturating_add(delta);
    }

    #[inline]
    fn bump_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    /// Register a sequence for private KV reserve tracking.
    pub fn register_sequence(&mut self, seq_id: u64) {
        self.registered_seqs.insert(seq_id);
        self.seq_counts.entry(seq_id).or_insert(0);
    }

    /// Release every KV block held by `seq_id` back to [`FrameRole::Free`].
    pub fn unregister_sequence(&mut self, seq_id: u64) -> Vec<FrameId> {
        self.registered_seqs.remove(&seq_id);
        let keys: Vec<(u64, usize)> = self
            .kv_index
            .keys()
            .copied()
            .filter(|&(s, _)| s == seq_id)
            .collect();
        let mut freed = Vec::with_capacity(keys.len());
        for (_, block_idx) in keys {
            if let Some(fid) = self.release_kv_frame(seq_id, block_idx) {
                freed.push(fid);
            }
        }
        self.seq_counts.remove(&seq_id);
        freed
    }

    #[inline]
    pub fn role_of(&self, frame_id: FrameId) -> Option<FrameRole> {
        self.frames.get(frame_id).map(|f| f.role)
    }

    #[inline]
    pub fn lookup_expert(&self, layer: usize, expert_id: usize) -> Option<FrameId> {
        self.expert_index.get(&(layer, expert_id)).copied()
    }

    #[inline]
    pub fn lookup_kv(&self, seq_id: u64, block_idx: usize) -> Option<FrameId> {
        self.kv_index.get(&(seq_id, block_idx)).copied()
    }

    /// Pin or unpin a frame by id.
    pub fn set_pinned(&mut self, frame_id: FrameId, pinned: bool) -> Result<(), ElasticPoolError> {
        let f = self.frames.get_mut(frame_id).ok_or(ElasticPoolError::FrameNotFound)?;
        f.pinned = pinned;
        Ok(())
    }

    /// Record an expert hit to update LRU recency and hotness protection.
    pub fn touch_expert(&mut self, layer: usize, expert_id: usize) -> bool {
        let Some(&fid) = self.expert_index.get(&(layer, expert_id)) else {
            return false;
        };
        let t = self.bump_tick();
        let f = &mut self.frames[fid];
        f.last_access_tick = t;
        f.access_count = f.access_count.saturating_add(1);
        true
    }

    /// Record a KV block access to update LRU recency.
    pub fn touch_kv(&mut self, seq_id: u64, block_idx: usize) -> bool {
        let Some(&fid) = self.kv_index.get(&(seq_id, block_idx)) else {
            return false;
        };
        let t = self.bump_tick();
        let f = &mut self.frames[fid];
        f.last_access_tick = t;
        f.access_count = f.access_count.saturating_add(1);
        true
    }

    fn is_expert_hot(&self, f: &FrameMeta) -> bool {
        self.cfg.hot_expert_min_hits > 0 && f.access_count >= self.cfg.hot_expert_min_hits
    }

    fn select_evictable_expert(&mut self, now: u64) -> Option<FrameId> {
        let mut best: Option<(bool, u64, u64, FrameId)> = None;
        let mut skipped_hot = 0u64;
        for (fid, f) in self.frames.iter().enumerate() {
            let FrameRole::ResidentExpert { .. } = f.role else {
                continue;
            };
            if f.pinned {
                continue;
            }
            if now.saturating_sub(f.last_access_tick) < self.cfg.rebind_cooldown_ticks {
                continue;
            }
            if now.saturating_sub(f.last_rebind_tick) < self.cfg.rebind_cooldown_ticks {
                continue;
            }
            let hot = self.is_expert_hot(f);
            if hot && self.cfg.protect_hot_experts {
                skipped_hot += 1;
                continue;
            }
            let cand = (hot, f.last_access_tick, f.access_count, fid);
            if best.is_none_or(|cur| cand < cur) {
                best = Some(cand);
            }
        }
        if best.is_none() {
            self.hot_protected_skips += skipped_hot;
        }
        best.map(|(_, _, _, fid)| fid)
    }

    fn detach_role(&mut self, fid: FrameId) -> FrameRole {
        let prev = self.frames[fid].role;
        match prev {
            FrameRole::Free => {}
            FrameRole::ResidentExpert { layer, expert_id } => {
                self.expert_index.remove(&(layer, expert_id));
            }
            FrameRole::KvBlock { seq_id, block_idx } => {
                self.kv_index.remove(&(seq_id, block_idx));
                if let Some(cnt) = self.seq_counts.get_mut(&seq_id) {
                    *cnt = cnt.saturating_sub(1);
                }
                if self.frames[fid].loaned_from_expert {
                    self.loaned_kv_frames = self.loaned_kv_frames.saturating_sub(1);
                    self.frames[fid].loaned_from_expert = false;
                }
            }
        }
        prev
    }

    /// Allocate a frame for `(layer, expert_id)` (prefers `Free`, then cold evictable expert).
    pub fn alloc_expert_frame(
        &mut self,
        layer: usize,
        expert_id: usize,
        pinned: bool,
    ) -> Result<FrameId, ElasticPoolError> {
        if let Some(&fid) = self.expert_index.get(&(layer, expert_id)) {
            let t = self.bump_tick();
            let f = &mut self.frames[fid];
            f.last_access_tick = t;
            f.access_count = f.access_count.saturating_add(1);
            if pinned {
                f.pinned = true;
            }
            return Ok(fid);
        }

        let now = self.bump_tick();
        let fid = if let Some(free_fid) = self.free_list.pop() {
            free_fid
        } else if let Some(victim) = self.select_evictable_expert(now) {
            self.detach_role(victim);
            self.expert_evictions += 1;
            victim
        } else {
            return Err(ElasticPoolError::AllExpertsProtected);
        };

        self.frames[fid] = FrameMeta {
            role: FrameRole::ResidentExpert { layer, expert_id },
            pinned,
            loaned_from_expert: false,
            last_access_tick: now,
            last_rebind_tick: now,
            access_count: 1,
        };
        self.expert_index.insert((layer, expert_id), fid);
        Ok(fid)
    }

    /// Allocate a KV block frame for `(seq_id, block_idx)`, elastically rebinding an idle expert
    /// frame if `Free` is empty and policy allows.
    pub fn alloc_kv_frame(
        &mut self,
        seq_id: u64,
        block_idx: usize,
    ) -> Result<FrameId, ElasticPoolError> {
        if let Some(&fid) = self.kv_index.get(&(seq_id, block_idx)) {
            let t = self.bump_tick();
            let f = &mut self.frames[fid];
            f.last_access_tick = t;
            f.access_count = f.access_count.saturating_add(1);
            return Ok(fid);
        }

        let now = self.bump_tick();
        self.registered_seqs.insert(seq_id);

        // 1. Always prefer an unassigned Free frame first (zero rebind cost).
        if let Some(fid) = self.free_list.pop() {
            self.bind_kv(fid, seq_id, block_idx, false, now);
            return Ok(fid);
        }

        // 2. Try elastic rebinding of an idle expert frame under loan cap & anti-thrashing policy.
        let loan_cap = self.cfg.max_loan_frames();
        let can_loan = self.loaned_kv_frames < loan_cap
            && self.expert_index.len() > self.cfg.min_resident_experts;
        if can_loan {
            if let Some(victim) = self.select_evictable_expert(now) {
                self.detach_role(victim);
                self.expert_to_kv_rebinds += 1;
                self.loaned_kv_frames += 1;
                self.bind_kv(victim, seq_id, block_idx, true, now);
                return Ok(victim);
            }
        } else if self.loaned_kv_frames >= loan_cap && !self.expert_index.is_empty() {
            self.loan_cap_rejects += 1;
        }

        // 3. Private KV capacity priority: if this sequence is still below its private reserve,
        // reclaim the oldest unpinned surplus KV frame from another sequence above reserve.
        let my_count = self.seq_counts.get(&seq_id).copied().unwrap_or(0);
        if my_count < self.cfg.private_kv_reserve_per_seq {
            let victim = self
                .frames
                .iter()
                .enumerate()
                .filter_map(|(fid, f)| {
                    let FrameRole::KvBlock { seq_id: owner, .. } = f.role else {
                        return None;
                    };
                    if owner == seq_id || f.pinned {
                        return None;
                    }
                    let owner_cnt = self.seq_counts.get(&owner).copied().unwrap_or(0);
                    if owner_cnt <= self.cfg.private_kv_reserve_per_seq {
                        return None;
                    }
                    Some((f.last_access_tick, fid))
                })
                .min()
                .map(|(_, fid)| fid);
            if let Some(fid) = victim {
                let was_loaned = self.frames[fid].loaned_from_expert;
                self.detach_role(fid);
                self.kv_surplus_reclaims += 1;
                if was_loaned {
                    self.loaned_kv_frames += 1;
                }
                self.bind_kv(fid, seq_id, block_idx, was_loaned, now);
                return Ok(fid);
            }
        }

        if self.loaned_kv_frames >= loan_cap && !self.expert_index.is_empty() {
            Err(ElasticPoolError::LoanLimitReached)
        } else if !self.expert_index.is_empty() {
            Err(ElasticPoolError::AllExpertsProtected)
        } else {
            Err(ElasticPoolError::OutOfFrames)
        }
    }

    fn bind_kv(&mut self, fid: FrameId, seq_id: u64, block_idx: usize, loaned: bool, now: u64) {
        self.frames[fid] = FrameMeta {
            role: FrameRole::KvBlock { seq_id, block_idx },
            pinned: false,
            loaned_from_expert: loaned,
            last_access_tick: now,
            last_rebind_tick: now,
            access_count: 1,
        };
        self.kv_index.insert((seq_id, block_idx), fid);
        *self.seq_counts.entry(seq_id).or_insert(0) += 1;
    }

    /// Release a single KV block back to [`FrameRole::Free`].
    pub fn release_kv_frame(&mut self, seq_id: u64, block_idx: usize) -> Option<FrameId> {
        let fid = self.kv_index.get(&(seq_id, block_idx)).copied()?;
        self.detach_role(fid);
        let now = self.bump_tick();
        self.frames[fid] = FrameMeta {
            role: FrameRole::Free,
            pinned: false,
            loaned_from_expert: false,
            last_access_tick: now,
            last_rebind_tick: now,
            access_count: 0,
        };
        self.free_list.push(fid);
        self.kv_to_free_releases += 1;
        Some(fid)
    }

    /// Release an expert frame explicitly back to [`FrameRole::Free`].
    pub fn release_expert_frame(&mut self, layer: usize, expert_id: usize) -> Option<FrameId> {
        let fid = self.expert_index.get(&(layer, expert_id)).copied()?;
        self.detach_role(fid);
        let now = self.bump_tick();
        self.frames[fid] = FrameMeta {
            role: FrameRole::Free,
            pinned: false,
            loaned_from_expert: false,
            last_access_tick: now,
            last_rebind_tick: now,
            access_count: 0,
        };
        self.free_list.push(fid);
        Some(fid)
    }

    /// Return current pool occupancy and rebinding telemetry.
    pub fn stats(&self) -> ElasticPoolStats {
        let free_frames = self.free_list.len();
        let expert_frames = self.expert_index.len();
        let kv_frames = self.kv_index.len();
        let pinned_frames = self.frames.iter().filter(|f| f.pinned).count();
        debug_assert_eq!(free_frames + expert_frames + kv_frames, self.cfg.total_frames);
        ElasticPoolStats {
            total_frames: self.cfg.total_frames,
            free_frames,
            expert_frames,
            kv_frames,
            loaned_kv_frames: self.loaned_kv_frames,
            pinned_frames,
            max_loan_frames: self.cfg.max_loan_frames(),
            active_sequences: self.registered_seqs.len(),
            expert_to_kv_rebinds: self.expert_to_kv_rebinds,
            kv_to_free_releases: self.kv_to_free_releases,
            expert_evictions: self.expert_evictions,
            kv_surplus_reclaims: self.kv_surplus_reclaims,
            loan_cap_rejects: self.loan_cap_rejects,
            hot_protected_skips: self.hot_protected_skips,
            total_bytes: self.cfg.total_frames * self.cfg.frame_bytes,
            used_bytes: (expert_frames + kv_frames) * self.cfg.frame_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_elastic_rebind_under_peak_load_and_loan_cap() {
        let mut pool = ElasticFramePool::new(ElasticFrameConfig {
            total_frames: 10,
            frame_bytes: 2 * 1024 * 1024,
            max_loan_ratio: 0.4, // max 4 loaned frames
            private_kv_reserve_per_seq: 2,
            hot_expert_min_hits: 5,
            rebind_cooldown_ticks: 3,
            min_resident_experts: 4,
            protect_hot_experts: true,
        })
        .unwrap();

        // Fill all 10 frames with experts.
        for e in 0..10 {
            pool.alloc_expert_frame(0, e, false).unwrap();
        }
        assert_eq!(pool.stats().free_frames, 0);
        pool.advance_ticks(10);

        // Burst of 4 KV blocks rebinds exactly 4 cold experts without OOM.
        for b in 0..4 {
            let fid = pool.alloc_kv_frame(1, b).unwrap();
            assert_eq!(pool.role_of(fid), Some(FrameRole::KvBlock { seq_id: 1, block_idx: b }));
        }
        let st = pool.stats();
        assert_eq!(st.loaned_kv_frames, 4);
        assert_eq!(st.expert_frames, 6);
        assert_eq!(st.expert_to_kv_rebinds, 4);

        // 5th KV block MUST hit max_loan_ratio cap cleanly.
        assert_eq!(pool.alloc_kv_frame(1, 4), Err(ElasticPoolError::LoanLimitReached));
        assert_eq!(pool.stats().loan_cap_rejects, 1);

        // Releasing sequence returns loaned frames cleanly to Free for expert reload.
        let freed = pool.unregister_sequence(1);
        assert_eq!(freed.len(), 4);
        assert_eq!(pool.stats().free_frames, 4);
        assert_eq!(pool.stats().loaned_kv_frames, 0);
        for e in 0..4 {
            pool.alloc_expert_frame(1, e, false).unwrap();
        }
        assert_eq!(pool.stats().expert_frames, 10);
    }

    #[test]
    fn test_hot_pinned_and_cooldown_prevent_pcie_thrashing() {
        let mut pool = ElasticFramePool::new(ElasticFrameConfig {
            total_frames: 4,
            frame_bytes: 1024 * 1024,
            max_loan_ratio: 1.0,
            private_kv_reserve_per_seq: 1,
            hot_expert_min_hits: 3,
            rebind_cooldown_ticks: 5,
            min_resident_experts: 0,
            protect_hot_experts: true,
        })
        .unwrap();

        let _f0 = pool.alloc_expert_frame(0, 0, true).unwrap();  // pinned
        let _f1 = pool.alloc_expert_frame(0, 1, false).unwrap(); // will become hot
        let _f2 = pool.alloc_expert_frame(0, 2, false).unwrap(); // cold
        let _f3 = pool.alloc_expert_frame(0, 3, false).unwrap(); // cold but refreshed

        pool.touch_expert(0, 1);
        pool.touch_expert(0, 1); // access_count == 3 => hot

        // Inside cooldown window: NOTHING can be rebound.
        assert_eq!(pool.alloc_kv_frame(9, 0), Err(ElasticPoolError::AllExpertsProtected));

        // Advance past cooldown, then refresh expert 3 so only expert 2 is eligible.
        pool.advance_ticks(10);
        pool.touch_expert(0, 3);

        let fid = pool.alloc_kv_frame(9, 0).unwrap();
        assert_eq!(pool.lookup_expert(0, 2), None);
        assert!(pool.lookup_expert(0, 0).is_some());
        assert!(pool.lookup_expert(0, 1).is_some());
        assert!(pool.lookup_expert(0, 3).is_some());
        assert_eq!(pool.role_of(fid), Some(FrameRole::KvBlock { seq_id: 9, block_idx: 0 }));

        // Advance again: expert 3 is cold & eligible; expert 0 (pinned) and 1 (hot) stay protected.
        pool.advance_ticks(10);
        let _ = pool.alloc_kv_frame(9, 1).unwrap();
        assert_eq!(pool.lookup_expert(0, 3), None);
        assert_eq!(pool.alloc_kv_frame(9, 2), Err(ElasticPoolError::AllExpertsProtected));
        assert!(pool.lookup_expert(0, 0).is_some());
        assert!(pool.lookup_expert(0, 1).is_some());
        assert!(pool.stats().hot_protected_skips >= 1);
    }

    #[test]
    fn test_private_kv_reserve_priority_across_sequences() {
        let mut pool = ElasticFramePool::new(ElasticFrameConfig {
            total_frames: 4,
            frame_bytes: 1024,
            max_loan_ratio: 0.0,
            private_kv_reserve_per_seq: 1,
            hot_expert_min_hits: 10,
            rebind_cooldown_ticks: 0,
            min_resident_experts: 0,
            protect_hot_experts: false,
        })
        .unwrap();

        // Sequence A hogs all 4 frames (3 surplus above private reserve of 1).
        for b in 0..4 {
            pool.alloc_kv_frame(100, b).unwrap();
        }
        // Sequence B gets its guaranteed private reserve frame by reclaiming A's oldest surplus.
        let fid_b = pool.alloc_kv_frame(200, 0).unwrap();
        assert_eq!(pool.role_of(fid_b), Some(FrameRole::KvBlock { seq_id: 200, block_idx: 0 }));
        assert_eq!(pool.lookup_kv(100, 0), None);
        assert_eq!(pool.stats().kv_surplus_reclaims, 1);

        // Sequence B above its private reserve cannot evict A.
        assert_eq!(pool.alloc_kv_frame(200, 1), Err(ElasticPoolError::OutOfFrames));

        // Sequences C and D also get their guaranteed 1-frame private reserve!
        assert!(pool.alloc_kv_frame(300, 0).is_ok());
        assert!(pool.alloc_kv_frame(400, 0).is_ok());
        // Now all 4 sequences hold exactly 1 reserved frame each; E cannot steal any.
        assert_eq!(pool.alloc_kv_frame(500, 0), Err(ElasticPoolError::OutOfFrames));
    }
}
