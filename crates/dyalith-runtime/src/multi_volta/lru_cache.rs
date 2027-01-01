use std::collections::HashMap;

// ============================================================================
// Pure-Logic Global LRU Expert Slot Allocator (Unit-Testable Without GPU!)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

pub struct LruExpertTable {
    cap: usize,
    /// Active decode capacity (`<= cap`). Temporarily reduced by [`Self::borrow_tail_slots`] during
    /// super-chunk prefill so tail slots `[active_cap .. cap)` serve as zero-allocation prefill scratch!
    active_cap: usize,
    protected_cap: usize,
    map: HashMap<ExpertKey, u32>,
    owners: Vec<Option<ExpertKey>>,
    last_used: Vec<u64>,
    /// Segmented LRU (SLRU): `true` = Protected (75% hot working set), `false` = Probation (25% fast-adapting).
    in_protected: Vec<bool>,
    protected_count: usize,
    /// Optional VRAM slot currently receiving a non-blocking background `COPY2` DMA (pinned from eviction & lookup!).
    in_flight_slot: Option<u32>,
    /// Fast-decaying frequency counter per `(layer, expert)` (`40 * 384 * 2 B = 30 KB`), halved every `2,048` layer calls!
    access_counts: Vec<u16>,
    /// PR #19 SLRU v2 toggle (`VOLTA_SLRU_V2`, default ON; set `=0` for PR #18 A/B comparison):
    /// profile-protected prewarm, 34-40 step `stale_ticks`, frequency-aware stale victim & Protected hysteresis.
    pub slru_v2: bool,
    /// PR #40 Pillar 2: Exact `f32` Global + Per-KV-Slot EWMA-LFU tracker (`VOLTA_SESS_EWMA=1|0`),
    /// Smart Tail-Borrow recovery & overlapped paced `COPY2` prewarm queue (`OBS-25` fix!).
    pub sess_ewma: Option<crate::sess_ewma_cache::SessEwmaTracker>,
    /// PR #41 Pillar 1: Cross-layer `SeqMoE` co-activation predictor + `Next-Use` horizon eviction
    /// (`VOLTA_SEQMOE_PREFETCH=1|0`), isolated to a `~2%` transient prefetch ring!
    pub seqmoe: Option<crate::seqmoe_cache::SeqMoEPredictor>,
    /// PR #41 Pillar 2: Compact `12 KiB/slot` session working-set table (`40 × 100 × 3 B`) for deadline-ordered prewarm.
    pub session_ws: Option<crate::seqmoe_cache::SessionWorkingSetTable>,
    /// Physical `~2%` transient prefetch ring capacity (`[active_cap - transient_cap .. active_cap)`).
    transient_cap: usize,
    transient_hand: usize,
    step_counter: u32,
    active_concurrent_sessions: usize,
    seqmoe_prefetch_queue: Vec<(u16, u16, f32)>,
    /// PR #44 Pillar 2: Freeze `Sess-EWMA`, `SeqMoE`, and SLRU promotions/evictions during short
    /// background helper calls (`temp == 0.0 && max_tokens <= 16`) so helpers NEVER pollute hot session state!
    cache_updates_frozen: bool,
    /// Rotating O(1) clock cursors for fast sampled SLRU demotion/eviction on large `TP=4` pools (`cap = 5,728`!).
    demote_hand: usize,
    victim_hand: usize,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
    pub cpu_offloads: u64,
    pub async_promos: u64,
}

impl LruExpertTable {
    pub fn new(cap: usize) -> Self {
        let slru_v2 = std::env::var("VOLTA_SLRU_V2").map(|v| v != "0").unwrap_or(true);
        Self::new_with_mode(cap, slru_v2)
    }

    pub fn new_with_mode(cap: usize, slru_v2: bool) -> Self {
        assert!(cap >= 6, "expert cache must hold at least 6 simultaneous experts");
        let probation_cap = (cap / 4).max(2);
        let protected_cap = cap.saturating_sub(probation_cap);
        Self {
            cap,
            active_cap: cap,
            protected_cap,
            map: HashMap::with_capacity(cap * 2),
            owners: vec![None; cap],
            last_used: vec![0; cap],
            in_protected: vec![false; cap],
            protected_count: 0,
            in_flight_slot: None,
            access_counts: vec![0u16; 40 * 384],
            slru_v2,
            sess_ewma: None,
            seqmoe: None,
            session_ws: None,
            transient_cap: (cap / crate::seqmoe_cache::SEQMOE_TRANSIENT_DIVISOR).max(2),
            transient_hand: 0,
            step_counter: 0,
            active_concurrent_sessions: 1,
            seqmoe_prefetch_queue: Vec::with_capacity(16),
            cache_updates_frozen: false,
            demote_hand: 0,
            victim_hand: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            cpu_offloads: 0,
            async_promos: 0,
        }
    }

    /// Enable PR #40 Pillar 2 `Sess-EWMA` exact `f32` global + per-session tracker (`300 KiB` host RAM).
    pub fn enable_sess_ewma(&mut self, max_sessions: usize) {
        self.sess_ewma = Some(crate::sess_ewma_cache::SessEwmaTracker::new(max_sessions));
    }

    /// Enable PR #41 Pillars 1 & 2 (`SeqMoE` cross-layer predictor + `Next-Use` eviction +
    /// `~2%` isolated transient prefetch ring + `12 KiB/slot` session working-set pre-warm!).
    pub fn enable_seqmoe_prefetch(&mut self, max_sessions: usize) {
        if self.sess_ewma.is_none() {
            self.enable_sess_ewma(max_sessions);
        }
        self.seqmoe = Some(crate::seqmoe_cache::SeqMoEPredictor::new());
        self.session_ws = Some(crate::seqmoe_cache::SessionWorkingSetTable::new(max_sessions));
    }

    #[inline]
    pub fn sess_ewma_enabled(&self) -> bool {
        self.sess_ewma.is_some()
    }

    #[inline]
    pub fn seqmoe_prefetch_enabled(&self) -> bool {
        self.seqmoe.is_some()
    }

    /// Physical `(main_cap, active_cap)` split: `[0 .. main_cap)` is the `~98%` Protected `Sess-EWMA`
    /// working set; `[main_cap .. active_cap)` is the isolated `~2%` transient `SeqMoE` prefetch ring!
    #[inline]
    pub fn transient_ring_bounds(&self) -> (usize, usize) {
        if self.seqmoe.is_some() && self.active_cap >= 32 {
            let tcap = self.transient_cap.min(self.active_cap / 8).max(2);
            (self.active_cap - tcap, self.active_cap)
        } else {
            (self.active_cap, self.active_cap)
        }
    }

    #[inline]
    pub fn set_active_concurrent_sessions(&mut self, b: usize) {
        self.active_concurrent_sessions = b.max(1);
    }

    /// True when the active decode pool has vacated empty slots (e.g. immediately after `release_tail_slots()`, `OBS-26`!).
    #[inline]
    pub fn has_free_slots(&self) -> bool {
        self.map.len() + usize::from(self.in_flight_slot.is_some()) < self.active_cap
    }

    /// PR #44 Pillar 2: Toggle read-only cache-freeze mode for short throwaway helper calls.
    #[inline]
    pub fn set_cache_updates_frozen(&mut self, frozen: bool) {
        self.cache_updates_frozen = frozen;
    }

    #[inline]
    pub fn cache_updates_frozen(&self) -> bool {
        self.cache_updates_frozen
    }

    /// Notify tracker of a new decode step on `session` (decays ONLY active session so paused sessions never forget!).
    #[inline]
    pub fn begin_decode_step(&mut self, session: usize) {
        if self.cache_updates_frozen {
            return;
        }
        self.step_counter = self.step_counter.saturating_add(1);
        self.seqmoe_prefetch_queue.clear();
        if let Some(ref mut ew) = self.sess_ewma {
            ew.begin_step(session);
        }
        if let Some(ref mut sq) = self.seqmoe {
            sq.begin_step();
        }
    }

    /// Notify tracker of a Hermes KV-slot switch -> snapshots outgoing `12 KiB` working set (`B3.4`) and
    /// populates the deadline-ordered overlapped paced `COPY2` prewarm queue (`0 ms` stall!).
    pub fn on_session_switch(&mut self, new_session: usize) {
        if self.cache_updates_frozen {
            return;
        }
        self.seqmoe_prefetch_queue.clear();
        if let Some(ref mut ew) = self.sess_ewma {
            let old_s = ew.active_session();
            if let Some(ref mut ws) = self.session_ws {
                if let Some(sl) = ew.session_ewma_slice(old_s) {
                    ws.snapshot_from_ewma(old_s, sl);
                }
            }
            let map = &self.map;
            ew.on_session_switch(new_session, |l, e| map.contains_key(&ExpertKey { layer: l, expert: e }));
            if let Some(ref ws) = self.session_ws {
                if ws.is_valid(new_session) {
                    let q = ws.plan_prewarm_deadline_ordered(
                        new_session,
                        self.active_concurrent_sessions,
                        |l, e| map.contains_key(&ExpertKey { layer: l, expert: e }),
                        ew.prewarm_k(),
                    );
                    if !q.is_empty() {
                        ew.replace_paced_queue(q);
                    }
                }
            }
        }
    }

    /// Enqueue a `SeqMoE` predictive prefetch candidate (`layer`, `expert`, `pred_prob`) for the isolated `~2%` ring.
    pub fn push_seqmoe_prefetch_candidate(&mut self, layer: u16, expert: u16, pred_prob: f32) {
        if self.seqmoe.is_none() || self.map.contains_key(&ExpertKey { layer, expert }) {
            return;
        }
        if self.seqmoe_prefetch_queue.len() >= 16 {
            self.seqmoe_prefetch_queue.remove(0);
        }
        self.seqmoe_prefetch_queue.push((layer, expert, pred_prob));
    }

    /// Admit a prewarmed expert into an empty slot without inflating `self.tick`:
    /// in SLRU v2, hot `expert-profile.bin` heads enter `Protected` directly with a modest Zipf prior
    /// (`prior_count`), preventing step-0 `prob_stale` eviction of Layer-0 hottest experts!
    pub fn admit_prewarm_slot(&mut self, layer: u16, expert: u16, protect: bool, prior_count: u16) -> Option<u32> {
        let key = ExpertKey { layer, expert };
        if let Some(&existing) = self.map.get(&key) {
            return Some(existing);
        }
        if self.map.len() + usize::from(self.in_flight_slot.is_some()) >= self.active_cap {
            return None;
        }
        let fly = self.in_flight_slot.map(|x| x as usize);
        for s in 0..self.active_cap {
            if Some(s) != fly && self.owners[s].is_none() {
                self.owners[s] = Some(key);
                let do_prot = protect && self.protected_count < self.protected_cap;
                self.in_protected[s] = do_prot;
                if do_prot {
                    self.protected_count += 1;
                }
                self.last_used[s] = 1;
                self.map.insert(key, s as u32);
                let idx = (layer as usize) * 384 + (expert as usize);
                if idx < self.access_counts.len() {
                    self.access_counts[idx] = self.access_counts[idx].max(prior_count);
                }
                if let Some(ref mut ew) = self.sess_ewma {
                    ew.seed_prewarm(layer, expert, (prior_count.max(1) as f32).min(4.0));
                }
                return Some(s as u32);
            }
        }
        None
    }

    /// Anchor `self.tick = 1` cleanly after prewarm so all prewarmed slots start uniformly fresh at step 0!
    pub fn finish_prewarm(&mut self) {
        if self.tick == 0 {
            self.tick = 1;
        }
        self.reset_stats();
    }

    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.cpu_offloads = 0;
        self.async_promos = 0;
    }

    #[inline]
    fn bump_access(&mut self, layer: u16, expert: u16) -> u16 {
        let idx = (layer as usize) * 384 + (expert as usize);
        if idx < self.access_counts.len() {
            self.access_counts[idx] = self.access_counts[idx].saturating_add(1);
            self.access_counts[idx]
        } else {
            u16::MAX
        }
    }

    #[inline]
    pub fn get_access(&self, key: ExpertKey) -> u16 {
        let idx = (key.layer as usize) * 384 + (key.expert as usize);
        if idx < self.access_counts.len() {
            self.access_counts[idx]
        } else {
            0
        }
    }

    #[inline]
    fn maybe_age_counts(&mut self) {
        // Fast aging every `2,048` layer calls (~51 decode steps instead of 1,725!) so old topics never fossilize.
        if self.tick > 0 && (self.tick & 0x7FF) == 0 {
            for c in &mut self.access_counts {
                *c >>= 1;
            }
        }
    }

    /// Promote a hit Probation slot into Protected, demoting the LRU unpinned Protected slot back to Probation.
    /// Uses an O(1) 128-slot rotating clock sample when `cap > 128` (100% exact when `cap <= 128`; eliminates
    /// `5.5M` slot scans/step on `TP=4`'s `5,728`-slot VRAM pool!).
    #[inline]
    fn promote_slot_to_protected(&mut self, slot: usize, cur_tick: u64) {
        if self.in_protected[slot] || self.protected_cap == 0 {
            return;
        }
        if self.protected_count >= self.protected_cap {
            let cap = self.active_cap;
            let budget = cap.min(128);
            let mut demote = usize::MAX;
            let mut oldest = u64::MAX;
            let mut s = self.demote_hand % cap;
            for _ in 0..budget {
                if self.in_protected[s] && self.owners[s].is_some() && self.last_used[s] < cur_tick && self.last_used[s] < oldest {
                    oldest = self.last_used[s];
                    demote = s;
                }
                s += 1;
                if s == cap {
                    s = 0;
                }
            }
            self.demote_hand = s;
            if demote == usize::MAX && budget < cap {
                for idx in 0..cap {
                    if self.in_protected[idx] && self.owners[idx].is_some() && self.last_used[idx] < cur_tick && self.last_used[idx] < oldest {
                        oldest = self.last_used[idx];
                        demote = idx;
                    }
                }
            }
            if demote != usize::MAX {
                self.in_protected[demote] = false;
                self.protected_count -= 1;
            } else {
                return;
            }
        }
        self.in_protected[slot] = true;
        self.protected_count += 1;
    }

    /// Select an empty slot OR an evictable SLRU Probation/Protected victim for candidate frequency `seen`.
    /// - Fast O(1) early exit when pool is full and `seen < admit_hits` (0 wasted scans!).
    /// - Empty slots (excluding `in_flight_slot`) always win with `0` evictions.
    /// - Uses a 256-slot rotating clock sample when `cap > 256` & pool is full (`20×` faster in `TP=4`!).
    fn find_slru_victim(&mut self, cur_tick: u64, seen: u16, admit_hits: u16) -> Option<usize> {
        self.find_slru_victim_epoch(cur_tick, seen, admit_hits, None)
    }

    fn find_slru_victim_epoch(
        &mut self,
        cur_tick: u64,
        seen: u16,
        admit_hits: u16,
        protect_from_layer: Option<u16>,
    ) -> Option<usize> {
        let cap = self.active_cap;
        let fly = self.in_flight_slot.map(|x| x as usize);
        let has_free = self.map.len() + usize::from(self.in_flight_slot.is_some()) < cap;
        if !has_free && seen < admit_hits {
            return None;
        }
        if has_free {
            for s in 0..cap {
                if Some(s) != fly && self.owners[s].is_none() {
                    return Some(s);
                }
            }
        }
        if seen < admit_hits {
            return None;
        }

        let stale_ticks = if self.slru_v2 {
            (cap as u64).clamp(64, 1600)
        } else {
            ((cap / 8) as u64).clamp(64, 240)
        };
        let prot_margin: u16 = if self.slru_v2 { 1 } else { 0 };

        let mut prob_stale = usize::MAX;
        let mut prob_stale_freq = u16::MAX;
        let mut prob_stale_lu = u64::MAX;

        let mut prob_cold = usize::MAX;
        let mut prob_cold_freq = u16::MAX;
        let mut prob_cold_lu = u64::MAX;

        let mut prot_cold = usize::MAX;
        let mut prot_cold_freq = u16::MAX;
        let mut prot_cold_lu = u64::MAX;

        let budget = cap.min(256);
        let mut s = if budget < cap { self.victim_hand % cap } else { 0 };
        for _ in 0..budget {
            if Some(s) != fly {
                if let Some(owner) = self.owners[s] {
                    let layer_protected = protect_from_layer.map_or(false, |lim| owner.layer >= lim);
                    let lu = self.last_used[s];
                    if !layer_protected && lu < cur_tick {
                        let f = self.get_access(owner);
                        if !self.in_protected[s] {
                            if cur_tick.saturating_sub(lu) >= stale_ticks {
                                let better = if self.slru_v2 {
                                    f < prob_stale_freq || (f == prob_stale_freq && lu < prob_stale_lu)
                                } else {
                                    lu < prob_stale_lu
                                };
                                if better {
                                    prob_stale = s;
                                    prob_stale_freq = f;
                                    prob_stale_lu = lu;
                                }
                            }
                            if f < prob_cold_freq || (f == prob_cold_freq && lu < prob_cold_lu) {
                                prob_cold = s;
                                prob_cold_freq = f;
                                prob_cold_lu = lu;
                            }
                        } else if f < prot_cold_freq || (f == prot_cold_freq && lu < prot_cold_lu) {
                            prot_cold = s;
                            prot_cold_freq = f;
                            prot_cold_lu = lu;
                        }
                    }
                }
            }
            s += 1;
            if s == cap {
                s = 0;
            }
        }
        if budget < cap {
            self.victim_hand = s;
        }

        if prob_stale != usize::MAX {
            return Some(prob_stale);
        }
        if prob_cold != usize::MAX && seen > prob_cold_freq {
            return Some(prob_cold);
        }
        if prot_cold != usize::MAX && seen > prot_cold_freq.saturating_add(prot_margin) {
            return Some(prot_cold);
        }
        None
    }

    /// PR #40 Pillar 2 (`OBS-25`/`OBS-26`): Exact `Sess-EWMA` victim selector (`O(1)` 256-slot rotating scan,
    /// Smart Tail-Borrow zone-aware).
    /// - When vacated empty slots exist (`has_free`, e.g. right after `release_tail_slots()`), ALWAYS fills them
    ///   immediately with `0` evictions (`OBS-26`: eliminates depressed `6,225/6,332` residency!).
    /// - Places hot experts (`cand_score >= 2.0`) inside safe zone `[0 .. cap - 911)` (displacing cold boot-prewarmed
    ///   slots in the safe zone when full!) while steering lower-score admissions into tail-borrow zone `[cap - 911 .. cap)`
    ///   so `>= 4K` warm-delta prefills (`borrow_tail_slots`) never wipe hot session experts!
    fn find_sess_ewma_victim_epoch(
        &mut self,
        cur_tick: u64,
        cand_score: f32,
        margin: f32,
        protect_from_layer: Option<u16>,
    ) -> Option<usize> {
        let (main_cap, _tot_cap) = self.transient_ring_bounds();
        let cap = main_cap.max(1);
        let fly = self.in_flight_slot.map(|x| x as usize);
        let safe_split = self.cap.saturating_sub(crate::sess_ewma_cache::DEFAULT_TAIL_BORROW_RESERVE).min(cap);
        let mut has_free_main = false;
        for s in 0..cap {
            if Some(s) != fly && self.owners[s].is_none() {
                has_free_main = true;
                break;
            }
        }
        if has_free_main {
            if cand_score >= 1.5 {
                for s in 0..cap {
                    if Some(s) != fly && self.owners[s].is_none() {
                        return Some(s);
                    }
                }
            } else {
                // Place lower-score/new admissions into tail-borrow zone first when empty slots exist!
                for s in (safe_split..cap).chain(0..safe_split) {
                    if Some(s) != fly && self.owners[s].is_none() {
                        return Some(s);
                    }
                }
            }
        }
        let ew = self.sess_ewma.as_ref()?;
        let sq = self.seqmoe.as_ref();
        let step_c = self.step_counter;
        let budget = cap.min(256);
        let mut s = if budget < cap { self.victim_hand % cap } else { 0 };
        let mut best_safe_slot = usize::MAX;
        let mut best_safe_sc = f32::INFINITY;
        let mut best_tail_slot = usize::MAX;
        let mut best_tail_sc = f32::INFINITY;
        for _ in 0..budget {
            if Some(s) != fly {
                if let Some(owner) = self.owners[s] {
                    let layer_protected = protect_from_layer.map_or(false, |lim| owner.layer >= lim);
                    if !layer_protected && self.last_used[s] < cur_tick {
                        let base_sc = ew.score(owner.layer, owner.expert);
                        let sc = match sq {
                            Some(p) => p.expected_horizon_uses(owner.layer, owner.expert, base_sc, step_c),
                            None => base_sc,
                        };
                        if s < safe_split {
                            if sc < best_safe_sc {
                                best_safe_sc = sc;
                                best_safe_slot = s;
                            }
                        } else if sc < best_tail_sc {
                            best_tail_sc = sc;
                            best_tail_slot = s;
                        }
                    }
                }
            }
            s += 1;
            if s == cap {
                s = 0;
            }
        }
        if budget < cap {
            self.victim_hand = s;
        }
        // Smart Tail-Borrow Zone Affinity (`OBS-26`):
        // - Hot candidates (`>= 2.0`) prefer safe zone `[0..safe_split)` whenever a cold slot exists there
        //   (so active-session hot experts are shielded from `>= 4K` prefill tail-borrows!).
        // - Moderate/new candidates (`< 2.0`) prefer borrowable tail zone `[safe_split..cap)`.
        let (best_slot, best_sc) = if cand_score >= 2.0 {
            if best_safe_slot != usize::MAX && cand_score > best_safe_sc * margin {
                (best_safe_slot, best_safe_sc)
            } else {
                (best_tail_slot, best_tail_sc)
            }
        } else if best_tail_slot != usize::MAX && cand_score > best_tail_sc * margin {
            (best_tail_slot, best_tail_sc)
        } else {
            (best_safe_slot, best_safe_sc)
        };
        if best_slot != usize::MAX && cand_score > best_sc * margin {
            Some(best_slot)
        } else {
            None
        }
    }

    /// PR #41 Pillar 1 (`B3.6`): Pop next `SeqMoE` predictive prefetch candidate strictly into the
    /// isolated `~2%` transient prefetch ring `[main_cap .. active_cap)`!
    ///
    /// Hard Isolation Invariant: NEVER selects or evicts ANY slot in `[0 .. main_cap)` (the `~98%`
    /// Protected `Sess-EWMA` working set), even under a 100% adversarial misprediction stream!
    pub fn try_pop_seqmoe_prefetch(
        &mut self,
        protect_from_layer: Option<u16>,
    ) -> Option<(ExpertKey, u32)> {
        if self.in_flight_slot.is_some() || self.seqmoe.is_none() || self.sess_ewma.is_none() {
            return None;
        }
        let (t_lo, t_hi) = self.transient_ring_bounds();
        if t_lo >= t_hi {
            return None;
        }
        let (pl, pe, p_prob) = loop {
            let cand = self.seqmoe_prefetch_queue.pop()?;
            if !self.map.contains_key(&ExpertKey { layer: cand.0, expert: cand.1 }) {
                break cand;
            }
        };
        let ew = self.sess_ewma.as_ref()?;
        let sq = self.seqmoe.as_ref()?;
        let step_c = self.step_counter;
        let cand_uses = sq.expected_horizon_uses(pl, pe, ew.score(pl, pe) + 3.0 * p_prob, step_c);
        let fly = self.in_flight_slot.map(|x| x as usize);
        let cur_tick = self.tick;

        // 1. Prefer any empty slot strictly inside `[t_lo .. t_hi)`
        let mut chosen = None;
        for s in t_lo..t_hi {
            if Some(s) != fly && self.owners[s].is_none() {
                chosen = Some(s);
                break;
            }
        }
        // 2. Otherwise scan ONLY `[t_lo .. t_hi)` and enforce net-benefit margin (`B3.6`)!
        if chosen.is_none() {
            let t_len = t_hi - t_lo;
            let scan = t_len.min(64);
            let mut off = self.transient_hand % t_len;
            let mut best_s = usize::MAX;
            let mut best_sc = f32::INFINITY;
            for _ in 0..scan {
                let s = t_lo + off;
                if Some(s) != fly {
                    if let Some(owner) = self.owners[s] {
                        let layer_prot = protect_from_layer.map_or(false, |lim| owner.layer >= lim);
                        if !layer_prot && self.last_used[s] < cur_tick {
                            let sc = sq.expected_horizon_uses(
                                owner.layer,
                                owner.expert,
                                ew.score(owner.layer, owner.expert),
                                step_c,
                            );
                            if sc < best_sc {
                                best_sc = sc;
                                best_s = s;
                            }
                        }
                    }
                }
                off += 1;
                if off == t_len {
                    off = 0;
                }
            }
            self.transient_hand = off;
            if best_s != usize::MAX && cand_uses > best_sc * crate::seqmoe_cache::SEQMOE_PREFETCH_MARGIN {
                chosen = Some(best_s);
            }
        }

        let victim = chosen?;
        debug_assert!(victim >= t_lo && victim < t_hi, "transient ring isolation violated!");
        if let Some(old_key) = self.owners[victim].take() {
            self.map.remove(&old_key);
            if self.in_protected[victim] {
                self.in_protected[victim] = false;
                self.protected_count = self.protected_count.saturating_sub(1);
            }
        }
        self.in_flight_slot = Some(victim as u32);
        self.last_used[victim] = cur_tick;
        self.async_promos += 1;
        Some((ExpertKey { layer: pl, expert: pe }, victim as u32))
    }

    /// Pop next paced overlapped `COPY2` prewarm candidate (session switch / post-tail-borrow recovery!).
    pub fn try_pop_paced_promo(
        &mut self,
        protect_from_layer: Option<u16>,
    ) -> Option<(ExpertKey, u32)> {
        if self.in_flight_slot.is_some() || self.sess_ewma.is_none() {
            return None;
        }
        let (pl, pe) = {
            let map = &self.map;
            let ew = self.sess_ewma.as_mut()?;
            ew.pop_next_paced(|l, e| map.contains_key(&ExpertKey { layer: l, expert: e }))?
        };
        let cand_score = self.sess_ewma.as_ref()?.score(pl, pe);
        let cur_tick = self.tick;
        let victim = self.find_sess_ewma_victim_epoch(cur_tick, cand_score, 1.02, protect_from_layer)?;
        if let Some(old_key) = self.owners[victim].take() {
            self.map.remove(&old_key);
            if self.in_protected[victim] {
                self.in_protected[victim] = false;
                self.protected_count = self.protected_count.saturating_sub(1);
            }
        }
        self.in_flight_slot = Some(victim as u32);
        self.last_used[victim] = cur_tick;
        self.async_promos += 1;
        Some((ExpertKey { layer: pl, expert: pe }, victim as u32))
    }

    /// Zero-stall async decode resolver:
    /// - Resident experts -> `gpu_pairs` (pinned this tick, `0` DMA, promotes Probation -> Protected!).
    /// - ALL non-resident experts -> `cpu_offload` (runs immediately on NUMA-local AVX-512 with ZERO DMA wait!).
    /// - If `can_start_async_promo` (no `COPY2` DMA currently in flight) and at least one miss qualifies for
    ///   SLRU admission (empty slot OR `seen >= admit_hits` with evictable Probation/cold victim), reserves ONE
    ///   slot (evicting old owner from `map` immediately, marking `in_flight_slot = Some(slot)`) and returns
    ///   `Some((ExpertKey, slot))` for background `COPY2` DMA! Caller calls `commit_async_promo` once `dma_is_done`.
    pub fn resolve_decode_async(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
        can_start_async_promo: bool,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Option<(ExpertKey, u32)>) {
        self.resolve_decode_async_epoch(layer, experts, admit_hits, can_start_async_promo, None)
    }

    /// Epoch-safe async decode resolver for PR #26 Pillar 3B (`T[epoch & 1]`):
    /// when `protect_from_layer == Some(layer)`, NEVER evicts any VRAM slot belonging to layers `>= layer`
    /// (which `T[epoch & 1]` will read later in the SAME forward step!), making mid-step background
    /// `COPY2` DMA 100% race-free while updating SLRU for step `epoch + 1`!
    pub fn resolve_decode_async_epoch(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
        can_start_async_promo: bool,
        protect_from_layer: Option<u16>,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Option<(ExpertKey, u32)>) {
        self.tick += 1;
        self.maybe_age_counts();
        let cur_tick = self.tick;

        let mut gpu_pairs: Vec<(u16, u32)> = Vec::with_capacity(experts.len());
        let mut cpu_offload: Vec<u16> = Vec::new();
        if self.cache_updates_frozen {
            // Read-only lookup: serve GPU hits cleanly, offload misses to AVX-512 CPU, mutate ZERO cache/EWMA/SeqMoE state!
            for &eid in experts {
                let key = ExpertKey { layer, expert: eid };
                if let Some(&slot) = self.map.get(&key) {
                    gpu_pairs.push((eid, slot));
                    self.hits += 1;
                } else if !cpu_offload.contains(&eid) {
                    cpu_offload.push(eid);
                    self.cpu_offloads += 1;
                }
            }
            return (gpu_pairs, cpu_offload, None);
        }
        for &eid in experts {
            let key = ExpertKey { layer, expert: eid };
            if let Some(ref mut ew) = self.sess_ewma {
                ew.record_access(layer, eid);
            }
            if let Some(&slot) = self.map.get(&key) {
                self.last_used[slot as usize] = cur_tick;
                self.bump_access(layer, eid);
                self.promote_slot_to_protected(slot as usize, cur_tick);
                gpu_pairs.push((eid, slot));
                self.hits += 1;
            } else if !cpu_offload.contains(&eid) {
                cpu_offload.push(eid);
            }
        }

        let mut async_promo: Option<(ExpertKey, u32)> = None;
        if self.sess_ewma.is_some() {
            // PR #41 Pillar 1: Observe routed experts read-only (`0` routing diffs!) & enqueue top `L+1` co-activations!
            if let Some(ref mut sq) = self.seqmoe {
                let preds = sq.observe_layer_and_predict(layer, experts, self.step_counter, 3);
                if ((layer as usize) + 1) < crate::sess_ewma_cache::SESS_EWMA_LAYERS {
                    let nl = layer + 1;
                    for &(pe, p_prob) in preds.iter().rev() {
                        if !self.map.contains_key(&ExpertKey { layer: nl, expert: pe }) {
                            if self.seqmoe_prefetch_queue.len() >= 16 {
                                self.seqmoe_prefetch_queue.remove(0);
                            }
                            self.seqmoe_prefetch_queue.push((nl, pe, p_prob));
                        }
                    }
                }
            }
            let mut best_ew: Option<(u16, f32)> = None;
            for &eid in &cpu_offload {
                self.cpu_offloads += 1;
                self.bump_access(layer, eid);
                if can_start_async_promo && self.in_flight_slot.is_none() {
                    let base_sc = self.sess_ewma.as_ref().unwrap().score(layer, eid);
                    let sc = match self.seqmoe.as_ref() {
                        Some(sq) => sq.expected_horizon_uses(layer, eid, base_sc, self.step_counter),
                        None => base_sc,
                    };
                    if best_ew.map_or(true, |(_, bs)| sc > bs) {
                        best_ew = Some((eid, sc));
                    }
                }
            }
            if can_start_async_promo && self.in_flight_slot.is_none() {
                // 1. Paced session working-set / post-tail-borrow recovery
                async_promo = self.try_pop_paced_promo(protect_from_layer);
                // 2. SeqMoE L->L+1 predictive prefetch strictly inside `~2%` isolated transient ring (`B3.6`)
                if async_promo.is_none() {
                    async_promo = self.try_pop_seqmoe_prefetch(protect_from_layer);
                }
                // 3. Demand-driven Next-Use + Sess-EWMA promotion into Protected main pool
                if async_promo.is_none() {
                    if let Some((eid, sc)) = best_ew {
                        if let Some(victim) = self.find_sess_ewma_victim_epoch(cur_tick, sc, 1.05, protect_from_layer) {
                            if let Some(old_key) = self.owners[victim].take() {
                                self.map.remove(&old_key);
                                if self.in_protected[victim] {
                                    self.in_protected[victim] = false;
                                    self.protected_count = self.protected_count.saturating_sub(1);
                                }
                            }
                            self.in_flight_slot = Some(victim as u32);
                            self.last_used[victim] = cur_tick;
                            self.async_promos += 1;
                            async_promo = Some((ExpertKey { layer, expert: eid }, victim as u32));
                        }
                    }
                }
            }
        } else {
            let mut best_cand: Option<(u16, u16)> = None; // (eid, seen)
            for &eid in &cpu_offload {
                self.cpu_offloads += 1;
                let seen = self.bump_access(layer, eid);
                if can_start_async_promo && self.in_flight_slot.is_none() {
                    if best_cand.map_or(true, |(_, bs)| seen > bs) {
                        best_cand = Some((eid, seen));
                    }
                }
            }

            if let Some((eid, seen)) = best_cand {
                let has_free_slot = self.map.len() + usize::from(self.in_flight_slot.is_some()) < self.active_cap;
                let eff_admit = if has_free_slot { 1 } else { admit_hits.max(1) };
                if let Some(victim) = self.find_slru_victim_epoch(cur_tick, seen, eff_admit, protect_from_layer) {
                    if let Some(old_key) = self.owners[victim].take() {
                        self.map.remove(&old_key);
                        if self.in_protected[victim] {
                            self.in_protected[victim] = false;
                            self.protected_count = self.protected_count.saturating_sub(1);
                        }
                    }
                    self.in_flight_slot = Some(victim as u32);
                    self.last_used[victim] = cur_tick;
                    self.async_promos += 1;
                    async_promo = Some((ExpertKey { layer, expert: eid }, victim as u32));
                }
            }
        }

        (gpu_pairs, cpu_offload, async_promo)
    }

    /// Step-boundary unrestricted SLRU promotion for PR #26 Pillar 3B (`T[epoch & 1]`):
    /// called AFTER all layers of the current step have completed (so NO layer is reading `T[epoch]`!),
    /// allowing early layers (`0..k`) to evict cold slots from higher layers (`>= k`) with zero layer-migration bias.
    pub fn try_promote_step_boundary(
        &mut self,
        key: ExpertKey,
        admit_hits: u16,
    ) -> Option<(ExpertKey, u32)> {
        if self.cache_updates_frozen || self.in_flight_slot.is_some() || self.map.contains_key(&key) {
            return None;
        }
        let seen = self.get_access(key);
        let cur_tick = self.tick;
        let has_free_slot = self.map.len() < self.active_cap;
        let eff_admit = if has_free_slot { 1 } else { admit_hits.max(1) };
        let victim = self.find_slru_victim_epoch(cur_tick, seen, eff_admit, None)?;
        if let Some(old_key) = self.owners[victim].take() {
            self.map.remove(&old_key);
            if self.in_protected[victim] {
                self.in_protected[victim] = false;
                self.protected_count = self.protected_count.saturating_sub(1);
            }
        }
        self.in_flight_slot = Some(victim as u32);
        self.last_used[victim] = cur_tick;
        self.async_promos += 1;
        Some((key, victim as u32))
    }

    /// Snapshot resident `(layer, expert) -> slot_id` mappings into a flat `[num_layers * n_experts]`
    /// VRAM table (`u32::MAX` for non-resident / out-of-range experts) for Pillar 3B `T[epoch & 1]`.
    pub fn fill_gpu_slot_table(&self, num_layers: usize, n_experts: usize, e_start: usize, e_end: usize, out: &mut [u32]) {
        out.fill(u32::MAX);
        for (&ExpertKey { layer, expert }, &slot) in &self.map {
            let l = layer as usize;
            let e = expert as usize;
            if l < num_layers && e >= e_start && e < e_end && e < n_experts {
                out[l * n_experts + e] = slot;
            }
        }
    }

    /// Publish a completed background `COPY2` DMA promotion into SLRU Probation (called once `dma_is_done == true`).
    pub fn commit_async_promo(&mut self, key: ExpertKey, slot: u32) {
        let s = slot as usize;
        debug_assert_eq!(self.in_flight_slot, Some(slot));
        self.in_flight_slot = None;
        if let Some(old_slot) = self.map.get(&key).copied() {
            // Rare race if prefill admitted the same key concurrently; keep existing slot and free `s`.
            if old_slot != slot {
                self.owners[s] = None;
                self.in_protected[s] = false;
                return;
            }
        }
        self.owners[s] = Some(key);
        self.in_protected[s] = false; // Enters Probation; 1 subsequent hit promotes to Protected!
        self.tick += 1;
        self.last_used[s] = self.tick;
        self.map.insert(key, slot);
    }

    /// Synchronous hybrid GPU-SLRU + AVX-512 CPU Cold-Offload resolver (used when synchronous admission is needed):
    /// - Resident experts -> `gpu_slots` (pinned this tick, `0` DMA, promotes Probation -> Protected).
    /// - Non-resident experts with free empty slot OR qualifying SLRU victim -> admitted to Probation.
    /// - Colder misses -> offloaded to AVX-512 CPU (`0` DMA, `0` evictions).
    pub fn resolve_batch_with_admission(
        &mut self,
        layer: u16,
        experts: &[u16],
        admit_hits: u16,
    ) -> (Vec<(u16, u32)>, Vec<u16>, Vec<(ExpertKey, u32)>) {
        if admit_hits <= 1 {
            let (slots, to_upload) = self.resolve_batch(layer, experts);
            let pairs: Vec<(u16, u32)> = experts.iter().copied().zip(slots).collect();
            return (pairs, Vec::new(), to_upload);
        }
        self.tick += 1;
        self.maybe_age_counts();
        let cur_tick = self.tick;

        // Pass 1: pin all currently resident hits & promote Probation hits -> Protected
        let mut gpu_pairs: Vec<(u16, u32)> = Vec::with_capacity(experts.len());
        let mut cold_candidates: Vec<u16> = Vec::new();
        for &eid in experts {
            let key = ExpertKey { layer, expert: eid };
            if let Some(&slot) = self.map.get(&key) {
                self.last_used[slot as usize] = cur_tick;
                self.bump_access(layer, eid);
                self.promote_slot_to_protected(slot as usize, cur_tick);
                gpu_pairs.push((eid, slot));
                self.hits += 1;
            } else if !cold_candidates.contains(&eid) {
                cold_candidates.push(eid);
            }
        }

        // Pass 2: SLRU admission vs AVX-512 CPU offload for each unique miss!
        let mut cpu_offload: Vec<u16> = Vec::new();
        let mut to_upload: Vec<(ExpertKey, u32)> = Vec::new();
        for eid in cold_candidates {
            let seen = self.bump_access(layer, eid);
            let has_free_slot = self.map.len() + usize::from(self.in_flight_slot.is_some()) < self.active_cap;
            let eff_admit = if has_free_slot { 1 } else { admit_hits };
            let Some(victim) = self.find_slru_victim(cur_tick, seen, eff_admit) else {
                self.cpu_offloads += 1;
                cpu_offload.push(eid);
                continue;
            };
            let key = ExpertKey { layer, expert: eid };
            self.misses += 1;
            if let Some(old_key) = self.owners[victim] {
                self.map.remove(&old_key);
                if self.in_protected[victim] {
                    self.in_protected[victim] = false;
                    self.protected_count = self.protected_count.saturating_sub(1);
                }
            }
            self.owners[victim] = Some(key);
            self.in_protected[victim] = false;
            self.last_used[victim] = cur_tick;
            self.map.insert(key, victim as u32);
            gpu_pairs.push((eid, victim as u32));
            to_upload.push((key, victim as u32));
        }

        (gpu_pairs, cpu_offload, to_upload)
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn active_capacity(&self) -> usize {
        self.active_cap
    }

    /// PR #32 Pillar 2 & 3: Temporarily borrow `n_borrow` contiguous tail slots `[cap - n_borrow .. cap)`
    /// for multi-chunk prefill scratch, evicting ONLY those tail slots while preserving all lower slots
    /// `[0 .. cap - n_borrow)` intact! Caller MUST drain `in_flight_slot` before borrowing and call
    /// [`Self::release_tail_slots`] when prefill finishes (even on cancel/error!).
    /// Returns `(borrowed_slots, evicted_experts)`.
    pub fn borrow_tail_slots(&mut self, n_borrow: usize) -> (usize, usize) {
        assert!(
            self.in_flight_slot.is_none(),
            "cannot borrow tail LRU slots while an async promo DMA is in flight"
        );
        let clamped = n_borrow.min(self.cap.saturating_sub(6));
        let new_active = self.cap - clamped;
        let mut evicted = 0usize;
        let mut ev_keys: Vec<(u16, u16)> = if self.sess_ewma.is_some() {
            Vec::with_capacity(clamped)
        } else {
            Vec::new()
        };
        for s in new_active..self.cap {
            if let Some(old_key) = self.owners[s].take() {
                self.map.remove(&old_key);
                if self.in_protected[s] {
                    self.in_protected[s] = false;
                    self.protected_count = self.protected_count.saturating_sub(1);
                }
                self.last_used[s] = 0;
                if self.sess_ewma.is_some() {
                    ev_keys.push((old_key.layer, old_key.expert));
                }
                evicted += 1;
            }
        }
        if let Some(ref mut ew) = self.sess_ewma {
            ew.record_tail_evicted(&ev_keys);
        }
        self.active_cap = new_active;
        let probation_cap = (new_active / 4).max(2);
        self.protected_cap = new_active.saturating_sub(probation_cap);
        if self.active_cap > 0 {
            self.demote_hand %= self.active_cap;
            self.victim_hand %= self.active_cap;
        }
        (clamped, evicted)
    }

    /// PR #32 Pillar 2 & 3 + PR #40 Smart Tail-Borrow Recovery:
    /// Release all borrowed tail slots back to the decode pool (`0` fragmentation!) and immediately
    /// enqueue the hottest evicted/active-session experts into the overlapped paced `COPY2` queue!
    pub fn release_tail_slots(&mut self) {
        self.active_cap = self.cap;
        let probation_cap = (self.cap / 4).max(2);
        self.protected_cap = self.cap.saturating_sub(probation_cap);
        let map = &self.map;
        if let Some(ref mut ew) = self.sess_ewma {
            ew.on_tail_slots_released(|l, e| map.contains_key(&ExpertKey { layer: l, expert: e }));
        }
    }

    pub fn resident_count(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn total_lookups(&self) -> u64 {
        self.hits + self.misses + self.cpu_offloads
    }

    /// Honest VRAM GPU hit rate (`hits / (hits + misses + cpu_offloads)`) — NEVER omits CPU offloads!
    pub fn gpu_hit_rate(&self) -> f64 {
        let tot = self.total_lookups();
        if tot == 0 {
            1.0
        } else {
            (self.hits as f64) / (tot as f64)
        }
    }

    /// Fraction of routed local expert lookups executed on CPU AVX-512 (`cpu_offloads / total_lookups`).
    pub fn cpu_offload_rate(&self) -> f64 {
        let tot = self.total_lookups();
        if tot == 0 {
            0.0
        } else {
            (self.cpu_offloads as f64) / (tot as f64)
        }
    }

    /// Fraction of routed local expert lookups incurring synchronous PCIe DMA (`misses / total_lookups`).
    pub fn dma_miss_rate(&self) -> f64 {
        let tot = self.total_lookups();
        if tot == 0 {
            0.0
        } else {
            (self.misses as f64) / (tot as f64)
        }
    }

    /// Honest VRAM hit rate alias (`== gpu_hit_rate()`).
    pub fn hit_rate(&self) -> f64 {
        self.gpu_hit_rate()
    }

    /// Resolve a batch of experts for `layer` into VRAM slot indices, pinning ALL experts in the
    /// batch so none can evict another during the same step!
    /// Returns `(slot_indices, misses_to_upload: Vec<(ExpertKey, slot_idx)>)`.
    pub fn lookup_resident(&self, layer: u16, expert: u16) -> Option<u32> {
        self.map.get(&ExpertKey { layer, expert }).copied()
    }

    /// Claim an EMPTY (never-evicting!) VRAM LRU slot for `(layer, expert)` during super-chunk prefill
    /// so cold prefill populates the hottest decode experts with ZERO extra DMA and ZERO LRU thrashing!
    pub fn try_admit_into_free_slot(&mut self, layer: u16, expert: u16) -> Option<u32> {
        let key = ExpertKey { layer, expert };
        if let Some(&existing) = self.map.get(&key) {
            return Some(existing);
        }
        if self.map.len() + usize::from(self.in_flight_slot.is_some()) >= self.active_cap {
            return None;
        }
        let fly = self.in_flight_slot.map(|x| x as usize);
        for s in 0..self.active_cap {
            if Some(s) != fly && self.owners[s].is_none() {
                self.tick += 1;
                self.owners[s] = Some(key);
                self.in_protected[s] = false;
                self.last_used[s] = self.tick;
                self.map.insert(key, s as u32);
                self.bump_access(layer, expert);
                return Some(s as u32);
            }
        }
        None
    }

    pub fn resolve_batch(&mut self, layer: u16, experts: &[u16]) -> (Vec<u32>, Vec<(ExpertKey, u32)>) {
        assert!(
            experts.len() <= self.active_cap,
            "expert cache capacity {} < unique batch experts {}; increase --expert-slots",
            self.active_cap,
            experts.len()
        );
        self.tick += 1;
        let cur_tick = self.tick;

        // Pass 1: mark hits as freshly used (pinned for this tick!)
        let mut slots = vec![u32::MAX; experts.len()];
        for (i, &eid) in experts.iter().enumerate() {
            let key = ExpertKey { layer, expert: eid };
            if let Some(&slot) = self.map.get(&key) {
                self.last_used[slot as usize] = cur_tick;
                self.bump_access(layer, eid);
                slots[i] = slot;
                self.hits += 1;
            }
        }

        // Pass 2: allocate / evict LRU victim for every miss (deduplicated within batch!)
        let mut to_upload = Vec::new();
        for (i, &eid) in experts.iter().enumerate() {
            if slots[i] != u32::MAX {
                continue;
            }
            let key = ExpertKey { layer, expert: eid };
            // Might already have been allocated earlier in this same batch if duplicate!
            if let Some(&slot) = self.map.get(&key) {
                self.last_used[slot as usize] = cur_tick;
                slots[i] = slot;
                self.hits += 1;
                continue;
            }
            self.misses += 1;

            // Find an empty slot or oldest unpinned victim (last_used < cur_tick, excluding in_flight_slot)
            let fly = self.in_flight_slot.map(|x| x as usize);
            let mut victim = 0usize;
            let mut oldest = u64::MAX;
            for s in 0..self.active_cap {
                if Some(s) == fly {
                    continue;
                }
                if self.owners[s].is_none() {
                    victim = s;
                    break;
                }
                let lu = self.last_used[s];
                if lu < cur_tick && lu < oldest {
                    oldest = lu;
                    victim = s;
                }
            }
            if let Some(old_key) = self.owners[victim] {
                self.map.remove(&old_key);
                if self.in_protected[victim] {
                    self.in_protected[victim] = false;
                    self.protected_count = self.protected_count.saturating_sub(1);
                }
            }
            self.owners[victim] = Some(key);
            self.in_protected[victim] = false;
            self.last_used[victim] = cur_tick;
            self.map.insert(key, victim as u32);
            self.bump_access(layer, eid);
            slots[i] = victim as u32;
            to_upload.push((key, victim as u32));
        }

        (slots, to_upload)
    }
}
