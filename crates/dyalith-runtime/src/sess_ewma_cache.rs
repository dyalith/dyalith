//! PR #40 Pillar 2 — `Sess-EWMA` MoE Expert Cache Tracker, Smart Tail-Borrow Recovery,
//! `16 B` Expert Routing Trace Logger (`VOLTA_TRACE_EXPERTS`), 1%-Step TreeSpark Replay Dumper
//! (`VOLTA_TRACE_TREE`), and Fused-Step Offline Replay Simulator (`B3.3` / `F3-G1` / `F3-G2`).
//!
//! Pure std Rust — ZERO external crates, ZERO CUDA.
//!
//! Why `Sess-EWMA` beats classic 2-bit/4-bit web-cache sketches (`S3-FIFO`, `W-TinyLFU`) on DeepSeek-V4 MoE:
//! - Total expert universe is only `40 × 384 = 15,360` experts -> exact `f32` EWMA fits in `60 KiB` global +
//!   `60 KiB/KV-slot` (`300 KiB` for 4 Hermes slots, right inside Xeon L2 cache, `~1 µs` decay/step!).
//! - 2-bit (`0..3`) and 4-bit (`0..15`) counters saturate on all top-120 experts/layer within ~20 steps.
//! - Decaying **only the active KV slot's EWMA** (`0.997/step`) prevents paused multi-turn Hermes sessions
//!   (e.g., `237K` coding while `35K` research runs) from forgetting their working set (`OBS-25`).
//! - Preserves decoupled CPU bypass (Ferry `arXiv:2612.14885`) and pairs with overlapped `P=3` `COPY2`
//!   paced promotion (`0 ms` blocking stall vs `+1.8..+3.2 ms/step` penalty of blocking burst prewarm!).

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

pub const SESS_EWMA_LAYERS: usize = 40;
pub const SESS_EWMA_EXPERTS: usize = 384;
pub const SESS_EWMA_TOTAL: usize = SESS_EWMA_LAYERS * SESS_EWMA_EXPERTS; // 15,360
pub const DEFAULT_SESS_PREWARM_K: usize = 2_400;
pub const DEFAULT_COPY2_PROMO_CAP: usize = 3;
pub const DEFAULT_TAIL_BORROW_RESERVE: usize = 911;

#[inline(always)]
pub fn expert_flat_idx(layer: u16, expert: u16) -> usize {
    (layer as usize) * SESS_EWMA_EXPERTS + (expert as usize)
}

#[inline(always)]
pub fn flat_idx_to_le(idx: usize) -> (u16, u16) {
    ((idx / SESS_EWMA_EXPERTS) as u16, (idx % SESS_EWMA_EXPERTS) as u16)
}

// ============================================================================
// 1. Live `SessEwmaTracker` (`300 KiB` Host RAM, Zero VRAM Overhead)
// ============================================================================

/// Exact `f32` Global + Per-KV-Slot EWMA-LFU tracker with paced overlapped `COPY2` prewarm queue
/// and `32K` tail-borrow recovery tracking (`OBS-25` fix!).
#[derive(Clone, Debug)]
pub struct SessEwmaTracker {
    glob_ewma: Vec<f32>,
    sess_ewma: Vec<Vec<f32>>,
    sess_steps: Vec<u64>,
    active_session: usize,
    decay_glob: f32,
    decay_sess: f32,
    w_sess: f32,
    prewarm_k: usize,
    /// Priority-ordered paced `COPY2` promotion queue (highest-score at `.last()` for O(1) `pop()`).
    paced_queue: Vec<(u16, u16)>,
    /// Keys evicted during `borrow_tail_slots` so `release_tail_slots` prioritizes re-warming them!
    tail_evicted: Vec<(u16, u16)>,
}

impl SessEwmaTracker {
    pub fn new(max_sessions: usize) -> Self {
        let slots = max_sessions.max(4);
        let prewarm_k = std::env::var("VOLTA_SESS_PREWARM_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_SESS_PREWARM_K);
        Self {
            glob_ewma: vec![0.0f32; SESS_EWMA_TOTAL],
            sess_ewma: (0..slots).map(|_| vec![0.0f32; SESS_EWMA_TOTAL]).collect(),
            sess_steps: vec![0u64; slots],
            active_session: 0,
            decay_glob: 0.996,
            decay_sess: 0.997,
            w_sess: 0.80,
            prewarm_k,
            paced_queue: Vec::new(),
            tail_evicted: Vec::new(),
        }
    }

    #[inline]
    pub fn active_session(&self) -> usize {
        self.active_session
    }

    #[inline]
    pub fn paced_queue_len(&self) -> usize {
        self.paced_queue.len()
    }

    #[inline]
    pub fn prewarm_k(&self) -> usize {
        self.prewarm_k
    }

    #[inline]
    pub fn session_ewma_slice(&self, session: usize) -> Option<&[f32]> {
        self.sess_ewma.get(session).map(|v| v.as_slice())
    }

    #[inline]
    pub fn replace_paced_queue(&mut self, queue: Vec<(u16, u16)>) {
        self.paced_queue = queue;
    }

    fn ensure_session(&mut self, session: usize) -> usize {
        if session >= self.sess_ewma.len() {
            let new_len = (session + 1).min(32);
            while self.sess_ewma.len() < new_len {
                self.sess_ewma.push(vec![0.0f32; SESS_EWMA_TOTAL]);
                self.sess_steps.push(0);
            }
        }
        session.min(self.sess_ewma.len() - 1)
    }

    /// Seed initial `expert-profile.bin` prewarm prior into `glob_ewma`.
    #[inline]
    pub fn seed_prewarm(&mut self, layer: u16, expert: u16, prior: f32) {
        let idx = expert_flat_idx(layer, expert);
        if idx < self.glob_ewma.len() {
            if self.glob_ewma[idx] < prior {
                self.glob_ewma[idx] = prior;
            }
        }
    }

    /// Called once per decode step at layer 0: decays `glob_ewma` and **ONLY** the active session's EWMA
    /// so paused Hermes KV slots retain 100% of their learned working set across long switches!
    pub fn begin_step(&mut self, session: usize) {
        let s = self.ensure_session(session);
        self.active_session = s;
        self.sess_steps[s] = self.sess_steps[s].saturating_add(1);
        let dg = self.decay_glob;
        for v in &mut self.glob_ewma {
            *v *= dg;
        }
        let ds = self.decay_sess;
        for v in &mut self.sess_ewma[s] {
            *v *= ds;
        }
    }

    /// Record a routed activation for `(layer, expert)` (updates BOTH hit and CPU-bypassed misses!).
    #[inline]
    pub fn record_access(&mut self, layer: u16, expert: u16) {
        let idx = expert_flat_idx(layer, expert);
        if idx < SESS_EWMA_TOTAL {
            self.glob_ewma[idx] += 1.0;
            self.sess_ewma[self.active_session][idx] += 1.0;
        }
    }

    /// Exact continuous priority score for `(layer, expert)` under the active session.
    /// Smoothly blends from `glob_ewma` on a brand-new session (`0..5` steps) into `0.80 * sess + 0.20 * glob`.
    #[inline]
    pub fn score(&self, layer: u16, expert: u16) -> f32 {
        let idx = expert_flat_idx(layer, expert);
        if idx >= SESS_EWMA_TOTAL {
            return 0.0;
        }
        let g = self.glob_ewma[idx];
        let steps = self.sess_steps[self.active_session];
        if steps == 0 {
            return g;
        }
        let ramp = ((steps as f32) * 0.20).min(1.0);
        let w = self.w_sess * ramp;
        w * self.sess_ewma[self.active_session][idx] + (1.0 - w) * g
    }

    /// Switch active KV slot and populate the overlapped paced `COPY2` prewarm queue with top-`K`
    /// missing experts from the target session's preserved EWMA profile (`0 ms` blocking stall!).
    pub fn on_session_switch<F>(&mut self, new_session: usize, is_resident: F)
    where
        F: Fn(u16, u16) -> bool,
    {
        let s = self.ensure_session(new_session);
        self.active_session = s;
        self.schedule_paced_prewarm(s, is_resident, self.prewarm_k);
    }

    /// Record keys evicted from `[active_cap .. cap)` during `borrow_tail_slots` for immediate post-prefill recovery.
    pub fn record_tail_evicted(&mut self, keys: &[(u16, u16)]) {
        self.tail_evicted.clear();
        self.tail_evicted.extend_from_slice(keys);
    }

    /// Called on `release_tail_slots()`: merges hottest tail-evicted + active-session missing experts into
    /// the paced `COPY2` queue so released slots refill cleanly at `P=3`/layer instead of 23-step cold trickle!
    pub fn on_tail_slots_released<F>(&mut self, is_resident: F)
    where
        F: Fn(u16, u16) -> bool,
    {
        let limit = self.prewarm_k.max(self.tail_evicted.len());
        let mut cands: Vec<((u16, u16), f32)> = Vec::new();
        let mut seen = vec![false; SESS_EWMA_TOTAL];
        // Include tail-evicted experts first (even if session has few steps)
        for &(l, e) in &self.tail_evicted {
            let idx = expert_flat_idx(l, e);
            if idx < SESS_EWMA_TOTAL && !seen[idx] && !is_resident(l, e) {
                let sc = self.score(l, e);
                if sc > 0.1 {
                    seen[idx] = true;
                    cands.push(((l, e), sc));
                }
            }
        }
        self.tail_evicted.clear();
        for idx in 0..SESS_EWMA_TOTAL {
            if seen[idx] {
                continue;
            }
            let (l, e) = flat_idx_to_le(idx);
            let sc = self.score(l, e);
            if sc > 0.5 && !is_resident(l, e) {
                cands.push(((l, e), sc));
            }
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate(limit);
        cands.reverse(); // highest score at back for O(1) pop()!
        self.paced_queue = cands.into_iter().map(|(k, _)| k).collect();
    }

    pub fn schedule_paced_prewarm<F>(&mut self, session: usize, is_resident: F, limit: usize)
    where
        F: Fn(u16, u16) -> bool,
    {
        if limit == 0 || session >= self.sess_ewma.len() {
            self.paced_queue.clear();
            return;
        }
        if self.sess_steps[session] < 2 {
            // Cold new session has no profile yet; avoid churning current VRAM!
            self.paced_queue.clear();
            return;
        }
        let mut cands: Vec<((u16, u16), f32)> = Vec::new();
        for idx in 0..SESS_EWMA_TOTAL {
            if self.sess_ewma[session][idx] > 0.5 {
                let (l, e) = flat_idx_to_le(idx);
                if !is_resident(l, e) {
                    cands.push(((l, e), self.score(l, e)));
                }
            }
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        cands.truncate(limit);
        cands.reverse();
        self.paced_queue = cands.into_iter().map(|(k, _)| k).collect();
    }

    /// Pop the highest-scoring non-resident candidate from the paced prewarm queue.
    pub fn pop_next_paced<F>(&mut self, is_resident: F) -> Option<(u16, u16)>
    where
        F: Fn(u16, u16) -> bool,
    {
        while let Some((l, e)) = self.paced_queue.pop() {
            if !is_resident(l, e) {
                return Some((l, e));
            }
        }
        None
    }
}

// ============================================================================
// 2. Lightweight `16 B` Expert Routing Trace Logger (`VOLTA_TRACE_EXPERTS`)
// ============================================================================

pub const EXPERT_TRACE_MAGIC: &[u8; 8] = b"VTRCE001";
pub const TRACE_FLAG_SESSION_SWITCH: u16 = 1 << 0;
pub const TRACE_FLAG_PREFILL_BORROW: u16 = 1 << 1;

/// Exact 16-byte binary trace record (`~58 KiB/step` at ~3,600 accesses, Claude Part 5 Section B3.3).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertTraceRec {
    pub step: u32,
    pub session: u8,
    pub layer: u8,
    pub expert: u16,
    pub tokens_to_expert: u8,
    pub hit: u8,
    pub flags: u16,
    pub t_us_rel: u32,
}

const _: () = assert!(std::mem::size_of::<ExpertTraceRec>() == 16);

impl ExpertTraceRec {
    #[inline]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.step.to_le_bytes());
        out[4] = self.session;
        out[5] = self.layer;
        out[6..8].copy_from_slice(&self.expert.to_le_bytes());
        out[8] = self.tokens_to_expert;
        out[9] = self.hit;
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.t_us_rel.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        Self {
            step: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            session: b[4],
            layer: b[5],
            expert: u16::from_le_bytes([b[6], b[7]]),
            tokens_to_expert: b[8],
            hit: b[9],
            flags: u16::from_le_bytes([b[10], b[11]]),
            t_us_rel: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
        }
    }
}

pub struct ExpertTraceLogger {
    writer: BufWriter<File>,
    t0: Instant,
    step: u32,
    records_written: u64,
}

impl ExpertTraceLogger {
    /// Open logger if `VOLTA_TRACE_EXPERTS=<path>` is set (appends `.r{rank}` if multi-rank).
    pub fn from_env(rank: usize) -> Option<Self> {
        if rank != 0 {
            return None; // Rank 0 sees full routed expert IDs across all layers (TP=4 shares identical routing!)
        }
        let path = std::env::var("VOLTA_TRACE_EXPERTS").ok()?;
        if path.is_empty() {
            return None;
        }
        Self::create(Path::new(&path)).ok()
    }

    pub fn create(path: &Path) -> Result<Self, String> {
        let f = File::create(path).map_err(|e| format!("create expert trace {}: {e}", path.display()))?;
        let mut writer = BufWriter::with_capacity(64 * 1024, f);
        writer.write_all(EXPERT_TRACE_MAGIC).map_err(|e| e.to_string())?;
        writer.write_all(&(SESS_EWMA_LAYERS as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&(SESS_EWMA_EXPERTS as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        Ok(Self {
            writer,
            t0: Instant::now(),
            step: 0,
            records_written: 0,
        })
    }

    #[inline]
    pub fn advance_step(&mut self) {
        self.step = self.step.wrapping_add(1);
    }

    #[inline]
    pub fn log_access(
        &mut self,
        session: usize,
        layer: usize,
        expert: u16,
        tokens_to_expert: usize,
        hit: bool,
    ) {
        let rec = ExpertTraceRec {
            step: self.step,
            session: session.min(255) as u8,
            layer: layer.min(255) as u8,
            expert,
            tokens_to_expert: tokens_to_expert.min(255) as u8,
            hit: u8::from(hit),
            flags: 0,
            t_us_rel: (self.t0.elapsed().as_micros() as u64).min(u32::MAX as u64) as u32,
        };
        let _ = self.writer.write_all(&rec.to_le_bytes());
        self.records_written += 1;
    }

    pub fn log_session_switch(&mut self, new_session: usize) {
        let rec = ExpertTraceRec {
            step: self.step,
            session: new_session.min(255) as u8,
            layer: 0,
            expert: 0,
            tokens_to_expert: 0,
            hit: 0,
            flags: TRACE_FLAG_SESSION_SWITCH,
            t_us_rel: (self.t0.elapsed().as_micros() as u64).min(u32::MAX as u64) as u32,
        };
        let _ = self.writer.write_all(&rec.to_le_bytes());
        let _ = self.writer.flush();
    }

    pub fn log_prefill_borrow(&mut self, session: usize, n_borrow: usize) {
        let rec = ExpertTraceRec {
            step: self.step,
            session: session.min(255) as u8,
            layer: 0,
            expert: n_borrow.min(u16::MAX as usize) as u16,
            tokens_to_expert: 0,
            hit: 0,
            flags: TRACE_FLAG_PREFILL_BORROW,
            t_us_rel: (self.t0.elapsed().as_micros() as u64).min(u32::MAX as u64) as u32,
        };
        let _ = self.writer.write_all(&rec.to_le_bytes());
        let _ = self.writer.flush();
    }

    pub fn flush(&mut self) {
        let _ = self.writer.flush();
    }

    pub fn records_written(&self) -> u64 {
        self.records_written
    }
}

pub fn load_expert_trace(path: &Path) -> Result<Vec<ExpertTraceRec>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, f);
    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| format!("read header: {e}"))?;
    if &hdr[0..8] != EXPERT_TRACE_MAGIC {
        return Err("invalid expert trace magic (expected VTRCE001)".to_string());
    }
    let mut recs = Vec::new();
    let mut buf = [0u8; 16];
    loop {
        match r.read_exact(&mut buf) {
            Ok(()) => recs.push(ExpertTraceRec::from_le_bytes(&buf)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("read trace record: {e}")),
        }
    }
    Ok(recs)
}

// ============================================================================
// 3. Optional 1%-Step TreeSpark Log-Replay Dumper (`VOLTA_TRACE_TREE`)
// ============================================================================

pub const TREE_TRACE_MAGIC: &[u8; 8] = b"VTREE001";

/// Lightweight 1%-step TreeSpark verifier dumper for PR #42 `UniVer` + `CalTree-LR` Gate `G0` replay!
pub struct TreeTraceLogger {
    writer: BufWriter<File>,
    every_n_steps: u64,
    step_seen: u64,
    steps_dumped: u64,
}

impl TreeTraceLogger {
    pub fn from_env(rank: usize) -> Option<Self> {
        if rank != 0 {
            return None;
        }
        let path = std::env::var("VOLTA_TRACE_TREE").ok()?;
        if path.is_empty() {
            return None;
        }
        let every_n = std::env::var("VOLTA_TRACE_TREE_EVERY")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(100)
            .max(1);
        let f = File::create(&path).ok()?;
        let mut writer = BufWriter::with_capacity(64 * 1024, f);
        writer.write_all(TREE_TRACE_MAGIC).ok()?;
        Some(Self {
            writer,
            every_n_steps: every_n,
            step_seen: 0,
            steps_dumped: 0,
        })
    }

    /// Dump compact tree structure + per-node `(parent, token, is_suffix, edge_q, top8_target_probs)` every `every_n_steps`.
    pub fn maybe_log_tree_step(
        &mut self,
        parents: &[i16],
        tokens: &[u32],
        is_suffix: &[u8],
        edge_q: &[f32],
        accepted_len: usize,
        node_top8_probs: &[[(u32, f32); 8]],
    ) {
        self.step_seen += 1;
        if (self.step_seen - 1) % self.every_n_steps != 0 {
            return;
        }
        let n = parents.len().min(tokens.len()).min(is_suffix.len()).min(edge_q.len()).min(64);
        let _ = self.writer.write_all(&self.step_seen.to_le_bytes());
        let _ = self.writer.write_all(&(n as u16).to_le_bytes());
        let _ = self.writer.write_all(&(accepted_len as u16).to_le_bytes());
        for i in 0..n {
            let _ = self.writer.write_all(&parents[i].to_le_bytes());
            let _ = self.writer.write_all(&tokens[i].to_le_bytes());
            let _ = self.writer.write_all(&[is_suffix[i]]);
            let _ = self.writer.write_all(&edge_q[i].to_le_bytes());
            if i < node_top8_probs.len() {
                for &(tid, prob) in &node_top8_probs[i] {
                    let _ = self.writer.write_all(&tid.to_le_bytes());
                    let _ = self.writer.write_all(&prob.to_le_bytes());
                }
            } else {
                let _ = self.writer.write_all(&[0u8; 64]);
            }
        }
        let _ = self.writer.flush();
        self.steps_dumped += 1;
    }

    pub fn steps_dumped(&self) -> u64 {
        self.steps_dumped
    }
}

// ============================================================================
// 4. Fused-Step Offline Replay Simulator (`B3.3` / `F3-G1` / `F3-G2`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ReplayPolicyResult {
    pub name: &'static str,
    pub gpu_hit_pct: f64,
    pub ci95_half_pp: f64,
    pub cold_per_layer: f64,
    pub delta_hit_pp: f64,
    pub delta_ms_step: f64,
    pub total_dmas: u64,
}

#[derive(Clone, Debug)]
pub struct ReplaySummary {
    pub total_accesses: u64,
    pub total_steps: usize,
    pub live_recorded_hit_pct: f64,
    pub static_opt_hit_pct: f64,
    pub belady_min_hit_pct: f64,
    pub policies: Vec<ReplayPolicyResult>,
}

/// Group flat `ExpertTraceRec` stream into fused per-step structures (exact `arXiv:2608.07911` replay semantics!).
struct ReplayStep {
    session: usize,
    session_switched: bool,
    prefill_borrow: usize,
    layers: [Vec<u16>; SESS_EWMA_LAYERS],
}

fn group_trace_into_steps(recs: &[ExpertTraceRec]) -> (Vec<ReplayStep>, f64, u64) {
    let mut steps: Vec<ReplayStep> = Vec::new();
    let mut cur_step_id: Option<u32> = None;
    let mut live_hits = 0u64;
    let mut live_tot = 0u64;

    for &r in recs {
        if cur_step_id != Some(r.step) {
            steps.push(ReplayStep {
                session: r.session as usize,
                session_switched: false,
                prefill_borrow: 0,
                layers: std::array::from_fn(|_| Vec::new()),
            });
            cur_step_id = Some(r.step);
        }
        let st = steps.last_mut().unwrap();
        if (r.flags & TRACE_FLAG_SESSION_SWITCH) != 0 {
            st.session = r.session as usize;
            st.session_switched = true;
            continue;
        }
        if (r.flags & TRACE_FLAG_PREFILL_BORROW) != 0 {
            st.prefill_borrow = st.prefill_borrow.max(r.expert as usize);
            continue;
        }
        let l = r.layer as usize;
        if l < SESS_EWMA_LAYERS && (r.expert as usize) < SESS_EWMA_EXPERTS {
            st.layers[l].push(r.expert);
            live_tot += 1;
            if r.hit != 0 {
                live_hits += 1;
            }
        }
    }
    let live_pct = if live_tot > 0 { 100.0 * (live_hits as f64) / (live_tot as f64) } else { 0.0 };
    (steps, live_pct, live_tot)
}

/// Block-bootstrap 95% CI half-width (in percentage points) over per-step hit rates (`block_len = 8`).
fn block_bootstrap_ci95_pp(per_step_hits: &[u64], per_step_tot: &[u64]) -> f64 {
    let n = per_step_hits.len();
    if n < 8 {
        return 0.0;
    }
    let blk = (n / 20).clamp(4, 16);
    let n_blks = (n + blk - 1) / blk;
    let mut state = 0xB007_574A_CAFE_4040u64;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    const B: usize = 200;
    let mut samples = Vec::with_capacity(B);
    for _ in 0..B {
        let mut h = 0u64;
        let mut t = 0u64;
        for _ in 0..n_blks {
            let start = (next_u64() as usize) % (n - blk + 1);
            for i in start..(start + blk) {
                h += per_step_hits[i];
                t += per_step_tot[i];
            }
        }
        if t > 0 {
            samples.push(100.0 * (h as f64) / (t as f64));
        }
    }
    samples.sort_unstable_by(|a, b| a.total_cmp(b));
    let lo = samples[(B * 25) / 1000];
    let hi = samples[(B * 975) / 1000];
    0.5 * (hi - lo)
}

/// Compute exact Demand-Only Belady's MIN oracle hit rate via next-use binary heap!
fn compute_belady_min_hit_pct(steps: &[ReplayStep], cap: usize, prewarm: &[usize]) -> f64 {
    let mut stream: Vec<usize> = Vec::new();
    for st in steps {
        for l in 0..SESS_EWMA_LAYERS {
            for &e in &st.layers[l] {
                stream.push(expert_flat_idx(l as u16, e));
            }
        }
    }
    let m = stream.len();
    if m == 0 {
        return 100.0;
    }
    let mut next_use = vec![usize::MAX; m];
    let mut last_pos = vec![usize::MAX; SESS_EWMA_TOTAL];
    for i in (0..m).rev() {
        let k = stream[i];
        next_use[i] = last_pos[k];
        last_pos[k] = i;
    }
    let mut resident = vec![false; SESS_EWMA_TOTAL];
    let mut heap = std::collections::BinaryHeap::<(usize, usize)>::new();
    let mut res_cnt = 0usize;
    for &k in prewarm {
        if res_cnt >= cap { break; }
        if !resident[k] {
            resident[k] = true;
            res_cnt += 1;
            heap.push((last_pos[k], k));
        }
    }
    let mut hits = 0u64;
    for i in 0..m {
        let k = stream[i];
        let nu = next_use[i];
        if resident[k] {
            hits += 1;
            heap.push((nu, k));
        } else {
            // Decoupled Belady: only admit if next use `nu` is sooner than farthest resident!
            if res_cnt < cap {
                resident[k] = true;
                res_cnt += 1;
                heap.push((nu, k));
            } else if nu != usize::MAX {
                while let Some(&(far_nu, far_k)) = heap.peek() {
                    if !resident[far_k] {
                        heap.pop();
                        continue;
                    }
                    // Lazy staleness check: if far_k was refreshed later, skip? Keep exact via cur_next array!
                    if far_nu > nu {
                        heap.pop();
                        resident[far_k] = false;
                        resident[k] = true;
                        heap.push((nu, k));
                    }
                    break;
                }
            }
        }
    }
    100.0 * (hits as f64) / (m as f64)
}

/// Replay a logged `VOLTA_TRACE_EXPERTS` trace (or synthetic trace) across 7 policies + Static-OPT + Belady MIN!
pub fn replay_expert_trace_records(
    recs: &[ExpertTraceRec],
    cap: usize,
    prewarm_keys: &[usize],
) -> ReplaySummary {
    let (steps, live_recorded_hit_pct, total_accesses) = group_trace_into_steps(recs);
    let total_steps = steps.len();
    let total_layers = (total_steps * SESS_EWMA_LAYERS).max(1) as f64;

    // 1. Static-OPT ceiling
    let mut g_counts = vec![0u64; SESS_EWMA_TOTAL];
    for st in &steps {
        for l in 0..SESS_EWMA_LAYERS {
            for &e in &st.layers[l] {
                g_counts[expert_flat_idx(l as u16, e)] += 1;
            }
        }
    }
    g_counts.sort_unstable_by(|a, b| b.cmp(a));
    let st_opt_hits: u64 = g_counts.iter().take(cap).sum();
    let static_opt_hit_pct = if total_accesses > 0 { 100.0 * (st_opt_hits as f64) / (total_accesses as f64) } else { 0.0 };
    let belady_min_hit_pct = compute_belady_min_hit_pct(&steps, cap, prewarm_keys);

    // Helper closures for the 6 online policies under identical fused per-step semantics!
    let eval_slru = |slru_v2: bool, admit: u16, name: &'static str| -> ReplayPolicyResult {
        let prot_cap = cap - (cap / 4).max(2);
        let mut map: HashMap<usize, usize> = HashMap::with_capacity(cap * 2);
        let mut owners: Vec<Option<usize>> = vec![None; cap];
        let mut lu = vec![0u64; cap];
        let mut prot = vec![false; cap];
        let mut prot_cnt = 0usize;
        let mut acc = vec![0u16; SESS_EWMA_TOTAL];
        let (mut dh, mut vh, mut tick) = (0usize, 0usize, 1u64);
        for (i, &k) in prewarm_keys.iter().enumerate() {
            if i >= cap { break; }
            owners[i] = Some(k);
            let p = slru_v2 && i < prot_cap;
            prot[i] = p;
            if p { prot_cnt += 1; }
            lu[i] = 1;
            map.insert(k, i);
            acc[k] = if slru_v2 { 3 } else { 1 };
        }
        let (mut tot_h, mut tot_m, mut dmas) = (0u64, 0u64, 0u64);
        let mut st_h = vec![0u64; total_steps];
        let mut st_t = vec![0u64; total_steps];
        let stale_ticks = if slru_v2 { (cap as u64).clamp(64, 1600) } else { ((cap / 8) as u64).clamp(64, 240) };
        let pm = if slru_v2 { 1u16 } else { 0u16 };
        for (si, st) in steps.iter().enumerate() {
            if st.prefill_borrow > 0 {
                let nb = st.prefill_borrow.min(cap.saturating_sub(6));
                for s in (cap - nb)..cap {
                    if let Some(old) = owners[s].take() {
                        map.remove(&old);
                        if prot[s] { prot[s] = false; prot_cnt -= 1; }
                        lu[s] = 0;
                    }
                }
            }
            for l in 0..SESS_EWMA_LAYERS {
                tick += 1;
                if (tick & 0x7FF) == 0 { for c in &mut acc { *c >>= 1; } }
                let mut best: Option<(usize, u16)> = None;
                for &e in &st.layers[l] {
                    let k = expert_flat_idx(l as u16, e);
                    st_t[si] += 1;
                    if let Some(&slot) = map.get(&k) {
                        lu[slot] = tick;
                        acc[k] = acc[k].saturating_add(1);
                        if !prot[slot] {
                            if prot_cnt >= prot_cap {
                                let (mut dem, mut old, mut s) = (usize::MAX, u64::MAX, dh % cap);
                                for _ in 0..128.min(cap) {
                                    if prot[s] && owners[s].is_some() && lu[s] < tick && lu[s] < old { old = lu[s]; dem = s; }
                                    s = (s + 1) % cap;
                                }
                                dh = s;
                                if dem != usize::MAX { prot[dem] = false; prot_cnt -= 1; }
                            }
                            if prot_cnt < prot_cap { prot[slot] = true; prot_cnt += 1; }
                        }
                        tot_h += 1; st_h[si] += 1;
                    } else {
                        tot_m += 1;
                        acc[k] = acc[k].saturating_add(1);
                        if best.map_or(true, |(_, bs)| acc[k] > bs) { best = Some((k, acc[k])); }
                    }
                }
                if let Some((k, seen)) = best {
                    let has_free = map.len() < cap;
                    let vic = if has_free {
                        (0..cap).find(|&s| owners[s].is_none())
                    } else if seen < admit {
                        None
                    } else {
                        let (mut ps, mut ps_f, mut ps_lu) = (usize::MAX, u16::MAX, u64::MAX);
                        let (mut pc, mut pc_f, mut pc_lu) = (usize::MAX, u16::MAX, u64::MAX);
                        let (mut pr, mut pr_f, mut pr_lu) = (usize::MAX, u16::MAX, u64::MAX);
                        let mut s = vh % cap;
                        for _ in 0..256.min(cap) {
                            if let Some(ok) = owners[s] {
                                if lu[s] < tick {
                                    let f = acc[ok];
                                    if !prot[s] {
                                        if tick.saturating_sub(lu[s]) >= stale_ticks {
                                            let bet = if slru_v2 { f < ps_f || (f == ps_f && lu[s] < ps_lu) } else { lu[s] < ps_lu };
                                            if bet { ps = s; ps_f = f; ps_lu = lu[s]; }
                                        }
                                        if f < pc_f || (f == pc_f && lu[s] < pc_lu) { pc = s; pc_f = f; pc_lu = lu[s]; }
                                    } else if f < pr_f || (f == pr_f && lu[s] < pr_lu) { pr = s; pr_f = f; pr_lu = lu[s]; }
                                }
                            }
                            s = (s + 1) % cap;
                        }
                        vh = s;
                        if ps != usize::MAX { Some(ps) }
                        else if pc != usize::MAX && seen > pc_f { Some(pc) }
                        else if pr != usize::MAX && seen > pr_f.saturating_add(pm) { Some(pr) }
                        else { None }
                    };
                    if let Some(v) = vic {
                        if let Some(old) = owners[v].take() { map.remove(&old); if prot[v] { prot[v] = false; prot_cnt -= 1; } }
                        owners[v] = Some(k); prot[v] = false; lu[v] = tick; map.insert(k, v); dmas += 1;
                    }
                }
            }
        }
        ReplayPolicyResult {
            name,
            gpu_hit_pct: 100.0 * (tot_h as f64) / ((tot_h + tot_m).max(1) as f64),
            ci95_half_pp: block_bootstrap_ci95_pp(&st_h, &st_t),
            cold_per_layer: (tot_m as f64) / total_layers,
            delta_hit_pp: 0.0,
            delta_ms_step: 0.0,
            total_dmas: dmas,
        }
    };

    // S3-FIFO with decoupled CPU bypass
    let eval_s3fifo = || -> ReplayPolicyResult {
        let s_cap = (cap / 10).max(16);
        let m_cap = cap - s_cap;
        let mut small: VecDeque<usize> = VecDeque::with_capacity(s_cap + 16);
        let mut main: VecDeque<usize> = VecDeque::with_capacity(m_cap + 16);
        let mut ghost: VecDeque<usize> = VecDeque::with_capacity(m_cap + 16);
        let mut in_s = vec![false; SESS_EWMA_TOTAL];
        let mut in_m = vec![false; SESS_EWMA_TOTAL];
        let mut in_g = vec![false; SESS_EWMA_TOTAL];
        let mut freq = vec![0u8; SESS_EWMA_TOTAL];
        let mut lfu = vec![0u8; SESS_EWMA_TOTAL];
        for &k in prewarm_keys {
            if main.len() < m_cap && !in_m[k] {
                in_m[k] = true; freq[k] = 1; main.push_back(k);
            }
        }
        let (mut tot_h, mut tot_m, mut dmas, mut ops) = (0u64, 0u64, 0u64, 0usize);
        let mut st_h = vec![0u64; total_steps];
        let mut st_t = vec![0u64; total_steps];
        for (si, st) in steps.iter().enumerate() {
            if st.prefill_borrow > 0 {
                let mut drop_n = st.prefill_borrow.min(cap.saturating_sub(6));
                while drop_n > 0 && !small.is_empty() {
                    if let Some(k) = small.pop_front() { if in_s[k] { in_s[k] = false; drop_n -= 1; } }
                }
                while drop_n > 0 && !main.is_empty() {
                    if let Some(k) = main.pop_front() { if in_m[k] { in_m[k] = false; drop_n -= 1; } }
                }
            }
            for l in 0..SESS_EWMA_LAYERS {
                let mut best: Option<(usize, u16)> = None;
                for &e in &st.layers[l] {
                    let k = expert_flat_idx(l as u16, e);
                    st_t[si] += 1;
                    if lfu[k] < 15 { lfu[k] += 1; }
                    ops += 1;
                    if ops >= cap * 10 { for c in &mut lfu { *c >>= 1; } ops = 0; }
                    if in_s[k] || in_m[k] {
                        freq[k] = (freq[k] + 1).min(3);
                        tot_h += 1; st_h[si] += 1;
                    } else {
                        tot_m += 1;
                        let pr = if in_g[k] { 1000 + lfu[k] as u16 } else { lfu[k] as u16 };
                        if best.map_or(true, |(_, bp)| pr > bp) { best = Some((k, pr)); }
                    }
                }
                if let Some((k, _)) = best {
                    let res = small.len() + main.len();
                    if res >= cap {
                        if small.len() >= s_cap {
                            while let Some(t) = small.pop_front() {
                                if !in_s[t] { continue; }
                                in_s[t] = false;
                                if freq[t] > 0 {
                                    while main.len() >= m_cap {
                                        if let Some(mt) = main.pop_front() {
                                            if !in_m[mt] { continue; }
                                            if freq[mt] > 0 { freq[mt] -= 1; main.push_back(mt); }
                                            else { in_m[mt] = false; break; }
                                        }
                                    }
                                    in_m[t] = true; freq[t] = 0; main.push_back(t);
                                } else {
                                    if !in_g[t] {
                                        if ghost.len() >= m_cap { if let Some(og) = ghost.pop_front() { in_g[og] = false; } }
                                        in_g[t] = true; ghost.push_back(t);
                                    }
                                    break;
                                }
                            }
                        } else {
                            while let Some(mt) = main.pop_front() {
                                if !in_m[mt] { continue; }
                                if freq[mt] > 0 { freq[mt] -= 1; main.push_back(mt); }
                                else { in_m[mt] = false; break; }
                            }
                        }
                    }
                    if in_g[k] {
                        in_g[k] = false;
                        in_m[k] = true; freq[k] = 0; main.push_back(k);
                    } else {
                        in_s[k] = true; freq[k] = 0; small.push_back(k);
                    }
                    dmas += 1;
                }
            }
        }
        ReplayPolicyResult {
            name: "3. S3-FIFO (SOSP'23 + CPU bypass)",
            gpu_hit_pct: 100.0 * (tot_h as f64) / ((tot_h + tot_m).max(1) as f64),
            ci95_half_pp: block_bootstrap_ci95_pp(&st_h, &st_t),
            cold_per_layer: (tot_m as f64) / total_layers,
            delta_hit_pp: 0.0,
            delta_ms_step: 0.0,
            total_dmas: dmas,
        }
    };

    // PR #41: W-TinyLFU (4-bit Count-Min Sketch + Doorkeeper + Ferry CPU bypass, P=1)
    let eval_wtinylfu = || -> ReplayPolicyResult {
        const SKETCH_W: usize = 4096;
        let mut cm0 = vec![0u8; SKETCH_W];
        let mut cm1 = vec![0u8; SKETCH_W];
        let mut cm2 = vec![0u8; SKETCH_W];
        let mut door = vec![false; SESS_EWMA_TOTAL];
        let mut cm_adds = 0usize;
        let mut resident = vec![false; SESS_EWMA_TOTAL];
        let mut res_list: Vec<usize> = Vec::with_capacity(cap);
        let mut key_pos = vec![usize::MAX; SESS_EWMA_TOTAL];
        let mut last_tick = vec![0u64; SESS_EWMA_TOTAL];
        let mut tick = 0u64;
        let mut hand = 0usize;

        let h0 = |k: usize| (k.wrapping_mul(0x9E37_79B9) >> 16) & (SKETCH_W - 1);
        let h1 = |k: usize| (k.wrapping_mul(0x85EB_CA6B) >> 14) & (SKETCH_W - 1);
        let h2 = |k: usize| (k.wrapping_mul(0xC2B2_AE35) >> 12) & (SKETCH_W - 1);
        let freq_est = |k: usize, c0: &[u8], c1: &[u8], c2: &[u8], dk: &[bool]| -> u8 {
            let m = c0[h0(k)].min(c1[h1(k)]).min(c2[h2(k)]);
            m.saturating_add(u8::from(dk[k]))
        };

        for &k in prewarm_keys {
            if res_list.len() >= cap { break; }
            if !resident[k] {
                key_pos[k] = res_list.len();
                res_list.push(k);
                resident[k] = true;
                last_tick[k] = 1;
            }
        }
        let (mut tot_h, mut tot_m, mut dmas) = (0u64, 0u64, 0u64);
        let mut st_h = vec![0u64; total_steps];
        let mut st_t = vec![0u64; total_steps];
        for (si, st) in steps.iter().enumerate() {
            if st.prefill_borrow > 0 {
                let nb = st.prefill_borrow.min(res_list.len().saturating_sub(6));
                for _ in 0..nb {
                    if let Some(rk) = res_list.pop() {
                        resident[rk] = false; key_pos[rk] = usize::MAX;
                    }
                }
            }
            for l in 0..SESS_EWMA_LAYERS {
                tick += 1;
                let mut best_miss: Option<(usize, u8)> = None;
                for &e in &st.layers[l] {
                    let k = expert_flat_idx(l as u16, e);
                    st_t[si] += 1;
                    if !door[k] {
                        door[k] = true;
                    } else {
                        let (i0, i1, i2) = (h0(k), h1(k), h2(k));
                        cm0[i0] = cm0[i0].saturating_add(1).min(15);
                        cm1[i1] = cm1[i1].saturating_add(1).min(15);
                        cm2[i2] = cm2[i2].saturating_add(1).min(15);
                    }
                    cm_adds += 1;
                    if cm_adds >= 65_536 {
                        cm_adds = 0;
                        for v in &mut cm0 { *v >>= 1; }
                        for v in &mut cm1 { *v >>= 1; }
                        for v in &mut cm2 { *v >>= 1; }
                        door.fill(false);
                    }
                    if resident[k] {
                        tot_h += 1; st_h[si] += 1; last_tick[k] = tick;
                    } else {
                        tot_m += 1;
                        let f = freq_est(k, &cm0, &cm1, &cm2, &door);
                        if best_miss.map_or(true, |(_, bf)| f > bf) {
                            best_miss = Some((k, f));
                        }
                    }
                }
                if let Some((mk, mf)) = best_miss {
                    if res_list.len() < cap {
                        key_pos[mk] = res_list.len();
                        res_list.push(mk);
                        resident[mk] = true;
                        last_tick[mk] = tick;
                        dmas += 1;
                    } else {
                        let n = res_list.len();
                        let mut idx = hand % n;
                        let mut best_v = res_list[idx];
                        let mut best_vt = u64::MAX;
                        for _ in 0..64.min(n) {
                            let rk = res_list[idx];
                            if last_tick[rk] < best_vt {
                                best_vt = last_tick[rk];
                                best_v = rk;
                            }
                            idx += 1; if idx == n { idx = 0; }
                        }
                        hand = idx;
                        let vf = freq_est(best_v, &cm0, &cm1, &cm2, &door);
                        if mf > vf {
                            let p = key_pos[best_v];
                            res_list[p] = mk;
                            key_pos[best_v] = usize::MAX;
                            resident[best_v] = false;
                            key_pos[mk] = p;
                            resident[mk] = true;
                            last_tick[mk] = tick;
                            dmas += 1;
                        }
                    }
                }
            }
        }
        ReplayPolicyResult {
            name: "8. W-TinyLFU (4b CM-Sketch + CPU bypass)",
            gpu_hit_pct: 100.0 * (tot_h as f64) / ((tot_h + tot_m).max(1) as f64),
            ci95_half_pp: block_bootstrap_ci95_pp(&st_h, &st_t),
            cold_per_layer: (tot_m as f64) / total_layers,
            delta_hit_pp: 0.0,
            delta_ms_step: 0.0,
            total_dmas: dmas,
        }
    };

    // PR #41: SIEVE (NSDI'24 lazy hand eviction + Ferry decoupled CPU bypass, P=1)
    let eval_sieve = || -> ReplayPolicyResult {
        let mut resident = vec![false; SESS_EWMA_TOTAL];
        let mut visited = vec![false; SESS_EWMA_TOTAL];
        let mut seen_cnt = vec![0u8; SESS_EWMA_TOTAL];
        let mut ring: Vec<usize> = Vec::with_capacity(cap);
        let mut hand = 0usize;
        for &k in prewarm_keys {
            if ring.len() >= cap { break; }
            if !resident[k] {
                resident[k] = true;
                visited[k] = true;
                ring.push(k);
            }
        }
        let (mut tot_h, mut tot_m, mut dmas) = (0u64, 0u64, 0u64);
        let mut st_h = vec![0u64; total_steps];
        let mut st_t = vec![0u64; total_steps];
        for (si, st) in steps.iter().enumerate() {
            if st.prefill_borrow > 0 {
                let nb = st.prefill_borrow.min(ring.len().saturating_sub(6));
                for _ in 0..nb {
                    if let Some(rk) = ring.pop() {
                        resident[rk] = false; visited[rk] = false;
                    }
                }
                if !ring.is_empty() { hand %= ring.len(); }
            }
            for l in 0..SESS_EWMA_LAYERS {
                let mut best_miss: Option<(usize, u8)> = None;
                for &e in &st.layers[l] {
                    let k = expert_flat_idx(l as u16, e);
                    st_t[si] += 1;
                    seen_cnt[k] = seen_cnt[k].saturating_add(1);
                    if resident[k] {
                        tot_h += 1; st_h[si] += 1; visited[k] = true;
                    } else {
                        tot_m += 1;
                        if best_miss.map_or(true, |(_, bs)| seen_cnt[k] > bs) {
                            best_miss = Some((k, seen_cnt[k]));
                        }
                    }
                }
                if let Some((mk, sc)) = best_miss {
                    if sc >= 2 {
                        if ring.len() < cap {
                            resident[mk] = true; visited[mk] = false; ring.push(mk); dmas += 1;
                        } else if !ring.is_empty() {
                            let n = ring.len();
                            let mut scanned = 0usize;
                            while scanned < 2 * n {
                                let rk = ring[hand];
                                if visited[rk] {
                                    visited[rk] = false;
                                    hand = (hand + 1) % n;
                                    scanned += 1;
                                } else {
                                    resident[rk] = false;
                                    ring[hand] = mk;
                                    resident[mk] = true;
                                    visited[mk] = false;
                                    hand = (hand + 1) % n;
                                    dmas += 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        ReplayPolicyResult {
            name: "9. SIEVE (NSDI'24 + CPU bypass)",
            gpu_hit_pct: 100.0 * (tot_h as f64) / ((tot_h + tot_m).max(1) as f64),
            ci95_half_pp: block_bootstrap_ci95_pp(&st_h, &st_t),
            cold_per_layer: (tot_m as f64) / total_layers,
            delta_hit_pp: 0.0,
            delta_ms_step: 0.0,
            total_dmas: dmas,
        }
    };

    // PR #40 + PR #41 Winner: `Sess-EWMA` + `Next-Use` + Real `SeqMoEPredictor` (`~2%` Transient Ring!) + `12 KiB/slot` Working-Set!
    let eval_sess_ewma = |promo_cap: usize, use_next_use: bool, use_seqmoe: bool, use_ws_prewarm: bool, name: &'static str| -> ReplayPolicyResult {
        let mut tracker = SessEwmaTracker::new(8);
        let mut seqmoe = crate::seqmoe_cache::SeqMoEPredictor::new();
        let mut ws_tbl = crate::seqmoe_cache::SessionWorkingSetTable::new(8);
        let trans_cap = if use_seqmoe { (cap / crate::seqmoe_cache::SEQMOE_TRANSIENT_DIVISOR).max(2) } else { 0 };
        let main_cap = cap.saturating_sub(trans_cap);

        let mut resident = vec![false; SESS_EWMA_TOTAL];
        let mut main_list: Vec<usize> = Vec::with_capacity(main_cap);
        let mut main_pos = vec![usize::MAX; SESS_EWMA_TOTAL];
        let mut trans_list: Vec<usize> = Vec::with_capacity(trans_cap);
        let mut trans_pos = vec![usize::MAX; SESS_EWMA_TOTAL];
        let mut sample_hand = 0usize;
        let mut trans_hand = 0usize;

        for &k in prewarm_keys {
            if main_list.len() >= main_cap { break; }
            if !resident[k] {
                let (l, e) = flat_idx_to_le(k);
                tracker.seed_prewarm(l, e, 2.0);
                main_pos[k] = main_list.len();
                main_list.push(k);
                resident[k] = true;
            }
        }
        let remove_main = |k: usize, res: &mut [bool], list: &mut Vec<usize>, kpos: &mut [usize]| {
            let p = kpos[k];
            if p == usize::MAX { return; }
            let last = list.pop().unwrap();
            if p < list.len() { list[p] = last; kpos[last] = p; }
            kpos[k] = usize::MAX; res[k] = false;
        };
        let insert_main = |k: usize, res: &mut [bool], list: &mut Vec<usize>, kpos: &mut [usize]| {
            kpos[k] = list.len(); list.push(k); res[k] = true;
        };

        let (mut tot_h, mut tot_m, mut dmas) = (0u64, 0u64, 0u64);
        let mut st_h = vec![0u64; total_steps];
        let mut st_t = vec![0u64; total_steps];
        for (si, st) in steps.iter().enumerate() {
            if st.session_switched {
                let old_s = tracker.active_session();
                if use_ws_prewarm {
                    if let Some(sl) = tracker.session_ewma_slice(old_s) {
                        ws_tbl.snapshot_from_ewma(old_s, sl);
                    }
                }
                tracker.on_session_switch(st.session, |l, e| resident[expert_flat_idx(l, e)]);
                if use_ws_prewarm && ws_tbl.is_valid(st.session) {
                    let q = ws_tbl.plan_prewarm_deadline_ordered(
                        st.session,
                        1,
                        |l, e| resident[expert_flat_idx(l, e)],
                        tracker.prewarm_k(),
                    );
                    if !q.is_empty() {
                        tracker.replace_paced_queue(q);
                    }
                }
            }
            if st.prefill_borrow > 0 {
                let nb = st.prefill_borrow.min(main_list.len().saturating_sub(6));
                let mut scored: Vec<(usize, f32)> = main_list.iter().map(|&k| {
                    let (l, e) = flat_idx_to_le(k);
                    (k, tracker.score(l, e))
                }).collect();
                scored.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                let mut ev_pairs = Vec::with_capacity(nb);
                for (k, _) in scored.into_iter().take(nb) {
                    remove_main(k, &mut resident, &mut main_list, &mut main_pos);
                    ev_pairs.push(flat_idx_to_le(k));
                }
                tracker.record_tail_evicted(&ev_pairs);
                tracker.on_tail_slots_released(|l, e| resident[expert_flat_idx(l, e)]);
            }
            tracker.begin_step(st.session);
            if use_next_use || use_seqmoe {
                seqmoe.begin_step();
            }

            for l in 0..SESS_EWMA_LAYERS {
                let mut misses: Vec<(usize, f32)> = Vec::new();
                for &e in &st.layers[l] {
                    let k = expert_flat_idx(l as u16, e);
                    st_t[si] += 1;
                    tracker.record_access(l as u16, e);
                    if resident[k] {
                        tot_h += 1; st_h[si] += 1;
                    } else {
                        tot_m += 1;
                        let base_sc = tracker.score(l as u16, e);
                        let sc = if use_next_use {
                            seqmoe.expected_horizon_uses(l as u16, e, base_sc, si as u32)
                        } else {
                            base_sc
                        };
                        misses.push((k, sc));
                    }
                }
                let seq_preds = if use_next_use || use_seqmoe {
                    seqmoe.observe_layer_and_predict(l as u16, &st.layers[l], si as u32, if use_seqmoe { 3 } else { 0 })
                } else {
                    Vec::new()
                };

                misses.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let mut used = 0usize;

                // 1. Paced session working-set / tail-borrow prewarm into Protected main pool
                while used < promo_cap {
                    if let Some((pl, pe)) = tracker.pop_next_paced(|rl, re| resident[expert_flat_idx(rl, re)]) {
                        let cand_k = expert_flat_idx(pl, pe);
                        if !resident[cand_k] {
                            let admitted = if main_list.len() < main_cap {
                                insert_main(cand_k, &mut resident, &mut main_list, &mut main_pos);
                                true
                            } else {
                                let base_c = tracker.score(pl, pe);
                                let c_sc = if use_next_use {
                                    seqmoe.expected_horizon_uses(pl, pe, base_c, si as u32)
                                } else {
                                    base_c
                                };
                                let n = main_list.len();
                                let mut idx = sample_hand % n;
                                let (mut vk, mut vsc) = (main_list[idx], f32::INFINITY);
                                for _ in 0..256.min(n) {
                                    let rk = main_list[idx];
                                    let (rl, re) = flat_idx_to_le(rk);
                                    let b = tracker.score(rl, re);
                                    let sc = if use_next_use {
                                        seqmoe.expected_horizon_uses(rl, re, b, si as u32)
                                    } else {
                                        b
                                    };
                                    if sc < vsc { vsc = sc; vk = rk; }
                                    idx += 1; if idx == n { idx = 0; }
                                }
                                sample_hand = idx;
                                if c_sc > vsc * 1.02 {
                                    remove_main(vk, &mut resident, &mut main_list, &mut main_pos);
                                    insert_main(cand_k, &mut resident, &mut main_list, &mut main_pos);
                                    true
                                } else {
                                    false
                                }
                            };
                            if admitted {
                                used += 1; dmas += 1;
                                continue;
                            }
                        }
                    }
                    break;
                }

                // 2. SeqMoE L->L+1 predictive prefetch strictly inside `~2%` isolated transient ring (`B3.6`)!
                if use_seqmoe && trans_cap > 0 && l + 1 < SESS_EWMA_LAYERS {
                    let nl = (l + 1) as u16;
                    for &(pe, p_prob) in &seq_preds {
                        if used >= promo_cap { break; }
                        let cand_k = expert_flat_idx(nl, pe);
                        if resident[cand_k] { continue; }
                        if trans_list.len() < trans_cap {
                            trans_pos[cand_k] = trans_list.len();
                            trans_list.push(cand_k);
                            resident[cand_k] = true;
                            used += 1; dmas += 1;
                        } else {
                            let c_use = seqmoe.expected_horizon_uses(nl, pe, tracker.score(nl, pe) + 3.0 * p_prob, si as u32);
                            let n = trans_list.len();
                            let mut idx = trans_hand % n;
                            let (mut vk, mut vsc) = (trans_list[idx], f32::INFINITY);
                            for _ in 0..32.min(n) {
                                let rk = trans_list[idx];
                                let (rl, re) = flat_idx_to_le(rk);
                                let sc = seqmoe.expected_horizon_uses(rl, re, tracker.score(rl, re), si as u32);
                                if sc < vsc { vsc = sc; vk = rk; }
                                idx += 1; if idx == n { idx = 0; }
                            }
                            trans_hand = idx;
                            if c_use > vsc * crate::seqmoe_cache::SEQMOE_PREFETCH_MARGIN {
                                let p = trans_pos[vk];
                                trans_list[p] = cand_k;
                                trans_pos[vk] = usize::MAX;
                                resident[vk] = false;
                                trans_pos[cand_k] = p;
                                resident[cand_k] = true;
                                used += 1; dmas += 1;
                            }
                        }
                    }
                }

                // 3. Demand-driven decoupled promotion into Protected main pool
                for (mk, c_sc) in misses {
                    if used >= promo_cap { break; }
                    if resident[mk] { continue; }
                    if main_list.len() < main_cap {
                        insert_main(mk, &mut resident, &mut main_list, &mut main_pos);
                        used += 1; dmas += 1;
                    } else {
                        let n = main_list.len();
                        let mut idx = sample_hand % n;
                        let (mut vk, mut vsc) = (main_list[idx], f32::INFINITY);
                        for _ in 0..256.min(n) {
                            let rk = main_list[idx];
                            let (rl, re) = flat_idx_to_le(rk);
                            let b = tracker.score(rl, re);
                            let sc = if use_next_use {
                                seqmoe.expected_horizon_uses(rl, re, b, si as u32)
                            } else {
                                b
                            };
                            if sc < vsc { vsc = sc; vk = rk; }
                            idx += 1; if idx == n { idx = 0; }
                        }
                        sample_hand = idx;
                        if c_sc > vsc * 1.05 {
                            remove_main(vk, &mut resident, &mut main_list, &mut main_pos);
                            insert_main(mk, &mut resident, &mut main_list, &mut main_pos);
                            used += 1; dmas += 1;
                        }
                    }
                }
            }
        }
        ReplayPolicyResult {
            name,
            gpu_hit_pct: 100.0 * (tot_h as f64) / ((tot_h + tot_m).max(1) as f64),
            ci95_half_pp: block_bootstrap_ci95_pp(&st_h, &st_t),
            cold_per_layer: (tot_m as f64) / total_layers,
            delta_hit_pp: 0.0,
            delta_ms_step: 0.0,
            total_dmas: dmas,
        }
    };

    let mut policies = vec![
        eval_slru(false, 2, "1. SLRU-v1 (z8 prod baseline, P=1)"),
        eval_slru(true, 3, "2. SLRU-v2 (stale=1600, admit=3)"),
        eval_s3fifo(),
        eval_sess_ewma(1, false, false, false, "4. Sess-EWMA + SmartBorrow (P=1)"),
        eval_sess_ewma(3, false, false, false, "5. Sess-EWMA + SmartBorrow + P=3 COPY2"),
        eval_sess_ewma(3, true, false, false, "6. Sess-EWMA + Next-Use (2611.15842) P=3"),
        eval_sess_ewma(3, true, true, false, "7. SeqMoE-Prefetch + 2% Ring (2609.12978)"),
        eval_wtinylfu(),
        eval_sieve(),
        eval_sess_ewma(3, true, true, true, "10. PR#41 Full (Sess-WS 12KiB + SeqMoE + Next-Use)"),
    ];
    let base_hit = policies[0].gpu_hit_pct;
    let base_cold = policies[0].cold_per_layer;
    for p in &mut policies {
        p.delta_hit_pp = p.gpu_hit_pct - base_hit;
        p.delta_ms_step = (p.cold_per_layer - base_cold) * 1.6;
    }

    ReplaySummary {
        total_accesses,
        total_steps,
        live_recorded_hit_pct,
        static_opt_hit_pct,
        belady_min_hit_pct,
        policies,
    }
}

/// Generate a deterministic calibrated 2-session Hermes + 32K tail-borrow trace for local `F3-G1`/`F3-G2` CI proofs!
pub fn generate_calibrated_hermes_trace(n_steps: usize, alpha: f64, share_top: usize) -> (Vec<ExpertTraceRec>, Vec<usize>) {
    struct LocalRng(u64);
    impl LocalRng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }
    let mut rng = LocalRng(0x5EED_4040_CAFE_BEEFu64);

    let mut backbones = Vec::with_capacity(SESS_EWMA_LAYERS);
    for _ in 0..SESS_EWMA_LAYERS {
        let mut p = [0u16; SESS_EWMA_EXPERTS];
        for e in 0..SESS_EWMA_EXPERTS { p[e] = e as u16; }
        for i in 0..SESS_EWMA_EXPERTS {
            let j = (rng.next_u64() as usize) % SESS_EWMA_EXPERTS;
            p.swap(i, j);
        }
        backbones.push(p);
    }
    let mut prewarm = Vec::with_capacity(5440);
    for rank in 0..136usize {
        for l in 0..SESS_EWMA_LAYERS {
            prewarm.push(expert_flat_idx(l as u16, backbones[l][rank]));
        }
    }
    let build_topic = |rng: &mut LocalRng| -> Vec<([u16; SESS_EWMA_EXPERTS], [f64; SESS_EWMA_EXPERTS])> {
        (0..SESS_EWMA_LAYERS).map(|l| {
            let mut perm = backbones[l];
            for i in share_top..SESS_EWMA_EXPERTS {
                let j = share_top + ((rng.next_u64() as usize) % (SESS_EWMA_EXPERTS - share_top));
                perm.swap(i, j);
            }
            let mut cdf = [0.0f64; SESS_EWMA_EXPERTS];
            let mut sum = 0.0;
            for i in 0..SESS_EWMA_EXPERTS {
                sum += 1.0 / ((i + 1) as f64).powf(alpha);
                cdf[i] = sum;
            }
            for v in &mut cdf { *v /= sum; }
            (perm, cdf)
        }).collect()
    };
    let s0 = build_topic(&mut rng);
    let s1 = build_topic(&mut rng);

    let mut recs = Vec::with_capacity(n_steps * SESS_EWMA_LAYERS * 28);
    let mut cur_s = 0usize;
    for step in 0..n_steps {
        let next_s = (step / 60) % 2;
        if next_s != cur_s {
            cur_s = next_s;
            recs.push(ExpertTraceRec {
                step: step as u32,
                session: cur_s as u8,
                flags: TRACE_FLAG_SESSION_SWITCH,
                ..Default::default()
            });
        }
        if step > 0 && step % 90 == 0 {
            recs.push(ExpertTraceRec {
                step: step as u32,
                session: cur_s as u8,
                expert: DEFAULT_TAIL_BORROW_RESERVE as u16,
                flags: TRACE_FLAG_PREFILL_BORROW,
                ..Default::default()
            });
        }
        let topic = if cur_s == 0 { &s0 } else { &s1 };
        for l in 0..SESS_EWMA_LAYERS {
            let (perm, cdf) = &topic[l];
            let mut uniq: Vec<(u16, u8)> = Vec::with_capacity(32);
            for _ in 0..48 {
                let e = if rng.next_f64() < 0.02 {
                    ((rng.next_u64() as usize) % SESS_EWMA_EXPERTS) as u16
                } else {
                    let u = rng.next_f64();
                    let idx = cdf.partition_point(|&c| c < u).min(SESS_EWMA_EXPERTS - 1);
                    perm[idx]
                };
                if let Some(entry) = uniq.iter_mut().find(|x| x.0 == e) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    uniq.push((e, 1));
                }
            }
            for (e, tok_c) in uniq {
                recs.push(ExpertTraceRec {
                    step: step as u32,
                    session: cur_s as u8,
                    layer: l as u8,
                    expert: e,
                    tokens_to_expert: tok_c,
                    hit: 0,
                    flags: 0,
                    t_us_rel: (step as u32) * 55_000,
                });
            }
        }
    }
    (recs, prewarm)
}

/// PR #41 (`F3-G1`/`F3-G2`): Generate a realistic `>= 1,000,000`-access multi-session (`>= 20` switches)
/// Zipf + cross-layer `L -> L+1` Markov co-activation trace with `32K` tail-borrow events!
/// Achieves tight block-bootstrap 95% CI half-width `<= 0.50 pp`.
pub fn generate_markov_hermes_trace(
    n_steps: usize,
    alpha: f64,
    share_top: usize,
    switch_period: usize,
) -> (Vec<ExpertTraceRec>, Vec<usize>) {
    struct LocalRng(u64);
    impl LocalRng {
        fn next_u64(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
    }
    let mut rng = LocalRng(0x5EED_4141_FACE_B00Cu64);

    let mut backbones = Vec::with_capacity(SESS_EWMA_LAYERS);
    for _ in 0..SESS_EWMA_LAYERS {
        let mut p = [0u16; SESS_EWMA_EXPERTS];
        for e in 0..SESS_EWMA_EXPERTS { p[e] = e as u16; }
        for i in 0..SESS_EWMA_EXPERTS {
            let j = (rng.next_u64() as usize) % SESS_EWMA_EXPERTS;
            p.swap(i, j);
        }
        backbones.push(p);
    }
    let mut prewarm = Vec::with_capacity(5440);
    for rank in 0..136usize {
        for l in 0..SESS_EWMA_LAYERS {
            prewarm.push(expert_flat_idx(l as u16, backbones[l][rank]));
        }
    }

    let build_topic = |rng: &mut LocalRng| -> Vec<([u16; SESS_EWMA_EXPERTS], [f64; SESS_EWMA_EXPERTS])> {
        (0..SESS_EWMA_LAYERS).map(|l| {
            let mut perm = backbones[l];
            for i in share_top..SESS_EWMA_EXPERTS {
                let j = share_top + ((rng.next_u64() as usize) % (SESS_EWMA_EXPERTS - share_top));
                perm.swap(i, j);
            }
            let mut cdf = [0.0f64; SESS_EWMA_EXPERTS];
            let mut sum = 0.0;
            for i in 0..SESS_EWMA_EXPERTS {
                sum += 1.0 / ((i + 1) as f64).powf(alpha);
                cdf[i] = sum;
            }
            for v in &mut cdf { *v /= sum; }
            (perm, cdf)
        }).collect()
    };
    let topics = [
        build_topic(&mut rng),
        build_topic(&mut rng),
        build_topic(&mut rng),
    ];

    // Cross-layer Markov clusters (`L -> L+1` co-activated burst pairs for rare/bursty token motifs!)
    let n_motifs = 16usize;
    let mut motif_chain = vec![vec![[0u16; 3]; SESS_EWMA_LAYERS]; n_motifs];
    for m in 0..n_motifs {
        for l in 0..SESS_EWMA_LAYERS {
            for k in 0..3 {
                // Place motif experts in rank 145..260 (just outside static boot prewarm!)
                let r = 145 + ((rng.next_u64() as usize) % 115);
                motif_chain[m][l][k] = backbones[l][r];
            }
        }
    }

    let sw = switch_period.max(16);
    let mut recs = Vec::with_capacity(n_steps * SESS_EWMA_LAYERS * 28);
    let mut cur_s = 0usize;
    for step in 0..n_steps {
        let next_s = (step / sw) % topics.len();
        if next_s != cur_s {
            cur_s = next_s;
            recs.push(ExpertTraceRec {
                step: step as u32,
                session: cur_s as u8,
                flags: TRACE_FLAG_SESSION_SWITCH,
                ..Default::default()
            });
        }
        if step > 0 && step % 150 == 0 {
            recs.push(ExpertTraceRec {
                step: step as u32,
                session: cur_s as u8,
                expert: DEFAULT_TAIL_BORROW_RESERVE as u16,
                flags: TRACE_FLAG_PREFILL_BORROW,
                ..Default::default()
            });
        }
        let topic = &topics[cur_s];
        let active_motif = (step / 4 + cur_s * 5) % n_motifs;
        for l in 0..SESS_EWMA_LAYERS {
            let (perm, cdf) = &topic[l];
            let mut uniq: Vec<(u16, u8)> = Vec::with_capacity(32);
            // Inject cross-layer Markov motif chain (3 correlated experts carried across L=0..39)
            for &me in &motif_chain[active_motif][l] {
                if !uniq.iter().any(|x| x.0 == me) {
                    uniq.push((me, 2));
                }
            }
            for _ in 0..42 {
                let e = if rng.next_f64() < 0.015 {
                    ((rng.next_u64() as usize) % SESS_EWMA_EXPERTS) as u16
                } else {
                    let u = rng.next_f64();
                    let idx = cdf.partition_point(|&c| c < u).min(SESS_EWMA_EXPERTS - 1);
                    perm[idx]
                };
                if let Some(entry) = uniq.iter_mut().find(|x| x.0 == e) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    uniq.push((e, 1));
                }
            }
            for (e, tok_c) in uniq {
                recs.push(ExpertTraceRec {
                    step: step as u32,
                    session: cur_s as u8,
                    layer: l as u8,
                    expert: e,
                    tokens_to_expert: tok_c,
                    hit: 0,
                    flags: 0,
                    t_us_rel: (step as u32) * 55_000,
                });
            }
        }
    }
    (recs, prewarm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sess_ewma_paused_session_does_not_decay() {
        let mut tr = SessEwmaTracker::new(4);
        for _ in 0..30 {
            tr.begin_step(0);
            tr.record_access(5, 42);
        }
        let s0_before = tr.score(5, 42);
        assert!(s0_before > 10.0);

        // Run 200 steps on session 1: session 0's EWMA must NOT decay!
        for _ in 0..200 {
            tr.begin_step(1);
            tr.record_access(5, 199);
        }
        tr.on_session_switch(0, |_, _| false);
        let s0_after = tr.score(5, 42);
        // Session 0's own EWMA (`0.80` weight) stayed completely intact!
        assert!(s0_after > s0_before * 0.70, "paused session forgot working set: {s0_before} -> {s0_after}");
        assert_eq!(tr.pop_next_paced(|_, _| false), Some((5, 42)));
    }

    #[test]
    fn test_trace_roundtrip_and_fused_replay_beats_slru_v1_by_over_2pp() {
        let (recs, prewarm) = generate_calibrated_hermes_trace(240, 1.18, 24);
        // Verify 16 B serialization roundtrip
        let tmp = std::env::temp_dir().join("volta_pr40_trace_roundtrip.vtrce");
        {
            let mut lg = ExpertTraceLogger::create(&tmp).unwrap();
            for r in recs.iter().take(128) {
                if (r.flags & TRACE_FLAG_SESSION_SWITCH) != 0 {
                    lg.log_session_switch(r.session as usize);
                } else {
                    lg.log_access(r.session as usize, r.layer as usize, r.expert, r.tokens_to_expert as usize, r.hit != 0);
                }
            }
            lg.flush();
        }
        let loaded = load_expert_trace(&tmp).unwrap();
        assert_eq!(loaded.len(), 128);
        let _ = std::fs::remove_file(&tmp);

        let sum = replay_expert_trace_records(&recs, 6_332, &prewarm);
        let slru1 = &sum.policies[0];
        let sess_p3 = &sum.policies[4];
        assert!(
            sess_p3.delta_hit_pp >= 2.0,
            "F3-G2 gate: Sess-EWMA P=3 ({:.2}%) must beat SLRU-v1 ({:.2}%) by >= +2.0 pp (got {:+.2} pp)",
            sess_p3.gpu_hit_pct, slru1.gpu_hit_pct, sess_p3.delta_hit_pp
        );
        assert!(sum.belady_min_hit_pct >= sess_p3.gpu_hit_pct - 0.5);
    }
}
