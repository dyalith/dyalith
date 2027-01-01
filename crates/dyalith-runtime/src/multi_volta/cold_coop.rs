// ============================================================================
// PR #30 Pillar 4: 256 KiB Chunked Promo DMA Planner (`VOLTA_PROMO_CHUNK_KIB`)
// ============================================================================

/// Default paced SLRU promotion chunk size (`256 KiB`, matching PLI Labs `tried.md` finding that
/// whole-expert 4.33 MiB bursts contend with AVX-512 CPU cold MoE for DDR4 bandwidth!).
pub const DEFAULT_PROMO_CHUNK_KIB: usize = 256;

/// Partition an ordered list of `(dst_vram_va, src_stg_va, len_bytes)` DMA segments into sequential
/// batches each totaling `<= max_chunk_bytes` (`0` = legacy 1-shot single batch), covering every byte
/// of every segment exactly once in order with zero gaps and zero overlaps.
pub fn plan_paced_dma_chunks(
    segments: &[(u64, u64, usize)],
    max_chunk_bytes: usize,
) -> Vec<Vec<(u64, u64, usize)>> {
    let non_empty: Vec<(u64, u64, usize)> = segments.iter().copied().filter(|&(_, _, l)| l > 0).collect();
    if non_empty.is_empty() {
        return Vec::new();
    }
    if max_chunk_bytes == 0 {
        return vec![non_empty];
    }
    let mut batches: Vec<Vec<(u64, u64, usize)>> = Vec::new();
    let mut cur: Vec<(u64, u64, usize)> = Vec::new();
    let mut cur_bytes = 0usize;
    for (mut dst, mut src, mut rem) in non_empty {
        while rem > 0 {
            let space = max_chunk_bytes - cur_bytes;
            let take = rem.min(space);
            cur.push((dst, src, take));
            dst += take as u64;
            src += take as u64;
            rem -= take;
            cur_bytes += take;
            if cur_bytes == max_chunk_bytes {
                batches.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
        }
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

// ============================================================================
// PR #30 Pillar 5: Exact Associative Cooperative CPU+GPU Cold-Expert Split
// (Adapted from Apache-2.0 `v41ram/share.h` for Bit-Exact `EXMOE-IDP4A` / `BinnedAcc16`)
// ============================================================================

/// Inner-column blocks per `TP=4` expert (`18 * 32 = 576` columns).
pub const COLD_COOP_PARTS: usize = 18;
pub const COLD_COOP_BLOCK_COLS: usize = 32;
pub const COLD_COOP_SIZES: usize = 6;
pub const COLD_COOP_KINDS: usize = 2 * COLD_COOP_SIZES; // 12 (1..=6+ experts × {single-row, multi-row})

/// Exact `v41ram/share.h` turn-kind classifier (`0..12`):
/// - `experts`: number of missing cold experts in the layer (`>= 1`).
/// - `routes`: total token-expert routes hitting those cold experts (`routes > experts` iff any expert has `>= 2` rows).
#[inline]
pub const fn cold_coop_kind_of(experts: usize, routes: usize) -> usize {
    let e = if experts == 0 { 1 } else { experts };
    let size_idx = if e < 5 {
        e - 1
    } else if e < 7 {
        4
    } else {
        5
    };
    size_idx + if routes > e { COLD_COOP_SIZES } else { 0 }
}

/// Total `32`-column blocks assigned to GPU across all `experts` given learned `quarters` (`0..=4*18`).
/// Matches `share.h`: rounds up only from 3 quarters (`(quarters * experts + 1) / 4`).
#[inline]
pub const fn cold_coop_blocks_of_all(quarters: u8, experts: usize) -> usize {
    ((quarters as usize) * experts + 1) / 4
}

/// Number of `32`-column blocks (`0..=18`) assigned to GPU for the expert after `before` higher-priority experts
/// (most-rows-first order so GPU takes the best PCIe amortization first!).
#[inline]
pub const fn cold_coop_blocks_of(all_blocks: usize, before: usize) -> usize {
    let consumed = before * COLD_COOP_PARTS;
    if all_blocks <= consumed {
        0
    } else {
        let left = all_blocks - consumed;
        if left > COLD_COOP_PARTS { COLD_COOP_PARTS } else { left }
    }
}

/// Analytical hardware bandwidth & makespan breakeven model for `z8` (`4× Volta` PCIe Gen3 x16 +
/// dual-socket Xeon Platinum 8160 DDR4 AVX-512 VNNI).
#[derive(Debug, Clone, Copy)]
pub struct ColdCoopZ8CostModel {
    /// Measured per-GPU PCIe Gen3 x16 H2D streaming bandwidth (GB/s), `12.3` on `z8`.
    pub pcie_h2d_gb_s_per_gpu: f64,
    /// Measured per-socket Xeon DDR4 memory bandwidth (GB/s), `50.0` (`100.0` dual-socket aggregate) on `z8`.
    pub ddr4_gb_s_per_socket: f64,
    /// Bytes per `32`-column block per GPU in `TP=4` 2-bit `W_hmma` (`4,538,368 / 18 ≈ 252,132` B).
    pub block_bytes_per_gpu: f64,
    /// Additional CPU compute time per extra row (`M > 1`) per block on AVX-512 (µs).
    pub cpu_extra_row_us_per_blk: f64,
    /// Assumed resident GPU MoE duration already running in parallel with cold experts (µs).
    pub gpu_resident_base_us: f64,
}

impl Default for ColdCoopZ8CostModel {
    fn default() -> Self {
        Self::z8_volta_xeon()
    }
}

impl ColdCoopZ8CostModel {
    pub const fn z8_volta_xeon() -> Self {
        Self {
            pcie_h2d_gb_s_per_gpu: 12.3,
            ddr4_gb_s_per_socket: 50.0,
            block_bytes_per_gpu: 4_538_368.0 / (COLD_COOP_PARTS as f64),
            cpu_extra_row_us_per_blk: 4.5,
            gpu_resident_base_us: 120.0,
        }
    }

    /// Time (µs) for one GPU to stream + compute 1 block (`32` inner cols) over PCIe Gen3 x16
    /// (compute `EXMOE-IDP4A` is `~5 µs`, overlapped with PCIe H2D!).
    pub fn gpu_us_per_block(&self) -> f64 {
        (self.block_bytes_per_gpu / (self.pcie_h2d_gb_s_per_gpu * 1e9)) * 1e6
    }

    /// Time (µs) for one Xeon socket (handling 2 TP ranks via intra-socket dedup!) to read + compute
    /// 1 block (`2 × block_bytes_per_gpu` per socket) for `rows` tokens.
    pub fn cpu_us_per_block(&self, rows: usize) -> f64 {
        let r = rows.max(1);
        let mem_us = ((2.0 * self.block_bytes_per_gpu) / (self.ddr4_gb_s_per_socket * 1e9)) * 1e6;
        mem_us + ((r - 1) as f64) * self.cpu_extra_row_us_per_blk
    }

    /// Optimal number of GPU blocks `b* ∈ 0..=experts*18` minimizing makespan
    /// `max(gpu_resident_base_us + b * t_gpu, (total_blks - b) * t_cpu)` and returning
    /// `(opt_gpu_blocks, cpu_only_us, coop_us)`.
    pub fn optimal_split(&self, experts: usize, avg_rows: usize) -> (usize, f64, f64) {
        let total_blks = experts * COLD_COOP_PARTS;
        if total_blks == 0 {
            return (0, self.gpu_resident_base_us, self.gpu_resident_base_us);
        }
        let t_gpu = self.gpu_us_per_block();
        let t_cpu = self.cpu_us_per_block(avg_rows);
        let cpu_only = (total_blks as f64) * t_cpu;
        let cpu_only_makespan = cpu_only.max(self.gpu_resident_base_us);
        if cpu_only <= self.gpu_resident_base_us {
            return (0, cpu_only_makespan, cpu_only_makespan);
        }
        let b_float = (cpu_only - self.gpu_resident_base_us) / (t_gpu + t_cpu);
        let cand0 = (b_float.floor() as usize).min(total_blks);
        let cand1 = (cand0 + 1).min(total_blks);
        let mk = |b: usize| -> f64 {
            let g = self.gpu_resident_base_us + (b as f64) * t_gpu;
            let c = ((total_blks - b) as f64) * t_cpu;
            g.max(c)
        };
        let (best_b, best_mk) = if mk(cand1) < mk(cand0) {
            (cand1, mk(cand1))
        } else {
            (cand0, mk(cand0))
        };
        if best_mk < cpu_only_makespan {
            (best_b, cpu_only_makespan, best_mk)
        } else {
            (0, cpu_only_makespan, cpu_only_makespan)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdCoopPlan {
    pub kind: usize,
    pub total_gpu_blocks: usize,
    /// Ordered most-rows-first: `(eid, div_k)` where GPU computes `[0..div_k)` and CPU computes `[div_k..inter_loc)`!
    pub splits: Vec<(u16, usize)>,
}

/// 12-kind learned cooperative split table (`quarters[kind] ∈ 0..=72`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColdCoopTable {
    pub quarters: [u8; COLD_COOP_KINDS],
}

impl Default for ColdCoopTable {
    fn default() -> Self {
        Self::for_z8_volta_xeon()
    }
}

impl ColdCoopTable {
    pub const fn zero() -> Self {
        Self {
            quarters: [0u8; COLD_COOP_KINDS],
        }
    }

    /// Analytical seed table derived from [`ColdCoopZ8CostModel::z8_volta_xeon`]!
    pub fn for_z8_volta_xeon() -> Self {
        let model = ColdCoopZ8CostModel::z8_volta_xeon();
        let mut quarters = [0u8; COLD_COOP_KINDS];
        let rep_experts = [1usize, 2, 3, 4, 5, 8];
        for (si, &e) in rep_experts.iter().enumerate() {
            // Single-row kinds `0..6` (`avg_rows = 1`)
            let (b1, _, _) = model.optimal_split(e, 1);
            quarters[si] = ((b1 * 4) / e).min(4 * COLD_COOP_PARTS) as u8;
            // Multi-row kinds `6..12` (`avg_rows = 3`)
            let (bm, _, _) = model.optimal_split(e, 3);
            quarters[COLD_COOP_SIZES + si] = ((bm * 4) / e).min(4 * COLD_COOP_PARTS) as u8;
        }
        Self { quarters }
    }

    /// Compute the deterministic per-expert `(eid, div_k)` cooperative split for `cold_counts: &[(eid, rows)]`
    /// (`inter_loc = 576` in `TP=4`), sorting most-rows-first with stable tie-breaking by route order.
    pub fn plan_layer(&self, cold_counts: &[(u16, usize)], inter_loc: usize) -> ColdCoopPlan {
        let experts = cold_counts.len();
        if experts == 0 || inter_loc < COLD_COOP_BLOCK_COLS {
            return ColdCoopPlan {
                kind: 0,
                total_gpu_blocks: 0,
                splits: Vec::new(),
            };
        }
        let routes: usize = cold_counts.iter().map(|&(_, r)| r.max(1)).sum();
        let kind = cold_coop_kind_of(experts, routes);
        let q = self.quarters[kind];
        let all_blks = cold_coop_blocks_of_all(q, experts);
        // Sort most-rows-first (stable -> preserves route order among equal row counts!)
        let mut ordered: Vec<(u16, usize)> = cold_counts.to_vec();
        ordered.sort_by(|a, b| b.1.cmp(&a.1));
        let mut total_assigned = 0usize;
        let mut splits = Vec::with_capacity(experts);
        for (before, (eid, _)) in ordered.into_iter().enumerate() {
            let blks = cold_coop_blocks_of(all_blks, before);
            let div_k = (blks * COLD_COOP_BLOCK_COLS).min(inter_loc);
            total_assigned += div_k / COLD_COOP_BLOCK_COLS;
            splits.push((eid, div_k));
        }
        ColdCoopPlan {
            kind,
            total_gpu_blocks: total_assigned,
            splits,
        }
    }
}

/// PR #34 Pillar 4 (`OBS-19`): Gate mode for cooperative CPU+GPU cold-expert splitting (`VOLTA_COLD_COOP_GPU=0|1|auto`).
/// Default is `Off` so single-request `1..6` cold-expert steps NEVER pay unnecessary PCIe staging DMA latency.
/// `Auto` fires ONLY when heavy continuous batching (`batch_m >= min_batch_m`) encounters high cold pressure
/// (`n_cold_experts >= min_cold_experts`) where Xeon AVX-512 genuinely becomes the bottleneck!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdCoopMode {
    Off,
    Always,
    Auto {
        min_cold_experts: usize,
        min_batch_m: usize,
    },
}

pub const COLD_COOP_AUTO_DEFAULT_MIN_COLD: usize = 16;
pub const COLD_COOP_AUTO_DEFAULT_MIN_M: usize = 6;

impl ColdCoopMode {
    pub fn parse_spec(
        raw: Option<&str>,
        min_cold_override: Option<usize>,
        min_m_override: Option<usize>,
    ) -> Self {
        let min_cold = min_cold_override.unwrap_or(COLD_COOP_AUTO_DEFAULT_MIN_COLD).max(1);
        let min_m = min_m_override.unwrap_or(COLD_COOP_AUTO_DEFAULT_MIN_M).max(1);
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("1") | Some("on") | Some("true") | Some("always") => Self::Always,
            Some("auto") => Self::Auto {
                min_cold_experts: min_cold,
                min_batch_m: min_m,
            },
            _ => Self::Off,
        }
    }

    pub fn from_env() -> Self {
        let raw = std::env::var("VOLTA_COLD_COOP_GPU").ok();
        let min_cold = std::env::var("VOLTA_COLD_COOP_MIN_COLD")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let min_m = std::env::var("VOLTA_COLD_COOP_MIN_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        Self::parse_spec(raw.as_deref(), min_cold, min_m)
    }

    #[inline]
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub fn is_active_for(self, n_cold_experts: usize, batch_m: usize) -> bool {
        match self {
            Self::Off => false,
            Self::Always => n_cold_experts > 0,
            Self::Auto {
                min_cold_experts,
                min_batch_m,
            } => n_cold_experts >= min_cold_experts && batch_m >= min_batch_m,
        }
    }
}

/// Online wait-time feedback controller adapting [`ColdCoopTable`] from measured `(gpu_us, cpu_us)` per layer.
#[derive(Debug, Clone)]
pub struct ColdCoopController {
    pub enabled: bool,
    pub mode: ColdCoopMode,
    pub table: ColdCoopTable,
    pub hysteresis_us: f64,
    pub updates_up: u64,
    pub updates_down: u64,
    pub layers_planned: u64,
    pub layers_gated_off: u64,
    pub gpu_blocks_assigned: u64,
}

impl ColdCoopController {
    pub fn new(enabled: bool) -> Self {
        Self::new_with_mode(if enabled { ColdCoopMode::Always } else { ColdCoopMode::Off })
    }

    pub fn new_with_mode(mode: ColdCoopMode) -> Self {
        Self {
            enabled: mode.is_enabled(),
            mode,
            table: ColdCoopTable::for_z8_volta_xeon(),
            hysteresis_us: 12.0,
            updates_up: 0,
            updates_down: 0,
            layers_planned: 0,
            layers_gated_off: 0,
            gpu_blocks_assigned: 0,
        }
    }

    #[inline]
    pub fn is_active_for(&self, n_cold_experts: usize, batch_m: usize) -> bool {
        self.enabled && self.mode.is_active_for(n_cold_experts, batch_m)
    }

    pub fn plan_layer(&mut self, cold_counts: &[(u16, usize)], inter_loc: usize) -> ColdCoopPlan {
        self.plan_layer_for_batch(cold_counts, inter_loc, usize::MAX)
    }

    pub fn plan_layer_for_batch(
        &mut self,
        cold_counts: &[(u16, usize)],
        inter_loc: usize,
        batch_m: usize,
    ) -> ColdCoopPlan {
        if !self.is_active_for(cold_counts.len(), batch_m) {
            if self.enabled && !cold_counts.is_empty() {
                self.layers_gated_off += 1;
            }
            let splits = cold_counts.iter().map(|&(e, _)| (e, 0usize)).collect();
            return ColdCoopPlan {
                kind: 0,
                total_gpu_blocks: 0,
                splits,
            };
        }
        let plan = self.table.plan_layer(cold_counts, inter_loc);
        self.layers_planned += 1;
        self.gpu_blocks_assigned += plan.total_gpu_blocks as u64;
        plan
    }

    /// Update `table.quarters[kind]` based on who waited for whom (`cpu_us` vs `gpu_us`).
    pub fn observe_wait(&mut self, kind: usize, gpu_us: f64, cpu_us: f64) {
        if !self.enabled || kind >= COLD_COOP_KINDS {
            return;
        }
        let max_q = (4 * COLD_COOP_PARTS) as u8;
        if cpu_us > gpu_us + self.hysteresis_us && self.table.quarters[kind] < max_q {
            self.table.quarters[kind] += 1;
            self.updates_up += 1;
        } else if gpu_us > cpu_us + self.hysteresis_us && self.table.quarters[kind] > 0 {
            self.table.quarters[kind] -= 1;
            self.updates_down += 1;
        }
    }
}
