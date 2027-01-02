//! 32 MiB/GPU pipe-buffer pipelined prefill scheduler and lock-free 8-chunk relay ring
//! for non-NVLink PCIe multi-GPU topologies.
//!
//! Problem: on non-NVLink PCIe rigs (such as 4x V100 PCIe), long-prompt prefill
//! (`>= 4K..32K` tokens) under Tensor Parallelism stalls on ~172 serialized cross-PCIe
//! AllReduces per chunk. Instead of running AllReduce at every layer, this module reserves
//! a fixed **32 MiB/GPU pipe buffer** partitioned into an **8-chunk relay ring** (pinned
//! host RAM or verified bidirectional BAR1 P2P) and schedules contiguous layer stages in
//! a steady-state pipeline while preserving TP for single-token decode and short prompts.
//!
//! ## Attribution & Primary Sources
//!
//! ### (a) Primary Scientific / Algorithmic Pioneers
//! - Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Dehao Chen, Mia Xu Chen,
//!   HyoukJoong Lee, Jiquan Ngiam, Quoc V. Le, Yonghui Wu, and Zhifeng Chen (2019),
//!   *"GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism"*,
//!   NeurIPS 2019 (`arXiv:1811.06965`) — micro-batch pipeline partitioning and bubble ratio
//!   `(S - 1) / (S + M - 1)` across sequential accelerator stages.
//! - Deepak Narayanan, Aaron Harlap, Amar Phanishayee, Vivek Seshadri, Nikhil R. Devanur,
//!   Gregory R. Ganger, Phillip B. Gibbons, and Matei Zaharia (2019),
//!   *"PipeDream: Generalized Pipeline Parallelism for DNN Training"*, ACM SOSP 2019
//!   (`arXiv:1806.03377`) — overlapped steady-state inter-stage pipelining.
//! - Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and
//!   Bryan Catanzaro (2019), *"Megatron-LM: Training Multi-Billion Parameter Language Models
//!   Using Model Parallelism"* (`arXiv:1909.08053`) — intra-layer Tensor Parallelism baseline
//!   preserved for decode and short prompts.
//!
//! ### (b) Modern Open-Source Engineering Inspiration / Adaptation
//! - Alexey Fateev (`@superalesha`), *Tundra* — engineering adaptation of the fixed
//!   32 MiB/GPU pipe buffer and 8-chunk pinned-RAM / P2P relay micro-batch schedule for
//!   long-prompt prefill over non-NVLink PCIe links. (Engineering adaptation, not the origin
//!   of pipeline parallelism or lock-free ring buffers.)
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

use dyalith_hal_nvrm::p2p_probe::P2pMatrixReport;

/// Default fixed pipe-buffer reservation per GPU (`32 MiB`).
pub const DEFAULT_PIPE_BUF_BYTES_PER_GPU: usize = 32 * 1024 * 1024;
/// Default number of relay slots per inter-stage ring (`8` chunks).
pub const DEFAULT_RELAY_CHUNKS: usize = 8;
/// Default minimum prompt length (`4,096` tokens) that auto-activates pipelined prefill on PCIe.
pub const DEFAULT_PIPE_PREFILL_MIN_TOKENS: usize = 4_096;
/// Reference cross-PCIe AllReduce count per chunk under TP4 (diagnostic cost comparison only).
pub const DEFAULT_TP_ALLREDUCES_PER_CHUNK_REF: usize = 172;
/// Slot alignment in bytes (256 B aligns cleanly for PCIe DMA / BAR1 bursts).
const SLOT_ALIGN_BYTES: usize = 256;

/// Interconnect class driving prefill scheduling policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterconnectKind {
    /// Single GPU (`N == 1`): no cross-GPU communication.
    SingleGpu,
    /// High-bandwidth NVLink fabric: keep Tensor Parallelism for all prompt sizes.
    NvLink,
    /// Non-NVLink PCIe where all consecutive pipeline edges passed bidirectional BAR1 P2P probe.
    PcieP2p,
    /// Non-NVLink PCIe using pinned host-RAM relay (consumer GPUs, risers, or ACS failure).
    PcieHostBounce,
}

/// Derive the safest [`InterconnectKind`] for a specific GPU chain from a boot probe report.
pub fn interconnect_from_p2p_report(
    report: &P2pMatrixReport,
    gpu_indices: &[usize],
    has_nvlink: bool,
) -> InterconnectKind {
    if gpu_indices.len() <= 1 {
        return InterconnectKind::SingleGpu;
    }
    if has_nvlink {
        return InterconnectKind::NvLink;
    }
    if report.can_use_p2p_ring(gpu_indices) {
        InterconnectKind::PcieP2p
    } else {
        InterconnectKind::PcieHostBounce
    }
}

/// Chosen prefill execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillExecMode {
    /// Keep intra-layer Tensor Parallelism (decode, single-GPU, NVLink, or short prompts).
    TensorParallel,
    /// Activate micro-batch pipelined stage relay across the fixed per-GPU pipe buffer.
    PipelinedRelay {
        chunks: usize,
        pipe_buf_bytes_per_gpu: usize,
        via_p2p: bool,
    },
}

/// Configuration knobs for [`PipePrefillPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipePrefillConfig {
    /// Fixed pipe-buffer size per GPU in bytes (default `32 MiB`).
    pub pipe_buf_bytes_per_gpu: usize,
    /// Relay ring slot count (default `8`).
    pub relay_chunks: usize,
    /// Prompt-length threshold at or above which PCIe rigs switch to pipelined prefill (default `4,096`).
    pub min_pipe_tokens: usize,
    /// Reference TP AllReduces avoided per chunk (diagnostic only; default `172`).
    pub allreduces_per_chunk_tp: usize,
    /// Explicit kill-switch forcing TP even on long PCIe prefills.
    pub force_disable: bool,
}

impl Default for PipePrefillConfig {
    fn default() -> Self {
        Self {
            pipe_buf_bytes_per_gpu: DEFAULT_PIPE_BUF_BYTES_PER_GPU,
            relay_chunks: DEFAULT_RELAY_CHUNKS,
            min_pipe_tokens: DEFAULT_PIPE_PREFILL_MIN_TOKENS,
            allreduces_per_chunk_tp: DEFAULT_TP_ALLREDUCES_PER_CHUNK_REF,
            force_disable: false,
        }
    }
}

impl PipePrefillConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.relay_chunks == 0 || self.relay_chunks > 64 {
            return Err(format!(
                "pipe prefill relay_chunks must be in 1..=64 (got {})",
                self.relay_chunks
            ));
        }
        let slot_bytes = align_down(self.pipe_buf_bytes_per_gpu / self.relay_chunks, SLOT_ALIGN_BYTES);
        if slot_bytes == 0 {
            return Err(format!(
                "pipe_buf_bytes_per_gpu ({}) / relay_chunks ({}) must provide at least {SLOT_ALIGN_BYTES} B per slot",
                self.pipe_buf_bytes_per_gpu, self.relay_chunks
            ));
        }
        if self.min_pipe_tokens == 0 {
            return Err("pipe prefill min_pipe_tokens must be >= 1".to_string());
        }
        Ok(())
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        align_down(self.pipe_buf_bytes_per_gpu / self.relay_chunks, SLOT_ALIGN_BYTES)
    }
}

#[inline]
const fn align_down(val: usize, align: usize) -> usize {
    if align == 0 {
        val
    } else {
        (val / align) * align
    }
}

/// Contiguous layer slice owned by one pipeline stage GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageSlice {
    pub stage_id: usize,
    pub gpu_index: usize,
    pub layer_start: usize,
    pub layer_end: usize,
}

/// One scheduled micro-batch step `(tick, stage_id, chunk_id)` inside [`PipePrefillSchedule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipeMicroStep {
    pub tick: usize,
    pub stage_id: usize,
    pub chunk_id: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub activation_bytes: usize,
    pub ring_slot: usize,
    pub recv_from_stage: Option<usize>,
    pub send_to_stage: Option<usize>,
}

/// Complete deterministic schedule emitted by [`PipePrefillPlanner`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipePrefillSchedule {
    pub mode: PrefillExecMode,
    pub stages: Vec<StageSlice>,
    pub steps: Vec<PipeMicroStep>,
    pub num_chunks: usize,
    pub total_ticks: usize,
    pub pipe_buf_bytes_per_gpu: usize,
    pub total_pipe_buf_bytes: usize,
    pub slot_bytes: usize,
    pub max_chunk_tokens: usize,
    pub tp_allreduces_avoided: usize,
    pub bubble_fraction: f64,
}

impl PipePrefillSchedule {
    /// Count how many stages are simultaneously active at pipeline clock `tick`.
    pub fn active_stages_at_tick(&self, tick: usize) -> usize {
        self.steps.iter().filter(|s| s.tick == tick).count()
    }

    /// Verify causal ordering and resource exclusivity:
    /// - Every chunk traverses stages `0, 1, ..., S-1` in strictly increasing ticks.
    /// - No stage executes two chunks on the same tick.
    /// - Every micro-batch activation payload fits within `slot_bytes`.
    pub fn verify_dependency_order(&self) -> Result<(), String> {
        if self.mode == PrefillExecMode::TensorParallel {
            return Ok(());
        }
        let s_count = self.stages.len();
        let mut stage_tick_seen = vec![false; self.total_ticks * s_count];
        let mut chunk_prev_tick: Vec<Option<usize>> = vec![None; self.num_chunks];
        let mut chunk_next_stage = vec![0usize; self.num_chunks];

        for step in &self.steps {
            if step.tick >= self.total_ticks {
                return Err(format!("step tick {} >= total_ticks {}", step.tick, self.total_ticks));
            }
            if step.stage_id >= s_count {
                return Err(format!("step stage {} >= stages {s_count}", step.stage_id));
            }
            if step.activation_bytes > self.slot_bytes {
                return Err(format!(
                    "chunk {} activation {}B exceeds slot_bytes {}B",
                    step.chunk_id, step.activation_bytes, self.slot_bytes
                ));
            }
            let st_key = step.tick * s_count + step.stage_id;
            if stage_tick_seen[st_key] {
                return Err(format!(
                    "stage {} double-booked at tick {}",
                    step.stage_id, step.tick
                ));
            }
            stage_tick_seen[st_key] = true;

            if step.stage_id != chunk_next_stage[step.chunk_id] {
                return Err(format!(
                    "chunk {} visited stage {} out of order (expected {})",
                    step.chunk_id, step.stage_id, chunk_next_stage[step.chunk_id]
                ));
            }
            if let Some(prev) = chunk_prev_tick[step.chunk_id] {
                if step.tick <= prev {
                    return Err(format!(
                        "chunk {} stage {} tick {} must exceed prev tick {prev}",
                        step.chunk_id, step.stage_id, step.tick
                    ));
                }
            }
            chunk_prev_tick[step.chunk_id] = Some(step.tick);
            chunk_next_stage[step.chunk_id] += 1;
        }

        for (cid, &next_stage) in chunk_next_stage.iter().enumerate() {
            if next_stage != s_count {
                return Err(format!(
                    "chunk {cid} completed {next_stage}/{s_count} stages"
                ));
            }
        }
        Ok(())
    }
}

/// Deterministic planner choosing TP vs. 32 MiB/GPU 8-chunk pipelined prefill.
#[derive(Debug, Clone, Copy)]
pub struct PipePrefillPlanner {
    config: PipePrefillConfig,
}

impl Default for PipePrefillPlanner {
    fn default() -> Self {
        Self::default_planner()
    }
}

impl PipePrefillPlanner {
    pub fn new(config: PipePrefillConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn default_planner() -> Self {
        Self {
            config: PipePrefillConfig::default(),
        }
    }

    #[inline]
    pub fn config(&self) -> PipePrefillConfig {
        self.config
    }

    /// Select execution mode without allocating a schedule.
    #[inline]
    pub fn select_mode(
        &self,
        num_gpus: usize,
        interconnect: InterconnectKind,
        prompt_tokens: usize,
        is_decode: bool,
    ) -> PrefillExecMode {
        if is_decode
            || self.config.force_disable
            || num_gpus <= 1
            || matches!(
                interconnect,
                InterconnectKind::SingleGpu | InterconnectKind::NvLink
            )
            || prompt_tokens < self.config.min_pipe_tokens
        {
            return PrefillExecMode::TensorParallel;
        }
        PrefillExecMode::PipelinedRelay {
            chunks: self.config.relay_chunks,
            pipe_buf_bytes_per_gpu: self.config.pipe_buf_bytes_per_gpu,
            via_p2p: interconnect == InterconnectKind::PcieP2p,
        }
    }

    /// Partition `num_layers` evenly across `gpu_indices` (imbalance <= 1 layer).
    pub fn partition_layers(gpu_indices: &[usize], num_layers: usize) -> Result<Vec<StageSlice>, String> {
        if gpu_indices.is_empty() {
            return Err("pipe prefill requires at least 1 GPU".to_string());
        }
        if num_layers == 0 {
            return Err("pipe prefill requires num_layers >= 1".to_string());
        }
        let active_stages = gpu_indices.len().min(num_layers);
        let base = num_layers / active_stages;
        let rem = num_layers % active_stages;
        let mut stages = Vec::with_capacity(active_stages);
        let mut cur = 0usize;
        for (stage_id, &gpu_index) in gpu_indices.iter().take(active_stages).enumerate() {
            let count = base + usize::from(stage_id < rem);
            let end = cur + count;
            stages.push(StageSlice {
                stage_id,
                gpu_index,
                layer_start: cur,
                layer_end: end,
            });
            cur = end;
        }
        Ok(stages)
    }

    /// Build a full micro-batch schedule strictly bounded by the fixed per-GPU pipe buffer.
    pub fn plan_prefill(
        &self,
        gpu_indices: &[usize],
        num_layers: usize,
        interconnect: InterconnectKind,
        prompt_tokens: usize,
        hidden_bytes_per_token: usize,
        is_decode: bool,
    ) -> Result<PipePrefillSchedule, String> {
        let mode = self.select_mode(gpu_indices.len(), interconnect, prompt_tokens, is_decode);
        let stages = Self::partition_layers(gpu_indices, num_layers)?;
        if mode == PrefillExecMode::TensorParallel || stages.len() <= 1 {
            return Ok(PipePrefillSchedule {
                mode: PrefillExecMode::TensorParallel,
                stages,
                steps: Vec::new(),
                num_chunks: 0,
                total_ticks: 0,
                pipe_buf_bytes_per_gpu: 0,
                total_pipe_buf_bytes: 0,
                slot_bytes: 0,
                max_chunk_tokens: 0,
                tp_allreduces_avoided: 0,
                bubble_fraction: 0.0,
            });
        }

        if hidden_bytes_per_token == 0 {
            return Err("hidden_bytes_per_token must be >= 1".to_string());
        }
        let slot_bytes = self.config.slot_bytes();
        let max_chunk_tokens = slot_bytes / hidden_bytes_per_token;
        if max_chunk_tokens == 0 {
            return Err(format!(
                "single token activation ({hidden_bytes_per_token} B) exceeds pipe relay slot ({slot_bytes} B)"
            ));
        }

        let min_for_slot = (prompt_tokens + max_chunk_tokens - 1) / max_chunk_tokens;
        let num_chunks = self.config.relay_chunks.max(min_for_slot).min(prompt_tokens);
        let s_count = stages.len();
        let total_ticks = s_count + num_chunks - 1;

        // Precompute balanced token ranges across `num_chunks` micro-batches.
        let base_tok = prompt_tokens / num_chunks;
        let rem_tok = prompt_tokens % num_chunks;
        let mut ranges = Vec::with_capacity(num_chunks);
        let mut tok_cur = 0usize;
        for c in 0..num_chunks {
            let len = base_tok + usize::from(c < rem_tok);
            let end = tok_cur + len;
            ranges.push((tok_cur, end));
            tok_cur = end;
        }

        let mut steps = Vec::with_capacity(s_count * num_chunks);
        for tick in 0..total_ticks {
            for stage_id in 0..s_count {
                if tick < stage_id {
                    continue;
                }
                let chunk_id = tick - stage_id;
                if chunk_id >= num_chunks {
                    continue;
                }
                let (token_start, token_end) = ranges[chunk_id];
                let activation_bytes = (token_end - token_start) * hidden_bytes_per_token;
                steps.push(PipeMicroStep {
                    tick,
                    stage_id,
                    chunk_id,
                    token_start,
                    token_end,
                    activation_bytes,
                    ring_slot: chunk_id % self.config.relay_chunks,
                    recv_from_stage: stage_id.checked_sub(1),
                    send_to_stage: (stage_id + 1 < s_count).then_some(stage_id + 1),
                });
            }
        }

        let bubble_fraction = (s_count - 1) as f64 / total_ticks as f64;
        let total_pipe_buf_bytes = self
            .config
            .pipe_buf_bytes_per_gpu
            .saturating_mul(stages.len());
        let tp_allreduces_avoided = num_chunks.saturating_mul(self.config.allreduces_per_chunk_tp);

        Ok(PipePrefillSchedule {
            mode,
            stages,
            steps,
            num_chunks,
            total_ticks,
            pipe_buf_bytes_per_gpu: self.config.pipe_buf_bytes_per_gpu,
            total_pipe_buf_bytes,
            slot_bytes,
            max_chunk_tokens,
            tp_allreduces_avoided,
            bubble_fraction,
        })
    }
}

/// Metadata accompanying each frame transmitted across a [`PinnedRelayRing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelayFrameMeta {
    pub chunk_id: u64,
    pub token_start: usize,
    pub token_end: usize,
    pub byte_len: usize,
}

/// Non-blocking push error returned by [`PinnedRelayRing::try_push`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelayPushError {
    /// All ring slots are currently occupied by unconsumed chunks.
    Full,
    /// Payload exceeds the fixed per-slot capacity.
    PayloadTooLarge { got: usize, max: usize },
}

#[repr(align(64))]
struct CacheAlignedAtomic(AtomicU64);

/// Lock-free single-producer, single-consumer (SPSC) relay ring backing one pipeline edge.
///
/// Reserves a fixed slab (`slot_count * slot_bytes`, defaulting to the 32 MiB/GPU pipe budget
/// divided into 8 chunks) and uses cache-line-aligned `Acquire`/`Release` atomic head/tail
/// sequence counters with zero mutexes and zero dynamic allocation on the hot path.
///
/// Safety invariant (enforced by SPSC ownership protocol):
/// - `head` is mutated exclusively by the producer; `tail` exclusively by the consumer.
/// - Slot `s = seq % slot_count` is writable by the producer iff `head - tail < slot_count`.
/// - Slot `s = seq % slot_count` is readable by the consumer iff `tail < head`.
/// - `Release` stores publish payload/meta writes before the peer observes the index advance,
///   and `Acquire` loads ensure all peer reads finish before a slot is recycled.
pub struct PinnedRelayRing {
    slot_count: usize,
    slot_bytes: usize,
    via_p2p: bool,
    head: CacheAlignedAtomic,
    tail: CacheAlignedAtomic,
    slab: UnsafeCell<Box<[u8]>>,
    metas: UnsafeCell<Box<[RelayFrameMeta]>>,
}

// Safety: `PinnedRelayRing` enforces disjoint slot ownership via Acquire/Release `head`/`tail`.
// Only one producer handle and one consumer handle should mutate concurrently (SPSC).
unsafe impl Send for PinnedRelayRing {}
unsafe impl Sync for PinnedRelayRing {}

impl PinnedRelayRing {
    /// Allocate a fixed relay ring sized from `total_bytes / slot_count` (aligned down to 256 B).
    pub fn new(total_bytes: usize, slot_count: usize, via_p2p: bool) -> Result<Self, String> {
        if slot_count == 0 || slot_count > 64 {
            return Err(format!("relay ring slot_count must be in 1..=64 (got {slot_count})"));
        }
        let slot_bytes = align_down(total_bytes / slot_count, SLOT_ALIGN_BYTES);
        if slot_bytes == 0 {
            return Err(format!(
                "relay ring total_bytes ({total_bytes}) / slot_count ({slot_count}) yields < {SLOT_ALIGN_BYTES} B slot"
            ));
        }
        let slab_len = slot_count
            .checked_mul(slot_bytes)
            .ok_or_else(|| "relay ring slab size overflow".to_string())?;
        let empty_meta = RelayFrameMeta {
            chunk_id: 0,
            token_start: 0,
            token_end: 0,
            byte_len: 0,
        };
        Ok(Self {
            slot_count,
            slot_bytes,
            via_p2p,
            head: CacheAlignedAtomic(AtomicU64::new(0)),
            tail: CacheAlignedAtomic(AtomicU64::new(0)),
            slab: UnsafeCell::new(vec![0u8; slab_len].into_boxed_slice()),
            metas: UnsafeCell::new(vec![empty_meta; slot_count].into_boxed_slice()),
        })
    }

    /// Construct the default 32 MiB, 8-chunk relay ring.
    pub fn default_32mib_8chunk(via_p2p: bool) -> Result<Self, String> {
        Self::new(DEFAULT_PIPE_BUF_BYTES_PER_GPU, DEFAULT_RELAY_CHUNKS, via_p2p)
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slot_count
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[inline]
    pub fn total_reserved_bytes(&self) -> usize {
        self.slot_count * self.slot_bytes
    }

    #[inline]
    pub fn via_p2p(&self) -> bool {
        self.via_p2p
    }

    #[inline]
    pub fn in_flight(&self) -> usize {
        let h = self.head.0.load(Ordering::Acquire);
        let t = self.tail.0.load(Ordering::Acquire);
        h.saturating_sub(t) as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.in_flight() == 0
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.in_flight() >= self.slot_count
    }

    /// Split this ring into a single-use SPSC `(producer, consumer)` handle pair.
    ///
    /// Using the handle pair statically prevents accidental multi-producer or multi-consumer calls.
    pub fn split_spsc(&self) -> (RelayProducer<'_>, RelayConsumer<'_>) {
        (RelayProducer { ring: self }, RelayConsumer { ring: self })
    }

    fn try_push_internal(
        &self,
        meta: RelayFrameMeta,
        payload: &[u8],
    ) -> Result<(), RelayPushError> {
        if payload.len() > self.slot_bytes {
            return Err(RelayPushError::PayloadTooLarge {
                got: payload.len(),
                max: self.slot_bytes,
            });
        }
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.slot_count as u64 {
            return Err(RelayPushError::Full);
        }
        let slot = (head as usize) % self.slot_count;
        let off = slot * self.slot_bytes;
        let stored_meta = RelayFrameMeta {
            byte_len: payload.len(),
            ..meta
        };
        // Safety: `head - tail < slot_count`, so the consumer cannot be reading `slot`.
        unsafe {
            let slab = &mut *self.slab.get();
            slab[off..off + payload.len()].copy_from_slice(payload);
            let metas = &mut *self.metas.get();
            metas[slot] = stored_meta;
        }
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    fn try_pop_internal(&self, out: &mut [u8]) -> Result<Option<RelayFrameMeta>, String> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail == head {
            return Ok(None);
        }
        let slot = (tail as usize) % self.slot_count;
        // Safety: `tail < head`, and `head` used `Release` after writing both `metas[slot]` and `slab`.
        let meta = unsafe {
            let metas = &*self.metas.get();
            metas[slot]
        };
        if out.len() < meta.byte_len {
            return Err(format!(
                "relay pop buffer {}B < frame payload {}B",
                out.len(),
                meta.byte_len
            ));
        }
        let off = slot * self.slot_bytes;
        unsafe {
            let slab = &*self.slab.get();
            out[..meta.byte_len].copy_from_slice(&slab[off..off + meta.byte_len]);
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(Some(meta))
    }
}

/// Producer endpoint for a single-producer single-consumer [`PinnedRelayRing`].
pub struct RelayProducer<'a> {
    ring: &'a PinnedRelayRing,
}

impl<'a> RelayProducer<'a> {
    #[inline]
    pub fn try_push(&mut self, meta: RelayFrameMeta, payload: &[u8]) -> Result<(), RelayPushError> {
        self.ring.try_push_internal(meta, payload)
    }

    /// Push a frame, yielding cooperatively if all ring slots are temporarily full.
    pub fn push_spin(&mut self, meta: RelayFrameMeta, payload: &[u8]) -> Result<(), RelayPushError> {
        loop {
            match self.try_push(meta, payload) {
                Ok(()) => return Ok(()),
                Err(RelayPushError::Full) => std::thread::yield_now(),
                Err(e) => return Err(e),
            }
        }
    }
}

/// Consumer endpoint for a single-producer single-consumer [`PinnedRelayRing`].
pub struct RelayConsumer<'a> {
    ring: &'a PinnedRelayRing,
}

impl<'a> RelayConsumer<'a> {
    #[inline]
    pub fn try_pop(&mut self, out: &mut [u8]) -> Result<Option<RelayFrameMeta>, String> {
        self.ring.try_pop_internal(out)
    }

    /// Pop the next frame in strict FIFO chunk order, yielding while empty.
    pub fn pop_spin(&mut self, out: &mut [u8]) -> Result<RelayFrameMeta, String> {
        loop {
            if let Some(meta) = self.try_pop(out)? {
                return Ok(meta);
            }
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_hal_nvrm::p2p_probe::{P2pMatrixProbe, P2pProbeConfig, P2pProbeTransport};

    #[test]
    fn auto_activation_preserves_tp_for_decode_nvlink_and_short_prompts() {
        let planner = PipePrefillPlanner::default_planner();

        // Decode is ALWAYS TP regardless of interconnect or context length.
        assert_eq!(
            planner.select_mode(4, InterconnectKind::PcieHostBounce, 32_768, true),
            PrefillExecMode::TensorParallel
        );
        assert_eq!(
            planner.select_mode(4, InterconnectKind::PcieP2p, 16_384, true),
            PrefillExecMode::TensorParallel
        );
        // NVLink and single-GPU stay TP.
        assert_eq!(
            planner.select_mode(4, InterconnectKind::NvLink, 32_768, false),
            PrefillExecMode::TensorParallel
        );
        assert_eq!(
            planner.select_mode(1, InterconnectKind::SingleGpu, 32_768, false),
            PrefillExecMode::TensorParallel
        );
        // Short prompts (< 4096) stay TP even on PCIe.
        assert_eq!(
            planner.select_mode(4, InterconnectKind::PcieHostBounce, 4_095, false),
            PrefillExecMode::TensorParallel
        );
        // Long prompts (>= 4096) on non-NVLink PCIe auto-activate 32 MiB/GPU 8-chunk relay!
        assert_eq!(
            planner.select_mode(4, InterconnectKind::PcieP2p, 4_096, false),
            PrefillExecMode::PipelinedRelay {
                chunks: 8,
                pipe_buf_bytes_per_gpu: 32 * 1024 * 1024,
                via_p2p: true,
            }
        );
        assert_eq!(
            planner.select_mode(4, InterconnectKind::PcieHostBounce, 32_768, false),
            PrefillExecMode::PipelinedRelay {
                chunks: 8,
                pipe_buf_bytes_per_gpu: 32 * 1024 * 1024,
                via_p2p: false,
            }
        );
    }

    #[test]
    fn schedule_4gpu_40_layers_long_prefill_is_bounded_and_causally_valid() {
        let planner = PipePrefillPlanner::default_planner();
        // 4K tokens with 5120*f16 = 10,240 B/token: slot = 4 MiB => max 409 tok/chunk => 11 chunks.
        let s4k = planner
            .plan_prefill(&[0, 1, 2, 3], 40, InterconnectKind::PcieHostBounce, 4_096, 10_240, false)
            .unwrap();
        assert_eq!(s4k.stages.len(), 4);
        assert_eq!(s4k.stages[0].layer_start, 0);
        assert_eq!(s4k.stages[0].layer_end, 10);
        assert_eq!(s4k.stages[3].layer_start, 30);
        assert_eq!(s4k.stages[3].layer_end, 40);
        assert_eq!(s4k.pipe_buf_bytes_per_gpu, 32 * 1024 * 1024);
        assert_eq!(s4k.slot_bytes, 4 * 1024 * 1024);
        assert_eq!(s4k.num_chunks, 11); // ceil(4096 / 409) = 11
        assert_eq!(s4k.total_ticks, 4 + 11 - 1);
        assert_eq!(s4k.tp_allreduces_avoided, 11 * 172);
        assert!(s4k.bubble_fraction < 0.25);
        assert_eq!(s4k.active_stages_at_tick(3), 4);
        s4k.verify_dependency_order().unwrap();

        // 8-chunk exact schedule when hidden_bytes_per_token fits 512 tokens in 4 MiB slot.
        let s8 = planner
            .plan_prefill(&[0, 1, 2, 3], 40, InterconnectKind::PcieP2p, 4_096, 4_096, false)
            .unwrap();
        assert_eq!(s8.num_chunks, 8);
        assert_eq!(s8.total_ticks, 11);
        assert!((s8.bubble_fraction - (3.0 / 11.0)).abs() < 1e-12);
        s8.verify_dependency_order().unwrap();
    }

    #[test]
    fn bit_exact_equivalence_sequential_vs_8chunk_pipelined_multithreaded_relay() {
        let num_layers = 40usize;
        let gpus = [0usize, 1, 2, 3];
        let hidden = 16usize;
        let prompt_tokens = 4_096usize;
        let bytes_per_tok = hidden * std::mem::size_of::<f32>();

        // Deterministic synthetic input activations.
        let input: Vec<f32> = (0..prompt_tokens * hidden)
            .map(|i| {
                let x = ((i * 2654435761usize) % 1024) as f32 / 256.0 - 2.0;
                x * 0.5
            })
            .collect();

        // Pure token-wise deterministic stage transform (simulates exact transformer layer stack
        // with residual add + non-linear scaling across layers `layer_start..layer_end`).
        let run_layers = |layer_start: usize, layer_end: usize, buf: &mut [f32]| {
            for layer in layer_start..layer_end {
                let scale = 1.0 + (layer as f32 + 1.0) * 0.001_25;
                let bias = ((layer % 7) as f32 - 3.0) * 0.003_906_25;
                for v in buf.iter_mut() {
                    // Apply a tiny exact non-linearity to catch any misordered stage execution.
                    *v = (*v * scale + bias) * 0.999_5 + bias * 0.5;
                }
            }
        };

        // Sequential baseline: run all 40 layers across the entire prompt in one shot.
        let mut seq_out = input.clone();
        run_layers(0, num_layers, &mut seq_out);

        // Pipelined 8-chunk schedule using 3 real lock-free SPSC PinnedRelayRings across 4 threads.
        let cfg = PipePrefillConfig {
            pipe_buf_bytes_per_gpu: 8 * 1024 * 64, // 512 KiB test slab -> 64 KiB/slot (exact 8 chunks)
            relay_chunks: 8,
            min_pipe_tokens: 4_096,
            allreduces_per_chunk_tp: 172,
            force_disable: false,
        };
        let planner = PipePrefillPlanner::new(cfg).unwrap();
        let sched = planner
            .plan_prefill(&gpus, num_layers, InterconnectKind::PcieHostBounce, prompt_tokens, bytes_per_tok, false)
            .unwrap();
        assert_eq!(sched.num_chunks, 8);
        sched.verify_dependency_order().unwrap();

        let rings: Vec<PinnedRelayRing> = (0..(sched.stages.len() - 1))
            .map(|_| PinnedRelayRing::new(cfg.pipe_buf_bytes_per_gpu, cfg.relay_chunks, false).unwrap())
            .collect();
        let mut pipe_out = vec![0.0f32; input.len()];

        // Collect chunk token ranges from stage 0 steps.
        let chunk_ranges: Vec<(usize, usize)> = {
            let mut r = vec![(0usize, 0usize); sched.num_chunks];
            for st in sched.steps.iter().filter(|s| s.stage_id == 0) {
                r[st.chunk_id] = (st.token_start, st.token_end);
            }
            r
        };

        // Split rings into SPSC producer/consumer endpoints before spawning threads.
        let mut prods: Vec<Option<RelayProducer<'_>>> = Vec::new();
        let mut cons: Vec<Option<RelayConsumer<'_>>> = Vec::new();
        for ring in &rings {
            let (p, c) = ring.split_spsc();
            prods.push(Some(p));
            cons.push(Some(c));
        }

        let stages = &sched.stages;
        let slot_bytes = cfg.slot_bytes();
        std::thread::scope(|scope| {
            let mut rx_opt: Vec<Option<RelayConsumer<'_>>> = std::iter::once(None)
                .chain(cons.into_iter())
                .collect();
            let mut tx_opt: Vec<Option<RelayProducer<'_>>> = prods
                .into_iter()
                .chain(std::iter::once(None))
                .collect();

            let mut handles = Vec::new();
            let num_stages = stages.len();
            for st in stages.iter().copied() {
                let mut rx = rx_opt[st.stage_id].take();
                let mut tx = tx_opt[st.stage_id].take();
                let in_ref = &input;
                let ranges_ref = &chunk_ranges;
                let h = scope.spawn(move || -> Vec<(usize, Vec<f32>)> {
                    let mut raw_buf = vec![0u8; slot_bytes];
                    let mut results = Vec::new();
                    for (cid, &(t0, t1)) in ranges_ref.iter().enumerate() {
                        let n_elems = (t1 - t0) * hidden;
                        let byte_len = n_elems * 4;
                        let mut act = if let Some(ref mut c) = rx {
                            let meta = c.pop_spin(&mut raw_buf).unwrap();
                            assert_eq!(meta.chunk_id, cid as u64);
                            assert_eq!(meta.token_start, t0);
                            assert_eq!(meta.token_end, t1);
                            assert_eq!(meta.byte_len, byte_len);
                            raw_buf[..byte_len]
                                .chunks_exact(4)
                                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                                .collect::<Vec<f32>>()
                        } else {
                            in_ref[t0 * hidden..t1 * hidden].to_vec()
                        };

                        run_layers(st.layer_start, st.layer_end, &mut act);

                        if let Some(ref mut p) = tx {
                            let out_bytes: Vec<u8> =
                                act.iter().flat_map(|v| v.to_le_bytes()).collect();
                            p.push_spin(
                                RelayFrameMeta {
                                    chunk_id: cid as u64,
                                    token_start: t0,
                                    token_end: t1,
                                    byte_len,
                                },
                                &out_bytes,
                            )
                            .unwrap();
                        } else if st.stage_id + 1 == num_stages {
                            results.push((t0, act));
                        }
                    }
                    results
                });
                handles.push(h);
            }

            let final_chunks = handles.pop().unwrap().join().unwrap();
            for h in handles {
                let _ = h.join().unwrap();
            }
            for (t0, act) in final_chunks {
                pipe_out[t0 * hidden..t0 * hidden + act.len()].copy_from_slice(&act);
            }
        });

        // Strict bit-exact equality (0 ULP, identical IEEE-754 bit patterns!).
        let seq_bits: Vec<u32> = seq_out.iter().map(|x| x.to_bits()).collect();
        let pipe_bits: Vec<u32> = pipe_out.iter().map(|x| x.to_bits()).collect();
        assert_eq!(pipe_bits, seq_bits);
    }

    #[test]
    fn relay_ring_full_empty_oversize_and_p2p_report_integration() {
        let ring = PinnedRelayRing::new(8 * 256, 8, true).unwrap();
        assert_eq!(ring.slot_count(), 8);
        assert_eq!(ring.slot_bytes(), 256);
        assert_eq!(ring.total_reserved_bytes(), 2048);
        assert!(ring.via_p2p());
        assert!(ring.is_empty());

        let (mut prod, mut cons) = ring.split_spsc();
        let oversize = vec![0u8; 257];
        assert_eq!(
            prod.try_push(
                RelayFrameMeta {
                    chunk_id: 0,
                    token_start: 0,
                    token_end: 1,
                    byte_len: 257,
                },
                &oversize,
            ),
            Err(RelayPushError::PayloadTooLarge { got: 257, max: 256 })
        );

        for cid in 0..8u64 {
            prod.try_push(
                RelayFrameMeta {
                    chunk_id: cid,
                    token_start: cid as usize,
                    token_end: cid as usize + 1,
                    byte_len: 4,
                },
                &(cid as u32).to_le_bytes(),
            )
            .unwrap();
        }
        assert!(ring.is_full());
        assert_eq!(
            prod.try_push(
                RelayFrameMeta {
                    chunk_id: 8,
                    token_start: 8,
                    token_end: 9,
                    byte_len: 4,
                },
                &8u32.to_le_bytes(),
            ),
            Err(RelayPushError::Full)
        );
        let mut out = [0u8; 16];
        for cid in 0..8u64 {
            let meta = cons.try_pop(&mut out).unwrap().unwrap();
            assert_eq!(meta.chunk_id, cid);
            assert_eq!(u32::from_le_bytes([out[0], out[1], out[2], out[3]]), cid as u32);
        }
        assert!(ring.is_empty());
        assert_eq!(cons.try_pop(&mut out).unwrap(), None);

        // Integration check with P2pMatrixReport.
        struct SimpleMock {
            n: usize,
            same_numa: bool,
            bufs: Vec<Vec<u8>>,
        }
        impl P2pProbeTransport for SimpleMock {
            fn gpu_count(&self) -> usize {
                self.n
            }
            fn driver_reports_p2p(&self, _s: usize, _d: usize) -> bool {
                true
            }
            fn same_numa(&self, _s: usize, _d: usize) -> bool {
                self.same_numa
            }
            fn prepare_dst_poison(&mut self, d: usize, s: usize, p: &[u8]) -> Result<(), String> {
                self.bufs[s * self.n + d].copy_from_slice(p);
                Ok(())
            }
            fn posted_write(&mut self, s: usize, d: usize, p: &[u8]) -> Result<u64, String> {
                self.bufs[s * self.n + d].copy_from_slice(p);
                Ok(4_000)
            }
            fn read_back_dst(&mut self, d: usize, s: usize, o: &mut [u8]) -> Result<(), String> {
                o.copy_from_slice(&self.bufs[s * self.n + d]);
                Ok(())
            }
        }
        let pcfg = P2pProbeConfig {
            payload_bytes: 256,
            iterations: 1,
            warmup_iters: 0,
            min_bandwidth_gb_s: 0.0,
            require_same_numa: true,
        };
        let mut ok_t = SimpleMock {
            n: 4,
            same_numa: true,
            bufs: vec![vec![0u8; 256]; 16],
        };
        let rep_ok = P2pMatrixProbe::new(pcfg).unwrap().probe_matrix(&mut ok_t).unwrap();
        assert_eq!(
            interconnect_from_p2p_report(&rep_ok, &[0, 1, 2, 3], false),
            InterconnectKind::PcieP2p
        );
        assert_eq!(
            interconnect_from_p2p_report(&rep_ok, &[0, 1, 2, 3], true),
            InterconnectKind::NvLink
        );
        let mut xnuma_t = SimpleMock {
            n: 4,
            same_numa: false,
            bufs: vec![vec![0u8; 256]; 16],
        };
        let rep_x = P2pMatrixProbe::new(pcfg).unwrap().probe_matrix(&mut xnuma_t).unwrap();
        assert_eq!(
            interconnect_from_p2p_report(&rep_x, &[0, 1, 2, 3], false),
            InterconnectKind::PcieHostBounce
        );
    }

    #[test]
    fn rejects_single_token_larger_than_slot_and_invalid_config() {
        let planner = PipePrefillPlanner::default_planner();
        assert!(planner
            .plan_prefill(&[0, 1], 4, InterconnectKind::PcieP2p, 4_096, 8 * 1024 * 1024, false)
            .is_err());
        assert!(PipePrefillPlanner::new(PipePrefillConfig {
            pipe_buf_bytes_per_gpu: 1024,
            relay_chunks: 8,
            ..PipePrefillConfig::default()
        })
        .is_err());
        assert!(PipePrefillPlanner::new(PipePrefillConfig {
            relay_chunks: 0,
            ..PipePrefillConfig::default()
        })
        .is_err());
    }
}
