use std::collections::VecDeque;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use dyalith_brain::brain_store::{ShadowCacheStats, now_unix_secs};
use dyalith_config::maya_config::{HostRamInfo, MayaConfig, ReasoningEffort, SamplingParams, json_quote};
use dyalith_hal_nvrm::volta_dev::enumerate_cards;
pub use dyalith_shield::ShieldStepSummary;

// ============================================================================
// Persistent Thread-Safe `Ds4Engine` (Powers HTTP/SSE Server, WebUI, CLI, & Bench)
// ============================================================================

pub use dyalith_tokenizer::ds4_tokenizer::ChatToolCall;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum PromptInput {
    ChatMessages(Vec<ChatMessage>),
    RawPrompt(String),
    TokenIds(Vec<u32>),
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub input: PromptInput,
    pub tools: Vec<String>,
    pub sampling: SamplingParams,
    pub reasoning_effort: ReasoningEffort,
    pub ablate: Option<bool>,
    pub ablate_scale: Option<f32>,
    /// PR #34 Pillar 3: Opt-in per-request Focus steering scale (`0.0..=2.0`, default `None` -> server default `0.0` OFF).
    pub focus_scale: Option<f32>,
    pub slot_id: Option<usize>,
    pub use_dspark: Option<bool>,
    /// Optional portable `.brain` name (`VTBRN001`): auto-loads on demand if on disk, pins slot!
    pub brain: Option<String>,
    /// If `true` (and a brain is active on the slot), atomically persists `.brain` after completion!
    pub persist: bool,
    /// If `true`, appends delta user turn(s) directly onto the slot's existing KV prefix (`0` re-prefill!).
    pub stateful: bool,
    /// If `true`, clears the target slot (or bound brain slot) before executing this request.
    pub reset: bool,
    /// Internal prefill-only mode used by `POST /v1/brains/ingest` (0 decode tokens!).
    pub ingest_only: bool,
    /// PR #33 Pillar 3: Optional OpenAI Predicted Outputs text (`"prediction": {"type":"content","content":"..."}`).
    pub prediction_text: Option<String>,
    /// PR #47: Per-API-key tenant hash isolating KV slots, shadow cache, and system-prefix cache (`0` = shared/unscoped).
    pub tenant_id: u64,
    /// PR #50: Optional Grammar-Enforced Quarantined Q-LLM spec (`DSML_TOKEN_ID = -inf` + FIDES schema lattice).
    pub quarantine: Option<dyalith_shield::QuarantineSpec>,
    /// PR #50: Optional per-request override enabling Engine `O3` Trusted-Only Plan Fork on `System+User` KV.
    pub shield_plan_fork: Option<bool>,
    pub cancel: Arc<AtomicBool>,
}

impl GenerateRequest {
    pub fn from_prompt(prompt: impl Into<String>, cfg: &MayaConfig) -> Self {
        Self {
            input: PromptInput::ChatMessages(vec![ChatMessage::simple("user", prompt)]),
            tools: Vec::new(),
            sampling: cfg.default_sampling.clone(),
            reasoning_effort: cfg.default_reasoning_effort,
            ablate: None,
            ablate_scale: None,
            focus_scale: None,
            slot_id: None,
            use_dspark: None,
            brain: None,
            persist: false,
            stateful: false,
            reset: false,
            ingest_only: false,
            prediction_text: None,
            tenant_id: 0,
            quarantine: None,
            shield_plan_fork: None,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BrainIngestRequest {
    pub name: Option<String>,
    pub slot_id: Option<usize>,
    pub input: PromptInput,
    pub append: bool,
    pub reset: bool,
    pub persist: bool,
    pub description: Option<String>,
    /// PR #47: Per-API-key tenant hash isolating KV slots & `.brain` bindings (`0` = shared/unscoped).
    pub tenant_id: u64,
}

#[derive(Debug, Clone)]
pub struct BrainIngestResult {
    pub slot_id: usize,
    pub brain: Option<String>,
    pub tokens_ingested: usize,
    pub total_pos: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub persisted: bool,
    pub file_bytes: Option<u64>,
    pub sha256_hex: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub dspark_steps: usize,
    pub dspark_avg_accept: f64,
    pub prompt_lookup_hits: usize,
    /// PR #33 Pillar 3: Number of decode steps with `>= 1` token accepted from `COPY_FIRST` / `SuffixDecoding`.
    pub suffix_hits: usize,
    /// PR #33 Pillar 3: Total tokens drafted at `0` GPU FLOP via `COPY_FIRST` / `SuffixDecoding` / `"prediction"` and accepted losslessly.
    pub copy_draft_tok: usize,
    pub lru_hit_rate: f64,
    pub cpu_offload_rate: f64,
    pub dma_miss_rate: f64,
    pub avg_cold_experts_per_layer: f64,
    pub numa_hugepage_experts: bool,
    pub lru_resident: usize,
    pub lru_capacity: usize,
    pub expert_dma_ms_per_tok: f64,
    pub engram_ms_per_tok: f64,
    pub allreduce_ms_per_tok: f64,
    pub attn_ms_per_step: f64,
    pub moe_ms_per_step: f64,
    pub head_ms_per_step: f64,
    pub draft_ms_per_step: f64,
    pub seed_ms_per_step: f64,
    pub finish_reason: String,
    pub reasoning_text: String,
    pub content_text: String,
    pub full_text: String,
    pub generated_ids: Vec<u32>,
    pub slot_id: usize,
    pub ablate_active: bool,
    /// PR #34 Pillar 3: Whether opt-in Focus steering (`"STR1"`) was active for this request.
    pub focus_active: bool,
    /// PR #34 Pillar 3: Whether the lossless `<think>` repeated-passage loop-guard cleanly closed `</think>`.
    pub think_loop_guard_triggered: bool,
    pub prefix_reused_tokens: usize,
    /// Time spent restoring this session from the in-RAM `KvShadowCache` (`0.0` if GPU-resident / cold).
    pub shadow_restore_ms: f64,
    /// PR #30 Pillar 2 (`OBS-11`): Time spent restoring shared system+tools prefix from `SystemPrefixCache` (`0.0` if miss).
    pub sys_prefix_restore_ms: f64,
    /// PR #31 (`OBS-15(c)`): Raw longest common prefix length against the slot's prior `token_ids` (`0` on cold slot).
    pub lcp_pos: usize,
    /// PR #31 (`OBS-15(c)` / `OBS-16`): Prior slot `cur_logical_pos` when a partial rewind occurred (`0` otherwise).
    pub rewind_from: usize,
    /// PR #31: Exact committed KV length (`pos`) at the end of this request so `slot_prefixes` matches GPU KV 1:1.
    pub committed_len: usize,
    /// PR #31 Observability: Requested sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// PR #31 Observability: Whether `COUPLED_DRAFTS` was active for this request.
    pub coupled: bool,
    /// PR #56 Observability: Resolved `reasoning_effort` (`none|low|medium|high|max|1..100`) applied to this request.
    pub reasoning_effort: ReasoningEffort,
    /// PR #49: Observe-only Tier-0 Dyalith Shield telemetry summary (`0 ULP` read-only).
    pub shield_summary: ShieldStepSummary,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    Done(GenerateStats),
    Error(String),
}

#[derive(Debug, Clone)]
pub struct GpuTelemetry {
    pub index: usize,
    pub name: String,
    pub vram_used_mib: usize,
    pub vram_total_mib: usize,
    pub temp_c: usize,
    pub power_w: f64,
    pub power_limit_w: f64,
    pub util_pct: usize,
    pub ecc_uncorrected: u64,
}

impl GpuTelemetry {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"index\":{},\"name\":{},\"vram_used_mib\":{},\"vram_total_mib\":{},\"temp_c\":{},\"power_w\":{:.1},\"power_limit_w\":{:.1},\"util_pct\":{},\"ecc_uncorrected\":{}}}",
            self.index,
            json_quote(&self.name),
            self.vram_used_mib,
            self.vram_total_mib,
            self.temp_c,
            self.power_w,
            self.power_limit_w,
            self.util_pct,
            self.ecc_uncorrected
        )
    }
}

/// Probe live 4× Volta GPU telemetry via `nvidia-smi` CSV query (zero CUDA library linking!)
/// with graceful fallback to bare-metal `/dev/nvidiactl` card enumeration.
pub fn probe_gpu_telemetry(selected_gpus: &[usize]) -> Vec<GpuTelemetry> {
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw,power.limit,utilization.gpu,ecc.errors.uncorrected.volatile.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            let mut list = Vec::new();
            for line in txt.lines() {
                let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if cols.len() < 8 {
                    continue;
                }
                let idx = cols[0].parse::<usize>().unwrap_or(0);
                if !selected_gpus.is_empty() && !selected_gpus.contains(&idx) {
                    continue;
                }
                let ecc = cols.get(8).and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                list.push(GpuTelemetry {
                    index: idx,
                    name: cols[1].to_string(),
                    vram_used_mib: cols[2].parse().unwrap_or(0),
                    vram_total_mib: cols[3].parse().unwrap_or(32768),
                    temp_c: cols[4].parse().unwrap_or(0),
                    power_w: cols[5].parse().unwrap_or(0.0),
                    power_limit_w: cols[6].parse().unwrap_or(250.0),
                    util_pct: cols[7].parse().unwrap_or(0),
                    ecc_uncorrected: ecc,
                });
            }
            if !list.is_empty() {
                return list;
            }
        }
    }
    // Fallback to bare-metal `/dev/nvidiactl` enumeration
    if let Ok(cards) = enumerate_cards() {
        return cards
            .into_iter()
            .filter(|c| selected_gpus.is_empty() || selected_gpus.contains(&(c.minor as usize)))
            .map(|c| GpuTelemetry {
                index: c.minor as usize,
                name: c.arch_label().to_string(),
                vram_used_mib: 0,
                vram_total_mib: c.fb_mib as usize,
                temp_c: 0,
                power_w: 0.0,
                power_limit_w: 250.0,
                util_pct: 0,
                ecc_uncorrected: 0,
            })
            .collect();
    }
    Vec::new()
}

/// PR #29 Pillar 4 (`OBS-05`): Bounded metadata-only ring buffer capacity for `GET /api/recent_requests`.
pub const RECENT_REQUESTS_CAP: usize = 64;

/// Per-request metadata-only telemetry record (ZERO prompt text, ZERO generated text!).
#[derive(Debug, Clone)]
pub struct RecentRequestEntry {
    pub req_id: u64,
    pub ts_unix: u64,
    pub slot: usize,
    pub ctx_pos: usize,
    pub prompt_tokens: usize,
    pub prefix_reuse: usize,
    pub lcp_pos: usize,
    pub rewind_from: usize,
    pub shadow_restore_ms: f64,
    pub sys_prefix_restore_ms: f64,
    pub prefill_tok: usize,
    pub prefill_tok_s: f64,
    pub ttft_ms: f64,
    pub gen_tok: usize,
    pub think_tok: usize,
    pub decode_tok_s: f64,
    pub dspark_accept: f64,
    pub suffix_hits: usize,
    pub copy_draft_tok: usize,
    pub temp: f32,
    pub coupled: bool,
    pub reasoning_effort: String,
    pub reasoning_budget: u8,
    pub gpu_hit: f64,
    pub cold_per_l: f64,
    pub status: String,
}

impl RecentRequestEntry {
    pub fn from_stats(req_id: u64, st: &GenerateStats) -> Self {
        let prefill_tok = st.prompt_tokens.saturating_sub(st.prefix_reused_tokens);
        Self {
            req_id,
            ts_unix: now_unix_secs(),
            slot: st.slot_id,
            ctx_pos: st.prompt_tokens + st.completion_tokens,
            prompt_tokens: st.prompt_tokens,
            prefix_reuse: st.prefix_reused_tokens,
            lcp_pos: st.lcp_pos,
            rewind_from: st.rewind_from,
            shadow_restore_ms: st.shadow_restore_ms,
            sys_prefix_restore_ms: st.sys_prefix_restore_ms,
            prefill_tok,
            prefill_tok_s: st.prefill_tok_s,
            ttft_ms: st.ttft_ms,
            gen_tok: st.completion_tokens,
            think_tok: st.reasoning_tokens,
            decode_tok_s: st.decode_tok_s,
            dspark_accept: st.dspark_avg_accept,
            suffix_hits: st.suffix_hits,
            copy_draft_tok: st.copy_draft_tok,
            temp: st.temperature,
            coupled: st.coupled,
            reasoning_effort: st.reasoning_effort.to_string_value(),
            reasoning_budget: st.reasoning_effort.budget(),
            gpu_hit: st.lru_hit_rate,
            cold_per_l: st.avg_cold_experts_per_layer,
            status: st.finish_reason.clone(),
        }
    }

    pub fn from_error(req_id: u64, slot: usize) -> Self {
        Self::from_error_with_effort(req_id, slot, ReasoningEffort::None)
    }

    pub fn from_error_with_effort(req_id: u64, slot: usize, effort: ReasoningEffort) -> Self {
        Self {
            req_id,
            ts_unix: now_unix_secs(),
            slot,
            ctx_pos: 0,
            prompt_tokens: 0,
            prefix_reuse: 0,
            lcp_pos: 0,
            rewind_from: 0,
            shadow_restore_ms: 0.0,
            sys_prefix_restore_ms: 0.0,
            prefill_tok: 0,
            prefill_tok_s: 0.0,
            ttft_ms: 0.0,
            gen_tok: 0,
            think_tok: 0,
            decode_tok_s: 0.0,
            dspark_accept: 0.0,
            suffix_hits: 0,
            copy_draft_tok: 0,
            temp: 0.0,
            coupled: false,
            reasoning_effort: effort.to_string_value(),
            reasoning_budget: effort.budget(),
            gpu_hit: 0.0,
            cold_per_l: 0.0,
            status: "error".to_string(),
        }
    }

    pub fn format_log_line(&self) -> String {
        format!(
            "[REQ] req_id={} slot={} ctx_pos={} prefix_reuse={} lcp_pos={} rewind_from={} shadow_restore_ms={:.1} sys_prefix_restore_ms={:.1} prefill_tok={} prefill_tok_s={:.1} ttft_ms={:.1} gen_tok={} think_tok={} decode_tok_s={:.2} dspark_accept={:.2} suffix_hits={} copy_draft_tok={} temp={:.2} coupled={} effort={}({}) gpu_hit={:.1}% cold_per_l={:.2} status={}",
            self.req_id,
            self.slot,
            self.ctx_pos,
            self.prefix_reuse,
            self.lcp_pos,
            self.rewind_from,
            self.shadow_restore_ms,
            self.sys_prefix_restore_ms,
            self.prefill_tok,
            self.prefill_tok_s,
            self.ttft_ms,
            self.gen_tok,
            self.think_tok,
            self.decode_tok_s,
            self.dspark_accept,
            self.suffix_hits,
            self.copy_draft_tok,
            self.temp,
            self.coupled,
            self.reasoning_effort,
            self.reasoning_budget,
            self.gpu_hit * 100.0,
            self.cold_per_l,
            self.status,
        )
    }

    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"req_id\":{},\"ts_unix\":{},\"slot\":{},\"ctx_pos\":{},\"prompt_tokens\":{},",
                "\"prefix_reuse\":{},\"lcp_pos\":{},\"rewind_from\":{},\"shadow_restore_ms\":{:.2},\"sys_prefix_restore_ms\":{:.2},\"prefill_tok\":{},",
                "\"prefill_tok_s\":{:.2},\"ttft_ms\":{:.2},\"gen_tok\":{},\"think_tok\":{},\"decode_tok_s\":{:.2},",
                "\"dspark_accept\":{:.2},\"suffix_hits\":{},\"copy_draft_tok\":{},\"temp\":{:.2},\"coupled\":{},\"reasoning_effort\":{},\"reasoning_budget\":{},\"gpu_hit\":{:.4},\"cold_per_l\":{:.2},\"status\":{}}}"
            ),
            self.req_id,
            self.ts_unix,
            self.slot,
            self.ctx_pos,
            self.prompt_tokens,
            self.prefix_reuse,
            self.lcp_pos,
            self.rewind_from,
            self.shadow_restore_ms,
            self.sys_prefix_restore_ms,
            self.prefill_tok,
            self.prefill_tok_s,
            self.ttft_ms,
            self.gen_tok,
            self.think_tok,
            self.decode_tok_s,
            self.dspark_accept,
            self.suffix_hits,
            self.copy_draft_tok,
            self.temp,
            self.coupled,
            json_quote(&self.reasoning_effort),
            self.reasoning_budget,
            self.gpu_hit,
            self.cold_per_l,
            json_quote(&self.status),
        )
    }
}

/// Push a metadata-only entry into a bounded 64-entry ring buffer.
pub fn push_recent_request(ring: &mut VecDeque<RecentRequestEntry>, entry: RecentRequestEntry) {
    while ring.len() >= RECENT_REQUESTS_CAP {
        ring.pop_front();
    }
    ring.push_back(entry);
}

/// PR #35 Pillar 2: Summary returned by `POST /api/admin/checkpoint` and graceful-shutdown persist.
#[derive(Debug, Clone)]
pub struct StateCheckpointReport {
    pub path: String,
    pub slots: usize,
    pub tokens: usize,
    pub sys_prefix_entries: usize,
    pub shadow_entries: usize,
    pub bytes: u64,
    pub elapsed_ms: f64,
    pub sha256_hex: String,
}

impl StateCheckpointReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"status\":\"saved\",\"path\":{},\"slots\":{},\"tokens\":{},\"sys_prefix_entries\":{},\"shadow_entries\":{},\"bytes\":{},\"elapsed_ms\":{:.1},\"sha256\":{}}}",
            json_quote(&self.path),
            self.slots,
            self.tokens,
            self.sys_prefix_entries,
            self.shadow_entries,
            self.bytes,
            self.elapsed_ms,
            json_quote(&self.sha256_hex),
        )
    }
}

/// PR #35 Pillar 2: Summary returned by startup `"VTKV0001"` warm-restore.
#[derive(Debug, Clone, Default)]
pub struct StateRestoreReport {
    pub slots: usize,
    pub tokens: usize,
    pub sys_prefix_entries: usize,
    pub shadow_entries: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct MetricsCounters {
    pub(super) active_requests: usize,
    pub(super) total_requests: u64,
    pub(super) aborted_requests: u64,
    pub(super) total_tokens_generated: u64,
    pub(super) last_decode_tok_s: f64,
    pub(super) last_prefill_tok_s: f64,
    pub(super) last_ttft_ms: f64,
    pub(super) last_dspark_avg_accept: f64,
    pub(super) total_suffix_hits: u64,
    pub(super) total_copy_draft_tok: u64,
    pub(super) total_loop_guard_triggers: u64,
    pub(super) lru_hit_rate: f64,
    pub(super) cpu_offload_rate: f64,
    pub(super) dma_miss_rate: f64,
    pub(super) avg_cold_experts_per_layer: f64,
    pub(super) numa_hugepage_experts: bool,
    pub(super) lru_resident: usize,
    pub(super) lru_capacity: usize,
    pub(super) slot_positions: Vec<usize>,
    pub(super) slot_brains: Vec<Option<String>>,
    pub(super) shadow_stats: ShadowCacheStats,
    pub(super) sys_prefix_stats: ShadowCacheStats,
    pub(super) ablate_loaded: bool,
    pub(super) ablate_name: Option<String>,
    pub(super) focus_loaded: bool,
    pub(super) focus_layers: usize,
    pub(super) focus_default_scale: f32,
    pub(super) state_restored_slots: usize,
    pub(super) state_restored_tokens: usize,
    pub(super) state_restore_ms: f64,
    pub(super) last_reasoning_effort: Option<ReasoningEffort>,
}

impl MetricsCounters {
    /// PR #29 Pillar 4 (`OBS-03`): Update metrics after request completion WITHOUT clobbering
    /// `last_*` telemetry on cancelled / 0-token aborted requests!
    pub(super) fn record_completion(&mut self, res: Result<&GenerateStats, ()>) {
        self.active_requests = self.active_requests.saturating_sub(1);
        match res {
            Ok(st) => {
                self.total_tokens_generated += st.completion_tokens as u64;
                self.numa_hugepage_experts = st.numa_hugepage_experts;
                self.lru_resident = st.lru_resident;
                self.lru_capacity = st.lru_capacity;
                if st.finish_reason == "cancelled" {
                    self.aborted_requests += 1;
                    return;
                }
                let prefilled_new = st.prompt_tokens.saturating_sub(st.prefix_reused_tokens);
                if st.completion_tokens > 0 || prefilled_new > 0 {
                    if prefilled_new > 0 {
                        self.last_prefill_tok_s = st.prefill_tok_s;
                    }
                    self.last_ttft_ms = st.ttft_ms;
                }
                if st.completion_tokens > 0 {
                    self.last_decode_tok_s = st.decode_tok_s;
                    if st.dspark_steps > 0 {
                        self.last_dspark_avg_accept = st.dspark_avg_accept;
                    }
                    self.total_suffix_hits += st.suffix_hits as u64;
                    self.total_copy_draft_tok += st.copy_draft_tok as u64;
                    if st.think_loop_guard_triggered {
                        self.total_loop_guard_triggers += 1;
                    }
                    self.lru_hit_rate = st.lru_hit_rate;
                    self.cpu_offload_rate = st.cpu_offload_rate;
                    self.dma_miss_rate = st.dma_miss_rate;
                    self.avg_cold_experts_per_layer = st.avg_cold_experts_per_layer;
                }
                if st.slot_id < self.slot_positions.len() {
                    self.slot_positions[st.slot_id] = st.prompt_tokens + st.completion_tokens;
                }
                self.last_reasoning_effort = Some(st.reasoning_effort);
            }
            Err(()) => {
                self.aborted_requests += 1;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineMetricsSnapshot {
    pub uptime_sec: f64,
    pub active_requests: usize,
    pub total_requests: u64,
    pub aborted_requests: u64,
    pub total_tokens_generated: u64,
    pub last_decode_tok_s: f64,
    pub last_prefill_tok_s: f64,
    pub last_ttft_ms: f64,
    pub last_dspark_avg_accept: f64,
    pub total_suffix_hits: u64,
    pub total_copy_draft_tok: u64,
    pub total_loop_guard_triggers: u64,
    pub lru_hit_rate: f64,
    pub cpu_offload_rate: f64,
    pub dma_miss_rate: f64,
    pub avg_cold_experts_per_layer: f64,
    pub numa_hugepage_experts: bool,
    pub lru_resident: usize,
    pub lru_capacity: usize,
    pub expert_slots_per_gpu: usize,
    pub kv_mode: String,
    pub kv_format: String,
    pub max_context: usize,
    pub native_max_context: usize,
    pub effective_yarn_factor: f64,
    pub parallel_slots: usize,
    pub slot_positions: Vec<usize>,
    pub slot_brains: Vec<Option<String>>,
    pub shadow_cache_entries: usize,
    pub shadow_cache_mib: f64,
    pub shadow_cache_max_mib: f64,
    pub shadow_spills: u64,
    pub shadow_hits: u64,
    pub shadow_evictions: u64,
    pub sys_prefix_cache_entries: usize,
    pub sys_prefix_cache_mib: f64,
    pub sys_prefix_cache_max_mib: f64,
    pub sys_prefix_spills: u64,
    pub sys_prefix_hits: u64,
    pub sys_prefix_evictions: u64,
    pub brain_dir: String,
    pub ablate_loaded: bool,
    pub ablate_name: Option<String>,
    pub focus_loaded: bool,
    pub focus_layers: usize,
    pub focus_default_scale: f32,
    /// PR #34 Pillar 1: True Continuous Batching (`B = 2..4`) live observability!
    pub cont_batch_enabled: bool,
    pub active_batch_size: usize,
    pub cont_batch_steps: u64,
    pub cont_batch_tokens: u64,
    pub interleaved_prefill_yields: u64,
    /// PR #35 Pillar 2: Graceful-restart `"VTKV0001"` `/dev/shm` warm-restore observability!
    pub state_restored_slots: usize,
    pub state_restored_tokens: usize,
    pub state_restore_ms: f64,
    /// PR #37: Hybrid Calibrated Lossless Tree Speculation (`TreeSpark` + Suffix δ) observability!
    pub tree_spec_enabled: bool,
    pub tree_spec_steps: u64,
    pub tree_spec_avg_nodes: f64,
    pub tree_spec_avg_accept: f64,
    /// PR #38: Exact Warm-Delta Inline CED + Per-Expert CPU/PCIe Split + Decode Jitter observability!
    pub warm_ced_skip_enabled: bool,
    pub warm_cpu_split_enabled: bool,
    pub warm_ced_inline_runs: u64,
    pub warm_ced_skipped_toks: u64,
    pub warm_cpu_split_experts: u64,
    pub decode_jitter_p50_us: f64,
    pub decode_jitter_p99_us: f64,
    pub decode_jitter_p99_p50: f64,
    /// Live in-flight prefill observability (lock-free `AtomicU64` counters updated per layer/chunk!).
    pub active_prefill_done: u64,
    pub active_prefill_total: u64,
    pub active_prefill_tok_s: f64,
    pub total_prefill_tokens: u64,
    /// PR #56: Live active/last resolved `reasoning_effort` label + DeepSeek-V4.1 budget (`0..=100`).
    pub last_reasoning_effort: String,
    pub last_reasoning_budget: u8,
    pub engram_ram_gib: f64,
    pub host_ram: HostRamInfo,
    pub gpus: Vec<GpuTelemetry>,
    pub zero_cuda: bool,
    pub engine_ready: bool,
}

impl EngineMetricsSnapshot {
    pub fn to_json(&self) -> String {
        let gpus_s: Vec<String> = self.gpus.iter().map(|g| g.to_json()).collect();
        let slots_s: Vec<String> = self.slot_positions.iter().map(|p| p.to_string()).collect();
        let brains_s: Vec<String> = self
            .slot_brains
            .iter()
            .map(|b| match b {
                Some(name) => json_quote(name),
                None => "null".to_string(),
            })
            .collect();
        let ab_name = match &self.ablate_name {
            Some(s) => json_quote(s),
            None => "null".to_string(),
        };
        format!(
            concat!(
                "{{\"uptime_sec\":{:.1},\"active_requests\":{},\"total_requests\":{},\"aborted_requests\":{},",
                "\"total_tokens_generated\":{},\"last_decode_tok_s\":{:.2},\"last_prefill_tok_s\":{:.2},",
                "\"last_ttft_ms\":{:.1},\"last_dspark_avg_accept\":{:.2},\"total_suffix_hits\":{},\"total_copy_draft_tok\":{},\"total_loop_guard_triggers\":{},",
                "\"lru_hit_rate\":{:.4},\"gpu_hit_rate\":{:.4},\"cpu_offload_rate\":{:.4},\"dma_miss_rate\":{:.4},\"avg_cold_experts_per_layer\":{:.2},\"numa_hugepage_experts\":{},\"lru_resident\":{},\"lru_capacity\":{},",
                "\"expert_slots_per_gpu\":{},\"kv_mode\":{},\"kv_format\":{},",
                "\"max_context\":{},\"native_max_context\":{},\"effective_yarn_factor\":{:.4},",
                "\"parallel_slots\":{},\"slot_positions\":[{}],\"slot_brains\":[{}],",
                "\"shadow_cache_entries\":{},\"shadow_cache_mib\":{:.2},\"shadow_cache_max_mib\":{:.1},",
                "\"shadow_spills\":{},\"shadow_hits\":{},\"shadow_evictions\":{},",
                "\"sys_prefix_cache_entries\":{},\"sys_prefix_cache_mib\":{:.2},\"sys_prefix_cache_max_mib\":{:.1},",
                "\"sys_prefix_spills\":{},\"sys_prefix_hits\":{},\"sys_prefix_evictions\":{},",
                "\"brain_dir\":{},\"ablate_loaded\":{},\"ablate_name\":{},\"focus_loaded\":{},\"focus_layers\":{},\"focus_default_scale\":{:.2},",
                "\"cont_batch_enabled\":{},\"active_batch_size\":{},\"cont_batch_steps\":{},\"cont_batch_tokens\":{},\"interleaved_prefill_yields\":{},",
                "\"state_restored_slots\":{},\"state_restored_tokens\":{},\"state_restore_ms\":{:.1},",
                "\"tree_spec_enabled\":{},\"tree_spec_steps\":{},\"tree_spec_avg_nodes\":{:.2},\"tree_spec_avg_accept\":{:.2},",
                "\"warm_ced_skip_enabled\":{},\"warm_cpu_split_enabled\":{},\"warm_ced_inline_runs\":{},\"warm_ced_skipped_toks\":{},\"warm_cpu_split_experts\":{},",
                "\"decode_jitter_p50_us\":{:.1},\"decode_jitter_p99_us\":{:.1},\"decode_jitter_p99_p50\":{:.3},",
                "\"active_prefill_done\":{},\"active_prefill_total\":{},\"active_prefill_tok_s\":{:.2},\"total_prefill_tokens\":{},",
                "\"last_reasoning_effort\":{},\"last_reasoning_budget\":{},",
                "\"engram_ram_gib\":{:.2},\"host_ram_total_gib\":{:.1},\"host_ram_available_gib\":{:.1},",
                "\"host_ram_free_gib\":{:.1},\"host_ram_cached_gib\":{:.1},",
                "\"gpus\":[{}],\"zero_cuda\":{},\"engine_ready\":{}}}"
            ),
            self.uptime_sec,
            self.active_requests,
            self.total_requests,
            self.aborted_requests,
            self.total_tokens_generated,
            self.last_decode_tok_s,
            self.last_prefill_tok_s,
            self.last_ttft_ms,
            self.last_dspark_avg_accept,
            self.total_suffix_hits,
            self.total_copy_draft_tok,
            self.total_loop_guard_triggers,
            self.lru_hit_rate,
            self.lru_hit_rate,
            self.cpu_offload_rate,
            self.dma_miss_rate,
            self.avg_cold_experts_per_layer,
            self.numa_hugepage_experts,
            self.lru_resident,
            self.lru_capacity,
            self.expert_slots_per_gpu,
            json_quote(&self.kv_mode),
            json_quote(&self.kv_format),
            self.max_context,
            self.native_max_context,
            self.effective_yarn_factor,
            self.parallel_slots,
            slots_s.join(","),
            brains_s.join(","),
            self.shadow_cache_entries,
            self.shadow_cache_mib,
            self.shadow_cache_max_mib,
            self.shadow_spills,
            self.shadow_hits,
            self.shadow_evictions,
            self.sys_prefix_cache_entries,
            self.sys_prefix_cache_mib,
            self.sys_prefix_cache_max_mib,
            self.sys_prefix_spills,
            self.sys_prefix_hits,
            self.sys_prefix_evictions,
            json_quote(&self.brain_dir),
            self.ablate_loaded,
            ab_name,
            self.focus_loaded,
            self.focus_layers,
            self.focus_default_scale,
            self.cont_batch_enabled,
            self.active_batch_size,
            self.cont_batch_steps,
            self.cont_batch_tokens,
            self.interleaved_prefill_yields,
            self.state_restored_slots,
            self.state_restored_tokens,
            self.state_restore_ms,
            self.tree_spec_enabled,
            self.tree_spec_steps,
            self.tree_spec_avg_nodes,
            self.tree_spec_avg_accept,
            self.warm_ced_skip_enabled,
            self.warm_cpu_split_enabled,
            self.warm_ced_inline_runs,
            self.warm_ced_skipped_toks,
            self.warm_cpu_split_experts,
            self.decode_jitter_p50_us,
            self.decode_jitter_p99_us,
            self.decode_jitter_p99_p50,
            self.active_prefill_done,
            self.active_prefill_total,
            self.active_prefill_tok_s,
            self.total_prefill_tokens,
            json_quote(&self.last_reasoning_effort),
            self.last_reasoning_budget,
            self.engram_ram_gib,
            self.host_ram.total_gib,
            self.host_ram.available_gib,
            self.host_ram.free_gib,
            self.host_ram.cached_gib,
            gpus_s.join(","),
            self.zero_cuda,
            self.engine_ready,
        )
    }
}
