//! Pure-Rust (`std`-only, ZERO CUDA, ZERO external crates) OpenAI + `dyatop` + WebUI HTTP/1.1 + SSE
//! Server powered by Dyalith's bare-metal Blackwell (`sm_120a`) `Sm120Qwen35Engine`.
//!
//! Endpoints:
//! - `GET  /`                     Embedded zero-CDN dark WebUI
//! - `GET  /health`               Liveness & Blackwell `sm_120a` engine metadata (`zero_cuda: true`, `kv_format`)
//! - `GET  /v1/models`            OpenAI model list with loaded GGUF model name & context length
//! - `POST /v1/chat/completions`  OpenAI Chat Completions (SSE streaming + non-streaming,
//!                                `reasoning_content`, zero-leak hold-back `tools` / `tool_calls`,
//!                                multi-turn prefix KV + DeltaNet caching, OpenAI `prediction`,
//!                                `SamDrafter`, `prompt_guard`)
//! - `POST /v1/completions`       OpenAI Legacy Completions (SSE streaming + non-streaming)
//! - `GET  /api/config`           Redacted `MayaConfig` JSON
//! - `GET  /api/metrics`          Non-blocking `dyatop`-compatible telemetry snapshot
//! - `GET  /api/recent_requests`  Ring buffer of recent requests (`dyatop`-compatible)

use std::collections::VecDeque;
use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use dyalith_config::maya_config::{json_quote, MayaConfig, ReasoningEffort, SamplingParams};
use dyalith_engine::dense_gqa_sm120_engine::Sm120DenseGqaEngine;
use dyalith_engine::ds4_engine::{ChatMessage, PromptInput, RECENT_REQUESTS_CAP};
use dyalith_engine::nvfp4_sm120_engine::Sm120Nvfp4Qwen35Engine;
use dyalith_engine::qwen35_sm120_engine::{
    Qwen35SpecStats, Sm120Qwen35Engine, Sm120StateSnapshot,
};
use dyalith_formats::dense_gqa_loader::{is_dense_gqa_arch, DenseGqaFamily};
use dyalith_formats::qwen35_loader::{detect_model_arch, DetectedModelArch};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;

use crate::prompt_guard::{
    evaluate_prompt_guard, prompt_guard_metrics, sanitize_for_log, DefaultPromptGuard,
};
use crate::server::{
    authenticate_request, install_graceful_shutdown_handlers, parse_chat_completion_req,
    parse_http_request, parse_legacy_completion_req, redacted_config_json, resolve_cors_origin,
    shutdown_requested, unix_ts, write_error, write_http_chunk, write_http_chunk_end,
    write_http_response, write_json, ActiveHttpConnGuard, DisconnectGuard, ACTIVE_HTTP_CONNS,
    MAX_CONCURRENT_HTTP_CONNS, REQ_COUNTER,
};
use crate::tool_stream_parser::{
    format_qwen35_chat_history_with_thinking, ParsedStreamEvent, ParsedToolCall, QwenChatMessage,
    ToolStreamParser,
};
use crate::webui::WEBUI_HTML;

/// Default host-RAM prefix cache budget for Blackwell (`2 GiB`; override via `DYALITH_SM120_PREFIX_CACHE_MB`).
const DEFAULT_SM120_PREFIX_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Format OpenAI `ChatMessage` turns + optional OpenAI `tools` JSON schemas into official Qwen3.5
/// ChatML (`# Tools <tools>...</tools>`, `<tool_response>`, `<think>`), returning:
/// `(full_prompt, root_end_byte, turn_prefix_end_byte)` where:
/// - `root_end_byte`: byte offset right after `<|im_start|>system\n...<|im_end|>\n` (for root pinning)
/// - `turn_prefix_end_byte`: byte offset right after `<|im_start|>assistant\n` before `<think>` (for multi-turn reuse)
pub fn format_qwen35_chat_prompt_with_tools(
    messages: &[ChatMessage],
    tools: &[String],
    enable_thinking: bool,
) -> (String, Option<usize>, Option<usize>) {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut q_msgs: Vec<QwenChatMessage> = Vec::with_capacity(messages.len());
    let mut seen_non_sys = false;
    for m in messages {
        let is_sys =
            m.role.eq_ignore_ascii_case("system") || m.role.eq_ignore_ascii_case("developer");
        if is_sys && !seen_non_sys {
            if !m.content.is_empty() {
                system_parts.push(m.content.as_str());
            }
            continue;
        }
        seen_non_sys = true;
        let role = if is_sys {
            "system".to_string()
        } else {
            m.role.clone()
        };
        let tool_calls = m
            .tool_calls
            .iter()
            .enumerate()
            .map(|(idx, tc)| ParsedToolCall {
                index: idx,
                id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            })
            .collect();
        q_msgs.push(QwenChatMessage {
            role,
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone(),
            tool_calls,
        });
    }
    let system_joined = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };
    let (prompt, root_end_byte) = format_qwen35_chat_history_with_thinking(
        system_joined.as_deref(),
        tools,
        &q_msgs,
        enable_thinking,
    );
    let think_suffix = if enable_thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    };
    let turn_prefix_end_byte = prompt
        .strip_suffix(think_suffix)
        .map(|prefix| prefix.len())
        .filter(|&len| len > 0);
    (prompt, root_end_byte, turn_prefix_end_byte)
}

/// Format OpenAI `ChatMessage` turns into Qwen3.5 ChatML (`<|im_start|>role\n...<|im_end|>\n`).
pub fn format_qwen35_chat_prompt(messages: &[ChatMessage], enable_thinking: bool) -> String {
    format_qwen35_chat_prompt_with_tools(messages, &[], enable_thinking).0
}

/// Chat prompt template family served by Blackwell `Sm120Server`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sm120PromptFamily {
    Qwen35,
    Qwen3,
    Qwen2,
    Llama3,
    Mistral,
}

impl Sm120PromptFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen35 => "qwen35",
            Self::Qwen3 => "qwen3",
            Self::Qwen2 => "qwen2",
            Self::Llama3 => "llama3",
            Self::Mistral => "mistral",
        }
    }
}

/// Format OpenAI `ChatMessage` turns + optional `tools` schemas for ANY Blackwell `sm_120a` model family:
/// returns `(full_prompt, root_end_byte, turn_prefix_end_byte, start_in_think)`.
pub fn format_sm120_chat_prompt(
    family: Sm120PromptFamily,
    messages: &[ChatMessage],
    tools: &[String],
    enable_thinking: bool,
) -> (String, Option<usize>, Option<usize>, bool) {
    match family {
        Sm120PromptFamily::Qwen35 | Sm120PromptFamily::Qwen3 => {
            let (prompt, root_end, turn_end) =
                format_qwen35_chat_prompt_with_tools(messages, tools, enable_thinking);
            (prompt, root_end, turn_end, enable_thinking)
        }
        Sm120PromptFamily::Qwen2 => {
            let (mut prompt, root_end, _) =
                format_qwen35_chat_prompt_with_tools(messages, tools, false);
            if let Some(stripped) = prompt.strip_suffix("<think>\n\n</think>\n\n") {
                prompt = stripped.to_string();
            }
            let turn_end = prompt
                .strip_suffix("<|im_start|>assistant\n")
                .map(|p| p.len())
                .filter(|&len| len > 0);
            (prompt, root_end, turn_end, false)
        }
        Sm120PromptFamily::Llama3 => {
            let mut out = String::from("<|begin_of_text|>");
            let mut sys_parts: Vec<&str> = Vec::new();
            let mut rest: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
            let mut seen_non_sys = false;
            for m in messages {
                let is_sys = m.role.eq_ignore_ascii_case("system")
                    || m.role.eq_ignore_ascii_case("developer");
                if is_sys && !seen_non_sys {
                    if !m.content.is_empty() {
                        sys_parts.push(m.content.as_str());
                    }
                } else {
                    seen_non_sys = true;
                    rest.push(m);
                }
            }
            let mut root_end = None;
            if !sys_parts.is_empty() || !tools.is_empty() {
                out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
                if !sys_parts.is_empty() {
                    out.push_str(&sys_parts.join("\n\n"));
                }
                if !tools.is_empty() {
                    if !sys_parts.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str("Available tools:\n");
                    for t in tools {
                        out.push_str(t);
                        out.push('\n');
                    }
                }
                out.push_str("<|eot_id|>");
                root_end = Some(out.len());
            }
            for m in rest {
                let role = if m.role.eq_ignore_ascii_case("developer") {
                    "system"
                } else {
                    m.role.as_str()
                };
                out.push_str("<|start_header_id|>");
                out.push_str(role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            let turn_end = if out.len() > "<|begin_of_text|>".len() {
                Some(out.len())
            } else {
                None
            };
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            (out, root_end, turn_end, false)
        }
        Sm120PromptFamily::Mistral => {
            let mut out = String::from("<s>");
            let mut sys_parts: Vec<&str> = Vec::new();
            let mut turns: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
            for m in messages {
                let is_sys = m.role.eq_ignore_ascii_case("system")
                    || m.role.eq_ignore_ascii_case("developer");
                if is_sys && turns.is_empty() {
                    if !m.content.is_empty() {
                        sys_parts.push(m.content.as_str());
                    }
                } else {
                    turns.push(m);
                }
            }
            let mut sys_prefix = sys_parts.join("\n\n");
            if !tools.is_empty() {
                if !sys_prefix.is_empty() {
                    sys_prefix.push_str("\n\n");
                }
                sys_prefix.push_str("[AVAILABLE_TOOLS] [");
                sys_prefix.push_str(&tools.join(","));
                sys_prefix.push_str("] [/AVAILABLE_TOOLS]");
            }
            let mut first_user = true;
            let mut last_turn_end = None;
            for m in turns {
                if m.role.eq_ignore_ascii_case("assistant") {
                    out.push_str(&m.content);
                    out.push_str("</s>");
                    last_turn_end = Some(out.len());
                } else {
                    out.push_str("[INST] ");
                    if first_user && !sys_prefix.is_empty() {
                        out.push_str(&sys_prefix);
                        out.push_str("\n\n");
                    }
                    first_user = false;
                    out.push_str(&m.content);
                    out.push_str(" [/INST]");
                }
            }
            if first_user && !sys_prefix.is_empty() {
                out.push_str("[INST] ");
                out.push_str(&sys_prefix);
                out.push_str(" [/INST]");
            }
            (out, None, last_turn_end, false)
        }
    }
}

/// Derive a clean OpenAI model identifier from a `.gguf` file path or SafeTensors directory path.
pub fn model_id_from_gguf_path(path: &Path) -> String {
    if let Some(name) = path.file_name().and_then(|s| s.to_str()).filter(|s| !s.is_empty()) {
        if let Some(stem) = name.strip_suffix(".gguf").or_else(|| name.strip_suffix(".GGUF")) {
            if !stem.is_empty() {
                return stem.to_string();
            }
        }
        return name.to_string();
    }
    "dyalith-sm120".to_string()
}

fn format_tool_call_json(tc: &ParsedToolCall, include_index: bool) -> String {
    if include_index {
        format!(
            "{{\"index\":{},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            tc.index,
            json_quote(&tc.id),
            json_quote(&tc.name),
            json_quote(&tc.arguments),
        )
    } else {
        format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_quote(&tc.id),
            json_quote(&tc.name),
            json_quote(&tc.arguments),
        )
    }
}

struct Sm120PrefixEntry {
    tenant_id: u64,
    tokens: Vec<u32>,
    snap: Arc<Sm120StateSnapshot>,
    pinned: bool,
    last_tick: u64,
}

/// Tenant-isolated host-RAM prefix checkpoint cache for Blackwell hybrid DeltaNet + GQA KV states.
/// Pins shared `system + tools` roots and LRU-caches multi-turn conversation prefixes so Turn `N+1`
/// skips re-prefilling prior context in ~2 ms PCIe Gen5 DMA restore.
struct Sm120PrefixCache {
    entries: Vec<Sm120PrefixEntry>,
    max_bytes: usize,
    tick: u64,
    hits: u64,
    reused_tokens_total: u64,
}

impl Sm120PrefixCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_bytes,
            tick: 0,
            hits: 0,
            reused_tokens_total: 0,
        }
    }

    fn from_env() -> Self {
        let bytes = std::env::var("DYALITH_SM120_PREFIX_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1024 * 1024))
            .unwrap_or(DEFAULT_SM120_PREFIX_CACHE_BYTES);
        Self::new(bytes)
    }

    fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    fn total_bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snap.byte_size()).sum()
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn has_exact(&self, tenant_id: u64, tokens: &[u32]) -> bool {
        self.entries
            .iter()
            .any(|e| e.tenant_id == tenant_id && e.tokens == tokens)
    }

    /// Find the longest cached exact prefix strictly shorter than `prompt_tokens.len()`.
    fn match_longest(
        &mut self,
        tenant_id: u64,
        prompt_tokens: &[u32],
    ) -> Option<(usize, Arc<Sm120StateSnapshot>)> {
        if !self.enabled() {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.entries.iter().enumerate() {
            if e.tenant_id != tenant_id {
                continue;
            }
            let n = e.tokens.len();
            if n > best_len && n < prompt_tokens.len() && prompt_tokens[..n] == e.tokens[..] {
                best_len = n;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            self.tick += 1;
            self.entries[i].last_tick = self.tick;
            self.hits += 1;
            self.reused_tokens_total += best_len as u64;
            return Some((best_len, Arc::clone(&self.entries[i].snap)));
        }
        None
    }

    fn insert(
        &mut self,
        tenant_id: u64,
        tokens: Vec<u32>,
        snap: Arc<Sm120StateSnapshot>,
        pinned: bool,
    ) {
        if !self.enabled() || tokens.is_empty() {
            return;
        }
        let snap_bytes = snap.byte_size();
        if snap_bytes > self.max_bytes {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.tenant_id == tenant_id && e.tokens == tokens)
        {
            existing.snap = snap;
            existing.pinned |= pinned;
            existing.last_tick = self.tick;
            return;
        }
        self.entries.push(Sm120PrefixEntry {
            tenant_id,
            tokens,
            snap,
            pinned,
            last_tick: self.tick,
        });
        while self.total_bytes() > self.max_bytes && self.entries.len() > 1 {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_tick)
                .map(|(i, _)| i)
                .or_else(|| {
                    self.entries
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, e)| e.last_tick)
                        .map(|(i, _)| i)
                });
            match victim {
                Some(i) => {
                    self.entries.remove(i);
                }
                None => break,
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Sm120RecentReq {
    req_id: u64,
    prompt_tokens: usize,
    prefix_reuse: usize,
    prefill_tok_s: f64,
    ttft_ms: f64,
    gen_tok: usize,
    decode_tok_s: f64,
    spec_accept: f64,
    suffix_steps: usize,
    reasoning_effort: String,
    temp: f32,
    status: String,
}

impl Sm120RecentReq {
    fn to_json(&self) -> String {
        let prefill_tok = self.prompt_tokens.saturating_sub(self.prefix_reuse);
        format!(
            "{{\"req_id\":{},\"slot\":0,\"ctx_pos\":{},\"prompt_tokens\":{},\"prefix_reuse\":{},\"prefill_tok\":{},\"prefill_tok_s\":{:.2},\"ttft_ms\":{:.2},\"gen_tok\":{},\"think_tok\":0,\"decode_tok_s\":{:.2},\"dspark_accept\":{:.2},\"suffix_hits\":{},\"copy_draft_tok\":0,\"coupled\":false,\"reasoning_effort\":{},\"reasoning_budget\":0,\"gpu_hit\":1.0,\"cold_per_l\":0.0,\"temp\":{:.2},\"status\":{}}}",
            self.req_id,
            self.prompt_tokens + self.gen_tok,
            self.prompt_tokens,
            self.prefix_reuse,
            prefill_tok,
            self.prefill_tok_s,
            self.ttft_ms,
            self.gen_tok,
            self.decode_tok_s,
            self.spec_accept,
            self.suffix_steps,
            json_quote(&self.reasoning_effort),
            self.temp,
            json_quote(&self.status),
        )
    }
}

struct Sm120MetricsState {
    started_at: Instant,
    active_requests: AtomicU64,
    queued_requests: AtomicU64,
    total_requests: AtomicU64,
    aborted_requests: AtomicU64,
    total_tokens_generated: AtomicU64,
    total_prefill_tokens: AtomicU64,
    total_spec_steps: AtomicU64,
    total_tool_calls: AtomicU64,
    sys_prefix_hits: AtomicU64,
    prefix_tokens_reused: AtomicU64,
    prefix_cache_entries: AtomicU64,
    prefix_cache_bytes: AtomicU64,
    last_stats: Mutex<LastStats>,
    recent: Mutex<VecDeque<Sm120RecentReq>>,
}

#[derive(Default)]
struct LastStats {
    last_decode_tok_s: f64,
    last_prefill_tok_s: f64,
    last_ttft_ms: f64,
    last_prompt_tokens: usize,
    last_completion_tokens: usize,
    last_spec_accept: f64,
    last_reasoning_effort: String,
}

enum Sm120StreamMsg {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCall(ParsedToolCall),
    Done {
        finish_reason: String,
        reasoning_text: String,
        content_text: String,
        tool_calls: Vec<ParsedToolCall>,
        stats: Qwen35SpecStats,
        prefix_reused: usize,
    },
    Error(String),
}

struct Sm120Job {
    req_id: u64,
    tenant_id: u64,
    prompt_text: String,
    root_end_byte: Option<usize>,
    turn_prefix_end_byte: Option<usize>,
    parse_tools: bool,
    sampling: SamplingParams,
    use_spec: bool,
    start_in_think: bool,
    reasoning_effort_label: String,
    prediction_text: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<Sm120StreamMsg>,
}

struct Sm120ServerState {
    cfg: MayaConfig,
    model_id: String,
    arch_label: String,
    engine_kind: String,
    prompt_family: Sm120PromptFamily,
    kv_format_label: String,
    max_seq: usize,
    total_weight_bytes: usize,
    ops_per_tok: usize,
    metrics: Arc<Sm120MetricsState>,
    job_tx: Mutex<mpsc::Sender<Sm120Job>>,
}

impl Sm120ServerState {
    fn format_models_json(&self) -> String {
        let created = unix_ts();
        format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"dyalith\",\"arch\":\"sm_120a\",\"max_context\":{},\"native_max_context\":{},\"context_length\":{},\"max_model_len\":{}}}]}}",
            json_quote(&self.model_id),
            created,
            self.max_seq,
            self.max_seq,
            self.max_seq,
            self.max_seq,
        )
    }

    fn format_metrics_json(&self) -> String {
        let m = &self.metrics;
        let uptime = m.started_at.elapsed().as_secs_f64();
        let active = m.active_requests.load(Ordering::Relaxed);
        let queued = m.queued_requests.load(Ordering::Relaxed);
        let total_req = m.total_requests.load(Ordering::Relaxed);
        let aborted = m.aborted_requests.load(Ordering::Relaxed);
        let total_gen = m.total_tokens_generated.load(Ordering::Relaxed);
        let total_pf = m.total_prefill_tokens.load(Ordering::Relaxed);
        let spec_steps = m.total_spec_steps.load(Ordering::Relaxed);
        let tool_calls = m.total_tool_calls.load(Ordering::Relaxed);
        let prefix_hits = m.sys_prefix_hits.load(Ordering::Relaxed);
        let prefix_reused = m.prefix_tokens_reused.load(Ordering::Relaxed);
        let prefix_entries = m.prefix_cache_entries.load(Ordering::Relaxed);
        let prefix_bytes = m.prefix_cache_bytes.load(Ordering::Relaxed);
        let ls = m.last_stats.lock().unwrap();
        let (pg_flagged, pg_blocked) = prompt_guard_metrics();
        format!(
            "{{\"uptime_sec\":{:.1},\"active_requests\":{},\"queued_requests\":{},\"active_batch_size\":{},\"total_requests\":{},\"requests_total\":{},\"aborted_requests\":{},\"total_tokens_generated\":{},\"last_decode_tok_s\":{:.2},\"last_prefill_tok_s\":{:.2},\"last_ttft_ms\":{:.2},\"last_prompt_tokens\":{},\"last_completion_tokens\":{},\"active_prefill_done\":0,\"active_prefill_total\":0,\"active_prefill_tok_s\":0.0,\"total_prefill_tokens\":{},\"last_reasoning_effort\":{},\"last_reasoning_budget\":0,\"last_dspark_avg_accept\":{:.2},\"total_suffix_hits\":{},\"total_tool_calls\":{},\"tool_calls_total\":{},\"total_loop_guard_triggers\":0,\"gpu_hit_rate\":1.0,\"avg_cold_experts_per_layer\":0.0,\"lru_resident\":1,\"lru_capacity\":1,\"slot_positions\":[0],\"cont_batch_steps\":0,\"tree_spec_steps\":{},\"tree_spec_avg_nodes\":0.0,\"tree_spec_avg_accept\":{:.2},\"warm_ced_inline_runs\":0,\"warm_ced_skipped_toks\":0,\"decode_jitter_p50_us\":0.0,\"decode_jitter_p99_us\":0.0,\"engram_ram_gib\":0.0,\"sys_prefix_hits\":{},\"prefix_cache_hits\":{},\"prefix_tokens_reused\":{},\"cached_tokens_total\":{},\"prefix_cache_entries\":{},\"prefix_cache_bytes\":{},\"kv_mode\":\"resident\",\"kv_format\":{},\"max_context\":{},\"max_seq\":{},\"engine\":\"dyalith-sm120\",\"model\":{},\"arch\":\"sm_120a\",\"tp\":1,\"allreduce\":\"none(tp1)\",\"gpu\":{},\"engine_ready\":true,\"zero_cuda\":true,\"weight_bytes\":{},\"ops_per_tok\":{},\"prompt_guard_mode\":{},\"prompt_guard_flagged\":{},\"prompt_guard_blocked\":{}}}",
            uptime,
            active,
            queued,
            if active > 0 { 1 } else { 0 },
            total_req,
            total_req,
            aborted,
            total_gen,
            ls.last_decode_tok_s,
            ls.last_prefill_tok_s,
            ls.last_ttft_ms,
            ls.last_prompt_tokens,
            ls.last_completion_tokens,
            total_pf,
            json_quote(if ls.last_reasoning_effort.is_empty() { "none" } else { &ls.last_reasoning_effort }),
            ls.last_spec_accept,
            spec_steps,
            tool_calls,
            tool_calls,
            spec_steps,
            ls.last_spec_accept,
            prefix_hits,
            prefix_hits,
            prefix_reused,
            prefix_reused,
            prefix_entries,
            prefix_bytes,
            json_quote(&self.kv_format_label),
            self.max_seq,
            self.max_seq,
            json_quote(&self.model_id),
            json_quote(&self.arch_label),
            self.total_weight_bytes,
            self.ops_per_tok,
            json_quote(self.cfg.prompt_guard.as_str()),
            pg_flagged,
            pg_blocked,
        )
    }

    fn format_health_json(&self) -> String {
        let uptime = self.metrics.started_at.elapsed().as_secs_f64();
        let queued = self.metrics.queued_requests.load(Ordering::Relaxed);
        format!(
            "{{\"status\":\"ok\",\"engine\":\"dyalith-sm120\",\"engine_kind\":{},\"model_family\":{},\"arch\":\"sm_120a\",\"gpu\":{},\"model\":{},\"tp\":1,\"allreduce\":\"none(tp1)\",\"engine_ready\":true,\"zero_cuda\":true,\"gpus\":1,\"max_context\":{},\"max_seq\":{},\"native_max_context\":{},\"kv_mode\":\"resident\",\"kv_format\":{},\"tools\":true,\"prefix_cache\":true,\"queued_requests\":{},\"uptime_sec\":{:.1}}}",
            json_quote(&self.engine_kind),
            json_quote(self.prompt_family.as_str()),
            json_quote(&self.arch_label),
            json_quote(&self.model_id),
            self.max_seq,
            self.max_seq,
            self.max_seq,
            json_quote(&self.kv_format_label),
            queued,
            uptime,
        )
    }
}

fn format_sm120_timings(st: &Qwen35SpecStats, prefix_reused: usize) -> String {
    format!(
        "{{\"prompt_n\":{},\"prefix_reused_n\":{},\"prompt_ms\":{:.2},\"prompt_per_second\":{:.2},\"predicted_n\":{},\"predicted_ms\":{:.2},\"predicted_per_second\":{:.2},\"ttft_ms\":{:.2},\"m1_steps\":{},\"spec_m16_steps\":{},\"spec_m32_steps\":{},\"rollbacks\":{},\"mean_tokens_per_step\":{:.2}}}",
        st.prompt_tokens,
        prefix_reused,
        st.prefill_ms,
        st.prefill_tok_s,
        st.generated_tokens,
        st.decode_ms,
        st.decode_tok_s,
        st.prefill_ms,
        st.m1_steps,
        st.spec_m16_steps,
        st.spec_m32_steps,
        st.rollbacks,
        st.mean_tokens_per_step,
    )
}

#[allow(clippy::too_many_arguments)]
fn format_sm120_chat_sse(
    id: &str,
    created: u64,
    model_id: &str,
    reasoning_delta: Option<&str>,
    content_delta: Option<&str>,
    tool_call_delta: Option<&ParsedToolCall>,
    finish_reason: Option<&str>,
    stats: Option<(&Qwen35SpecStats, usize)>,
) -> String {
    let mut delta_fields = Vec::new();
    if let Some(r) = reasoning_delta {
        delta_fields.push(format!("\"reasoning_content\":{}", json_quote(r)));
    }
    if let Some(c) = content_delta {
        delta_fields.push(format!("\"content\":{}", json_quote(c)));
    }
    if let Some(tc) = tool_call_delta {
        delta_fields.push(format!("\"tool_calls\":[{}]", format_tool_call_json(tc, true)));
    }
    let fr = match finish_reason {
        Some(f) => json_quote(f),
        None => "null".to_string(),
    };
    let extra = match stats {
        Some((st, prefix_reused)) => format!(
            ",\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\"timings\":{}",
            st.prompt_tokens,
            st.generated_tokens,
            st.prompt_tokens + st.generated_tokens,
            prefix_reused,
            format_sm120_timings(st, prefix_reused),
        ),
        None => String::new(),
    };
    format!(
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{}}},\"finish_reason\":{}}}]{}}}\n\n",
        json_quote(id),
        created,
        json_quote(model_id),
        delta_fields.join(","),
        fr,
        extra,
    )
}

fn handle_sm120_connection(mut stream: TcpStream, state: Arc<Sm120ServerState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let req = match parse_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            write_error(&mut stream, 400, "Bad Request", "*", &e);
            return;
        }
    };

    let cfg = &state.cfg;
    let cors = resolve_cors_origin(cfg, &req).to_string();

    if req.method == "OPTIONS" {
        write_http_response(&mut stream, 204, "No Content", "text/plain", &cors, b"");
        return;
    }

    if req.method == "GET" && req.path == "/" {
        write_http_response(&mut stream, 200, "OK", "text/html; charset=utf-8", &cors, WEBUI_HTML.as_bytes());
        return;
    }
    if req.method == "GET" && req.path == "/health" {
        write_json(&mut stream, 200, "OK", &cors, &state.format_health_json());
        return;
    }
    if req.method == "GET" && req.path == "/api/metrics" {
        write_json(&mut stream, 200, "OK", &cors, &state.format_metrics_json());
        return;
    }

    let Some(auth) = authenticate_request(cfg, &req) else {
        write_error(&mut stream, 401, "Unauthorized", &cors, "missing or invalid Bearer API key");
        return;
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => {
            write_json(&mut stream, 200, "OK", &cors, &state.format_models_json());
        }
        ("GET", "/api/config") => {
            write_json(&mut stream, 200, "OK", &cors, &redacted_config_json(cfg));
        }
        ("GET", "/api/recent_requests") => {
            let rec = state.metrics.recent.lock().unwrap();
            let items: Vec<String> = rec.iter().map(Sm120RecentReq::to_json).collect();
            let body = format!(
                "{{\"count\":{},\"capacity\":{},\"requests\":[{}]}}",
                items.len(),
                RECENT_REQUESTS_CAP,
                items.join(","),
            );
            write_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("POST", "/v1/chat/completions") => {
            let (gen_req, is_stream) = match parse_chat_completion_req(&req.body, cfg) {
                Ok(pair) => pair,
                Err(e) => {
                    write_error(&mut stream, 400, "Bad Request", &cors, &e);
                    return;
                }
            };
            let PromptInput::ChatMessages(ref msgs) = gen_req.input else {
                write_error(&mut stream, 400, "Bad Request", &cors, "expected messages array");
                return;
            };
            if !cfg.allow_mid_conversation_system && !auth.explicit_admin_key {
                let mut seen_non_sys = false;
                for m in msgs {
                    let is_sys = m.role.eq_ignore_ascii_case("system")
                        || m.role.eq_ignore_ascii_case("developer");
                    if is_sys && seen_non_sys {
                        write_error(
                            &mut stream,
                            403,
                            "Forbidden",
                            &cors,
                            "mid-conversation 'system'/'developer' role is disabled",
                        );
                        return;
                    }
                    if !is_sys {
                        seen_non_sys = true;
                    }
                }
            }
            let guard = DefaultPromptGuard;
            if let Err(e) = evaluate_prompt_guard(cfg.prompt_guard, auth.tenant_id, msgs, &guard) {
                write_error(&mut stream, 400, "Bad Request", &cors, &e);
                return;
            }

            let enable_thinking = !matches!(gen_req.reasoning_effort, ReasoningEffort::None);
            let (prompt_text, root_end_byte, turn_prefix_end_byte, start_in_think) =
                format_sm120_chat_prompt(state.prompt_family, msgs, &gen_req.tools, enable_thinking);
            let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            let id = format!("chatcmpl-sm120-{req_seq}");
            let created = unix_ts();
            let use_spec = gen_req.use_dspark.unwrap_or(cfg.use_dspark);
            let (tx, rx) = mpsc::channel();
            let cancel = Arc::clone(&gen_req.cancel);
            let job = Sm120Job {
                req_id: req_seq,
                tenant_id: auth.tenant_id,
                prompt_text,
                root_end_byte,
                turn_prefix_end_byte,
                parse_tools: true,
                sampling: gen_req.sampling,
                use_spec,
                start_in_think,
                reasoning_effort_label: match gen_req.reasoning_effort {
                    ReasoningEffort::None => "none".to_string(),
                    ReasoningEffort::Low => "low".to_string(),
                    ReasoningEffort::Medium => "medium".to_string(),
                    ReasoningEffort::High => "high".to_string(),
                    ReasoningEffort::Max => "max".to_string(),
                    ReasoningEffort::Custom(n) => n.to_string(),
                },
                prediction_text: gen_req.prediction_text,
                cancel: Arc::clone(&cancel),
                tx,
            };
            state.metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
            if state.job_tx.lock().unwrap().send(job).is_err() {
                state.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                write_error(&mut stream, 503, "Service Unavailable", &cors, "GPU worker shut down");
                return;
            }

            let mut disc_guard = DisconnectGuard::spawn(&stream, Arc::clone(&cancel));
            if !is_stream {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::ReasoningDelta(_)
                        | Sm120StreamMsg::ContentDelta(_)
                        | Sm120StreamMsg::ToolCall(_) => {}
                        Sm120StreamMsg::Done {
                            finish_reason,
                            reasoning_text,
                            content_text,
                            tool_calls,
                            stats,
                            prefix_reused,
                        } => {
                            disc_guard.disarm();
                            let rc_field = if reasoning_text.is_empty() {
                                String::new()
                            } else {
                                format!(",\"reasoning_content\":{}", json_quote(&reasoning_text))
                            };
                            let tc_field = if tool_calls.is_empty() {
                                String::new()
                            } else {
                                let arr: Vec<String> = tool_calls
                                    .iter()
                                    .map(|tc| format_tool_call_json(tc, false))
                                    .collect();
                                format!(",\"tool_calls\":[{}]", arr.join(","))
                            };
                            let content_json = if content_text.trim().is_empty() && !tool_calls.is_empty() {
                                "null".to_string()
                            } else {
                                json_quote(&content_text)
                            };
                            let body = format!(
                                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\"timings\":{}}}",
                                json_quote(&id),
                                created,
                                json_quote(&state.model_id),
                                content_json,
                                rc_field,
                                tc_field,
                                json_quote(&finish_reason),
                                stats.prompt_tokens,
                                stats.generated_tokens,
                                stats.prompt_tokens + stats.generated_tokens,
                                prefix_reused,
                                format_sm120_timings(&stats, prefix_reused),
                            );
                            write_json(&mut stream, 200, "OK", &cors, &body);
                            return;
                        }
                        Sm120StreamMsg::Error(e) => {
                            disc_guard.disarm();
                            write_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                            return;
                        }
                    }
                }
                disc_guard.disarm();
                write_error(&mut stream, 500, "Internal Server Error", &cors, "worker dropped response");
            } else {
                let sse_hdr = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: text/event-stream; charset=utf-8\r\n\
                     Transfer-Encoding: chunked\r\n\
                     Cache-Control: no-cache\r\n\
                     X-Accel-Buffering: no\r\n\
                     Access-Control-Allow-Origin: {cors}\r\n\
                     Connection: close\r\n\r\n"
                );
                if stream.write_all(sse_hdr.as_bytes()).is_err() || stream.flush().is_err() {
                    cancel.store(true, Ordering::Relaxed);
                    disc_guard.disarm();
                    return;
                }
                let role_line = format!(
                    "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
                    json_quote(&id),
                    created,
                    json_quote(&state.model_id),
                );
                if write_http_chunk(&mut stream, role_line.as_bytes()).is_err() || stream.flush().is_err() {
                    cancel.store(true, Ordering::Relaxed);
                    disc_guard.disarm();
                    return;
                }
                let disarm_sig = disc_guard.disarm_signal();
                let mut sent_eof = false;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::ReasoningDelta(text) => {
                            let line = format_sm120_chat_sse(
                                &id,
                                created,
                                &state.model_id,
                                Some(&text),
                                None,
                                None,
                                None,
                                None,
                            );
                            if write_http_chunk(&mut stream, line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Sm120StreamMsg::ContentDelta(text) => {
                            let line = format_sm120_chat_sse(
                                &id,
                                created,
                                &state.model_id,
                                None,
                                Some(&text),
                                None,
                                None,
                                None,
                            );
                            if write_http_chunk(&mut stream, line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Sm120StreamMsg::ToolCall(tc) => {
                            let line = format_sm120_chat_sse(
                                &id,
                                created,
                                &state.model_id,
                                None,
                                None,
                                Some(&tc),
                                None,
                                None,
                            );
                            if write_http_chunk(&mut stream, line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Sm120StreamMsg::Done {
                            finish_reason,
                            stats,
                            prefix_reused,
                            ..
                        } => {
                            DisconnectGuard::signal_disarm(&disarm_sig);
                            let line = format_sm120_chat_sse(
                                &id,
                                created,
                                &state.model_id,
                                None,
                                None,
                                None,
                                Some(&finish_reason),
                                Some((&stats, prefix_reused)),
                            );
                            let _ = write_http_chunk(&mut stream, line.as_bytes());
                            let _ = write_http_chunk(&mut stream, b"data: [DONE]\n\n");
                            let _ = write_http_chunk_end(&mut stream);
                            sent_eof = true;
                            break;
                        }
                        Sm120StreamMsg::Error(e) => {
                            DisconnectGuard::signal_disarm(&disarm_sig);
                            let line = format!("data: {{\"error\":{{\"message\":{}}}}}\n\n", json_quote(&e));
                            let _ = write_http_chunk(&mut stream, line.as_bytes());
                            let _ = write_http_chunk(&mut stream, b"data: [DONE]\n\n");
                            let _ = write_http_chunk_end(&mut stream);
                            sent_eof = true;
                            break;
                        }
                    }
                }
                disc_guard.disarm();
                if !sent_eof {
                    let _ = write_http_chunk(&mut stream, b"data: [DONE]\n\n");
                    let _ = write_http_chunk_end(&mut stream);
                }
            }
        }
        ("POST", "/v1/completions") => {
            if !cfg.allow_raw_completions && !auth.explicit_admin_key {
                write_error(
                    &mut stream,
                    403,
                    "Forbidden",
                    &cors,
                    "POST /v1/completions is disabled (set allow_raw_completions=true or use admin_api_key)",
                );
                return;
            }
            let (gen_req, is_stream) = match parse_legacy_completion_req(&req.body, cfg) {
                Ok(pair) => pair,
                Err(e) => {
                    write_error(&mut stream, 400, "Bad Request", &cors, &e);
                    return;
                }
            };
            let PromptInput::RawPrompt(prompt_text) = gen_req.input else {
                write_error(&mut stream, 400, "Bad Request", &cors, "expected raw prompt");
                return;
            };
            let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            let id = format!("cmpl-sm120-{req_seq}");
            let created = unix_ts();
            let use_spec = gen_req.use_dspark.unwrap_or(cfg.use_dspark);
            let (tx, rx) = mpsc::channel();
            let cancel = Arc::clone(&gen_req.cancel);
            let job = Sm120Job {
                req_id: req_seq,
                tenant_id: auth.tenant_id,
                prompt_text,
                root_end_byte: None,
                turn_prefix_end_byte: None,
                parse_tools: false,
                sampling: gen_req.sampling,
                use_spec,
                start_in_think: false,
                reasoning_effort_label: "none".to_string(),
                prediction_text: None,
                cancel: Arc::clone(&cancel),
                tx,
            };
            state.metrics.queued_requests.fetch_add(1, Ordering::Relaxed);
            if state.job_tx.lock().unwrap().send(job).is_err() {
                state.metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
                write_error(&mut stream, 503, "Service Unavailable", &cors, "GPU worker shut down");
                return;
            }

            let mut disc_guard = DisconnectGuard::spawn(&stream, Arc::clone(&cancel));
            if !is_stream {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::ReasoningDelta(_)
                        | Sm120StreamMsg::ContentDelta(_)
                        | Sm120StreamMsg::ToolCall(_) => {}
                        Sm120StreamMsg::Done {
                            finish_reason,
                            content_text,
                            stats,
                            prefix_reused,
                            ..
                        } => {
                            disc_guard.disarm();
                            let body = format!(
                                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{}}}",
                                json_quote(&id),
                                created,
                                json_quote(&state.model_id),
                                json_quote(&content_text),
                                json_quote(&finish_reason),
                                stats.prompt_tokens,
                                stats.generated_tokens,
                                stats.prompt_tokens + stats.generated_tokens,
                                format_sm120_timings(&stats, prefix_reused),
                            );
                            write_json(&mut stream, 200, "OK", &cors, &body);
                            return;
                        }
                        Sm120StreamMsg::Error(e) => {
                            disc_guard.disarm();
                            write_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                            return;
                        }
                    }
                }
                disc_guard.disarm();
            } else {
                let sse_hdr = format!(
                    "HTTP/1.1 200 OK\r\n\
                     Content-Type: text/event-stream; charset=utf-8\r\n\
                     Transfer-Encoding: chunked\r\n\
                     Cache-Control: no-cache\r\n\
                     X-Accel-Buffering: no\r\n\
                     Access-Control-Allow-Origin: {cors}\r\n\
                     Connection: close\r\n\r\n"
                );
                if stream.write_all(sse_hdr.as_bytes()).is_err() || stream.flush().is_err() {
                    cancel.store(true, Ordering::Relaxed);
                    disc_guard.disarm();
                    return;
                }
                let disarm_sig = disc_guard.disarm_signal();
                let mut sent_eof = false;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::ContentDelta(text) | Sm120StreamMsg::ReasoningDelta(text) => {
                            let line = format!(
                                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}\n\n",
                                json_quote(&id),
                                created,
                                json_quote(&state.model_id),
                                json_quote(&text),
                            );
                            if write_http_chunk(&mut stream, line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Sm120StreamMsg::ToolCall(_) => {}
                        Sm120StreamMsg::Done {
                            finish_reason,
                            stats,
                            prefix_reused,
                            ..
                        } => {
                            DisconnectGuard::signal_disarm(&disarm_sig);
                            let line = format!(
                                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}],\"timings\":{}}}\n\n",
                                json_quote(&id),
                                created,
                                json_quote(&state.model_id),
                                json_quote(&finish_reason),
                                format_sm120_timings(&stats, prefix_reused),
                            );
                            let _ = write_http_chunk(&mut stream, line.as_bytes());
                            let _ = write_http_chunk(&mut stream, b"data: [DONE]\n\n");
                            let _ = write_http_chunk_end(&mut stream);
                            sent_eof = true;
                            break;
                        }
                        Sm120StreamMsg::Error(e) => {
                            DisconnectGuard::signal_disarm(&disarm_sig);
                            let line = format!("data: {{\"error\":{{\"message\":{}}}}}\n\n", json_quote(&e));
                            let _ = write_http_chunk(&mut stream, line.as_bytes());
                            let _ = write_http_chunk(&mut stream, b"data: [DONE]\n\n");
                            let _ = write_http_chunk_end(&mut stream);
                            sent_eof = true;
                            break;
                        }
                    }
                }
                disc_guard.disarm();
                if !sent_eof {
                    let _ = write_http_chunk(&mut stream, b"data: [DONE]\n\n");
                    let _ = write_http_chunk_end(&mut stream);
                }
            }
        }
        _ => {
            write_error(
                &mut stream,
                404,
                "Not Found",
                &cors,
                &format!("unknown route {} {}", req.method, req.path),
            );
        }
    }
}

/// Unified Blackwell (`sm_120a`) served engine covering ALL native Blackwell architectures:
/// - `Qwen35Gguf`: Qwen3.5 hybrid DeltaNet + GQA GGUF (`Sm120Qwen35Engine`)
/// - `DenseGqaGguf`: Qwen2.5, Qwen3, Llama-3, Mistral GGUF (`Sm120DenseGqaEngine`, `Q8_G32` KV + `SamDrafter`)
/// - `Nvfp4Qwen35`: Native `W4A16_NVFP4` / `FP8_E4M3` / `BF16` SafeTensors (`Sm120Nvfp4Qwen35Engine`, `OMMA`/`QMMA` prefill)
enum Sm120ServedEngine {
    Qwen35Gguf(Box<Sm120Qwen35Engine>),
    DenseGqaGguf(Box<Sm120DenseGqaEngine>),
    Nvfp4Qwen35(Box<Sm120Nvfp4Qwen35Engine>),
}

impl Sm120ServedEngine {
    fn load_auto(dev: &mut VoltaDevice, path: &Path, max_seq: usize) -> Result<Self, String> {
        let is_gguf_file = path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
        if path.is_dir() || !is_gguf_file {
            let dir = if path.is_dir() {
                path
            } else {
                path.parent().unwrap_or(path)
            };
            let arch = detect_model_arch(dir)?;
            if arch == DetectedModelArch::Qwen35 {
                return Ok(Self::Nvfp4Qwen35(Box::new(
                    Sm120Nvfp4Qwen35Engine::load_safetensors_dir(dev, dir, max_seq)?,
                )));
            }
            return Err(format!(
                "Blackwell sm_120a SafeTensors serving currently supports Qwen3.5 (NVFP4/FP8/BF16); got {arch:?} at {}",
                dir.display()
            ));
        }
        let arch = detect_model_arch(path)?;
        if arch == DetectedModelArch::Qwen35 {
            Ok(Self::Qwen35Gguf(Box::new(Sm120Qwen35Engine::load_gguf(dev, path, max_seq)?)))
        } else if is_dense_gqa_arch(&arch) {
            Ok(Self::DenseGqaGguf(Box::new(Sm120DenseGqaEngine::load_gguf(dev, path, max_seq)?)))
        } else {
            Err(format!(
                "Blackwell sm_120a serving supports Qwen3.5 GGUF, Dense GQA GGUF (Qwen2.5/Qwen3/Llama-3/Mistral), and NVFP4/FP8 SafeTensors; got {arch:?}"
            ))
        }
    }

    fn prompt_family(&self) -> Sm120PromptFamily {
        match self {
            Self::Qwen35Gguf(_) | Self::Nvfp4Qwen35(_) => Sm120PromptFamily::Qwen35,
            Self::DenseGqaGguf(e) => match e.cfg.family {
                DenseGqaFamily::Qwen3 => Sm120PromptFamily::Qwen3,
                DenseGqaFamily::Qwen2 => Sm120PromptFamily::Qwen2,
                DenseGqaFamily::Llama => Sm120PromptFamily::Llama3,
                DenseGqaFamily::Mistral => Sm120PromptFamily::Mistral,
            },
        }
    }

    fn engine_kind_label(&self) -> &'static str {
        match self {
            Self::Qwen35Gguf(_) => "qwen35-gguf",
            Self::DenseGqaGguf(_) => "dense-gqa-gguf",
            Self::Nvfp4Qwen35(_) => "nvfp4-qwen35-safetensors",
        }
    }

    fn kv_format_label(&self) -> &'static str {
        match self {
            Self::Qwen35Gguf(e) => e.kv_format().as_str(),
            Self::DenseGqaGguf(e) => e.kv_format_label(),
            Self::Nvfp4Qwen35(e) => e.kv_format_label(),
        }
    }

    fn max_seq(&self) -> usize {
        match self {
            Self::Qwen35Gguf(e) => e.max_seq(),
            Self::DenseGqaGguf(e) => e.max_seq(),
            Self::Nvfp4Qwen35(e) => e.max_seq(),
        }
    }

    fn total_weight_bytes(&self) -> usize {
        match self {
            Self::Qwen35Gguf(e) => e.total_weight_bytes,
            Self::DenseGqaGguf(e) => e.total_weight_bytes,
            Self::Nvfp4Qwen35(e) => e.total_weight_bytes,
        }
    }

    fn ops_per_decode_token(&self) -> usize {
        match self {
            Self::Qwen35Gguf(e) => e.ops_per_decode_token(),
            Self::DenseGqaGguf(e) => e.ops_per_decode_token(),
            Self::Nvfp4Qwen35(e) => e.ops_per_decode_token(),
        }
    }

    fn load_time_s(&self) -> f64 {
        match self {
            Self::Qwen35Gguf(e) => e.load_time_s,
            Self::DenseGqaGguf(e) => e.load_time_s,
            Self::Nvfp4Qwen35(e) => e.load_time_s,
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Qwen35Gguf(e) => e.tokenizer.encode(text),
            Self::DenseGqaGguf(e) => e.tokenizer.encode(text),
            Self::Nvfp4Qwen35(e) => e.tokenizer.encode(text),
        }
    }

    fn reset_state(&mut self, dev: &mut VoltaDevice) -> Result<(), String> {
        match self {
            Self::Qwen35Gguf(e) => e.reset_state(dev),
            Self::DenseGqaGguf(e) => e.reset_state(dev),
            Self::Nvfp4Qwen35(e) => e.reset_state(dev),
        }
    }

    fn prefill_tokens(&mut self, dev: &mut VoltaDevice, tokens: &[u32], start_pos: u32) -> Result<(u32, u64), String> {
        match self {
            Self::Qwen35Gguf(e) => e.prefill_tokens(dev, tokens, start_pos, false, true),
            Self::DenseGqaGguf(e) => e.prefill_tokens(dev, tokens, start_pos, false, true),
            Self::Nvfp4Qwen35(e) => e.prefill_tokens(dev, tokens, start_pos, false, true),
        }
    }

    fn save_state_snapshot(&self, dev: &mut VoltaDevice, used_seq: usize) -> Result<Sm120StateSnapshot, String> {
        match self {
            Self::Qwen35Gguf(e) => e.save_state_snapshot(dev, used_seq),
            Self::DenseGqaGguf(e) => e.save_state_snapshot(dev, used_seq),
            Self::Nvfp4Qwen35(e) => e.save_state_snapshot(dev, used_seq),
        }
    }

    fn restore_state_snapshot(&mut self, dev: &mut VoltaDevice, snap: &Sm120StateSnapshot) -> Result<(), String> {
        match self {
            Self::Qwen35Gguf(e) => e.restore_state_snapshot(dev, snap),
            Self::DenseGqaGguf(e) => e.restore_state_snapshot(dev, snap),
            Self::Nvfp4Qwen35(e) => e.restore_state_snapshot(dev, snap),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_stream_sampled_from_prefix<F>(
        &mut self,
        dev: &mut VoltaDevice,
        prompt_tokens: &[u32],
        prefix_matched: usize,
        sampling: &SamplingParams,
        use_spec: bool,
        start_in_think: bool,
        prediction_tokens: Option<&[u32]>,
        cancel: &AtomicBool,
        on_delta: F,
    ) -> Result<(String, String, String, Qwen35SpecStats), String>
    where
        F: FnMut(&str, bool),
    {
        match self {
            Self::Qwen35Gguf(e) => e.generate_stream_sampled_from_prefix(
                dev,
                prompt_tokens,
                prefix_matched,
                sampling,
                use_spec,
                start_in_think,
                prediction_tokens,
                cancel,
                on_delta,
            ),
            Self::DenseGqaGguf(e) => e.generate_stream_sampled_from_prefix(
                dev,
                prompt_tokens,
                prefix_matched,
                sampling,
                use_spec,
                start_in_think,
                prediction_tokens,
                cancel,
                on_delta,
            ),
            Self::Nvfp4Qwen35(e) => e.generate_stream_sampled_from_prefix(
                dev,
                prompt_tokens,
                prefix_matched,
                sampling,
                start_in_think,
                cancel,
                on_delta,
            ),
        }
    }
}

/// Prepare GPU prefix state from host-RAM `Sm120PrefixCache` (restoring the longest matched prefix
/// snapshot and pinning fresh `system + tools` / multi-turn checkpoints when beneficial).
/// Returns `(cur_gpu_pos, prefix_reused_tokens, extra_prefill_ms)`.
#[allow(clippy::too_many_arguments)]
fn prepare_sm120_prefix(
    eng: &mut Sm120ServedEngine,
    dev: &mut VoltaDevice,
    cache: &mut Sm120PrefixCache,
    tenant_id: u64,
    prompt_tokens: &[u32],
    root_tok_len: Option<usize>,
    turn_tok_len: Option<usize>,
) -> Result<(usize, usize, f64), String> {
    if !cache.enabled() {
        return Ok((0, 0, 0.0));
    }
    let t0 = Instant::now();
    let (mut cur_pos, reused) = if let Some((matched, snap)) = cache.match_longest(tenant_id, prompt_tokens) {
        eng.restore_state_snapshot(dev, &snap)?;
        (matched, matched)
    } else {
        eng.reset_state(dev)?;
        (0, 0)
    };

    // Pin shared `system + tools` root when >= 32 tokens so new conversations skip system prefill.
    if let Some(rlen) = root_tok_len {
        if rlen >= 32
            && rlen > cur_pos
            && rlen < prompt_tokens.len()
            && !cache.has_exact(tenant_id, &prompt_tokens[..rlen])
        {
            let _ = eng.prefill_tokens(dev, &prompt_tokens[cur_pos..rlen], cur_pos as u32)?;
            if let Ok(rsnap) = eng.save_state_snapshot(dev, rlen) {
                cache.insert(tenant_id, prompt_tokens[..rlen].to_vec(), Arc::new(rsnap), true);
            }
            cur_pos = rlen;
        }
    }

    // Cache full multi-turn prefix right up to assistant header so Turn N+1 reuses 100% of prior history!
    if let Some(tlen) = turn_tok_len {
        let min_gain = if cur_pos == 0 { 16 } else { 8 };
        if tlen >= cur_pos + min_gain
            && tlen < prompt_tokens.len()
            && !cache.has_exact(tenant_id, &prompt_tokens[..tlen])
        {
            let _ = eng.prefill_tokens(dev, &prompt_tokens[cur_pos..tlen], cur_pos as u32)?;
            if let Ok(tsnap) = eng.save_state_snapshot(dev, tlen) {
                cache.insert(tenant_id, prompt_tokens[..tlen].to_vec(), Arc::new(tsnap), false);
            }
            cur_pos = tlen;
        }
    }

    let extra_ms = if cur_pos > 0 {
        t0.elapsed().as_secs_f64() * 1e3
    } else {
        0.0
    };
    Ok((cur_pos, reused, extra_ms))
}

/// Boot the bare-metal Blackwell (`sm_120a`) server on a dedicated GPU worker thread for ANY supported
/// Blackwell model (`Qwen3.5` GGUF, `Dense GQA` GGUF [Qwen2.5/Qwen3/Llama-3/Mistral], or `NVFP4/FP8`
/// SafeTensors) and run the multi-threaded OpenAI HTTP/1.1 + SSE + WebUI + `dyatop` server (0 CUDA, 0 crates).
pub fn run_sm120_http_server(
    cfg: MayaConfig,
    gguf_path: &Path,
    gpu: Option<usize>,
    max_seq: usize,
) -> Result<(), String> {
    install_graceful_shutdown_handlers();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let model_id = model_id_from_gguf_path(gguf_path);
    let max_seq_clamped = max_seq.clamp(512, 131_072);
    let model_owned = gguf_path.to_path_buf();

    println!("=== Dyalith Blackwell (sm_120a) Pure-Rust OpenAI + SSE Server (ZERO CUDA, ZERO Crates) ===");
    println!(
        "  Bind: http://{bind_addr} | Model: {} | max_seq={max_seq_clamped} | SamDrafter={}",
        model_owned.display(),
        cfg.use_dspark,
    );

    type ReadyInfo = (String, String, Sm120PromptFamily, String, usize, usize, f64);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<ReadyInfo, String>>();
    let (job_tx, job_rx) = mpsc::channel::<Sm120Job>();
    let metrics = Arc::new(Sm120MetricsState {
        started_at: Instant::now(),
        active_requests: AtomicU64::new(0),
        queued_requests: AtomicU64::new(0),
        total_requests: AtomicU64::new(0),
        aborted_requests: AtomicU64::new(0),
        total_tokens_generated: AtomicU64::new(0),
        total_prefill_tokens: AtomicU64::new(0),
        total_spec_steps: AtomicU64::new(0),
        total_tool_calls: AtomicU64::new(0),
        sys_prefix_hits: AtomicU64::new(0),
        prefix_tokens_reused: AtomicU64::new(0),
        prefix_cache_entries: AtomicU64::new(0),
        prefix_cache_bytes: AtomicU64::new(0),
        last_stats: Mutex::new(LastStats::default()),
        recent: Mutex::new(VecDeque::with_capacity(RECENT_REQUESTS_CAP)),
    });
    let worker_metrics = Arc::clone(&metrics);

    let worker_handle = thread::spawn(move || {
        let mut dev = match VoltaDevice::open_blackwell(gpu) {
            Ok(d) => d,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        // Enable Blackwell ReplayTemplate + DEPENDENT_QMD hardware chaining by default!
        dev.set_replay_mode(true, true);
        let arch_label = format!("/dev/nvidia{} ({})", dev.card.minor, dev.card.arch_label());
        let mut eng = match Sm120ServedEngine::load_auto(&mut dev, &model_owned, max_seq_clamped) {
            Ok(e) => e,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let ops_per_tok = eng.ops_per_decode_token();
        let kv_format_label = eng.kv_format_label().to_string();
        let engine_kind = eng.engine_kind_label().to_string();
        let prompt_family = eng.prompt_family();
        let mut prefix_cache = Sm120PrefixCache::from_env();
        let _ = ready_tx.send(Ok((
            arch_label,
            engine_kind,
            prompt_family,
            kv_format_label,
            eng.total_weight_bytes(),
            ops_per_tok,
            eng.load_time_s(),
        )));

        while let Ok(job) = job_rx.recv() {
            worker_metrics.queued_requests.fetch_sub(1, Ordering::Relaxed);
            if job.cancel.load(Ordering::Relaxed) {
                worker_metrics.aborted_requests.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            worker_metrics.active_requests.fetch_add(1, Ordering::Relaxed);
            worker_metrics.total_requests.fetch_add(1, Ordering::Relaxed);

            let prompt_tokens = eng.encode(&job.prompt_text);
            if prompt_tokens.is_empty() {
                let _ = job.tx.send(Sm120StreamMsg::Error("empty prompt after tokenization".into()));
                worker_metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
                continue;
            }
            if prompt_tokens.len() + 2 >= eng.max_seq() {
                let _ = job.tx.send(Sm120StreamMsg::Error(format!(
                    "prompt length {} exceeds server max_seq={}",
                    prompt_tokens.len(),
                    eng.max_seq(),
                )));
                worker_metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
                continue;
            }

            let root_tok_len = job.root_end_byte.and_then(|b| {
                let rids = eng.encode(&job.prompt_text[..b]);
                if !rids.is_empty()
                    && rids.len() < prompt_tokens.len()
                    && prompt_tokens[..rids.len()] == rids[..]
                {
                    Some(rids.len())
                } else {
                    None
                }
            });
            let turn_tok_len = job.turn_prefix_end_byte.and_then(|b| {
                let tids = eng.encode(&job.prompt_text[..b]);
                if !tids.is_empty()
                    && tids.len() < prompt_tokens.len()
                    && prompt_tokens[..tids.len()] == tids[..]
                {
                    Some(tids.len())
                } else {
                    None
                }
            });

            let (cur_pos, prefix_reused, extra_prefix_ms) = match prepare_sm120_prefix(
                &mut eng,
                &mut dev,
                &mut prefix_cache,
                job.tenant_id,
                &prompt_tokens,
                root_tok_len,
                turn_tok_len,
            ) {
                Ok(triple) => triple,
                Err(e) => {
                    worker_metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
                    let _ = job.tx.send(Sm120StreamMsg::Error(e));
                    continue;
                }
            };
            worker_metrics
                .sys_prefix_hits
                .store(prefix_cache.hits, Ordering::Relaxed);
            worker_metrics
                .prefix_tokens_reused
                .store(prefix_cache.reused_tokens_total, Ordering::Relaxed);
            worker_metrics
                .prefix_cache_entries
                .store(prefix_cache.len() as u64, Ordering::Relaxed);
            worker_metrics
                .prefix_cache_bytes
                .store(prefix_cache.total_bytes() as u64, Ordering::Relaxed);

            let pred_tokens = job
                .prediction_text
                .as_deref()
                .map(|s| eng.encode(s));
            let tx_stream = job.tx.clone();
            let mut tool_parser =
                ToolStreamParser::with_call_id_prefix(format!("call_sm120_{}_", job.req_id));
            let mut clean_reasoning = String::new();
            let mut clean_content = String::new();
            let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
            let parse_tools = job.parse_tools;
            let wm_tc = Arc::clone(&worker_metrics);

            let res = eng.generate_stream_sampled_from_prefix(
                &mut dev,
                &prompt_tokens,
                cur_pos,
                &job.sampling,
                job.use_spec,
                job.start_in_think,
                pred_tokens.as_deref(),
                &job.cancel,
                |delta, is_reasoning| {
                    if delta.is_empty() {
                        return;
                    }
                    if !parse_tools {
                        if is_reasoning {
                            clean_reasoning.push_str(delta);
                            let _ = tx_stream.send(Sm120StreamMsg::ReasoningDelta(delta.to_string()));
                        } else {
                            clean_content.push_str(delta);
                            let _ = tx_stream.send(Sm120StreamMsg::ContentDelta(delta.to_string()));
                        }
                        return;
                    }
                    if is_reasoning {
                        clean_reasoning.push_str(delta);
                        let _ = tx_stream.send(Sm120StreamMsg::ReasoningDelta(delta.to_string()));
                    } else {
                        for ev in tool_parser.push(delta) {
                            match ev {
                                ParsedStreamEvent::ContentDelta(s) => {
                                    if !s.is_empty() {
                                        clean_content.push_str(&s);
                                        let _ = tx_stream.send(Sm120StreamMsg::ContentDelta(s));
                                    }
                                }
                                ParsedStreamEvent::ReasoningDelta(s) => {
                                    if !s.is_empty() {
                                        clean_reasoning.push_str(&s);
                                        let _ = tx_stream.send(Sm120StreamMsg::ReasoningDelta(s));
                                    }
                                }
                                ParsedStreamEvent::ToolCallDelta(tc) => {
                                    wm_tc.total_tool_calls.fetch_add(1, Ordering::Relaxed);
                                    tool_calls.push(tc.clone());
                                    let _ = tx_stream.send(Sm120StreamMsg::ToolCall(tc));
                                }
                            }
                        }
                    }
                },
            );

            worker_metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
            match res {
                Ok((mut finish_reason, _raw_reason, _raw_content, mut stats)) => {
                    if parse_tools {
                        for ev in tool_parser.finish() {
                            match ev {
                                ParsedStreamEvent::ContentDelta(s) => {
                                    if !s.is_empty() {
                                        clean_content.push_str(&s);
                                        let _ = job.tx.send(Sm120StreamMsg::ContentDelta(s));
                                    }
                                }
                                ParsedStreamEvent::ReasoningDelta(s) => {
                                    if !s.is_empty() {
                                        clean_reasoning.push_str(&s);
                                        let _ = job.tx.send(Sm120StreamMsg::ReasoningDelta(s));
                                    }
                                }
                                ParsedStreamEvent::ToolCallDelta(tc) => {
                                    worker_metrics.total_tool_calls.fetch_add(1, Ordering::Relaxed);
                                    tool_calls.push(tc.clone());
                                    let _ = job.tx.send(Sm120StreamMsg::ToolCall(tc));
                                }
                            }
                        }
                        if !tool_calls.is_empty() && finish_reason == "stop" {
                            finish_reason = "tool_calls".to_string();
                        }
                    }
                    // Include prefix restore + checkpoint prefill time in end-to-end TTFT!
                    stats.prefill_ms += extra_prefix_ms;
                    let uncached_toks = stats.prompt_tokens.saturating_sub(prefix_reused);
                    stats.prefill_tok_s =
                        (uncached_toks as f64) / (stats.prefill_ms * 1e-3).max(1e-9);

                    if finish_reason == "cancelled" {
                        worker_metrics.aborted_requests.fetch_add(1, Ordering::Relaxed);
                    }
                    worker_metrics
                        .total_tokens_generated
                        .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
                    worker_metrics
                        .total_prefill_tokens
                        .fetch_add(uncached_toks as u64, Ordering::Relaxed);
                    let spec_steps = stats.spec_m16_steps + stats.spec_m32_steps;
                    worker_metrics
                        .total_spec_steps
                        .fetch_add(spec_steps as u64, Ordering::Relaxed);
                    {
                        let mut ls = worker_metrics.last_stats.lock().unwrap();
                        ls.last_decode_tok_s = stats.decode_tok_s;
                        ls.last_prefill_tok_s = stats.prefill_tok_s;
                        ls.last_ttft_ms = stats.prefill_ms;
                        ls.last_prompt_tokens = stats.prompt_tokens;
                        ls.last_completion_tokens = stats.generated_tokens;
                        ls.last_spec_accept = stats.mean_tokens_per_step;
                        ls.last_reasoning_effort = job.reasoning_effort_label.clone();
                    }
                    {
                        let mut rec = worker_metrics.recent.lock().unwrap();
                        if rec.len() >= RECENT_REQUESTS_CAP {
                            rec.pop_front();
                        }
                        rec.push_back(Sm120RecentReq {
                            req_id: job.req_id,
                            prompt_tokens: stats.prompt_tokens,
                            prefix_reuse: prefix_reused,
                            prefill_tok_s: stats.prefill_tok_s,
                            ttft_ms: stats.prefill_ms,
                            gen_tok: stats.generated_tokens,
                            decode_tok_s: stats.decode_tok_s,
                            spec_accept: stats.mean_tokens_per_step,
                            suffix_steps: spec_steps,
                            reasoning_effort: job.reasoning_effort_label,
                            temp: job.sampling.temperature,
                            status: finish_reason.clone(),
                        });
                    }
                    let _ = job.tx.send(Sm120StreamMsg::Done {
                        finish_reason,
                        reasoning_text: clean_reasoning,
                        content_text: clean_content,
                        tool_calls,
                        stats,
                        prefix_reused,
                    });
                }
                Err(e) => {
                    let _ = job.tx.send(Sm120StreamMsg::Error(e));
                }
            }
        }
    });

    let (arch_label, engine_kind, prompt_family, kv_format_label, total_weight_bytes, ops_per_tok, load_s) = ready_rx
        .recv()
        .map_err(|_| "Blackwell GPU worker panicked during startup".to_string())??;

    println!(
        "  [OK] Loaded {model_id} [{engine_kind}, family={}] on {arch_label} in {load_s:.2}s ({:.2} GiB VRAM, kv={kv_format_label}, {ops_per_tok} fused sm_120a ops/doorbell)",
        prompt_family.as_str(),
        total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let state = Arc::new(Sm120ServerState {
        cfg,
        model_id,
        arch_label,
        engine_kind,
        prompt_family,
        kv_format_label,
        max_seq: max_seq_clamped,
        total_weight_bytes,
        ops_per_tok,
        metrics,
        job_tx: Mutex::new(job_tx),
    });

    let listener = TcpListener::bind(&bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking {bind_addr}: {e}"))?;
    println!("  [READY] Listening on http://{bind_addr} (WebUI at http://{bind_addr}/ , OpenAI API at /v1/chat/completions , dyatop at /api/metrics)");

    while !shutdown_requested() {
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                if ACTIVE_HTTP_CONNS.load(Ordering::Acquire) >= MAX_CONCURRENT_HTTP_CONNS {
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    write_error(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "*",
                        "server busy: max concurrent HTTP connections reached",
                    );
                    continue;
                }
                let st = Arc::clone(&state);
                thread::spawn(move || {
                    let _conn_guard = ActiveHttpConnGuard::enter();
                    handle_sm120_connection(stream, st);
                });
            }
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => {
                eprintln!("  [HTTP ACCEPT ERR] {}", sanitize_for_log(&e.to_string(), 160));
                thread::sleep(Duration::from_millis(20));
            }
        }
    }

    drop(listener);
    println!("  [SHUTDOWN] Received SIGTERM/SIGINT — draining active Blackwell requests...");
    let drain_t0 = Instant::now();
    while ACTIVE_HTTP_CONNS.load(Ordering::Acquire) > 0 && drain_t0.elapsed() < Duration::from_secs(30) {
        thread::sleep(Duration::from_millis(25));
    }
    drop(state);
    let _ = worker_handle.join();
    println!("  [SHUTDOWN] Clean Blackwell server exit complete.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::json::parse_json;
    use dyalith_engine::qwen35_sm120_engine::Sm120KvFormat;

    #[test]
    fn test_qwen35_chat_prompt_and_sse_formatting() {
        let msgs = vec![
            ChatMessage::simple("system", "Be concise."),
            ChatMessage::simple("user", "Hello Blackwell!"),
        ];
        let p_nothink = format_qwen35_chat_prompt(&msgs, false);
        assert!(p_nothink.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(p_nothink.contains("<|im_start|>user\nHello Blackwell!<|im_end|>\n"));
        assert!(p_nothink.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let (p_tools, root_b, turn_b) = format_qwen35_chat_prompt_with_tools(
            &msgs,
            &[r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}"#.to_string()],
            true,
        );
        assert!(p_tools.contains("# Tools"));
        assert!(p_tools.contains("get_weather"));
        assert!(p_tools.ends_with("<|im_start|>assistant\n<think>\n"));
        assert!(root_b.is_some() && turn_b.is_some());
        assert!(p_tools[..root_b.unwrap()].ends_with("<|im_end|>\n"));
        assert!(p_tools[..turn_b.unwrap()].ends_with("<|im_start|>assistant\n"));

        assert_eq!(
            model_id_from_gguf_path(Path::new("/models/Qwen3.5-9B-Q4_K_M.gguf")),
            "Qwen3.5-9B-Q4_K_M"
        );

        let st = Qwen35SpecStats {
            prompt_tokens: 128,
            generated_tokens: 64,
            prefill_ms: 34.5,
            prefill_tok_s: 3710.1,
            decode_ms: 64.0,
            decode_tok_s: 1000.0,
            total_steps: 6,
            m1_steps: 2,
            spec_m16_steps: 1,
            spec_m32_steps: 3,
            spec_tokens_accepted: 62,
            rollbacks: 1,
            mean_accept_per_spec_step: 15.5,
            mean_tokens_per_step: 10.67,
        };
        let sse = format_sm120_chat_sse(
            "chatcmpl-sm120-1",
            1700000000,
            "Qwen3.5-9B-Q4_K_M",
            None,
            Some("hi"),
            None,
            None,
            None,
        );
        assert!(sse.starts_with("data: {") && sse.ends_with("\n\n"));
        let payload = sse.strip_prefix("data: ").unwrap().trim();
        let parsed = parse_json(payload.as_bytes()).expect("valid SSE chunk JSON");
        assert_eq!(parsed.get("model").and_then(|v| v.as_str()), Some("Qwen3.5-9B-Q4_K_M"));

        let tc = ParsedToolCall {
            index: 0,
            id: "call_sm120_1_0".into(),
            name: "get_weather".into(),
            arguments: r#"{"city":"Paris"}"#.into(),
        };
        let tc_sse = format_sm120_chat_sse(
            "chatcmpl-sm120-1",
            1700000000,
            "Qwen3.5-9B-Q4_K_M",
            None,
            None,
            Some(&tc),
            None,
            None,
        );
        let tc_p = parse_json(tc_sse.strip_prefix("data: ").unwrap().trim().as_bytes())
            .expect("valid tool_call SSE JSON");
        let tc_name = tc_p
            .get("choices")
            .and_then(|v| v.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("tool_calls"))
            .and_then(|v| v.as_arr())
            .and_then(|a| a.first())
            .and_then(|t| t.get("function"))
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str());
        assert_eq!(tc_name, Some("get_weather"));

        let fin = format_sm120_chat_sse(
            "chatcmpl-sm120-1",
            1700000000,
            "Qwen3.5-9B-Q4_K_M",
            None,
            None,
            None,
            Some("stop"),
            Some((&st, 96)),
        );
        let fin_p = parse_json(fin.strip_prefix("data: ").unwrap().trim().as_bytes())
            .expect("valid final SSE JSON");
        assert!(fin_p.get("timings").is_some());
        assert_eq!(
            fin_p
                .get("usage")
                .and_then(|u| u.get("prompt_tokens_details"))
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|c| c.as_i64()),
            Some(96)
        );
    }

    #[test]
    fn test_sm120_prefix_cache_lru_pin_and_tenant_isolation() {
        let mk_snap = |used_seq: usize, sz: usize| {
            Arc::new(Sm120StateSnapshot {
                used_seq,
                kv_format: Sm120KvFormat::Q8G32,
                delta_conv: vec![vec![0u8; sz]],
                delta_ssm: Vec::new(),
                gqa_k: Vec::new(),
                gqa_v: Vec::new(),
                gqa_ks: Vec::new(),
                gqa_vs: Vec::new(),
            })
        };
        let mut cache = Sm120PrefixCache::new(250);
        cache.insert(1, vec![1, 2, 3], mk_snap(3, 100), true); // pinned root
        cache.insert(1, vec![1, 2, 3, 4, 5], mk_snap(5, 100), false); // turn 1
        // Tenant 2 must NOT see tenant 1's cached prefixes!
        assert!(cache.match_longest(2, &[1, 2, 3, 4, 5, 6]).is_none());
        // Tenant 1 hits longest prefix (5 tokens)
        let (n, _) = cache.match_longest(1, &[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(n, 5);
        assert_eq!(cache.hits, 1);
        assert_eq!(cache.reused_tokens_total, 5);
        // Inserting another 100B entry evicts non-pinned turn 1 while keeping pinned root!
        cache.insert(1, vec![1, 2, 3, 9, 9], mk_snap(5, 100), false);
        assert!(cache.has_exact(1, &[1, 2, 3]));
        assert!(!cache.has_exact(1, &[1, 2, 3, 4, 5]));
        assert!(cache.has_exact(1, &[1, 2, 3, 9, 9]));
    }

    #[test]
    fn test_sm120_unified_health_and_metrics_json() {
        let (_tx, _rx) = mpsc::channel::<Sm120Job>();
        let metrics = Arc::new(Sm120MetricsState {
            started_at: Instant::now(),
            active_requests: AtomicU64::new(1),
            queued_requests: AtomicU64::new(2),
            total_requests: AtomicU64::new(7),
            aborted_requests: AtomicU64::new(0),
            total_tokens_generated: AtomicU64::new(512),
            total_prefill_tokens: AtomicU64::new(1024),
            total_spec_steps: AtomicU64::new(12),
            total_tool_calls: AtomicU64::new(3),
            sys_prefix_hits: AtomicU64::new(4),
            prefix_tokens_reused: AtomicU64::new(256),
            prefix_cache_entries: AtomicU64::new(5),
            prefix_cache_bytes: AtomicU64::new(1024 * 1024),
            last_stats: Mutex::new(LastStats {
                last_decode_tok_s: 140.25,
                last_prefill_tok_s: 3696.5,
                last_ttft_ms: 34.6,
                last_prompt_tokens: 128,
                last_completion_tokens: 64,
                last_spec_accept: 11.58,
                last_reasoning_effort: "low".to_string(),
            }),
            recent: Mutex::new(VecDeque::new()),
        });
        let state = Sm120ServerState {
            cfg: MayaConfig::default(),
            model_id: "Qwen3.5-9B-Q4_K_M".to_string(),
            arch_label: "/dev/nvidia0 (sm_120a)".to_string(),
            engine_kind: "qwen35-gguf".to_string(),
            prompt_family: Sm120PromptFamily::Qwen35,
            kv_format_label: "q8_g32+deltanet".to_string(),
            max_seq: 8192,
            total_weight_bytes: 5_583_457_484,
            ops_per_tok: 381,
            metrics,
            job_tx: Mutex::new(_tx),
        };

        let h = parse_json(state.format_health_json().as_bytes()).expect("valid /health JSON");
        assert_eq!(h.get("engine").and_then(|v| v.as_str()), Some("dyalith-sm120"));
        assert_eq!(h.get("model").and_then(|v| v.as_str()), Some("Qwen3.5-9B-Q4_K_M"));
        assert_eq!(h.get("arch").and_then(|v| v.as_str()), Some("sm_120a"));
        assert_eq!(h.get("tp").and_then(|v| v.as_f64()), Some(1.0));
        assert_eq!(h.get("allreduce").and_then(|v| v.as_str()), Some("none(tp1)"));
        assert_eq!(h.get("max_context").and_then(|v| v.as_f64()), Some(8192.0));
        assert_eq!(h.get("max_seq").and_then(|v| v.as_f64()), Some(8192.0));
        assert_eq!(h.get("kv_mode").and_then(|v| v.as_str()), Some("resident"));
        assert_eq!(h.get("kv_format").and_then(|v| v.as_str()), Some("q8_g32+deltanet"));
        assert_eq!(h.get("tools").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h.get("prefix_cache").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h.get("queued_requests").and_then(|v| v.as_f64()), Some(2.0));
        assert_eq!(h.get("engine_ready").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h.get("zero_cuda").and_then(|v| v.as_bool()), Some(true));

        let m = parse_json(state.format_metrics_json().as_bytes()).expect("valid /api/metrics JSON");
        assert_eq!(m.get("engine").and_then(|v| v.as_str()), Some("dyalith-sm120"));
        assert_eq!(m.get("model").and_then(|v| v.as_str()), Some("Qwen3.5-9B-Q4_K_M"));
        assert_eq!(m.get("tp").and_then(|v| v.as_f64()), Some(1.0));
        assert_eq!(m.get("allreduce").and_then(|v| v.as_str()), Some("none(tp1)"));
        assert_eq!(m.get("max_seq").and_then(|v| v.as_f64()), Some(8192.0));
        assert_eq!(m.get("kv_mode").and_then(|v| v.as_str()), Some("resident"));
        assert_eq!(m.get("kv_format").and_then(|v| v.as_str()), Some("q8_g32+deltanet"));
        assert_eq!(m.get("engine_ready").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(m.get("total_requests").and_then(|v| v.as_f64()), Some(7.0));
        assert_eq!(m.get("requests_total").and_then(|v| v.as_f64()), Some(7.0));
        assert_eq!(m.get("queued_requests").and_then(|v| v.as_f64()), Some(2.0));
        assert_eq!(m.get("last_prompt_tokens").and_then(|v| v.as_f64()), Some(128.0));
        assert_eq!(m.get("last_completion_tokens").and_then(|v| v.as_f64()), Some(64.0));
        assert_eq!(m.get("sys_prefix_hits").and_then(|v| v.as_f64()), Some(4.0));
        assert_eq!(m.get("prefix_cache_hits").and_then(|v| v.as_f64()), Some(4.0));
        assert_eq!(m.get("prefix_tokens_reused").and_then(|v| v.as_f64()), Some(256.0));
        assert_eq!(m.get("cached_tokens_total").and_then(|v| v.as_f64()), Some(256.0));
        assert_eq!(m.get("prefix_cache_entries").and_then(|v| v.as_f64()), Some(5.0));
        assert_eq!(m.get("prefix_cache_bytes").and_then(|v| v.as_f64()), Some((1024 * 1024) as f64));
        assert_eq!(m.get("total_tool_calls").and_then(|v| v.as_f64()), Some(3.0));
        assert_eq!(m.get("tool_calls_total").and_then(|v| v.as_f64()), Some(3.0));
    }

    #[test]
    fn test_sm120_multi_family_chat_prompt_and_model_id() {
        let msgs = vec![
            ChatMessage::simple("system", "Be concise."),
            ChatMessage::simple("user", "Hi!"),
        ];
        // Qwen2.5: ChatML without <think> suffix, start_in_think = false
        let (p2, r2, t2, th2) = format_sm120_chat_prompt(Sm120PromptFamily::Qwen2, &msgs, &[], true);
        assert!(p2.ends_with("<|im_start|>assistant\n"));
        assert!(!p2.contains("<think>"));
        assert!(!th2);
        assert!(r2.is_some() && t2.is_some());
        assert!(p2[..t2.unwrap()].ends_with("<|im_end|>\n"));

        // Qwen3: ChatML with <think> when enabled
        let (p3, _, _, th3) = format_sm120_chat_prompt(Sm120PromptFamily::Qwen3, &msgs, &[], true);
        assert!(p3.ends_with("<|im_start|>assistant\n<think>\n"));
        assert!(th3);

        // Llama-3 header format
        let (pl, rl, tl, thl) = format_sm120_chat_prompt(Sm120PromptFamily::Llama3, &msgs, &[], false);
        assert!(pl.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>"));
        assert!(pl.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        assert!(!thl);
        assert!(rl.is_some() && tl.is_some());

        // Mistral [INST] format
        let (pm, _, _, thm) = format_sm120_chat_prompt(Sm120PromptFamily::Mistral, &msgs, &[], false);
        assert_eq!(pm, "<s>[INST] Be concise.\n\nHi! [/INST]");
        assert!(!thm);

        // Directory names with dots must NOT be truncated!
        assert_eq!(
            model_id_from_gguf_path(Path::new("/models/Ornith-1.5-9B-NVFP4/")),
            "Ornith-1.5-9B-NVFP4"
        );
        assert_eq!(
            model_id_from_gguf_path(Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            "Qwen3-8B-Q4_K_M"
        );
    }
}
