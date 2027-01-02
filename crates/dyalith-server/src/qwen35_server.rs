//! Pure-Rust (`std`-only, ZERO external crates) OpenAI-compatible HTTP/1.1 + SSE Server
//! for bare-metal multi-GPU (`TP = 1..N`) **Qwen3.5** models (`GGUF` + `SafeTensors`).
//!
//! Features:
//! - Auto-selected by [`crate::server::run_http_server`] when `detect_model_arch(&cfg.model_dir)`
//!   identifies `DetectedModelArch::Qwen35`, leaving `DeepSeek-V4.1-Flash` (`Ds4Engine`) 100% untouched.
//! - Official Qwen3.5 tool calling (`# Tools <tools>...</tools>`, `<tool_call><function=...><parameter=...>`,
//!   JSON `<tool_call>{...}`, `role: "tool"` `<tool_response>`, hold-back zero-leak SSE `delta.tool_calls`).
//! - SGLang URC + Strata-style Copy-on-Write Hybrid Prefix Cache: pins the shared `system + tools`
//!   root checkpoint and caches multi-turn `(DeltaNet + GQA KV)` GPU snapshots in host RAM for
//!   millisecond prefix restores across parallel Hermes Agent chats!

use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dyalith_config::maya_config::{json_quote, MayaConfig, SamplingParams};
use dyalith_core::json::{parse_json, JsonVal};
use dyalith_engine::qwen35_engine::{Qwen35Engine, Qwen35StateSnapshot};
use dyalith_kv::nvme_prefix_tier::{
    model_fingerprint_from_str, NvmePrefixTier, NvmePrefixTierConfig, PersistentPrefixSnapshot,
    SerializedKvBlock,
};
use dyalith_kv::radix_hybrid_cache::DeltaNetStateSnapshot;

use crate::server::{
    check_bearer_auth, install_graceful_shutdown_handlers, parse_http_request,
    resolve_cors_origin, shutdown_requested, HttpRequest,
};
use crate::telemetry::ServerTelemetry;
use crate::tool_stream_parser::{
    format_qwen35_chat_history_with_thinking, json_val_to_string, ParsedStreamEvent,
    ParsedToolCall, QwenChatMessage, ToolStreamParser,
};

static QWEN_REQ_ID: AtomicU64 = AtomicU64::new(1);

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_http_json(stream: &mut TcpStream, status: u16, reason: &str, cors: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: {cors}\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn write_http_error(stream: &mut TcpStream, status: u16, reason: &str, cors: &str, msg: &str) {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
        json_quote(msg)
    );
    write_http_json(stream, status, reason, cors, &body);
}

fn write_sse_headers(stream: &mut TcpStream, cors: &str) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         Transfer-Encoding: chunked\r\n\
         Access-Control-Allow-Origin: {cors}\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n\
         Connection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_chunk(stream: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
    let hdr = format!("{:x}\r\n", data.len());
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn write_chunk_end(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"0\r\n\r\n")?;
    stream.flush()
}

fn extract_content_text(val: &JsonVal) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(arr) = val.as_arr() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn parse_sampling_from_json(v: &JsonVal, default_sampling: &SamplingParams) -> SamplingParams {
    let mut sp = default_sampling.clone();
    if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
        sp.temperature = (t as f32).max(0.0);
    }
    if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) {
        sp.top_p = (p as f32).clamp(0.0, 1.0);
    }
    if let Some(k) = v.get("top_k").and_then(|x| x.as_i64()) {
        sp.top_k = k.max(0) as usize;
    }
    if let Some(mp) = v.get("min_p").and_then(|x| x.as_f64()) {
        sp.min_p = (mp as f32).clamp(0.0, 1.0);
    }
    if let Some(rp) = v.get("repetition_penalty").and_then(|x| x.as_f64()) {
        sp.repetition_penalty = (rp as f32).max(0.1);
    }
    if let Some(pp) = v.get("presence_penalty").and_then(|x| x.as_f64()) {
        sp.presence_penalty = pp as f32;
    }
    if let Some(fp) = v.get("frequency_penalty").and_then(|x| x.as_f64()) {
        sp.frequency_penalty = fp as f32;
    }
    if let Some(mt) = v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .and_then(|x| x.as_i64())
    {
        sp.max_tokens = mt.clamp(1, 262_144) as usize;
    }
    if let Some(seed) = v.get("seed").and_then(|x| x.as_i64()) {
        sp.seed = Some(seed as u64);
    }
    if let Some(stop_v) = v.get("stop") {
        if let Some(s) = stop_v.as_str() {
            if !s.is_empty() {
                sp.stop = vec![s.to_string()];
            }
        } else if let Some(arr) = stop_v.as_arr() {
            sp.stop = arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .filter(|s| !s.is_empty())
                .collect();
        }
    }
    sp
}

fn parse_openai_messages(msg_arr: &[JsonVal]) -> (Option<String>, Vec<QwenChatMessage>) {
    let mut system_prompt: Option<String> = None;
    let mut msgs = Vec::with_capacity(msg_arr.len());
    for (idx, item) in msg_arr.iter().enumerate() {
        let role = item
            .get("role")
            .and_then(|x| x.as_str())
            .unwrap_or("user")
            .to_string();
        let content = item.get("content").map(extract_content_text).unwrap_or_default();
        if role == "system" && idx == 0 {
            system_prompt = Some(content);
            continue;
        }
        let reasoning_content = item
            .get("reasoning_content")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        let mut tool_calls = Vec::new();
        if let Some(tc_arr) = item.get("tool_calls").and_then(|x| x.as_arr()) {
            for (tc_idx, tc) in tc_arr.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("call_hist_{tc_idx}"));
                let func = tc.get("function").unwrap_or(tc);
                let name = func
                    .get("name")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let arguments = match func.get("arguments") {
                    Some(JsonVal::Str(s)) => s.clone(),
                    Some(other) => json_val_to_string(other),
                    None => "{}".to_string(),
                };
                if !name.is_empty() {
                    tool_calls.push(ParsedToolCall {
                        index: tc_idx,
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        msgs.push(QwenChatMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
        });
    }
    (system_prompt, msgs)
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

struct CachedPrefixEntry {
    tokens: Vec<u32>,
    snapshot: Arc<Qwen35StateSnapshot>,
    pinned: bool,
    last_tick: u64,
}

/// Default NVMe Tier-3 disk quota (`16 GiB`) when `--prefix-cache-dir` is enabled.
const DEFAULT_NVME_PREFIX_MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Losslessly pack a multi-rank [`Qwen35StateSnapshot`] into an NVMe [`PersistentPrefixSnapshot`].
fn qwen35_snapshot_to_persistent(
    tokens: Vec<u32>,
    snap: &Qwen35StateSnapshot,
) -> PersistentPrefixSnapshot {
    let kv_blocks = snap
        .per_rank
        .iter()
        .enumerate()
        .map(|(rank, data)| SerializedKvBlock {
            block_id: rank as u64,
            token_count: snap.used_seq as u32,
            data: data.clone(),
        })
        .collect();
    PersistentPrefixSnapshot {
        tokens,
        deltanet_state: DeltaNetStateSnapshot::new(Vec::new()),
        kv_blocks,
    }
}

/// Losslessly reconstruct a multi-rank [`Qwen35StateSnapshot`] from an NVMe [`PersistentPrefixSnapshot`].
fn persistent_to_qwen35_snapshot(
    ps: &PersistentPrefixSnapshot,
) -> Result<Qwen35StateSnapshot, String> {
    if ps.kv_blocks.is_empty() {
        return Err("NVMe prefix snapshot contains no rank state blocks".to_string());
    }
    let mut blocks: Vec<&SerializedKvBlock> = ps.kv_blocks.iter().collect();
    blocks.sort_by_key(|b| b.block_id);
    for (idx, b) in blocks.iter().enumerate() {
        if b.block_id != idx as u64 {
            return Err(format!(
                "NVMe prefix snapshot rank gap: expected block_id={idx}, got {}",
                b.block_id
            ));
        }
    }
    let per_rank = blocks.into_iter().map(|b| b.data.clone()).collect();
    Ok(Qwen35StateSnapshot {
        used_seq: ps.tokens.len(),
        per_rank,
    })
}

/// Host-RAM prefix checkpoint cache for hybrid DeltaNet + GQA states, with optional
/// Tier-3 [`NvmePrefixTier`] persistence for pinned `system + tools` roots (`--prefix-cache-dir`).
///
/// When `nvme_tier` is `None` (default), zero filesystem calls or allocations occur.
struct Qwen35PrefixCache {
    entries: Vec<CachedPrefixEntry>,
    max_bytes: usize,
    tick: u64,
    hits: u64,
    cached_tokens_total: u64,
    nvme_tier: Option<NvmePrefixTier>,
    nvme_saves: u64,
    nvme_loads: u64,
}

impl Qwen35PrefixCache {
    #[cfg(test)]
    fn new(max_bytes: usize) -> Self {
        Self::new_with_nvme_tier(max_bytes, None)
    }

    fn new_with_nvme_tier(max_bytes: usize, nvme_tier: Option<NvmePrefixTier>) -> Self {
        Self {
            entries: Vec::new(),
            max_bytes,
            tick: 0,
            hits: 0,
            cached_tokens_total: 0,
            nvme_tier,
            nvme_saves: 0,
            nvme_loads: 0,
        }
    }

    fn open_nvme_tier(dir: &str, model_dir: &str, tp: usize) -> Result<NvmePrefixTier, String> {
        let fp = model_fingerprint_from_str(&format!("qwen35:{model_dir}:tp={tp}"));
        NvmePrefixTier::open(NvmePrefixTierConfig {
            root_dir: std::path::PathBuf::from(dir),
            model_fingerprint: fp,
            ram_budget_bytes: 0, // RAM tier is owned by Qwen35PrefixCache itself.
            max_disk_bytes: DEFAULT_NVME_PREFIX_MAX_BYTES,
        })
        .map_err(|e| format!("open --prefix-cache-dir '{dir}': {e}"))
    }

    fn try_load_pinned_from_nvme(&mut self, tokens: &[u32]) -> Option<Arc<Qwen35StateSnapshot>> {
        let tier = self.nvme_tier.as_mut()?;
        let (_, ps) = tier.load_by_tokens(tokens).ok()?;
        let snap = Arc::new(persistent_to_qwen35_snapshot(&ps).ok()?);
        self.nvme_loads += 1;
        self.insert(tokens.to_vec(), Arc::clone(&snap), true);
        Some(snap)
    }

    fn persist_pinned_to_nvme(&mut self, tokens: &[u32], snap: &Qwen35StateSnapshot) {
        if let Some(ref mut tier) = self.nvme_tier {
            let ps = qwen35_snapshot_to_persistent(tokens.to_vec(), snap);
            if tier.save_snapshot(ps).is_ok() {
                self.nvme_saves += 1;
            }
        }
    }

    fn total_bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snapshot.byte_len()).sum()
    }

    /// Find the longest cached exact prefix strictly shorter than `prompt_tokens.len()`.
    fn match_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Arc<Qwen35StateSnapshot>)> {
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (i, e) in self.entries.iter().enumerate() {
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
            self.cached_tokens_total += best_len as u64;
            return Some((best_len, Arc::clone(&self.entries[i].snapshot)));
        }
        None
    }

    fn has_exact(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    fn insert(&mut self, tokens: Vec<u32>, snapshot: Arc<Qwen35StateSnapshot>, pinned: bool) {
        if tokens.is_empty() {
            return;
        }
        self.tick += 1;
        if let Some(existing) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            existing.snapshot = snapshot;
            existing.pinned |= pinned;
            existing.last_tick = self.tick;
            return;
        }
        self.entries.push(CachedPrefixEntry {
            tokens,
            snapshot,
            pinned,
            last_tick: self.tick,
        });
        while self.max_bytes > 0 && self.total_bytes() > self.max_bytes {
            // Evict oldest non-pinned snapshot
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_tick)
                .map(|(i, _)| i);
            match victim {
                Some(i) => {
                    self.entries.remove(i);
                }
                None => break,
            }
        }
    }
}

struct Qwen35Runtime {
    engine: Qwen35Engine,
    cache: Qwen35PrefixCache,
}

struct Qwen35ServerState {
    cfg: MayaConfig,
    model_id: String,
    rt: Mutex<Qwen35Runtime>,
    max_seq: usize,
    tp: usize,
    gpu_ids: Vec<usize>,
    arch_label: &'static str,
    ar_label: &'static str,
    kv_mode_label: &'static str,
    telemetry: ServerTelemetry,
}

fn prepare_cached_prefix(
    rt: &mut Qwen35Runtime,
    prompt_ids: &[u32],
    root_tok_len: Option<usize>,
) -> Result<usize, String> {
    if let Some((matched_len, snap)) = rt.cache.match_longest(prompt_ids) {
        rt.engine.restore_state_snapshot(&snap)?;
        // If we matched strictly shorter than a fresh system+tools root, load/pin that root now!
        if let Some(rlen) = root_tok_len {
            if rlen > matched_len && rlen < prompt_ids.len() && !rt.cache.has_exact(&prompt_ids[..rlen]) {
                if let Some(nsnap) = rt.cache.try_load_pinned_from_nvme(&prompt_ids[..rlen]) {
                    rt.engine.restore_state_snapshot(&nsnap)?;
                    return Ok(rlen);
                }
                let _ = rt.engine.prefill_only(&prompt_ids[matched_len..rlen], matched_len as u32)?;
                if let Ok(rsnap) = rt.engine.save_state_snapshot(rlen) {
                    rt.cache.persist_pinned_to_nvme(&prompt_ids[..rlen], &rsnap);
                    rt.cache.insert(prompt_ids[..rlen].to_vec(), rsnap, true);
                }
                return Ok(rlen);
            }
        }
        return Ok(matched_len);
    }

    // Check optional NVMe Tier-3 persistent store before paying full prefill for the root prompt.
    if let Some(rlen) = root_tok_len {
        if rlen >= 32 && rlen < prompt_ids.len() {
            if let Some(nsnap) = rt.cache.try_load_pinned_from_nvme(&prompt_ids[..rlen]) {
                rt.engine.restore_state_snapshot(&nsnap)?;
                return Ok(rlen);
            }
        }
    }

    rt.engine.reset_state()?;
    if let Some(rlen) = root_tok_len {
        if rlen >= 32 && rlen < prompt_ids.len() && !rt.cache.has_exact(&prompt_ids[..rlen]) {
            let _ = rt.engine.prefill_only(&prompt_ids[..rlen], 0)?;
            if let Ok(rsnap) = rt.engine.save_state_snapshot(rlen) {
                rt.cache.persist_pinned_to_nvme(&prompt_ids[..rlen], &rsnap);
                rt.cache.insert(prompt_ids[..rlen].to_vec(), rsnap, true);
            }
            return Ok(rlen);
        }
    }
    Ok(0)
}

fn handle_qwen35_conn(mut stream: TcpStream, state: Arc<Qwen35ServerState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(600)));
    let req: HttpRequest = match parse_http_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };
    let cors = resolve_cors_origin(&state.cfg, &req).to_string();
    if req.method == "OPTIONS" {
        write_http_json(&mut stream, 200, "OK", &cors, "{}");
        return;
    }
    if req.path != "/health" && req.path != "/api/metrics" && !check_bearer_auth(&state.cfg, &req) {
        write_http_error(&mut stream, 401, "Unauthorized", &cors, "invalid or missing API key");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let t = state.telemetry.snapshot();
            let body = format!(
                "{{\"status\":\"ok\",\"engine\":\"dyalith-qwen35\",\"model\":{},\"arch\":{},\"tp\":{},\"gpus\":{:?},\"allreduce\":{},\"max_context\":{},\"max_seq\":{},\"kv_mode\":{},\"engine_ready\":true,\"zero_cuda\":true,\"uptime_sec\":{:.1},\"tools\":true,\"prefix_cache\":true}}",
                json_quote(&state.model_id),
                json_quote(state.arch_label),
                state.tp,
                state.gpu_ids,
                json_quote(state.ar_label),
                state.max_seq,
                state.max_seq,
                json_quote(state.kv_mode_label),
                t.uptime_sec,
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("GET", "/api/metrics") => {
            let t = state.telemetry.snapshot();
            let (hits, cached_toks, snaps, pinned_snaps, cache_bytes, nvme_enabled, nvme_loads, nvme_saves, nvme_disk_bytes) = {
                let rt = state.rt.lock().unwrap_or_else(|e| e.into_inner());
                let pinned = rt.cache.entries.iter().filter(|e| e.pinned).count();
                let disk_bytes = rt
                    .cache
                    .nvme_tier
                    .as_ref()
                    .map(|t| t.stats().disk_bytes)
                    .unwrap_or(0);
                (
                    rt.cache.hits,
                    rt.cache.cached_tokens_total,
                    rt.cache.entries.len(),
                    pinned,
                    rt.cache.total_bytes(),
                    rt.cache.nvme_tier.is_some(),
                    rt.cache.nvme_loads,
                    rt.cache.nvme_saves,
                    disk_bytes,
                )
            };
            let body = format!(
                "{{\"engine\":\"dyalith-qwen35\",\"model\":{},\"arch\":{},\"tp\":{},\"gpus\":{:?},\"allreduce\":{},\"max_context\":{},\"max_seq\":{},\"kv_mode\":{},\"engine_ready\":true,\"zero_cuda\":true,\"uptime_sec\":{:.1},\"active_requests\":{},\"total_requests\":{},\"requests_total\":{},\"total_tokens_generated\":{},\"last_decode_tok_s\":{:.2},\"last_prefill_tok_s\":{:.2},\"last_prompt_tokens\":{},\"last_completion_tokens\":{},\"tool_calls_total\":{},\"prefix_cache_hits\":{},\"cached_tokens_total\":{},\"cached_snapshots\":{},\"pinned_roots\":{},\"cache_bytes\":{},\"nvme_prefix_cache_enabled\":{},\"nvme_prefix_loads\":{},\"nvme_prefix_saves\":{},\"nvme_prefix_disk_bytes\":{}}}",
                json_quote(&state.model_id),
                json_quote(state.arch_label),
                state.tp,
                state.gpu_ids,
                json_quote(state.ar_label),
                state.max_seq,
                state.max_seq,
                json_quote(state.kv_mode_label),
                t.uptime_sec,
                t.active_requests,
                t.total_requests,
                t.total_requests,
                t.total_tokens_generated,
                t.last_decode_tok_s,
                t.last_prefill_tok_s,
                t.last_prompt_tokens,
                t.last_completion_tokens,
                t.tool_calls_total,
                hits,
                cached_toks,
                snaps,
                pinned_snaps,
                cache_bytes,
                nvme_enabled,
                nvme_loads,
                nvme_saves,
                nvme_disk_bytes,
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("GET", "/v1/models") => {
            let ts = unix_ts();
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{ts},\"owned_by\":\"dyalith\",\"max_model_len\":{},\"context_length\":{}}}]}}",
                json_quote(&state.model_id),
                state.max_seq,
                state.max_seq,
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("POST", "/v1/chat/completions") => {
            let v = match parse_json(&req.body) {
                Ok(j) => j,
                Err(e) => {
                    write_http_error(&mut stream, 400, "Bad Request", &cors, &format!("invalid JSON: {e}"));
                    return;
                }
            };
            let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
            let include_usage = v
                .get("stream_options")
                .and_then(|so| so.get("include_usage"))
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let enable_thinking = v
                .get("enable_thinking")
                .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")))
                .and_then(|x| x.as_bool())
                .unwrap_or_else(|| {
                    if let Some(eff) = v.get("reasoning_effort").and_then(|x| x.as_str()) {
                        !eff.eq_ignore_ascii_case("none") && !eff.eq_ignore_ascii_case("off")
                    } else {
                        false
                    }
                });
            let Some(msg_arr) = v.get("messages").and_then(|x| x.as_arr()) else {
                write_http_error(&mut stream, 400, "Bad Request", &cors, "missing messages array");
                return;
            };
            let (system_prompt, msgs) = parse_openai_messages(msg_arr);
            let tools_json: Vec<String> = v
                .get("tools")
                .and_then(|x| x.as_arr())
                .map(|arr| arr.iter().map(json_val_to_string).collect())
                .unwrap_or_default();

            let sampling = parse_sampling_from_json(&v, &state.cfg.default_sampling);
            let (prompt_str, root_end_byte) = format_qwen35_chat_history_with_thinking(
                system_prompt.as_deref(),
                &tools_json,
                &msgs,
                enable_thinking,
            );
            let req_num = QWEN_REQ_ID.fetch_add(1, Ordering::Relaxed);
            let req_id = format!("chatcmpl-q35-{req_num}");
            let call_prefix = format!("call_q35_{req_num}_");
            let created = unix_ts();
            let _active_guard = state.telemetry.begin_request();

            let mut rt = state.rt.lock().unwrap_or_else(|e| e.into_inner());
            let prompt_ids = rt.engine.tokenizer().encode(&prompt_str);
            let root_tok_len = root_end_byte.and_then(|b| {
                let rids = rt.engine.tokenizer().encode(&prompt_str[..b]);
                if !rids.is_empty() && rids.len() < prompt_ids.len() && prompt_ids[..rids.len()] == rids[..] {
                    Some(rids.len())
                } else {
                    None
                }
            });

            if prompt_ids.is_empty() || prompt_ids.len() + 1 >= state.max_seq {
                write_http_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    &cors,
                    &format!("prompt length {} out of range for max_seq={}", prompt_ids.len(), state.max_seq),
                );
                return;
            }
            let max_new = sampling
                .max_tokens
                .min(state.max_seq.saturating_sub(prompt_ids.len() + 1));

            let cached_len = match prepare_cached_prefix(&mut rt, &prompt_ids, root_tok_len) {
                Ok(n) => n,
                Err(e) => {
                    write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                    return;
                }
            };

            let mut parser = if enable_thinking {
                ToolStreamParser::with_reasoning_start(call_prefix)
            } else {
                ToolStreamParser::with_call_id_prefix(call_prefix)
            };

            if is_stream {
                if write_sse_headers(&mut stream, &cors).is_err() {
                    return;
                }
                let stop_strs = sampling.stop.clone();
                let mut acc_raw = String::new();
                let model_q = json_quote(&state.model_id);
                let id_q = json_quote(&req_id);
                let mut write_err = false;
                let mut saw_tool_calls = false;

                // Emit initial assistant role chunk (OpenAI SDK / Hermes standard)
                let role_line = format!(
                    "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n"
                );
                if write_chunk(&mut stream, role_line.as_bytes()).is_err() {
                    return;
                }

                let emit_events = |stream: &mut TcpStream,
                                   events: Vec<ParsedStreamEvent>,
                                   saw_tc: &mut bool,
                                   w_err: &mut bool| {
                    for ev in events {
                        let delta_json = match ev {
                            ParsedStreamEvent::ContentDelta(s) => {
                                if s.is_empty() {
                                    continue;
                                }
                                format!("{{\"content\":{}}}", json_quote(&s))
                            }
                            ParsedStreamEvent::ReasoningDelta(s) => {
                                if s.is_empty() {
                                    continue;
                                }
                                format!("{{\"reasoning_content\":{}}}", json_quote(&s))
                            }
                            ParsedStreamEvent::ToolCallDelta(tc) => {
                                *saw_tc = true;
                                state.telemetry.add_tool_calls(1);
                                format!("{{\"tool_calls\":[{}]}}", format_tool_call_json(&tc, true))
                            }
                        };
                        let line = format!(
                            "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{delta_json},\"finish_reason\":null}}]}}\n\n"
                        );
                        if write_chunk(stream, line.as_bytes()).is_err() {
                            *w_err = true;
                            break;
                        }
                    }
                };

                let res = rt.engine.generate_stream_from_cached(
                    &prompt_ids,
                    cached_len,
                    max_new,
                    &sampling,
                    &[],
                    |_, delta| {
                        if delta.is_empty() {
                            return true;
                        }
                        acc_raw.push_str(delta);
                        if stop_strs.iter().any(|s| acc_raw.contains(s)) {
                            return false;
                        }
                        let evs = parser.push(delta);
                        emit_events(&mut stream, evs, &mut saw_tool_calls, &mut write_err);
                        !write_err
                    },
                );

                if !write_err {
                    let tail = parser.finish();
                    emit_events(&mut stream, tail, &mut saw_tool_calls, &mut write_err);
                }

                let (finish_reason, prompt_toks, comp_toks) = match res {
                    Ok((st, fed_tokens)) => {
                        state.telemetry.record_generation(
                            st.prompt_tokens,
                            st.prompt_tokens.saturating_sub(cached_len),
                            st.completion_tokens,
                            st.prefill_s,
                            st.decode_s,
                        );
                        if fed_tokens.len() > cached_len {
                            if let Ok(snap) = rt.engine.save_state_snapshot(fed_tokens.len()) {
                                rt.cache.insert(fed_tokens, snap, false);
                            }
                        }
                        let fr = if saw_tool_calls { "tool_calls" } else { st.finish_reason };
                        (fr, st.prompt_tokens, st.completion_tokens)
                    }
                    Err(_) => (if saw_tool_calls { "tool_calls" } else { "stop" }, prompt_ids.len(), 0),
                };

                if !write_err {
                    let end_line = format!(
                        "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n",
                        json_quote(finish_reason),
                    );
                    let _ = write_chunk(&mut stream, end_line.as_bytes());
                    if include_usage {
                        let usage_line = format!(
                            "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_toks},\"completion_tokens\":{comp_toks},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_len}}}}}}}\n\n",
                            prompt_toks + comp_toks,
                        );
                        let _ = write_chunk(&mut stream, usage_line.as_bytes());
                    }
                    let _ = write_chunk(&mut stream, b"data: [DONE]\n\n");
                    let _ = write_chunk_end(&mut stream);
                }
            } else {
                let stop_strs = sampling.stop.clone();
                let mut full_raw = String::new();
                let (stats, fed_tokens) = match rt.engine.generate_stream_from_cached(
                    &prompt_ids,
                    cached_len,
                    max_new,
                    &sampling,
                    &[],
                    |_, delta| {
                        full_raw.push_str(delta);
                        !stop_strs.iter().any(|s| full_raw.contains(s))
                    },
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                        return;
                    }
                };
                state.telemetry.record_generation(
                    stats.prompt_tokens,
                    stats.prompt_tokens.saturating_sub(cached_len),
                    stats.completion_tokens,
                    stats.prefill_s,
                    stats.decode_s,
                );
                if fed_tokens.len() > cached_len {
                    if let Ok(snap) = rt.engine.save_state_snapshot(fed_tokens.len()) {
                        rt.cache.insert(fed_tokens, snap, false);
                    }
                }
                for s in &stop_strs {
                    if let Some(pos) = full_raw.find(s) {
                        full_raw.truncate(pos);
                    }
                }
                let mut events = parser.push(&full_raw);
                events.extend(parser.finish());
                let mut content = String::new();
                let mut reasoning = String::new();
                let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
                for ev in events {
                    match ev {
                        ParsedStreamEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedStreamEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedStreamEvent::ToolCallDelta(tc) => {
                            state.telemetry.add_tool_calls(1);
                            tool_calls.push(tc);
                        }
                    }
                }
                let content_trim = content.trim_start_matches('\n');
                let reasoning_trim = reasoning.trim();
                let content_field = if content_trim.is_empty() && !tool_calls.is_empty() {
                    "null".to_string()
                } else {
                    json_quote(content_trim)
                };
                let reasoning_field = if reasoning_trim.is_empty() {
                    String::new()
                } else {
                    format!(",\"reasoning_content\":{}", json_quote(reasoning_trim))
                };
                let tool_calls_field = if tool_calls.is_empty() {
                    String::new()
                } else {
                    let items: Vec<String> = tool_calls
                        .iter()
                        .map(|tc| format_tool_call_json(tc, false))
                        .collect();
                    format!(",\"tool_calls\":[{}]", items.join(","))
                };
                let finish_reason = if !tool_calls.is_empty() {
                    "tool_calls"
                } else {
                    stats.finish_reason
                };
                let body = format!(
                    "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_field}{reasoning_field}{tool_calls_field}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_len}}}}}}}",
                    json_quote(&req_id),
                    json_quote(&state.model_id),
                    json_quote(finish_reason),
                    stats.prompt_tokens,
                    stats.completion_tokens,
                    stats.prompt_tokens + stats.completion_tokens,
                );
                write_http_json(&mut stream, 200, "OK", &cors, &body);
            }
        }
        ("POST", "/v1/completions") => {
            let v = match parse_json(&req.body) {
                Ok(j) => j,
                Err(e) => {
                    write_http_error(&mut stream, 400, "Bad Request", &cors, &format!("invalid JSON: {e}"));
                    return;
                }
            };
            let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
            let prompt_str = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let sampling = parse_sampling_from_json(&v, &state.cfg.default_sampling);
            let req_id = format!("cmpl-q35-{}", QWEN_REQ_ID.fetch_add(1, Ordering::Relaxed));
            let created = unix_ts();
            let _active_guard = state.telemetry.begin_request();

            let mut rt = state.rt.lock().unwrap_or_else(|e| e.into_inner());
            let prompt_ids = rt.engine.tokenizer().encode(&prompt_str);
            if prompt_ids.is_empty() || prompt_ids.len() + 1 >= state.max_seq {
                write_http_error(&mut stream, 400, "Bad Request", &cors, "invalid prompt length");
                return;
            }
            let max_new = sampling
                .max_tokens
                .min(state.max_seq.saturating_sub(prompt_ids.len() + 1));
            if is_stream {
                if write_sse_headers(&mut stream, &cors).is_err() {
                    return;
                }
                let model_q = json_quote(&state.model_id);
                let id_q = json_quote(&req_id);
                let mut write_err = false;
                let res = rt.engine.generate_stream(&prompt_ids, max_new, &sampling, &[], |_, delta| {
                    if delta.is_empty() {
                        return true;
                    }
                    let line = format!(
                        "data: {{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}\n\n",
                        json_quote(delta),
                    );
                    if write_chunk(&mut stream, line.as_bytes()).is_err() {
                        write_err = true;
                        return false;
                    }
                    true
                });
                let finish_reason = match &res {
                    Ok(st) => {
                        state.telemetry.record_generation(
                            st.prompt_tokens,
                            st.prompt_tokens,
                            st.completion_tokens,
                            st.prefill_s,
                            st.decode_s,
                        );
                        st.finish_reason
                    }
                    Err(_) => "stop",
                };
                if !write_err {
                    let end_line = format!(
                        "data: {{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]}}\n\n",
                        json_quote(finish_reason),
                    );
                    let _ = write_chunk(&mut stream, end_line.as_bytes());
                    let _ = write_chunk(&mut stream, b"data: [DONE]\n\n");
                    let _ = write_chunk_end(&mut stream);
                }
            } else {
                let mut full_text = String::new();
                let stats = match rt.engine.generate_stream(&prompt_ids, max_new, &sampling, &[], |_, delta| {
                    full_text.push_str(delta);
                    true
                }) {
                    Ok(s) => s,
                    Err(e) => {
                        write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                        return;
                    }
                };
                state.telemetry.record_generation(
                    stats.prompt_tokens,
                    stats.prompt_tokens,
                    stats.completion_tokens,
                    stats.prefill_s,
                    stats.decode_s,
                );
                let body = format!(
                    "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                    json_quote(&req_id),
                    json_quote(&state.model_id),
                    json_quote(&full_text),
                    json_quote(stats.finish_reason),
                    stats.prompt_tokens,
                    stats.completion_tokens,
                    stats.prompt_tokens + stats.completion_tokens,
                );
                write_http_json(&mut stream, 200, "OK", &cors, &body);
            }
        }
        _ => write_http_error(
            &mut stream,
            404,
            "Not Found",
            &cors,
            &format!("unknown route {} {}", req.method, req.path),
        ),
    }
}

/// Start the bare-metal multi-GPU Qwen3.5 OpenAI HTTP/SSE server (`--serve --model-dir <QWEN35>`).
pub fn run_qwen35_http_server(cfg: MayaConfig) -> Result<(), String> {
    install_graceful_shutdown_handlers();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    // Honor user `--max-context` / `--max-seq` up to the model's native 262,144 context window
    // (Hermes Agent requires >= 64,000; Qwen3.5 only allocates KV cache on the 1/4 full-attention layers).
    let requested_max_seq = cfg.max_context.clamp(1024, 262_144);
    // Use auto-discovery when default `[0,1,2,3]` exceeds available cards (e.g. 1x RTX 5080)
    let req_gpus = if cfg.gpus.is_empty() {
        None
    } else {
        let avail = dyalith_hal_nvrm::volta_dev::enumerate_cards().unwrap_or_default().len();
        if cfg.gpus.len() > avail {
            None
        } else {
            Some(cfg.gpus.as_slice())
        }
    };
    println!("=== Dyalith Pure-Rust Qwen3.5 Multi-GPU OpenAI Server (0 CUDA, 0 Crates) ===");
    println!("  Auto-detected architecture: qwen35 | Model: {}", cfg.model_dir);
    let eng = Qwen35Engine::load(&cfg.model_dir, req_gpus, requested_max_seq)?;
    let max_seq = eng.max_seq();
    let model_id = eng.cfg().model_name.clone();
    let tp = eng.tp();
    let gpu_ids = eng.gpu_ids().to_vec();
    let arch_label = eng.arch_label();
    let ar_label = eng.ar_transport_label();
    println!(
        "  Loaded '{}' ({}) in {:.2}s | {} | TP={} (GPUs {:?}) | AR={} | weights={:.2} GiB | max_seq={} | prefix_cache=4GiB | tools=Qwen3.5-XML+JSON",
        model_id,
        if eng.is_safetensors() { "SafeTensors" } else { "GGUF" },
        eng.load_time_s(),
        arch_label,
        tp,
        gpu_ids,
        ar_label,
        eng.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        max_seq,
    );

    let nvme_tier = match cfg.prefix_cache_dir.as_deref() {
        Some(dir) => {
            let tier = Qwen35PrefixCache::open_nvme_tier(dir, &cfg.model_dir, tp)?;
            println!("  [PREFIX-CACHE] NVMe Tier-3 enabled at '{dir}'");
            Some(tier)
        }
        None => None,
    };

    let kv_mode_label = cfg.kv_cache_mode.as_str();
    let state = Arc::new(Qwen35ServerState {
        cfg,
        model_id,
        rt: Mutex::new(Qwen35Runtime {
            engine: eng,
            cache: Qwen35PrefixCache::new_with_nvme_tier(4 * 1024 * 1024 * 1024, nvme_tier),
        }),
        max_seq,
        tp,
        gpu_ids,
        arch_label,
        ar_label,
        kv_mode_label,
        telemetry: ServerTelemetry::new(),
    });
    let listener = TcpListener::bind(&bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking {bind_addr}: {e}"))?;
    println!("  [READY] Listening on http://{bind_addr} (/health, /api/metrics, /v1/models, /v1/chat/completions, /v1/completions)");
    while !shutdown_requested() {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let st = Arc::clone(&state);
                thread::spawn(move || handle_qwen35_conn(stream, st));
            }
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
    println!("  [SHUTDOWN] Received SIGTERM/SIGINT — exiting Qwen3.5 server cleanly.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nvme_prefix_tier_disabled_has_zero_overhead() {
        let mut cache = Qwen35PrefixCache::new(1024 * 1024);
        assert!(cache.nvme_tier.is_none());
        let snap = Arc::new(Qwen35StateSnapshot {
            used_seq: 4,
            per_rank: vec![vec![1, 2, 3, 4]],
        });
        cache.persist_pinned_to_nvme(&[10, 11, 12, 13], &snap);
        assert_eq!(cache.nvme_saves, 0);
        assert!(cache.try_load_pinned_from_nvme(&[10, 11, 12, 13]).is_none());
        assert_eq!(cache.nvme_loads, 0);
    }

    #[test]
    fn test_nvme_prefix_tier_pinned_root_roundtrip_across_restart() {
        let dir = std::env::temp_dir().join(format!(
            "dyalith_qwen35_nvme_prefix_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_s = dir.to_string_lossy().to_string();
        let tokens: Vec<u32> = (100..140).collect();
        let snap = Arc::new(Qwen35StateSnapshot {
            used_seq: tokens.len(),
            per_rank: vec![vec![0x11; 64], vec![0x22; 64]],
        });

        {
            let tier = Qwen35PrefixCache::open_nvme_tier(&dir_s, "/models/qwen35-9b", 2).unwrap();
            let mut cache = Qwen35PrefixCache::new_with_nvme_tier(1024 * 1024, Some(tier));
            cache.persist_pinned_to_nvme(&tokens, &snap);
            assert_eq!(cache.nvme_saves, 1);
        }

        // Simulate server restart: reopen directory and load the pinned root snapshot.
        {
            let tier = Qwen35PrefixCache::open_nvme_tier(&dir_s, "/models/qwen35-9b", 2).unwrap();
            let mut cache = Qwen35PrefixCache::new_with_nvme_tier(1024 * 1024, Some(tier));
            let loaded = cache
                .try_load_pinned_from_nvme(&tokens)
                .expect("expected NVMe hit across restart");
            assert_eq!(loaded.used_seq, snap.used_seq);
            assert_eq!(loaded.per_rank, snap.per_rank);
            assert_eq!(cache.nvme_loads, 1);
            assert!(cache.has_exact(&tokens));
        }

        // Different model fingerprint must not hit.
        {
            let tier = Qwen35PrefixCache::open_nvme_tier(&dir_s, "/models/other-model", 2).unwrap();
            let mut cache = Qwen35PrefixCache::new_with_nvme_tier(1024 * 1024, Some(tier));
            assert!(cache.try_load_pinned_from_nvme(&tokens).is_none());
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
