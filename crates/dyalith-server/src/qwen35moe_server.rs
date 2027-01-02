//! Pure-Rust (`std`-only, ZERO external crates) OpenAI-compatible HTTP/1.1 + SSE Server
//! for modular multi-GPU (`TP = 1..4`) **Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE** and
//! **Dense GQA** (`Qwen3`, `Qwen2.5`, `Llama-3`, `Mistral`) models.
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! Reuses [`crate::tool_stream_parser`] for hold-back zero-leak SSE `delta.tool_calls`
//! and reasoning parsing, plus a host-RAM prefix checkpoint cache supporting both
//! hybrid DeltaNet+KV+PLE snapshots (`Qwen35MoeStateSnapshot`) and pure KV snapshots
//! (`DenseGqaStateSnapshot`).

use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use dyalith_config::maya_config::{json_quote, MayaConfig, SamplingParams};
use dyalith_core::json::{parse_json, JsonVal};
use dyalith_engine::dense_gqa_engine::{
    format_dense_gqa_chat_prompt, DenseGqaEngine, DenseGqaStateSnapshot,
};
use dyalith_engine::qwen35moe_engine::{Qwen35MoeEngine, Qwen35MoeStateSnapshot};
use dyalith_formats::dense_gqa_loader::DenseGqaFamily;

use crate::server::{
    check_bearer_auth, install_graceful_shutdown_handlers, parse_http_request,
    resolve_cors_origin, shutdown_requested, HttpRequest,
};
use crate::telemetry::ServerTelemetry;
use crate::tool_stream_parser::{
    format_qwen35_chat_history_with_thinking, json_val_to_string, ParsedStreamEvent,
    ParsedToolCall, QwenChatMessage, ToolStreamParser,
};

static MODULAR_REQ_ID: AtomicU64 = AtomicU64::new(1);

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
        sp.max_tokens = mt.clamp(1, 32_768) as usize;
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

#[derive(Clone)]
enum ModularSnapshot {
    Moe(Arc<Qwen35MoeStateSnapshot>),
    Dense(Arc<DenseGqaStateSnapshot>),
}

impl ModularSnapshot {
    fn byte_len(&self) -> usize {
        match self {
            Self::Moe(s) => s.byte_len(),
            Self::Dense(s) => s.byte_len(),
        }
    }
}

struct GenStatsSummary {
    prompt_tokens: usize,
    completion_tokens: usize,
    prefill_s: f64,
    decode_s: f64,
    finish_reason: &'static str,
}

enum ModularBackend {
    Moe(Qwen35MoeEngine),
    Dense(DenseGqaEngine),
}

impl ModularBackend {
    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Moe(e) => e.tokenizer().encode(text),
            Self::Dense(e) => e.tokenizer().encode(text),
        }
    }

    fn reset_state(&mut self) -> Result<(), String> {
        match self {
            Self::Moe(e) => e.reset_state(),
            Self::Dense(e) => e.reset_state(),
        }
    }

    fn prefill_only(&mut self, tokens: &[u32], start_pos: u32) -> Result<f64, String> {
        match self {
            Self::Moe(e) => e.prefill_only(tokens, start_pos),
            Self::Dense(e) => e.prefill_only(tokens, start_pos),
        }
    }

    fn save_snapshot(&mut self, used_seq: usize) -> Result<ModularSnapshot, String> {
        match self {
            Self::Moe(e) => Ok(ModularSnapshot::Moe(e.save_state_snapshot(used_seq)?)),
            Self::Dense(e) => Ok(ModularSnapshot::Dense(e.save_state_snapshot(used_seq)?)),
        }
    }

    fn restore_snapshot(&mut self, snap: &ModularSnapshot) -> Result<(), String> {
        match (self, snap) {
            (Self::Moe(e), ModularSnapshot::Moe(s)) => e.restore_state_snapshot(s),
            (Self::Dense(e), ModularSnapshot::Dense(s)) => e.restore_state_snapshot(s),
            _ => Err("snapshot type mismatch".to_string()),
        }
    }

    fn generate_stream_from_cached<F>(
        &mut self,
        full_prompt_tokens: &[u32],
        cached_prefix_len: usize,
        max_new_tokens: usize,
        params: &SamplingParams,
        on_token: F,
    ) -> Result<(GenStatsSummary, Vec<u32>), String>
    where
        F: FnMut(u32, &str) -> bool,
    {
        match self {
            Self::Moe(e) => {
                let (st, fed) = e.generate_stream_from_cached(
                    full_prompt_tokens,
                    cached_prefix_len,
                    max_new_tokens,
                    params,
                    &[],
                    on_token,
                )?;
                Ok((
                    GenStatsSummary {
                        prompt_tokens: st.prompt_tokens,
                        completion_tokens: st.completion_tokens,
                        prefill_s: st.prefill_s,
                        decode_s: st.decode_s,
                        finish_reason: st.finish_reason,
                    },
                    fed,
                ))
            }
            Self::Dense(e) => {
                let (st, fed) = e.generate_stream_from_cached(
                    full_prompt_tokens,
                    cached_prefix_len,
                    max_new_tokens,
                    params,
                    &[],
                    on_token,
                )?;
                Ok((
                    GenStatsSummary {
                        prompt_tokens: st.prompt_tokens,
                        completion_tokens: st.completion_tokens,
                        prefill_s: st.prefill_s,
                        decode_s: st.decode_s,
                        finish_reason: st.finish_reason,
                    },
                    fed,
                ))
            }
        }
    }

    fn generate_stream<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        params: &SamplingParams,
        on_token: F,
    ) -> Result<GenStatsSummary, String>
    where
        F: FnMut(u32, &str) -> bool,
    {
        match self {
            Self::Moe(e) => {
                let st = e.generate_stream(prompt_tokens, max_new_tokens, params, &[], on_token)?;
                Ok(GenStatsSummary {
                    prompt_tokens: st.prompt_tokens,
                    completion_tokens: st.completion_tokens,
                    prefill_s: st.prefill_s,
                    decode_s: st.decode_s,
                    finish_reason: st.finish_reason,
                })
            }
            Self::Dense(e) => {
                let st = e.generate_stream(prompt_tokens, max_new_tokens, params, &[], on_token)?;
                Ok(GenStatsSummary {
                    prompt_tokens: st.prompt_tokens,
                    completion_tokens: st.completion_tokens,
                    prefill_s: st.prefill_s,
                    decode_s: st.decode_s,
                    finish_reason: st.finish_reason,
                })
            }
        }
    }

    fn format_chat(
        &self,
        system_prompt: Option<&str>,
        tools_json: &[String],
        messages: &[QwenChatMessage],
        enable_thinking: bool,
    ) -> (String, Option<usize>) {
        match self {
            Self::Moe(_) => format_qwen35_chat_history_with_thinking(
                system_prompt,
                tools_json,
                messages,
                enable_thinking,
            ),
            Self::Dense(e) => {
                let fam = e.cfg().family;
                if matches!(fam, DenseGqaFamily::Qwen3 | DenseGqaFamily::Qwen2) {
                    let use_think = fam == DenseGqaFamily::Qwen3 && enable_thinking;
                    format_qwen35_chat_history_with_thinking(
                        system_prompt,
                        tools_json,
                        messages,
                        if fam == DenseGqaFamily::Qwen2 { true } else { use_think },
                    )
                } else {
                    let mut pairs = Vec::new();
                    if let Some(sys) = system_prompt {
                        pairs.push(("system".to_string(), sys.to_string()));
                    }
                    for m in messages {
                        pairs.push((m.role.clone(), m.content.clone()));
                    }
                    (format_dense_gqa_chat_prompt(fam, &pairs, enable_thinking), None)
                }
            }
        }
    }
}

struct CachedPrefixEntry {
    tokens: Vec<u32>,
    snapshot: ModularSnapshot,
    pinned: bool,
    last_tick: u64,
}

struct ModularPrefixCache {
    entries: Vec<CachedPrefixEntry>,
    max_bytes: usize,
    tick: u64,
    hits: u64,
    cached_tokens_total: u64,
}

impl ModularPrefixCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_bytes,
            tick: 0,
            hits: 0,
            cached_tokens_total: 0,
        }
    }

    fn total_bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snapshot.byte_len()).sum()
    }

    fn match_longest(&mut self, prompt_tokens: &[u32]) -> Option<(usize, ModularSnapshot)> {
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
            return Some((best_len, self.entries[i].snapshot.clone()));
        }
        None
    }

    fn has_exact(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens == tokens)
    }

    fn insert(&mut self, tokens: Vec<u32>, snapshot: ModularSnapshot, pinned: bool) {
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

struct ModularRuntime {
    backend: ModularBackend,
    cache: ModularPrefixCache,
}

struct ModularServerState {
    cfg: MayaConfig,
    model_id: String,
    family_label: &'static str,
    rt: Mutex<ModularRuntime>,
    max_seq: usize,
    tp: usize,
    gpu_ids: Vec<usize>,
    arch_label: &'static str,
    ar_label: &'static str,
    kv_mode_label: &'static str,
    telemetry: ServerTelemetry,
}

fn prepare_cached_prefix(
    rt: &mut ModularRuntime,
    prompt_ids: &[u32],
    root_tok_len: Option<usize>,
) -> Result<usize, String> {
    if let Some((matched_len, snap)) = rt.cache.match_longest(prompt_ids) {
        rt.backend.restore_snapshot(&snap)?;
        if let Some(rlen) = root_tok_len {
            if rlen > matched_len
                && rlen < prompt_ids.len()
                && !rt.cache.has_exact(&prompt_ids[..rlen])
            {
                let _ = rt
                    .backend
                    .prefill_only(&prompt_ids[matched_len..rlen], matched_len as u32)?;
                let root_snap = rt.backend.save_snapshot(rlen)?;
                rt.cache.insert(prompt_ids[..rlen].to_vec(), root_snap, true);
                return Ok(rlen);
            }
        }
        return Ok(matched_len);
    }
    rt.backend.reset_state()?;
    if let Some(rlen) = root_tok_len {
        if rlen >= 8 && rlen < prompt_ids.len() {
            let _ = rt.backend.prefill_only(&prompt_ids[..rlen], 0)?;
            let root_snap = rt.backend.save_snapshot(rlen)?;
            rt.cache.insert(prompt_ids[..rlen].to_vec(), root_snap, true);
            return Ok(rlen);
        }
    }
    Ok(0)
}

fn handle_conn(mut stream: TcpStream, state: Arc<ModularServerState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let req: HttpRequest = match parse_http_request(&mut stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            if !e.contains("closed") {
                write_http_error(&mut stream, 400, "Bad Request", "*", &e);
            }
            return;
        }
    };
    let cors = resolve_cors_origin(&state.cfg, &req);
    if req.method == "OPTIONS" {
        let hdr = format!(
            "HTTP/1.1 204 No Content\r\n\
             Access-Control-Allow-Origin: {cors}\r\n\
             Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
             Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n\
             Content-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(hdr.as_bytes());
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
                "{{\"status\":\"ok\",\"engine\":\"dyalith-{}\",\"model\":{},\"family\":{},\"arch\":{},\"tp\":{},\"gpus\":{:?},\"allreduce\":{},\"max_context\":{},\"max_seq\":{},\"kv_mode\":{},\"engine_ready\":true,\"zero_cuda\":true,\"uptime_sec\":{:.1}}}",
                state.family_label,
                json_quote(&state.model_id),
                json_quote(state.family_label),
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
            let (cache_entries, cache_bytes, cache_hits, cached_toks) = {
                let rt = state.rt.lock().unwrap_or_else(|e| e.into_inner());
                (
                    rt.cache.entries.len(),
                    rt.cache.total_bytes(),
                    rt.cache.hits,
                    rt.cache.cached_tokens_total,
                )
            };
            let body = format!(
                "{{\"engine\":\"dyalith-{}\",\"model\":{},\"family\":{},\"arch\":{},\"tp\":{},\"gpus\":{:?},\"allreduce\":{},\"max_context\":{},\"max_seq\":{},\"kv_mode\":{},\"engine_ready\":true,\"zero_cuda\":true,\"uptime_sec\":{:.1},\"active_requests\":{},\"total_requests\":{},\"requests_total\":{},\"total_tokens_generated\":{},\"last_decode_tok_s\":{:.2},\"last_prefill_tok_s\":{:.2},\"last_prompt_tokens\":{},\"last_completion_tokens\":{},\"tool_calls_total\":{},\"prefix_cache_entries\":{},\"prefix_cache_bytes\":{},\"prefix_cache_hits\":{},\"cached_tokens_total\":{},\"prefix_cached_tokens_total\":{}}}",
                state.family_label,
                json_quote(&state.model_id),
                json_quote(state.family_label),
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
                cache_entries,
                cache_bytes,
                cache_hits,
                cached_toks,
                cached_toks,
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("GET", "/v1/models") => {
            let ts = unix_ts();
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{ts},\"owned_by\":\"dyalith\",\"max_model_len\":{}}}]}}",
                json_quote(&state.model_id),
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
            let msg_arr = match v.get("messages").and_then(|x| x.as_arr()) {
                Some(a) if !a.is_empty() => a,
                _ => {
                    write_http_error(&mut stream, 400, "Bad Request", &cors, "missing non-empty 'messages'");
                    return;
                }
            };
            let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
            let enable_thinking = v
                .get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|x| x.as_bool())
                .or_else(|| v.get("enable_thinking").and_then(|x| x.as_bool()))
                .unwrap_or(false);
            let tools_json: Vec<String> = v
                .get("tools")
                .and_then(|x| x.as_arr())
                .map(|arr| arr.iter().map(json_val_to_string).collect())
                .unwrap_or_default();
            let sampling = parse_sampling_from_json(&v, &state.cfg.default_sampling);
            let (sys_opt, msgs) = parse_openai_messages(msg_arr);

            let req_num = MODULAR_REQ_ID.fetch_add(1, Ordering::Relaxed);
            let req_id = format!("chatcmpl-{}-{req_num}", state.family_label);
            let call_prefix = format!("call_{}_{req_num}_", state.family_label);
            let created = unix_ts();
            let _active_guard = state.telemetry.begin_request();

            let mut rt = state.rt.lock().unwrap_or_else(|e| e.into_inner());
            let (prompt_text, root_end_byte) = rt.backend.format_chat(
                sys_opt.as_deref(),
                &tools_json,
                &msgs,
                enable_thinking,
            );
            let prompt_ids = rt.backend.encode(&prompt_text);
            if prompt_ids.is_empty() || prompt_ids.len() + 1 >= state.max_seq {
                write_http_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    &cors,
                    &format!("prompt length {} exceeds max_seq={}", prompt_ids.len(), state.max_seq),
                );
                return;
            }
            let root_tok_len = root_end_byte.and_then(|b| {
                let rids = rt.backend.encode(&prompt_text[..b]);
                if !rids.is_empty()
                    && rids.len() < prompt_ids.len()
                    && prompt_ids[..rids.len()] == rids[..]
                {
                    Some(rids.len())
                } else {
                    None
                }
            });
            let cached_len = match prepare_cached_prefix(&mut rt, &prompt_ids, root_tok_len) {
                Ok(n) => n,
                Err(e) => {
                    write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                    return;
                }
            };
            let max_new = sampling
                .max_tokens
                .min(state.max_seq.saturating_sub(prompt_ids.len() + 1));
            let mut parser = if enable_thinking {
                ToolStreamParser::with_reasoning_start(call_prefix)
            } else {
                ToolStreamParser::with_call_id_prefix(call_prefix)
            };

            if is_stream {
                if write_sse_headers(&mut stream, &cors).is_err() {
                    return;
                }
                let model_q = json_quote(&state.model_id);
                let id_q = json_quote(&req_id);
                let init_chunk = format!(
                    "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n"
                );
                if write_chunk(&mut stream, init_chunk.as_bytes()).is_err() {
                    return;
                }

                let mut write_err = false;
                let mut saw_tool_call = false;
                let emit_events = |stream: &mut TcpStream,
                                   evs: Vec<ParsedStreamEvent>,
                                   saw_tc: &mut bool,
                                   w_err: &mut bool|
                 -> bool {
                    for ev in evs {
                        let line = match ev {
                            ParsedStreamEvent::ContentDelta(s) => {
                                if s.is_empty() {
                                    continue;
                                }
                                format!(
                                    "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    json_quote(&s)
                                )
                            }
                            ParsedStreamEvent::ReasoningDelta(s) => {
                                if s.is_empty() {
                                    continue;
                                }
                                format!(
                                    "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    json_quote(&s)
                                )
                            }
                            ParsedStreamEvent::ToolCallDelta(tc) => {
                                *saw_tc = true;
                                state.telemetry.add_tool_calls(1);
                                format!(
                                    "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
                                    format_tool_call_json(&tc, true)
                                )
                            }
                        };
                        if write_chunk(stream, line.as_bytes()).is_err() {
                            *w_err = true;
                            return false;
                        }
                    }
                    true
                };

                let gen_res = rt.backend.generate_stream_from_cached(
                    &prompt_ids,
                    cached_len,
                    max_new,
                    &sampling,
                    |_, delta| {
                        let evs = parser.push(delta);
                        emit_events(&mut stream, evs, &mut saw_tool_call, &mut write_err)
                    },
                );
                if !write_err {
                    let tail = parser.finish();
                    let _ = emit_events(&mut stream, tail, &mut saw_tool_call, &mut write_err);
                    let finish_reason = if saw_tool_call {
                        "tool_calls"
                    } else {
                        match &gen_res {
                            Ok((st, _)) => st.finish_reason,
                            Err(_) => "stop",
                        }
                    };
                    let end_line = format!(
                        "data: {{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n",
                        json_quote(finish_reason),
                    );
                    let _ = write_chunk(&mut stream, end_line.as_bytes());
                    let _ = write_chunk(&mut stream, b"data: [DONE]\n\n");
                    let _ = write_chunk_end(&mut stream);
                }
                if let Ok((st, fed)) = gen_res {
                    state.telemetry.record_generation(
                        st.prompt_tokens,
                        st.prompt_tokens.saturating_sub(cached_len),
                        st.completion_tokens,
                        st.prefill_s,
                        st.decode_s,
                    );
                    if let Ok(snap) = rt.backend.save_snapshot(fed.len()) {
                        rt.cache.insert(fed, snap, false);
                    }
                }
            } else {
                let mut content_out = String::new();
                let mut reasoning_out = String::new();
                let mut tool_calls_out: Vec<ParsedToolCall> = Vec::new();
                let (stats, fed) = match rt.backend.generate_stream_from_cached(
                    &prompt_ids,
                    cached_len,
                    max_new,
                    &sampling,
                    |_, delta| {
                        for ev in parser.push(delta) {
                            match ev {
                                ParsedStreamEvent::ContentDelta(s) => content_out.push_str(&s),
                                ParsedStreamEvent::ReasoningDelta(s) => reasoning_out.push_str(&s),
                                ParsedStreamEvent::ToolCallDelta(tc) => tool_calls_out.push(tc),
                            }
                        }
                        true
                    },
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                        return;
                    }
                };
                for ev in parser.finish() {
                    match ev {
                        ParsedStreamEvent::ContentDelta(s) => content_out.push_str(&s),
                        ParsedStreamEvent::ReasoningDelta(s) => reasoning_out.push_str(&s),
                        ParsedStreamEvent::ToolCallDelta(tc) => tool_calls_out.push(tc),
                    }
                }
                state.telemetry.record_generation(
                    stats.prompt_tokens,
                    stats.prompt_tokens.saturating_sub(cached_len),
                    stats.completion_tokens,
                    stats.prefill_s,
                    stats.decode_s,
                );
                if let Ok(snap) = rt.backend.save_snapshot(fed.len()) {
                    rt.cache.insert(fed, snap, false);
                }

                let finish_reason = if !tool_calls_out.is_empty() {
                    state.telemetry.add_tool_calls(tool_calls_out.len() as u64);
                    "tool_calls"
                } else {
                    stats.finish_reason
                };
                let content_json = if content_out.is_empty() && !tool_calls_out.is_empty() {
                    "null".to_string()
                } else {
                    json_quote(&content_out)
                };
                let mut msg_fields = format!("\"role\":\"assistant\",\"content\":{content_json}");
                if !reasoning_out.is_empty() {
                    msg_fields.push_str(",\"reasoning_content\":");
                    msg_fields.push_str(&json_quote(&reasoning_out));
                }
                if !tool_calls_out.is_empty() {
                    let tcs: Vec<String> = tool_calls_out
                        .iter()
                        .map(|tc| format_tool_call_json(tc, false))
                        .collect();
                    msg_fields.push_str(",\"tool_calls\":[");
                    msg_fields.push_str(&tcs.join(","));
                    msg_fields.push(']');
                }
                let body = format!(
                    "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{{msg_fields}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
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
            let req_id = format!(
                "cmpl-{}-{}",
                state.family_label,
                MODULAR_REQ_ID.fetch_add(1, Ordering::Relaxed)
            );
            let created = unix_ts();
            let _active_guard = state.telemetry.begin_request();

            let mut rt = state.rt.lock().unwrap_or_else(|e| e.into_inner());
            let prompt_ids = rt.backend.encode(&prompt_str);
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
                let res = rt
                    .backend
                    .generate_stream(&prompt_ids, max_new, &sampling, |_, delta| {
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
                let stats = match rt
                    .backend
                    .generate_stream(&prompt_ids, max_new, &sampling, |_, delta| {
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

fn resolve_req_gpus(cfg: &MayaConfig) -> Option<&[usize]> {
    if cfg.gpus.is_empty() {
        return None;
    }
    let avail = dyalith_hal_nvrm::volta_dev::enumerate_cards()
        .unwrap_or_default()
        .len();
    if cfg.gpus.len() > avail {
        None
    } else {
        Some(cfg.gpus.as_slice())
    }
}

fn serve_loop(state: Arc<ModularServerState>, bind_addr: &str) -> Result<(), String> {
    let listener = TcpListener::bind(bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking {bind_addr}: {e}"))?;
    println!(
        "  [READY] Listening on http://{bind_addr} (/health, /api/metrics, /v1/models, /v1/chat/completions, /v1/completions)"
    );
    while !shutdown_requested() {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let st = Arc::clone(&state);
                thread::spawn(move || handle_conn(stream, st));
            }
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
    println!(
        "  [SHUTDOWN] Received SIGTERM/SIGINT — exiting {} server cleanly.",
        state.family_label
    );
    Ok(())
}

/// Start the bare-metal multi-GPU OpenAI HTTP/SSE server for **Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE**.
pub fn run_qwen35moe_http_server(cfg: MayaConfig) -> Result<(), String> {
    install_graceful_shutdown_handlers();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let max_seq = if matches!(
        cfg.kv_cache_mode,
        dyalith_config::maya_config::KvCacheMode::Fp32
    ) {
        cfg.max_context.clamp(1024, 32_768)
    } else {
        cfg.max_context.clamp(1024, 262_144)
    };
    let req_gpus = resolve_req_gpus(&cfg);
    println!("=== Dyalith Pure-Rust Qwen3.5-MoE / Qwen4Exp Multi-GPU OpenAI Server (0 CUDA) ===");
    println!("  Model: {}", cfg.model_dir);
    let eng = Qwen35MoeEngine::load_with_options(
        &cfg.model_dir,
        req_gpus,
        max_seq,
        cfg.kv_cache_mode,
        cfg.embd_mmap_mode,
    )?;
    let model_id = eng.cfg().model_name.clone();
    let family_label = eng.family_label();
    let tp = eng.tp();
    let gpu_ids = eng.gpu_ids().to_vec();
    let arch_label = eng.arch_label();
    let ar_label = eng.ar_transport_label();
    println!(
        "  Loaded '{}' ({}, {}) in {:.2}s | {} | TP={} (GPUs {:?}) | AR={} | weights={:.2} GiB | max_seq={} | experts={} top_k={} | tools=XML+JSON",
        model_id,
        family_label,
        if eng.is_safetensors() { "SafeTensors" } else { "GGUF" },
        eng.load_time_s(),
        arch_label,
        tp,
        gpu_ids,
        ar_label,
        eng.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        max_seq,
        eng.cfg().num_experts,
        eng.cfg().top_k,
    );
    let kv_mode_label = eng.kv_plan().effective_mode.as_str();
    let state = Arc::new(ModularServerState {
        cfg,
        model_id,
        family_label,
        rt: Mutex::new(ModularRuntime {
            backend: ModularBackend::Moe(eng),
            cache: ModularPrefixCache::new(4 * 1024 * 1024 * 1024),
        }),
        max_seq,
        tp,
        gpu_ids,
        arch_label,
        ar_label,
        kv_mode_label,
        telemetry: ServerTelemetry::new(),
    });
    serve_loop(state, &bind_addr)
}

/// Start the bare-metal multi-GPU OpenAI HTTP/SSE server for **Dense GQA** (`Qwen3`, `Qwen2.5`, `Llama-3`, `Mistral`).
pub fn run_dense_gqa_http_server(cfg: MayaConfig) -> Result<(), String> {
    install_graceful_shutdown_handlers();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let max_seq = if matches!(
        cfg.kv_cache_mode,
        dyalith_config::maya_config::KvCacheMode::Fp32
    ) {
        cfg.max_context.clamp(1024, 32_768)
    } else {
        cfg.max_context.clamp(1024, 262_144)
    };
    let req_gpus = resolve_req_gpus(&cfg);
    println!("=== Dyalith Pure-Rust Dense GQA Multi-GPU OpenAI Server (0 CUDA) ===");
    println!("  Model: {}", cfg.model_dir);
    let eng = DenseGqaEngine::load_with_options(
        &cfg.model_dir,
        req_gpus,
        max_seq,
        cfg.kv_cache_mode,
        cfg.embd_mmap_mode,
    )?;
    let model_id = eng.cfg().model_name.clone();
    let family_label = eng.family_label();
    let tp = eng.tp();
    let gpu_ids = eng.gpu_ids().to_vec();
    let arch_label = eng.arch_label();
    let ar_label = eng.ar_transport_label();
    println!(
        "  Loaded '{}' ({}, {}) in {:.2}s | {} | TP={} (GPUs {:?}) | AR={} | weights={:.2} GiB | max_seq={} | qk_norm={} qkv_bias={}",
        model_id,
        family_label,
        if eng.is_safetensors() { "SafeTensors" } else { "GGUF" },
        eng.load_time_s(),
        arch_label,
        tp,
        gpu_ids,
        ar_label,
        eng.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        max_seq,
        eng.cfg().has_qk_norm,
        eng.cfg().has_qkv_bias,
    );
    let kv_mode_label = eng.kv_plan().effective_mode.as_str();
    let state = Arc::new(ModularServerState {
        cfg,
        model_id,
        family_label,
        rt: Mutex::new(ModularRuntime {
            backend: ModularBackend::Dense(eng),
            cache: ModularPrefixCache::new(4 * 1024 * 1024 * 1024),
        }),
        max_seq,
        tp,
        gpu_ids,
        arch_label,
        ar_label,
        kv_mode_label,
        telemetry: ServerTelemetry::new(),
    });
    serve_loop(state, &bind_addr)
}
