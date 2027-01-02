//! Pure-Rust (`std`-only, ZERO external crates) OpenAI-compatible HTTP/1.1 + SSE Server
//! for bare-metal NVIDIA Pascal (`sm_60` GP100 & `sm_61` GP102/GP104/GP106) **Qwen3.5** GGUF models.
//!
//! Auto-selected by [`crate::server::run_http_server`] when `detect_model_arch(&cfg.model_dir)`
//! identifies `DetectedModelArch::Qwen35` and the target GPU is Pascal (`sm_60`/`sm_61`).
//! Supports `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE & JSON),
//! and `POST /v1/completions` on GTX 1070 / 1080 Ti / Tesla P40 / Tesla P100 / P102-100 / P104-100 / P106-100.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use dyalith_config::maya_config::{json_quote, MayaConfig, SamplingParams};
use dyalith_core::json::{parse_json, JsonVal};
use dyalith_engine::qwen35_pascal::{default_sm6x_max_seq_for_vram, Sm6xQwen35Engine};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;

use crate::server::{
    check_bearer_auth, install_graceful_shutdown_handlers, parse_http_request,
    resolve_cors_origin, shutdown_requested, HttpRequest,
};
use crate::telemetry::ServerTelemetry;
use crate::tool_stream_parser::{
    format_qwen35_chat_history, json_val_to_string, ParsedStreamEvent, ParsedToolCall,
    QwenChatMessage, ToolStreamParser,
};

static PASCAL_REQ_ID: AtomicU64 = AtomicU64::new(1);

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

/// Pure-std SplitMix64 PRNG for non-greedy top-k / top-p sampling on Pascal server.
struct SimpleRng(u64);
impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_logits(logits: &[f32], sp: &SamplingParams, rng: &mut SimpleRng) -> u32 {
    if sp.temperature <= 0.0 || logits.is_empty() {
        return logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
    }
    let inv_t = 1.0f32 / sp.temperature.max(1e-5);
    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    let top_k = if sp.top_k > 0 { sp.top_k.min(pairs.len()) } else { 64.min(pairs.len()) };
    pairs.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
    pairs.truncate(top_k);
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs
        .into_iter()
        .map(|(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        return probs[0].0 as u32;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    let top_p = sp.top_p.clamp(0.01, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for (_, p) in &probs {
        cum += *p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut target = rng.next_f32() * renorm;
    for (idx, p) in &probs {
        target -= *p;
        if target <= 0.0 {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}

struct PascalServerMeta {
    engine_name: String,
    backend_tag: String,
    arch_tag: &'static str,
    arch_desc: String,
    allreduce_label: &'static str,
    model_id: String,
    max_seq: usize,
    kv_mode: &'static str,
    kv_compression: f64,
    telemetry: ServerTelemetry,
}

struct PascalServerState {
    dev: VoltaDevice,
    engine: Sm6xQwen35Engine,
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

fn parse_sampling(v: &JsonVal, defaults: &SamplingParams) -> SamplingParams {
    let mut sp = defaults.clone();
    if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) {
        sp.temperature = (t as f32).max(0.0);
    }
    if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) {
        sp.top_p = (p as f32).clamp(0.0, 1.0);
    }
    if let Some(k) = v.get("top_k").and_then(|x| x.as_i64()) {
        sp.top_k = k.max(0) as usize;
    }
    if let Some(mt) = v
        .get("max_tokens")
        .or_else(|| v.get("max_completion_tokens"))
        .and_then(|x| x.as_i64())
    {
        sp.max_tokens = mt.clamp(1, 8192) as usize;
    }
    if let Some(seed) = v.get("seed").and_then(|x| x.as_i64()) {
        sp.seed = Some(seed as u64);
    }
    sp
}

fn handle_connection(
    mut stream: TcpStream,
    state: Arc<Mutex<PascalServerState>>,
    meta: Arc<PascalServerMeta>,
    cfg: Arc<MayaConfig>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));
    let req: HttpRequest = match parse_http_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };
    let cors = resolve_cors_origin(&cfg, &req).to_string();
    if req.method == "OPTIONS" {
        write_http_json(&mut stream, 200, "OK", &cors, "{}");
        return;
    }
    if req.path != "/health" && req.path != "/api/metrics" && !check_bearer_auth(&cfg, &req) {
        write_http_error(&mut stream, 401, "Unauthorized", &cors, "invalid or missing API key");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let t = meta.telemetry.snapshot();
            let body = format!(
                "{{\"status\":\"ok\",\"engine\":{},\"backend\":{},\"gpu\":{},\"arch\":{},\"tp\":1,\"allreduce\":{},\"model\":{},\"max_context\":{},\"max_seq\":{},\"kv_mode\":{},\"kv_compression\":{:.2},\"engine_ready\":true,\"zero_cuda\":true,\"uptime_sec\":{:.1}}}",
                json_quote(&meta.engine_name),
                json_quote(&meta.backend_tag),
                json_quote(&meta.arch_desc),
                json_quote(meta.arch_tag),
                json_quote(meta.allreduce_label),
                json_quote(&meta.model_id),
                meta.max_seq,
                meta.max_seq,
                json_quote(meta.kv_mode),
                meta.kv_compression,
                t.uptime_sec,
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("GET", "/api/metrics") => {
            let t = meta.telemetry.snapshot();
            let body = format!(
                "{{\"engine\":{},\"model\":{},\"arch\":{},\"tp\":1,\"allreduce\":{},\"max_context\":{},\"max_seq\":{},\"kv_mode\":{},\"kv_compression\":{:.2},\"engine_ready\":true,\"zero_cuda\":true,\"uptime_sec\":{:.1},\"active_requests\":{},\"total_requests\":{},\"requests_total\":{},\"total_tokens_generated\":{},\"last_decode_tok_s\":{:.2},\"last_prefill_tok_s\":{:.2},\"last_prompt_tokens\":{},\"last_completion_tokens\":{},\"prefix_cache_hits\":0,\"cached_tokens_total\":0,\"tool_calls_total\":{}}}",
                json_quote(&meta.engine_name),
                json_quote(&meta.model_id),
                json_quote(meta.arch_tag),
                json_quote(meta.allreduce_label),
                meta.max_seq,
                meta.max_seq,
                json_quote(meta.kv_mode),
                meta.kv_compression,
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
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"owned_by\":\"dyalith-pascal\",\"max_context\":{}}}]}}",
                json_quote(&meta.model_id),
                meta.max_seq,
            );
            write_http_json(&mut stream, 200, "OK", &cors, &body);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let is_chat = req.path == "/v1/chat/completions";
            let json = match parse_json(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    write_http_error(&mut stream, 400, "Bad Request", &cors, &format!("JSON parse error: {e}"));
                    return;
                }
            };
            let stream_sse = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            let sp = parse_sampling(&json, &cfg.default_sampling);
            let tools_json: Vec<String> = json
                .get("tools")
                .and_then(|v| v.as_arr())
                .map(|arr| arr.iter().map(json_val_to_string).collect())
                .unwrap_or_default();
            let prompt = if is_chat {
                let Some(arr) = json.get("messages").and_then(|v| v.as_arr()) else {
                    write_http_error(&mut stream, 400, "Bad Request", &cors, "missing messages array");
                    return;
                };
                let (sys, msgs) = parse_openai_messages(arr);
                format_qwen35_chat_history(sys.as_deref(), &tools_json, &msgs)
            } else {
                json.get("prompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            };

            let req_id = format!("chatcmpl-pascal-{}", PASCAL_REQ_ID.fetch_add(1, Ordering::Relaxed));
            let created = unix_ts();
            let mut rng = SimpleRng::new(sp.seed.unwrap_or(created));
            let _active_guard = meta.telemetry.begin_request();

            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let model_id = meta.model_id.clone();
            let prompt_toks = st.engine.tokenizer.encode(&prompt);
            let max_seq = st.engine.max_seq();
            if prompt_toks.is_empty() || prompt_toks.len() >= max_seq {
                write_http_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    &cors,
                    &format!("prompt tokens {} out of range 1..{}", prompt_toks.len(), max_seq),
                );
                return;
            }
            let PascalServerState { dev, engine } = &mut *st;
            if let Err(e) = engine.reset_state(dev) {
                write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                return;
            }

            if stream_sse && write_sse_headers(&mut stream, &cors).is_err() {
                return;
            }

            let t0 = Instant::now();
            let prefill_t0 = Instant::now();
            let mut pos = 0u32;
            let mut next_tok = 0u32;
            for (idx, &tid) in prompt_toks.iter().enumerate() {
                let is_last = idx + 1 == prompt_toks.len();
                let res = if is_last && sp.temperature > 0.0 {
                    engine
                        .step_token_logits(dev, tid, pos)
                        .map(|logits| sample_logits(&logits, &sp, &mut rng))
                } else {
                    engine
                        .step_token(dev, tid, pos, is_last, true)
                        .map(|(t, _)| t)
                };
                match res {
                    Ok(t) => next_tok = t,
                    Err(e) => {
                        if !stream_sse {
                            write_http_error(&mut stream, 500, "Internal Server Error", &cors, &e);
                        }
                        return;
                    }
                }
                pos += 1;
            }
            let prefill_s = prefill_t0.elapsed().as_secs_f64();

            let max_gen = sp.max_tokens.min(max_seq.saturating_sub(pos as usize));
            let mut gen_ids = Vec::with_capacity(max_gen);
            let mut emitted_len = 0usize;
            let mut finish_reason = "length";
            let mut parser = ToolStreamParser::new();
            let mut saw_tool_calls = false;
            let mut sse_write_err = false;
            let mut content_out = String::new();
            let mut reasoning_out = String::new();
            let mut tool_calls_out: Vec<ParsedToolCall> = Vec::new();
            let decode_t0 = Instant::now();

            let mut handle_events = |stream: &mut TcpStream, evs: Vec<ParsedStreamEvent>| -> bool {
                for ev in evs {
                    if stream_sse {
                        let delta_json = match ev {
                            ParsedStreamEvent::ContentDelta(s) => {
                                if s.is_empty() {
                                    continue;
                                }
                                if is_chat {
                                    format!("{{\"content\":{}}}", json_quote(&s))
                                } else {
                                    s
                                }
                            }
                            ParsedStreamEvent::ReasoningDelta(s) => {
                                if s.is_empty() || !is_chat {
                                    continue;
                                }
                                format!("{{\"reasoning_content\":{}}}", json_quote(&s))
                            }
                            ParsedStreamEvent::ToolCallDelta(tc) => {
                                saw_tool_calls = true;
                                meta.telemetry.add_tool_calls(1);
                                if !is_chat {
                                    continue;
                                }
                                format!("{{\"tool_calls\":[{}]}}", format_tool_call_json(&tc, true))
                            }
                        };
                        let line = if is_chat {
                            format!(
                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{delta_json},\"finish_reason\":null}}]}}\n\n",
                                json_quote(&req_id),
                                json_quote(&model_id),
                            )
                        } else {
                            format!(
                                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}\n\n",
                                json_quote(&req_id),
                                json_quote(&model_id),
                                json_quote(&delta_json),
                            )
                        };
                        if write_chunk(stream, line.as_bytes()).is_err() {
                            return false;
                        }
                    } else {
                        match ev {
                            ParsedStreamEvent::ContentDelta(s) => content_out.push_str(&s),
                            ParsedStreamEvent::ReasoningDelta(s) => reasoning_out.push_str(&s),
                            ParsedStreamEvent::ToolCallDelta(tc) => {
                                saw_tool_calls = true;
                                meta.telemetry.add_tool_calls(1);
                                tool_calls_out.push(tc);
                            }
                        }
                    }
                }
                true
            };

            for _ in 0..max_gen {
                if engine.is_eos(next_tok) {
                    finish_reason = "stop";
                    break;
                }
                gen_ids.push(next_tok);
                if is_chat {
                    let full_text = engine.tokenizer.decode(&gen_ids);
                    if let Some(delta) = full_text.get(emitted_len..) {
                        if !delta.is_empty() {
                            emitted_len = full_text.len();
                            if !handle_events(&mut stream, parser.push(delta)) {
                                sse_write_err = true;
                                break;
                            }
                        }
                    }
                } else if stream_sse {
                    let full_text = engine.tokenizer.decode(&gen_ids);
                    if let Some(delta) = full_text.get(emitted_len..) {
                        if !delta.is_empty() {
                            emitted_len = full_text.len();
                            let ev = format!(
                                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}\n\n",
                                json_quote(&req_id),
                                json_quote(&model_id),
                                json_quote(delta),
                            );
                            if write_chunk(&mut stream, ev.as_bytes()).is_err() {
                                sse_write_err = true;
                                break;
                            }
                        }
                    }
                }
                if (pos as usize) >= max_seq {
                    break;
                }
                let res = if sp.temperature > 0.0 {
                    engine
                        .step_token_logits(dev, next_tok, pos)
                        .map(|logits| sample_logits(&logits, &sp, &mut rng))
                } else {
                    engine
                        .step_token(dev, next_tok, pos, true, true)
                        .map(|(t, _)| t)
                };
                match res {
                    Ok(t) => next_tok = t,
                    Err(_) => break,
                }
                pos += 1;
            }

            let decode_s = decode_t0.elapsed().as_secs_f64();
            meta.telemetry.record_generation(
                prompt_toks.len(),
                prompt_toks.len(),
                gen_ids.len(),
                prefill_s,
                decode_s,
            );

            if sse_write_err {
                return;
            }
            if is_chat && !handle_events(&mut stream, parser.finish()) {
                return;
            }
            if saw_tool_calls {
                finish_reason = "tool_calls";
            }

            let elapsed_s = t0.elapsed().as_secs_f64();
            let raw_text = engine.tokenizer.decode(&gen_ids);
            if stream_sse {
                let done_ev = if is_chat {
                    format!(
                        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
                        json_quote(&req_id),
                        json_quote(&model_id),
                        json_quote(finish_reason),
                    )
                } else {
                    format!(
                        "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]}}\n\ndata: [DONE]\n\n",
                        json_quote(&req_id),
                        json_quote(&model_id),
                        json_quote(finish_reason),
                    )
                };
                let _ = write_chunk(&mut stream, done_ev.as_bytes());
                let _ = write_chunk_end(&mut stream);
            } else {
                let body = if is_chat {
                    let content_trim = content_out.trim();
                    let content_field = if content_trim.is_empty() && !tool_calls_out.is_empty() {
                        "null".to_string()
                    } else {
                        json_quote(content_trim)
                    };
                    let reasoning_field = if reasoning_out.is_empty() {
                        String::new()
                    } else {
                        format!(",\"reasoning_content\":{}", json_quote(&reasoning_out))
                    };
                    let tool_calls_field = if tool_calls_out.is_empty() {
                        String::new()
                    } else {
                        let items: Vec<String> = tool_calls_out
                            .iter()
                            .map(|tc| format_tool_call_json(tc, false))
                            .collect();
                        format!(",\"tool_calls\":[{}]", items.join(","))
                    };
                    format!(
                        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_field}{reasoning_field}{tool_calls_field}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"total_s\":{:.3}}}}}",
                        json_quote(&req_id),
                        json_quote(&model_id),
                        json_quote(finish_reason),
                        prompt_toks.len(),
                        gen_ids.len(),
                        prompt_toks.len() + gen_ids.len(),
                        elapsed_s,
                    )
                } else {
                    format!(
                        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                        json_quote(&req_id),
                        json_quote(&model_id),
                        json_quote(&raw_text),
                        json_quote(finish_reason),
                        prompt_toks.len(),
                        gen_ids.len(),
                        prompt_toks.len() + gen_ids.len(),
                    )
                };
                write_http_json(&mut stream, 200, "OK", &cors, &body);
            }
        }
        _ => write_http_error(&mut stream, 404, "Not Found", &cors, "endpoint not found"),
    }
}

/// Start the OpenAI-compatible HTTP/1.1 + SSE server for a Qwen3.5 GGUF model on Maxwell (`sm_50`/`sm_52`) or Pascal (`sm_60`/`sm_61`).
pub fn run_qwen35_pascal_http_server(cfg: MayaConfig) -> Result<(), String> {
    install_graceful_shutdown_handlers();
    let req_gpu = cfg.gpus.first().copied();
    let mut dev = VoltaDevice::open_maxwell_or_pascal(req_gpu)?;
    let default_seq = default_sm6x_max_seq_for_vram(dev.family(), dev.card.fb_mib);
    let max_seq = if matches!(
        cfg.kv_cache_mode,
        dyalith_config::maya_config::KvCacheMode::Fp32
    ) {
        if cfg.max_context > 0 && cfg.max_context <= 65_536 {
            cfg.max_context.min(default_seq.saturating_mul(2).max(4096))
        } else {
            default_seq
        }
    } else if cfg.max_context > 0 {
        cfg.max_context.clamp(1024, 262_144)
    } else {
        default_seq.max(65_536)
    };
    let arch_desc = format!(
        "/dev/nvidia{} ({}, {} MiB)",
        dev.card.minor,
        dev.card.arch_label(),
        dev.card.fb_mib
    );
    let model_id = std::path::Path::new(&cfg.model_dir)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Qwen3.5-Pascal")
        .to_string();

    println!(
        "=== Dyalith {} Qwen3.5 OpenAI HTTP/SSE Server (ZERO CUDA) ===",
        if dev.is_maxwell() {
            "Maxwell (sm_50/sm_52)"
        } else {
            "Pascal (sm_60/sm_61)"
        }
    );
    println!("  GPU      : {arch_desc}");
    println!("  Model    : {} (max_seq={max_seq})", cfg.model_dir);
    let engine = Sm6xQwen35Engine::load_model_with_options(
        &mut dev,
        &cfg.model_dir,
        max_seq,
        cfg.kv_cache_mode,
        cfg.embd_mmap_mode,
    )?;
    println!(
        "  Loaded   : {:.2} GiB weights + {:.1} MiB state in {:.2}s | {} ops/tok | AllReduce={:?}",
        engine.total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        engine.total_state_bytes as f64 / (1024.0 * 1024.0),
        engine.load_time_s,
        engine.ops_per_decode_token(),
        engine.allreduce_mode(),
    );

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr).map_err(|e| format!("bind {bind_addr}: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking {bind_addr}: {e}"))?;
    println!("  [READY] Listening on http://{bind_addr} (POST /v1/chat/completions, GET /v1/models, GET /health, GET /api/metrics)");

    let arch_tag = engine.target().arch_tag();
    let arch_compact = arch_tag.replace('_', "");
    let kv_plan = engine.kv_plan();
    let allreduce_label = match format!("{:?}", engine.allreduce_mode()).as_str() {
        "ZeroAllReduceTp1" => "none(tp1)",
        "PinnedHostAr" => "pinned_host_ar",
        "P2pBar1" => "p2p_bar1",
        _ => "unknown",
    };
    let meta = Arc::new(PascalServerMeta {
        engine_name: format!("dyalith-pascal-{arch_compact}"),
        backend_tag: format!("pascal-{arch_tag}"),
        arch_tag,
        arch_desc,
        allreduce_label,
        model_id,
        max_seq: engine.max_seq(),
        kv_mode: kv_plan.effective_mode.as_str(),
        kv_compression: kv_plan.compression_ratio,
        telemetry: ServerTelemetry::new(),
    });
    let state = Arc::new(Mutex::new(PascalServerState { dev, engine }));
    let cfg_arc = Arc::new(cfg);

    while !shutdown_requested() {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let st_cl = Arc::clone(&state);
                let meta_cl = Arc::clone(&meta);
                let cfg_cl = Arc::clone(&cfg_arc);
                let _ = thread::spawn(move || handle_connection(stream, st_cl, meta_cl, cfg_cl));
            }
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                eprintln!("[WARN] accept error: {e}");
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
    println!("[SHUTDOWN] Dyalith Pascal Qwen3.5 server stopped cleanly.");
    Ok(())
}
