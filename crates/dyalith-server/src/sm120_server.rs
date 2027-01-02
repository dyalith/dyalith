//! Pure-Rust (`std`-only, ZERO CUDA, ZERO external crates) OpenAI + `dyatop` + WebUI HTTP/1.1 + SSE
//! Server powered by Dyalith's bare-metal Blackwell (`sm_120a`) `Sm120Qwen35Engine`.
//!
//! Endpoints:
//! - `GET  /`                     Embedded zero-CDN dark WebUI
//! - `GET  /health`               Liveness & Blackwell `sm_120a` engine metadata (`zero_cuda: true`)
//! - `GET  /v1/models`            OpenAI model list with loaded GGUF model name & context length
//! - `POST /v1/chat/completions`  OpenAI Chat Completions (SSE streaming + non-streaming,
//!                                `reasoning_content`, OpenAI `prediction`, `SamDrafter`, `prompt_guard`)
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
use dyalith_engine::ds4_engine::{ChatMessage, PromptInput, RECENT_REQUESTS_CAP};
use dyalith_engine::qwen35_sm120_engine::{Qwen35SpecStats, Sm120Qwen35Engine};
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
use crate::webui::WEBUI_HTML;

/// Format OpenAI `ChatMessage` turns into Qwen3.5 ChatML (`<|im_start|>role\n...<|im_end|>\n`).
pub fn format_qwen35_chat_prompt(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::with_capacity(512);
    for m in messages {
        let role = if m.role.eq_ignore_ascii_case("developer") {
            "system"
        } else {
            m.role.as_str()
        };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        if role == "assistant" {
            if let Some(ref rc) = m.reasoning_content {
                if !rc.is_empty() {
                    out.push_str("<think>\n");
                    out.push_str(rc);
                    out.push_str("\n</think>\n\n");
                }
            }
        }
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    if enable_thinking {
        out.push_str("<|im_start|>assistant\n<think>\n");
    } else {
        out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
    out
}

/// Derive a clean OpenAI model identifier from a `.gguf` file path.
pub fn model_id_from_gguf_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Qwen3.5-sm120")
        .to_string()
}

#[derive(Clone, Debug)]
struct Sm120RecentReq {
    req_id: u64,
    prompt_tokens: usize,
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
        format!(
            "{{\"req_id\":{},\"slot\":0,\"ctx_pos\":{},\"prompt_tokens\":{},\"prefix_reuse\":0,\"prefill_tok\":{},\"prefill_tok_s\":{:.2},\"ttft_ms\":{:.2},\"gen_tok\":{},\"think_tok\":0,\"decode_tok_s\":{:.2},\"dspark_accept\":{:.2},\"suffix_hits\":{},\"copy_draft_tok\":0,\"coupled\":false,\"reasoning_effort\":{},\"reasoning_budget\":0,\"gpu_hit\":1.0,\"cold_per_l\":0.0,\"temp\":{:.2},\"status\":{}}}",
            self.req_id,
            self.prompt_tokens + self.gen_tok,
            self.prompt_tokens,
            self.prompt_tokens,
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
    total_requests: AtomicU64,
    aborted_requests: AtomicU64,
    total_tokens_generated: AtomicU64,
    total_prefill_tokens: AtomicU64,
    total_spec_steps: AtomicU64,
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
    Delta { text: String, is_reasoning: bool },
    Done {
        finish_reason: String,
        reasoning_text: String,
        content_text: String,
        stats: Qwen35SpecStats,
    },
    Error(String),
}

struct Sm120Job {
    req_id: u64,
    prompt_text: String,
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
        let total_req = m.total_requests.load(Ordering::Relaxed);
        let aborted = m.aborted_requests.load(Ordering::Relaxed);
        let total_gen = m.total_tokens_generated.load(Ordering::Relaxed);
        let total_pf = m.total_prefill_tokens.load(Ordering::Relaxed);
        let spec_steps = m.total_spec_steps.load(Ordering::Relaxed);
        let ls = m.last_stats.lock().unwrap();
        let (pg_flagged, pg_blocked) = prompt_guard_metrics();
        format!(
            "{{\"uptime_sec\":{:.1},\"active_requests\":{},\"active_batch_size\":{},\"total_requests\":{},\"requests_total\":{},\"aborted_requests\":{},\"total_tokens_generated\":{},\"last_decode_tok_s\":{:.2},\"last_prefill_tok_s\":{:.2},\"last_ttft_ms\":{:.2},\"last_prompt_tokens\":{},\"last_completion_tokens\":{},\"active_prefill_done\":0,\"active_prefill_total\":0,\"active_prefill_tok_s\":0.0,\"total_prefill_tokens\":{},\"last_reasoning_effort\":{},\"last_reasoning_budget\":0,\"last_dspark_avg_accept\":{:.2},\"total_suffix_hits\":{},\"total_loop_guard_triggers\":0,\"gpu_hit_rate\":1.0,\"avg_cold_experts_per_layer\":0.0,\"lru_resident\":1,\"lru_capacity\":1,\"slot_positions\":[0],\"cont_batch_steps\":0,\"tree_spec_steps\":{},\"tree_spec_avg_nodes\":0.0,\"tree_spec_avg_accept\":{:.2},\"warm_ced_inline_runs\":0,\"warm_ced_skipped_toks\":0,\"decode_jitter_p50_us\":0.0,\"decode_jitter_p99_us\":0.0,\"engram_ram_gib\":0.0,\"sys_prefix_hits\":0,\"prefix_cache_hits\":0,\"cached_tokens_total\":0,\"tool_calls_total\":0,\"kv_mode\":\"resident\",\"kv_format\":\"fp32+deltanet\",\"max_context\":{},\"max_seq\":{},\"engine\":\"dyalith-sm120\",\"model\":{},\"arch\":\"sm_120a\",\"tp\":1,\"allreduce\":\"none(tp1)\",\"gpu\":{},\"engine_ready\":true,\"zero_cuda\":true,\"weight_bytes\":{},\"ops_per_tok\":{},\"prompt_guard_mode\":{},\"prompt_guard_flagged\":{},\"prompt_guard_blocked\":{}}}",
            uptime,
            active,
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
            spec_steps,
            ls.last_spec_accept,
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
        format!(
            "{{\"status\":\"ok\",\"engine\":\"dyalith-sm120\",\"arch\":\"sm_120a\",\"gpu\":{},\"model\":{},\"tp\":1,\"allreduce\":\"none(tp1)\",\"engine_ready\":true,\"zero_cuda\":true,\"gpus\":1,\"max_context\":{},\"max_seq\":{},\"native_max_context\":{},\"kv_mode\":\"resident\",\"kv_format\":\"fp32+deltanet\",\"uptime_sec\":{:.1}}}",
            json_quote(&self.arch_label),
            json_quote(&self.model_id),
            self.max_seq,
            self.max_seq,
            self.max_seq,
            uptime,
        )
    }
}

fn format_sm120_timings(st: &Qwen35SpecStats) -> String {
    format!(
        "{{\"prompt_n\":{},\"prompt_ms\":{:.2},\"prompt_per_second\":{:.2},\"predicted_n\":{},\"predicted_ms\":{:.2},\"predicted_per_second\":{:.2},\"ttft_ms\":{:.2},\"m1_steps\":{},\"spec_m16_steps\":{},\"spec_m32_steps\":{},\"rollbacks\":{},\"mean_tokens_per_step\":{:.2}}}",
        st.prompt_tokens,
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

fn format_sm120_chat_sse(
    id: &str,
    created: u64,
    model_id: &str,
    reasoning_delta: Option<&str>,
    content_delta: Option<&str>,
    finish_reason: Option<&str>,
    stats: Option<&Qwen35SpecStats>,
) -> String {
    let mut delta_fields = Vec::new();
    if let Some(r) = reasoning_delta {
        delta_fields.push(format!("\"reasoning_content\":{}", json_quote(r)));
    }
    if let Some(c) = content_delta {
        delta_fields.push(format!("\"content\":{}", json_quote(c)));
    }
    let fr = match finish_reason {
        Some(f) => json_quote(f),
        None => "null".to_string(),
    };
    let extra = match stats {
        Some(st) => format!(
            ",\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{}",
            st.prompt_tokens,
            st.generated_tokens,
            st.prompt_tokens + st.generated_tokens,
            format_sm120_timings(st),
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
            let prompt_text = format_qwen35_chat_prompt(msgs, enable_thinking);
            let req_seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            let id = format!("chatcmpl-sm120-{req_seq}");
            let created = unix_ts();
            let use_spec = gen_req.use_dspark.unwrap_or(cfg.use_dspark);
            let (tx, rx) = mpsc::channel();
            let cancel = Arc::clone(&gen_req.cancel);
            let job = Sm120Job {
                req_id: req_seq,
                prompt_text,
                sampling: gen_req.sampling,
                use_spec,
                start_in_think: enable_thinking,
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
            if state.job_tx.lock().unwrap().send(job).is_err() {
                write_error(&mut stream, 503, "Service Unavailable", &cors, "GPU worker shut down");
                return;
            }

            let mut disc_guard = DisconnectGuard::spawn(&stream, Arc::clone(&cancel));
            if !is_stream {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::Delta { .. } => {}
                        Sm120StreamMsg::Done {
                            finish_reason,
                            reasoning_text,
                            content_text,
                            stats,
                        } => {
                            disc_guard.disarm();
                            let rc_field = if reasoning_text.is_empty() {
                                String::new()
                            } else {
                                format!(",\"reasoning_content\":{}", json_quote(&reasoning_text))
                            };
                            let body = format!(
                                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{}}}",
                                json_quote(&id),
                                created,
                                json_quote(&state.model_id),
                                json_quote(&content_text),
                                rc_field,
                                json_quote(&finish_reason),
                                stats.prompt_tokens,
                                stats.generated_tokens,
                                stats.prompt_tokens + stats.generated_tokens,
                                format_sm120_timings(&stats),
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
                let disarm_sig = disc_guard.disarm_signal();
                let mut sent_eof = false;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::Delta { text, is_reasoning } => {
                            let line = if is_reasoning {
                                format_sm120_chat_sse(&id, created, &state.model_id, Some(&text), None, None, None)
                            } else {
                                format_sm120_chat_sse(&id, created, &state.model_id, None, Some(&text), None, None)
                            };
                            if write_http_chunk(&mut stream, line.as_bytes()).is_err() || stream.flush().is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Sm120StreamMsg::Done { finish_reason, stats, .. } => {
                            DisconnectGuard::signal_disarm(&disarm_sig);
                            let line = format_sm120_chat_sse(
                                &id,
                                created,
                                &state.model_id,
                                None,
                                None,
                                Some(&finish_reason),
                                Some(&stats),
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
                prompt_text,
                sampling: gen_req.sampling,
                use_spec,
                start_in_think: false,
                reasoning_effort_label: "none".to_string(),
                prediction_text: None,
                cancel: Arc::clone(&cancel),
                tx,
            };
            if state.job_tx.lock().unwrap().send(job).is_err() {
                write_error(&mut stream, 503, "Service Unavailable", &cors, "GPU worker shut down");
                return;
            }

            let mut disc_guard = DisconnectGuard::spawn(&stream, Arc::clone(&cancel));
            if !is_stream {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        Sm120StreamMsg::Delta { .. } => {}
                        Sm120StreamMsg::Done { finish_reason, content_text, stats, .. } => {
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
                                format_sm120_timings(&stats),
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
                        Sm120StreamMsg::Delta { text, .. } => {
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
                        Sm120StreamMsg::Done { finish_reason, stats, .. } => {
                            DisconnectGuard::signal_disarm(&disarm_sig);
                            let line = format!(
                                "data: {{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}],\"timings\":{}}}\n\n",
                                json_quote(&id),
                                created,
                                json_quote(&state.model_id),
                                json_quote(&finish_reason),
                                format_sm120_timings(&stats),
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

/// Boot the bare-metal Blackwell (`sm_120a`) `Sm120Qwen35Engine` on a dedicated GPU worker thread
/// and run the multi-threaded OpenAI HTTP/1.1 + SSE + WebUI + `dyatop` server (0 CUDA, 0 crates).
pub fn run_sm120_http_server(
    cfg: MayaConfig,
    gguf_path: &Path,
    gpu: Option<usize>,
    max_seq: usize,
) -> Result<(), String> {
    install_graceful_shutdown_handlers();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let model_id = model_id_from_gguf_path(gguf_path);
    let max_seq_clamped = max_seq.clamp(512, 32768);
    let gguf_owned = gguf_path.to_path_buf();

    println!("=== Dyalith Blackwell (sm_120a) Pure-Rust OpenAI + SSE Server (ZERO CUDA, ZERO Crates) ===");
    println!(
        "  Bind: http://{bind_addr} | GGUF: {} | max_seq={max_seq_clamped} | SamDrafter={}",
        gguf_owned.display(),
        cfg.use_dspark,
    );

    let (ready_tx, ready_rx) = mpsc::channel::<Result<(String, usize, usize, f64), String>>();
    let (job_tx, job_rx) = mpsc::channel::<Sm120Job>();
    let metrics = Arc::new(Sm120MetricsState {
        started_at: Instant::now(),
        active_requests: AtomicU64::new(0),
        total_requests: AtomicU64::new(0),
        aborted_requests: AtomicU64::new(0),
        total_tokens_generated: AtomicU64::new(0),
        total_prefill_tokens: AtomicU64::new(0),
        total_spec_steps: AtomicU64::new(0),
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
        let mut eng = match Sm120Qwen35Engine::load_gguf(&mut dev, &gguf_owned, max_seq_clamped) {
            Ok(e) => e,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let ops_per_tok = eng.ops_per_decode_token();
        let _ = ready_tx.send(Ok((arch_label, eng.total_weight_bytes, ops_per_tok, eng.load_time_s)));

        while let Ok(job) = job_rx.recv() {
            if job.cancel.load(Ordering::Relaxed) {
                worker_metrics.aborted_requests.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            worker_metrics.active_requests.fetch_add(1, Ordering::Relaxed);
            worker_metrics.total_requests.fetch_add(1, Ordering::Relaxed);

            let prompt_tokens = eng.tokenizer.encode(&job.prompt_text);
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
            let pred_tokens = job
                .prediction_text
                .as_deref()
                .map(|s| eng.tokenizer.encode(s));
            let tx_stream = job.tx.clone();
            let res = eng.generate_stream_sampled(
                &mut dev,
                &prompt_tokens,
                &job.sampling,
                job.use_spec,
                job.start_in_think,
                pred_tokens.as_deref(),
                &job.cancel,
                |delta, is_reasoning| {
                    let _ = tx_stream.send(Sm120StreamMsg::Delta {
                        text: delta.to_string(),
                        is_reasoning,
                    });
                },
            );

            worker_metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
            match res {
                Ok((finish_reason, reasoning_text, content_text, stats)) => {
                    if finish_reason == "cancelled" {
                        worker_metrics.aborted_requests.fetch_add(1, Ordering::Relaxed);
                    }
                    worker_metrics
                        .total_tokens_generated
                        .fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
                    worker_metrics
                        .total_prefill_tokens
                        .fetch_add(stats.prompt_tokens as u64, Ordering::Relaxed);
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
                        reasoning_text,
                        content_text,
                        stats,
                    });
                }
                Err(e) => {
                    let _ = job.tx.send(Sm120StreamMsg::Error(e));
                }
            }
        }
    });

    let (arch_label, total_weight_bytes, ops_per_tok, load_s) = ready_rx
        .recv()
        .map_err(|_| "Blackwell GPU worker panicked during startup".to_string())??;

    println!(
        "  [OK] Loaded {model_id} on {arch_label} in {load_s:.2}s ({:.2} GiB VRAM, {ops_per_tok} fused sm_120a ops/doorbell)",
        total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let state = Arc::new(Sm120ServerState {
        cfg,
        model_id,
        arch_label,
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

        let p_think = format_qwen35_chat_prompt(&msgs, true);
        assert!(p_think.ends_with("<|im_start|>assistant\n<think>\n"));

        assert_eq!(
            model_id_from_gguf_path(Path::new("/home/eric/models/Qwen3.5-9B-Q4_K_M.gguf")),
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
        let sse = format_sm120_chat_sse("chatcmpl-sm120-1", 1700000000, "Qwen3.5-9B-Q4_K_M", None, Some("hi"), None, None);
        assert!(sse.starts_with("data: {") && sse.ends_with("\n\n"));
        let payload = sse.strip_prefix("data: ").unwrap().trim();
        let parsed = parse_json(payload.as_bytes()).expect("valid SSE chunk JSON");
        assert_eq!(parsed.get("model").and_then(|v| v.as_str()), Some("Qwen3.5-9B-Q4_K_M"));

        let fin = format_sm120_chat_sse("chatcmpl-sm120-1", 1700000000, "Qwen3.5-9B-Q4_K_M", None, None, Some("stop"), Some(&st));
        let fin_p = parse_json(fin.strip_prefix("data: ").unwrap().trim().as_bytes()).expect("valid final SSE JSON");
        assert!(fin_p.get("timings").is_some());
        assert!(fin_p.get("usage").is_some());
    }

    #[test]
    fn test_sm120_unified_health_and_metrics_json() {
        let (_tx, _rx) = mpsc::channel::<Sm120Job>();
        let metrics = Arc::new(Sm120MetricsState {
            started_at: Instant::now(),
            active_requests: AtomicU64::new(1),
            total_requests: AtomicU64::new(7),
            aborted_requests: AtomicU64::new(0),
            total_tokens_generated: AtomicU64::new(512),
            total_prefill_tokens: AtomicU64::new(1024),
            total_spec_steps: AtomicU64::new(12),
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
        assert_eq!(h.get("engine_ready").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(h.get("zero_cuda").and_then(|v| v.as_bool()), Some(true));

        let m = parse_json(state.format_metrics_json().as_bytes()).expect("valid /api/metrics JSON");
        assert_eq!(m.get("engine").and_then(|v| v.as_str()), Some("dyalith-sm120"));
        assert_eq!(m.get("model").and_then(|v| v.as_str()), Some("Qwen3.5-9B-Q4_K_M"));
        assert_eq!(m.get("tp").and_then(|v| v.as_f64()), Some(1.0));
        assert_eq!(m.get("allreduce").and_then(|v| v.as_str()), Some("none(tp1)"));
        assert_eq!(m.get("max_seq").and_then(|v| v.as_f64()), Some(8192.0));
        assert_eq!(m.get("kv_mode").and_then(|v| v.as_str()), Some("resident"));
        assert_eq!(m.get("engine_ready").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(m.get("total_requests").and_then(|v| v.as_f64()), Some(7.0));
        assert_eq!(m.get("requests_total").and_then(|v| v.as_f64()), Some(7.0));
        assert_eq!(m.get("last_prompt_tokens").and_then(|v| v.as_f64()), Some(128.0));
        assert_eq!(m.get("last_completion_tokens").and_then(|v| v.as_f64()), Some(64.0));
        assert_eq!(m.get("prefix_cache_hits").and_then(|v| v.as_f64()), Some(0.0));
        assert_eq!(m.get("cached_tokens_total").and_then(|v| v.as_f64()), Some(0.0));
        assert_eq!(m.get("tool_calls_total").and_then(|v| v.as_f64()), Some(0.0));
    }
}
