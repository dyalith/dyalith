//! Zero-dependency HTTP/1.1 client and minimal JSON extractor for Dyalith endpoints
//! (`/health`, `/api/metrics`, `/api/recent_requests`). Never logs or exposes API keys.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct HealthSnapshot {
    pub engine: String,
    pub model: String,
    pub arch: String,
    pub tp: u64,
    pub allreduce: String,
    pub kv_mode: String,
    pub zero_cuda: bool,
    pub max_context: u64,
    pub engine_ready: bool,
    pub uptime_sec: f64,
}

#[derive(Debug, Clone, Default)]
pub struct MetricsSnapshot {
    pub engine: String,
    pub model: String,
    pub arch: String,
    pub tp: u64,
    pub allreduce: String,
    pub zero_cuda: bool,
    pub engine_ready: bool,
    pub uptime_sec: f64,
    pub active_requests: u64,
    pub active_batch_size: u64,
    pub total_requests: u64,
    pub aborted_requests: u64,
    pub total_tokens_generated: u64,
    pub last_decode_tok_s: f64,
    pub last_prefill_tok_s: f64,
    pub last_ttft_ms: f64,
    pub last_prompt_tokens: u64,
    pub last_completion_tokens: u64,
    pub active_prefill_done: u64,
    pub active_prefill_total: u64,
    pub active_prefill_tok_s: f64,
    pub total_prefill_tokens: u64,
    pub last_reasoning_effort: String,
    pub last_reasoning_budget: u64,
    pub last_dspark_avg_accept: f64,
    pub total_suffix_hits: u64,
    pub total_loop_guard_triggers: u64,
    pub gpu_hit_rate: f64,
    pub avg_cold_experts_per_layer: f64,
    pub lru_resident: u64,
    pub lru_capacity: u64,
    pub slot_positions: Vec<u64>,
    pub cont_batch_steps: u64,
    pub tree_spec_steps: u64,
    pub tree_spec_avg_nodes: f64,
    pub tree_spec_avg_accept: f64,
    pub warm_ced_inline_runs: u64,
    pub warm_ced_skipped_toks: u64,
    pub decode_jitter_p50_us: f64,
    pub decode_jitter_p99_us: f64,
    pub engram_ram_gib: f64,
    pub sys_prefix_hits: u64,
    pub prefix_cache_hits: u64,
    pub cached_tokens_total: u64,
    pub tool_calls_total: u64,
    pub kv_format: String,
    pub kv_mode: String,
    pub max_context: u64,
}

/// Returns `true` when `engine` identifies the DeepSeek-V4 (`ds4_engine`) server
/// (or is empty before the first `/health` or `/api/metrics` response).
pub fn is_ds4_engine(engine: &str) -> bool {
    let e = engine.trim().to_ascii_lowercase();
    e.is_empty() || e == "dyalith" || e.starts_with("dyalith-ds4")
}

#[derive(Debug, Clone, Default)]
pub struct RecentRequest {
    pub req_id: u64,
    pub slot: u64,
    pub ctx_pos: u64,
    pub prompt_tokens: u64,
    pub prefix_reuse: u64,
    pub prefill_tok: u64,
    pub prefill_tok_s: f64,
    pub ttft_ms: f64,
    pub gen_tok: u64,
    pub think_tok: u64,
    pub decode_tok_s: f64,
    pub dspark_accept: f64,
    pub suffix_hits: u64,
    pub copy_draft_tok: u64,
    pub coupled: bool,
    pub reasoning_effort: String,
    pub reasoning_budget: u64,
    pub gpu_hit: f64,
    pub cold_per_l: f64,
    pub temp: f64,
    pub status: String,
}

pub struct HttpClient {
    host_port: String,
    api_key: Option<String>,
    timeout: Duration,
}

fn parse_host_port(base_url: &str) -> String {
    let stripped = base_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    if stripped.starts_with('[') {
        if stripped.contains("]:") {
            stripped.to_string()
        } else {
            format!("{stripped}:80")
        }
    } else if stripped.contains(':') {
        stripped.to_string()
    } else {
        format!("{stripped}:80")
    }
}

impl HttpClient {
    #[cfg(test)]
    pub fn new(base_url: &str, api_key: Option<String>) -> Self {
        Self::with_timeout(base_url, api_key, Duration::from_millis(1200))
    }

    pub fn with_timeout(base_url: &str, api_key: Option<String>, timeout: Duration) -> Self {
        Self {
            host_port: parse_host_port(base_url),
            api_key,
            timeout,
        }
    }

    pub fn set_endpoint(&mut self, base_url: &str, api_key: Option<String>) {
        self.host_port = parse_host_port(base_url);
        self.api_key = api_key;
    }

    pub fn set_api_key(&mut self, api_key: Option<String>) {
        self.api_key = api_key;
    }

    pub fn get_body(&self, path: &str) -> Result<String, String> {
        let addr = self
            .host_port
            .to_socket_addrs()
            .map_err(|e| format!("resolve {}: {e}", self.host_port))?
            .next()
            .ok_or_else(|| format!("no address for {}", self.host_port))?;

        let mut stream = TcpStream::connect_timeout(&addr, self.timeout)
            .map_err(|e| format!("connect {}: {e}", self.host_port))?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let mut req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: application/json\r\n",
            self.host_port
        );
        if let Some(ref k) = self.api_key {
            if !k.is_empty() {
                req.push_str(&format!("Authorization: Bearer {k}\r\n"));
            }
        }
        req.push_str("\r\n");

        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("write {path}: {e}"))?;

        let mut buf = Vec::with_capacity(16384);
        stream
            .read_to_end(&mut buf)
            .map_err(|e| format!("read {path}: {e}"))?;

        let raw = String::from_utf8_lossy(&buf);
        let Some(split_pos) = raw.find("\r\n\r\n") else {
            return Err("malformed HTTP response".to_string());
        };
        let headers = &raw[..split_pos];
        let body = &raw[split_pos + 4..];

        let status_line = headers.lines().next().unwrap_or("");
        if !status_line.contains(" 200 ") {
            return Err(format!("HTTP {status_line}"));
        }

        if headers
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            Ok(decode_chunked(body))
        } else {
            Ok(body.to_string())
        }
    }

    pub fn fetch_health(&self) -> Result<HealthSnapshot, String> {
        let body = self.get_body("/health")?;
        parse_health_json(&body)
    }

    pub fn fetch_metrics(&self) -> Result<MetricsSnapshot, String> {
        let body = self.get_body("/api/metrics")?;
        parse_metrics_json(&body)
    }

    pub fn fetch_recent_requests(&self) -> Result<Vec<RecentRequest>, String> {
        let body = self.get_body("/api/recent_requests")?;
        let val = parse_json(&body)?;
        let arr = match val {
            JVal::Arr(a) => a,
            JVal::Obj(mut m) => match m.remove("requests").or_else(|| m.remove("recent_requests")) {
                Some(JVal::Arr(a)) => a,
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            if let JVal::Obj(obj) = item {
                out.push(RecentRequest {
                    req_id: j_u64(&obj, "req_id"),
                    slot: j_u64(&obj, "slot"),
                    ctx_pos: j_u64(&obj, "ctx_pos"),
                    prompt_tokens: j_u64(&obj, "prompt_tokens"),
                    prefix_reuse: j_u64(&obj, "prefix_reuse"),
                    prefill_tok: j_u64(&obj, "prefill_tok"),
                    prefill_tok_s: j_f64(&obj, "prefill_tok_s"),
                    ttft_ms: j_f64(&obj, "ttft_ms"),
                    gen_tok: j_u64(&obj, "gen_tok"),
                    think_tok: j_u64(&obj, "think_tok"),
                    decode_tok_s: j_f64(&obj, "decode_tok_s"),
                    dspark_accept: j_f64(&obj, "dspark_accept"),
                    suffix_hits: j_u64(&obj, "suffix_hits"),
                    copy_draft_tok: j_u64(&obj, "copy_draft_tok"),
                    coupled: j_bool(&obj, "coupled"),
                    reasoning_effort: j_str(&obj, "reasoning_effort"),
                    reasoning_budget: j_u64(&obj, "reasoning_budget"),
                    gpu_hit: j_f64(&obj, "gpu_hit"),
                    cold_per_l: j_f64(&obj, "cold_per_l"),
                    temp: j_f64(&obj, "temp"),
                    status: j_str(&obj, "status"),
                });
            }
        }
        Ok(out)
    }
}

pub fn parse_health_json(body: &str) -> Result<HealthSnapshot, String> {
    let obj = parse_json_object(body)?;
    let engine = {
        let e = j_str(&obj, "engine");
        if e.is_empty() {
            j_str(&obj, "backend")
        } else {
            e
        }
    };
    let arch = {
        let a = j_str(&obj, "arch");
        if a.is_empty() {
            j_str(&obj, "gpu")
        } else {
            a
        }
    };
    let kv_mode = {
        let k = j_str(&obj, "kv_mode");
        if k.is_empty() {
            j_str(&obj, "kv_format")
        } else {
            k
        }
    };
    let engine_ready = j_bool(&obj, "engine_ready") || j_str(&obj, "status") == "ok";
    Ok(HealthSnapshot {
        engine,
        model: j_str(&obj, "model"),
        arch,
        tp: j_u64(&obj, "tp"),
        allreduce: j_str(&obj, "allreduce"),
        kv_mode,
        zero_cuda: j_bool(&obj, "zero_cuda"),
        max_context: j_u64(&obj, "max_context").max(j_u64(&obj, "max_seq")),
        engine_ready,
        uptime_sec: j_f64(&obj, "uptime_sec"),
    })
}

pub fn parse_metrics_json(body: &str) -> Result<MetricsSnapshot, String> {
    let obj = parse_json_object(body)?;
    let kv_format = {
        let k = j_str(&obj, "kv_format");
        if k.is_empty() {
            j_str(&obj, "kv_mode")
        } else {
            k
        }
    };
    let kv_mode = {
        let k = j_str(&obj, "kv_mode");
        if k.is_empty() {
            j_str(&obj, "kv_format")
        } else {
            k
        }
    };
    Ok(MetricsSnapshot {
        engine: j_str(&obj, "engine"),
        model: j_str(&obj, "model"),
        arch: j_str(&obj, "arch"),
        tp: j_u64(&obj, "tp"),
        allreduce: j_str(&obj, "allreduce"),
        zero_cuda: j_bool(&obj, "zero_cuda"),
        engine_ready: j_bool(&obj, "engine_ready"),
        uptime_sec: j_f64(&obj, "uptime_sec"),
        active_requests: j_u64(&obj, "active_requests"),
        active_batch_size: j_u64(&obj, "active_batch_size"),
        total_requests: j_u64(&obj, "total_requests").max(j_u64(&obj, "requests_total")),
        aborted_requests: j_u64(&obj, "aborted_requests"),
        total_tokens_generated: j_u64(&obj, "total_tokens_generated"),
        last_decode_tok_s: j_f64(&obj, "last_decode_tok_s"),
        last_prefill_tok_s: j_f64(&obj, "last_prefill_tok_s"),
        last_ttft_ms: j_f64(&obj, "last_ttft_ms"),
        last_prompt_tokens: j_u64(&obj, "last_prompt_tokens"),
        last_completion_tokens: j_u64(&obj, "last_completion_tokens"),
        active_prefill_done: j_u64(&obj, "active_prefill_done"),
        active_prefill_total: j_u64(&obj, "active_prefill_total"),
        active_prefill_tok_s: j_f64(&obj, "active_prefill_tok_s"),
        total_prefill_tokens: j_u64(&obj, "total_prefill_tokens"),
        last_reasoning_effort: j_str(&obj, "last_reasoning_effort"),
        last_reasoning_budget: j_u64(&obj, "last_reasoning_budget"),
        last_dspark_avg_accept: j_f64(&obj, "last_dspark_avg_accept"),
        total_suffix_hits: j_u64(&obj, "total_suffix_hits"),
        total_loop_guard_triggers: j_u64(&obj, "total_loop_guard_triggers"),
        gpu_hit_rate: j_f64(&obj, "gpu_hit_rate"),
        avg_cold_experts_per_layer: j_f64(&obj, "avg_cold_experts_per_layer"),
        lru_resident: j_u64(&obj, "lru_resident"),
        lru_capacity: j_u64(&obj, "lru_capacity").max(1),
        slot_positions: j_u64_vec(&obj, "slot_positions"),
        cont_batch_steps: j_u64(&obj, "cont_batch_steps"),
        tree_spec_steps: j_u64(&obj, "tree_spec_steps"),
        tree_spec_avg_nodes: j_f64(&obj, "tree_spec_avg_nodes"),
        tree_spec_avg_accept: j_f64(&obj, "tree_spec_avg_accept"),
        warm_ced_inline_runs: j_u64(&obj, "warm_ced_inline_runs"),
        warm_ced_skipped_toks: j_u64(&obj, "warm_ced_skipped_toks"),
        decode_jitter_p50_us: j_f64(&obj, "decode_jitter_p50_us"),
        decode_jitter_p99_us: j_f64(&obj, "decode_jitter_p99_us"),
        engram_ram_gib: j_f64(&obj, "engram_ram_gib"),
        sys_prefix_hits: j_u64(&obj, "sys_prefix_hits"),
        prefix_cache_hits: j_u64(&obj, "prefix_cache_hits"),
        cached_tokens_total: j_u64(&obj, "cached_tokens_total")
            .max(j_u64(&obj, "prefix_cached_tokens_total")),
        tool_calls_total: j_u64(&obj, "tool_calls_total"),
        kv_format,
        kv_mode,
        max_context: j_u64(&obj, "max_context").max(j_u64(&obj, "max_seq")),
    })
}

/// Extract first non-empty comma-separated `api_key` from a Dyalith config.json without logging it.
pub fn load_api_key_from_config(path: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    parse_api_key_json(&text)
}

pub(crate) fn parse_api_key_json(text: &str) -> Option<String> {
    let obj = parse_json_object(text).ok()?;
    let raw = j_str(&obj, "api_key");
    raw.split(',')
        .map(str::trim)
        .find(|s| !s.is_empty())
        .map(str::to_string)
}

pub fn is_unauthorized_error(err: &str) -> bool {
    err.starts_with("HTTP ") && (err.contains(" 401 ") || err.ends_with(" 401"))
}

pub fn is_unavailable_error(err: &str) -> bool {
    err.starts_with("HTTP ") && (err.contains(" 503 ") || err.ends_with(" 503"))
}

/// Extract non-secret `model_dir`/`model` and `port` hints from a Dyalith config.json.
/// Strictly ignores `api_key` and all auth fields.
pub fn read_config_hints(path: &str) -> (Option<String>, Option<u16>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return (None, None);
    };
    parse_config_hints_json(&text)
}

pub(crate) fn parse_config_hints_json(text: &str) -> (Option<String>, Option<u16>) {
    let Ok(obj) = parse_json_object(text) else {
        return (None, None);
    };
    let model = {
        let m = j_str(&obj, "model_dir");
        if !m.is_empty() {
            Some(m)
        } else {
            let m2 = j_str(&obj, "model");
            if m2.is_empty() { None } else { Some(m2) }
        }
    };
    let port_u64 = j_u64(&obj, "port");
    let port = if (1..=65535).contains(&port_u64) {
        Some(port_u64 as u16)
    } else {
        j_str(&obj, "port").parse::<u16>().ok().filter(|&p| p > 0)
    };
    (model, port)
}

/// Extract only the configured `port` from a Dyalith config.json (never reads `api_key`).
pub fn load_config_port(path: &str) -> Option<u16> {
    read_config_hints(path).1
}

fn decode_chunked(body: &str) -> String {
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::with_capacity(bytes.len());
    while pos < bytes.len() {
        let Some(rel_end) = body[pos..].find("\r\n") else {
            break;
        };
        let size_hex = body[pos..pos + rel_end].split(';').next().unwrap_or("").trim();
        let Ok(sz) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        pos += rel_end + 2;
        if sz == 0 || pos + sz > bytes.len() {
            break;
        }
        out.extend_from_slice(&bytes[pos..pos + sz]);
        pos += sz + 2;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------- Minimal self-contained RFC 8259 JSON parser ----------

#[derive(Debug, Clone)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(HashMap<String, JVal>),
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    fn parse_val(&mut self) -> Result<JVal, String> {
        match self.peek().ok_or("unexpected EOF")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JVal::Str(self.parse_str()?)),
            b't' => self.expect_lit(b"true", JVal::Bool(true)),
            b'f' => self.expect_lit(b"false", JVal::Bool(false)),
            b'n' => self.expect_lit(b"null", JVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {}", c as char)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], v: JVal) -> Result<JVal, String> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(v)
        } else {
            Err("invalid JSON literal".to_string())
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err("expected '\"'".to_string());
        }
        self.i += 1;
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            match c {
                b'"' => return Ok(s),
                b'\\' => {
                    if self.i >= self.b.len() {
                        return Err("truncated escape".to_string());
                    }
                    let esc = self.b[self.i];
                    self.i += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'b' => s.push('\u{0008}'),
                        b'f' => s.push('\u{000C}'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            if self.i + 4 > self.b.len() {
                                return Err("short \\u".to_string());
                            }
                            let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                                .map_err(|_| "bad utf8")?;
                            self.i += 4;
                            if let Ok(cp) = u32::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(cp) {
                                    s.push(ch);
                                }
                            }
                        }
                        other => s.push(other as char),
                    }
                }
                _ => {
                    // Preserve multi-byte UTF-8 sequences cleanly.
                    let start = self.i - 1;
                    let len = if c < 0x80 {
                        1
                    } else if c & 0xE0 == 0xC0 {
                        2
                    } else if c & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    if start + len <= self.b.len() {
                        if let Ok(piece) = std::str::from_utf8(&self.b[start..start + len]) {
                            s.push_str(piece);
                        }
                        self.i = start + len;
                    }
                }
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_num(&mut self) -> Result<JVal, String> {
        let start = self.i;
        while self.i < self.b.len()
            && matches!(
                self.b[self.i],
                b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
            )
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad num")?;
        let v: f64 = s.parse().map_err(|_| format!("invalid num {s}"))?;
        Ok(JVal::Num(v))
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.i += 1; // '['
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JVal::Arr(out));
        }
        loop {
            out.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JVal::Arr(out));
                }
                _ => return Err("expected ',' or ']'".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("expected ':'".to_string());
            }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JVal::Obj(map));
                }
                _ => return Err("expected ',' or '}'".to_string()),
            }
        }
    }
}

pub fn parse_json(text: &str) -> Result<JVal, String> {
    let mut p = Parser {
        b: text.as_bytes(),
        i: 0,
    };
    p.parse_val()
}

pub fn parse_json_object(text: &str) -> Result<HashMap<String, JVal>, String> {
    match parse_json(text)? {
        JVal::Obj(m) => Ok(m),
        _ => Err("expected JSON object".to_string()),
    }
}

fn j_str(obj: &HashMap<String, JVal>, k: &str) -> String {
    match obj.get(k) {
        Some(JVal::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

fn j_bool(obj: &HashMap<String, JVal>, k: &str) -> bool {
    match obj.get(k) {
        Some(JVal::Bool(b)) => *b,
        _ => false,
    }
}

fn j_f64(obj: &HashMap<String, JVal>, k: &str) -> f64 {
    match obj.get(k) {
        Some(JVal::Num(n)) => *n,
        _ => 0.0,
    }
}

fn j_u64(obj: &HashMap<String, JVal>, k: &str) -> u64 {
    match obj.get(k) {
        Some(JVal::Num(n)) if *n >= 0.0 => *n as u64,
        _ => 0,
    }
}

fn j_u64_vec(obj: &HashMap<String, JVal>, k: &str) -> Vec<u64> {
    match obj.get(k) {
        Some(JVal::Arr(a)) => a
            .iter()
            .map(|v| match v {
                JVal::Num(n) if *n >= 0.0 => *n as u64,
                _ => 0,
            })
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_metrics_json() {
        let s = r#"{"uptime_sec":123.5,"active_requests":1,"slot_positions":[920,843,1494,589822],"gpu_hit_rate":0.888,"last_reasoning_effort":"low","last_reasoning_budget":50,"zero_cuda":true,"engine":"dyalith"}"#;
        let obj = parse_json_object(s).unwrap();
        assert_eq!(j_str(&obj, "engine"), "dyalith");
        assert!(j_bool(&obj, "zero_cuda"));
        assert_eq!(j_u64(&obj, "active_requests"), 1);
        assert_eq!(j_u64_vec(&obj, "slot_positions"), vec![920, 843, 1494, 589822]);
        assert!((j_f64(&obj, "gpu_hit_rate") - 0.888).abs() < 1e-6);
        assert_eq!(j_str(&obj, "last_reasoning_effort"), "low");
        assert_eq!(j_u64(&obj, "last_reasoning_budget"), 50);
    }

    #[test]
    fn test_chunked_decode() {
        let raw = "4\r\n{\"a\"\r\n3\r\n:1}\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(raw), "{\"a\":1}");
    }

    #[test]
    fn test_parse_all_four_server_payloads() {
        // 1. DeepSeek-V4 (`ds4_engine`)
        let ds4_h = parse_health_json(
            r#"{"status":"ok","engine":"dyalith","model":"DeepSeek-V4.1-Flash-1214","zero_cuda":true,"gpus":4,"max_context":1048576,"kv_format":"turboquant","uptime_sec":42.5}"#,
        )
        .unwrap();
        assert_eq!(ds4_h.engine, "dyalith");
        assert!(is_ds4_engine(&ds4_h.engine));
        assert!(ds4_h.zero_cuda && ds4_h.engine_ready);
        assert_eq!(ds4_h.max_context, 1_048_576);
        assert_eq!(ds4_h.kv_mode, "turboquant");
        let ds4_m = parse_metrics_json(
            r#"{"uptime_sec":42.5,"total_requests":9,"total_tokens_generated":4096,"last_decode_tok_s":54.2,"last_prefill_tok_s":2910.0,"gpu_hit_rate":0.89,"slot_positions":[100,200],"kv_format":"turboquant","max_context":1048576}"#,
        )
        .unwrap();
        assert_eq!(ds4_m.total_requests, 9);
        assert_eq!(ds4_m.max_context, 1_048_576);
        assert!((ds4_m.last_decode_tok_s - 54.2).abs() < 1e-6);

        // 2. Qwen3.5 (`dyalith-qwen35`)
        let q35_h = parse_health_json(
            r#"{"status":"ok","engine":"dyalith-qwen35","model":"Qwen3.8-27B-UD-IQ4_XS.gguf","arch":"sm_70","tp":4,"allreduce":"bar1_p2p","max_context":65536,"max_seq":65536,"kv_mode":"auto","engine_ready":true,"zero_cuda":true,"uptime_sec":12.3}"#,
        )
        .unwrap();
        assert!(!is_ds4_engine(&q35_h.engine));
        assert_eq!(q35_h.arch, "sm_70");
        assert_eq!(q35_h.tp, 4);
        assert_eq!(q35_h.max_context, 65536);
        let q35_m = parse_metrics_json(
            r#"{"engine":"dyalith-qwen35","model":"Qwen3.8-27B-UD-IQ4_XS.gguf","arch":"sm_70","tp":4,"allreduce":"bar1_p2p","max_seq":65536,"kv_mode":"sealkv4","engine_ready":true,"zero_cuda":true,"uptime_sec":15.0,"active_requests":1,"requests_total":7,"total_tokens_generated":512,"last_decode_tok_s":31.5,"last_prefill_tok_s":820.4,"prefix_cache_hits":3,"cached_tokens_total":4096,"tool_calls_total":2}"#,
        )
        .unwrap();
        assert_eq!(q35_m.total_requests, 7);
        assert_eq!(q35_m.active_requests, 1);
        assert_eq!(q35_m.prefix_cache_hits, 3);
        assert_eq!(q35_m.cached_tokens_total, 4096);
        assert_eq!(q35_m.tool_calls_total, 2);
        assert_eq!(q35_m.kv_mode, "sealkv4");
        assert_eq!(q35_m.max_context, 65536);
        assert!(q35_m.zero_cuda && q35_m.engine_ready);

        // 3. Qwen3.5-MoE (`dyalith-qwen35moe`)
        let moe_h = parse_health_json(
            r#"{"status":"ok","engine":"dyalith-qwen35moe","model":"Qwen4-35B-A3B","family":"qwen35moe","arch":"sm_70","tp":2,"allreduce":"host_ar","max_seq":32768,"kv_mode":"int8","engine_ready":true,"zero_cuda":true,"uptime_sec":8.0}"#,
        )
        .unwrap();
        assert_eq!(moe_h.engine, "dyalith-qwen35moe");
        assert!(!is_ds4_engine(&moe_h.engine));
        assert_eq!(moe_h.tp, 2);
        let moe_m = parse_metrics_json(
            r#"{"engine":"dyalith-qwen35moe","model":"Qwen4-35B-A3B","arch":"sm_70","tp":2,"requests_total":4,"total_tokens_generated":256,"last_decode_tok_s":68.0,"last_prefill_tok_s":1100.0,"prefix_cache_hits":2,"prefix_cached_tokens_total":2048,"tool_calls_total":1,"zero_cuda":true}"#,
        )
        .unwrap();
        assert_eq!(moe_m.total_requests, 4);
        assert_eq!(moe_m.cached_tokens_total, 2048);

        // 4. Pascal (`dyalith-pascal-sm61`)
        let pas_h = parse_health_json(
            r#"{"status":"ok","backend":"pascal-sm_61","engine":"dyalith-pascal-sm61","arch":"sm_61","tp":1,"allreduce":"none(tp1)","model":"Qwen3.5-4B","max_seq":16384,"kv_mode":"fp16","engine_ready":true,"zero_cuda":true,"uptime_sec":5.1}"#,
        )
        .unwrap();
        assert_eq!(pas_h.engine, "dyalith-pascal-sm61");
        assert!(!is_ds4_engine(&pas_h.engine));
        assert_eq!(pas_h.tp, 1);
        assert_eq!(pas_h.max_context, 16384);
        let pas_m = parse_metrics_json(
            r#"{"engine":"dyalith-pascal-sm61","model":"Qwen3.5-4B","arch":"sm_61","tp":1,"allreduce":"none(tp1)","max_context":16384,"kv_mode":"fp16","engine_ready":true,"zero_cuda":true,"uptime_sec":5.5,"active_requests":0,"total_requests":3,"requests_total":3,"total_tokens_generated":128,"last_decode_tok_s":22.4,"last_prefill_tok_s":310.0,"prefix_cache_hits":0,"cached_tokens_total":0,"tool_calls_total":1}"#,
        )
        .unwrap();
        assert_eq!(pas_m.engine, "dyalith-pascal-sm61");
        assert_eq!(pas_m.total_requests, 3);
        assert!((pas_m.last_decode_tok_s - 22.4).abs() < 1e-6);
        assert!((pas_m.last_prefill_tok_s - 310.0).abs() < 1e-6);

        // 5. Blackwell (`dyalith-sm120`)
        let sm120_h = parse_health_json(
            r#"{"status":"ok","engine":"dyalith-sm120","arch":"sm_120a","gpu":"/dev/nvidia0 (sm_120a)","model":"Qwen3.5-9B-Q4_K_M","tp":1,"allreduce":"none(tp1)","engine_ready":true,"zero_cuda":true,"gpus":1,"max_context":8192,"max_seq":8192,"native_max_context":8192,"kv_mode":"resident","kv_format":"fp32+deltanet","uptime_sec":9.5}"#,
        )
        .unwrap();
        assert_eq!(sm120_h.engine, "dyalith-sm120");
        assert!(!is_ds4_engine(&sm120_h.engine));
        assert_eq!(sm120_h.model, "Qwen3.5-9B-Q4_K_M");
        assert_eq!(sm120_h.arch, "sm_120a");
        assert_eq!(sm120_h.tp, 1);
        assert_eq!(sm120_h.allreduce, "none(tp1)");
        assert_eq!(sm120_h.max_context, 8192);
        assert_eq!(sm120_h.kv_mode, "resident");
        assert!(sm120_h.engine_ready && sm120_h.zero_cuda);
        let sm120_m = parse_metrics_json(
            r#"{"uptime_sec":10.0,"active_requests":1,"total_requests":7,"requests_total":7,"total_tokens_generated":512,"last_decode_tok_s":140.25,"last_prefill_tok_s":3696.5,"last_prompt_tokens":128,"last_completion_tokens":64,"prefix_cache_hits":0,"cached_tokens_total":0,"tool_calls_total":0,"kv_mode":"resident","kv_format":"fp32+deltanet","max_context":8192,"max_seq":8192,"engine":"dyalith-sm120","model":"Qwen3.5-9B-Q4_K_M","arch":"sm_120a","tp":1,"allreduce":"none(tp1)","engine_ready":true,"zero_cuda":true}"#,
        )
        .unwrap();
        assert_eq!(sm120_m.engine, "dyalith-sm120");
        assert_eq!(sm120_m.model, "Qwen3.5-9B-Q4_K_M");
        assert_eq!(sm120_m.total_requests, 7);
        assert_eq!(sm120_m.last_prompt_tokens, 128);
        assert_eq!(sm120_m.last_completion_tokens, 64);
        assert!((sm120_m.last_decode_tok_s - 140.25).abs() < 1e-6);
        assert!((sm120_m.last_prefill_tok_s - 3696.5).abs() < 1e-6);
    }

    #[test]
    fn test_config_hints_ignore_api_key() {
        let cfg = r#"{"model_dir":"/models/Qwen3.8-27B.gguf","port":8095,"api_key":"SUPER_SECRET_TOKEN_XYZ"}"#;
        let (model, port) = parse_config_hints_json(cfg);
        assert_eq!(model.as_deref(), Some("/models/Qwen3.8-27B.gguf"));
        assert_eq!(port, Some(8095));
        assert!(!model.unwrap().contains("SUPER_SECRET"));
    }

    #[test]
    fn test_parse_api_key_multi_and_http_status_helpers() {
        assert_eq!(
            parse_api_key_json(r#"{"api_key":" , first_key , second_key "}"#).as_deref(),
            Some("first_key")
        );
        assert_eq!(
            parse_api_key_json(r#"{"api_key":"solo"}"#).as_deref(),
            Some("solo")
        );
        assert_eq!(parse_api_key_json(r#"{"api_key":" ,  , "}"#), None);
        assert_eq!(parse_api_key_json(r#"{"port":18092}"#), None);
        assert!(is_unauthorized_error("HTTP HTTP/1.1 401 Unauthorized"));
        assert!(is_unauthorized_error("HTTP HTTP/1.1 401"));
        assert!(!is_unauthorized_error("HTTP HTTP/1.1 404 Not Found"));
        assert!(!is_unauthorized_error("connect 127.0.0.1:14010: Connection refused"));
        assert!(is_unavailable_error("HTTP HTTP/1.1 503 Service Unavailable"));
        assert!(!is_unavailable_error("HTTP HTTP/1.1 200 OK"));
    }

    #[test]
    fn test_loopback_http_health_and_metrics_smoke() {
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            for _ in 0..2 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 1024];
                let n = sock.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(
                    !req.to_ascii_lowercase().contains("authorization:"),
                    "unexpected auth header on unauthenticated probe"
                );
                let body = if req.starts_with("GET /health ") {
                    r#"{"status":"ok","engine":"dyalith-qwen35","model":"Qwen3.8-27B","arch":"sm_70","tp":4,"max_seq":65536,"zero_cuda":true,"engine_ready":true,"uptime_sec":3.2}"#
                } else {
                    r#"{"engine":"dyalith-qwen35","model":"Qwen3.8-27B","arch":"sm_70","tp":4,"allreduce":"bar1_p2p","max_seq":65536,"kv_mode":"int8","engine_ready":true,"zero_cuda":true,"uptime_sec":3.4,"active_requests":1,"total_requests":5,"requests_total":5,"total_tokens_generated":300,"last_decode_tok_s":35.8,"last_prefill_tok_s":950.2,"prefix_cache_hits":2,"cached_tokens_total":1024,"tool_calls_total":1}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).unwrap();
            }
        });

        let client = HttpClient::new(&format!("http://127.0.0.1:{port}"), None);
        let h = client.fetch_health().unwrap();
        let m = client.fetch_metrics().unwrap();
        srv.join().unwrap();

        assert_eq!(h.engine, "dyalith-qwen35");
        assert_eq!(h.model, "Qwen3.8-27B");
        assert_eq!(h.tp, 4);
        assert!(h.zero_cuda && h.engine_ready);
        assert_eq!(m.total_requests, 5);
        assert_eq!(m.total_tokens_generated, 300);
        assert_eq!(m.cached_tokens_total, 1024);
        assert!((m.last_decode_tok_s - 35.8).abs() < 1e-6);
        assert!((m.last_prefill_tok_s - 950.2).abs() < 1e-6);
    }
}
