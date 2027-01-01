//! Zero-dependency HTTP/1.1 client and minimal JSON extractor for Dyalith endpoints
//! (`/health`, `/api/metrics`, `/api/recent_requests`). Never logs or exposes API keys.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct HealthSnapshot {
    pub model: String,
    pub zero_cuda: bool,
    pub max_context: u64,
}

#[derive(Debug, Clone, Default)]
pub struct MetricsSnapshot {
    pub uptime_sec: f64,
    pub active_requests: u64,
    pub active_batch_size: u64,
    pub total_requests: u64,
    pub aborted_requests: u64,
    pub total_tokens_generated: u64,
    pub last_decode_tok_s: f64,
    pub last_prefill_tok_s: f64,
    pub last_ttft_ms: f64,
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
    pub kv_format: String,
    pub max_context: u64,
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

impl HttpClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Self {
        let stripped = base_url
            .trim()
            .trim_start_matches("http://")
            .trim_start_matches("https://")
            .trim_end_matches('/');
        let host_port = if stripped.contains(':') {
            stripped.to_string()
        } else {
            format!("{stripped}:80")
        };
        Self {
            host_port,
            api_key,
            timeout: Duration::from_millis(1200),
        }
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
        let obj = parse_json_object(&body)?;
        Ok(HealthSnapshot {
            model: j_str(&obj, "model"),
            zero_cuda: j_bool(&obj, "zero_cuda"),
            max_context: j_u64(&obj, "max_context"),
        })
    }

    pub fn fetch_metrics(&self) -> Result<MetricsSnapshot, String> {
        let body = self.get_body("/api/metrics")?;
        let obj = parse_json_object(&body)?;
        Ok(MetricsSnapshot {
            uptime_sec: j_f64(&obj, "uptime_sec"),
            active_requests: j_u64(&obj, "active_requests"),
            active_batch_size: j_u64(&obj, "active_batch_size"),
            total_requests: j_u64(&obj, "total_requests"),
            aborted_requests: j_u64(&obj, "aborted_requests"),
            total_tokens_generated: j_u64(&obj, "total_tokens_generated"),
            last_decode_tok_s: j_f64(&obj, "last_decode_tok_s"),
            last_prefill_tok_s: j_f64(&obj, "last_prefill_tok_s"),
            last_ttft_ms: j_f64(&obj, "last_ttft_ms"),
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
            kv_format: j_str(&obj, "kv_format"),
            max_context: j_u64(&obj, "max_context"),
        })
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

/// Extract first comma-separated `api_key` from a Dyalith config.json without logging it.
pub fn load_api_key_from_config(path: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let obj = parse_json_object(&text).ok()?;
    let raw = j_str(&obj, "api_key");
    let first = raw.split(',').next()?.trim().to_string();
    if first.is_empty() {
        None
    } else {
        Some(first)
    }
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
}
