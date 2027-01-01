//! Zero-dependency RFC8259 JSON parser, serializer, and string escaper (`std`-only).

use std::collections::HashMap;

/// Escape any UTF-8 string into an RFC8259 JSON string literal (including outer quotes).
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            JsonVal::Object(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Int(i) => Some(*i),
            JsonVal::Float(f) => Some(*f as i64),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        self.as_i64().and_then(|v| if v >= 0 { Some(v as u64) } else { None })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Float(f) => Some(*f),
            JsonVal::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj().and_then(|m| m.get(key))
    }

    /// Deterministically serialize this JSON value into compact RFC8259 JSON (sorted object keys
    /// for 100% stable prompt prefix caching across multi-turn tool-calling loops).
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::Int(i) => out.push_str(&i.to_string()),
            JsonVal::Float(f) => {
                if f.is_finite() {
                    out.push_str(&f.to_string());
                } else {
                    out.push_str("null");
                }
            }
            JsonVal::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        '\x08' => out.push_str("\\b"),
                        '\x0C' => out.push_str("\\f"),
                        c if (c as u32) < 0x20 => {
                            out.push_str(&format!("\\u{:04x}", c as u32));
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            JsonVal::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonVal::Object(map) => {
                out.push('{');
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort_unstable();
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    JsonVal::Str(k.clone()).write_json(out);
                    out.push(':');
                    map[k].write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// PR #48: Maximum allowed JSON nesting depth (prevents recursive stack-overflow `SIGSEGV` DoS!).
pub const MAX_JSON_DEPTH: usize = 128;

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            Some(c) => Err(format!("JSON unexpected byte 0x{c:02x} at {}", self.i)),
            None => Err("JSON unexpected EOF".into()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(val)
        } else {
            Err(format!("JSON expected {:?} at {}", std::str::from_utf8(lit), self.i))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.b.get(self.i) != Some(&b'"') {
            return Err(format!("JSON expected '\"' at {}", self.i));
        }
        self.i += 1;
        let start = self.i;
        // Fast path: unescaped ASCII/UTF-8 string
        while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
            self.i += 1;
        }
        if self.i < self.b.len() && self.b[self.i] == b'"' {
            let s = std::str::from_utf8(&self.b[start..self.i])
                .map_err(|e| format!("JSON utf8 error: {e}"))?
                .to_string();
            self.i += 1;
            return Ok(s);
        }
        // Slow path with escapes (preserves raw multi-byte UTF-8 and decodes UTF-16 surrogate pairs)
        let mut out_bytes = self.b[start..self.i].to_vec();
        let mut utf8_buf = [0u8; 4];
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return String::from_utf8(out_bytes)
                    .map_err(|e| format!("JSON utf8 error: {e}"));
            } else if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("JSON truncated escape".into());
                }
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out_bytes.push(b'"'),
                    b'\\' => out_bytes.push(b'\\'),
                    b'/' => out_bytes.push(b'/'),
                    b'b' => out_bytes.push(0x08),
                    b'f' => out_bytes.push(0x0c),
                    b'n' => out_bytes.push(b'\n'),
                    b'r' => out_bytes.push(b'\r'),
                    b't' => out_bytes.push(b'\t'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err("JSON truncated \\u escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4])
                            .map_err(|_| "JSON invalid \\u hex".to_string())?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| "JSON bad \\u hex".to_string())?;
                        self.i += 4;
                        let ch_opt = if (0xD800..=0xDBFF).contains(&code)
                            && self.i + 6 <= self.b.len()
                            && self.b[self.i] == b'\\'
                            && self.b[self.i + 1] == b'u'
                        {
                            let hex2 = std::str::from_utf8(&self.b[self.i + 2..self.i + 6])
                                .map_err(|_| "JSON invalid \\u low surrogate".to_string())?;
                            let low = u32::from_str_radix(hex2, 16)
                                .map_err(|_| "JSON bad \\u low surrogate".to_string())?;
                            if (0xDC00..=0xDFFF).contains(&low) {
                                self.i += 6;
                                let cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                char::from_u32(cp)
                            } else {
                                char::from_u32(code)
                            }
                        } else {
                            char::from_u32(code)
                        };
                        if let Some(ch) = ch_opt {
                            out_bytes.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
                        }
                    }
                    _ => return Err(format!("JSON invalid escape \\{}", esc as char)),
                }
            } else {
                out_bytes.push(c);
            }
        }
        Err("JSON unterminated string".into())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.i;
        let mut is_float = false;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i < self.b.len() && self.b[self.i] == b'.' {
            is_float = true;
            self.i += 1;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if self.i < self.b.len() && matches!(self.b[self.i], b'e' | b'E') {
            is_float = true;
            self.i += 1;
            if self.i < self.b.len() && matches!(self.b[self.i], b'+' | b'-') {
                self.i += 1;
            }
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
        if is_float {
            s.parse::<f64>()
                .map(JsonVal::Float)
                .map_err(|e| format!("JSON bad float '{s}': {e}"))
        } else {
            s.parse::<i64>()
                .map(JsonVal::Int)
                .map_err(|e| format!("JSON bad int '{s}': {e}"))
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!("JSON max nesting depth ({MAX_JSON_DEPTH}) exceeded"));
        }
        self.depth += 1;
        self.i += 1; // '['
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            self.depth -= 1;
            return Ok(JsonVal::Array(arr));
        }
        let res = loop {
            match self.parse_val() {
                Ok(v) => arr.push(v),
                Err(e) => break Err(e),
            }
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    break Ok(JsonVal::Array(arr));
                }
                _ => break Err(format!("JSON expected ',' or ']' at {}", self.i)),
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(format!("JSON max nesting depth ({MAX_JSON_DEPTH}) exceeded"));
        }
        self.depth += 1;
        self.i += 1; // '{'
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            self.depth -= 1;
            return Ok(JsonVal::Object(map));
        }
        let res = loop {
            self.skip_ws();
            let k = match self.parse_str() {
                Ok(k) => k,
                Err(e) => break Err(e),
            };
            if self.peek() != Some(b':') {
                break Err(format!("JSON expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = match self.parse_val() {
                Ok(v) => v,
                Err(e) => break Err(e),
            };
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    break Ok(JsonVal::Object(map));
                }
                _ => break Err(format!("JSON expected ',' or '}}' at {}", self.i)),
            }
        };
        self.depth -= 1;
        res
    }
}

pub fn parse_json(bytes: &[u8]) -> Result<JsonVal, String> {
    let mut p = JsonParser { b: bytes, i: 0, depth: 0 };
    p.parse_val()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pr48_json_nesting_depth_dos_rejected() {
        let deep = format!("{}{}", "[".repeat(256), "]".repeat(256));
        let err = parse_json(deep.as_bytes()).unwrap_err();
        assert!(err.contains("max nesting depth"), "unexpected err: {err}");

        let ok = format!("{}{}", "[".repeat(64), "]".repeat(64));
        assert!(parse_json(ok.as_bytes()).is_ok());
    }
}
