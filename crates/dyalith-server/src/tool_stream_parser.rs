//! Streaming Hold-Back Tool-Call & Reasoning Parser + Qwen3.5 Chat Template Formatter.
//!
//! ## Scientific Lineage
//! - **V. M. Glushkov** (*Sintez tsifrovykh avtomatov* / Synthesis of Digital Automata, Moscow,
//!   1962) & **A. P. Ershov** (*Programming Program for the BESM Computer*, Moscow, 1958) —
//!   deterministic finite-state transducer design with strict lookahead invariants.
//! - **Strata** (`test_parser_hold`) & official **`Qwen/Qwen3.5-9B`** `chat_template.jinja`
//!   (2025–2026) — zero-leak hold-back streaming across XML `<tool_call><function=...>`,
//!   JSON `<tool_call>{...}</tool_call>`, and `<think>...</think>` delimiters.
//!   See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//!
//! ## Supported Formats
//! 1. **Reasoning**: `<think>...</think>` -> [`ParsedStreamEvent::ReasoningDelta`].
//! 2. **Qwen3.5 XML Tool Call**:
//!    `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`
//! 3. **JSON Tool Call**:
//!    `<tool_call>{"name":"NAME","arguments":{...}}</tool_call>`
//!    (also supports string-encoded `"arguments":"{...}"`).
//!
//! The hold-back buffer never emits partial prefixes such as `<`, `<th`, `<think`, `<tool`,
//! or `</think` into `ContentDelta` or `ReasoningDelta`.

use dyalith_core::json::{json_quote, parse_json, JsonVal};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Normalized tool call emitted once a complete `</tool_call>` frame arrives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    /// Canonical JSON object string of arguments (e.g. `{"city":"Paris"}`).
    pub arguments: String,
}

/// Output delta emitted by [`ToolStreamParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedStreamEvent {
    ContentDelta(String),
    ReasoningDelta(String),
    ToolCallDelta(ParsedToolCall),
}

/// Chat message input for Qwen3.5 history formatting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

impl QwenChatMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Content,
    Reasoning,
    ToolCall,
}

/// Streaming finite-state parser with strict hold-back buffer for `<think>` and `<tool_call>`.
pub struct ToolStreamParser {
    state: ParserState,
    buf: String,
    next_call_index: usize,
    call_id_prefix: String,
}

impl Default for ToolStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolStreamParser {
    /// Create a parser starting in normal `Content` state.
    pub fn new() -> Self {
        Self {
            state: ParserState::Content,
            buf: String::new(),
            next_call_index: 0,
            call_id_prefix: "call_".to_string(),
        }
    }

    /// Create a parser with a custom tool-call ID prefix (e.g. request ID).
    pub fn with_call_id_prefix(prefix: impl Into<String>) -> Self {
        Self {
            state: ParserState::Content,
            buf: String::new(),
            next_call_index: 0,
            call_id_prefix: prefix.into(),
        }
    }

    /// Create a parser starting inside `<think>` (used when the prompt opened `<think>\n`).
    pub fn with_reasoning_start(prefix: impl Into<String>) -> Self {
        Self {
            state: ParserState::Reasoning,
            buf: String::new(),
            next_call_index: 0,
            call_id_prefix: prefix.into(),
        }
    }

    /// Feed an arbitrary token/UTF-8 text chunk and return all safe, complete deltas.
    pub fn push(&mut self, chunk: &str) -> Vec<ParsedStreamEvent> {
        self.buf.push_str(chunk);
        let mut events = Vec::new();
        self.drain_ready(&mut events);
        events
    }

    /// Flush any remaining buffered bytes at end-of-stream so no partial text is lost.
    pub fn finish(&mut self) -> Vec<ParsedStreamEvent> {
        let mut events = Vec::new();
        self.drain_ready(&mut events);
        if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            match self.state {
                ParserState::Content => events.push(ParsedStreamEvent::ContentDelta(tail)),
                ParserState::Reasoning => events.push(ParsedStreamEvent::ReasoningDelta(tail)),
                ParserState::ToolCall => {
                    events.push(ParsedStreamEvent::ContentDelta(format!("{TOOL_OPEN}{tail}")));
                }
            }
            self.state = ParserState::Content;
        }
        events
    }

    fn drain_ready(&mut self, events: &mut Vec<ParsedStreamEvent>) {
        loop {
            match self.state {
                ParserState::Content => {
                    let Some(lt_pos) = self.buf.find('<') else {
                        if !self.buf.is_empty() {
                            let s = std::mem::take(&mut self.buf);
                            events.push(ParsedStreamEvent::ContentDelta(s));
                        }
                        break;
                    };
                    if lt_pos > 0 {
                        let prefix: String = self.buf.drain(..lt_pos).collect();
                        events.push(ParsedStreamEvent::ContentDelta(prefix));
                    }
                    if self.buf.starts_with(THINK_OPEN) {
                        self.buf.drain(..THINK_OPEN.len());
                        self.state = ParserState::Reasoning;
                        continue;
                    }
                    if self.buf.starts_with(TOOL_OPEN) {
                        self.buf.drain(..TOOL_OPEN.len());
                        self.state = ParserState::ToolCall;
                        continue;
                    }
                    if is_strict_prefix(&self.buf, THINK_OPEN)
                        || is_strict_prefix(&self.buf, TOOL_OPEN)
                    {
                        break; // Hold back incomplete tag prefix.
                    }
                    // Safe literal '<' (not a tag prefix); emit 1 byte and continue scanning.
                    let ch = self.buf.remove(0);
                    push_content_delta(events, ch);
                }
                ParserState::Reasoning => {
                    let Some(lt_pos) = self.buf.find('<') else {
                        if !self.buf.is_empty() {
                            let s = std::mem::take(&mut self.buf);
                            events.push(ParsedStreamEvent::ReasoningDelta(s));
                        }
                        break;
                    };
                    if lt_pos > 0 {
                        let prefix: String = self.buf.drain(..lt_pos).collect();
                        events.push(ParsedStreamEvent::ReasoningDelta(prefix));
                    }
                    if self.buf.starts_with(THINK_CLOSE) {
                        self.buf.drain(..THINK_CLOSE.len());
                        self.state = ParserState::Content;
                        continue;
                    }
                    if is_strict_prefix(&self.buf, THINK_CLOSE) {
                        break; // Hold back incomplete `</think>` prefix.
                    }
                    let ch = self.buf.remove(0);
                    push_reasoning_delta(events, ch);
                }
                ParserState::ToolCall => {
                    let Some(close_pos) = self.buf.find(TOOL_CLOSE) else {
                        break; // Hold entire tool call payload until `</tool_call>`.
                    };
                    let body: String = self.buf.drain(..close_pos).collect();
                    self.buf.drain(..TOOL_CLOSE.len());
                    let idx = self.next_call_index;
                    let id = format!("{}{}", self.call_id_prefix, idx);
                    if let Some(call) = parse_tool_call_body(&body, idx, &id) {
                        self.next_call_index += 1;
                        events.push(ParsedStreamEvent::ToolCallDelta(call));
                    } else {
                        events.push(ParsedStreamEvent::ContentDelta(format!(
                            "{TOOL_OPEN}{body}{TOOL_CLOSE}"
                        )));
                    }
                    self.state = ParserState::Content;
                }
            }
        }
    }
}

#[inline]
fn is_strict_prefix(buf: &str, tag: &str) -> bool {
    buf.len() < tag.len() && tag.starts_with(buf)
}

#[inline]
fn push_content_delta(events: &mut Vec<ParsedStreamEvent>, ch: char) {
    if let Some(ParsedStreamEvent::ContentDelta(last)) = events.last_mut() {
        last.push(ch);
    } else {
        events.push(ParsedStreamEvent::ContentDelta(ch.to_string()));
    }
}

#[inline]
fn push_reasoning_delta(events: &mut Vec<ParsedStreamEvent>, ch: char) {
    if let Some(ParsedStreamEvent::ReasoningDelta(last)) = events.last_mut() {
        last.push(ch);
    } else {
        events.push(ParsedStreamEvent::ReasoningDelta(ch.to_string()));
    }
}

/// Parse the inner body of `<tool_call>...</tool_call>` in either Qwen3.5 XML or JSON format.
pub fn parse_tool_call_body(body: &str, index: usize, id: &str) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.contains("<function=") {
        parse_qwen_xml_tool_call(trimmed, index, id)
    } else if trimmed.starts_with('{') {
        parse_json_tool_call(trimmed, index, id)
    } else {
        None
    }
}

fn parse_qwen_xml_tool_call(src: &str, index: usize, id: &str) -> Option<ParsedToolCall> {
    let fn_start = src.find("<function=")?;
    let after_eq = &src[fn_start + "<function=".len()..];
    let name_end = after_eq.find('>')?;
    let name = after_eq[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let fn_body_all = &after_eq[name_end + 1..];
    let fn_close = fn_body_all.rfind("</function>")?;
    let mut cursor = &fn_body_all[..fn_close];

    let mut params: Vec<(String, String)> = Vec::new();
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p = &cursor[p_start + "<parameter=".len()..];
        let key_end = after_p.find('>')?;
        let key = after_p[..key_end].trim();
        if key.is_empty() {
            return None;
        }
        let val_all = &after_p[key_end + 1..];
        let p_close = val_all.find("</parameter>")?;
        let raw_val = &val_all[..p_close];
        let clean_val = strip_single_boundary_newlines(raw_val);
        params.push((key.to_string(), xml_value_to_json(clean_val)));
        cursor = &val_all[p_close + "</parameter>".len()..];
    }

    let mut args = String::from("{");
    for (i, (k, v_json)) in params.iter().enumerate() {
        if i > 0 {
            args.push(',');
        }
        args.push_str(&json_quote(k));
        args.push(':');
        args.push_str(v_json);
    }
    args.push('}');

    Some(ParsedToolCall {
        index,
        id: id.to_string(),
        name: name.to_string(),
        arguments: args,
    })
}

fn parse_json_tool_call(src: &str, index: usize, id: &str) -> Option<ParsedToolCall> {
    let val = parse_json(src.as_bytes()).ok()?;
    let obj = match val {
        JsonVal::Object(map) => map,
        _ => return None,
    };
    let name = match obj.get("name")? {
        JsonVal::Str(s) if !s.trim().is_empty() => s.trim().to_string(),
        _ => return None,
    };
    let arguments = match obj.get("arguments") {
        None | Some(JsonVal::Null) => "{}".to_string(),
        Some(JsonVal::Str(raw)) => {
            let t = raw.trim();
            if t.is_empty() {
                "{}".to_string()
            } else if let Ok(parsed) = parse_json(t.as_bytes()) {
                json_val_to_string(&parsed)
            } else {
                return None;
            }
        }
        Some(other) => json_val_to_string(other),
    };

    Some(ParsedToolCall {
        index,
        id: id.to_string(),
        name,
        arguments,
    })
}

#[inline]
fn strip_single_boundary_newlines(mut s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("\r\n") {
        s = rest;
    } else if let Some(rest) = s.strip_prefix('\n') {
        s = rest;
    }
    if let Some(rest) = s.strip_suffix("\r\n") {
        s = rest;
    } else if let Some(rest) = s.strip_suffix('\n') {
        s = rest;
    }
    s
}

/// Convert an XML parameter body to a valid JSON value literal.
fn xml_value_to_json(val: &str) -> String {
    if val.is_empty() {
        return json_quote("");
    }
    let trimmed = val.trim();
    if matches!(trimmed, "true" | "false" | "null") {
        return trimmed.to_string();
    }
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        if let Ok(parsed) = parse_json(trimmed.as_bytes()) {
            return json_val_to_string(&parsed);
        }
    }
    if is_strict_json_number(trimmed) {
        return trimmed.to_string();
    }
    json_quote(val)
}

fn is_strict_json_number(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i == bytes.len() {
            return false;
        }
    }
    // Reject leading zeros like "007" (keep as string identifier).
    if bytes[i] == b'0' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
        return false;
    }
    parse_json(s.as_bytes())
        .ok()
        .is_some_and(|v| matches!(v, JsonVal::Int(_) | JsonVal::Float(_)))
}

pub fn json_val_to_string(v: &JsonVal) -> String {
    match v {
        JsonVal::Null => "null".to_string(),
        JsonVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        JsonVal::Int(i) => format!("{i}"),
        JsonVal::Float(n) => {
            if n.fract() == 0.0 && n.is_finite() && n.abs() < 9_007_199_254_740_992.0 {
                format!("{n:.1}")
            } else {
                format!("{n}")
            }
        }
        JsonVal::Str(s) => json_quote(s),
        JsonVal::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_val_to_string(item));
            }
            out.push(']');
            out
        }
        JsonVal::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_quote(k));
                out.push(':');
                out.push_str(&json_val_to_string(&map[*k]));
            }
            out.push('}');
            out
        }
    }
}

/// Format OpenAI JSON tool schemas into the official Qwen3.5 `# Tools <tools>...</tools>` block.
pub fn format_qwen35_tools_system_block(tools_json: &[String]) -> String {
    let mut out = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools_json {
        out.push('\n');
        out.push_str(tool.trim());
    }
    out.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
    out
}

/// Format one or more [`ParsedToolCall`] items into Qwen3.5 XML blocks.
pub fn format_qwen35_tool_calls_xml(calls: &[ParsedToolCall]) -> String {
    let mut out = String::new();
    for (idx, call) in calls.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        if let Ok(JsonVal::Object(map)) = parse_json(call.arguments.as_bytes()) {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                out.push_str("<parameter=");
                out.push_str(k);
                out.push_str(">\n");
                match &map[k] {
                    JsonVal::Str(s) => out.push_str(s),
                    other => out.push_str(&json_val_to_string(other)),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

/// Format a full Qwen3.5 multi-turn conversation (grouping consecutive `role: "tool"` messages
/// into one `<|im_start|>user\n<tool_response>...</tool_response><|im_end|>` block).
pub fn format_qwen35_chat_history(
    system_prompt: Option<&str>,
    tools_json: &[String],
    messages: &[QwenChatMessage],
) -> String {
    let mut out = String::new();
    if system_prompt.is_some() || !tools_json.is_empty() {
        out.push_str("<|im_start|>system\n");
        if let Some(sys) = system_prompt {
            out.push_str(sys);
        }
        if !tools_json.is_empty() {
            if system_prompt.is_some_and(|s| !s.is_empty()) {
                out.push_str("\n\n");
            }
            out.push_str(&format_qwen35_tools_system_block(tools_json));
        }
        out.push_str("<|im_end|>\n");
    }

    let mut i = 0usize;
    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == "tool" {
            out.push_str("<|im_start|>user");
            while i < messages.len() && messages[i].role == "tool" {
                out.push_str("\n<tool_response>\n");
                out.push_str(&messages[i].content);
                out.push_str("\n</tool_response>");
                i += 1;
            }
            out.push_str("<|im_end|>\n");
            continue;
        }

        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        if msg.role == "assistant" {
            if let Some(reason) = msg.reasoning_content.as_deref() {
                if !reason.is_empty() {
                    out.push_str("<think>\n");
                    out.push_str(reason);
                    out.push_str("\n</think>\n");
                }
            }
            out.push_str(&msg.content);
            if !msg.tool_calls.is_empty() {
                if !msg.content.is_empty() {
                    out.push('\n');
                }
                out.push_str(&format_qwen35_tool_calls_xml(&msg.tool_calls));
            }
        } else {
            out.push_str(&msg.content);
        }
        out.push_str("<|im_end|>\n");
        i += 1;
    }

    out.push_str("<|im_start|>assistant\n");
    out
}

/// Official `Qwen/Qwen3.5` `chat_template.jinja` prompt formatter with explicit `enable_thinking`
/// suffix (`<think>\n` vs `<think>\n\n</think>\n\n`) and optional root system+tools split index
/// (byte offset right after the closing `<|im_end|>\n` of the system+tools turn for root pinning!).
pub fn format_qwen35_chat_history_with_thinking(
    system_prompt: Option<&str>,
    tools_json: &[String],
    messages: &[QwenChatMessage],
    enable_thinking: bool,
) -> (String, Option<usize>) {
    let mut out = String::new();
    let mut root_end_byte: Option<usize> = None;
    if system_prompt.is_some() || !tools_json.is_empty() {
        out.push_str("<|im_start|>system\n");
        if !tools_json.is_empty() {
            out.push_str(&format_qwen35_tools_system_block(tools_json));
            if let Some(sys) = system_prompt {
                let s = sys.trim();
                if !s.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(s);
                }
            }
        } else if let Some(sys) = system_prompt {
            out.push_str(sys.trim());
        }
        out.push_str("<|im_end|>\n");
        root_end_byte = Some(out.len());
    }

    let mut i = 0usize;
    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == "system" {
            i += 1;
            continue;
        }
        if msg.role == "tool" {
            out.push_str("<|im_start|>user");
            while i < messages.len() && messages[i].role == "tool" {
                out.push_str("\n<tool_response>\n");
                out.push_str(&messages[i].content);
                out.push_str("\n</tool_response>");
                i += 1;
            }
            out.push_str("<|im_end|>\n");
            continue;
        }

        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        if msg.role == "assistant" {
            if let Some(reason) = msg.reasoning_content.as_deref() {
                if !reason.is_empty() {
                    out.push_str("<think>\n");
                    out.push_str(reason);
                    out.push_str("\n</think>\n\n");
                }
            }
            out.push_str(&msg.content);
            if !msg.tool_calls.is_empty() {
                if !msg.content.trim().is_empty() {
                    out.push_str("\n\n");
                }
                out.push_str(&format_qwen35_tool_calls_xml(&msg.tool_calls));
            }
        } else {
            out.push_str(&msg.content);
        }
        out.push_str("<|im_end|>\n");
        i += 1;
    }

    out.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        out.push_str("<think>\n");
    } else {
        out.push_str("<think>\n\n</think>\n\n");
    }
    (out, root_end_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_chars(s: &str) -> Vec<ParsedStreamEvent> {
        let mut p = ToolStreamParser::new();
        let mut out = Vec::new();
        for ch in s.chars() {
            let mut tmp = [0u8; 4];
            out.extend(p.push(ch.encode_utf8(&mut tmp)));
        }
        out.extend(p.finish());
        out
    }

    fn collect_content(evs: &[ParsedStreamEvent]) -> String {
        evs.iter()
            .filter_map(|e| match e {
                ParsedStreamEvent::ContentDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect()
    }

    fn collect_reasoning(evs: &[ParsedStreamEvent]) -> String {
        evs.iter()
            .filter_map(|e| match e {
                ParsedStreamEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect()
    }

    fn collect_calls(evs: &[ParsedStreamEvent]) -> Vec<ParsedToolCall> {
        evs.iter()
            .filter_map(|e| match e {
                ParsedStreamEvent::ToolCallDelta(c) => Some(c.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn test_01_plain_content_passthrough() {
        let evs = stream_chars("Hello, Dyalith!");
        assert_eq!(collect_content(&evs), "Hello, Dyalith!");
        assert!(collect_reasoning(&evs).is_empty());
        assert!(collect_calls(&evs).is_empty());
    }

    #[test]
    fn test_02_holdback_never_leaks_partial_lt_or_tag_prefix() {
        let mut p = ToolStreamParser::new();
        assert!(p.push("<").is_empty());
        assert!(p.push("to").is_empty());
        assert!(p.push("ol_ca").is_empty());
        assert!(p.push("ll>").is_empty());
        assert!(p.push("{\"name\":\"ping\",\"arguments\":{}}").is_empty());
        assert!(p.push("</tool_").is_empty());
        let done = p.push("call>");
        assert_eq!(collect_content(&done), "");
        let calls = collect_calls(&done);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn test_03_holdback_think_tag_char_by_char() {
        let evs = stream_chars("<think>step 1\nstep 2</think>Final answer.");
        assert_eq!(collect_reasoning(&evs), "step 1\nstep 2");
        assert_eq!(collect_content(&evs), "Final answer.");
    }

    #[test]
    fn test_04_false_positive_lt_in_math_is_emitted_cleanly() {
        let evs = stream_chars("if a < b && c <think>ok</think> done");
        assert_eq!(collect_content(&evs), "if a < b && c  done");
        assert_eq!(collect_reasoning(&evs), "ok");
    }

    #[test]
    fn test_05_double_lt_before_tool_call() {
        let evs = stream_chars("<<tool_call>{\"name\":\"ls\",\"arguments\":{\"p\":\".\"}}</tool_call>");
        assert_eq!(collect_content(&evs), "<");
        let calls = collect_calls(&evs);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ls");
    }

    #[test]
    fn test_06_qwen35_xml_basic_tool_call() {
        let s = "<tool_call>\n<function=get_weather>\n<parameter=location>\nSan Francisco, CA\n</parameter>\n<parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</tool_call>";
        let evs = stream_chars(s);
        let calls = collect_calls(&evs);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments,
            r#"{"location":"San Francisco, CA","unit":"fahrenheit"}"#
        );
    }

    #[test]
    fn test_07_qwen35_xml_multiline_argument_preserved() {
        let s = "<tool_call>\n<function=write_file>\n<parameter=path>\nmain.rs\n</parameter>\n<parameter=content>\nfn main() {\n    println!(\"hi\");\n}\n</parameter>\n</function>\n</tool_call>";
        let evs = stream_chars(s);
        let calls = collect_calls(&evs);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments,
            r#"{"path":"main.rs","content":"fn main() {\n    println!(\"hi\");\n}"}"#
        );
    }

    #[test]
    fn test_08_qwen35_xml_empty_arguments() {
        let s = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>";
        let calls = collect_calls(&stream_chars(s));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments, "{}");
    }

    #[test]
    fn test_09_qwen35_xml_empty_string_parameter() {
        let s = "<tool_call>\n<function=echo>\n<parameter=msg>\n\n</parameter>\n</function>\n</tool_call>";
        let calls = collect_calls(&stream_chars(s));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, r#"{"msg":""}"#);
    }

    #[test]
    fn test_10_qwen35_xml_typed_json_scalars_and_arrays() {
        let s = "<tool_call>\n<function=search>\n<parameter=limit>\n25\n</parameter>\n<parameter=exact>\ntrue\n</parameter>\n<parameter=tags>\n[\"rust\",\"sass\"]\n</parameter>\n<parameter=zip>\n00701\n</parameter>\n</function>\n</tool_call>";
        let calls = collect_calls(&stream_chars(s));
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments,
            r#"{"limit":25,"exact":true,"tags":["rust","sass"],"zip":"00701"}"#
        );
    }

    #[test]
    fn test_11_json_tool_call_with_object_arguments() {
        let s = r#"<tool_call>{"name":"read_file","arguments":{"path":"/etc/hosts","limit":10}}</tool_call>"#;
        let calls = collect_calls(&stream_chars(s));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments, r#"{"limit":10,"path":"/etc/hosts"}"#);
    }

    #[test]
    fn test_12_json_tool_call_with_stringified_arguments() {
        let s = r#"<tool_call>{"name":"run","arguments":"{\"cmd\":\"ls\"}"}</tool_call>"#;
        let calls = collect_calls(&stream_chars(s));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "run");
        assert_eq!(calls[0].arguments, r#"{"cmd":"ls"}"#);
    }

    #[test]
    fn test_13_multiple_consecutive_tool_calls_mixed_xml_and_json() {
        let s = "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":{\"y\":2}}</tool_call>";
        let evs = stream_chars(s);
        let calls = collect_calls(&evs);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[1].name, "b");
        assert_eq!(collect_content(&evs), "\n");
    }

    #[test]
    fn test_14_thinking_followed_by_content_and_tool_call() {
        let s = "<think>Need weather.</think>Checking now.<tool_call>\n<function=wx>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>";
        let evs = stream_chars(s);
        assert_eq!(collect_reasoning(&evs), "Need weather.");
        assert_eq!(collect_content(&evs), "Checking now.");
        let calls = collect_calls(&evs);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "wx");
    }

    #[test]
    fn test_15_lt_inside_reasoning_does_not_end_think() {
        let evs = stream_chars("<think>check x < 5 and <b>ok</b></think>yes");
        assert_eq!(collect_reasoning(&evs), "check x < 5 and <b>ok</b>");
        assert_eq!(collect_content(&evs), "yes");
    }

    #[test]
    fn test_16_html_tag_starting_with_t_is_not_swallowed() {
        let evs = stream_chars("<table><tr><td>hi</td></tr></table>");
        assert_eq!(collect_content(&evs), "<table><tr><td>hi</td></tr></table>");
    }

    #[test]
    fn test_17_partial_close_think_prefix_at_eof_flushes_to_reasoning() {
        let mut p = ToolStreamParser::new();
        assert_eq!(collect_reasoning(&p.push("<think>abc</thi")), "abc");
        let tail = p.finish();
        assert_eq!(collect_reasoning(&tail), "</thi");
    }

    #[test]
    fn test_18_unclosed_tool_call_at_eof_flushes_safely_to_content() {
        let mut p = ToolStreamParser::new();
        assert!(p.push("<tool_call><function=broken>").is_empty());
        let tail = p.finish();
        assert_eq!(collect_content(&tail), "<tool_call><function=broken>");
    }

    #[test]
    fn test_19_malformed_tool_call_falls_back_to_content() {
        let s = "<tool_call>not valid xml or json</tool_call>";
        let evs = stream_chars(s);
        assert!(collect_calls(&evs).is_empty());
        assert_eq!(collect_content(&evs), s);
    }

    #[test]
    fn test_20_format_tools_system_block_matches_qwen35_schema() {
        let tools = vec![r#"{"type":"function","function":{"name":"ls"}}"#.to_string()];
        let block = format_qwen35_tools_system_block(&tools);
        assert!(block.starts_with("# Tools\n\nYou have access to the following functions:\n\n<tools>\n"));
        assert!(block.contains(r#"{"type":"function","function":{"name":"ls"}}"#));
        assert!(block.contains("</tools>"));
        assert!(block.contains("<function=example_function_name>"));
        assert!(block.contains("<IMPORTANT>"));
        assert!(block.contains("ONLY reply"));
    }

    #[test]
    fn test_21_format_history_groups_consecutive_tool_responses() {
        let tools = vec![r#"{"type":"function","function":{"name":"a"}}"#.to_string()];
        let msgs = vec![
            QwenChatMessage::simple("user", "Run both"),
            QwenChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                reasoning_content: Some("Calling a and b".to_string()),
                tool_calls: vec![
                    ParsedToolCall {
                        index: 0,
                        id: "call_0".to_string(),
                        name: "a".to_string(),
                        arguments: r#"{"x":1}"#.to_string(),
                    },
                    ParsedToolCall {
                        index: 1,
                        id: "call_1".to_string(),
                        name: "b".to_string(),
                        arguments: "{}".to_string(),
                    },
                ],
            },
            QwenChatMessage::simple("tool", "res_a"),
            QwenChatMessage::simple("tool", "res_b"),
        ];
        let rendered = format_qwen35_chat_history(Some("You are Hermes."), &tools, &msgs);
        assert!(rendered.contains("<|im_start|>system\nYou are Hermes.\n\n# Tools"));
        assert!(rendered.contains("<think>\nCalling a and b\n</think>\n<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"));
        assert!(rendered.contains("<|im_start|>user\n<tool_response>\nres_a\n</tool_response>\n<tool_response>\nres_b\n</tool_response><|im_end|>\n"));
        assert_eq!(rendered.matches("<|im_start|>user\n<tool_response>").count(), 1);
        assert!(rendered.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_22_utf8_cyrillic_and_emoji_stream_cleanly() {
        let s = "<think>Думаю... 🧠</think>Привет, мир! <tool_call>\n<function=say>\n<parameter=text>\nГотово ✅\n</parameter>\n</function>\n</tool_call>";
        let evs = stream_chars(s);
        assert_eq!(collect_reasoning(&evs), "Думаю... 🧠");
        assert_eq!(collect_content(&evs), "Привет, мир! ");
        let calls = collect_calls(&evs);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, r#"{"text":"Готово ✅"}"#);
    }

    #[test]
    fn test_23_custom_call_id_prefix() {
        let mut p = ToolStreamParser::with_call_id_prefix("req42_tc_");
        let evs = p.push("<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>");
        let calls = collect_calls(&evs);
        assert_eq!(calls[0].id, "req42_tc_0");
    }

    #[test]
    fn test_24_nested_json_arguments_in_xml_parameter() {
        let s = "<tool_call>\n<function=cfg>\n<parameter=payload>\n{\"k\":[1,2],\"ok\":true}\n</parameter>\n</function>\n</tool_call>";
        let calls = collect_calls(&stream_chars(s));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, r#"{"payload":{"k":[1,2],"ok":true}}"#);
    }
}
