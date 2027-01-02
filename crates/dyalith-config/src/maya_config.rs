//! Pure-Rust (`std`-only, ZERO external crates) Configuration, JSON Serialization,
//! Live VRAM/RAM Budget Calculator (`--expert-slots auto`), and `systemd --user` Unit Generator
//! for Project Maya v1.2.39 parity on bare-metal 4× Volta (`sm_70`, ZERO CUDA).

#![allow(dead_code)]

use std::fs;
use std::path::Path;

use dyalith_spec::kv_layout::{
    resolve_tq_direct_slots, CONT_BATCH_MAX_SLOTS, HEAD_DIM, INDEX_HEAD_DIM, KV_SOURCE_RATIOS,
    TOTAL_LAYERS, WINDOW_RING_CAP, WINDOW_RING_CAP_EXTRA,
};
use dyalith_spec::expert_layout::{EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES};
use dyalith_core::json::{parse_json, JsonVal};
use dyalith_core::sharding::split_blocks_max;

/// Native trained context window of `DeepSeek-V4.1-Flash-1214` (`config.json: max_position_embeddings`).
/// Higher values (`>1M`, e.g., `2M`, `4M`) are explicitly allowed with dynamic YaRN RoPE scaling!
pub const NATIVE_MAX_CONTEXT: usize = 1_048_576;
pub const YARN_ORIGINAL_CTX: usize = 65_536;
/// PR #33 Pillar 2A: Compact GPU-resident RoPE cos/sin table cap (`65,536` positions = `32 MiB` vs `128 MiB`,
/// reclaiming `+96 MiB/GPU = +22` exact MXFP4 slots/GPU!). Positions `>= 65,536` seamlessly use our
/// bit-exact on-the-fly FP32 `rope_dyn_win` / `rope_dyn_cmp` path already active for `>262K`!
pub const ROPE_COS_SIN_GPU_CAP: usize = 65_536;
pub const DEFAULT_PORT: u16 = 8091;
pub const EXPERT_SLOT_BYTES: usize =
    EXP_W1_BYTES * 2 + EXP_S1_BYTES * 2 + EXP_W2_BYTES + EXP_S2_BYTES;
pub const ENGRAM_RAM_GIB: f64 = 189.17;
pub const MAYA_IQ2_ENGRAM_RAM_GIB: f64 = 150.22;

/// Detect whether `model_dir` points to a `Maya-S` (`IQ2_XXS` + `Q8_0` + `Q6_K`) manifest bundle.
pub fn is_maya_iq2_dir(model_dir: &str) -> bool {
    let root = Path::new(model_dir);
    root.join("maya-ds4").join("tensors.txt").exists() || root.join("tensors.txt").exists()
}

pub use dyalith_core::json::json_quote;
pub use dyalith_spec::kv_layout::{EmbdMmapMode, KvCacheMode, KvFormat, KvMode};
pub use crate::residency_planner::{
    ResidencyStrategy, DEFAULT_PIPE_PREFILL_BUF_MIB, DEFAULT_PIPE_PREFILL_CHUNKS,
    DEFAULT_PIPE_PREFILL_MIN_TOKENS,
};

/// Default local directory for `.brain` containers (`$HOME/.local/share/volta-tc-nocuda/brains`).
pub fn default_brain_dir() -> String {
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return Path::new(&home)
                .join(".local/share/volta-tc-nocuda/brains")
                .to_string_lossy()
                .into_owned();
        }
    }
    "./brains".to_string()
}

/// Split `PATH[:SCALE]` (`XOLOTL_STEER` syntax) without breaking Windows drive letters or paths containing colons.
pub fn parse_focus_file_spec(spec: &str) -> (String, Option<f32>) {
    let trimmed = spec.trim();
    if let Some((left, right)) = trimmed.rsplit_once(':') {
        if !left.is_empty() && !right.is_empty() {
            if let Ok(sc) = right.trim().parse::<f32>() {
                if sc.is_finite() {
                    return (left.trim().to_string(), Some(sc.clamp(0.0, 2.0)));
                }
            }
        }
    }
    (trimmed.to_string(), None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertSlotsSpec {
    Auto,
    Fixed(usize),
}

impl ExpertSlotsSpec {
    pub fn parse(s: &str) -> Result<Self, String> {
        if s.trim().eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            let n: usize = s.trim().parse().map_err(|_| format!("invalid expert_slots '{s}'"))?;
            if n < 6 {
                return Err(format!("expert_slots must be >= 6 (got {n})"));
            }
            Ok(Self::Fixed(n))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    Max,
    Custom(u8),
}

impl ReasoningEffort {
    pub fn to_string_value(self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::Low => "low".to_string(),
            Self::Medium => "medium".to_string(),
            Self::High => "high".to_string(),
            Self::Max => "max".to_string(),
            Self::Custom(v) => v.to_string(),
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        let trimmed = s.trim();
        if let Ok(n) = trimmed.parse::<u32>() {
            if n == 0 {
                return Ok(Self::None);
            }
            if (1..=100).contains(&n) {
                return Ok(Self::Custom(n as u8));
            }
            return Err(format!(
                "invalid numeric reasoning_effort '{s}' (expected 0 or 1..=100)"
            ));
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "none" | "off" | "false" => Ok(Self::None),
            "low" | "minimal" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" | "on" | "true" => Ok(Self::High),
            "max" | "xhigh" => Ok(Self::Max),
            other => Err(format!(
                "invalid reasoning_effort '{other}' (expected none|minimal|low|medium|high|max|xhigh|1..100)"
            )),
        }
    }
    pub fn parse_json_val(v: &JsonVal) -> Result<Self, String> {
        if let Some(s) = v.as_str() {
            return Self::parse(s);
        }
        if let Some(n) = v.as_i64() {
            if n == 0 {
                return Ok(Self::None);
            }
            if (1..=100).contains(&n) {
                return Ok(Self::Custom(n as u8));
            }
            return Err(format!(
                "invalid numeric reasoning_effort {n} (expected 0 or 1..=100)"
            ));
        }
        Err("invalid reasoning_effort (expected string or integer 0..=100)".to_string())
    }
    pub fn thinking_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
    /// Official DeepSeek-V4.1 numeric prompt-conditioning budget (`1..=100`, or `0` when disabled):
    /// `low`/`minimal` -> `50`, `medium`/`high` -> `75`, `max`/`xhigh` -> `100`, `Custom(n)` -> `n`.
    pub fn budget(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Low => 50,
            Self::Medium | Self::High => 75,
            Self::Max => 100,
            Self::Custom(n) => n.clamp(1, 100),
        }
    }
    /// Official DeepSeek-V4.1 & Maya use `Reasoning Effort: N` strictly as prompt conditioning,
    /// NEVER forcibly truncating `<think>` mid-thought (`Some(0)` only when thinking is disabled).
    pub fn max_think_tokens(self) -> Option<usize> {
        match self {
            Self::None => Some(0),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub max_tokens: usize,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            max_tokens: 512,
            seed: None,
            stop: Vec::new(),
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() > 1e-6
            || self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6 && !self.has_penalties()
    }

    pub fn to_json(&self) -> String {
        let seed_s = match self.seed {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        };
        let stops: Vec<String> = self.stop.iter().map(|s| json_quote(s)).collect();
        format!(
            "{{\"temperature\":{:.4},\"top_p\":{:.4},\"top_k\":{},\"min_p\":{:.4},\"repetition_penalty\":{:.4},\"presence_penalty\":{:.4},\"frequency_penalty\":{:.4},\"max_tokens\":{},\"seed\":{},\"stop\":[{}]}}",
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
            self.max_tokens,
            seed_s,
            stops.join(",")
        )
    }

    pub fn apply_json_overlay(&mut self, obj: &JsonVal) {
        if let Some(v) = obj.get("temperature").and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
            self.temperature = (v as f32).clamp(0.0, 5.0);
        }
        if let Some(v) = obj.get("top_p").and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
            self.top_p = (v as f32).clamp(0.0, 1.0);
        }
        if let Some(v) = obj.get("top_k").and_then(|x| x.as_u64()) {
            self.top_k = (v as usize).min(256_000);
        }
        if let Some(v) = obj.get("min_p").and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
            self.min_p = (v as f32).clamp(0.0, 1.0);
        }
        if let Some(v) = obj.get("repetition_penalty").and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
            self.repetition_penalty = (v as f32).clamp(0.1, 4.0);
        }
        if let Some(v) = obj.get("presence_penalty").and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
            self.presence_penalty = (v as f32).clamp(-4.0, 4.0);
        }
        if let Some(v) = obj.get("frequency_penalty").and_then(|x| x.as_f64()).filter(|x| x.is_finite()) {
            self.frequency_penalty = (v as f32).clamp(-4.0, 4.0);
        }
        if let Some(v) = obj
            .get("max_completion_tokens")
            .or_else(|| obj.get("max_tokens"))
            .and_then(|x| x.as_u64())
        {
            self.max_tokens = (v as usize).clamp(1, 262_144);
        }
        if let Some(v) = obj.get("seed").and_then(|x| x.as_u64()) {
            self.seed = Some(v);
        }
        if let Some(s) = obj.get("stop") {
            if let Some(one) = s.as_str() {
                if !one.is_empty() && one.len() <= 256 {
                    self.stop = vec![one.to_string()];
                }
            } else if let Some(arr) = s.as_arr() {
                self.stop = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(|st| st.to_string()))
                    .filter(|st| !st.is_empty() && st.len() <= 256)
                    .take(16)
                    .collect();
            }
        }
    }
}

/// Resolve default model directory from `DYALITH_MODEL_DIR`, falling back to common local paths.
pub fn default_model_dir() -> String {
    if let Ok(env_dir) = std::env::var("DYALITH_MODEL_DIR") {
        if !env_dir.trim().is_empty() {
            return env_dir.trim().to_string();
        }
    }
    let raid0 = "/mnt/raid0/models/DeepSeek-V4.1-Flash-1214";
    if Path::new(raid0).join("model-00046-of-00048.safetensors").exists()
        && Path::new(raid0).join("model-00048-of-00048.safetensors").exists()
    {
        raid0.to_string()
    } else {
        "./models/DeepSeek-V4.1-Flash-1214".to_string()
    }
}

/// Ergonomic first-class runtime presets applied in Pass 1 (before explicit CLI flags in Pass 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MayaPreset {
    /// Native `1M` context SRE/DevOps production profile (`fp4` resident KV, `parallel=2`, `high` effort).
    Sre1m,
    /// Ultra-low-latency interactive coding profile (`128K` `fp4` resident KV, `parallel=1`, `none` effort).
    CodeFast,
    /// `10M` long-context research profile (`10M` `turboquant` streaming KV, dynamic YaRN `160×`, `high` effort).
    Research10m,
    /// Bit-exact lossless baseline/audit profile (`64K` `fp16` resident KV, greedy `seed=42`, `0` approximations).
    Mxfp4Strict,
}

impl MayaPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sre1m => "sre-1m",
            Self::CodeFast => "code-fast",
            Self::Research10m => "research-10m",
            Self::Mxfp4Strict => "mxfp4-strict",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sre-1m" | "sre_1m" | "sre1m" => Ok(Self::Sre1m),
            "code-fast" | "code_fast" | "codefast" => Ok(Self::CodeFast),
            "research-10m" | "research_10m" | "research10m" => Ok(Self::Research10m),
            "mxfp4-strict" | "mxfp4_strict" | "mxfp4strict" => Ok(Self::Mxfp4Strict),
            other => Err(format!(
                "invalid --preset '{other}' (expected sre-1m|code-fast|research-10m|mxfp4-strict)"
            )),
        }
    }

    pub fn apply(self, cfg: &mut MayaConfig) {
        match self {
            Self::Sre1m => {
                cfg.max_context = NATIVE_MAX_CONTEXT; // 1,048,576
                cfg.yarn_factor = None;
                cfg.kv_mode = KvMode::Resident;
                cfg.kv_format = KvFormat::Fp4;
                cfg.parallel = 4;
                cfg.kv_shadow_ram_gib = 8;
                cfg.expert_slots = ExpertSlotsSpec::Auto;
                cfg.use_dspark = true;
                cfg.coupled_drafts = true;
                cfg.coupled_draft_temp = 0.7;
                cfg.system_prefix_cache_mib = 2048;
                cfg.prompt_lookup = true;
                cfg.fast_prefill = true;
                cfg.prefill_chunk = 64;
                cfg.cpu_cold_moe = true;
                cfg.lru_admit_hits = 2;
                cfg.ram_skip_w = 0.0;
                cfg.default_reasoning_effort = ReasoningEffort::High;
                cfg.dsa_recency_eps = 0.0;
                cfg.dsa_head_filter = 0;
            }
            Self::CodeFast => {
                cfg.max_context = 131_072; // 128K
                cfg.yarn_factor = None;
                cfg.kv_mode = KvMode::Resident;
                cfg.kv_format = KvFormat::Fp4;
                cfg.parallel = 1;
                cfg.kv_shadow_ram_gib = 4;
                cfg.expert_slots = ExpertSlotsSpec::Auto;
                cfg.use_dspark = true;
                cfg.coupled_drafts = true;
                cfg.coupled_draft_temp = 0.7;
                cfg.system_prefix_cache_mib = 2048;
                cfg.prompt_lookup = true;
                cfg.fast_prefill = true;
                cfg.prefill_chunk = 64;
                cfg.cpu_cold_moe = true;
                cfg.lru_admit_hits = 2;
                cfg.ram_skip_w = 0.0;
                cfg.default_reasoning_effort = ReasoningEffort::None;
                cfg.dsa_recency_eps = 0.0;
                cfg.dsa_head_filter = 0;
            }
            Self::Research10m => {
                cfg.max_context = 10_485_760; // 10M (10 * 1,048,576)
                cfg.yarn_factor = None; // auto dynamic YaRN 160.0x
                cfg.kv_mode = KvMode::Streaming;
                cfg.kv_format = KvFormat::TurboQuant;
                cfg.parallel = 1;
                cfg.kv_shadow_ram_gib = 8;
                cfg.expert_slots = ExpertSlotsSpec::Auto;
                cfg.use_dspark = true;
                cfg.coupled_drafts = true;
                cfg.coupled_draft_temp = 0.7;
                cfg.system_prefix_cache_mib = 2048;
                cfg.prompt_lookup = true;
                cfg.fast_prefill = true;
                cfg.prefill_chunk = 64;
                cfg.cpu_cold_moe = true;
                cfg.lru_admit_hits = 2;
                cfg.ram_skip_w = 0.0;
                cfg.default_reasoning_effort = ReasoningEffort::High;
                cfg.dsa_recency_eps = 0.0;
                cfg.dsa_head_filter = 0;
            }
            Self::Mxfp4Strict => {
                cfg.max_context = 65_536; // 64K lossless FP16 KV
                cfg.yarn_factor = None;
                cfg.kv_mode = KvMode::Resident;
                cfg.kv_format = KvFormat::Fp16;
                cfg.parallel = 1;
                cfg.kv_shadow_ram_gib = 8;
                cfg.expert_slots = ExpertSlotsSpec::Auto;
                cfg.use_dspark = true;
                cfg.coupled_drafts = true;
                cfg.coupled_draft_temp = 0.7;
                cfg.system_prefix_cache_mib = 2048;
                cfg.prompt_lookup = true;
                cfg.fast_prefill = true;
                cfg.prefill_chunk = 64;
                cfg.cpu_cold_moe = true;
                cfg.lru_admit_hits = 2;
                cfg.ram_skip_w = 0.0;
                cfg.default_reasoning_effort = ReasoningEffort::None;
                cfg.default_sampling = SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                    max_tokens: 512,
                    seed: Some(42),
                    stop: Vec::new(),
                };
                cfg.dsa_recency_eps = 0.0;
                cfg.dsa_head_filter = 0;
            }
        }
    }
}

/// PR #47: Server-side prompt-injection guard mode for untrusted `user`/`tool` messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptGuardMode {
    /// Disable prompt-injection scanning (control-token literal encoding & delimiter neutralization still stay active!).
    Off,
    /// Log `[PROMPT-GUARD]` warnings & increment telemetry counters without rejecting requests (default).
    Audit,
    /// Reject critical prompt-injection / exfiltration payloads with HTTP `400 Bad Request`.
    Block,
}

impl PromptGuardMode {
    pub fn as_str(self) -> &'static str {
        match self {
            PromptGuardMode::Off => "off",
            PromptGuardMode::Audit => "audit",
            PromptGuardMode::Block => "block",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" | "false" => Ok(PromptGuardMode::Off),
            "audit" | "warn" | "log" => Ok(PromptGuardMode::Audit),
            "block" | "enforce" | "strict" => Ok(PromptGuardMode::Block),
            other => Err(format!("invalid prompt_guard '{other}' (expected off|audit|block)")),
        }
    }
}

/// PR #48: Engine-level egress firewall mode inspecting outgoing DSML `tool_calls` before they reach clients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolEgressGuardMode {
    /// Enforce declared-tool allowlist only (never block declared tool payloads).
    Off,
    /// Log & count dangerous tool-call payloads without blocking.
    Audit,
    /// Block unconditional host-killers ALWAYS, and block dangerous RCE/exfil/tamper tool calls whenever
    /// any untrusted `role: "tool"` message in the request triggered PromptGuard (default!).
    TaintedBlock,
    /// Unconditionally block all dangerous RCE/exfil/tamper tool calls even without taint.
    Block,
}

impl ToolEgressGuardMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ToolEgressGuardMode::Off => "off",
            ToolEgressGuardMode::Audit => "audit",
            ToolEgressGuardMode::TaintedBlock => "tainted_block",
            ToolEgressGuardMode::Block => "block",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" | "false" => Ok(ToolEgressGuardMode::Off),
            "audit" | "warn" | "log" => Ok(ToolEgressGuardMode::Audit),
            "tainted_block" | "tainted" | "dual" => Ok(ToolEgressGuardMode::TaintedBlock),
            "block" | "strict" | "enforce" => Ok(ToolEgressGuardMode::Block),
            other => Err(format!(
                "invalid tool_egress_guard '{other}' (expected off|audit|tainted_block|block)"
            )),
        }
    }
}

/// PR #50: Invariant policy mode governing Trusted Plan (P) + per-argument HIGH/LOW sink enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShieldPolicyMode {
    /// Disable invariant plan/sink evaluation (Stage 1 PromptGuard + Stage 2 ToolEgressGuard still run).
    Off,
    /// Evaluate Trusted Plan (P) + HIGH/LOW sink policies, log `[DYALITH-SHIELD-POLICY]` audit notices
    /// and update `/api/metrics` counters without blocking declared tools beyond `tool_egress_guard` (default).
    Audit,
    /// Enforce the full CaMeL/FIDES invariant matrix: block out-of-plan privileged tools and `BlockLow`
    /// sinks unconditionally, and intercept `ConfirmLow` tainted actions with structured confirm notices.
    Enforce,
}

impl ShieldPolicyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ShieldPolicyMode::Off => "off",
            ShieldPolicyMode::Audit => "audit",
            ShieldPolicyMode::Enforce => "enforce",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" | "false" => Ok(ShieldPolicyMode::Off),
            "audit" | "warn" | "log" => Ok(ShieldPolicyMode::Audit),
            "enforce" | "strict" | "block" => Ok(ShieldPolicyMode::Enforce),
            other => Err(format!(
                "invalid shield_policy '{other}' (expected off|audit|enforce)"
            )),
        }
    }
}

/// PR #47: Deterministic non-zero 64-bit FNV-1a tenant hash for isolating KV slots, shadow cache,
/// system-prefix cache, and `.brain` bindings across distinct API keys (`0` = shared/unscoped).
pub fn compute_tenant_id(secret: &str) -> u64 {
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"DYALITH-TENANT-V1\0" {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in trimmed.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 { 1 } else { h }
}

/// PR #52: Air-gapped loopback-only URL validator for `shield_tier2_endpoint`
/// (`http://127.0.0.1[:port][/path]`, `http://localhost[:port][/path]`, `http://[::1][:port][/path]`).
pub fn validate_loopback_http_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'@') {
        return Err(
            "shield_tier2_endpoint must not contain whitespace, control bytes, or '@' credentials"
                .to_string(),
        );
    }
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return Err(
            "shield_tier2_endpoint must use local loopback http:// (127.0.0.1, localhost, or [::1])"
                .to_string(),
        );
    };
    let authority = rest.split('/').next().unwrap_or("");
    let (host, port_opt) = if let Some(after_lb) = authority.strip_prefix('[') {
        let Some(rb) = after_lb.find(']') else {
            return Err("shield_tier2_endpoint invalid IPv6 host bracket".to_string());
        };
        let h = &after_lb[..rb];
        let tail = &after_lb[rb + 1..];
        let p = if tail.is_empty() {
            None
        } else if let Some(ps) = tail.strip_prefix(':') {
            Some(ps)
        } else {
            return Err("shield_tier2_endpoint invalid characters after IPv6 host".to_string());
        };
        (h, p)
    } else {
        match authority.rsplit_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    let is_loopback = host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1";
    if !is_loopback {
        return Err(format!(
            "shield_tier2_endpoint host '{host}' rejected: only local loopback (127.0.0.1, localhost, [::1]) is permitted"
        ));
    }
    if let Some(ps) = port_opt {
        let port: u16 = ps
            .parse()
            .map_err(|_| format!("shield_tier2_endpoint invalid port '{ps}'"))?;
        if port == 0 {
            return Err("shield_tier2_endpoint port must be >= 1".to_string());
        }
    }
    Ok(())
}

/// Complete engine & server configuration covering 100% of Project Maya v1.2.39 knobs + uncapped `>1M` YaRN.
#[derive(Debug, Clone)]
pub struct MayaConfig {
    pub model_dir: String,
    /// Directory storing portable `.brain` (`VTBRN001`) SHA-256 verified KV containers (`--brain-dir`).
    pub brain_dir: String,
    pub gpus: Vec<usize>,
    pub num_layers: usize,
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    /// PR #47: Optional dedicated admin API key(s) (comma-separated) for privileged routes (`/api/reload`,
    /// `/api/admin/*`, client `ablate`, and raw `/v1/completions`).
    pub admin_api_key: Option<String>,
    /// PR #47: Allow non-admin clients to toggle `"ablate": true` per request (default `false`!).
    pub allow_client_ablate: bool,
    /// PR #48: Allow non-admin clients to toggle `"focus"` steering per request (default `false`!).
    pub allow_client_focus: bool,
    /// PR #47: Allow non-admin clients to call raw `POST /v1/completions` (`RawPrompt`, default `false`!).
    pub allow_raw_completions: bool,
    /// PR #48: Allow mid-conversation `role: "system"` / `"developer"` turns after `user`/`tool` messages (default `true`; audited by PromptGuard!).
    pub allow_mid_conversation_system: bool,
    /// PR #47: Isolate KV slots, `shadow_cache`, `sys_prefix_cache`, and multi-key `.brain` namespaces by API-key tenant hash (default `true`!).
    pub tenant_isolation: bool,
    /// PR #47: Prompt-injection guard mode (`off` | `audit` | `block`, default `audit`).
    pub prompt_guard: PromptGuardMode,
    /// PR #48: Egress tool-call firewall mode (`off` | `audit` | `tainted_block` | `block`, default `tainted_block`).
    pub tool_egress_guard: ToolEgressGuardMode,
    /// PR #50: Invariant Trusted-Plan + HIGH/LOW sink policy mode (`off` | `audit` | `enforce`, default `audit`).
    pub shield_policy: ShieldPolicyMode,
    /// PR #50: Enable model-generated Trusted-Only Plan Fork (O3 on `System+User` KV, cached per user turn; default `false`).
    pub shield_plan_fork: bool,
    /// PR #51: Optional path to a calibrated `"SHP1"` binary probe pack (`NORM_SYSMEM_OFF` linear probes + Ledoit–Wolf Mahalanobis).
    pub shield_probe_file: Option<String>,
    /// PR #51: Enable triggered zero-copy taint-closed `O2` counterfactual verification on `<｜DSML｜ invoke>` tokens (default `false`).
    pub shield_counterfactual: bool,
    /// PR #51: Split-conformal target session-level false-positive budget `alpha` (default `0.02` = 2%).
    pub shield_conformal_alpha: f32,
    /// PR #52: Optional `"STR1"` CounterSteer vector file for opt-in encoder-side `Tool`-token orthogonal suppression.
    pub shield_countersteer_file: Option<String>,
    /// PR #52: Opt-in encoder-side `CounterSteer` orthogonal projection scale (`0.0` default = OFF / `0 ULP` bypass!).
    pub shield_countersteer_scale: f32,
    /// PR #52: Optional local loopback-only Tier-2 semantic sidecar endpoint (`http://127.0.0.1|localhost|[::1]:PORT/path`, default `None`).
    pub shield_tier2_endpoint: Option<String>,
    /// PR #52: Opt-in same-model quarantined `<= 2K` evidence extractor on `Confirm`/`Block` events (default `false`).
    pub shield_evidence_extract: bool,
    /// PR #48: Hard upper cap on per-request `max_tokens` / `max_completion_tokens` (prevents slot-lock DoS; default `65_536`).
    pub max_completion_tokens_cap: usize,
    pub cors_origins: Vec<String>,
    pub parallel: usize,
    /// Bounded in-RAM LRU KV shadow cache cap in GiB (`0` disables spill-on-evict; default `8` GiB).
    /// Automatically preserves evicted `>= 16K`-token KV sessions in host RAM for `~50–150 ms` restore!
    pub kv_shadow_ram_gib: usize,
    /// PR #30 Pillar 2 (`OBS-11`): Bounded in-RAM read-only system+tools prefix cache cap in MiB (`0` disables; default `2048` MiB = `2 GiB`).
    /// Automatically caches shared `<｜System｜> + tools` KV prefixes (`>= 256` tokens) across independent requests for `~2–4 ms` TTFT!
    pub system_prefix_cache_mib: usize,
    /// Optional NVMe Tier-3 persistent directory for pinned `system + tools` prefix snapshots (`--prefix-cache-dir <PATH>`).
    pub prefix_cache_dir: Option<String>,
    /// Optional pruned draft vocabulary size for native MTP / `DSpark` heads (`--mtp-pruned-vocab <N>`,
    /// e.g. `40500`; `None` = full model vocabulary with zero fallback overhead).
    pub mtp_pruned_vocab: Option<usize>,
    pub max_context: usize,
    pub yarn_factor: Option<f64>,
    pub kv_mode: KvMode,
    /// Auto-TurboQuant KV cache precision policy (`--kv-mode auto|fp32|k8v4|sealkv4`, default `auto`).
    pub kv_cache_mode: KvCacheMode,
    /// Zero-VRAM disk `mmap` embedding policy (`--embd-mmap auto|on|off`, default `auto`).
    pub embd_mmap_mode: EmbdMmapMode,
    pub kv_format: KvFormat,
    pub expert_slots: ExpertSlotsSpec,
    pub vram_reserve_mib: usize,
    pub prewarm_per_layer: usize,
    pub preload_engram: bool,
    pub mmap_experts: bool,
    pub ram_margin_gb: usize,
    pub ram_skip_engram: bool,
    pub use_dspark: bool,
    pub dspark_conf: f32,
    /// PR #30 Pillar 1 (`OBS-12`): Exact mathematically lossless speculative coupled drafting (`COUPLED_DRAFTS`)
    /// when `temperature > 0` (strict 0-LSB bypass on greedy `temperature == 0`!).
    pub coupled_drafts: bool,
    /// Fraction of request temperature used by the coupled drafter (`COUPLED_DRAFT_TEMP`, default `0.7`).
    pub coupled_draft_temp: f32,
    pub prompt_lookup: bool,
    pub prefill_chunk: usize,
    pub fast_prefill: bool,
    /// Optional residency strategy override (`None` = auto iron rule: TP / layer-split / hybrid-cpu-moe).
    pub residency_strategy: Option<ResidencyStrategy>,
    /// Fixed per-GPU pipe buffer in MiB for non-NVLink PCIe pipelined prefill (default `32` MiB; `0` disables).
    pub pipe_prefill_buf_mib: usize,
    /// Relay ring chunk count for non-NVLink PCIe pipelined prefill (default `8`).
    pub pipe_prefill_chunks: usize,
    /// Minimum prompt token count auto-activating non-NVLink PCIe pipelined prefill (default `4096`).
    pub pipe_prefill_min_tokens: usize,
    /// Optional CPU MoE thread override (`None` = auto DDR memory-channel cap without SMT).
    pub cpu_moe_threads: Option<usize>,
    pub candidate_mult: usize,
    /// Opt-in monotonic recency tie-breaker for `1M–10M` DSA indexing (`0.0` default = strict 0-LSB bypass!).
    pub dsa_recency_eps: f32,
    /// Opt-in certified 2-phase head filter Phase-1 head count (`0` default = disabled / 0-LSB bypass; `1..=31`).
    pub dsa_head_filter: usize,
    /// Execute 1-shot cold MXFP4 experts directly in host RAM on NUMA-pinned AVX-512 cores (overlapped with GPU!).
    pub cpu_cold_moe: bool,
    /// Minimum access count before a cold expert is promoted into VRAM LRU (`2` = TinyLFU 2-hit admission!).
    pub lru_admit_hits: u16,
    /// Optional Maya weak-cold-expert skip threshold (`0.0` = OFF / 100% lossless; e.g. `0.10` skips weak cold misses).
    pub ram_skip_w: f32,
    pub ablate_path: Option<String>,
    pub ablate_scale: f32,
    pub ablate_default: bool,
    /// PR #34 Pillar 3B: Optional `XOLOTL_STEER` (`STR1`) Focus steering file (`--focus-file` / `VOLTA_FOCUS_FILE` / `XOLOTL_STEER`).
    pub focus_file: Option<String>,
    /// Default per-request Focus steering scale (`0.0` = OFF so untouched requests remain 100% bit-identical!).
    pub focus_scale: f32,
    pub default_reasoning_effort: ReasoningEffort,
    pub default_sampling: SamplingParams,
}

impl Default for MayaConfig {
    fn default() -> Self {
        Self {
            model_dir: default_model_dir(),
            brain_dir: default_brain_dir(),
            gpus: vec![0, 1, 2, 3],
            num_layers: 40,
            host: "127.0.0.1".to_string(),
            port: DEFAULT_PORT,
            api_key: None,
            admin_api_key: None,
            allow_client_ablate: false,
            allow_client_focus: false,
            allow_raw_completions: false,
            allow_mid_conversation_system: true,
            tenant_isolation: true,
            prompt_guard: PromptGuardMode::Audit,
            tool_egress_guard: ToolEgressGuardMode::TaintedBlock,
            shield_policy: ShieldPolicyMode::Audit,
            shield_plan_fork: false,
            shield_probe_file: None,
            shield_counterfactual: false,
            shield_conformal_alpha: 0.02,
            shield_countersteer_file: None,
            shield_countersteer_scale: 0.0,
            shield_tier2_endpoint: None,
            shield_evidence_extract: false,
            max_completion_tokens_cap: 65_536,
            cors_origins: vec!["*".to_string()],
            parallel: 1,
            kv_shadow_ram_gib: 8,
            system_prefix_cache_mib: 2048,
            prefix_cache_dir: None,
            mtp_pruned_vocab: None,
            max_context: 32768,
            yarn_factor: None,
            kv_mode: KvMode::Resident,
            kv_cache_mode: KvCacheMode::Auto,
            embd_mmap_mode: EmbdMmapMode::Auto,
            kv_format: KvFormat::Fp16,
            expert_slots: ExpertSlotsSpec::Auto,
            vram_reserve_mib: 768,
            prewarm_per_layer: 0,
            preload_engram: false,
            mmap_experts: false,
            ram_margin_gb: 40,
            ram_skip_engram: false,
            use_dspark: true,
            dspark_conf: 0.0,
            coupled_drafts: true,
            coupled_draft_temp: 0.7,
            prompt_lookup: true,
            prefill_chunk: 64,
            fast_prefill: true,
            residency_strategy: None,
            pipe_prefill_buf_mib: DEFAULT_PIPE_PREFILL_BUF_MIB,
            pipe_prefill_chunks: DEFAULT_PIPE_PREFILL_CHUNKS,
            pipe_prefill_min_tokens: DEFAULT_PIPE_PREFILL_MIN_TOKENS,
            cpu_moe_threads: None,
            candidate_mult: 1,
            dsa_recency_eps: 0.0,
            dsa_head_filter: 0,
            cpu_cold_moe: true,
            lru_admit_hits: 2,
            ram_skip_w: 0.0,
            ablate_path: None,
            ablate_scale: 1.0,
            ablate_default: false,
            focus_file: None,
            focus_scale: 0.0,
            default_reasoning_effort: ReasoningEffort::None,
            default_sampling: SamplingParams::default(),
        }
    }
}

impl MayaConfig {
    /// PR #47: Deterministic tenant ID of the first configured `api_key` (used to adopt single-tenant
    /// `VTKV0001` restored slots seamlessly across restarts while keeping multi-tenant keys isolated).
    pub fn primary_tenant_id(&self) -> u64 {
        if !self.tenant_isolation {
            return 0;
        }
        self.api_key
            .as_deref()
            .and_then(|s| s.split(',').map(str::trim).find(|k| !k.is_empty()))
            .map(compute_tenant_id)
            .unwrap_or(0)
    }

    /// PR #47: True when more than one client key is configured (or an explicit `admin_api_key` separates roles).
    pub fn is_multi_key(&self) -> bool {
        let client_count = self
            .api_key
            .as_deref()
            .map(|s| s.split(',').map(str::trim).filter(|k| !k.is_empty()).count())
            .unwrap_or(0);
        client_count > 1
    }

    /// Dynamic YaRN factor: `16.0` for `<= 1M` (matches `config.json`), dynamically scaled for `> 1M`!
    pub fn effective_yarn_factor(&self) -> f64 {
        if let Some(f) = self.yarn_factor {
            f.max(1.0)
        } else if self.max_context > NATIVE_MAX_CONTEXT {
            ((self.max_context as f64) / (YARN_ORIGINAL_CTX as f64)).max(16.0)
        } else {
            16.0
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !matches!(self.gpus.len(), 1 | 2 | 3 | 4) {
            return Err(format!("TP must be 1, 2, 3, or 4 GPUs (got {:?})", self.gpus));
        }
        if self.num_layers == 0 || self.num_layers > 40 {
            return Err(format!("num_layers must be 1..=40 (got {})", self.num_layers));
        }
        if self.parallel == 0 || self.parallel > 32 {
            return Err(format!("parallel must be 1..=32 (got {})", self.parallel));
        }
        if self.kv_shadow_ram_gib > 256 {
            return Err(format!(
                "kv_shadow_ram_gib must be 0..=256 (got {})",
                self.kv_shadow_ram_gib
            ));
        }
        if self.system_prefix_cache_mib > 65_536 {
            return Err(format!(
                "system_prefix_cache_mib must be 0..=65536 (got {})",
                self.system_prefix_cache_mib
            ));
        }
        if !self.coupled_draft_temp.is_finite() || !(0.05..=2.0).contains(&self.coupled_draft_temp) {
            return Err(format!(
                "coupled_draft_temp must be finite in 0.05..=2.0 (got {})",
                self.coupled_draft_temp
            ));
        }
        if self.max_context < 512 {
            return Err(format!("max_context must be >= 512 (got {})", self.max_context));
        }
        if self.prefill_chunk == 0 {
            return Err("prefill_chunk must be >= 1".to_string());
        }
        if self.pipe_prefill_buf_mib > 512 {
            return Err(format!(
                "pipe_prefill_buf_mib must be 0..=512 (got {})",
                self.pipe_prefill_buf_mib
            ));
        }
        if self.pipe_prefill_chunks == 0 || self.pipe_prefill_chunks > 64 {
            return Err(format!(
                "pipe_prefill_chunks must be 1..=64 (got {})",
                self.pipe_prefill_chunks
            ));
        }
        if self.pipe_prefill_min_tokens == 0 {
            return Err("pipe_prefill_min_tokens must be >= 1".to_string());
        }
        if self.cpu_moe_threads == Some(0) {
            return Err("cpu_moe_threads must be >= 1".to_string());
        }
        if !(0.0..=1.0).contains(&self.dspark_conf) {
            return Err(format!("dspark_conf must be in 0.0..=1.0 (got {})", self.dspark_conf));
        }
        if !self.dsa_recency_eps.is_finite() || !(0.0..=1.0).contains(&self.dsa_recency_eps) {
            return Err(format!(
                "dsa_recency_eps must be finite in 0.0..=1.0 (got {})",
                self.dsa_recency_eps
            ));
        }
        if self.dsa_head_filter >= 32 {
            return Err(format!(
                "dsa_head_filter must be 0 (off) or 1..=31 (got {})",
                self.dsa_head_filter
            ));
        }
        if !self.shield_countersteer_scale.is_finite()
            || !(0.0..=4.0).contains(&self.shield_countersteer_scale)
        {
            return Err(format!(
                "shield_countersteer_scale must be finite in 0.0..=4.0 (got {})",
                self.shield_countersteer_scale
            ));
        }
        if let Some(ref ep) = self.shield_tier2_endpoint {
            validate_loopback_http_url(ep)?;
        }
        Ok(())
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("read config {}: {e}", path.as_ref().display()))?;
        Self::from_json_str(&raw)
    }

    pub fn save_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        fs::write(path.as_ref(), self.to_json())
            .map_err(|e| format!("write config {}: {e}", path.as_ref().display()))
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let val = parse_json(raw.as_bytes())?;
        let mut cfg = Self::default();
        cfg.apply_json(&val)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn apply_json(&mut self, val: &JsonVal) -> Result<(), String> {
        // Apply optional JSON `"preset"` FIRST so explicit sibling JSON keys always win!
        if let Some(p) = val.get("preset").and_then(|v| v.as_str()) {
            if !p.trim().is_empty() {
                MayaPreset::parse(p)?.apply(self);
            }
        }
        if let Some(s) = val.get("model_dir").and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                self.model_dir = s.to_string();
            }
        }
        if let Some(s) = val.get("brain_dir").and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                self.brain_dir = s.to_string();
            }
        }
        if let Some(arr) = val.get("gpus").and_then(|v| v.as_arr()) {
            let parsed: Vec<usize> = arr.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect();
            if !parsed.is_empty() {
                self.gpus = parsed;
            }
        }
        if let Some(v) = val.get("num_layers").and_then(|x| x.as_u64()) {
            self.num_layers = v as usize;
        }
        if let Some(s) = val.get("host").and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                self.host = s.to_string();
            }
        }
        if let Some(v) = val.get("port").and_then(|x| x.as_u64()) {
            self.port = v as u16;
        }
        if let Some(k) = val.get("api_key") {
            match k.as_str() {
                Some("***set***") | Some("***") => {
                    // Preserve existing secret when WebUI round-trips redacted GET /api/config JSON!
                }
                Some(s) if !s.is_empty() => self.api_key = Some(s.to_string()),
                _ => self.api_key = None,
            }
        }
        if let Some(k) = val.get("admin_api_key") {
            match k.as_str() {
                Some("***set***") | Some("***") => {}
                Some(s) if !s.is_empty() => self.admin_api_key = Some(s.to_string()),
                _ => self.admin_api_key = None,
            }
        }
        if let Some(b) = val.get("allow_client_ablate").and_then(|x| x.as_bool()) {
            self.allow_client_ablate = b;
        }
        if let Some(b) = val.get("allow_client_focus").and_then(|x| x.as_bool()) {
            self.allow_client_focus = b;
        }
        if let Some(b) = val.get("allow_raw_completions").and_then(|x| x.as_bool()) {
            self.allow_raw_completions = b;
        }
        if let Some(b) = val.get("allow_mid_conversation_system").and_then(|x| x.as_bool()) {
            self.allow_mid_conversation_system = b;
        }
        if let Some(b) = val.get("tenant_isolation").and_then(|x| x.as_bool()) {
            self.tenant_isolation = b;
        }
        if let Some(s) = val.get("prompt_guard").and_then(|v| v.as_str()) {
            self.prompt_guard = PromptGuardMode::parse(s)?;
        }
        if let Some(s) = val.get("tool_egress_guard").and_then(|v| v.as_str()) {
            self.tool_egress_guard = ToolEgressGuardMode::parse(s)?;
        }
        if let Some(s) = val.get("shield_policy").and_then(|v| v.as_str()) {
            self.shield_policy = ShieldPolicyMode::parse(s)?;
        }
        if let Some(b) = val.get("shield_plan_fork").and_then(|x| x.as_bool()) {
            self.shield_plan_fork = b;
        }
        if let Some(v) = val.get("shield_probe_file") {
            self.shield_probe_file = v.as_str().map(|s| s.to_string()).filter(|s| !s.is_empty());
        }
        if let Some(b) = val.get("shield_counterfactual").and_then(|x| x.as_bool()) {
            self.shield_counterfactual = b;
        }
        if let Some(f) = val.get("shield_conformal_alpha").and_then(|x| x.as_f64()) {
            if f.is_finite() {
                self.shield_conformal_alpha = (f as f32).clamp(1e-4, 0.5);
            }
        }
        if let Some(v) = val.get("shield_countersteer_file") {
            self.shield_countersteer_file =
                v.as_str().map(|s| s.to_string()).filter(|s| !s.is_empty());
        }
        if let Some(f) = val.get("shield_countersteer_scale").and_then(|x| x.as_f64()) {
            if f.is_finite() {
                self.shield_countersteer_scale = (f as f32).clamp(0.0, 4.0);
            }
        }
        if let Some(v) = val.get("shield_tier2_endpoint") {
            self.shield_tier2_endpoint =
                v.as_str().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        }
        if let Some(b) = val.get("shield_evidence_extract").and_then(|x| x.as_bool()) {
            self.shield_evidence_extract = b;
        }
        if let Some(v) = val.get("max_completion_tokens_cap").and_then(|x| x.as_u64()) {
            self.max_completion_tokens_cap = (v as usize).clamp(64, 262_144);
        }
        if let Some(arr) = val.get("cors_origins").and_then(|v| v.as_arr()) {
            self.cors_origins = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .filter(|s| !s.is_empty())
                .collect();
            if self.cors_origins.is_empty() {
                self.cors_origins.push("*".to_string());
            }
        }
        if let Some(v) = val.get("parallel").and_then(|x| x.as_u64()) {
            self.parallel = v as usize;
        }
        if let Some(v) = val.get("kv_shadow_ram_gib").and_then(|x| x.as_u64()) {
            self.kv_shadow_ram_gib = v as usize;
        }
        if let Some(v) = val.get("system_prefix_cache_mib").and_then(|x| x.as_u64()) {
            self.system_prefix_cache_mib = v as usize;
        }
        if let Some(v) = val.get("prefix_cache_dir") {
            self.prefix_cache_dir = v
                .as_str()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
        if let Some(v) = val.get("mtp_pruned_vocab") {
            self.mtp_pruned_vocab = v.as_u64().map(|n| n as usize).filter(|&n| n > 0);
        }
        if let Some(v) = val.get("max_context").and_then(|x| x.as_u64()) {
            self.max_context = v as usize;
        }
        if let Some(v) = val.get("yarn_factor") {
            self.yarn_factor = v.as_f64();
        }
        if let Some(s) = val.get("kv_mode").and_then(|v| v.as_str()) {
            self.kv_mode = KvMode::parse(s)?;
        }
        if let Some(s) = val.get("kv_cache_mode").and_then(|v| v.as_str()) {
            self.kv_cache_mode = KvCacheMode::parse(s)?;
        }
        if let Some(s) = val.get("embd_mmap_mode").and_then(|v| v.as_str()) {
            self.embd_mmap_mode = EmbdMmapMode::parse(s)?;
        }
        if let Some(s) = val.get("kv_format").and_then(|v| v.as_str()) {
            self.kv_format = KvFormat::parse(s)?;
        }
        if let Some(es) = val.get("expert_slots") {
            if let Some(s) = es.as_str() {
                self.expert_slots = ExpertSlotsSpec::parse(s)?;
            } else if let Some(n) = es.as_u64() {
                self.expert_slots = if n == 0 { ExpertSlotsSpec::Auto } else { ExpertSlotsSpec::Fixed(n as usize) };
            }
        }
        if let Some(v) = val.get("vram_reserve_mib").and_then(|x| x.as_u64()) {
            self.vram_reserve_mib = v as usize;
        }
        if let Some(v) = val.get("prewarm_per_layer").and_then(|x| x.as_u64()) {
            self.prewarm_per_layer = v as usize;
        }
        if let Some(b) = val.get("preload_engram").and_then(|x| x.as_bool()) {
            self.preload_engram = b;
        }
        if let Some(b) = val.get("mmap_experts").and_then(|x| x.as_bool()) {
            self.mmap_experts = b;
        }
        if let Some(v) = val.get("ram_margin_gb").and_then(|x| x.as_u64()) {
            self.ram_margin_gb = v as usize;
        }
        if let Some(b) = val.get("ram_skip_engram").and_then(|x| x.as_bool()) {
            self.ram_skip_engram = b;
        }
        if let Some(b) = val.get("use_dspark").or_else(|| val.get("dspark")).and_then(|x| x.as_bool()) {
            self.use_dspark = b;
        }
        if let Some(v) = val.get("dspark_conf").and_then(|x| x.as_f64()) {
            self.dspark_conf = v as f32;
        }
        if let Some(b) = val.get("coupled_drafts").and_then(|x| x.as_bool()) {
            self.coupled_drafts = b;
        }
        if let Some(v) = val.get("coupled_draft_temp").and_then(|x| x.as_f64()) {
            self.coupled_draft_temp = v as f32;
        }
        if let Some(b) = val.get("prompt_lookup").and_then(|x| x.as_bool()) {
            self.prompt_lookup = b;
        }
        if let Some(v) = val.get("prefill_chunk").and_then(|x| x.as_u64()) {
            self.prefill_chunk = v as usize;
        }
        if let Some(b) = val.get("fast_prefill").and_then(|x| x.as_bool()) {
            self.fast_prefill = b;
        }
        if let Some(v) = val.get("residency_strategy") {
            match v.as_str() {
                Some(s) => self.residency_strategy = ResidencyStrategy::parse_optional(s)?,
                None => self.residency_strategy = None,
            }
        }
        if let Some(v) = val.get("pipe_prefill_buf_mib").and_then(|x| x.as_u64()) {
            self.pipe_prefill_buf_mib = v as usize;
        }
        if let Some(v) = val.get("pipe_prefill_chunks").and_then(|x| x.as_u64()) {
            self.pipe_prefill_chunks = v as usize;
        }
        if let Some(v) = val.get("pipe_prefill_min_tokens").and_then(|x| x.as_u64()) {
            self.pipe_prefill_min_tokens = v as usize;
        }
        if let Some(v) = val.get("cpu_moe_threads") {
            self.cpu_moe_threads = v.as_u64().map(|n| n as usize);
        }
        if let Some(v) = val.get("candidate_mult").and_then(|x| x.as_u64()) {
            self.candidate_mult = (v as usize).clamp(1, 8);
        }
        if let Some(v) = val
            .get("dsa_recency_eps")
            .or_else(|| val.get("recency_eps"))
            .and_then(|x| x.as_f64())
        {
            self.dsa_recency_eps = (v as f32).clamp(0.0, 1.0);
        }
        if let Some(v) = val
            .get("dsa_head_filter")
            .and_then(|x| x.as_u64())
        {
            self.dsa_head_filter = (v as usize).min(31);
        }
        if let Some(b) = val.get("cpu_cold_moe").and_then(|x| x.as_bool()) {
            self.cpu_cold_moe = b;
        }
        if let Some(v) = val.get("lru_admit_hits").and_then(|x| x.as_u64()) {
            self.lru_admit_hits = (v as u16).clamp(1, 16);
        }
        if let Some(v) = val.get("ram_skip_w").and_then(|x| x.as_f64()) {
            self.ram_skip_w = (v as f32).clamp(0.0, 0.5);
        }
        if let Some(ap) = val.get("ablate_path").or_else(|| val.get("ablate")) {
            self.ablate_path = ap.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string());
        }
        if let Some(v) = val.get("ablate_scale").and_then(|x| x.as_f64()) {
            self.ablate_scale = v as f32;
        }
        if let Some(b) = val.get("ablate_default").and_then(|x| x.as_bool()) {
            self.ablate_default = b;
        }
        if let Some(ff) = val.get("focus_file") {
            self.focus_file = ff.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string());
        }
        if let Some(v) = val.get("focus_scale").and_then(|x| x.as_f64()) {
            self.focus_scale = (v as f32).clamp(0.0, 2.0);
        }
        if let Some(v) = val
            .get("default_reasoning_effort")
            .or_else(|| val.get("reasoning_effort"))
        {
            self.default_reasoning_effort = ReasoningEffort::parse_json_val(v)?;
        }
        if let Some(sp) = val.get("default_sampling").or_else(|| val.get("sampling")) {
            self.default_sampling.apply_json_overlay(sp);
        }
        Ok(())
    }

    pub fn to_json(&self) -> String {
        let gpus_s: Vec<String> = self.gpus.iter().map(|g| g.to_string()).collect();
        let cors_s: Vec<String> = self.cors_origins.iter().map(|c| json_quote(c)).collect();
        let api_key_s = match &self.api_key {
            Some(k) if !k.is_empty() => json_quote("***set***"),
            _ => "null".to_string(),
        };
        let admin_api_key_s = match &self.admin_api_key {
            Some(k) if !k.is_empty() => json_quote("***set***"),
            _ => "null".to_string(),
        };
        let ablate_s = match &self.ablate_path {
            Some(p) => json_quote(p),
            None => "null".to_string(),
        };
        let focus_s = match &self.focus_file {
            Some(p) => json_quote(p),
            None => "null".to_string(),
        };
        let yarn_s = match self.yarn_factor {
            Some(f) => format!("{f:.4}"),
            None => "null".to_string(),
        };
        let es_s = match self.expert_slots {
            ExpertSlotsSpec::Auto => "\"auto\"".to_string(),
            ExpertSlotsSpec::Fixed(n) => n.to_string(),
        };
        format!(
            concat!(
                "{{\n",
                "  \"model_dir\": {},\n",
                "  \"brain_dir\": {},\n",
                "  \"gpus\": [{}],\n",
                "  \"num_layers\": {},\n",
                "  \"host\": {},\n",
                "  \"port\": {},\n",
                "  \"api_key\": {},\n",
                "  \"admin_api_key\": {},\n",
                "  \"allow_client_ablate\": {},\n",
                "  \"allow_client_focus\": {},\n",
                "  \"allow_raw_completions\": {},\n",
                "  \"allow_mid_conversation_system\": {},\n",
                "  \"tenant_isolation\": {},\n",
                "  \"prompt_guard\": {},\n",
                "  \"tool_egress_guard\": {},\n",
                "  \"shield_policy\": {},\n",
                "  \"shield_plan_fork\": {},\n",
                "  \"shield_probe_file\": {},\n",
                "  \"shield_counterfactual\": {},\n",
                "  \"shield_conformal_alpha\": {:.4},\n",
                "  \"shield_countersteer_file\": {},\n",
                "  \"shield_countersteer_scale\": {:.4},\n",
                "  \"shield_tier2_endpoint\": {},\n",
                "  \"shield_evidence_extract\": {},\n",
                "  \"max_completion_tokens_cap\": {},\n",
                "  \"cors_origins\": [{}],\n",
                "  \"parallel\": {},\n",
                "  \"kv_shadow_ram_gib\": {},\n",
                "  \"system_prefix_cache_mib\": {},\n",
                "  \"prefix_cache_dir\": {},\n",
                "  \"mtp_pruned_vocab\": {},\n",
                "  \"max_context\": {},\n",
                "  \"native_max_context\": {},\n",
                "  \"exceeds_native_1m\": {},\n",
                "  \"yarn_factor\": {},\n",
                "  \"effective_yarn_factor\": {:.4},\n",
                "  \"kv_mode\": {},\n",
                "  \"kv_cache_mode\": {},\n",
                "  \"embd_mmap_mode\": {},\n",
                "  \"kv_format\": {},\n",
                "  \"expert_slots\": {},\n",
                "  \"vram_reserve_mib\": {},\n",
                "  \"prewarm_per_layer\": {},\n",
                "  \"preload_engram\": {},\n",
                "  \"mmap_experts\": {},\n",
                "  \"ram_margin_gb\": {},\n",
                "  \"ram_skip_engram\": {},\n",
                "  \"use_dspark\": {},\n",
                "  \"dspark_conf\": {:.4},\n",
                "  \"coupled_drafts\": {},\n",
                "  \"coupled_draft_temp\": {:.4},\n",
                "  \"prompt_lookup\": {},\n",
                "  \"prefill_chunk\": {},\n",
                "  \"fast_prefill\": {},\n",
                "  \"residency_strategy\": {},\n",
                "  \"pipe_prefill_buf_mib\": {},\n",
                "  \"pipe_prefill_chunks\": {},\n",
                "  \"pipe_prefill_min_tokens\": {},\n",
                "  \"cpu_moe_threads\": {},\n",
                "  \"candidate_mult\": {},\n",
                "  \"dsa_recency_eps\": {:.6},\n",
                "  \"dsa_head_filter\": {},\n",
                "  \"cpu_cold_moe\": {},\n",
                "  \"lru_admit_hits\": {},\n",
                "  \"ram_skip_w\": {:.4},\n",
                "  \"ablate_path\": {},\n",
                "  \"ablate_scale\": {:.4},\n",
                "  \"ablate_default\": {},\n",
                "  \"focus_file\": {},\n",
                "  \"focus_scale\": {:.4},\n",
                "  \"default_reasoning_effort\": {},\n",
                "  \"default_sampling\": {}\n",
                "}}"
            ),
            json_quote(&self.model_dir),
            json_quote(&self.brain_dir),
            gpus_s.join(","),
            self.num_layers,
            json_quote(&self.host),
            self.port,
            api_key_s,
            admin_api_key_s,
            self.allow_client_ablate,
            self.allow_client_focus,
            self.allow_raw_completions,
            self.allow_mid_conversation_system,
            self.tenant_isolation,
            json_quote(self.prompt_guard.as_str()),
            json_quote(self.tool_egress_guard.as_str()),
            json_quote(self.shield_policy.as_str()),
            self.shield_plan_fork,
            self.shield_probe_file
                .as_deref()
                .map(json_quote)
                .unwrap_or_else(|| "null".to_string()),
            self.shield_counterfactual,
            self.shield_conformal_alpha,
            self.shield_countersteer_file
                .as_deref()
                .map(json_quote)
                .unwrap_or_else(|| "null".to_string()),
            self.shield_countersteer_scale,
            self.shield_tier2_endpoint
                .as_deref()
                .map(json_quote)
                .unwrap_or_else(|| "null".to_string()),
            self.shield_evidence_extract,
            self.max_completion_tokens_cap,
            cors_s.join(","),
            self.parallel,
            self.kv_shadow_ram_gib,
            self.system_prefix_cache_mib,
            self.prefix_cache_dir
                .as_deref()
                .map(json_quote)
                .unwrap_or_else(|| "null".to_string()),
            self.mtp_pruned_vocab
                .map(|n| n.to_string())
                .unwrap_or_else(|| "null".to_string()),
            self.max_context,
            NATIVE_MAX_CONTEXT,
            self.max_context > NATIVE_MAX_CONTEXT,
            yarn_s,
            self.effective_yarn_factor(),
            json_quote(self.kv_mode.as_str()),
            json_quote(self.kv_cache_mode.as_str()),
            json_quote(self.embd_mmap_mode.as_str()),
            json_quote(self.kv_format.as_str()),
            es_s,
            self.vram_reserve_mib,
            self.prewarm_per_layer,
            self.preload_engram,
            self.mmap_experts,
            self.ram_margin_gb,
            self.ram_skip_engram,
            self.use_dspark,
            self.dspark_conf,
            self.coupled_drafts,
            self.coupled_draft_temp,
            self.prompt_lookup,
            self.prefill_chunk,
            self.fast_prefill,
            self.residency_strategy
                .map(|s| json_quote(s.as_str()))
                .unwrap_or_else(|| "null".to_string()),
            self.pipe_prefill_buf_mib,
            self.pipe_prefill_chunks,
            self.pipe_prefill_min_tokens,
            self.cpu_moe_threads
                .map(|n| n.to_string())
                .unwrap_or_else(|| "null".to_string()),
            self.candidate_mult,
            self.dsa_recency_eps,
            self.dsa_head_filter,
            self.cpu_cold_moe,
            self.lru_admit_hits,
            self.ram_skip_w,
            ablate_s,
            self.ablate_scale,
            self.ablate_default,
            focus_s,
            self.focus_scale,
            json_quote(&self.default_reasoning_effort.to_string_value()),
            self.default_sampling.to_json(),
        )
    }
}

/// Two-Pass Order-Independent CLI parser for `MayaConfig` (`--config`, `--preset`, and all explicit flags).
///
/// - **Pass 1:** Scans the entire `args` slice for `--config <path>` (or `--config=<path>`) and
///   `--preset <name>` (or `--preset=<name>`). Loads JSON config (if any), then applies `--preset` (if any).
/// - **Pass 2:** Applies every explicit `MayaConfig` CLI flag in order so explicit flags ALWAYS win
///   over `--preset` and `--config`, regardless of whether `--preset` appears at the beginning or end!
pub fn parse_maya_cli_two_pass(
    args: &[String],
) -> Result<(MayaConfig, Option<String>, Option<MayaPreset>, Option<bool>, Option<String>), String> {
    // Pass 1: resolve `--config` and `--preset` anywhere in `args`!
    let mut config_path: Option<String> = None;
    let mut preset_opt: Option<MayaPreset> = None;
    let mut j = 1usize;
    while j < args.len() {
        let tok = args[j].as_str();
        if tok == "--config" {
            if j + 1 >= args.len() {
                return Err("Missing value for --config".to_string());
            }
            config_path = Some(args[j + 1].clone());
            j += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--config=") {
            config_path = Some(val.to_string());
            j += 1;
            continue;
        }
        if tok == "--preset" {
            if j + 1 >= args.len() {
                return Err("Missing value for --preset".to_string());
            }
            preset_opt = Some(MayaPreset::parse(&args[j + 1])?);
            j += 2;
            continue;
        }
        if let Some(val) = tok.strip_prefix("--preset=") {
            preset_opt = Some(MayaPreset::parse(val)?);
            j += 1;
            continue;
        }
        j += 1;
    }

    let mut maya = match &config_path {
        Some(p) => MayaConfig::from_file(p)?,
        None => MayaConfig::default(),
    };
    if let Some(preset) = preset_opt {
        preset.apply(&mut maya);
    }

    // Pass 2: apply all explicit Maya CLI flags (ALWAYS overrides `--preset` regardless of order!)
    let mut dspark_explicit: Option<bool> = None;
    let mut model_dir_opt: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        let tok = args[i].as_str();
        let (flag, inline_val) = match tok.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (tok, None),
        };
        let take_val = |args: &[String], idx: &mut usize, inline: Option<&str>, name: &str| -> Result<String, String> {
            if let Some(v) = inline {
                return Ok(v.to_string());
            }
            *idx += 1;
            if *idx >= args.len() {
                return Err(format!("Missing value for {name}"));
            }
            Ok(args[*idx].clone())
        };

        match flag {
            "--config" | "--preset" => {
                if inline_val.is_none() {
                    i += 1;
                }
            }
            "--host" => maya.host = take_val(args, &mut i, inline_val, "--host")?,
            "--port" => {
                let v = take_val(args, &mut i, inline_val, "--port")?;
                maya.port = v.parse().map_err(|_| format!("invalid --port '{v}'"))?;
            }
            "--api-key" => maya.api_key = Some(take_val(args, &mut i, inline_val, "--api-key")?),
            "--cors-origins" => {
                let v = take_val(args, &mut i, inline_val, "--cors-origins")?;
                maya.cors_origins = v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            }
            "--brain-dir" => maya.brain_dir = take_val(args, &mut i, inline_val, "--brain-dir")?,
            "--gpus" => {
                let v = take_val(args, &mut i, inline_val, "--gpus")?;
                maya.gpus = v
                    .split(',')
                    .map(|s| s.parse().map_err(|_| format!("invalid --gpus '{v}'")))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--layers" => {
                let v = take_val(args, &mut i, inline_val, "--layers")?;
                maya.num_layers = v.parse().map_err(|_| format!("invalid --layers '{v}'"))?;
            }
            "--parallel" => {
                let v = take_val(args, &mut i, inline_val, "--parallel")?;
                maya.parallel = v.parse().map_err(|_| format!("invalid --parallel '{v}'"))?;
            }
            "--kv-shadow-ram-gib" => {
                let v = take_val(args, &mut i, inline_val, "--kv-shadow-ram-gib")?;
                maya.kv_shadow_ram_gib = v.parse().map_err(|_| format!("invalid --kv-shadow-ram-gib '{v}'"))?;
            }
            "--system-prefix-cache-mib" => {
                let v = take_val(args, &mut i, inline_val, "--system-prefix-cache-mib")?;
                maya.system_prefix_cache_mib = v.parse().map_err(|_| format!("invalid --system-prefix-cache-mib '{v}'"))?;
            }
            "--prefix-cache-dir" => {
                let v = take_val(args, &mut i, inline_val, "--prefix-cache-dir")?;
                let trimmed = v.trim();
                maya.prefix_cache_dir = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
            "--mtp-pruned-vocab" => {
                let v = take_val(args, &mut i, inline_val, "--mtp-pruned-vocab")?;
                let n: usize = v
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid --mtp-pruned-vocab '{v}'"))?;
                maya.mtp_pruned_vocab = if n == 0 { None } else { Some(n) };
            }
            "--max-seq" | "--max-context" => {
                let v = take_val(args, &mut i, inline_val, flag)?;
                maya.max_context = v.parse().map_err(|_| format!("invalid {flag} '{v}'"))?;
            }
            "--yarn-factor" => {
                let v = take_val(args, &mut i, inline_val, "--yarn-factor")?;
                maya.yarn_factor = Some(v.parse().map_err(|_| format!("invalid --yarn-factor '{v}'"))?);
            }
            "--kv-resident" => maya.kv_mode = KvMode::Resident,
            "--kv-streaming" => maya.kv_mode = KvMode::Streaming,
            "--kv-mode" => {
                let v = take_val(args, &mut i, inline_val, "--kv-mode")?;
                maya.kv_cache_mode = KvCacheMode::parse(&v)?;
            }
            "--embd-mmap" => {
                let v = take_val(args, &mut i, inline_val, "--embd-mmap")?;
                maya.embd_mmap_mode = EmbdMmapMode::parse(&v)?;
            }
            "--kv-format" => {
                let v = take_val(args, &mut i, inline_val, "--kv-format")?;
                maya.kv_format = KvFormat::parse(&v)?;
            }
            "--expert-slots" => {
                let v = take_val(args, &mut i, inline_val, "--expert-slots")?;
                maya.expert_slots = ExpertSlotsSpec::parse(&v)?;
            }
            "--vram-reserve-mib" => {
                let v = take_val(args, &mut i, inline_val, "--vram-reserve-mib")?;
                maya.vram_reserve_mib = v.parse().map_err(|_| format!("invalid --vram-reserve-mib '{v}'"))?;
            }
            "--prewarm" => {
                let v = take_val(args, &mut i, inline_val, "--prewarm")?;
                maya.prewarm_per_layer = v.parse().map_err(|_| format!("invalid --prewarm '{v}'"))?;
            }
            "--preload-engram" => maya.preload_engram = true,
            "--mmap-experts" => maya.mmap_experts = true,
            "--no-mmap-experts" => maya.mmap_experts = false,
            "--ram-margin-gb" => {
                let v = take_val(args, &mut i, inline_val, "--ram-margin-gb")?;
                maya.ram_margin_gb = v.parse().map_err(|_| format!("invalid --ram-margin-gb '{v}'"))?;
            }
            "--ram-skip" => maya.ram_skip_engram = true,
            "--dspark" => {
                maya.use_dspark = true;
                dspark_explicit = Some(true);
            }
            "--no-dspark" => {
                maya.use_dspark = false;
                dspark_explicit = Some(false);
            }
            "--dspark-conf" => {
                let v = take_val(args, &mut i, inline_val, "--dspark-conf")?;
                maya.dspark_conf = v.parse().map_err(|_| format!("invalid --dspark-conf '{v}'"))?;
            }
            "--coupled-drafts" => maya.coupled_drafts = true,
            "--no-coupled-drafts" => maya.coupled_drafts = false,
            "--coupled-draft-temp" => {
                let v = take_val(args, &mut i, inline_val, "--coupled-draft-temp")?;
                maya.coupled_draft_temp = v.parse().map_err(|_| format!("invalid --coupled-draft-temp '{v}'"))?;
            }
            "--prompt-lookup" => maya.prompt_lookup = true,
            "--no-prompt-lookup" => maya.prompt_lookup = false,
            "--prefill-chunk" => {
                let v = take_val(args, &mut i, inline_val, "--prefill-chunk")?;
                maya.prefill_chunk = v.parse().map_err(|_| format!("invalid --prefill-chunk '{v}'"))?;
            }
            "--fast-prefill" => maya.fast_prefill = true,
            "--no-fast-prefill" => maya.fast_prefill = false,
            "--residency-strategy" => {
                let v = take_val(args, &mut i, inline_val, "--residency-strategy")?;
                maya.residency_strategy = ResidencyStrategy::parse_optional(&v)?;
            }
            "--pipe-prefill-buf-mib" => {
                let v = take_val(args, &mut i, inline_val, "--pipe-prefill-buf-mib")?;
                maya.pipe_prefill_buf_mib = v
                    .parse()
                    .map_err(|_| format!("invalid --pipe-prefill-buf-mib '{v}'"))?;
            }
            "--pipe-prefill-chunks" => {
                let v = take_val(args, &mut i, inline_val, "--pipe-prefill-chunks")?;
                maya.pipe_prefill_chunks = v
                    .parse()
                    .map_err(|_| format!("invalid --pipe-prefill-chunks '{v}'"))?;
            }
            "--pipe-prefill-min-tokens" => {
                let v = take_val(args, &mut i, inline_val, "--pipe-prefill-min-tokens")?;
                maya.pipe_prefill_min_tokens = v
                    .parse()
                    .map_err(|_| format!("invalid --pipe-prefill-min-tokens '{v}'"))?;
            }
            "--cpu-moe-threads" => {
                let v = take_val(args, &mut i, inline_val, "--cpu-moe-threads")?;
                maya.cpu_moe_threads = if v.trim().eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(
                        v.parse()
                            .map_err(|_| format!("invalid --cpu-moe-threads '{v}'"))?,
                    )
                };
            }
            "--candidate-mult" => {
                let v = take_val(args, &mut i, inline_val, "--candidate-mult")?;
                maya.candidate_mult = v.parse::<usize>().map_err(|_| format!("invalid --candidate-mult '{v}'"))?.clamp(1, 8);
            }
            "--dsa-recency-eps" | "--recency-eps" => {
                let v = take_val(args, &mut i, inline_val, flag)?;
                maya.dsa_recency_eps = v.parse::<f32>().map_err(|_| format!("invalid {flag} '{v}'"))?;
            }
            "--dsa-head-filter" => {
                let v = take_val(args, &mut i, inline_val, "--dsa-head-filter")?;
                maya.dsa_head_filter = v.parse::<usize>().map_err(|_| format!("invalid --dsa-head-filter '{v}'"))?;
            }
            "--cpu-cold-moe" => maya.cpu_cold_moe = true,
            "--no-cpu-cold-moe" => maya.cpu_cold_moe = false,
            "--lru-admit-hits" => {
                let v = take_val(args, &mut i, inline_val, "--lru-admit-hits")?;
                maya.lru_admit_hits = v.parse::<u16>().map_err(|_| format!("invalid --lru-admit-hits '{v}'"))?.clamp(1, 16);
            }
            "--ram-skip-w" => {
                let v = take_val(args, &mut i, inline_val, "--ram-skip-w")?;
                maya.ram_skip_w = v.parse::<f32>().map_err(|_| format!("invalid --ram-skip-w '{v}'"))?.clamp(0.0, 0.5);
            }
            "--ablate" => maya.ablate_path = Some(take_val(args, &mut i, inline_val, "--ablate")?),
            "--ablate-scale" => {
                let v = take_val(args, &mut i, inline_val, "--ablate-scale")?;
                maya.ablate_scale = v.parse().map_err(|_| format!("invalid --ablate-scale '{v}'"))?;
            }
            "--ablate-default" => maya.ablate_default = true,
            "--focus-file" => {
                let raw = take_val(args, &mut i, inline_val, "--focus-file")?;
                let (p, sc) = parse_focus_file_spec(&raw);
                maya.focus_file = if p.is_empty() { None } else { Some(p) };
                if let Some(s) = sc {
                    maya.focus_scale = s;
                }
            }
            "--focus-scale" => {
                let v = take_val(args, &mut i, inline_val, "--focus-scale")?;
                maya.focus_scale = v.parse::<f32>().map_err(|_| format!("invalid --focus-scale '{v}'"))?.clamp(0.0, 2.0);
            }
            "--shield-policy" => {
                let v = take_val(args, &mut i, inline_val, "--shield-policy")?;
                maya.shield_policy = ShieldPolicyMode::parse(&v)?;
            }
            "--shield-plan-fork" => maya.shield_plan_fork = true,
            "--shield-probe-file" => {
                let v = take_val(args, &mut i, inline_val, "--shield-probe-file")?;
                maya.shield_probe_file = if v.trim().is_empty() { None } else { Some(v) };
            }
            "--shield-counterfactual" => maya.shield_counterfactual = true,
            "--shield-countersteer-file" => {
                let raw = take_val(args, &mut i, inline_val, "--shield-countersteer-file")?;
                let (p, sc) = parse_focus_file_spec(&raw);
                maya.shield_countersteer_file = if p.is_empty() { None } else { Some(p) };
                if let Some(s) = sc {
                    maya.shield_countersteer_scale = s.clamp(0.0, 4.0);
                }
            }
            "--shield-countersteer-scale" => {
                let v = take_val(args, &mut i, inline_val, "--shield-countersteer-scale")?;
                maya.shield_countersteer_scale = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --shield-countersteer-scale '{v}'"))?
                    .clamp(0.0, 4.0);
            }
            "--shield-tier2-endpoint" => {
                let v = take_val(args, &mut i, inline_val, "--shield-tier2-endpoint")?;
                maya.shield_tier2_endpoint = if v.trim().is_empty() { None } else { Some(v) };
            }
            "--shield-evidence-extract" => maya.shield_evidence_extract = true,
            "--reasoning-effort" => {
                let v = take_val(args, &mut i, inline_val, "--reasoning-effort")?;
                maya.default_reasoning_effort = ReasoningEffort::parse(&v)?;
            }
            "--max-new" | "--max-tokens" => {
                let v = take_val(args, &mut i, inline_val, flag)?;
                maya.default_sampling.max_tokens = v.parse().map_err(|_| format!("invalid {flag} '{v}'"))?;
            }
            "--temp" | "--temperature" => {
                let v = take_val(args, &mut i, inline_val, flag)?;
                maya.default_sampling.temperature = v.parse().map_err(|_| format!("invalid {flag} '{v}'"))?;
            }
            "--top-p" => {
                let v = take_val(args, &mut i, inline_val, "--top-p")?;
                maya.default_sampling.top_p = v.parse().map_err(|_| format!("invalid --top-p '{v}'"))?;
            }
            "--top-k" => {
                let v = take_val(args, &mut i, inline_val, "--top-k")?;
                maya.default_sampling.top_k = v.parse().map_err(|_| format!("invalid --top-k '{v}'"))?;
            }
            "--min-p" => {
                let v = take_val(args, &mut i, inline_val, "--min-p")?;
                maya.default_sampling.min_p = v.parse().map_err(|_| format!("invalid --min-p '{v}'"))?;
            }
            "--repeat-penalty" | "--repetition-penalty" => {
                let v = take_val(args, &mut i, inline_val, flag)?;
                maya.default_sampling.repetition_penalty = v.parse().map_err(|_| format!("invalid {flag} '{v}'"))?;
            }
            "--presence-penalty" => {
                let v = take_val(args, &mut i, inline_val, "--presence-penalty")?;
                maya.default_sampling.presence_penalty = v.parse().map_err(|_| format!("invalid --presence-penalty '{v}'"))?;
            }
            "--frequency-penalty" => {
                let v = take_val(args, &mut i, inline_val, "--frequency-penalty")?;
                maya.default_sampling.frequency_penalty = v.parse().map_err(|_| format!("invalid --frequency-penalty '{v}'"))?;
            }
            "--seed" => {
                let v = take_val(args, &mut i, inline_val, "--seed")?;
                maya.default_sampling.seed = Some(v.parse().map_err(|_| format!("invalid --seed '{v}'"))?);
            }
            "--stop" => {
                maya.default_sampling.stop.push(take_val(args, &mut i, inline_val, "--stop")?);
            }
            "--model-dir" | "--model" => {
                let d = take_val(args, &mut i, inline_val, flag)?;
                maya.model_dir = d.clone();
                model_dir_opt = Some(d);
            }
            // Skip non-Maya flags that take 1/2/3 args so Pass 2 never misinterprets their values
            "--gpu" | "--gemm" | "--suite-v2" | "--export-cubin" | "--export-ds4-cubin"
            | "--save-config" | "--bench-repeat" | "--bench-out" | "--prompt" | "--tile"
            | "--swiz" | "--sass-one" | "--hmma-stall" | "--func" | "--M" | "--N" | "--K"
            | "--iters" | "--qwen35" | "--sm120-qwen35" | "--bench-tg" | "--bench-pp" => {
                if inline_val.is_none() {
                    i += 1;
                }
            }
            "--dump-ternary" | "--v3-one" | "--dump-sass" => {
                if inline_val.is_none() {
                    i += 2;
                }
            }
            "--dump-v3" => {
                if inline_val.is_none() {
                    i += 3;
                }
            }
            _ => {}
        }
        i += 1;
    }

    maya.validate()?;
    Ok((maya, config_path, preset_opt, dspark_explicit, model_dir_opt))
}

// ============================================================================
// Live Host RAM Probe & Exact VRAM/RAM Budget Calculator
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct HostRamInfo {
    pub total_gib: f64,
    pub available_gib: f64,
    pub free_gib: f64,
    pub cached_gib: f64,
}

pub fn read_host_ram_info() -> HostRamInfo {
    let Ok(txt) = fs::read_to_string("/proc/meminfo") else {
        return HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 160.0, cached_gib: 440.0 };
    };
    let mut tot = 0u64;
    let mut avail = 0u64;
    let mut free = 0u64;
    let mut cached = 0u64;
    for line in txt.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else { continue };
        let Some(v) = parts.next().and_then(|s| s.parse::<u64>().ok()) else { continue };
        match k {
            "MemTotal:" => tot = v,
            "MemAvailable:" => avail = v,
            "MemFree:" => free = v,
            "Cached:" => cached = v,
            _ => {}
        }
    }
    let kib_to_gib = 1.0 / (1024.0 * 1024.0);
    HostRamInfo {
        total_gib: tot as f64 * kib_to_gib,
        available_gib: avail as f64 * kib_to_gib,
        free_gib: free as f64 * kib_to_gib,
        cached_gib: cached as f64 * kib_to_gib,
    }
}

#[derive(Debug, Clone)]
pub struct ResourceBudget {
    pub tp: usize,
    pub gpu_vram_mib_each: usize,
    pub static_arena_mib_per_gpu: usize,
    pub kv_vram_mib_per_gpu: usize,
    pub kv_ram_mib_total: usize,
    pub kv_shadow_ram_gib: usize,
    pub vram_reserve_mib: usize,
    pub resolved_expert_slots_per_gpu: usize,
    pub total_expert_slots_all_gpus: usize,
    pub expert_pool_vram_mib_per_gpu: usize,
    pub total_vram_used_mib_per_gpu: usize,
    pub vram_ok: bool,
    pub host_ram_total_gib: f64,
    pub host_ram_available_gib: f64,
    pub host_ram_needed_gib: f64,
    pub ram_ok: bool,
    pub exceeds_native_1m: bool,
    pub effective_yarn_factor: f64,
    pub warnings: Vec<String>,
}

/// PR #33 Pillar 2B: Enable compact `Q2` (`2.5 bpw`, `10.55 MiB`/expert vs `17.93 MiB`, `-41%` VRAM & HBM)
/// storage for VRAM-resident `DSpark` (`mtp.0..2`) experts on native MXFP4 (`0%` target quality loss!).
/// Default ON for native MXFP4 (`VOLTA_DSPARK_Q2=0` opt-out reverts to 4-bit MXFP4 DSpark experts).
pub fn resolve_dspark_q2_enabled(is_iq2: bool) -> bool {
    !is_iq2 && std::env::var("VOLTA_DSPARK_Q2").map(|v| v != "0").unwrap_or(true)
}

/// PR #33 Pillar 2B: Resolve asymmetric per-stage VRAM-resident `DSpark` (`mtp.0..2`) expert schedule
/// `[L40, L41, L42]` (`tp..=128`, multiples of `tp`).
///
/// Inspired by `Xolotl` (`tools/draft_train/README.md` measured on `DeepSeek-V4.1-Flash-1214`):
/// asymmetric **`[96, 64, 32]`** (`192/384` VRAM-resident weighted toward Stage-0 gatekeeper `L40`,
/// with the remaining `192/384` pinned in host RAM for exact AVX-512 fallback!) keeps **identical
/// agent acceptance (`3.60` vs `3.61` full 384)** while reclaiming **`~785 MiB/GPU`** when paired with
/// compact `Q2` (`2.5 bpw`) DSpark storage (`0%` target quality loss!).
///
/// Supports `VOLTA_DSPARK_VRAM_EXPERTS=96,64,32` (per-stage) OR single integer `=96` / `=128` (uniform).
pub fn resolve_dspark_vram_experts_schedule(tp: usize, is_iq2: bool) -> [usize; 3] {
    let tp_safe = tp.max(1);
    let default_sched = if is_iq2 { [128, 128, 128] } else { [96, 64, 32] };
    let clamp_align = |raw: usize| -> usize {
        let c = raw.clamp(tp_safe, 128);
        ((c / tp_safe) * tp_safe).max(tp_safe)
    };
    let parsed = std::env::var("VOLTA_DSPARK_VRAM_EXPERTS").ok().and_then(|s| {
        let parts: Vec<usize> = s
            .split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect();
        match parts.as_slice() {
            [a] => Some([clamp_align(*a), clamp_align(*a), clamp_align(*a)]),
            [a, b, c] => Some([clamp_align(*a), clamp_align(*b), clamp_align(*c)]),
            _ => None,
        }
    });
    parsed.unwrap_or([
        clamp_align(default_sched[0]),
        clamp_align(default_sched[1]),
        clamp_align(default_sched[2]),
    ])
}

/// Mean per-layer VRAM-resident `DSpark` expert count (`sum(schedule) / 3`) for backward compatibility.
pub fn resolve_dspark_vram_experts_per_layer(tp: usize, is_iq2: bool) -> usize {
    let s = resolve_dspark_vram_experts_schedule(tp, is_iq2);
    (s[0] + s[1] + s[2]) / 3
}

/// PR #33 Pillar 2A+2B: Exact byte-accurate `VramArena` sizing shared 1:1 between
/// `compute_resource_budget()` and `RankCtx::init()` (eliminates `~350+ MiB` of legacy phantom padding
/// while guaranteeing `>= 96 MiB` safe alignment & headroom margin so `VramArena` never overflows!).
#[allow(clippy::too_many_arguments)]
pub fn static_arena_exact_bytes(
    tp: usize,
    num_layers: usize,
    max_context: usize,
    is_iq2: bool,
    exact_moe: bool,
    use_dspark: bool,
    dspark_sched: [usize; 3],
    dspark_q2: bool,
) -> usize {
    let tp_safe = tp.max(1);
    let mib = 1024usize * 1024;

    let g_max = if 8 % tp_safe == 0 { 8 / tp_safe } else { split_blocks_max(8, 1, tp_safe) };
    let ih_max = if 32 % tp_safe == 0 { 32 / tp_safe } else { split_blocks_max(32, 1, tp_safe) };
    let sh_max = if 2304 % tp_safe == 0 { 2304 / tp_safe } else { split_blocks_max(2304, 64, tp_safe) };
    let v_max = if 129_280 % tp_safe == 0 {
        129_280 / tp_safe
    } else {
        split_blocks_max(129_280, 64, tp_safe)
    };
    let eng_max = if 25_600 % tp_safe == 0 {
        25_600 / tp_safe
    } else {
        split_blocks_max(25_600, 64, tp_safe)
    };

    // 1. Backbone dense layers (all 6 trunk matrices `wq_b/wo_a/wo_b/sh_w1/sh_w3/sh_w2` + `wq_a/wkv/engram/indexer`
    //    are native blockwise `FP8 E4M3FN + ue8m0 32x32`; `gate_w`, `compressor`, `hc_*_fn` are BF16/F32).
    //    Verified against live `z8` PR #32 telemetry (`40L + ScratchGpu(rope=262K) = 2,550 MiB` actual!).
    let rep_layer_b = 15_500_000usize; // wq_a + wkv + gate_w + hc_attn/ffn_fn + norms (~14.78 MiB)
    let sh_layer_b = if 8 % tp_safe == 0 && 2304 % tp_safe == 0 {
        156_000_000usize / tp_safe // wq_b + wo_a + wo_b + sh13 + sh2 + scales (~37.19 MiB @ TP=4)
    } else {
        (112_000_000usize * g_max) / 8 + (44_000_000usize * sh_max) / 2304
    };
    let special_b = if num_layers >= 20 { 38 * mib } else { 10 * mib } // compressor (35 MiB)
        + if 32 % tp_safe == 0 { (56 * mib) / tp_safe } else { (56 * mib * ih_max) / 32 } // indexer (~14 MiB @ TP=4)
        + if num_layers >= 15 {
            if 25_600 % tp_safe == 0 { (320 * mib) / tp_safe } else { (320 * mib * eng_max) / 25_600 }
        } else {
            0
        }; // engram (~80 MiB @ TP=4)
    let backbone_b = num_layers * (rep_layer_b + sh_layer_b) + special_b;

    // 2. Final norm + exact BF16 LM head (`129,280 / tp * 5120 * 2 B` = `315.6 MiB` @ TP=4).
    let head_b = (v_max * 5120 * 2) + 64 * 1024;

    // 3. `ScratchGpu` exact footprint (`RoPE` capped at `ROPE_COS_SIN_GPU_CAP = 65,536` = `32 MiB`,
    //    fixed buffers `~96 MiB`, TP-scaled buffers `~252 MiB / tp`, exact MoE scratch `32 MiB`).
    let rope_cap = max_context.min(ROPE_COS_SIN_GPU_CAP).max(512);
    let rope_b = rope_cap * 64 * 4 * 2;
    let scratch_b = rope_b
        + 96 * mib
        + if 8 % tp_safe == 0 { (252 * mib) / tp_safe } else { (252 * mib * g_max) / 8 }
        + if exact_moe { 32 * mib } else { 0 };

    // 4. `DSpark` (`mtp.0..2`) dense weights (`main_proj + markov_head + 3x mtp dense` = `~232 MiB` @ TP=4)
    //    + asymmetric `[L40, L41, L42]` hot VRAM experts (`Q2` 10.55 MiB, `IQ2` ~3.7 MiB, or `MXFP4` 17.93 MiB).
    let dspark_b = if use_dspark && num_layers == 40 {
        let dense_b = 114 * mib
            + if 8 % tp_safe == 0 { (496 * mib) / tp_safe } else { (496 * mib * g_max) / 8 }; // ~238 MiB @ TP=4 (actual ~232 MiB)
        let local_experts: usize = if is_iq2 && 128 % tp_safe != 0 {
            3 * split_blocks_max(128, 1, tp_safe)
        } else {
            dspark_sched.iter().map(|&n| n / tp_safe).sum()
        };
        let exp_bytes_each = if is_iq2 {
            dyalith_spec::expert_layout::EXP_IQ2_TOTAL_BYTES
        } else if dspark_q2 {
            dyalith_spec::expert_layout::EXP_Q2_TOTAL_BYTES
        } else {
            EXPERT_SLOT_BYTES
        };
        dense_b + local_experts * exp_bytes_each
    } else {
        0
    };

    // 5. Guaranteed alignment & safety cushion (`96 MiB`), rounded up to `2 MiB` hugepage boundary!
    let raw = backbone_b + head_b + scratch_b + dspark_b + 96 * mib;
    let align_2m = 2 * mib;
    ((raw + align_2m - 1) / align_2m) * align_2m
}

/// Exact per-GPU VRAM and host RAM budget calculator powering BOTH `--expert-slots auto`
/// and the live interactive WebUI calculator!
pub fn compute_resource_budget(
    cfg: &MayaConfig,
    gpu_vram_mib_each: usize,
    ram: HostRamInfo,
) -> ResourceBudget {
    let tp = cfg.gpus.len().max(1);
    let num_layers = cfg.num_layers.min(40);
    let is_iq2 = is_maya_iq2_dir(&cfg.model_dir);
    let exact_moe_2bit = !is_iq2 && std::env::var("VOLTA_EXACT_MOE").map(|v| v != "0").unwrap_or(true);
    let mxfp4_tp = exact_moe_2bit
        && tp > 1
        && (2304 % tp == 0)
        && std::env::var("VOLTA_MXFP4_TP").map(|v| v != "0").unwrap_or(true);
    let (slot_bytes, packed_stride, max_possible_experts) = if is_iq2 {
        (
            dyalith_spec::expert_layout::EXP_IQ2_TOTAL_BYTES,
            dyalith_spec::expert_layout::EXP_IQ2_STRIDE,
            (num_layers * 384) / tp,
        )
    } else if exact_moe_2bit {
        let inter_loc = if mxfp4_tp { 2304 / tp } else { 2304 };
        let lay = dyalith_spec::expert_layout::Expert2BitLayout::new(5120, inter_loc, 0);
        let max_exp = if mxfp4_tp { num_layers * 384 } else { (num_layers * 384) / tp };
        (lay.vram_slot_bytes(), lay.slot_stride, max_exp)
    } else {
        (
            EXPERT_SLOT_BYTES,
            dyalith_spec::expert_layout::EXP_PACKED_STRIDE,
            (num_layers * 384) / tp,
        )
    };
    let dspark_sched = resolve_dspark_vram_experts_schedule(tp, is_iq2);
    let dspark_q2 = resolve_dspark_q2_enabled(is_iq2);
    let arena_bytes = static_arena_exact_bytes(
        tp,
        num_layers,
        cfg.max_context,
        is_iq2,
        exact_moe_2bit,
        cfg.use_dspark,
        dspark_sched,
        dspark_q2,
    );
    // PR #32 Pillar 2 & 3: When `exact_moe_2bit` is active, prefill dynamically borrows tail slots of
    // `VramExpertPool2Bit` (`0 MiB` static prefill slab -> `+1,830 MiB = +423` MORE exact decode slots/GPU!).
    let prefill_buf_mib = if cfg.fast_prefill && gpu_vram_mib_each >= 24_576 && !exact_moe_2bit {
        1830
    } else {
        0
    };
    let static_arena_mib_per_gpu =
        (arena_bytes + (1024 * 1024 - 1)) / (1024 * 1024) + prefill_buf_mib + 32; // +32 MiB kernel bank code

    // KV Cache VRAM + RAM footprint (43 sliding window rings + 4 shared compressed banks [r=2,2,2,1] + index_k).
    // When `kv_format == KvFormat::TurboQuant`, ZERO growing raw FP16 KV table is allocated in VRAM:
    //   - VRAM holds O(1) `~22 MiB/GPU` gather scratch + sharded 4-bit MXFP4 `index_k` (`68 B/slot / tp`:
    //     `178 MiB/GPU` at full `4,194,304` (4M) context for 100%-recall `HMMA.884` GPU scanning!).
    //   - Compressed `compress_kv` (`260 B/slot` `TurboQuantSlot<512>`) lives in compact shared host RAM
    //     (`2.54 GiB` total for full 4M context, zero duplication across TP ranks!).
    let win_bytes_per_slot = TOTAL_LAYERS * WINDOW_RING_CAP * HEAD_DIM * 2; // 43 MiB (primary slot 0, m<=512!)
    // PR #34 Pillar 1: Extra live window rings (`256` slots = `10.75 MiB/slot`) for concurrent continuous batching (`B <= 4`):
    // `parallel = 4` adds ONLY `32.25 MiB` total (~7 expert slots), keeping `z8` `sre-1m >= 6,330` exact slots/GPU!
    let extra_live_slots = cfg.parallel.clamp(1, CONT_BATCH_MAX_SLOTS).saturating_sub(1);
    let extra_live_win_bytes =
        extra_live_slots * (TOTAL_LAYERS * WINDOW_RING_CAP_EXTRA * HEAD_DIM * 2 + 4 * 8 * 4096);
    let win_bytes_total_vram = win_bytes_per_slot + extra_live_win_bytes;
    let (kv_vram_bytes_total, kv_ram_bytes_total) = if cfg.kv_format == KvFormat::Fp4 {
        // Official `DeepSeek-V4.1-Flash` `288 B/slot` (`E2M1 + E4M3/16`) VRAM KV + sharded `68 B/slot` MXFP4 `index_k`!
        // 100% resident in VRAM (`~256 MiB` at `256K`, `~829 MiB` at `1M`, `~3.12 GiB` at `4M`; position-sharded at `>4M`)!
        let pos_shard_div = if cfg.max_context > 4_194_304 { tp } else { 1 };
        let mut fp4_kv_vram = 0usize;
        let mut sharded_ik_vram = 0usize;
        let mut snap_ram = 0usize;
        for &ratio in &KV_SOURCE_RATIOS {
            let full_slots = ((cfg.max_context + ratio - 1) / ratio + 63) & !63;
            let kv_slots_local = (full_slots + pos_shard_div - 1) / pos_shard_div;
            let ik_slots_local = (full_slots + tp - 1) / tp;
            fp4_kv_vram += kv_slots_local * cfg.kv_format.bytes_per_kv_vec() + 8_192;
            sharded_ik_vram += ik_slots_local * cfg.kv_format.bytes_per_index_k_vec() + 4_096;
            snap_ram += full_slots * cfg.kv_format.bytes_per_kv_vec();
        }
        // Tiny `1024`-slot FP16 staging scratch (~3 MiB) + `20 MiB` indexer scores/q_all scratch!
        let scratch_vram = 24 * 1024 * 1024;
        let ram_bytes = if cfg.parallel > 1 {
            (win_bytes_per_slot + snap_ram) * cfg.parallel
        } else {
            0
        };
        (win_bytes_total_vram + fp4_kv_vram + sharded_ik_vram + scratch_vram, ram_bytes)
    } else if cfg.kv_format == KvFormat::TurboQuant {
        let gather_slots_per_bank = resolve_tq_direct_slots(cfg.max_context, is_iq2);
        let mut sharded_ik_vram = 0usize;
        let mut archive_kv_ram = 0usize;
        let mut exact_fp16_banks_vram = 0usize;
        for &ratio in &KV_SOURCE_RATIOS {
            let full_slots = ((cfg.max_context + ratio - 1) / ratio + 7) & !7;
            let loc_slots = (full_slots + tp - 1) / tp;
            sharded_ik_vram += loc_slots * 68; // 64 B MXFP4 + 4 B ue8m0 scale!
            archive_kv_ram += full_slots * cfg.kv_format.bytes_per_kv_vec();
            let bank_slots = ((gather_slots_per_bank + ratio - 1) / ratio + 7) & !7;
            exact_fp16_banks_vram += bank_slots * HEAD_DIM * 2 + bank_slots * INDEX_HEAD_DIM * 2 + 16_384;
        }
        let o1_gather_vram = win_bytes_total_vram + exact_fp16_banks_vram;
        let ram_bytes = (win_bytes_per_slot + archive_kv_ram) * cfg.parallel.max(1);
        (o1_gather_vram + sharded_ik_vram, ram_bytes)
    } else {
        let hot_seq_vram = match cfg.kv_mode {
            KvMode::Resident => cfg.max_context.min(262_144),
            KvMode::Streaming => cfg.max_context.min(32_768),
        };
        let mut cmp_vram_bank_bytes = 0usize;
        let mut cmp_ram_per_slot_bytes = 0usize;
        for &ratio in &KV_SOURCE_RATIOS {
            let hot_slots = ((hot_seq_vram + ratio - 1) / ratio + 7) & !7;
            let full_slots = ((cfg.max_context + ratio - 1) / ratio + 7) & !7;
            cmp_vram_bank_bytes += hot_slots * HEAD_DIM * 2 + hot_slots * INDEX_HEAD_DIM * 2 + 16_384;
            if cfg.kv_mode == KvMode::Streaming || cfg.parallel > 1 || cfg.max_context > 262_144 {
                cmp_ram_per_slot_bytes += full_slots * cfg.kv_format.bytes_per_kv_vec()
                    + full_slots * cfg.kv_format.bytes_per_index_k_vec();
            }
        }
        let ram_slots = if cfg.kv_mode == KvMode::Streaming || cfg.max_context > 262_144 || cfg.parallel > 1 {
            cfg.parallel
        } else {
            0
        };
        (win_bytes_total_vram + cmp_vram_bank_bytes, (win_bytes_per_slot + cmp_ram_per_slot_bytes) * ram_slots)
    };
    let kv_vram_mib_per_gpu = (kv_vram_bytes_total + (1024 * 1024 - 1)) / (1024 * 1024);
    let kv_ram_mib_total = (kv_ram_bytes_total + (1024 * 1024 - 1)) / (1024 * 1024);

    let overhead_mib = static_arena_mib_per_gpu + kv_vram_mib_per_gpu + cfg.vram_reserve_mib;
    let stream_slots_reserve = dyalith_spec::expert_layout::STREAM_POOL_SLOTS;
    let resolved_expert_slots_per_gpu = match cfg.expert_slots {
        ExpertSlotsSpec::Fixed(n) => n.clamp(6, max_possible_experts.max(6)),
        ExpertSlotsSpec::Auto => {
            if gpu_vram_mib_each > overhead_mib + 64 {
                let avail_bytes = (gpu_vram_mib_each - overhead_mib) * 1024 * 1024;
                let slots = (avail_bytes / slot_bytes).saturating_sub(stream_slots_reserve);
                slots.clamp(64, max_possible_experts.max(64))
            } else {
                64
            }
        }
    };
    let expert_pool_vram_mib_per_gpu =
        ((resolved_expert_slots_per_gpu + stream_slots_reserve) * slot_bytes + (1024 * 1024 - 1)) / (1024 * 1024);
    let total_vram_used_mib_per_gpu =
        static_arena_mib_per_gpu + kv_vram_mib_per_gpu + expert_pool_vram_mib_per_gpu;
    let vram_ok = total_vram_used_mib_per_gpu + cfg.vram_reserve_mib <= gpu_vram_mib_each;

    let engram_gib = if cfg.ram_skip_engram {
        0.0
    } else if is_iq2 {
        MAYA_IQ2_ENGRAM_RAM_GIB
    } else {
        ENGRAM_RAM_GIB
    };
    let kv_ram_gib = (kv_ram_mib_total as f64) / 1024.0;
    let numa_experts_gib = if cfg.mmap_experts {
        0.0
    } else {
        let total_numa_slots = if mxfp4_tp { num_layers * 384 * tp } else { num_layers * 384 };
        (total_numa_slots as f64 * (packed_stride as f64)) / 1073741824.0
    };
    let host_ram_needed_gib =
        engram_gib
            + kv_ram_gib
            + (cfg.kv_shadow_ram_gib as f64)
            + (cfg.system_prefix_cache_mib as f64) / 1024.0
            + numa_experts_gib
            + 12.0; // +12 GiB process/staging/index overhead
    let ram_ok = ram.total_gib >= host_ram_needed_gib + (cfg.ram_margin_gb as f64);

    let exceeds_native_1m = cfg.max_context > NATIVE_MAX_CONTEXT;
    let effective_yarn_factor = cfg.effective_yarn_factor();

    let mut warnings = Vec::new();
    if exceeds_native_1m {
        warnings.push(format!(
            "max_context={} exceeds native DeepSeek-V4.1 window (1,048,576 / 1M); dynamic YaRN RoPE scaling engaged (factor={:.2}).",
            cfg.max_context, effective_yarn_factor
        ));
    }
    if cfg.max_context >= 262_144 && cfg.kv_mode == KvMode::Resident && cfg.kv_format == KvFormat::Fp16 {
        warnings.push(
            "Tip: for >=256K context, select KV format 'TurboQuant' or KV mode 'Streaming' to maximize hot VRAM expert slots.".to_string(),
        );
    }
    if !vram_ok {
        warnings.push(format!(
            "VRAM tight: estimated {} MiB + {} MiB reserve > {} MiB per GPU. Switch to Streaming KV, TurboQuant, or Auto expert slots.",
            total_vram_used_mib_per_gpu, cfg.vram_reserve_mib, gpu_vram_mib_each
        ));
    }
    if !ram_ok {
        warnings.push(format!(
            "Host RAM margin warning: need {:.1} GiB + {} GiB margin vs {:.1} GiB total RAM.",
            host_ram_needed_gib, cfg.ram_margin_gb, ram.total_gib
        ));
    }
    if cfg.ram_skip_engram {
        warnings.push("RAM-skip Engram enabled: Engram residual is bypassed (debug/low-RAM mode).".to_string());
    }

    ResourceBudget {
        tp,
        gpu_vram_mib_each,
        static_arena_mib_per_gpu,
        kv_vram_mib_per_gpu,
        kv_ram_mib_total,
        kv_shadow_ram_gib: cfg.kv_shadow_ram_gib,
        vram_reserve_mib: cfg.vram_reserve_mib,
        resolved_expert_slots_per_gpu,
        total_expert_slots_all_gpus: resolved_expert_slots_per_gpu * tp,
        expert_pool_vram_mib_per_gpu,
        total_vram_used_mib_per_gpu,
        vram_ok,
        host_ram_total_gib: ram.total_gib,
        host_ram_available_gib: ram.available_gib,
        host_ram_needed_gib,
        ram_ok,
        exceeds_native_1m,
        effective_yarn_factor,
        warnings,
    }
}

impl ResourceBudget {
    pub fn to_json(&self) -> String {
        let warns: Vec<String> = self.warnings.iter().map(|w| json_quote(w)).collect();
        format!(
            concat!(
                "{{\"tp\":{},\"gpu_vram_mib_each\":{},\"static_arena_mib_per_gpu\":{},",
                "\"kv_vram_mib_per_gpu\":{},\"kv_ram_mib_total\":{},\"kv_shadow_ram_gib\":{},\"vram_reserve_mib\":{},",
                "\"resolved_expert_slots_per_gpu\":{},\"total_expert_slots_all_gpus\":{},",
                "\"expert_pool_vram_mib_per_gpu\":{},\"total_vram_used_mib_per_gpu\":{},",
                "\"vram_ok\":{},\"host_ram_total_gib\":{:.2},\"host_ram_available_gib\":{:.2},",
                "\"host_ram_needed_gib\":{:.2},\"ram_ok\":{},\"exceeds_native_1m\":{},",
                "\"effective_yarn_factor\":{:.4},\"warnings\":[{}]}}"
            ),
            self.tp,
            self.gpu_vram_mib_each,
            self.static_arena_mib_per_gpu,
            self.kv_vram_mib_per_gpu,
            self.kv_ram_mib_total,
            self.kv_shadow_ram_gib,
            self.vram_reserve_mib,
            self.resolved_expert_slots_per_gpu,
            self.total_expert_slots_all_gpus,
            self.expert_pool_vram_mib_per_gpu,
            self.total_vram_used_mib_per_gpu,
            self.vram_ok,
            self.host_ram_total_gib,
            self.host_ram_available_gib,
            self.host_ram_needed_gib,
            self.ram_ok,
            self.exceeds_native_1m,
            self.effective_yarn_factor,
            warns.join(",")
        )
    }
}

/// Generate a ready-to-install `systemd --user` unit (`user@<uid>.service` avoids per-SSH-session
/// cgroup memory limits on multi-hundred-GiB inference hosts).
pub fn render_systemd_user_unit(bin_path: &str, config_path: &str) -> String {
    format!(
        concat!(
            "[Unit]\n",
            "Description=Dyalith Bare-Metal Pure-Rust AI Inference Server (Zero CUDA)\n",
            "After=network-online.target\n",
            "Wants=network-online.target\n\n",
            "[Service]\n",
            "Type=simple\n",
            "ExecStart={bin} --serve --config {cfg}\n",
            "Restart=on-failure\n",
            "RestartSec=5\n",
            "LimitMEMLOCK=infinity\n",
            "LimitNOFILE=65536\n",
            "StandardOutput=journal\n",
            "StandardError=journal\n\n",
            "[Install]\n",
            "WantedBy=default.target\n"
        ),
        bin = bin_path,
        cfg = config_path,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_maya_config_json_roundtrip_and_uncapped_context() {
        let mut cfg = MayaConfig::default();
        cfg.parallel = 4;
        cfg.max_context = 2_097_152; // 2M (>1M native window!)
        cfg.kv_mode = KvMode::Streaming;
        cfg.kv_format = KvFormat::TurboQuant;
        cfg.ablate_path = Some("/models/control-vectors/steering-v1.gguf".to_string());
        cfg.ablate_default = true;
        cfg.default_reasoning_effort = ReasoningEffort::Medium;
        cfg.default_sampling.temperature = 0.7;
        cfg.default_sampling.top_p = 0.9;
        cfg.default_sampling.stop = vec!["<|EOT|>".to_string(), "\nUser:".to_string()];

        let j = cfg.to_json();
        let parsed = MayaConfig::from_json_str(&j).expect("roundtrip parse");
        assert_eq!(parsed.parallel, 4);
        assert_eq!(parsed.max_context, 2_097_152);
        assert!(parsed.max_context > NATIVE_MAX_CONTEXT);
        assert!((parsed.effective_yarn_factor() - 32.0).abs() < 1e-6);
        assert_eq!(parsed.kv_mode, KvMode::Streaming);
        assert_eq!(parsed.kv_format, KvFormat::TurboQuant);
        assert!(parsed.ablate_default);
        assert_eq!(parsed.default_reasoning_effort, ReasoningEffort::Medium);
        assert!((parsed.default_sampling.temperature - 0.7).abs() < 1e-3);
        assert_eq!(parsed.default_sampling.stop.len(), 2);

        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let b = compute_resource_budget(&parsed, 32768, ram);
        assert!(b.exceeds_native_1m);
        assert!(b.vram_ok, "2M Streaming TurboQuant must fit inside 32 GiB Volta VRAM: {:?}", b);
        assert!(b.ram_ok);
        assert!(b.resolved_expert_slots_per_gpu >= 1000, "slots={}", b.resolved_expert_slots_per_gpu);
    }

    #[test]
    fn test_auto_expert_slots_respects_vram_reserve() {
        let cfg = MayaConfig::default();
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let b = compute_resource_budget(&cfg, 32768, ram);
        assert!(b.vram_ok);
        assert!(b.total_vram_used_mib_per_gpu + cfg.vram_reserve_mib <= 32768);
        assert!(b.resolved_expert_slots_per_gpu >= 1200);
    }

    #[test]
    fn test_4m_turboquant_o1_vram_budget_and_api_key_redaction_roundtrip() {
        let mut cfg = MayaConfig::default();
        cfg.max_context = 4_194_304; // 4M tokens!
        cfg.kv_format = KvFormat::TurboQuant;
        cfg.kv_mode = KvMode::Streaming;
        cfg.api_key = Some("super-secret-token".to_string());

        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let b = compute_resource_budget(&cfg, 32768, ram);
        assert!(b.exceeds_native_1m);
        assert!((b.effective_yarn_factor - 64.0).abs() < 1e-6);
        assert!(b.vram_ok);
        // 4M TurboQuant VRAM = ~43 MiB causal window + ~200 MiB exact-FP16 64K gather + ~178 MiB/GPU sharded 4-bit MXFP4 index_k = ~421 MiB/GPU!
        assert!(b.kv_vram_mib_per_gpu <= 440, "4M TurboQuant VRAM must stay <=440 MiB/GPU, got {}", b.kv_vram_mib_per_gpu);
        assert!(b.kv_ram_mib_total >= 2500 && b.kv_ram_mib_total <= 2800, "4M TurboQuant KV RAM should be ~2.55 GiB, got {} MiB", b.kv_ram_mib_total);

        // Redacted `api_key` in to_json() must never leak secret nor clobber it on apply_json()!
        let j = cfg.to_json();
        assert!(!j.contains("super-secret-token"));
        assert!(j.contains("\"***set***\""));
        let parsed_val = parse_json(j.as_bytes()).unwrap();
        cfg.apply_json(&parsed_val).unwrap();
        assert_eq!(cfg.api_key.as_deref(), Some("super-secret-token"));
    }

    #[test]
    fn test_10m_turboquant_o1_vram_and_host_ram_budget() {
        let mut cfg = MayaConfig::default();
        cfg.max_context = 10_485_760; // 10M tokens (10 Mi-tokens = 2,621,440 slots/GPU across TP=4)!
        cfg.kv_format = KvFormat::TurboQuant;
        cfg.kv_mode = KvMode::Streaming;

        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let b = compute_resource_budget(&cfg, 32768, ram);
        assert!(b.exceeds_native_1m);
        assert!((b.effective_yarn_factor - 160.0).abs() < 1e-6);
        assert!(b.vram_ok);
        assert!(b.ram_ok);
        assert!(b.kv_vram_mib_per_gpu <= 690, "10M TurboQuant VRAM must stay <=690 MiB/GPU, got {}", b.kv_vram_mib_per_gpu);
        assert!(b.kv_ram_mib_total >= 6300 && b.kv_ram_mib_total <= 6800, "10M TurboQuant KV RAM should be ~6.39 GiB, got {} MiB", b.kv_ram_mib_total);
    }

    #[test]
    fn test_iq2_256k_direct_kv_budget() {
        if std::env::var_os("VOLTA_TQ_DIRECT_SLOTS").is_some() {
            return;
        }
        let tmp_dir = std::env::temp_dir().join(format!("volta_iq2_budget_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(tmp_dir.join("tensors.txt"), b"").unwrap();
        let mut cfg = MayaConfig::default();
        cfg.model_dir = tmp_dir.to_string_lossy().into_owned();
        cfg.max_context = 4_194_304;
        cfg.kv_format = KvFormat::TurboQuant;
        cfg.kv_mode = KvMode::Streaming;
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let b = compute_resource_budget(&cfg, 32768, ram);
        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert!(b.vram_ok, "IQ2 4M with 256K Tier-1 direct KV must fit cleanly: {:?}", b);
        // 43 MiB window + 800 MiB direct 256K exact-FP16 KV + 178 MiB sharded 4M index_k ~= 1021 MiB/GPU
        assert!(
            b.kv_vram_mib_per_gpu >= 980 && b.kv_vram_mib_per_gpu <= 1060,
            "IQ2 4M KV VRAM should be ~1021 MiB/GPU, got {}",
            b.kv_vram_mib_per_gpu
        );
        assert!(b.resolved_expert_slots_per_gpu >= 2400, "slots={}", b.resolved_expert_slots_per_gpu);
    }

    #[test]
    fn test_official_fp4_890b_vram_kv_budget() {
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        for &(ctx, max_vram_mib) in &[
            (262_144usize, 285usize),
            (1_048_576, 860),
            (4_194_304, 3_200),
            (10_485_760, 2_400),
        ] {
            let mut cfg = MayaConfig::default();
            cfg.max_context = ctx;
            cfg.kv_format = KvFormat::Fp4;
            cfg.kv_mode = KvMode::Resident;
            let b = compute_resource_budget(&cfg, 32768, ram);
            assert!(b.vram_ok, "Fp4 ctx={ctx} must fit in 32 GiB VRAM: {:?}", b);
            assert!(
                b.kv_vram_mib_per_gpu <= max_vram_mib,
                "Fp4 ctx={ctx} VRAM {} MiB > {max_vram_mib} MiB",
                b.kv_vram_mib_per_gpu
            );
            assert_eq!(b.kv_ram_mib_total, 0, "parallel=1 Fp4 needs 0 host KV RAM!");
        }
    }

    #[test]
    fn test_two_pass_presets_order_independent_and_budget_valid() {
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        for preset in [
            MayaPreset::Sre1m,
            MayaPreset::CodeFast,
            MayaPreset::Research10m,
            MayaPreset::Mxfp4Strict,
        ] {
            let mut cfg = MayaConfig::default();
            preset.apply(&mut cfg);
            cfg.validate().expect("preset must validate");
            let b = compute_resource_budget(&cfg, 32768, ram);
            assert!(b.vram_ok && b.ram_ok, "preset {:?} budget failed: {:?}", preset, b);
            assert_eq!(cfg.dsa_recency_eps, 0.0, "presets must keep 0.0 zero-LSB recency default");
            assert_eq!(cfg.dsa_head_filter, 0, "presets must keep 0 zero-LSB head filter default");
        }

        // Order-independence test 1: `--preset sre-1m` BEFORE vs AFTER explicit overrides
        let mk = |arr: &[&str]| -> Vec<String> { arr.iter().map(|s| s.to_string()).collect() };
        let (c_before, _, p1, _, _) = parse_maya_cli_two_pass(&mk(&[
            "volta-tc-nocuda",
            "--serve",
            "--preset",
            "sre-1m",
            "--max-context",
            "524288",
            "--kv-format",
            "turboquant",
            "--parallel",
            "4",
            "--port",
            "9099",
            "--brain-dir",
            "/tmp/my-brains",
            "--dsa-recency-eps",
            "0.0005",
            "--dsa-head-filter",
            "12",
        ]))
        .expect("before");
        let (c_after, _, p2, _, _) = parse_maya_cli_two_pass(&mk(&[
            "volta-tc-nocuda",
            "--max-context",
            "524288",
            "--kv-format",
            "turboquant",
            "--parallel",
            "4",
            "--port",
            "9099",
            "--brain-dir",
            "/tmp/my-brains",
            "--dsa-recency-eps",
            "0.0005",
            "--dsa-head-filter",
            "12",
            "--preset=sre-1m",
            "--serve",
        ]))
        .expect("after");

        assert_eq!(p1, Some(MayaPreset::Sre1m));
        assert_eq!(p2, Some(MayaPreset::Sre1m));
        assert_eq!(c_before.max_context, 524_288);
        assert_eq!(c_after.max_context, 524_288);
        assert_eq!(c_before.kv_format, KvFormat::TurboQuant);
        assert_eq!(c_after.kv_format, KvFormat::TurboQuant);
        assert_eq!(c_before.parallel, 4);
        assert_eq!(c_after.parallel, 4);
        assert_eq!(c_before.port, 9099);
        assert_eq!(c_after.port, 9099);
        assert_eq!(c_before.brain_dir, "/tmp/my-brains");
        assert_eq!(c_after.brain_dir, "/tmp/my-brains");
        assert_eq!(c_before.default_reasoning_effort, ReasoningEffort::High);
        assert_eq!(c_after.default_reasoning_effort, ReasoningEffort::High);
        assert!((c_before.dsa_recency_eps - 0.0005).abs() < 1e-7);
        assert!((c_after.dsa_recency_eps - 0.0005).abs() < 1e-7);
        assert_eq!(c_before.dsa_head_filter, 12);
        assert_eq!(c_after.dsa_head_filter, 12);
        assert_eq!(c_before.to_json(), c_after.to_json());

        // Order-independence test 2: `research-10m` + `--no-dspark` before vs after
        let (r1, _, _, ds1, _) = parse_maya_cli_two_pass(&mk(&[
            "volta-tc-nocuda",
            "--preset",
            "research-10m",
            "--no-dspark",
            "--reasoning-effort",
            "none",
        ]))
        .unwrap();
        let (r2, _, _, ds2, _) = parse_maya_cli_two_pass(&mk(&[
            "volta-tc-nocuda",
            "--no-dspark",
            "--reasoning-effort",
            "none",
            "--preset",
            "research-10m",
        ]))
        .unwrap();
        assert_eq!(r1.max_context, 10_485_760);
        assert_eq!(r2.max_context, 10_485_760);
        assert_eq!(r1.kv_format, KvFormat::TurboQuant);
        assert_eq!(r1.kv_mode, KvMode::Streaming);
        assert!(!r1.use_dspark && !r2.use_dspark);
        assert_eq!(ds1, Some(false));
        assert_eq!(ds2, Some(false));
        assert_eq!(r1.default_reasoning_effort, ReasoningEffort::None);
        assert_eq!(r1.to_json(), r2.to_json());

        // Invalid preset rejected cleanly
        assert!(parse_maya_cli_two_pass(&mk(&["volta-tc-nocuda", "--preset", "bogus"])).is_err());
    }

    #[test]
    fn test_pr29_parallel4_parallel8_fp4_vram_and_shadow_budget() {
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let mut c1 = MayaConfig::default();
        MayaPreset::Sre1m.apply(&mut c1);
        assert_eq!(c1.parallel, 4, "sre-1m preset should default to parallel=4 in PR #29");
        assert_eq!(c1.kv_shadow_ram_gib, 8, "sre-1m preset should default to 8 GiB RAM KV shadow cache");
        assert_eq!(c1.kv_format, KvFormat::Fp4);

        let mut c_p1 = c1.clone();
        c_p1.parallel = 1;
        let mut c_p8 = c1.clone();
        c_p8.parallel = 8;

        let b1 = compute_resource_budget(&c_p1, 32768, ram);
        let b4 = compute_resource_budget(&c1, 32768, ram);
        let b8 = compute_resource_budget(&c_p8, 32768, ram);
        assert!(b1.vram_ok && b4.vram_ok && b8.vram_ok);
        assert!(b1.ram_ok && b4.ram_ok && b8.ram_ok);
        // PR #34 Pillar 1: Compressed 1M FP4 KV stays 100% shared (`0` extra compressed-KV VRAM via `ContKvPartitioner`),
        // while concurrent slots `1..=3` add compact `256`-slot live GPU window rings (`<= 33 MiB` total, capped at `B=4`!).
        assert!(
            b4.kv_vram_mib_per_gpu >= b1.kv_vram_mib_per_gpu
                && b4.kv_vram_mib_per_gpu <= b1.kv_vram_mib_per_gpu + 34,
            "B=4 live window rings must add <= 34 MiB over B=1 (got {} vs {})",
            b4.kv_vram_mib_per_gpu,
            b1.kv_vram_mib_per_gpu
        );
        assert_eq!(b4.kv_vram_mib_per_gpu, b8.kv_vram_mib_per_gpu);
        assert!(
            b1.resolved_expert_slots_per_gpu.saturating_sub(b4.resolved_expert_slots_per_gpu) <= 10,
            "B=4 live rings should cost <= 10 expert slots (got {} vs {})",
            b1.resolved_expert_slots_per_gpu,
            b4.resolved_expert_slots_per_gpu
        );
        assert_eq!(b4.resolved_expert_slots_per_gpu, b8.resolved_expert_slots_per_gpu);
        assert!(b4.kv_vram_mib_per_gpu <= 870, "1M fp4 VRAM with B=4 live rings should stay <= 870 MiB/GPU, got {}", b4.kv_vram_mib_per_gpu);
        assert_eq!(b4.kv_shadow_ram_gib, 8);

        // Order-independent CLI `--kv-shadow-ram-gib` with `--preset`
        let mk = |arr: &[&str]| -> Vec<String> { arr.iter().map(|s| s.to_string()).collect() };
        let (ca, _, _, _, _) = parse_maya_cli_two_pass(&mk(&[
            "volta-tc-nocuda", "--preset", "sre-1m", "--kv-shadow-ram-gib", "16",
        ])).unwrap();
        let (cb, _, _, _, _) = parse_maya_cli_two_pass(&mk(&[
            "volta-tc-nocuda", "--kv-shadow-ram-gib=16", "--preset=sre-1m",
        ])).unwrap();
        assert_eq!(ca.kv_shadow_ram_gib, 16);
        assert_eq!(cb.kv_shadow_ram_gib, 16);
        assert_eq!(ca.to_json(), cb.to_json());
    }

    #[test]
    fn test_pr32_reclaimed_vram_budget_over_6000_exact_slots() {
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let mut cfg = MayaConfig::default();
        MayaPreset::Sre1m.apply(&mut cfg);
        assert_eq!(cfg.kv_format, KvFormat::Fp4);
        assert_eq!(cfg.gpus.len(), 4);
        let b = compute_resource_budget(&cfg, 32768, ram);
        assert!(b.vram_ok && b.ram_ok, "PR #32 1M fp4 budget must fit: {:?}", b);
        // PR #32 Pillar 3: eliminating static 1,830 MiB PrefillBufGpu (+423 slots) + hot-288/384 DSpark (+96 slots)
        // pushes exact MXFP4 VRAM slots from ~5,596 -> >6,050/GPU (>39.4% of all 15,360 experts)!
        assert!(
            b.resolved_expert_slots_per_gpu >= 6_050,
            "expected >= 6,050 exact MXFP4 slots/GPU after PR #32 reclaim, got {} (static={} MiB, kv={} MiB)",
            b.resolved_expert_slots_per_gpu,
            b.static_arena_mib_per_gpu,
            b.kv_vram_mib_per_gpu
        );
    }

    #[test]
    fn test_pr33_asymmetric_q2_dspark_and_exact_arena_budget() {
        let sched = resolve_dspark_vram_experts_schedule(4, false);
        assert_eq!(sched, [96, 64, 32]);
        assert!(resolve_dspark_q2_enabled(false));
        assert!(!resolve_dspark_q2_enabled(true));
        let ram = HostRamInfo { total_gib: 629.0, available_gib: 600.0, free_gib: 176.0, cached_gib: 424.0 };
        let mut cfg = MayaConfig::default();
        MayaPreset::Sre1m.apply(&mut cfg);
        let b1m = compute_resource_budget(&cfg, 32768, ram);
        assert!(b1m.vram_ok && b1m.ram_ok);
        assert!(
            b1m.resolved_expert_slots_per_gpu >= 6_300,
            "PR #33 1M fp4 budget should reach >= 6,300 exact slots/GPU (got {}, static={} MiB)",
            b1m.resolved_expert_slots_per_gpu,
            b1m.static_arena_mib_per_gpu
        );
        let mut cfg128 = MayaConfig::default();
        MayaPreset::CodeFast.apply(&mut cfg128);
        let b128 = compute_resource_budget(&cfg128, 32768, ram);
        assert!(
            b128.vram_ok && b128.resolved_expert_slots_per_gpu >= 6_480,
            "PR #33 128K fp4 budget got {} (static={} MiB, kv={} MiB, 1M={})",
            b128.resolved_expert_slots_per_gpu,
            b128.static_arena_mib_per_gpu,
            b128.kv_vram_mib_per_gpu,
            b1m.resolved_expert_slots_per_gpu
        );
    }

    #[test]
    fn test_kv_mode_and_prefix_cache_dir_cli_and_json_roundtrip() {
        let def = MayaConfig::default();
        assert_eq!(def.kv_cache_mode, KvCacheMode::Auto);
        assert_eq!(def.embd_mmap_mode, EmbdMmapMode::Auto);
        assert_eq!(def.prefix_cache_dir, None);
        assert_eq!(def.mtp_pruned_vocab, None);

        let args = vec![
            "dyalith".to_string(),
            "--kv-mode".to_string(),
            "sealkv4".to_string(),
            "--embd-mmap".to_string(),
            "on".to_string(),
            "--prefix-cache-dir=/nvme/dyalith-prefix".to_string(),
            "--mtp-pruned-vocab".to_string(),
            "40500".to_string(),
        ];
        let (parsed, _, _, _, _) = parse_maya_cli_two_pass(&args).unwrap();
        assert_eq!(parsed.kv_cache_mode, KvCacheMode::SealKv4);
        assert_eq!(parsed.embd_mmap_mode, EmbdMmapMode::On);
        assert_eq!(
            parsed.prefix_cache_dir.as_deref(),
            Some("/nvme/dyalith-prefix")
        );
        assert_eq!(parsed.mtp_pruned_vocab, Some(40500));

        let js = parsed.to_json();
        let rt = MayaConfig::from_json_str(&js).unwrap();
        assert_eq!(rt.kv_cache_mode, KvCacheMode::SealKv4);
        assert_eq!(rt.embd_mmap_mode, EmbdMmapMode::On);
        assert_eq!(
            rt.prefix_cache_dir.as_deref(),
            Some("/nvme/dyalith-prefix")
        );
        assert_eq!(rt.mtp_pruned_vocab, Some(40500));

        let bad_args = vec!["dyalith".to_string(), "--kv-mode".to_string(), "invalid".to_string()];
        assert!(parse_maya_cli_two_pass(&bad_args).is_err());
        let bad_embd = vec!["dyalith".to_string(), "--embd-mmap".to_string(), "bogus".to_string()];
        assert!(parse_maya_cli_two_pass(&bad_embd).is_err());
    }

    #[test]
    fn test_residency_and_pipe_prefill_backwards_compat_and_roundtrip() {
        // Legacy JSON omitting all new fields must keep backwards-compatible defaults.
        let legacy = MayaConfig::from_json_str("{\"port\": 8092}").unwrap();
        assert_eq!(legacy.port, 8092);
        assert_eq!(legacy.residency_strategy, None);
        assert_eq!(legacy.pipe_prefill_buf_mib, 32);
        assert_eq!(legacy.pipe_prefill_chunks, 8);
        assert_eq!(legacy.pipe_prefill_min_tokens, 4_096);
        assert_eq!(legacy.cpu_moe_threads, None);

        let args = vec![
            "dyalith".to_string(),
            "--residency-strategy".to_string(),
            "layer-split".to_string(),
            "--pipe-prefill-buf-mib=64".to_string(),
            "--pipe-prefill-chunks".to_string(),
            "16".to_string(),
            "--pipe-prefill-min-tokens=8192".to_string(),
            "--cpu-moe-threads".to_string(),
            "24".to_string(),
        ];
        let (parsed, _, _, _, _) = parse_maya_cli_two_pass(&args).unwrap();
        assert_eq!(parsed.residency_strategy, Some(ResidencyStrategy::LayerPipelineSplit));
        assert_eq!(parsed.pipe_prefill_buf_mib, 64);
        assert_eq!(parsed.pipe_prefill_chunks, 16);
        assert_eq!(parsed.pipe_prefill_min_tokens, 8_192);
        assert_eq!(parsed.cpu_moe_threads, Some(24));

        let js = parsed.to_json();
        let rt = MayaConfig::from_json_str(&js).unwrap();
        assert_eq!(rt.residency_strategy, Some(ResidencyStrategy::LayerPipelineSplit));
        assert_eq!(rt.pipe_prefill_buf_mib, 64);
        assert_eq!(rt.pipe_prefill_chunks, 16);
        assert_eq!(rt.pipe_prefill_min_tokens, 8_192);
        assert_eq!(rt.cpu_moe_threads, Some(24));

        // Invalid values rejected cleanly.
        assert!(parse_maya_cli_two_pass(&[
            "dyalith".to_string(),
            "--pipe-prefill-chunks".to_string(),
            "0".to_string(),
        ])
        .is_err());
        assert!(parse_maya_cli_two_pass(&[
            "dyalith".to_string(),
            "--cpu-moe-threads".to_string(),
            "0".to_string(),
        ])
        .is_err());
        assert!(parse_maya_cli_two_pass(&[
            "dyalith".to_string(),
            "--pipe-prefill-buf-mib".to_string(),
            "1024".to_string(),
        ])
        .is_err());
    }

    #[test]
    fn test_validate_allows_tp_1_2_3_4_and_rejects_0_5() {
        for gpus in [vec![1], vec![1, 2], vec![0, 1, 2], vec![0, 1, 2, 3]] {
            let mut cfg = MayaConfig::default();
            cfg.gpus = gpus;
            assert!(cfg.validate().is_ok(), "TP={} should validate", cfg.gpus.len());
        }
        for bad in [vec![], vec![0, 1, 2, 3, 4]] {
            let mut cfg = MayaConfig::default();
            cfg.gpus = bad;
            assert!(cfg.validate().is_err(), "TP={} must be rejected", cfg.gpus.len());
        }
    }
}
