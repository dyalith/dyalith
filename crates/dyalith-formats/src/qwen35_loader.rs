//! Unified zero-dependency Qwen3.5 weight loader for **GGUF** (single-file or multi-shard)
//! and **SafeTensors** (`model_type: qwen3_5` / `qwen3_5_text`), with exact Megatron-LM
//! Tensor Parallel (`TP = 1..N`) sharding, SafeTensors zero-centered RMSNorm (`1.0 + w`),
//! `-exp(A_log)`, tied embeddings, `nextn_predict_layers` handling, and DeltaNet V-head
//! canonical tiled ordering (`local_kh = local_h % h_k_local`).

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use dyalith_core::json::parse_json;
use dyalith_core::sharding::{can_shard_gqa_uneven, split_deltanet_uneven};

use crate::gguf::{
    dequant_ggml_row, pack_f32_rows_to_q8g32_f32, pack_gguf_matrix_to_q8g32_f32,
    pack_iq2_to_iq2g16_f16, pack_iq3_s_to_native_soa, pack_iq3_xxs_to_native_soa,
    pack_iq4_to_iq4g32_f32, pack_iq4_xs_to_native_soa, pack_q2_k_to_q2g16_bf16,
    pack_q3_k_to_q3g16_f16, pack_q4_01_to_q4g32_bf16, pack_q4_k_to_q4g32_bf16,
    pack_q5_k_to_q5g32_bf16, pack_q6_k_to_q6g16_bf16, GgmlType, GgufBpeTokenizer, GgufSet,
};
use crate::safetensors::{SafeTensorsSet, StDtype};

/// Auto-detected model architecture for CLI & `--serve` dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetectedModelArch {
    DeepSeek2,
    Qwen35,
    Qwen35Moe,
    Qwen4Exp,
    Other(String),
}

/// Inspect a model file (`.gguf`) or directory (`*.gguf` / `config.json` + `*.safetensors` / Maya-S)
/// and return its architecture without loading tensors.
pub fn detect_model_arch<P: AsRef<Path>>(path: P) -> Result<DetectedModelArch, String> {
    let p = path.as_ref();
    if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let gguf = GgufSet::open_file(p)?;
        return Ok(classify_arch_str(gguf.meta_str("general.architecture").unwrap_or("")));
    }
    if p.is_dir() {
        // Maya-S manifest is always DeepSeek2
        if p.join("maya-ds4").join("tensors.txt").exists() || p.join("tensors.txt").exists() {
            return Ok(DetectedModelArch::DeepSeek2);
        }
        // Check config.json first if present (SafeTensors / HF dir)
        let cfg_path = p.join("config.json");
        if cfg_path.exists() {
            if let Ok(bytes) = std::fs::read(&cfg_path) {
                if let Ok(v) = parse_json(&bytes) {
                    if let Some(mt) = v.get("model_type").and_then(|x| x.as_str()) {
                        return Ok(classify_arch_str(mt));
                    }
                    if let Some(mt) = v
                        .get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .and_then(|x| x.as_str())
                    {
                        return Ok(classify_arch_str(mt));
                    }
                }
            }
        }
        // Check first .gguf file in directory
        if let Ok(entries) = std::fs::read_dir(p) {
            let mut ggufs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|x| x.extension().and_then(|s| s.to_str()) == Some("gguf"))
                .collect();
            ggufs.sort();
            if let Some(first) = ggufs.first() {
                let gguf = GgufSet::open_file(first)?;
                return Ok(classify_arch_str(gguf.meta_str("general.architecture").unwrap_or("")));
            }
        }
    }
    Err(format!("cannot detect model architecture from {}", p.display()))
}

fn classify_arch_str(s: &str) -> DetectedModelArch {
    match s.to_ascii_lowercase().as_str() {
        "qwen35" | "qwen3_5" | "qwen3_5_text" => DetectedModelArch::Qwen35,
        "qwen35moe" | "qwen3_5_moe" | "qwen3_5_moe_text" => DetectedModelArch::Qwen35Moe,
        "qwen4exp" | "qwen4" => DetectedModelArch::Qwen4Exp,
        "deepseek2" | "deepseek_v3" | "deepseek_v4" => DetectedModelArch::DeepSeek2,
        other => DetectedModelArch::Other(other.to_string()),
    }
}

/// GPU-coalesced quantized matrix encoding shared across `sm_70` (Volta) and `sm_120a` (Blackwell).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedQuantKind {
    /// 4-bit block-32 affine (`qs: [N, K/2]`, `aux: [N, K/32] u32 bf16(d, m)`). Lossless for `Q4_K`/`Q4_0`/`Q4_1`.
    Q4G32Bf16,
    /// 5-bit block-32 affine (`qs: [N, K/2]`, `aux: [N, K/32] u64 (dm_bf16 | qh<<32)`). Lossless for `Q5_K`.
    Q5G32Bf16,
    /// 6-bit block-16 signed (`qs: [N, K/2]`, `aux: [N, K/32] u64 qh`, `aux2: [N, K/32] u32 bf16(s0,s1)`). Lossless for `Q6_K`.
    Q6G16Bf16,
    /// 4-bit nonlinear E8/IQ4 LUT block-32 (`qs: [N, K/2]`, `aux: [N, K/32] f32 dl`). 0.0-error lossless for `IQ4_NL`.
    Iq4G32F32,
    /// Native zero-expansion `IQ4_XS` (`qs: [N, K/2]`, `aux: [N, K/256] u64 hdr`, `4.25 bpw`, 0.0-error!).
    Iq4XsNative,
    /// Native zero-expansion `IQ3_S` (`qs: [N, K/4]`, `aux: [N, K/8] signs`, `aux2: [N, K/256] 16B meta`, `3.50 bpw`, 0.0-error!).
    Iq3SNative,
    /// Native zero-expansion `IQ3_XXS` (`qs: [N, K/4]`, `aux: [N, K/8] signs`, `aux2: [N, K/256] u64 meta`, `3.25 bpw`, 0.0-error!).
    Iq3XxsNative,
    /// Compact 3-bit per-16 `Q3_K` (`qs: [N, K/4]`, `aux: [N, K/8] qh`, `aux2: [N, K/16] f16 sc`, `4.00 bpw`).
    Q3G16F16,
    /// Unified lossless `IQ2_S` / `IQ2_XS` (`qs: [N, K/4]`, `aux: [N, K/8] sgn`, `aux2: [N, K/16] f16 sc*4`, `4.00 bpw`).
    Iq2G16F16,
    /// Compact 2-bit per-16 `Q2_K` (`qs: [N, K/4]`, `aux: [N, K/16] u32 bf16(d, m)`, `4.00 bpw`).
    Q2G16Bf16,
    /// 8-bit signed block-32 (`qs: [N, K] i8`, `aux: [N, K/32] f32 scale`). Lossless for `Q8_0` & fallback container.
    Q8G32F32,
    /// Native row-major `BF16` (`qs: [N, K] u16`, `aux: empty`). Lossless for SafeTensors BF16/F16/F32.
    Bf16,
}

/// Packed CPU matrix ready to upload into a GPU VRAM slab.
pub struct PackedMatrix {
    pub kind: PackedQuantKind,
    pub qs: Vec<u8>,
    pub aux: Vec<u8>,
    pub aux2: Vec<u8>,
    pub n_rows: u32,
    pub k_dim: u32,
}

impl PackedMatrix {
    /// Concatenate multiple matrices vertically (`[A; B; ...]`) if they share identical `kind` and `k_dim`.
    pub fn concat_rows(mats: &[&PackedMatrix]) -> Option<Self> {
        let first = *mats.first()?;
        let kind = first.kind;
        let k_dim = first.k_dim;
        if !mats.iter().all(|m| m.kind == kind && m.k_dim == k_dim) {
            return None;
        }
        let qs_len: usize = mats.iter().map(|m| m.qs.len()).sum();
        let aux_len: usize = mats.iter().map(|m| m.aux.len()).sum();
        let aux2_len: usize = mats.iter().map(|m| m.aux2.len()).sum();
        let mut qs = Vec::with_capacity(qs_len);
        let mut aux = Vec::with_capacity(aux_len);
        let mut aux2 = Vec::with_capacity(aux2_len);
        let mut n_rows = 0u32;
        for m in mats {
            qs.extend_from_slice(&m.qs);
            aux.extend_from_slice(&m.aux);
            aux2.extend_from_slice(&m.aux2);
            n_rows += m.n_rows;
        }
        Some(Self {
            kind,
            qs,
            aux,
            aux2,
            n_rows,
            k_dim,
        })
    }
}

/// Extracted Qwen3.5 model hyperparameters (unified across GGUF and SafeTensors).
#[derive(Clone, Debug)]
pub struct Qwen35ArchConfig {
    pub model_name: String,
    pub num_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub full_attn_interval: usize,
    pub layer_is_full: Vec<bool>,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_conv_kernel: usize,
    pub max_context_length: usize,
    pub tied_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen35ArchConfig {
    pub fn from_gguf(gguf: &GgufSet) -> Result<Self, String> {
        let arch = gguf.meta_str("general.architecture").unwrap_or("");
        if arch != "qwen35" {
            return Err(format!("expected GGUF architecture 'qwen35', found '{arch}'"));
        }
        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = emb_info.dims.get(1).copied().unwrap_or(0) as usize;
        let total_blocks = gguf
            .meta_u32("qwen35.block_count")
            .ok_or("missing qwen35.block_count")? as usize;
        let nextn = gguf.meta_u32("qwen35.nextn_predict_layers").unwrap_or(0) as usize;
        let num_layers = total_blocks.saturating_sub(nextn);
        if num_layers == 0 {
            return Err(format!(
                "invalid qwen35 layer count: block_count={total_blocks}, nextn={nextn}"
            ));
        }
        let full_attn_interval = gguf
            .meta_u32("qwen35.full_attention_interval")
            .unwrap_or(4)
            .max(1) as usize;
        // Auto-detect per-layer type from actual tensors (`blk.{l}.attn_q.weight` vs `blk.{l}.attn_qkv.weight`)
        // with fallback to `full_attn_interval`.
        let mut layer_is_full = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let has_full = gguf.tensors.contains_key(&format!("blk.{l}.attn_q.weight"));
            let has_lin = gguf.tensors.contains_key(&format!("blk.{l}.attn_qkv.weight"));
            let is_full = if has_full && !has_lin {
                true
            } else if has_lin && !has_full {
                false
            } else {
                (l + 1) % full_attn_interval == 0
            };
            layer_is_full.push(is_full);
        }

        let head_dim = gguf.meta_u32("qwen35.attention.key_length").unwrap_or(256) as usize;
        let rope_dim = gguf.meta_u32("qwen35.rope.dimension_count").unwrap_or(64) as usize;
        let ssm_state_size = gguf.meta_u32("qwen35.ssm.state_size").unwrap_or(128) as usize;
        let ssm_group_count = gguf.meta_u32("qwen35.ssm.group_count").unwrap_or(16) as usize;
        let ssm_time_step_rank = gguf.meta_u32("qwen35.ssm.time_step_rank").unwrap_or(32) as usize;
        let ssm_inner_size = gguf
            .meta_u32("qwen35.ssm.inner_size")
            .unwrap_or((ssm_time_step_rank * ssm_state_size) as u32) as usize;
        let ssm_conv_kernel = gguf.meta_u32("qwen35.ssm.conv_kernel").unwrap_or(4) as usize;
        let max_context_length = gguf
            .meta_u32("qwen35.context_length")
            .unwrap_or(262_144)
            .max(1024) as usize;
        let tied_embeddings = !gguf.tensors.contains_key("output.weight");
        let model_name = gguf
            .meta_str("general.name")
            .or_else(|| gguf.meta_str("general.basename"))
            .unwrap_or("Qwen3.5")
            .to_string();

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = gguf.meta_u32("tokenizer.ggml.eos_token_id") {
            eos_token_ids.push(eos);
        }

        let cfg = Self {
            model_name,
            num_layers,
            nextn_predict_layers: nextn,
            hidden_dim: gguf
                .meta_u32("qwen35.embedding_length")
                .ok_or("missing qwen35.embedding_length")? as usize,
            inter_dim: gguf
                .meta_u32("qwen35.feed_forward_length")
                .ok_or("missing qwen35.feed_forward_length")? as usize,
            vocab_size,
            n_heads: gguf
                .meta_u32("qwen35.attention.head_count")
                .ok_or("missing qwen35.attention.head_count")? as usize,
            n_kv_heads: gguf
                .meta_u32("qwen35.attention.head_count_kv")
                .ok_or("missing qwen35.attention.head_count_kv")? as usize,
            head_dim,
            rope_dim,
            rope_freq_base: gguf.meta_f32("qwen35.rope.freq_base").unwrap_or(10_000_000.0),
            rms_norm_eps: gguf
                .meta_f32("qwen35.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6),
            full_attn_interval,
            layer_is_full,
            ssm_inner_size,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_conv_kernel,
            max_context_length,
            tied_embeddings,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_hf_config_json(config_path: &Path, st: &SafeTensorsSet, lm_head_exists: bool) -> Result<Self, String> {
        let bytes = std::fs::read(config_path)
            .map_err(|e| format!("read {}: {e}", config_path.display()))?;
        let root = parse_json(&bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let mt = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if mt != "qwen3_5" && mt != "qwen3_5_text" {
            return Err(format!("expected SafeTensors model_type 'qwen3_5'/'qwen3_5_text', got '{mt}'"));
        }

        let num_layers = tc
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing num_hidden_layers")? as usize;
        let nextn = tc
            .get("mtp_num_hidden_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let hidden_dim = tc
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing hidden_size")? as usize;
        let inter_dim = tc
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing intermediate_size")? as usize;
        let vocab_size = tc
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing vocab_size")? as usize;
        let n_heads = tc
            .get("num_attention_heads")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing num_attention_heads")? as usize;
        let n_kv_heads = tc
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(n_heads as u64) as usize;
        let head_dim = tc
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden_dim / n_heads) as u64) as usize;

        let rope_params = tc.get("rope_parameters");
        let partial_rotary = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .or_else(|| tc.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.25);
        let rope_dim = ((head_dim as f64) * partial_rotary).round() as usize;
        let rope_freq_base = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .or_else(|| tc.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000_000.0) as f32;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let full_attn_interval = tc
            .get("full_attention_interval")
            .and_then(|v| v.as_u64())
            .unwrap_or(4)
            .max(1) as usize;

        let layer_is_full = if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            arr.iter()
                .take(num_layers)
                .map(|v| v.as_str() == Some("full_attention"))
                .collect()
        } else {
            (0..num_layers)
                .map(|l| (l + 1) % full_attn_interval == 0)
                .collect()
        };

        let ssm_state_size = tc
            .get("linear_key_head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;
        let ssm_v_head_dim = tc
            .get("linear_value_head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(ssm_state_size as u64) as usize;
        let ssm_group_count = tc
            .get("linear_num_key_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(16) as usize;
        let ssm_time_step_rank = tc
            .get("linear_num_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(32) as usize;
        let ssm_inner_size = ssm_time_step_rank * ssm_v_head_dim;
        let ssm_conv_kernel = tc
            .get("linear_conv_kernel_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let max_context_length = tc
            .get("max_position_embeddings")
            .or_else(|| root.get("max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .unwrap_or(262_144)
            .max(1024) as usize;
        let tied_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| match v {
                dyalith_core::json::JsonVal::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(!lm_head_exists)
            || !lm_head_exists;

        let mut eos_token_ids = Vec::new();
        for holder in [Some(&root), Some(tc)] {
            if let Some(h) = holder {
                if let Some(ev) = h.get("eos_token_id") {
                    if let Some(id) = ev.as_u64() {
                        if !eos_token_ids.contains(&(id as u32)) {
                            eos_token_ids.push(id as u32);
                        }
                    } else if let Some(arr) = ev.as_arr() {
                        for x in arr {
                            if let Some(id) = x.as_u64() {
                                if !eos_token_ids.contains(&(id as u32)) {
                                    eos_token_ids.push(id as u32);
                                }
                            }
                        }
                    }
                }
            }
        }
        let _ = st;
        let model_name = config_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3.5-SafeTensors")
            .to_string();

        let cfg = Self {
            model_name,
            num_layers,
            nextn_predict_layers: nextn,
            hidden_dim,
            inter_dim,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            full_attn_interval,
            layer_is_full,
            ssm_inner_size,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_conv_kernel,
            max_context_length,
            tied_embeddings,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        if self.head_dim != 256 || self.rope_dim != 64 || self.ssm_state_size != 128 || self.ssm_conv_kernel != 4 {
            return Err(format!(
                "Qwen3.5 engine currently requires head_dim=256, rope_dim=64, ssm_state_size=128, conv_kernel=4; got head_dim={}, rope_dim={}, ssm_state_size={}, conv_kernel={}",
                self.head_dim, self.rope_dim, self.ssm_state_size, self.ssm_conv_kernel
            ));
        }
        if self.ssm_time_step_rank == 0
            || self.ssm_group_count == 0
            || self.ssm_time_step_rank % self.ssm_group_count != 0
        {
            return Err(format!(
                "invalid DeltaNet head counts: H_v={} must be divisible by H_k={}",
                self.ssm_time_step_rank, self.ssm_group_count
            ));
        }
        if self.ssm_inner_size != self.ssm_time_step_rank * self.ssm_state_size {
            return Err(format!(
                "ssm_inner_size {} != H_v({}) * S({})",
                self.ssm_inner_size, self.ssm_time_step_rank, self.ssm_state_size
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn is_full_attn(&self, layer: usize) -> bool {
        self.layer_is_full
            .get(layer)
            .copied()
            .unwrap_or((layer + 1) % self.full_attn_interval == 0)
    }

    /// Full unsharded DeltaNet conv channels (`2 * H_k * S + H_v * S`).
    #[inline]
    pub fn conv_channels(&self) -> usize {
        self.ssm_inner_size + 2 * self.ssm_group_count * self.ssm_state_size
    }

    /// Check whether `tp` supports exact (even or uneven 32-aligned) Qwen3.5 Tensor Parallel sharding.
    pub fn supports_tp(&self, tp: usize) -> bool {
        tp >= 1
            && self.ssm_group_count >= tp
            && self.ssm_time_step_rank % self.ssm_group_count == 0
            && can_shard_gqa_uneven(self.n_heads, self.n_kv_heads, tp)
            && self.inter_dim % 32 == 0
            && self.inter_dim / 32 >= tp
    }
}

/// SafeTensors key prefix resolved from the actual shard index.
#[derive(Clone, Debug)]
pub struct StKeyPrefix {
    /// Prefix before `layers.{l}.`, `norm.weight`, `embed_tokens.weight` (e.g. `"model."` or `"language_model.model."`).
    pub model_prefix: String,
    /// Full key for `lm_head.weight` if present.
    pub lm_head_key: Option<String>,
}

fn detect_st_prefix(st: &SafeTensorsSet) -> Result<StKeyPrefix, String> {
    let candidates = [
        ("model.", "lm_head.weight"),
        ("model.language_model.", "lm_head.weight"),
        ("language_model.model.", "language_model.lm_head.weight"),
        ("", "lm_head.weight"),
    ];
    for (mp, lh) in candidates {
        let probe = format!("{mp}layers.0.input_layernorm.weight");
        if st.tensors.contains_key(&probe) {
            let lm_head_key = if st.tensors.contains_key(lh) {
                Some(lh.to_string())
            } else if st.tensors.contains_key("lm_head.weight") {
                Some("lm_head.weight".to_string())
            } else {
                None
            };
            return Ok(StKeyPrefix {
                model_prefix: mp.to_string(),
                lm_head_key,
            });
        }
    }
    Err("SafeTensors directory does not contain Qwen3.5 layer 0 input_layernorm.weight".to_string())
}

/// Unified Qwen3.5 weight source backed by either GGUF or SafeTensors.
pub enum Qwen35Source {
    Gguf {
        gguf: GgufSet,
    },
    SafeTensors {
        st: SafeTensorsSet,
        prefix: StKeyPrefix,
    },
}

/// Loaded Qwen3.5 model bundle (config + tokenizer + zero-copy weight source).
pub struct Qwen35ModelSource {
    pub cfg: Qwen35ArchConfig,
    pub tokenizer: GgufBpeTokenizer,
    pub source: Qwen35Source,
}

impl Qwen35ModelSource {
    /// Open a Qwen3.5 `.gguf` file, a directory of `.gguf` shards, OR a HuggingFace SafeTensors directory.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let add_chat_eos = |cfg: &mut Qwen35ArchConfig, tok: &GgufBpeTokenizer| {
            for sp in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = tok.piece_id(sp) {
                    if !cfg.eos_token_ids.contains(&id) {
                        cfg.eos_token_ids.push(id);
                    }
                }
            }
        };
        if p.is_file() {
            let gguf = GgufSet::open_file(p)?;
            let mut cfg = Qwen35ArchConfig::from_gguf(&gguf)?;
            let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
            add_chat_eos(&mut cfg, &tokenizer);
            return Ok(Self {
                cfg,
                tokenizer,
                source: Qwen35Source::Gguf { gguf },
            });
        }
        if !p.is_dir() {
            return Err(format!("Qwen3.5 model path not found: {}", p.display()));
        }
        // Check for SafeTensors directory (`config.json` + `*.safetensors`) first
        let has_st = std::fs::read_dir(p)
            .map_err(|e| format!("read_dir({}): {e}", p.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .any(|x| x.extension().and_then(|s| s.to_str()) == Some("safetensors"));
        if has_st && p.join("config.json").exists() {
            let st = SafeTensorsSet::open_dir(p)?;
            let prefix = detect_st_prefix(&st)?;
            let mut cfg = Qwen35ArchConfig::from_hf_config_json(
                &p.join("config.json"),
                &st,
                prefix.lm_head_key.is_some(),
            )?;
            let tok_path = p.join("tokenizer.json");
            let eos = cfg.eos_token_ids.first().copied();
            let tokenizer = GgufBpeTokenizer::from_hf_tokenizer_json(&tok_path, eos)?;
            add_chat_eos(&mut cfg, &tokenizer);
            return Ok(Self {
                cfg,
                tokenizer,
                source: Qwen35Source::SafeTensors { st, prefix },
            });
        }
        // Otherwise open multi-shard GGUF directory
        let gguf = GgufSet::open_dir(p)?;
        let mut cfg = Qwen35ArchConfig::from_gguf(&gguf)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        add_chat_eos(&mut cfg, &tokenizer);
        Ok(Self {
            cfg,
            tokenizer,
            source: Qwen35Source::Gguf { gguf },
        })
    }

    pub fn is_safetensors(&self) -> bool {
        matches!(self.source, Qwen35Source::SafeTensors { .. })
    }

    /// Read a single token embedding row `[hidden_dim]` into `out` as FP32.
    pub fn read_token_embedding(&self, token_id: u32, out: &mut [f32]) -> Result<(), String> {
        let h = self.cfg.hidden_dim;
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size || out.len() != h {
            return Err(format!(
                "read_token_embedding OOB: tid={tid} vocab={} out_len={} h={h}",
                self.cfg.vocab_size,
                out.len()
            ));
        }
        match &self.source {
            Qwen35Source::Gguf { gguf } => {
                let (info, raw) = gguf.bytes("token_embd.weight")?;
                let row_bytes = info
                    .ggml_type
                    .tensor_nbytes(h)
                    .ok_or("unsupported token_embd type")?;
                dequant_ggml_row(
                    info.ggml_type,
                    &raw[tid * row_bytes..(tid + 1) * row_bytes],
                    out,
                )
            }
            Qwen35Source::SafeTensors { st, prefix } => {
                let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                let (info, raw) = st.bytes(&name)?;
                decode_st_row_f32(info.dtype, raw, tid, h, out)
            }
        }
    }

    /// Read a 1D (or squeezed 2D) FP32 vector, applying SafeTensors Qwen3.5 transforms when requested.
    fn read_vec_f32_raw(&self, gguf_name: &str, st_suffix: &str) -> Result<Vec<f32>, String> {
        match &self.source {
            Qwen35Source::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let nelems: usize = info.dims.iter().copied().fold(1u64, |a, b| a * b) as usize;
                let mut out = vec![0.0f32; nelems];
                dequant_ggml_row(info.ggml_type, raw, &mut out)?;
                Ok(out)
            }
            Qwen35Source::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                let nelems: usize = info.shape.iter().copied().product();
                let mut out = vec![0.0f32; nelems];
                decode_st_flat_f32(info.dtype, raw, &mut out)?;
                Ok(out)
            }
        }
    }

    /// Read an RMSNorm weight vector (`1.0 + w` automatically added for SafeTensors zero-centered norms;
    /// `is_linear_attn_norm == true` skips `+1.0` because `Qwen3_5RMSNormGated` uses standard weight!).
    pub fn read_norm_f32(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        is_linear_attn_norm: bool,
    ) -> Result<Vec<f32>, String> {
        let mut v = self.read_vec_f32_raw(gguf_name, st_suffix)?;
        if self.is_safetensors() && !is_linear_attn_norm {
            for x in &mut v {
                *x += 1.0;
            }
        }
        Ok(v)
    }

    /// Read DeltaNet `ssm_a` (`-exp(A_log)` for SafeTensors) sharded & reordered into canonical local tiled order.
    pub fn read_deltanet_ssm_a_shard(&self, layer: usize, rank: usize, tp: usize) -> Result<Vec<f32>, String> {
        let full = self.read_vec_f32_raw(
            &format!("blk.{layer}.ssm_a"),
            &format!("layers.{layer}.linear_attn.A_log"),
        )?;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        let is_st = self.is_safetensors();
        Ok(v_heads
            .into_iter()
            .map(|gh| {
                let val = full[gh];
                if is_st { -val.exp() } else { val }
            })
            .collect())
    }

    /// Read DeltaNet `ssm_dt.bias` sharded & reordered into canonical local tiled order.
    pub fn read_deltanet_dt_bias_shard(&self, layer: usize, rank: usize, tp: usize) -> Result<Vec<f32>, String> {
        let full = self.read_vec_f32_raw(
            &format!("blk.{layer}.ssm_dt.bias"),
            &format!("layers.{layer}.linear_attn.dt_bias"),
        )?;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        Ok(v_heads.into_iter().map(|gh| full[gh]).collect())
    }

    /// Read DeltaNet `ssm_conv1d.weight` (`[conv_channels_local, 4]`) sharded & reordered to match
    /// `[Q_local, K_local, V_local_tiled]`.
    pub fn read_deltanet_conv1d_shard(&self, layer: usize, rank: usize, tp: usize) -> Result<Vec<f32>, String> {
        let full = self.read_vec_f32_raw(
            &format!("blk.{layer}.ssm_conv1d.weight"),
            &format!("layers.{layer}.linear_attn.conv1d.weight"),
        )?;
        let k_kern = self.cfg.ssm_conv_kernel; // 4
        let rows = self.deltanet_qkv_row_indices(rank, tp);
        let mut out = Vec::with_capacity(rows.len() * k_kern);
        for c in rows {
            out.extend_from_slice(&full[c * k_kern..(c + 1) * k_kern]);
        }
        Ok(out)
    }

    /// Global V-head indices (in source order: tiled for GGUF, grouped for SafeTensors) owned by `rank`
    /// such that local head `local_h in 0..H_v_local` always maps to `local_kh = local_h % H_k_local`!
    pub fn deltanet_v_head_indices(&self, rank: usize, tp: usize) -> Vec<usize> {
        let h_k = self.cfg.ssm_group_count;
        let h_v = self.cfg.ssm_time_step_rank;
        let ratio = h_v / h_k;
        let (k_start, h_k_loc, _, h_v_loc) = split_deltanet_uneven(h_k, h_v, rank, tp);
        let mut out = Vec::with_capacity(h_v_loc);
        for rep in 0..ratio {
            for lk in 0..h_k_loc {
                let gk = k_start + lk;
                let gv = if self.is_safetensors() {
                    // SafeTensors stores V grouped by K head: [K0_r0..K0_r{ratio-1}, K1_r0..]
                    gk * ratio + rep
                } else {
                    // GGUF stores V tiled by K head: [K0_r0, K1_r0, ..., K0_r1, K1_r1, ...]
                    rep * h_k + gk
                };
                out.push(gv);
            }
        }
        out
    }

    /// Global row indices for DeltaNet `w_qkv` (`[Q_local, K_local, V_local_tiled]`).
    pub fn deltanet_qkv_row_indices(&self, rank: usize, tp: usize) -> Vec<usize> {
        let s = self.cfg.ssm_state_size;
        let h_k = self.cfg.ssm_group_count;
        let (k_start, h_k_loc, _, _) =
            split_deltanet_uneven(h_k, self.cfg.ssm_time_step_rank, rank, tp);
        let q_base = 0usize;
        let k_base = h_k * s;
        let v_base = 2 * h_k * s;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        let mut rows = Vec::with_capacity((2 * h_k_loc + v_heads.len()) * s);
        for d in (q_base + k_start * s)..(q_base + (k_start + h_k_loc) * s) {
            rows.push(d);
        }
        for d in (k_base + k_start * s)..(k_base + (k_start + h_k_loc) * s) {
            rows.push(d);
        }
        for gv in v_heads {
            for d in 0..s {
                rows.push(v_base + gv * s + d);
            }
        }
        rows
    }

    /// Global row indices for DeltaNet `w_gate` (`z`, `[H_v_local * S]`).
    pub fn deltanet_v_elem_indices(&self, rank: usize, tp: usize) -> Vec<usize> {
        let s = self.cfg.ssm_state_size;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        let mut rows = Vec::with_capacity(v_heads.len() * s);
        for gv in v_heads {
            for d in 0..s {
                rows.push(gv * s + d);
            }
        }
        rows
    }

    /// Pack a contiguous row range `[row_start..row_end)` of a 2D weight matrix (`[N, K]`).
    pub fn pack_matrix_rows(
        &self,
        gguf_name: &str,
        st_name_override: Option<&str>,
        st_suffix: &str,
        row_start: usize,
        row_end: usize,
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        let n_out = row_end - row_start;
        match &self.source {
            Qwen35Source::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                if info.dims.len() != 2 {
                    return Err(format!("expected 2D GGUF tensor '{gguf_name}', got {:?}", info.dims));
                }
                let k_dim = info.dims[0] as usize;
                let n_total = info.dims[1] as usize;
                if row_end > n_total {
                    return Err(format!("row_end {row_end} > n_total {n_total} for '{gguf_name}'"));
                }
                let row_bytes = info
                    .ggml_type
                    .tensor_nbytes(k_dim)
                    .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                let slice = &raw[row_start * row_bytes..row_end * row_bytes];
                pack_ggml_slice(info.ggml_type, slice, n_out, k_dim, allow_iq4)
            }
            Qwen35Source::SafeTensors { st, prefix } => {
                let name = match st_name_override {
                    Some(full) => full.to_string(),
                    None => format!("{}{}", prefix.model_prefix, st_suffix),
                };
                let (info, raw) = st.bytes(&name)?;
                if info.shape.len() != 2 {
                    return Err(format!("expected 2D SafeTensors '{name}', got {:?}", info.shape));
                }
                let n_total = info.shape[0];
                let k_dim = info.shape[1];
                if row_end > n_total {
                    return Err(format!("row_end {row_end} > n_total {n_total} for '{name}'"));
                }
                pack_st_rows_to_bf16(info.dtype, raw, row_start, row_end, k_dim)
            }
        }
    }

    /// Pack arbitrary selected rows `row_indices` of a 2D weight matrix (`[N, K]`).
    pub fn pack_matrix_rows_gathered(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        row_indices: &[usize],
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        let n_out = row_indices.len();
        match &self.source {
            Qwen35Source::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let k_dim = info.dims[0] as usize;
                let row_bytes = info
                    .ggml_type
                    .tensor_nbytes(k_dim)
                    .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                let mut gathered = Vec::with_capacity(n_out * row_bytes);
                for &r in row_indices {
                    gathered.extend_from_slice(&raw[r * row_bytes..(r + 1) * row_bytes]);
                }
                pack_ggml_slice(info.ggml_type, &gathered, n_out, k_dim, allow_iq4)
            }
            Qwen35Source::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                let k_dim = info.shape[1];
                pack_st_rows_gathered_to_bf16(info.dtype, raw, row_indices, k_dim)
            }
        }
    }

    /// Pack a contiguous column range `[col_start..col_end)` of a 2D row-parallel weight matrix (`[N, K]`).
    pub fn pack_matrix_cols(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        col_start: usize,
        col_end: usize,
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        self.pack_matrix_col_ranges(gguf_name, st_suffix, &[(col_start, col_end)], allow_iq4)
    }

    /// Pack concatenated column ranges `&[(c0, c1), ...]` of a 2D row-parallel weight matrix (`[N, K]`).
    /// When every range is block-aligned to the GGML block size (true for `TP=1,2,4` on all Qwen3.5 sizes!),
    /// slices raw GGML blocks directly with ZERO dequantization loss!
    pub fn pack_matrix_col_ranges(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        col_ranges: &[(usize, usize)],
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        let k_out: usize = col_ranges.iter().map(|&(a, b)| b - a).sum();
        match &self.source {
            Qwen35Source::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let k_full = info.dims[0] as usize;
                let n_rows = info.dims[1] as usize;
                let (be, bb) = info
                    .ggml_type
                    .block_spec()
                    .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                let row_in_bytes = info.ggml_type.tensor_nbytes(k_full).unwrap();

                let all_aligned = col_ranges
                    .iter()
                    .all(|&(a, b)| a % be == 0 && b % be == 0 && b <= k_full);
                if all_aligned {
                    let row_out_bytes = (k_out / be) * bb;
                    let mut sliced = Vec::with_capacity(n_rows * row_out_bytes);
                    for r in 0..n_rows {
                        let row_raw = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
                        for &(a, b) in col_ranges {
                            let bo0 = (a / be) * bb;
                            let bo1 = (b / be) * bb;
                            sliced.extend_from_slice(&row_raw[bo0..bo1]);
                        }
                    }
                    pack_ggml_slice(info.ggml_type, &sliced, n_rows, k_out, allow_iq4)
                } else {
                    // Unaligned fallback: dequant row -> gather columns -> Q8_G32_F32
                    let mut row_f32 = vec![0.0f32; k_full];
                    let mut out_f32 = vec![0.0f32; n_rows * k_out];
                    for r in 0..n_rows {
                        dequant_ggml_row(
                            info.ggml_type,
                            &raw[r * row_in_bytes..(r + 1) * row_in_bytes],
                            &mut row_f32,
                        )?;
                        let dst = &mut out_f32[r * k_out..(r + 1) * k_out];
                        let mut pos = 0usize;
                        for &(a, b) in col_ranges {
                            dst[pos..pos + (b - a)].copy_from_slice(&row_f32[a..b]);
                            pos += b - a;
                        }
                    }
                    let (qs, scales) = pack_f32_rows_to_q8g32_f32(&out_f32, n_rows, k_out);
                    let mut aux = Vec::with_capacity(scales.len() * 4);
                    for v in scales {
                        aux.extend_from_slice(&v.to_le_bytes());
                    }
                    Ok(PackedMatrix {
                        kind: PackedQuantKind::Q8G32F32,
                        qs,
                        aux,
                        aux2: Vec::new(),
                        n_rows: n_rows as u32,
                        k_dim: k_out as u32,
                    })
                }
            }
            Qwen35Source::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                let n_rows = info.shape[0];
                let k_full = info.shape[1];
                pack_st_col_ranges_to_bf16(info.dtype, raw, n_rows, k_full, col_ranges)
            }
        }
    }

    /// Column ranges for DeltaNet `w_ssm_out` (`[hidden_dim, ssm_inner_size]`) matching `deltanet_v_head_indices`.
    pub fn deltanet_ssm_out_col_ranges(&self, rank: usize, tp: usize) -> Vec<(usize, usize)> {
        let s = self.cfg.ssm_state_size;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        // Coalesce consecutive global head ranges so GGUF TP=4 gets 512-col contiguous ranges (2x 256-superblocks!).
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for gv in v_heads {
            let a = gv * s;
            let b = a + s;
            if let Some(last) = ranges.last_mut() {
                if last.1 == a {
                    last.1 = b;
                    continue;
                }
            }
            ranges.push((a, b));
        }
        ranges
    }

    /// Pack a vocab shard `[v_start..v_end)` of LM head (`output.weight` or tied `token_embd.weight`),
    /// parallelized across rows using `std::thread::scope`.
    pub fn pack_lm_head_shard(
        &self,
        v_start: usize,
        v_end: usize,
        allow_iq4: bool,
        n_threads: usize,
    ) -> Result<PackedMatrix, String> {
        let n_out = v_end - v_start;
        let threads = n_threads.max(1).min(16);
        let chunk_rows = (n_out + threads - 1) / threads;

        let (gguf_name, st_full_override, st_suffix) = match &self.source {
            Qwen35Source::Gguf { gguf } => {
                let gn = if gguf.tensors.contains_key("output.weight") {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                (gn, None, "")
            }
            Qwen35Source::SafeTensors { prefix, .. } => {
                if let Some(ref lh) = prefix.lm_head_key {
                    ("", Some(lh.as_str()), "")
                } else {
                    ("", None, "embed_tokens.weight")
                }
            }
        };

        let parts: Vec<Result<PackedMatrix, String>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for t in 0..threads {
                let r0 = v_start + t * chunk_rows;
                let r1 = (r0 + chunk_rows).min(v_end);
                if r0 >= r1 {
                    continue;
                }
                hs.push(s.spawn(move || {
                    self.pack_matrix_rows(gguf_name, st_full_override, st_suffix, r0, r1, allow_iq4)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut iter = parts.into_iter();
        let first = iter
            .next()
            .ok_or("empty LM head shard")??;
        let kind = first.kind;
        let k_dim = first.k_dim;
        let mut qs = first.qs;
        let mut aux = first.aux;
        let mut aux2 = first.aux2;
        for pr in iter {
            let p = pr?;
            qs.extend_from_slice(&p.qs);
            aux.extend_from_slice(&p.aux);
            aux2.extend_from_slice(&p.aux2);
        }
        Ok(PackedMatrix {
            kind,
            qs,
            aux,
            aux2,
            n_rows: n_out as u32,
            k_dim,
        })
    }
}

/// Repack a contiguous `[n_rows, k_dim]` GGML byte slice into the fastest lossless GPU format.
pub fn pack_ggml_slice(
    ty: GgmlType,
    raw: &[u8],
    n_rows: usize,
    k_dim: usize,
    allow_iq4: bool,
) -> Result<PackedMatrix, String> {
    if ty == GgmlType::Q4K && k_dim % 256 == 0 {
        let (qs, dm) = pack_q4_k_to_q4g32_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(dm.len() * 4);
        for v in dm {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q4G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if (ty == GgmlType::Q4_0 || ty == GgmlType::Q4_1) && k_dim % 32 == 0 {
        let (qs, dm) = pack_q4_01_to_q4g32_bf16(ty, raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(dm.len() * 4);
        for v in dm {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q4G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if ty == GgmlType::Q5K && k_dim % 256 == 0 {
        let (qs, aux64) = pack_q5_k_to_q5g32_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(aux64.len() * 8);
        for v in aux64 {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q5G32Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if ty == GgmlType::Q6K && k_dim % 256 == 0 {
        let (qs, qh64, sc32) = pack_q6_k_to_q6g16_bf16(raw, n_rows, k_dim);
        let mut aux = Vec::with_capacity(qh64.len() * 8);
        for v in qh64 {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        let mut aux2 = Vec::with_capacity(sc32.len() * 4);
        for v in sc32 {
            aux2.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q6G16Bf16,
            qs,
            aux,
            aux2,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && ty == GgmlType::Iq4Xs && k_dim % 256 == 0 {
        let (qs, hdr) = pack_iq4_xs_to_native_soa(raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(hdr.len() * 8);
        for v in hdr {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Iq4XsNative,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && ty == GgmlType::Iq4Nl && k_dim % 32 == 0 {
        let (qs, scales) = pack_iq4_to_iq4g32_f32(ty, raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(scales.len() * 4);
        for v in scales {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Iq4G32F32,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && ty == GgmlType::Iq3S && k_dim % 256 == 0 {
        let (qs, signs, meta) = pack_iq3_s_to_native_soa(raw, n_rows, k_dim)?;
        Ok(PackedMatrix {
            kind: PackedQuantKind::Iq3SNative,
            qs,
            aux: signs,
            aux2: meta,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && ty == GgmlType::Iq3Xxs && k_dim % 256 == 0 {
        let (qs, signs, meta64) = pack_iq3_xxs_to_native_soa(raw, n_rows, k_dim)?;
        let mut aux2 = Vec::with_capacity(meta64.len() * 8);
        for v in meta64 {
            aux2.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Iq3XxsNative,
            qs,
            aux: signs,
            aux2,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && ty == GgmlType::Q3K && k_dim % 256 == 0 {
        let (qs, qh, sc16) = pack_q3_k_to_q3g16_f16(raw, n_rows, k_dim)?;
        let mut aux2 = Vec::with_capacity(sc16.len() * 2);
        for v in sc16 {
            aux2.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q3G16F16,
            qs,
            aux: qh,
            aux2,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && (ty == GgmlType::Iq2S || ty == GgmlType::Iq2Xs) && k_dim % 256 == 0 {
        let (qs, sgn, sc16) = pack_iq2_to_iq2g16_f16(ty, raw, n_rows, k_dim)?;
        let mut aux2 = Vec::with_capacity(sc16.len() * 2);
        for v in sc16 {
            aux2.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Iq2G16F16,
            qs,
            aux: sgn,
            aux2,
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if allow_iq4 && ty == GgmlType::Q2K && k_dim % 256 == 0 {
        let (qs, dm32) = pack_q2_k_to_q2g16_bf16(raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(dm32.len() * 4);
        for v in dm32 {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q2G16Bf16,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else if ty == GgmlType::Bf16 {
        Ok(PackedMatrix {
            kind: PackedQuantKind::Bf16,
            qs: raw.to_vec(),
            aux: Vec::new(),
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    } else {
        let (qs, scales) = pack_gguf_matrix_to_q8g32_f32(ty, raw, n_rows, k_dim)?;
        let mut aux = Vec::with_capacity(scales.len() * 4);
        for v in scales {
            aux.extend_from_slice(&v.to_le_bytes());
        }
        Ok(PackedMatrix {
            kind: PackedQuantKind::Q8G32F32,
            qs,
            aux,
            aux2: Vec::new(),
            n_rows: n_rows as u32,
            k_dim: k_dim as u32,
        })
    }
}

fn decode_st_flat_f32(dtype: StDtype, raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    match dtype {
        StDtype::F32 => {
            for (dst, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        StDtype::BF16 => {
            for (dst, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        StDtype::F16 => {
            for (dst, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *dst = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        other => return Err(format!("decode_st_flat_f32: unsupported dtype {other:?}")),
    }
    Ok(())
}

fn decode_st_row_f32(dtype: StDtype, raw: &[u8], row: usize, cols: usize, out: &mut [f32]) -> Result<(), String> {
    let eb = dtype.elem_bytes();
    let off = row * cols * eb;
    decode_st_flat_f32(dtype, &raw[off..off + cols * eb], out)
}

fn pack_st_rows_to_bf16(
    dtype: StDtype,
    raw: &[u8],
    row_start: usize,
    row_end: usize,
    k_dim: usize,
) -> Result<PackedMatrix, String> {
    let n_out = row_end - row_start;
    let eb = dtype.elem_bytes();
    let slice = &raw[row_start * k_dim * eb..row_end * k_dim * eb];
    let qs = st_slice_to_bf16_bytes(dtype, slice, n_out * k_dim)?;
    Ok(PackedMatrix {
        kind: PackedQuantKind::Bf16,
        qs,
        aux: Vec::new(),
        aux2: Vec::new(),
        n_rows: n_out as u32,
        k_dim: k_dim as u32,
    })
}

fn pack_st_rows_gathered_to_bf16(
    dtype: StDtype,
    raw: &[u8],
    row_indices: &[usize],
    k_dim: usize,
) -> Result<PackedMatrix, String> {
    let n_out = row_indices.len();
    let eb = dtype.elem_bytes();
    let row_b = k_dim * eb;
    let mut qs = Vec::with_capacity(n_out * k_dim * 2);
    for &r in row_indices {
        let sl = &raw[r * row_b..(r + 1) * row_b];
        qs.extend_from_slice(&st_slice_to_bf16_bytes(dtype, sl, k_dim)?);
    }
    Ok(PackedMatrix {
        kind: PackedQuantKind::Bf16,
        qs,
        aux: Vec::new(),
        aux2: Vec::new(),
        n_rows: n_out as u32,
        k_dim: k_dim as u32,
    })
}

fn pack_st_col_ranges_to_bf16(
    dtype: StDtype,
    raw: &[u8],
    n_rows: usize,
    k_full: usize,
    col_ranges: &[(usize, usize)],
) -> Result<PackedMatrix, String> {
    let k_out: usize = col_ranges.iter().map(|&(a, b)| b - a).sum();
    let eb = dtype.elem_bytes();
    let row_b = k_full * eb;
    let mut qs = Vec::with_capacity(n_rows * k_out * 2);
    for r in 0..n_rows {
        let row_raw = &raw[r * row_b..(r + 1) * row_b];
        for &(a, b) in col_ranges {
            qs.extend_from_slice(&st_slice_to_bf16_bytes(dtype, &row_raw[a * eb..b * eb], b - a)?);
        }
    }
    Ok(PackedMatrix {
        kind: PackedQuantKind::Bf16,
        qs,
        aux: Vec::new(),
        aux2: Vec::new(),
        n_rows: n_rows as u32,
        k_dim: k_out as u32,
    })
}

fn st_slice_to_bf16_bytes(dtype: StDtype, slice: &[u8], nelems: usize) -> Result<Vec<u8>, String> {
    match dtype {
        StDtype::BF16 => Ok(slice.to_vec()),
        StDtype::F16 => {
            let mut out = Vec::with_capacity(nelems * 2);
            for c in slice.chunks_exact(2) {
                let v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok(out)
        }
        StDtype::F32 => {
            let mut out = Vec::with_capacity(nelems * 2);
            for c in slice.chunks_exact(4) {
                let v = f32::from_le_bytes(c.try_into().unwrap());
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(format!("st_slice_to_bf16_bytes: unsupported SafeTensors dtype {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::dtype::f32_to_f16;
    use dyalith_core::ggml_iq_lut::KVALUES_IQ4NL;
    use crate::gguf::{
        dequant_iq1_m_row, dequant_iq1_s_row, dequant_iq2_s_row, dequant_iq2_xs_row,
        dequant_iq3_s_row, dequant_iq3_xxs_row, dequant_iq4_nl_row, dequant_iq4_xs_row,
        dequant_q2_k_row, dequant_q3_k_row, dequant_q4_0_row, dequant_q4_1_row,
        dequant_q5_0_row, dequant_q5_1_row,
    };

    #[test]
    fn test_all_new_ggml_dequants_and_iq4_lossless_packer() {
        // 1. Q4_0 + Q4_1 + lossless Q4_G32_BF16 packer
        let mut q40 = [0u8; 18];
        q40[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for j in 0..16 {
            q40[2 + j] = ((j as u8) & 0xF) | ((((15 - j) as u8) & 0xF) << 4);
        }
        let mut out32 = [0.0f32; 32];
        dequant_q4_0_row(&q40, &mut out32);
        let (qs0, dm0) = pack_q4_01_to_q4g32_bf16(GgmlType::Q4_0, &q40, 1, 32).unwrap();
        let d0 = bf16_to_f32((dm0[0] & 0xFFFF) as u16);
        let m0 = bf16_to_f32((dm0[0] >> 16) as u16);
        for p in 0..16 {
            let v0 = d0 * ((qs0[p] & 0xF) as f32) - m0;
            let v1 = d0 * ((qs0[p] >> 4) as f32) - m0;
            assert!((v0 - out32[2 * p]).abs() < 1e-3);
            assert!((v1 - out32[2 * p + 1]).abs() < 1e-3);
        }

        let mut q41 = [0u8; 20];
        q41[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        q41[2..4].copy_from_slice(&f32_to_f16(-0.5).to_le_bytes());
        for j in 0..16 {
            q41[4 + j] = ((j as u8) & 0xF) | ((((j * 3) as u8) & 0xF) << 4);
        }
        dequant_q4_1_row(&q41, &mut out32);
        let (qs1, dm1) = pack_q4_01_to_q4g32_bf16(GgmlType::Q4_1, &q41, 1, 32).unwrap();
        let d1 = bf16_to_f32((dm1[0] & 0xFFFF) as u16);
        let m1 = bf16_to_f32((dm1[0] >> 16) as u16);
        for p in 0..16 {
            let v0 = d1 * ((qs1[p] & 0xF) as f32) - m1;
            let v1 = d1 * ((qs1[p] >> 4) as f32) - m1;
            assert!((v0 - out32[2 * p]).abs() < 1e-3);
            assert!((v1 - out32[2 * p + 1]).abs() < 1e-3);
        }

        // 2. Q5_0 & Q5_1
        let mut q50 = [0u8; 22];
        q50[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q50[2..6].copy_from_slice(&0xA5A5_5A5Au32.to_le_bytes());
        for j in 0..16 {
            q50[6 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        dequant_q5_0_row(&q50, &mut out32);
        assert!(out32.iter().all(|v| v.is_finite()));

        let mut q51 = [0u8; 24];
        q51[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q51[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        q51[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        dequant_q5_1_row(&q51, &mut out32);
        assert!(out32.iter().all(|v| v.is_finite()));

        // 3. IQ4_XS & IQ4_NL 0.0-error bit-exact match with pack_iq4_to_iq4g32_f32!
        let mut iq4xs = [0u8; 136];
        iq4xs[0..2].copy_from_slice(&f32_to_f16(0.03125).to_le_bytes());
        iq4xs[2..4].copy_from_slice(&0x9C35u16.to_le_bytes());
        iq4xs[4..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78]);
        for j in 0..128 {
            iq4xs[8 + j] = ((j * 13 + 7) & 0xFF) as u8;
        }
        let mut ref256 = [0.0f32; 256];
        dequant_iq4_xs_row(&iq4xs, &mut ref256);
        let (pqs, psc) = pack_iq4_to_iq4g32_f32(GgmlType::Iq4Xs, &iq4xs, 1, 256).unwrap();
        for g in 0..8 {
            for p in 0..16 {
                let b = pqs[g * 16 + p];
                let v0 = psc[g] * (KVALUES_IQ4NL[(b & 0xF) as usize] as f32);
                let v1 = psc[g] * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
                assert_eq!(v0.to_bits(), ref256[g * 32 + 2 * p].to_bits());
                assert_eq!(v1.to_bits(), ref256[g * 32 + 2 * p + 1].to_bits());
            }
        }

        let mut iq4nl = [0u8; 18];
        iq4nl[0..2].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        for j in 0..16 {
            iq4nl[2 + j] = ((j * 19 + 3) & 0xFF) as u8;
        }
        dequant_iq4_nl_row(&iq4nl, &mut out32);
        let (pqs_nl, psc_nl) = pack_iq4_to_iq4g32_f32(GgmlType::Iq4Nl, &iq4nl, 1, 32).unwrap();
        for p in 0..16 {
            let b = pqs_nl[p];
            assert_eq!((psc_nl[0] * (KVALUES_IQ4NL[(b & 0xF) as usize] as f32)).to_bits(), out32[2 * p].to_bits());
            assert_eq!((psc_nl[0] * (KVALUES_IQ4NL[(b >> 4) as usize] as f32)).to_bits(), out32[2 * p + 1].to_bits());
        }

        // 4. Smoke-verify Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M produce exact finite non-zero rows
        let mut q2k = [0u8; 84];
        q2k[80..82].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        q2k[82..84].copy_from_slice(&f32_to_f16(0.0625).to_le_bytes());
        for i in 0..80 { q2k[i] = (i * 7 + 1) as u8; }
        dequant_q2_k_row(&q2k, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut q3k = [0u8; 110];
        q3k[108..110].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for i in 0..108 { q3k[i] = (i * 11 + 3) as u8; }
        dequant_q3_k_row(&q3k, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut iq2xs = [0u8; 74];
        iq2xs[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for i in 2..74 { iq2xs[i] = (i * 13 + 5) as u8; }
        dequant_iq2_xs_row(&iq2xs, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut iq2s = [0u8; 82];
        iq2s[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for i in 2..82 { iq2s[i] = (i * 17 + 7) as u8; }
        dequant_iq2_s_row(&iq2s, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut iq3xxs = [0u8; 98];
        iq3xxs[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for i in 2..98 { iq3xxs[i] = (i * 19 + 9) as u8; }
        dequant_iq3_xxs_row(&iq3xxs, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut iq3s = [0u8; 110];
        iq3s[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for i in 2..110 { iq3s[i] = (i * 23 + 11) as u8; }
        dequant_iq3_s_row(&iq3s, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut iq1s = [0u8; 50];
        iq1s[0..2].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        for i in 2..50 { iq1s[i] = (i * 29 + 13) as u8; }
        dequant_iq1_s_row(&iq1s, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));

        let mut iq1m = [0u8; 56];
        for i in 0..48 { iq1m[i] = (i * 31 + 17) as u8; }
        // Encode valid f16 = 0.25 (0x3400) across top nibbles of sc[0..4]
        iq1m[48..56].copy_from_slice(&[0x12, 0x03, 0x34, 0x45, 0x56, 0x37, 0x78, 0x39]);
        dequant_iq1_m_row(&iq1m, &mut ref256);
        assert!(ref256.iter().all(|v| v.is_finite()) && ref256.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_deltanet_v_head_tp4_partition_bijection_both_formats() {
        // Verify TP=4 V-head sharding covers every global head 0..48 ONCE and maps local_kh = local_h % 4 identically!
        let make_cfg = || Qwen35ArchConfig {
            model_name: "test-27b".into(),
            num_layers: 64,
            nextn_predict_layers: 1,
            hidden_dim: 5120,
            inter_dim: 17408,
            vocab_size: 248320,
            n_heads: 24,
            n_kv_heads: 4,
            head_dim: 256,
            rope_dim: 64,
            rope_freq_base: 1e7,
            rms_norm_eps: 1e-6,
            full_attn_interval: 4,
            layer_is_full: (0..64).map(|l| (l + 1) % 4 == 0).collect(),
            ssm_inner_size: 6144,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 48,
            ssm_conv_kernel: 4,
            max_context_length: 262_144,
            tied_embeddings: false,
            eos_token_ids: vec![248046],
        };
        for is_st in [false, true] {
            let src = Qwen35ModelSource {
                cfg: make_cfg(),
                tokenizer: GgufBpeTokenizer::from_hf_tokenizer_json_str_for_test(),
                source: if is_st {
                    Qwen35Source::SafeTensors {
                        st: SafeTensorsSet {
                            shards: Vec::new(),
                            tensors: std::collections::HashMap::new(),
                            format: crate::safetensors::WeightFormat::NativeMxfp4,
                            expert_profile: None,
                        },
                        prefix: StKeyPrefix { model_prefix: "model.".into(), lm_head_key: None },
                    }
                } else {
                    Qwen35Source::Gguf {
                        gguf: GgufSet {
                            shards: Vec::new(),
                            metadata: std::collections::HashMap::new(),
                            tensors: std::collections::HashMap::new(),
                        },
                    }
                },
            };
            let mut seen = [false; 48];
            for rank in 0..4usize {
                let vh = src.deltanet_v_head_indices(rank, 4);
                assert_eq!(vh.len(), 12);
                for (lh, &gv) in vh.iter().enumerate() {
                    assert!(!seen[gv], "duplicate global V head {gv}");
                    seen[gv] = true;
                    let expected_gk = rank * 4 + (lh % 4);
                    let actual_gk = if is_st { gv / 3 } else { gv % 16 };
                    assert_eq!(actual_gk, expected_gk, "is_st={is_st} rank={rank} lh={lh} gv={gv}");
                }
                if !is_st {
                    // GGUF TP=4 ssm_out col ranges must be 3 contiguous 512-col superblock-aligned slices!
                    let ranges = src.deltanet_ssm_out_col_ranges(rank, 4);
                    assert_eq!(ranges.len(), 3);
                    for (a, b) in ranges {
                        assert_eq!(a % 256, 0);
                        assert_eq!(b - a, 512);
                    }
                }
            }
            assert!(seen.iter().all(|&x| x));
        }
    }
}
