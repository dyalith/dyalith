//! Zero-dependency weight loader for modular **Dense GQA** models (**Qwen3**, **Qwen2.5**,
//! **Llama-3**, **Mistral**) in **GGUF** (single or multi-shard) and **HuggingFace SafeTensors**
//! formats with Megatron-LM Tensor Parallel (`TP = 1..4`) sharding.
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! ## Supported Variants
//! - **Qwen3** (`qwen3`): optional per-head QK-norm (`attn_q_norm` / `attn_k_norm`), NeoX RoPE,
//!   explicit `head_dim`, SwiGLU FFN, tied or untied LM head.
//! - **Qwen2.5 / Qwen2** (`qwen2`): optional QKV bias (`attn_{q,k,v}.bias`), NeoX RoPE,
//!   SwiGLU FFN, tied or untied LM head.
//! - **Llama-3 / Llama-2** (`llama`): interleaved RoPE in GGUF (matching `convert_hf_to_gguf.py`
//!   Q/K permutation) and NeoX RoPE in SafeTensors, optional Llama-3 smooth RoPE scaling,
//!   SwiGLU FFN, tied or untied LM head.
//! - **Mistral** (`mistral`): GQA + SwiGLU FFN, interleaved RoPE in GGUF / NeoX RoPE in SafeTensors.

#![allow(dead_code)]

use std::path::Path;

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use dyalith_core::json::{parse_json, JsonVal};

use crate::gguf::{
    dequant_ggml_row, pack_f32_rows_to_q8g32_f32, GgufBpeTokenizer, GgufSet,
};
use crate::qwen35_loader::{
    pack_ggml_slice, DetectedModelArch, PackedMatrix, PackedQuantKind,
};
use crate::safetensors::{SafeTensorsSet, StDtype};

/// Dense GQA family identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseGqaFamily {
    Qwen3,
    Qwen2,
    Llama,
    Mistral,
}

impl DenseGqaFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
            Self::Qwen2 => "qwen2",
            Self::Llama => "llama",
            Self::Mistral => "mistral",
        }
    }
}

/// Return `true` when `arch` belongs to the modular Dense GQA family.
pub fn is_dense_gqa_arch(arch: &DetectedModelArch) -> bool {
    match arch {
        DetectedModelArch::Other(s) => is_dense_gqa_arch_str(s),
        _ => false,
    }
}

/// Return `true` when an architecture or HuggingFace `model_type` string maps to Dense GQA.
pub fn is_dense_gqa_arch_str(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "qwen3" | "qwen2" | "qwen2_5" | "llama" | "mistral"
    )
}

/// Optional Llama-3 smooth RoPE frequency scaling parameters.
#[derive(Clone, Copy, Debug)]
pub struct Llama3RopeScaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub orig_ctx_len: f32,
}

/// Unified Dense GQA architecture configuration (GGUF and SafeTensors).
#[derive(Clone, Debug)]
pub struct DenseGqaArchConfig {
    pub family: DenseGqaFamily,
    pub model_name: String,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    /// `true` for GGUF `llama`/`mistral` (interleaved `(2j, 2j+1)` pairs);
    /// `false` for NeoX half-split `(j, j + rot_dim/2)` (GGUF `qwen2`/`qwen3` and all HF SafeTensors).
    pub rope_interleaved: bool,
    pub llama3_rope_scaling: Option<Llama3RopeScaling>,
    pub rms_norm_eps: f32,
    pub has_qk_norm: bool,
    pub has_qkv_bias: bool,
    pub tied_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
}

impl DenseGqaArchConfig {
    /// Parse Dense GQA architecture configuration from GGUF metadata and tensor shapes.
    pub fn from_gguf(gguf: &GgufSet) -> Result<Self, String> {
        let arch_raw = gguf.meta_str("general.architecture").unwrap_or("");
        let family = match arch_raw.to_ascii_lowercase().as_str() {
            "qwen3" => DenseGqaFamily::Qwen3,
            "qwen2" => DenseGqaFamily::Qwen2,
            "llama" => DenseGqaFamily::Llama,
            "mistral" => DenseGqaFamily::Mistral,
            other => {
                return Err(format!(
                    "expected Dense GQA GGUF architecture (qwen3/qwen2/llama/mistral), found '{other}'"
                ));
            }
        };
        let p = |k: &str| format!("{arch_raw}.{k}");

        let emb = gguf
            .tensors
            .get("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = emb.dims.get(1).copied().unwrap_or(0) as usize;
        let num_layers = gguf
            .meta_u32(&p("block_count"))
            .ok_or_else(|| format!("missing {}", p("block_count")))? as usize;
        let hidden_dim = gguf
            .meta_u32(&p("embedding_length"))
            .ok_or_else(|| format!("missing {}", p("embedding_length")))? as usize;
        let inter_dim = gguf
            .meta_u32(&p("feed_forward_length"))
            .ok_or_else(|| format!("missing {}", p("feed_forward_length")))? as usize;
        let n_heads = gguf
            .meta_u32(&p("attention.head_count"))
            .ok_or_else(|| format!("missing {}", p("attention.head_count")))? as usize;
        let n_kv_heads = gguf
            .meta_u32(&p("attention.head_count_kv"))
            .unwrap_or(n_heads as u32) as usize;

        // Read explicit head_dim from key_length or infer from attn_q.weight rows / n_heads.
        let inferred_hd = gguf
            .tensors
            .get("blk.0.attn_q.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|rows| (rows as usize) / n_heads.max(1))
            .unwrap_or(hidden_dim / n_heads.max(1));
        let head_dim = gguf
            .meta_u32(&p("attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(inferred_hd);
        let rope_dim = gguf
            .meta_u32(&p("rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let default_theta = match family {
            DenseGqaFamily::Qwen3 | DenseGqaFamily::Qwen2 => 1_000_000.0,
            DenseGqaFamily::Llama => 500_000.0,
            DenseGqaFamily::Mistral => 10_000.0,
        };
        let rope_freq_base = gguf.meta_f32(&p("rope.freq_base")).unwrap_or(default_theta);
        let rms_norm_eps = gguf
            .meta_f32(&p("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);

        let has_qk_norm = gguf.tensors.contains_key("blk.0.attn_q_norm.weight")
            && gguf.tensors.contains_key("blk.0.attn_k_norm.weight");
        let has_qkv_bias = gguf.tensors.contains_key("blk.0.attn_q.bias")
            && gguf.tensors.contains_key("blk.0.attn_k.bias")
            && gguf.tensors.contains_key("blk.0.attn_v.bias");
        let rope_interleaved = matches!(family, DenseGqaFamily::Llama | DenseGqaFamily::Mistral);
        let tied_embeddings = !gguf.tensors.contains_key("output.weight");

        let model_name = gguf
            .meta_str("general.name")
            .or_else(|| gguf.meta_str("general.basename"))
            .unwrap_or(family.as_str())
            .to_string();

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = gguf.meta_u32("tokenizer.ggml.eos_token_id") {
            eos_token_ids.push(eos);
        }

        let cfg = Self {
            family,
            model_name,
            num_layers,
            hidden_dim,
            inter_dim,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rope_interleaved,
            llama3_rope_scaling: None,
            rms_norm_eps,
            has_qk_norm,
            has_qkv_bias,
            tied_embeddings,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse Dense GQA architecture configuration from HuggingFace `config.json` + SafeTensors index.
    pub fn from_hf_config_json(
        config_path: &Path,
        st: &SafeTensorsSet,
        prefix: &StDensePrefix,
    ) -> Result<Self, String> {
        let bytes = std::fs::read(config_path)
            .map_err(|e| format!("read {}: {e}", config_path.display()))?;
        let root = parse_json(&bytes)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let mt = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let family = match mt.as_str() {
            "qwen3" => DenseGqaFamily::Qwen3,
            "qwen2" | "qwen2_5" => DenseGqaFamily::Qwen2,
            "llama" => DenseGqaFamily::Llama,
            "mistral" => DenseGqaFamily::Mistral,
            other => {
                return Err(format!(
                    "expected Dense GQA model_type (qwen3/qwen2/llama/mistral), found '{other}'"
                ));
            }
        };

        let num_layers = tc
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing num_hidden_layers")? as usize;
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
            .unwrap_or((hidden_dim / n_heads.max(1)) as u64) as usize;
        let partial_rotary = tc
            .get("partial_rotary_factor")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let rope_dim = ((head_dim as f64) * partial_rotary).round() as usize;
        let rope_freq_base = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(match family {
                DenseGqaFamily::Qwen3 | DenseGqaFamily::Qwen2 => 1_000_000.0,
                DenseGqaFamily::Llama => 500_000.0,
                DenseGqaFamily::Mistral => 10_000.0,
            }) as f32;
        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;

        let llama3_rope_scaling = tc.get("rope_scaling").and_then(|rs| {
            let rt = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(|v| v.as_str())?;
            if rt != "llama3" {
                return None;
            }
            Some(Llama3RopeScaling {
                factor: rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(8.0) as f32,
                low_freq_factor: rs
                    .get("low_freq_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32,
                high_freq_factor: rs
                    .get("high_freq_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(4.0) as f32,
                orig_ctx_len: rs
                    .get("original_max_position_embeddings")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(8192.0) as f32,
            })
        });

        let p = &prefix.model_prefix;
        let has_qk_norm = st
            .tensors
            .contains_key(&format!("{p}layers.0.self_attn.q_norm.weight"))
            && st
                .tensors
                .contains_key(&format!("{p}layers.0.self_attn.k_norm.weight"));
        let has_qkv_bias = st
            .tensors
            .contains_key(&format!("{p}layers.0.self_attn.q_proj.bias"))
            && st
                .tensors
                .contains_key(&format!("{p}layers.0.self_attn.k_proj.bias"))
            && st
                .tensors
                .contains_key(&format!("{p}layers.0.self_attn.v_proj.bias"));

        let tied_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(json_bool)
            .unwrap_or(prefix.lm_head_key.is_none())
            || prefix.lm_head_key.is_none();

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

        let model_name = config_path
            .parent()
            .and_then(|d| d.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or(family.as_str())
            .to_string();

        let cfg = Self {
            family,
            model_name,
            num_layers,
            hidden_dim,
            inter_dim,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rope_interleaved: false, // HuggingFace SafeTensors always uses NeoX half-split RoPE.
            llama3_rope_scaling,
            rms_norm_eps,
            has_qk_norm,
            has_qkv_bias,
            tied_embeddings,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 || self.hidden_dim == 0 || self.inter_dim == 0 || self.vocab_size == 0
        {
            return Err("invalid zero Dense GQA dimensions".to_string());
        }
        if self.hidden_dim % 32 != 0 {
            return Err(format!(
                "hidden_dim {} must be divisible by 32",
                self.hidden_dim
            ));
        }
        if !matches!(self.head_dim, 64 | 128 | 256) {
            return Err(format!(
                "head_dim {} unsupported (supported: 64, 128, 256)",
                self.head_dim
            ));
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim || self.rope_dim % 2 != 0 {
            return Err(format!(
                "invalid rope_dim={} for head_dim={}",
                self.rope_dim, self.head_dim
            ));
        }
        if self.n_heads == 0 || self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return Err(format!(
                "invalid GQA heads: n_heads={} not divisible by n_kv_heads={}",
                self.n_heads, self.n_kv_heads
            ));
        }
        Ok(())
    }

    /// Return `true` when Tensor Parallel degree `tp` evenly divides Q/KV/FFN shards.
    pub fn supports_tp(&self, tp: usize) -> bool {
        if tp == 0 {
            return false;
        }
        if self.n_heads % tp != 0 {
            return false;
        }
        if !(self.n_kv_heads >= tp && self.n_kv_heads % tp == 0 || tp % self.n_kv_heads == 0) {
            return false;
        }
        if self.inter_dim % tp != 0 || (self.inter_dim / tp) % 32 != 0 {
            return false;
        }
        true
    }
}

fn json_bool(v: &JsonVal) -> Option<bool> {
    match v {
        JsonVal::Bool(b) => Some(*b),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct StDensePrefix {
    pub model_prefix: String,
    pub lm_head_key: Option<String>,
}

fn detect_st_dense_prefix(st: &SafeTensorsSet) -> Result<StDensePrefix, String> {
    for (mp, lh) in [
        ("model.", "lm_head.weight"),
        ("language_model.model.", "language_model.lm_head.weight"),
        ("", "lm_head.weight"),
    ] {
        if st
            .tensors
            .contains_key(&format!("{mp}layers.0.input_layernorm.weight"))
        {
            let lm_head_key = if st.tensors.contains_key(lh) {
                Some(lh.to_string())
            } else if st.tensors.contains_key("lm_head.weight") {
                Some("lm_head.weight".to_string())
            } else {
                None
            };
            return Ok(StDensePrefix {
                model_prefix: mp.to_string(),
                lm_head_key,
            });
        }
    }
    Err("SafeTensors directory does not contain layers.0.input_layernorm.weight".to_string())
}

pub enum DenseGqaSource {
    Gguf {
        gguf: GgufSet,
    },
    SafeTensors {
        st: SafeTensorsSet,
        prefix: StDensePrefix,
    },
}

/// Loaded Dense GQA model bundle (config + tokenizer + zero-copy weight source).
pub struct DenseGqaModelSource {
    pub cfg: DenseGqaArchConfig,
    pub tokenizer: GgufBpeTokenizer,
    pub source: DenseGqaSource,
}

impl DenseGqaModelSource {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let add_chat_eos = |cfg: &mut DenseGqaArchConfig, tok: &GgufBpeTokenizer| {
            for sp in [
                "<|im_end|>",
                "<|endoftext|>",
                "<|eot_id|>",
                "<|end_of_text|>",
                "</s>",
            ] {
                if let Some(id) = tok.piece_id(sp) {
                    if !cfg.eos_token_ids.contains(&id) {
                        cfg.eos_token_ids.push(id);
                    }
                }
            }
        };
        if p.is_file() {
            let gguf = GgufSet::open_split_or_single(p)?;
            let mut cfg = DenseGqaArchConfig::from_gguf(&gguf)?;
            let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
            add_chat_eos(&mut cfg, &tokenizer);
            return Ok(Self {
                cfg,
                tokenizer,
                source: DenseGqaSource::Gguf { gguf },
            });
        }
        if !p.is_dir() {
            return Err(format!("Dense GQA model path not found: {}", p.display()));
        }
        let has_st = std::fs::read_dir(p)
            .map_err(|e| format!("read_dir({}): {e}", p.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .any(|x| x.extension().and_then(|s| s.to_str()) == Some("safetensors"));
        if has_st && p.join("config.json").exists() {
            let st = SafeTensorsSet::open_dir(p)?;
            let prefix = detect_st_dense_prefix(&st)?;
            let mut cfg =
                DenseGqaArchConfig::from_hf_config_json(&p.join("config.json"), &st, &prefix)?;
            let tok_path = p.join("tokenizer.json");
            let eos = cfg.eos_token_ids.first().copied();
            let tokenizer = GgufBpeTokenizer::from_hf_tokenizer_json(&tok_path, eos)?;
            add_chat_eos(&mut cfg, &tokenizer);
            return Ok(Self {
                cfg,
                tokenizer,
                source: DenseGqaSource::SafeTensors { st, prefix },
            });
        }
        let gguf = GgufSet::open_dir_model(p)?;
        let mut cfg = DenseGqaArchConfig::from_gguf(&gguf)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        add_chat_eos(&mut cfg, &tokenizer);
        Ok(Self {
            cfg,
            tokenizer,
            source: DenseGqaSource::Gguf { gguf },
        })
    }

    pub fn is_safetensors(&self) -> bool {
        matches!(self.source, DenseGqaSource::SafeTensors { .. })
    }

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
            DenseGqaSource::Gguf { gguf } => {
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
            DenseGqaSource::SafeTensors { st, prefix } => {
                let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                let (info, raw) = st.bytes(&name)?;
                decode_st_row_f32(info.dtype, raw, tid, h, out)
            }
        }
    }

    /// Read a 1D FP32 vector (RMSNorm weight or QKV bias), slicing `[start..end)` if `slice` is `Some`.
    pub fn read_vec_f32(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        slice: Option<(usize, usize)>,
    ) -> Result<Vec<f32>, String> {
        let full = match &self.source {
            DenseGqaSource::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let n: usize = info.dims.iter().copied().fold(1u64, |a, b| a * b) as usize;
                let mut out = vec![0.0f32; n];
                dequant_ggml_row(info.ggml_type, raw, &mut out)?;
                out
            }
            DenseGqaSource::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                let n: usize = info.shape.iter().copied().product();
                let mut out = vec![0.0f32; n];
                decode_st_flat_f32(info.dtype, raw, &mut out)?;
                out
            }
        };
        match slice {
            Some((a, b)) => {
                if b > full.len() || a > b {
                    return Err(format!(
                        "slice [{a}..{b}) OOB for vector len {} ({gguf_name}/{st_suffix})",
                        full.len()
                    ));
                }
                Ok(full[a..b].to_vec())
            }
            None => Ok(full),
        }
    }

    /// Pack a contiguous row range `[row_start..row_end)` of a 2D weight matrix `[N, K]`.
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
            DenseGqaSource::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let k_dim = info.dims[0] as usize;
                let n_total = info.dims[1] as usize;
                if row_end > n_total {
                    return Err(format!(
                        "row_end {row_end} > n_total {n_total} for '{gguf_name}'"
                    ));
                }
                let row_bytes = info
                    .ggml_type
                    .tensor_nbytes(k_dim)
                    .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                let sl = &raw[row_start * row_bytes..row_end * row_bytes];
                pack_ggml_slice(info.ggml_type, sl, n_out, k_dim, allow_iq4)
            }
            DenseGqaSource::SafeTensors { st, prefix } => {
                let name = match st_name_override {
                    Some(full) => full.to_string(),
                    None => format!("{}{}", prefix.model_prefix, st_suffix),
                };
                let (info, raw) = st.bytes(&name)?;
                let n_total = info.shape[0];
                let k_dim = info.shape[1];
                if row_end > n_total {
                    return Err(format!(
                        "row_end {row_end} > n_total {n_total} for '{name}'"
                    ));
                }
                pack_st_rows_to_bf16(info.dtype, raw, row_start, row_end, k_dim)
            }
        }
    }

    /// Pack a contiguous column range `[col_start..col_end)` of a 2D row-parallel matrix `[N, K]`.
    pub fn pack_matrix_cols(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        col_start: usize,
        col_end: usize,
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        let k_out = col_end - col_start;
        match &self.source {
            DenseGqaSource::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let k_full = info.dims[0] as usize;
                let n_rows = info.dims[1] as usize;
                let (be, bb) = info
                    .ggml_type
                    .block_spec()
                    .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                let row_in_bytes = info.ggml_type.tensor_nbytes(k_full).unwrap();
                if col_start % be == 0 && col_end % be == 0 && col_end <= k_full {
                    let bo0 = (col_start / be) * bb;
                    let bo1 = (col_end / be) * bb;
                    let mut sliced = Vec::with_capacity(n_rows * (bo1 - bo0));
                    for r in 0..n_rows {
                        let rr = &raw[r * row_in_bytes..(r + 1) * row_in_bytes];
                        sliced.extend_from_slice(&rr[bo0..bo1]);
                    }
                    pack_ggml_slice(info.ggml_type, &sliced, n_rows, k_out, allow_iq4)
                } else {
                    let mut row_f32 = vec![0.0f32; k_full];
                    let mut out_f32 = vec![0.0f32; n_rows * k_out];
                    for r in 0..n_rows {
                        dequant_ggml_row(
                            info.ggml_type,
                            &raw[r * row_in_bytes..(r + 1) * row_in_bytes],
                            &mut row_f32,
                        )?;
                        out_f32[r * k_out..(r + 1) * k_out]
                            .copy_from_slice(&row_f32[col_start..col_end]);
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
            DenseGqaSource::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                pack_st_cols_to_bf16(
                    info.dtype,
                    raw,
                    info.shape[0],
                    info.shape[1],
                    col_start,
                    col_end,
                )
            }
        }
    }

    /// Pack vocab shard `[v_start..v_end)` of LM head (`output.weight` or tied embeddings) in parallel.
    pub fn pack_lm_head_shard(
        &self,
        v_start: usize,
        v_end: usize,
        allow_iq4: bool,
        n_threads: usize,
    ) -> Result<PackedMatrix, String> {
        let n_out = v_end - v_start;
        let threads = n_threads.clamp(1, 16);
        let chunk_rows = (n_out + threads - 1) / threads;

        let (gguf_name, st_override, st_suffix) = match &self.source {
            DenseGqaSource::Gguf { gguf } => {
                let gn = if gguf.tensors.contains_key("output.weight") {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                (gn, None, "")
            }
            DenseGqaSource::SafeTensors { prefix, .. } => {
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
                    self.pack_matrix_rows(gguf_name, st_override, st_suffix, r0, r1, allow_iq4)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut iter = parts.into_iter();
        let first = iter.next().ok_or("empty LM head shard")??;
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

fn decode_st_row_f32(
    dtype: StDtype,
    raw: &[u8],
    row: usize,
    cols: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let eb = dtype.elem_bytes();
    let off = row * cols * eb;
    decode_st_flat_f32(dtype, &raw[off..off + cols * eb], out)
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
        other => Err(format!("st_slice_to_bf16_bytes: unsupported dtype {other:?}")),
    }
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

fn pack_st_cols_to_bf16(
    dtype: StDtype,
    raw: &[u8],
    n_rows: usize,
    k_full: usize,
    col_start: usize,
    col_end: usize,
) -> Result<PackedMatrix, String> {
    let k_out = col_end - col_start;
    let eb = dtype.elem_bytes();
    let row_b = k_full * eb;
    let mut qs = Vec::with_capacity(n_rows * k_out * 2);
    for r in 0..n_rows {
        let rr = &raw[r * row_b..(r + 1) * row_b];
        qs.extend_from_slice(&st_slice_to_bf16_bytes(
            dtype,
            &rr[col_start * eb..col_end * eb],
            k_out,
        )?);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(buf, v);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn build_synthetic_gguf(
        arch: &str,
        with_qk_norm: bool,
        with_qkv_bias: bool,
        tied: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());

        let mut tensors: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
            ("token_embd.weight", vec![128, 32], GgmlType::F32, vec![0u8; 128 * 32 * 4]),
            ("blk.0.attn_q.weight", vec![128, 256], GgmlType::F32, vec![0u8; 128 * 256 * 4]),
            ("blk.0.attn_k.weight", vec![128, 128], GgmlType::F32, vec![0u8; 128 * 128 * 4]),
            ("blk.0.attn_v.weight", vec![128, 128], GgmlType::F32, vec![0u8; 128 * 128 * 4]),
        ];
        if with_qk_norm {
            tensors.push(("blk.0.attn_q_norm.weight", vec![64], GgmlType::F32, vec![0u8; 64 * 4]));
            tensors.push(("blk.0.attn_k_norm.weight", vec![64], GgmlType::F32, vec![0u8; 64 * 4]));
        }
        if with_qkv_bias {
            tensors.push(("blk.0.attn_q.bias", vec![256], GgmlType::F32, vec![0u8; 256 * 4]));
            tensors.push(("blk.0.attn_k.bias", vec![128], GgmlType::F32, vec![0u8; 128 * 4]));
            tensors.push(("blk.0.attn_v.bias", vec![128], GgmlType::F32, vec![0u8; 128 * 4]));
        }
        if !tied {
            tensors.push(("output.weight", vec![128, 32], GgmlType::F32, vec![0u8; 128 * 32 * 4]));
        }

        let kv_count = 9u64;
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        let p = |k: &str| format!("{arch}.{k}");
        write_kv_str(&mut buf, "general.architecture", arch);
        write_kv_u32(&mut buf, &p("block_count"), 2);
        write_kv_u32(&mut buf, &p("embedding_length"), 128);
        write_kv_u32(&mut buf, &p("feed_forward_length"), 256);
        write_kv_u32(&mut buf, &p("attention.head_count"), 4);
        write_kv_u32(&mut buf, &p("attention.head_count_kv"), 2);
        write_kv_u32(&mut buf, &p("attention.key_length"), 64);
        write_kv_f32(&mut buf, &p("rope.freq_base"), 1_000_000.0);
        write_kv_f32(&mut buf, &p("attention.layer_norm_rms_epsilon"), 1e-6);

        let mut data = Vec::new();
        for (name, dims, gt, payload) in &tensors {
            let off = (data.len() + 31) & !31;
            data.resize(off, 0);
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(*gt as u32).to_le_bytes());
            buf.extend_from_slice(&(off as u64).to_le_bytes());
            data.extend_from_slice(payload);
        }
        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned, 0);
        buf.extend_from_slice(&data);
        buf
    }

    #[test]
    fn test_dense_gqa_gguf_config_qwen3_qwen25_llama3_variants() {
        let dir = std::env::temp_dir().join(format!("dyalith_dense_gqa_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Qwen3: QK-norm = true, QKV bias = false, NeoX RoPE, tied embeddings
        let q3_path = dir.join("qwen3.gguf");
        std::fs::write(&q3_path, build_synthetic_gguf("qwen3", true, false, true)).unwrap();
        let g_q3 = GgufSet::open_file(&q3_path).unwrap();
        let c_q3 = DenseGqaArchConfig::from_gguf(&g_q3).unwrap();
        assert_eq!(c_q3.family, DenseGqaFamily::Qwen3);
        assert!(c_q3.has_qk_norm);
        assert!(!c_q3.has_qkv_bias);
        assert!(!c_q3.rope_interleaved);
        assert!(c_q3.tied_embeddings);
        assert_eq!(c_q3.head_dim, 64);
        assert!(c_q3.supports_tp(1) && c_q3.supports_tp(2) && c_q3.supports_tp(4));

        // 2. Qwen2.5: QK-norm = false, QKV bias = true, NeoX RoPE, untied embeddings
        let q2_path = dir.join("qwen2.gguf");
        std::fs::write(&q2_path, build_synthetic_gguf("qwen2", false, true, false)).unwrap();
        let g_q2 = GgufSet::open_file(&q2_path).unwrap();
        let c_q2 = DenseGqaArchConfig::from_gguf(&g_q2).unwrap();
        assert_eq!(c_q2.family, DenseGqaFamily::Qwen2);
        assert!(!c_q2.has_qk_norm);
        assert!(c_q2.has_qkv_bias);
        assert!(!c_q2.rope_interleaved);
        assert!(!c_q2.tied_embeddings);

        // 3. Llama-3 GGUF: interleaved RoPE = true, QK-norm = false, QKV bias = false
        let l3_path = dir.join("llama3.gguf");
        std::fs::write(&l3_path, build_synthetic_gguf("llama", false, false, false)).unwrap();
        let g_l3 = GgufSet::open_file(&l3_path).unwrap();
        let c_l3 = DenseGqaArchConfig::from_gguf(&g_l3).unwrap();
        assert_eq!(c_l3.family, DenseGqaFamily::Llama);
        assert!(!c_l3.has_qk_norm);
        assert!(!c_l3.has_qkv_bias);
        assert!(c_l3.rope_interleaved);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
