//! Zero-dependency weight loader for **Qwen3.5-MoE**, **Qwen4Exp** (`Qwen4-35B-A3B`), and
//! **Qwen3-MoE** models in **GGUF** (single-file or multi-shard) and **HuggingFace SafeTensors**
//! formats, with exact Megatron-LM Tensor Parallel (`TP = 1..4`) sharding.
//!
//! ## License
//! Licensed under `MIT-NoClaude-OpenAI-1.0` (see repository `LICENSE`).
//!
//! ## Technical Sources
//! - **Qwen3.5-MoE / Qwen3.6-35B-A3B** (`qwen35moe` GGUF and `qwen3_5_moe` SafeTensors):
//!   plain pre-norm residual, 3:1 Gated DeltaNet (`SiLU` output gate) + Full Gated GQA,
//!   routed MoE (`256` experts, `top_k = 8`, softmax + renorm), and sigmoid-gated shared expert.
//! - **Qwen4Exp** (`qwen4exp` GGUF, e.g., `Qwen4-35B-A3B-Q8_0` and `Swift-Qwen4-35B-A3B`):
//!   Hyper-Connections (`hc = 4`, `hc_lr = 256`), 3:1 Gated DeltaNet (`sigmoid` output gate) +
//!   Full Gated GQA, layer-1 Per-Layer Embedding (PLE) 16-head n-gram lookup, fused or split
//!   projection tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), routed MoE,
//!   and sigmoid-gated shared expert (verified against Strata `strata-native` and real GGUF shards).
//! - **Megatron-LM** (Shoeybi et al., `arXiv:1909.08053`, 2019): column-parallel `gate`/`up` and
//!   row-parallel `down` sharding over `expert_ffn_dim / tp` and `shared_expert_ffn_dim / tp`,
//!   which requires one AllReduce per MoE block across all ranks.
//! - **GGML quantization formats**: `Q8_0 -> Q8_G32_F32`, `Q4_K`/`Q4_0`/`Q4_1 -> Q4_G32_BF16`,
//!   `Q5_K -> Q5_G32_BF16`, `Q6_K -> Q6_G16_BF16`, `IQ4_XS`/`IQ4_NL -> IQ4_G32_F32`, and
//!   SafeTensors `BF16`/`F16`/`F32 -> BF16`.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use dyalith_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use dyalith_core::json::{parse_json, JsonVal};
use dyalith_core::sharding::{
    can_shard_gqa_uneven, split_deltanet_uneven, split_ffn_uneven,
};

use crate::gguf::{
    dequant_ggml_row, pack_f32_rows_to_q8g32_f32, GgufBpeTokenizer, GgufSet,
};
use crate::qwen35_loader::{
    pack_ggml_slice, DetectedModelArch, PackedMatrix, PackedQuantKind,
};
use crate::safetensors::{SafeTensorsSet, StDtype};

/// Sub-family variant handled by the modular Qwen3.5-MoE / Qwen4Exp loader and engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen35MoeArchKind {
    /// Standard Qwen3.5-MoE / Qwen3.6-35B-A3B (`qwen35moe` / `qwen3_5_moe`):
    /// plain pre-norm residual, GDN with `SiLU(z)` gate, Full Gated GQA, routed MoE + gated shared expert.
    Qwen35Moe,
    /// Qwen4Exp (`qwen4exp` / `qwen4*`):
    /// Hyper-Connections (`hc >= 1`), GDN with `sigmoid(z)` gate, optional layer-1 PLE n-gram table,
    /// Full Gated GQA, routed MoE + gated shared expert.
    Qwen4Exp,
    /// Pure-GQA Qwen3-MoE (`qwen3moe` / `qwen3_moe`):
    /// plain pre-norm residual, all layers Full GQA with QK-norm, routed MoE, optional shared expert.
    Qwen3Moe,
}

/// Return `true` when `arch` belongs to the `qwen35moe` / `qwen4exp` / `qwen3moe` family.
pub fn is_qwen35moe_arch(arch: &DetectedModelArch) -> bool {
    match arch {
        DetectedModelArch::Qwen35Moe | DetectedModelArch::Qwen4Exp => true,
        DetectedModelArch::Other(s) => is_qwen35moe_arch_str(s),
        _ => false,
    }
}

/// Return `true` when an architecture or HuggingFace `model_type` string maps to this loader.
pub fn is_qwen35moe_arch_str(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "qwen35moe"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen3moe"
            | "qwen3_moe"
            | "qwen4exp"
            | "qwen4"
            | "qwen4_moe"
            | "qwen4_text"
    )
}

/// Per-Layer Embedding (PLE) 16-head n-gram lookup configuration for `qwen4exp`.
#[derive(Clone, Debug)]
pub struct Qwen4PleConfig {
    /// Trunk layer indices that execute the PLE residual update (for `Qwen4-35B-A3B`: `[1]`).
    pub layers: Vec<usize>,
    /// Maximum n-gram order (`3` -> 8 bigram heads + 8 trigram heads = 16 heads).
    pub ngram_size: usize,
    /// Number of hash heads per n-gram order (`8`).
    pub heads_per_ngram: usize,
    /// Causal dilated convolution kernel width (`4`, dilation `3`, history `9`).
    pub conv_kernel: usize,
    /// Per-head embedding width (`128` for `Qwen4-35B-A3B`, `160` for `Flash-Next`).
    pub head_dim: usize,
    /// EOS / boundary token ID used to cut n-gram context windows.
    pub eos_token_id: i32,
    /// 64-bit hash multipliers (length `ngram_size`).
    pub multipliers: Vec<u64>,
    /// Per-head vocabulary prime sizes (length `(ngram_size - 1) * heads_per_ngram`).
    pub head_vocab_sizes: Vec<u64>,
    /// Per-head row offsets inside `per_layer_token_embd.weight`.
    pub head_offsets: Vec<u64>,
}

impl Qwen4PleConfig {
    #[inline]
    pub fn total_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    #[inline]
    pub fn emb_dim(&self) -> usize {
        self.total_heads() * self.head_dim
    }

    /// Compute the exact 64-bit XOR n-gram table row indices for one token.
    ///
    /// Matches `llama.cpp` `qwen4exp.cpp` and Strata `src/kernels/ngram.cpp::ngram_rows`:
    /// `prev_oldest_first` holds the `ngram_size - 1` predecessors oldest-first (`-1` when absent).
    /// Context cuts when a predecessor is `< 0` or equals `eos_token_id`.
    pub fn compute_ngram_rows(&self, token_id: u32, prev_oldest_first: &[i32]) -> Vec<u32> {
        let n_max = self.ngram_size;
        let n_prev = n_max.saturating_sub(1);
        let mut ctx = vec![0i64; n_max];
        ctx[0] = token_id as i64;
        let mut cut = false;
        for s in 1..n_max {
            let t = if cut || prev_oldest_first.len() < n_prev {
                -1
            } else {
                prev_oldest_first[n_prev - s]
            };
            cut = cut || t < 0 || t == self.eos_token_id;
            ctx[s] = if cut { self.eos_token_id as i64 } else { t as i64 };
        }
        let n_heads = self.total_heads();
        let mut rows = vec![0u32; n_heads];
        for n in 2..=n_max {
            let mut mixed = (ctx[0] as u64).wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(self.multipliers[j]);
            }
            let base = (n - 2) * self.heads_per_ngram;
            for g in 0..self.heads_per_ngram {
                let h = base + g;
                let row = (mixed % self.head_vocab_sizes[h]).wrapping_add(self.head_offsets[h]);
                rows[h] = row as u32;
            }
        }
        rows
    }
}

/// Packed GPU-ready 3D bank for all `num_experts` experts of one projection (`gate`, `up`, or `down`).
///
/// Each expert `e` occupies `[e * stride .. (e + 1) * stride)` in `qs`, `aux`, and `aux2`
/// so GPU kernels index any active expert in one `IMAD.WIDE` instruction.
pub struct PackedExpertBank {
    pub kind: PackedQuantKind,
    pub qs: Vec<u8>,
    pub aux: Vec<u8>,
    pub aux2: Vec<u8>,
    pub num_experts: u32,
    pub n_rows: u32,
    pub k_dim: u32,
    pub qs_expert_stride: u32,
    pub aux_expert_stride: u32,
    pub aux2_expert_stride: u32,
}

/// Extracted Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE hyperparameters (unified across GGUF and SafeTensors).
#[derive(Clone, Debug)]
pub struct Qwen35MoeArchConfig {
    pub arch_kind: Qwen35MoeArchKind,
    pub model_name: String,
    pub num_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub full_attn_interval: usize,
    pub layer_is_full: Vec<bool>,
    pub has_attn_gate: bool,
    pub has_qk_norm: bool,
    pub ssm_inner_size: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_conv_kernel: usize,
    /// `true` for `qwen4exp` (`rms_norm(o) * sigmoid(z)`), `false` for `qwen35moe` (`rms_norm(o) * silu(z)`).
    pub gdn_gate_is_sigmoid: bool,
    pub num_experts: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub expert_ffn_dim: usize,
    pub shared_expert_ffn_dim: usize,
    pub has_shared_expert: bool,
    pub has_shared_expert_gate: bool,
    /// Hyper-Connections stream count (`0` for plain pre-norm `qwen35moe`; `4` for `qwen4exp`).
    pub hc_count: usize,
    /// Hyper-Connections bottleneck width (`0` for `qwen35moe`; `256` for `Qwen4-35B-A3B`).
    pub hc_low_rank: usize,
    /// Optional layer-1 Per-Layer Embedding configuration (`qwen4exp`).
    pub ple: Option<Qwen4PleConfig>,
    /// True when SafeTensors RMSNorm weights use zero-centered `(1.0 + w)` encoding.
    pub st_zero_centered_norms: bool,
    pub tied_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
}

impl Qwen35MoeArchConfig {
    /// Parse architecture configuration from a loaded GGUF file or multi-shard set.
    pub fn from_gguf(gguf: &GgufSet) -> Result<Self, String> {
        let arch_raw = gguf.meta_str("general.architecture").unwrap_or("");
        let arch_lower = arch_raw.to_ascii_lowercase();
        let arch_kind = match arch_lower.as_str() {
            "qwen35moe" => Qwen35MoeArchKind::Qwen35Moe,
            "qwen4exp" => Qwen35MoeArchKind::Qwen4Exp,
            "qwen3moe" => Qwen35MoeArchKind::Qwen3Moe,
            other => {
                return Err(format!(
                    "expected GGUF architecture 'qwen35moe', 'qwen4exp', or 'qwen3moe', found '{other}'"
                ));
            }
        };
        let p = |k: &str| format!("{arch_raw}.{k}");

        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .ok_or("missing token_embd.weight")?;
        let vocab_size = emb_info.dims.get(1).copied().unwrap_or(0) as usize;
        let total_blocks = gguf
            .meta_u32(&p("block_count"))
            .ok_or_else(|| format!("missing {}", p("block_count")))? as usize;
        let nextn = gguf.meta_u32(&p("nextn_predict_layers")).unwrap_or(0) as usize;
        let num_layers = total_blocks.saturating_sub(nextn);
        if num_layers == 0 {
            return Err(format!(
                "invalid layer count: block_count={total_blocks}, nextn={nextn}"
            ));
        }

        let hidden_dim = gguf
            .meta_u32(&p("embedding_length"))
            .ok_or_else(|| format!("missing {}", p("embedding_length")))? as usize;
        let n_heads = gguf
            .meta_u32(&p("attention.head_count"))
            .ok_or_else(|| format!("missing {}", p("attention.head_count")))? as usize;
        let n_kv_heads = gguf
            .meta_u32(&p("attention.head_count_kv"))
            .ok_or_else(|| format!("missing {}", p("attention.head_count_kv")))? as usize;
        let default_hd = (hidden_dim / n_heads.max(1)).max(64) as u32;
        let head_dim = gguf
            .meta_u32(&p("attention.key_length"))
            .unwrap_or(if arch_kind == Qwen35MoeArchKind::Qwen3Moe {
                default_hd
            } else {
                256
            }) as usize;
        let rope_dim = gguf
            .meta_u32(&p("rope.dimension_count"))
            .unwrap_or(if arch_kind == Qwen35MoeArchKind::Qwen3Moe {
                head_dim as u32
            } else {
                64
            }) as usize;
        let rope_freq_base = gguf.meta_f32(&p("rope.freq_base")).unwrap_or(10_000_000.0);
        let rms_norm_eps = gguf
            .meta_f32(&p("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);

        let full_attn_interval = gguf
            .meta_u32(&p("full_attention_interval"))
            .unwrap_or(if arch_kind == Qwen35MoeArchKind::Qwen3Moe { 1 } else { 4 })
            .max(1) as usize;

        let recurrent_arr = gguf.read_bool_array(&p("attention.recurrent_layers")).ok();
        let mut layer_is_full = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let has_full = gguf.tensors.contains_key(&format!("blk.{l}.attn_q.weight"));
            let has_lin = gguf.tensors.contains_key(&format!("blk.{l}.attn_qkv.weight"))
                || gguf.tensors.contains_key(&format!("blk.{l}.attn_qkv_gate.weight"));
            let is_full = if arch_kind == Qwen35MoeArchKind::Qwen3Moe {
                true
            } else if has_full && !has_lin {
                true
            } else if has_lin && !has_full {
                false
            } else if let Some(ref rec) = recurrent_arr {
                rec.get(l).map(|&is_rec| !is_rec).unwrap_or((l + 1) % full_attn_interval == 0)
            } else {
                (l + 1) % full_attn_interval == 0
            };
            layer_is_full.push(is_full);
        }

        // Detect whether full-attention layers carry fused Q+Gate (`attn_q` has `2 * n_heads * head_dim` rows).
        let first_full_layer = layer_is_full.iter().position(|&f| f);
        let has_attn_gate = if let Some(fl) = first_full_layer {
            gguf.tensors
                .get(&format!("blk.{fl}.attn_q.weight"))
                .and_then(|t| t.dims.get(1).copied())
                .map(|rows| rows as usize == 2 * n_heads * head_dim)
                .unwrap_or(arch_kind != Qwen35MoeArchKind::Qwen3Moe)
        } else {
            false
        };
        let has_qk_norm = if let Some(fl) = first_full_layer {
            gguf.tensors.contains_key(&format!("blk.{fl}.attn_q_norm.weight"))
                && gguf.tensors.contains_key(&format!("blk.{fl}.attn_k_norm.weight"))
        } else {
            true
        };

        let has_deltanet = layer_is_full.iter().any(|&f| !f);
        let (ssm_state_size, ssm_group_count, ssm_time_step_rank, ssm_inner_size, ssm_conv_kernel) =
            if has_deltanet {
                let s = gguf.meta_u32(&p("ssm.state_size")).unwrap_or(128) as usize;
                let hk = gguf.meta_u32(&p("ssm.group_count")).unwrap_or(16) as usize;
                let hv = gguf.meta_u32(&p("ssm.time_step_rank")).unwrap_or(32) as usize;
                let inner = gguf
                    .meta_u32(&p("ssm.inner_size"))
                    .unwrap_or((hv * s) as u32) as usize;
                let conv = gguf.meta_u32(&p("ssm.conv_kernel")).unwrap_or(4) as usize;
                (s, hk, hv, inner, conv)
            } else {
                (0, 0, 0, 0, 0)
            };

        let num_experts = gguf
            .meta_u32(&p("expert_count"))
            .ok_or_else(|| format!("missing {}", p("expert_count")))? as usize;
        let top_k = gguf
            .meta_u32(&p("expert_used_count"))
            .ok_or_else(|| format!("missing {}", p("expert_used_count")))? as usize;
        let norm_topk_prob = gguf.meta_bool(&p("expert_weights_norm")).unwrap_or(true);
        let expert_ffn_dim = gguf
            .meta_u32(&p("expert_feed_forward_length"))
            .ok_or_else(|| format!("missing {}", p("expert_feed_forward_length")))? as usize;

        let has_shared_expert = gguf.tensors.contains_key("blk.0.ffn_gate_shexp.weight")
            && gguf.tensors.contains_key("blk.0.ffn_up_shexp.weight")
            && gguf.tensors.contains_key("blk.0.ffn_down_shexp.weight");
        let shared_expert_ffn_dim = if has_shared_expert {
            gguf.meta_u32(&p("expert_shared_feed_forward_length"))
                .map(|v| v as usize)
                .or_else(|| {
                    gguf.tensors
                        .get("blk.0.ffn_gate_shexp.weight")
                        .and_then(|t| t.dims.get(1).copied())
                        .map(|v| v as usize)
                })
                .unwrap_or(expert_ffn_dim)
        } else {
            0
        };
        let has_shared_expert_gate =
            has_shared_expert && gguf.tensors.contains_key("blk.0.ffn_gate_inp_shexp.weight");

        let hc_count = if arch_kind == Qwen35MoeArchKind::Qwen4Exp {
            gguf.meta_u32(&p("hyper_connection.count")).unwrap_or(0) as usize
        } else {
            0
        };
        let hc_low_rank = if hc_count > 0 {
            gguf.meta_u32(&p("hyper_connection.low_rank")).unwrap_or(256) as usize
        } else {
            0
        };

        // Parse optional Qwen4Exp PLE configuration if metadata AND table tensor are present.
        let ple = if arch_kind == Qwen35MoeArchKind::Qwen4Exp {
            parse_gguf_ple_config(gguf, &arch_raw)
        } else {
            None
        };

        let tied_embeddings = !gguf.tensors.contains_key("output.weight");
        let model_name = gguf
            .meta_str("general.name")
            .or_else(|| gguf.meta_str("general.basename"))
            .unwrap_or(match arch_kind {
                Qwen35MoeArchKind::Qwen35Moe => "Qwen3.5-MoE",
                Qwen35MoeArchKind::Qwen4Exp => "Qwen4-MoE",
                Qwen35MoeArchKind::Qwen3Moe => "Qwen3-MoE",
            })
            .to_string();

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = gguf.meta_u32("tokenizer.ggml.eos_token_id") {
            eos_token_ids.push(eos);
        }

        let cfg = Self {
            arch_kind,
            model_name,
            num_layers,
            nextn_predict_layers: nextn,
            hidden_dim,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            full_attn_interval,
            layer_is_full,
            has_attn_gate,
            has_qk_norm,
            ssm_inner_size,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_conv_kernel,
            gdn_gate_is_sigmoid: arch_kind == Qwen35MoeArchKind::Qwen4Exp,
            num_experts,
            top_k,
            norm_topk_prob,
            expert_ffn_dim,
            shared_expert_ffn_dim,
            has_shared_expert,
            has_shared_expert_gate,
            hc_count,
            hc_low_rank,
            ple,
            st_zero_centered_norms: false,
            tied_embeddings,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse architecture configuration from HuggingFace `config.json` + SafeTensors index.
    pub fn from_hf_config_json(
        config_path: &Path,
        st: &SafeTensorsSet,
        prefix: &StMoeKeyPrefix,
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
        let arch_kind = match mt.as_str() {
            "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen35moe" => Qwen35MoeArchKind::Qwen35Moe,
            "qwen3_moe" | "qwen3moe" => Qwen35MoeArchKind::Qwen3Moe,
            "qwen4" | "qwen4_moe" | "qwen4exp" | "qwen4_text" => Qwen35MoeArchKind::Qwen4Exp,
            other => {
                return Err(format!(
                    "expected SafeTensors model_type qwen3_5_moe/qwen3_moe/qwen4*, got '{other}'"
                ));
            }
        };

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

        let rope_params = tc.get("rope_parameters");
        let default_partial = if arch_kind == Qwen35MoeArchKind::Qwen3Moe { 1.0 } else { 0.25 };
        let partial_rotary = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .or_else(|| tc.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(default_partial);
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
            .unwrap_or(if arch_kind == Qwen35MoeArchKind::Qwen3Moe { 1 } else { 4 })
            .max(1) as usize;

        let layer_is_full: Vec<bool> = if arch_kind == Qwen35MoeArchKind::Qwen3Moe {
            vec![true; num_layers]
        } else if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            arr.iter()
                .take(num_layers)
                .map(|v| v.as_str() == Some("full_attention"))
                .collect()
        } else {
            (0..num_layers)
                .map(|l| (l + 1) % full_attn_interval == 0)
                .collect()
        };

        let first_full = layer_is_full.iter().position(|&f| f);
        let has_attn_gate = if let Some(fl) = first_full {
            let qk = format!("{}layers.{fl}.self_attn.q_proj.weight", prefix.model_prefix);
            st.tensors
                .get(&qk)
                .and_then(|t| t.shape.first().copied())
                .map(|rows| rows == 2 * n_heads * head_dim)
                .unwrap_or(arch_kind != Qwen35MoeArchKind::Qwen3Moe)
        } else {
            false
        };
        let has_qk_norm = if let Some(fl) = first_full {
            let qnk = format!("{}layers.{fl}.self_attn.q_norm.weight", prefix.model_prefix);
            let knk = format!("{}layers.{fl}.self_attn.k_norm.weight", prefix.model_prefix);
            st.tensors.contains_key(&qnk) && st.tensors.contains_key(&knk)
        } else {
            true
        };

        let has_deltanet = layer_is_full.iter().any(|&f| !f);
        let (ssm_state_size, ssm_group_count, ssm_time_step_rank, ssm_inner_size, ssm_conv_kernel) =
            if has_deltanet {
                let s = tc
                    .get("linear_key_head_dim")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(128) as usize;
                let sv = tc
                    .get("linear_value_head_dim")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(s as u64) as usize;
                let hk = tc
                    .get("linear_num_key_heads")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16) as usize;
                let hv = tc
                    .get("linear_num_value_heads")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(32) as usize;
                let conv = tc
                    .get("linear_conv_kernel_dim")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4) as usize;
                (s, hk, hv, hv * sv, conv)
            } else {
                (0, 0, 0, 0, 0)
            };

        let num_experts = tc
            .get("num_experts")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing num_experts")? as usize;
        let top_k = tc
            .get("num_experts_per_tok")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing num_experts_per_tok")? as usize;
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .and_then(json_bool)
            .unwrap_or(true);
        let expert_ffn_dim = tc
            .get("moe_intermediate_size")
            .and_then(|v| v.as_u64())
            .ok_or("config.json missing moe_intermediate_size")? as usize;

        let shared_gate_key = format!("{}layers.0.mlp.shared_expert.gate_proj.weight", prefix.model_prefix);
        let has_shared_expert = st.tensors.contains_key(&shared_gate_key)
            || tc
                .get("shared_expert_intermediate_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                > 0;
        let shared_expert_ffn_dim = if has_shared_expert {
            tc.get("shared_expert_intermediate_size")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .or_else(|| st.tensors.get(&shared_gate_key).and_then(|t| t.shape.first().copied()))
                .unwrap_or(expert_ffn_dim)
        } else {
            0
        };
        let has_shared_expert_gate = has_shared_expert
            && st
                .tensors
                .contains_key(&format!("{}layers.0.mlp.shared_expert_gate.weight", prefix.model_prefix));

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
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("Qwen3.5-MoE-SafeTensors")
            .to_string();

        let cfg = Self {
            arch_kind,
            model_name,
            num_layers,
            nextn_predict_layers: nextn,
            hidden_dim,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            full_attn_interval,
            layer_is_full,
            has_attn_gate,
            has_qk_norm,
            ssm_inner_size,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_conv_kernel,
            gdn_gate_is_sigmoid: arch_kind == Qwen35MoeArchKind::Qwen4Exp,
            num_experts,
            top_k,
            norm_topk_prob,
            expert_ffn_dim,
            shared_expert_ffn_dim,
            has_shared_expert,
            has_shared_expert_gate,
            hc_count: 0,
            hc_low_rank: 0,
            ple: None,
            st_zero_centered_norms: arch_kind != Qwen35MoeArchKind::Qwen3Moe,
            tied_embeddings,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate geometry invariants required by the GPU kernels.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 || self.hidden_dim == 0 || self.vocab_size == 0 {
            return Err("invalid zero model dimensions".to_string());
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
        if self.num_experts == 0 || self.num_experts > 512 {
            return Err(format!(
                "num_experts {} must be in 1..=512",
                self.num_experts
            ));
        }
        if self.top_k == 0 || self.top_k > 16 || self.top_k > self.num_experts {
            return Err(format!(
                "top_k {} must be in 1..=min(16, num_experts={})",
                self.top_k, self.num_experts
            ));
        }
        if self.expert_ffn_dim == 0 || self.expert_ffn_dim % 32 != 0 {
            return Err(format!(
                "expert_ffn_dim {} must be a positive multiple of 32",
                self.expert_ffn_dim
            ));
        }
        if self.has_shared_expert
            && (self.shared_expert_ffn_dim == 0 || self.shared_expert_ffn_dim % 32 != 0)
        {
            return Err(format!(
                "shared_expert_ffn_dim {} must be a positive multiple of 32",
                self.shared_expert_ffn_dim
            ));
        }
        if self.has_deltanet() {
            if self.ssm_state_size != 128 || self.ssm_conv_kernel != 4 {
                return Err(format!(
                    "DeltaNet kernels require ssm_state_size=128 and conv_kernel=4, got {}, {}",
                    self.ssm_state_size, self.ssm_conv_kernel
                ));
            }
            if self.ssm_group_count == 0
                || self.ssm_time_step_rank == 0
                || self.ssm_time_step_rank % self.ssm_group_count != 0
            {
                return Err(format!(
                    "invalid DeltaNet head counts: H_v={} not divisible by H_k={}",
                    self.ssm_time_step_rank, self.ssm_group_count
                ));
            }
            if self.ssm_inner_size != self.ssm_time_step_rank * self.ssm_state_size {
                return Err(format!(
                    "ssm_inner_size {} != H_v({}) * S({})",
                    self.ssm_inner_size, self.ssm_time_step_rank, self.ssm_state_size
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn has_deltanet(&self) -> bool {
        self.layer_is_full.iter().any(|&f| !f)
    }

    #[inline]
    pub fn has_hyper_connections(&self) -> bool {
        self.hc_count > 0 && self.hc_low_rank > 0
    }

    #[inline]
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_dim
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

    /// Check whether Tensor Parallel degree `tp` supports exact (even or uneven 32-aligned) sharding.
    pub fn supports_tp(&self, tp: usize) -> bool {
        if tp == 0 {
            return false;
        }
        if !can_shard_gqa_uneven(self.n_heads, self.n_kv_heads, tp) {
            return false;
        }
        if self.expert_ffn_dim % 32 != 0 || self.expert_ffn_dim / 32 < tp {
            return false;
        }
        if self.has_shared_expert
            && (self.shared_expert_ffn_dim % 32 != 0 || self.shared_expert_ffn_dim / 32 < tp)
        {
            return false;
        }
        if self.has_deltanet()
            && (self.ssm_group_count < tp || self.ssm_time_step_rank % self.ssm_group_count != 0)
        {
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

fn parse_gguf_ple_config(gguf: &GgufSet, arch_raw: &str) -> Option<Qwen4PleConfig> {
    let p = |k: &str| format!("{arch_raw}.{k}");
    let layers_u64 = gguf.read_u64_array(&p("ple.layers")).ok()?;
    if layers_u64.is_empty() {
        return None;
    }
    let layers: Vec<usize> = layers_u64.into_iter().map(|v| v as usize).collect();
    // Require the PLE table tensor and layer-1 weights to be present.
    if !gguf.tensors.contains_key("per_layer_token_embd.weight") {
        return None;
    }
    for &l in &layers {
        if !gguf.tensors.contains_key(&format!("blk.{l}.ple_key.weight"))
            || !gguf.tensors.contains_key(&format!("blk.{l}.ple_value.weight"))
            || !gguf.tensors.contains_key(&format!("blk.{l}.ple_conv1d.weight"))
        {
            return None;
        }
    }
    let ngram_size = gguf.meta_u32(&p("ple.ngram_size")).unwrap_or(3) as usize;
    let heads_per_ngram = gguf.meta_u32(&p("ple.heads_per_ngram")).unwrap_or(8) as usize;
    let conv_kernel = gguf.meta_u32(&p("ple.conv_kernel")).unwrap_or(4) as usize;
    let head_dim = gguf
        .meta_u32(&p("embedding_length_per_layer_input"))
        .unwrap_or(128) as usize;
    let eos_token_id = gguf.meta_u32(&p("ple.eos_token_id")).unwrap_or(248044) as i32;
    let multipliers = gguf.read_u64_array(&p("ple.layer_multipliers")).ok()?;
    let head_vocab_sizes = gguf.read_u64_array(&p("ple.head_vocab_sizes")).ok()?;
    let head_offsets = gguf.read_u64_array(&p("ple.head_offsets")).ok()?;
    let expected_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    if multipliers.len() < ngram_size
        || head_vocab_sizes.len() < expected_heads
        || head_offsets.len() < expected_heads
    {
        return None;
    }
    Some(Qwen4PleConfig {
        layers,
        ngram_size,
        heads_per_ngram,
        conv_kernel,
        head_dim,
        eos_token_id,
        multipliers,
        head_vocab_sizes,
        head_offsets,
    })
}

/// SafeTensors key prefix and expert storage format resolved from the shard index.
#[derive(Clone, Debug)]
pub struct StMoeKeyPrefix {
    pub model_prefix: String,
    pub lm_head_key: Option<String>,
    /// True when experts are stored as fused 3D `layers.{l}.mlp.experts.gate_up_proj` + `down_proj`.
    pub packed_3d_experts: bool,
}

fn detect_st_moe_prefix(st: &SafeTensorsSet) -> Result<StMoeKeyPrefix, String> {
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
            let packed_3d_experts =
                st.tensors.contains_key(&format!("{mp}layers.0.mlp.experts.gate_up_proj"));
            return Ok(StMoeKeyPrefix {
                model_prefix: mp.to_string(),
                lm_head_key,
                packed_3d_experts,
            });
        }
    }
    Err("SafeTensors directory does not contain layer 0 input_layernorm.weight".to_string())
}

/// Unified Qwen3.5-MoE / Qwen4Exp weight source backed by GGUF or SafeTensors.
pub enum Qwen35MoeSource {
    Gguf {
        gguf: GgufSet,
    },
    SafeTensors {
        st: SafeTensorsSet,
        prefix: StMoeKeyPrefix,
    },
}

/// Loaded Qwen3.5-MoE / Qwen4Exp model bundle (config + tokenizer + zero-copy weight source).
pub struct Qwen35MoeModelSource {
    pub cfg: Qwen35MoeArchConfig,
    pub tokenizer: GgufBpeTokenizer,
    pub source: Qwen35MoeSource,
}

impl Qwen35MoeModelSource {
    /// Open a `.gguf` file (including automatic multi-shard sibling discovery for `-00001-of-NNNNN.gguf`),
    /// a directory of `.gguf` shards, or a HuggingFace SafeTensors directory.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let add_chat_eos = |cfg: &mut Qwen35MoeArchConfig, tok: &GgufBpeTokenizer| {
            for sp in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = tok.piece_id(sp) {
                    if !cfg.eos_token_ids.contains(&id) {
                        cfg.eos_token_ids.push(id);
                    }
                }
            }
        };
        if p.is_file() {
            let gguf = GgufSet::open_split_or_single(p)?;
            let mut cfg = Qwen35MoeArchConfig::from_gguf(&gguf)?;
            let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
            add_chat_eos(&mut cfg, &tokenizer);
            return Ok(Self {
                cfg,
                tokenizer,
                source: Qwen35MoeSource::Gguf { gguf },
            });
        }
        if !p.is_dir() {
            return Err(format!("Qwen3.5-MoE model path not found: {}", p.display()));
        }
        let has_st = std::fs::read_dir(p)
            .map_err(|e| format!("read_dir({}): {e}", p.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .any(|x| x.extension().and_then(|s| s.to_str()) == Some("safetensors"));
        if has_st && p.join("config.json").exists() {
            let st = SafeTensorsSet::open_dir(p)?;
            let prefix = detect_st_moe_prefix(&st)?;
            let mut cfg =
                Qwen35MoeArchConfig::from_hf_config_json(&p.join("config.json"), &st, &prefix)?;
            let tok_path = p.join("tokenizer.json");
            let eos = cfg.eos_token_ids.first().copied();
            let tokenizer = GgufBpeTokenizer::from_hf_tokenizer_json(&tok_path, eos)?;
            add_chat_eos(&mut cfg, &tokenizer);
            return Ok(Self {
                cfg,
                tokenizer,
                source: Qwen35MoeSource::SafeTensors { st, prefix },
            });
        }
        let gguf = GgufSet::open_dir_model(p)?;
        let mut cfg = Qwen35MoeArchConfig::from_gguf(&gguf)?;
        let tokenizer = GgufBpeTokenizer::from_gguf(&gguf)?;
        add_chat_eos(&mut cfg, &tokenizer);
        Ok(Self {
            cfg,
            tokenizer,
            source: Qwen35MoeSource::Gguf { gguf },
        })
    }

    pub fn is_safetensors(&self) -> bool {
        matches!(self.source, Qwen35MoeSource::SafeTensors { .. })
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
            Qwen35MoeSource::Gguf { gguf } => {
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
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let name = format!("{}embed_tokens.weight", prefix.model_prefix);
                let (info, raw) = st.bytes(&name)?;
                decode_st_row_f32(info.dtype, raw, tid, h, out)
            }
        }
    }

    /// Gather and dequantize the 16 PLE n-gram rows for one token (`qwen4exp`) into `out` (`[total_heads * head_dim]`).
    pub fn read_ple_token_embedding(
        &self,
        token_id: u32,
        prev_oldest_first: &[i32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let ple = self
            .cfg
            .ple
            .as_ref()
            .ok_or("read_ple_token_embedding called without PLE config")?;
        if out.len() != ple.emb_dim() {
            return Err(format!(
                "PLE output length {} != expected {}",
                out.len(),
                ple.emb_dim()
            ));
        }
        let rows = ple.compute_ngram_rows(token_id, prev_oldest_first);
        let Qwen35MoeSource::Gguf { gguf } = &self.source else {
            return Err("PLE table lookup is only supported for GGUF sources".to_string());
        };
        let (info, raw) = gguf.bytes("per_layer_token_embd.weight")?;
        let hd = ple.head_dim;
        let row_bytes = info
            .ggml_type
            .tensor_nbytes(hd)
            .ok_or("unsupported per_layer_token_embd type")?;
        let total_rows = info.dims.get(1).copied().unwrap_or(0) as usize;
        for (h_idx, &row_id) in rows.iter().enumerate() {
            let r = row_id as usize;
            if r >= total_rows {
                return Err(format!(
                    "PLE row {r} out of bounds for table rows {total_rows}"
                ));
            }
            dequant_ggml_row(
                info.ggml_type,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut out[h_idx * hd..(h_idx + 1) * hd],
            )?;
        }
        Ok(())
    }

    fn read_vec_f32_raw(&self, gguf_name: &str, st_suffix: &str) -> Result<Vec<f32>, String> {
        match &self.source {
            Qwen35MoeSource::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                let nelems: usize = info.dims.iter().copied().fold(1u64, |a, b| a * b) as usize;
                let mut out = vec![0.0f32; nelems];
                dequant_ggml_row(info.ggml_type, raw, &mut out)?;
                Ok(out)
            }
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                let nelems: usize = info.shape.iter().copied().product();
                let mut out = vec![0.0f32; nelems];
                decode_st_flat_f32(info.dtype, raw, &mut out)?;
                Ok(out)
            }
        }
    }

    /// Read an RMSNorm weight vector, applying SafeTensors zero-centered `(1.0 + w)` folding
    /// when `self.cfg.st_zero_centered_norms && !is_standard_norm`.
    pub fn read_norm_f32(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        is_standard_norm: bool,
    ) -> Result<Vec<f32>, String> {
        let mut v = self.read_vec_f32_raw(gguf_name, st_suffix)?;
        if self.is_safetensors() && self.cfg.st_zero_centered_norms && !is_standard_norm {
            for x in &mut v {
                *x += 1.0;
            }
        }
        Ok(v)
    }

    /// Read the MoE router weight matrix `[num_experts, hidden_dim]` in exact FP32.
    /// Keeping router weights in exact FP32 preserves bit-faithful top-k expert selection.
    pub fn read_router_weights_f32(&self, layer: usize) -> Result<Vec<f32>, String> {
        let gguf_name = format!("blk.{layer}.ffn_gate_inp.weight");
        let st_suffix = format!("layers.{layer}.mlp.gate.weight");
        let out = self.read_vec_f32_raw(&gguf_name, &st_suffix)?;
        let want = self.cfg.num_experts * self.cfg.hidden_dim;
        if out.len() != want {
            return Err(format!(
                "layer {layer} router weight len {} != num_experts({}) * hidden({})",
                out.len(),
                self.cfg.num_experts,
                self.cfg.hidden_dim
            ));
        }
        Ok(out)
    }

    /// Read the shared expert scalar sigmoid gate vector `[hidden_dim]` in exact FP32.
    pub fn read_shared_expert_gate_f32(&self, layer: usize) -> Result<Vec<f32>, String> {
        let gguf_name = format!("blk.{layer}.ffn_gate_inp_shexp.weight");
        let st_suffix = format!("layers.{layer}.mlp.shared_expert_gate.weight");
        let out = self.read_vec_f32_raw(&gguf_name, &st_suffix)?;
        if out.len() != self.cfg.hidden_dim {
            return Err(format!(
                "layer {layer} shared expert gate len {} != hidden_dim({})",
                out.len(),
                self.cfg.hidden_dim
            ));
        }
        Ok(out)
    }

    /// Read DeltaNet `ssm_a` (`-exp(A_log)` for SafeTensors) sharded into canonical local tiled order.
    pub fn read_deltanet_ssm_a_shard(
        &self,
        layer: usize,
        rank: usize,
        tp: usize,
    ) -> Result<Vec<f32>, String> {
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

    /// Read DeltaNet `ssm_dt.bias` sharded into canonical local tiled order.
    pub fn read_deltanet_dt_bias_shard(
        &self,
        layer: usize,
        rank: usize,
        tp: usize,
    ) -> Result<Vec<f32>, String> {
        let full = self.read_vec_f32_raw(
            &format!("blk.{layer}.ssm_dt.bias"),
            &format!("layers.{layer}.linear_attn.dt_bias"),
        )?;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        Ok(v_heads.into_iter().map(|gh| full[gh]).collect())
    }

    /// Read DeltaNet `ssm_conv1d.weight` (`[conv_channels_local, 4]`) sharded to match local QKV order.
    pub fn read_deltanet_conv1d_shard(
        &self,
        layer: usize,
        rank: usize,
        tp: usize,
    ) -> Result<Vec<f32>, String> {
        let full = self.read_vec_f32_raw(
            &format!("blk.{layer}.ssm_conv1d.weight"),
            &format!("layers.{layer}.linear_attn.conv1d.weight"),
        )?;
        let k_kern = self.cfg.ssm_conv_kernel;
        let rows = self.deltanet_qkv_row_indices(rank, tp);
        let mut out = Vec::with_capacity(rows.len() * k_kern);
        for c in rows {
            out.extend_from_slice(&full[c * k_kern..(c + 1) * k_kern]);
        }
        Ok(out)
    }

    /// Global V-head indices owned by `rank` so `local_kh = local_h % H_k_local`.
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
                    gk * ratio + rep
                } else {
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

    /// Column ranges for DeltaNet `w_ssm_out` (`[hidden_dim, ssm_inner_size]`).
    pub fn deltanet_ssm_out_col_ranges(&self, rank: usize, tp: usize) -> Vec<(usize, usize)> {
        let s = self.cfg.ssm_state_size;
        let v_heads = self.deltanet_v_head_indices(rank, tp);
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

    /// Pack DeltaNet `w_qkv` and `w_gate`, supporting both split GGUF tensors (`attn_qkv` + `attn_gate`)
    /// and fused `qwen4exp` tensors (`attn_qkv_gate` = `[qkv (0..conv_channels), gate (conv_channels..)]`).
    pub fn pack_deltanet_qkv_and_gate(
        &self,
        layer: usize,
        rank: usize,
        tp: usize,
        allow_iq4: bool,
    ) -> Result<(PackedMatrix, PackedMatrix), String> {
        let qkv_rows = self.deltanet_qkv_row_indices(rank, tp);
        let gate_rows = self.deltanet_v_elem_indices(rank, tp);
        if let Qwen35MoeSource::Gguf { gguf } = &self.source {
            let fused_name = format!("blk.{layer}.attn_qkv_gate.weight");
            if gguf.tensors.contains_key(&fused_name) {
                let conv_ch = self.cfg.conv_channels();
                let w_qkv = self.pack_gguf_rows_gathered(gguf, &fused_name, &qkv_rows, allow_iq4)?;
                let shifted_gate: Vec<usize> = gate_rows.iter().map(|&r| conv_ch + r).collect();
                let w_gate =
                    self.pack_gguf_rows_gathered(gguf, &fused_name, &shifted_gate, allow_iq4)?;
                return Ok((w_qkv, w_gate));
            }
        }
        let w_qkv = self.pack_matrix_rows_gathered(
            &format!("blk.{layer}.attn_qkv.weight"),
            &format!("layers.{layer}.linear_attn.in_proj_qkv.weight"),
            &qkv_rows,
            allow_iq4,
        )?;
        let w_gate = self.pack_matrix_rows_gathered(
            &format!("blk.{layer}.attn_gate.weight"),
            &format!("layers.{layer}.linear_attn.in_proj_z.weight"),
            &gate_rows,
            allow_iq4,
        )?;
        Ok((w_qkv, w_gate))
    }

    /// Pack DeltaNet `w_alpha` and `w_beta`, supporting both split GGUF tensors (`ssm_alpha` + `ssm_beta`)
    /// and fused `qwen4exp` tensors (`ssm_beta_alpha` = `[beta (0..H_v), alpha (H_v..2*H_v)]`).
    pub fn pack_deltanet_alpha_and_beta(
        &self,
        layer: usize,
        rank: usize,
        tp: usize,
        allow_iq4: bool,
    ) -> Result<(PackedMatrix, PackedMatrix), String> {
        let v_heads = self.deltanet_v_head_indices(rank, tp);
        if let Qwen35MoeSource::Gguf { gguf } = &self.source {
            let fused_name = format!("blk.{layer}.ssm_beta_alpha.weight");
            if gguf.tensors.contains_key(&fused_name) {
                let hv = self.cfg.ssm_time_step_rank;
                let w_beta = self.pack_gguf_rows_gathered(gguf, &fused_name, &v_heads, allow_iq4)?;
                let shifted_alpha: Vec<usize> = v_heads.iter().map(|&r| hv + r).collect();
                let w_alpha =
                    self.pack_gguf_rows_gathered(gguf, &fused_name, &shifted_alpha, allow_iq4)?;
                return Ok((w_alpha, w_beta));
            }
        }
        let w_alpha = self.pack_matrix_rows_gathered(
            &format!("blk.{layer}.ssm_alpha.weight"),
            &format!("layers.{layer}.linear_attn.in_proj_a.weight"),
            &v_heads,
            allow_iq4,
        )?;
        let w_beta = self.pack_matrix_rows_gathered(
            &format!("blk.{layer}.ssm_beta.weight"),
            &format!("layers.{layer}.linear_attn.in_proj_b.weight"),
            &v_heads,
            allow_iq4,
        )?;
        Ok((w_alpha, w_beta))
    }

    /// Pack `qwen4exp` Hyper-Connection `(down, inject)` matrices for `kind` in `{"attn", "ffn"}`,
    /// supporting both fused `hc_{kind}_down_inject.weight` and split `hc_{kind}_down` + `hc_{kind}_inject`.
    pub fn pack_hc_down_and_inject(
        &self,
        layer: usize,
        kind: &str,
        allow_iq4: bool,
    ) -> Result<(PackedMatrix, PackedMatrix), String> {
        let Qwen35MoeSource::Gguf { gguf } = &self.source else {
            return Err("Hyper-Connections are currently supported for GGUF sources".to_string());
        };
        let lr = self.cfg.hc_low_rank;
        let hc = self.cfg.hc_count;
        let fused_name = format!("blk.{layer}.hc_{kind}_down_inject.weight");
        if gguf.tensors.contains_key(&fused_name) {
            let down = self.pack_matrix_rows(&fused_name, None, "", 0, lr, allow_iq4)?;
            let inject = self.pack_matrix_rows(&fused_name, None, "", lr, lr + hc, allow_iq4)?;
            return Ok((down, inject));
        }
        let down = self.pack_matrix_rows(
            &format!("blk.{layer}.hc_{kind}_down.weight"),
            None,
            "",
            0,
            lr,
            allow_iq4,
        )?;
        let inject = self.pack_matrix_rows(
            &format!("blk.{layer}.hc_{kind}_inject.weight"),
            None,
            "",
            0,
            hc,
            allow_iq4,
        )?;
        Ok((down, inject))
    }

    /// Pack all `num_experts` experts of a 3D MoE tensor for `rank` of `tp`:
    /// - `which == "gate"` or `"up"`: slices rows `[rank * inter_local .. (rank + 1) * inter_local)` of `[FF, H]`.
    /// - `which == "down"`: slices columns `[rank * inter_local .. (rank + 1) * inter_local)` of `[H, FF]`.
    pub fn pack_expert_bank(
        &self,
        layer: usize,
        which: &str,
        rank: usize,
        tp: usize,
        allow_iq4: bool,
    ) -> Result<PackedExpertBank, String> {
        let n_exp = self.cfg.num_experts;
        let h = self.cfg.hidden_dim;
        let ff = self.cfg.expert_ffn_dim;
        let (start, ff_local) = split_ffn_uneven(ff, rank, tp);
        let end = start + ff_local;

        match &self.source {
            Qwen35MoeSource::Gguf { gguf } => {
                let tensor_name = match which {
                    "gate" => format!("blk.{layer}.ffn_gate_exps.weight"),
                    "up" => format!("blk.{layer}.ffn_up_exps.weight"),
                    "down" => format!("blk.{layer}.ffn_down_exps.weight"),
                    other => return Err(format!("unknown expert bank role '{other}'")),
                };
                let (info, raw) = gguf.bytes(&tensor_name)?;
                if info.dims.len() != 3 {
                    return Err(format!(
                        "expected 3D GGUF expert tensor '{tensor_name}', got dims {:?}",
                        info.dims
                    ));
                }
                let k_full = info.dims[0] as usize;
                let n_full = info.dims[1] as usize;
                let e_count = info.dims[2] as usize;
                if e_count != n_exp {
                    return Err(format!(
                        "'{tensor_name}' dim[2]={e_count} != num_experts={n_exp}"
                    ));
                }
                let row_in_bytes = info
                    .ggml_type
                    .tensor_nbytes(k_full)
                    .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                let exp_raw_bytes = n_full * row_in_bytes;

                let mut per_expert: Vec<PackedMatrix> = Vec::with_capacity(n_exp);
                if which == "down" {
                    if k_full != ff || n_full != h {
                        return Err(format!(
                            "'{tensor_name}' dims [{k_full}, {n_full}, {e_count}] != [{ff}, {h}, {n_exp}]"
                        ));
                    }
                    let (be, bb) = info
                        .ggml_type
                        .block_spec()
                        .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
                    let aligned = start % be == 0 && end % be == 0;
                    for e in 0..n_exp {
                        let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                        let pm = if aligned {
                            let bo0 = (start / be) * bb;
                            let bo1 = (end / be) * bb;
                            let mut sliced = Vec::with_capacity(h * (bo1 - bo0));
                            for r in 0..h {
                                let rr = &eraw[r * row_in_bytes..(r + 1) * row_in_bytes];
                                sliced.extend_from_slice(&rr[bo0..bo1]);
                            }
                            pack_ggml_slice(info.ggml_type, &sliced, h, ff_local, allow_iq4)?
                        } else {
                            let mut row_f32 = vec![0.0f32; k_full];
                            let mut out_f32 = vec![0.0f32; h * ff_local];
                            for r in 0..h {
                                dequant_ggml_row(
                                    info.ggml_type,
                                    &eraw[r * row_in_bytes..(r + 1) * row_in_bytes],
                                    &mut row_f32,
                                )?;
                                out_f32[r * ff_local..(r + 1) * ff_local]
                                    .copy_from_slice(&row_f32[start..end]);
                            }
                            let (qs, scales) = pack_f32_rows_to_q8g32_f32(&out_f32, h, ff_local);
                            let mut aux = Vec::with_capacity(scales.len() * 4);
                            for v in scales {
                                aux.extend_from_slice(&v.to_le_bytes());
                            }
                            PackedMatrix {
                                kind: PackedQuantKind::Q8G32F32,
                                qs,
                                aux,
                                aux2: Vec::new(),
                                n_rows: h as u32,
                                k_dim: ff_local as u32,
                            }
                        };
                        per_expert.push(pm);
                    }
                } else {
                    if k_full != h || n_full != ff {
                        return Err(format!(
                            "'{tensor_name}' dims [{k_full}, {n_full}, {e_count}] != [{h}, {ff}, {n_exp}]"
                        ));
                    }
                    for e in 0..n_exp {
                        let eraw = &raw[e * exp_raw_bytes..(e + 1) * exp_raw_bytes];
                        let slice = &eraw[start * row_in_bytes..end * row_in_bytes];
                        per_expert.push(pack_ggml_slice(
                            info.ggml_type,
                            slice,
                            ff_local,
                            h,
                            allow_iq4,
                        )?);
                    }
                }
                assemble_expert_bank(per_expert)
            }
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let mut per_expert: Vec<PackedMatrix> = Vec::with_capacity(n_exp);
                if prefix.packed_3d_experts {
                    if which == "down" {
                        let name =
                            format!("{}layers.{layer}.mlp.experts.down_proj", prefix.model_prefix);
                        let (info, raw) = st.bytes(&name)?;
                        let eb = info.dtype.elem_bytes();
                        if info.shape.len() != 3 || info.shape[0] != n_exp {
                            return Err(format!(
                                "unexpected 3D SafeTensors shape {:?} for '{name}'",
                                info.shape
                            ));
                        }
                        let transposed = info.shape[1] == ff && info.shape[2] == h;
                        let exp_bytes = info.shape[1] * info.shape[2] * eb;
                        for e in 0..n_exp {
                            let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                            let pm = if !transposed {
                                pack_st_col_ranges_to_bf16(info.dtype, eraw, h, ff, &[(start, end)])?
                            } else {
                                // `[FF, H]` stored transposed -> transpose slice `[start..end, 0..H]` to `[H, ff_local]`
                                pack_st_transposed_rows_to_bf16(info.dtype, eraw, ff, h, start, end)?
                            };
                            per_expert.push(pm);
                        }
                    } else {
                        let name = format!(
                            "{}layers.{layer}.mlp.experts.gate_up_proj",
                            prefix.model_prefix
                        );
                        let (info, raw) = st.bytes(&name)?;
                        let eb = info.dtype.elem_bytes();
                        if info.shape.len() != 3 || info.shape[0] != n_exp {
                            return Err(format!(
                                "unexpected 3D SafeTensors shape {:?} for '{name}'",
                                info.shape
                            ));
                        }
                        let row_off = if which == "up" { ff } else { 0 };
                        let transposed = info.shape[1] == h && info.shape[2] == 2 * ff;
                        let exp_bytes = info.shape[1] * info.shape[2] * eb;
                        for e in 0..n_exp {
                            let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                            let pm = if !transposed {
                                pack_st_rows_to_bf16(
                                    info.dtype,
                                    eraw,
                                    row_off + start,
                                    row_off + end,
                                    h,
                                )?
                            } else {
                                pack_st_transposed_cols_to_bf16(
                                    info.dtype,
                                    eraw,
                                    h,
                                    2 * ff,
                                    row_off + start,
                                    row_off + end,
                                )?
                            };
                            per_expert.push(pm);
                        }
                    }
                } else {
                    let suf = match which {
                        "gate" => "gate_proj.weight",
                        "up" => "up_proj.weight",
                        "down" => "down_proj.weight",
                        other => return Err(format!("unknown expert role '{other}'")),
                    };
                    for e in 0..n_exp {
                        let name = format!(
                            "{}layers.{layer}.mlp.experts.{e}.{suf}",
                            prefix.model_prefix
                        );
                        let (info, raw) = st.bytes(&name)?;
                        if info.shape.len() != 2 {
                            return Err(format!(
                                "expected 2D expert tensor '{name}', got {:?}",
                                info.shape
                            ));
                        }
                        let pm = if which == "down" {
                            pack_st_col_ranges_to_bf16(
                                info.dtype,
                                raw,
                                info.shape[0],
                                info.shape[1],
                                &[(start, end)],
                            )?
                        } else {
                            pack_st_rows_to_bf16(info.dtype, raw, start, end, info.shape[1])?
                        };
                        per_expert.push(pm);
                    }
                }
                assemble_expert_bank(per_expert)
            }
        }
    }

    fn pack_gguf_rows_gathered(
        &self,
        gguf: &GgufSet,
        gguf_name: &str,
        row_indices: &[usize],
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        let (info, raw) = gguf.bytes(gguf_name)?;
        let k_dim = info.dims[0] as usize;
        let row_bytes = info
            .ggml_type
            .tensor_nbytes(k_dim)
            .ok_or_else(|| format!("unsupported GgmlType {:?}", info.ggml_type))?;
        let mut gathered = Vec::with_capacity(row_indices.len() * row_bytes);
        for &r in row_indices {
            gathered.extend_from_slice(&raw[r * row_bytes..(r + 1) * row_bytes]);
        }
        pack_ggml_slice(info.ggml_type, &gathered, row_indices.len(), k_dim, allow_iq4)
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
            Qwen35MoeSource::Gguf { gguf } => {
                let (info, raw) = gguf.bytes(gguf_name)?;
                if info.dims.len() != 2 {
                    return Err(format!(
                        "expected 2D GGUF tensor '{gguf_name}', got {:?}",
                        info.dims
                    ));
                }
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
                let slice = &raw[row_start * row_bytes..row_end * row_bytes];
                pack_ggml_slice(info.ggml_type, slice, n_out, k_dim, allow_iq4)
            }
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let name = match st_name_override {
                    Some(full) => full.to_string(),
                    None => format!("{}{}", prefix.model_prefix, st_suffix),
                };
                let (info, raw) = st.bytes(&name)?;
                if info.shape.len() != 2 {
                    return Err(format!(
                        "expected 2D SafeTensors '{name}', got {:?}",
                        info.shape
                    ));
                }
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

    /// Pack arbitrary gathered rows of a 2D weight matrix (`[N, K]`).
    pub fn pack_matrix_rows_gathered(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        row_indices: &[usize],
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        match &self.source {
            Qwen35MoeSource::Gguf { gguf } => {
                self.pack_gguf_rows_gathered(gguf, gguf_name, row_indices, allow_iq4)
            }
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                let k_dim = info.shape[1];
                pack_st_rows_gathered_to_bf16(info.dtype, raw, row_indices, k_dim)
            }
        }
    }

    /// Pack a contiguous column range `[col_start..col_end)` of a 2D row-parallel matrix (`[N, K]`).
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

    /// Pack concatenated column ranges of a 2D row-parallel matrix (`[N, K]`).
    pub fn pack_matrix_col_ranges(
        &self,
        gguf_name: &str,
        st_suffix: &str,
        col_ranges: &[(usize, usize)],
        allow_iq4: bool,
    ) -> Result<PackedMatrix, String> {
        let k_out: usize = col_ranges.iter().map(|&(a, b)| b - a).sum();
        match &self.source {
            Qwen35MoeSource::Gguf { gguf } => {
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
            Qwen35MoeSource::SafeTensors { st, prefix } => {
                let name = format!("{}{}", prefix.model_prefix, st_suffix);
                let (info, raw) = st.bytes(&name)?;
                pack_st_col_ranges_to_bf16(info.dtype, raw, info.shape[0], info.shape[1], col_ranges)
            }
        }
    }

    /// Pack a vocab shard `[v_start..v_end)` of the LM head (`output.weight` or tied embeddings) in parallel.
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

        let (gguf_name, st_full_override, st_suffix) = match &self.source {
            Qwen35MoeSource::Gguf { gguf } => {
                let gn = if gguf.tensors.contains_key("output.weight") {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                (gn, None, "")
            }
            Qwen35MoeSource::SafeTensors { prefix, .. } => {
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

fn assemble_expert_bank(experts: Vec<PackedMatrix>) -> Result<PackedExpertBank, String> {
    let first = experts.first().ok_or("empty expert bank")?;
    let kind = first.kind;
    let n_rows = first.n_rows;
    let k_dim = first.k_dim;
    let qs_stride = align16(first.qs.len());
    let aux_stride = align16(first.aux.len());
    let aux2_stride = align16(first.aux2.len());
    let n_exp = experts.len();

    let mut qs = vec![0u8; n_exp * qs_stride];
    let mut aux = vec![0u8; n_exp * aux_stride];
    let mut aux2 = vec![0u8; n_exp * aux2_stride];

    for (e, pm) in experts.into_iter().enumerate() {
        if pm.kind != kind || pm.n_rows != n_rows || pm.k_dim != k_dim {
            return Err(format!("expert {e} quant/shape mismatch inside expert bank"));
        }
        qs[e * qs_stride..e * qs_stride + pm.qs.len()].copy_from_slice(&pm.qs);
        if aux_stride > 0 {
            aux[e * aux_stride..e * aux_stride + pm.aux.len()].copy_from_slice(&pm.aux);
        }
        if aux2_stride > 0 {
            aux2[e * aux2_stride..e * aux2_stride + pm.aux2.len()].copy_from_slice(&pm.aux2);
        }
    }

    Ok(PackedExpertBank {
        kind,
        qs,
        aux,
        aux2,
        num_experts: n_exp as u32,
        n_rows,
        k_dim,
        qs_expert_stride: qs_stride as u32,
        aux_expert_stride: aux_stride as u32,
        aux2_expert_stride: aux2_stride as u32,
    })
}

#[inline]
fn align16(n: usize) -> usize {
    (n + 15) & !15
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

fn st_elem_to_bf16(dtype: StDtype, bytes: &[u8]) -> Result<u16, String> {
    match dtype {
        StDtype::BF16 => Ok(u16::from_le_bytes([bytes[0], bytes[1]])),
        StDtype::F16 => Ok(f32_to_bf16(f16_to_f32(u16::from_le_bytes([
            bytes[0], bytes[1],
        ])))),
        StDtype::F32 => Ok(f32_to_bf16(f32::from_le_bytes(
            bytes[0..4].try_into().unwrap(),
        ))),
        other => Err(format!("unsupported SafeTensors dtype {other:?}")),
    }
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
            qs.extend_from_slice(&st_slice_to_bf16_bytes(
                dtype,
                &row_raw[a * eb..b * eb],
                b - a,
            )?);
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

/// Transpose `[in_rows, in_cols]` slicing input rows `[r0..r1)` into output `[in_cols, r1 - r0]`.
fn pack_st_transposed_rows_to_bf16(
    dtype: StDtype,
    raw: &[u8],
    _in_rows: usize,
    in_cols: usize,
    r0: usize,
    r1: usize,
) -> Result<PackedMatrix, String> {
    let k_out = r1 - r0;
    let eb = dtype.elem_bytes();
    let mut qs = Vec::with_capacity(in_cols * k_out * 2);
    for c in 0..in_cols {
        for r in r0..r1 {
            let off = (r * in_cols + c) * eb;
            let b16 = st_elem_to_bf16(dtype, &raw[off..off + eb])?;
            qs.extend_from_slice(&b16.to_le_bytes());
        }
    }
    Ok(PackedMatrix {
        kind: PackedQuantKind::Bf16,
        qs,
        aux: Vec::new(),
        aux2: Vec::new(),
        n_rows: in_cols as u32,
        k_dim: k_out as u32,
    })
}

/// Transpose `[in_rows, in_cols]` slicing input cols `[c0..c1)` into output `[c1 - c0, in_rows]`.
fn pack_st_transposed_cols_to_bf16(
    dtype: StDtype,
    raw: &[u8],
    in_rows: usize,
    in_cols: usize,
    c0: usize,
    c1: usize,
) -> Result<PackedMatrix, String> {
    let n_out = c1 - c0;
    let eb = dtype.elem_bytes();
    let mut qs = Vec::with_capacity(n_out * in_rows * 2);
    for c in c0..c1 {
        for r in 0..in_rows {
            let off = (r * in_cols + c) * eb;
            let b16 = st_elem_to_bf16(dtype, &raw[off..off + eb])?;
            qs.extend_from_slice(&b16.to_le_bytes());
        }
    }
    Ok(PackedMatrix {
        kind: PackedQuantKind::Bf16,
        qs,
        aux: Vec::new(),
        aux2: Vec::new(),
        n_rows: n_out as u32,
        k_dim: in_rows as u32,
    })
}

/// Helper to locate a single `.gguf` shard inside a directory without loading tensors.
pub fn find_first_model_gguf(dir: &Path) -> Option<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("gguf")
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .starts_with("mmproj")
        })
        .collect();
    paths.sort();
    paths
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.contains("-00001-of-"))
                .unwrap_or(false)
        })
        .cloned()
        .or_else(|| paths.into_iter().next())
}

/// Detect model architecture from a `.gguf` file or model directory, skipping auxiliary
/// `mmproj*.gguf` vision projectors and preferring `-00001-of-` primary shards.
pub fn detect_modular_arch<P: AsRef<Path>>(path: P) -> Result<DetectedModelArch, String> {
    let p = path.as_ref();
    let classify = |s: &str| match s.to_ascii_lowercase().as_str() {
        "qwen35" | "qwen3_5" | "qwen3_5_text" => DetectedModelArch::Qwen35,
        "qwen35moe" | "qwen3_5_moe" | "qwen3_5_moe_text" => DetectedModelArch::Qwen35Moe,
        "qwen4exp" | "qwen4" | "qwen4_moe" | "qwen4_text" => DetectedModelArch::Qwen4Exp,
        "deepseek2" | "deepseek_v3" | "deepseek_v4" => DetectedModelArch::DeepSeek2,
        other => DetectedModelArch::Other(other.to_string()),
    };
    if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let gguf = GgufSet::open_file(p)?;
        return Ok(classify(gguf.meta_str("general.architecture").unwrap_or("")));
    }
    if p.is_dir() {
        if p.join("maya-ds4").join("tensors.txt").exists() || p.join("tensors.txt").exists() {
            return Ok(DetectedModelArch::DeepSeek2);
        }
        let cfg_path = p.join("config.json");
        if cfg_path.exists() {
            if let Ok(bytes) = std::fs::read(&cfg_path) {
                if let Ok(v) = parse_json(&bytes) {
                    if let Some(mt) = v
                        .get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .or_else(|| v.get("model_type"))
                        .and_then(|x| x.as_str())
                    {
                        return Ok(classify(mt));
                    }
                }
            }
        }
        if let Some(first) = find_first_model_gguf(p) {
            let gguf = GgufSet::open_file(&first)?;
            return Ok(classify(gguf.meta_str("general.architecture").unwrap_or("")));
        }
    }
    Err(format!("cannot detect model architecture from {}", p.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use dyalith_core::dtype::f32_to_f16;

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

    fn write_kv_u64_arr(buf: &mut Vec<u8>, k: &str, vals: &[u64]) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&10u32.to_le_bytes()); // UINT64
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_kv_bool_arr(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.push(u8::from(v));
        }
    }

    fn write_kv_str_arr(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &s in vals {
            write_gguf_str(buf, s);
        }
    }

    fn make_q8_0_row(vals: &[f32]) -> Vec<u8> {
        assert_eq!(vals.len() % 32, 0);
        let mut out = Vec::with_capacity((vals.len() / 32) * 34);
        for chunk in vals.chunks_exact(32) {
            let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let d16 = f32_to_f16(d);
            let d_rec = f16_to_f32(d16);
            out.extend_from_slice(&d16.to_le_bytes());
            for &v in chunk {
                let q = if d_rec > 0.0 {
                    (v / d_rec).round().clamp(-127.0, 127.0) as i8
                } else {
                    0i8
                };
                out.push(q as u8);
            }
        }
        out
    }

    fn write_synth_gguf(
        path: &Path,
        kvs: &[u8],
        n_kv: u64,
        tensors: &[(&str, &[u64], GgmlType, Vec<u8>)],
    ) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&n_kv.to_le_bytes());
        hdr.extend_from_slice(kvs);

        let mut data = Vec::new();
        for (name, dims, ty, payload) in tensors {
            let off = (data.len() + 31) & !31;
            data.resize(off, 0);
            write_gguf_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&(*ty as u32).to_le_bytes());
            hdr.extend_from_slice(&(off as u64).to_le_bytes());
            data.extend_from_slice(payload);
        }
        let data_start = (hdr.len() + 31) & !31;
        hdr.resize(data_start, 0);
        hdr.extend_from_slice(&data);
        std::fs::write(path, &hdr).unwrap();
    }

    #[test]
    fn test_qwen4_35b_a3b_real_metadata_and_multishard_3d_expert_tp4_sharding() {
        // Real Qwen4-35B-A3B-Q8_0 metadata verified from z8:/mnt/4tb/maya-models/Qwen4-35B-A3B-abliterated-Q8_0/
        // with compact synthetic tensor payloads (same names, shapes proportional for fast CPU test).
        let dir = std::env::temp_dir().join(format!(
            "dyalith_qwen4_moe_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 64usize;
        let ff = 128usize;
        let n_exp = 8usize;
        let top_k = 2usize;
        let vocab = 16usize;

        let mut kvs = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! kv {
            ($f:ident, $k:expr, $v:expr) => {{
                $f(&mut kvs, $k, $v);
                n_kv += 1;
            }};
        }
        kv!(write_kv_str, "general.architecture", "qwen4exp");
        kv!(write_kv_str, "general.name", "Qwen4-35B-A3B");
        kv!(write_kv_u32, "qwen4exp.block_count", 5); // 4 trunk + 1 MTP
        kv!(write_kv_u32, "qwen4exp.nextn_predict_layers", 1);
        kv!(write_kv_u32, "qwen4exp.embedding_length", h as u32);
        kv!(write_kv_u32, "qwen4exp.attention.head_count", 16);
        kv!(write_kv_u32, "qwen4exp.attention.head_count_kv", 2);
        kv!(write_kv_u32, "qwen4exp.attention.key_length", 256);
        kv!(write_kv_u32, "qwen4exp.attention.value_length", 256);
        kv!(write_kv_u32, "qwen4exp.rope.dimension_count", 64);
        kv!(write_kv_f32, "qwen4exp.rope.freq_base", 10_000_000.0);
        kv!(write_kv_f32, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        kv!(write_kv_u32, "qwen4exp.expert_count", n_exp as u32);
        kv!(write_kv_u32, "qwen4exp.expert_used_count", top_k as u32);
        kv!(write_kv_u32, "qwen4exp.expert_feed_forward_length", ff as u32);
        kv!(write_kv_u32, "qwen4exp.expert_shared_feed_forward_length", ff as u32);
        kv!(write_kv_u32, "qwen4exp.ssm.conv_kernel", 4);
        kv!(write_kv_u32, "qwen4exp.ssm.state_size", 128);
        kv!(write_kv_u32, "qwen4exp.ssm.group_count", 16);
        kv!(write_kv_u32, "qwen4exp.ssm.time_step_rank", 32);
        kv!(write_kv_u32, "qwen4exp.ssm.inner_size", 4096);
        kv!(write_kv_u32, "qwen4exp.full_attention_interval", 4);
        kv!(write_kv_bool_arr, "qwen4exp.attention.recurrent_layers", &[true, true, true, false, false]);
        kv!(write_kv_u32, "qwen4exp.hyper_connection.count", 4);
        kv!(write_kv_u32, "qwen4exp.hyper_connection.low_rank", 256);
        kv!(write_kv_u64_arr, "qwen4exp.ple.layers", &[1]);
        kv!(write_kv_u32, "qwen4exp.ple.ngram_size", 3);
        kv!(write_kv_u32, "qwen4exp.ple.heads_per_ngram", 8);
        kv!(write_kv_u32, "qwen4exp.ple.conv_kernel", 4);
        kv!(write_kv_u32, "qwen4exp.ple.eos_token_id", 248044);
        kv!(write_kv_u32, "qwen4exp.embedding_length_per_layer_input", 32);
        kv!(
            write_kv_u64_arr,
            "qwen4exp.ple.layer_multipliers",
            &[23703573157769, 20109073645365, 8052911324071]
        );
        // Exact prime head sizes & offsets from Qwen4-35B-A3B (scaled down in test shard 2)
        kv!(
            write_kv_u64_arr,
            "qwen4exp.ple.head_vocab_sizes",
            &[7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]
        );
        kv!(
            write_kv_u64_arr,
            "qwen4exp.ple.head_offsets",
            &[0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70, 77, 84, 91, 98, 105]
        );
        let toks = [
            "!", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "<|im_end|>",
            "<|endoftext|>",
        ];
        kv!(write_kv_str_arr, "tokenizer.ggml.tokens", &toks);
        kv!(write_kv_u32, "tokenizer.ggml.eos_token_id", 14);

        // Build Q8_0 3D gate_exps `[H, FF, E]`, down_exps `[FF, H, E]`, router, shared expert, and PLE tensors.
        let mut emb_raw = Vec::new();
        for r in 0..vocab {
            let row: Vec<f32> = (0..h).map(|c| (r as f32 + 1.0) * 0.01 + c as f32 * 0.001).collect();
            emb_raw.extend_from_slice(&make_q8_0_row(&row));
        }
        let mut gate_exps_raw = Vec::new();
        for e in 0..n_exp {
            for r in 0..ff {
                let row: Vec<f32> = (0..h)
                    .map(|c| (((e * 17 + r * 3 + c) % 31) as f32 - 15.0) * 0.05)
                    .collect();
                gate_exps_raw.extend_from_slice(&make_q8_0_row(&row));
            }
        }
        let mut down_exps_raw = Vec::new();
        for e in 0..n_exp {
            for r in 0..h {
                let row: Vec<f32> = (0..ff)
                    .map(|c| (((e * 13 + r * 7 + c * 5) % 29) as f32 - 14.0) * 0.05)
                    .collect();
                down_exps_raw.extend_from_slice(&make_q8_0_row(&row));
            }
        }
        let shexp_gate = make_q8_0_row(&vec![0.1f32; h * ff]);
        let shexp_down = make_q8_0_row(&vec![0.05f32; ff * h]);
        let router_f32: Vec<u8> = (0..n_exp * h)
            .flat_map(|i| (((i % 19) as f32 - 9.0) * 0.02).to_le_bytes())
            .collect();
        let shexp_gate_inp: Vec<u8> = (0..h)
            .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
            .collect();
        let dummy_ple = vec![0u8; 32 * 34];

        let shard1 = dir.join("Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf");
        let shard2 = dir.join("Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf");

        write_synth_gguf(
            &shard1,
            &kvs,
            n_kv,
            &[
                ("token_embd.weight", &[h as u64, vocab as u64], GgmlType::Q8_0, emb_raw.clone()),
                ("output.weight", &[h as u64, vocab as u64], GgmlType::Q8_0, emb_raw),
                ("blk.0.attn_qkv_gate.weight", &[h as u64, 128], GgmlType::Q8_0, vec![0u8; 128 * (h / 32) * 34]),
                ("blk.0.ffn_gate_exps.weight", &[h as u64, ff as u64, n_exp as u64], GgmlType::Q8_0, gate_exps_raw.clone()),
                ("blk.0.ffn_up_exps.weight", &[h as u64, ff as u64, n_exp as u64], GgmlType::Q8_0, gate_exps_raw),
                ("blk.0.ffn_down_exps.weight", &[ff as u64, h as u64, n_exp as u64], GgmlType::Q8_0, down_exps_raw),
                ("blk.0.ffn_gate_inp.weight", &[h as u64, n_exp as u64], GgmlType::F32, router_f32),
                ("blk.0.ffn_gate_inp_shexp.weight", &[h as u64], GgmlType::F32, shexp_gate_inp),
                ("blk.0.ffn_gate_shexp.weight", &[h as u64, ff as u64], GgmlType::Q8_0, shexp_gate.clone()),
                ("blk.0.ffn_up_shexp.weight", &[h as u64, ff as u64], GgmlType::Q8_0, shexp_gate),
                ("blk.0.ffn_down_shexp.weight", &[ff as u64, h as u64], GgmlType::Q8_0, shexp_down),
                ("blk.1.ple_key.weight", &[h as u64, 32], GgmlType::Q8_0, dummy_ple.clone()),
                ("blk.1.ple_value.weight", &[h as u64, 32], GgmlType::Q8_0, dummy_ple),
                ("blk.1.ple_conv1d.weight", &[4, 32], GgmlType::F16, vec![0u8; 4 * 32 * 2]),
                ("blk.3.attn_q.weight", &[h as u64, 2 * 16 * 256], GgmlType::Q8_0, vec![0u8; 2 * 16 * 256 * (h / 32) * 34]),
                ("blk.3.attn_q_norm.weight", &[256], GgmlType::F32, vec![0u8; 256 * 4]),
                ("blk.3.attn_k_norm.weight", &[256], GgmlType::F32, vec![0u8; 256 * 4]),
            ],
        );

        let mut ple_tbl_raw = Vec::new();
        for r in 0..112usize {
            let row = vec![(r as f32) * 0.01; 32];
            ple_tbl_raw.extend_from_slice(&make_q8_0_row(&row));
        }
        write_synth_gguf(
            &shard2,
            &[],
            0,
            &[("per_layer_token_embd.weight", &[32, 112], GgmlType::Q8_0, ple_tbl_raw)],
        );

        // Open shard 1 directly and verify automatic sibling shard 2 discovery!
        let src = Qwen35MoeModelSource::open(&shard1).unwrap();
        assert_eq!(src.cfg.arch_kind, Qwen35MoeArchKind::Qwen4Exp);
        assert_eq!(src.cfg.num_layers, 4);
        assert_eq!(src.cfg.nextn_predict_layers, 1);
        assert_eq!(src.cfg.num_experts, n_exp);
        assert_eq!(src.cfg.top_k, top_k);
        assert_eq!(src.cfg.expert_ffn_dim, ff);
        assert_eq!(src.cfg.shared_expert_ffn_dim, ff);
        assert!(src.cfg.has_shared_expert);
        assert!(src.cfg.has_shared_expert_gate);
        assert!(src.cfg.has_hyper_connections());
        assert!(src.cfg.gdn_gate_is_sigmoid);
        assert!(src.cfg.ple.is_some());
        assert_eq!(src.cfg.layer_is_full, vec![false, false, false, true]);
        assert!(src.cfg.supports_tp(1));
        assert!(src.cfg.supports_tp(2));
        assert!(src.cfg.supports_tp(3));
        assert!(src.cfg.supports_tp(4));

        // Verify TP=4 sharding of 3D gate_exps and down_exps reproduces TP=1 dot products exactly!
        let x: Vec<f32> = (0..h).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let bank_g_tp1 = src.pack_expert_bank(0, "gate", 0, 1, true).unwrap();
        let bank_d_tp1 = src.pack_expert_bank(0, "down", 0, 1, true).unwrap();
        assert_eq!(bank_g_tp1.kind, PackedQuantKind::Q8G32F32);
        assert_eq!(bank_d_tp1.kind, PackedQuantKind::Q8G32F32);

        let eval_q8_bank = |b: &PackedExpertBank, e: usize, inp: &[f32]| -> Vec<f32> {
            let nr = b.n_rows as usize;
            let k = b.k_dim as usize;
            let ng = k / 32;
            let qs_e = &b.qs[e * b.qs_expert_stride as usize..];
            let aux_e = &b.aux[e * b.aux_expert_stride as usize..];
            let mut out = vec![0.0f32; nr];
            for r in 0..nr {
                let mut acc = 0.0f32;
                for g in 0..ng {
                    let s_off = (r * ng + g) * 4;
                    let sc = f32::from_le_bytes(aux_e[s_off..s_off + 4].try_into().unwrap());
                    let mut sum = 0.0f32;
                    for j in 0..32 {
                        let q = qs_e[r * k + g * 32 + j] as i8;
                        sum += (q as f32) * inp[g * 32 + j];
                    }
                    acc += sc * sum;
                }
                out[r] = acc;
            }
            out
        };

        for e in [0usize, 3, 7] {
            let g_ref = eval_q8_bank(&bank_g_tp1, e, &x);
            let y_ref = eval_q8_bank(&bank_d_tp1, e, &g_ref);
            let mut y_tp4 = vec![0.0f32; h];
            for rank in 0..4usize {
                let bg = src.pack_expert_bank(0, "gate", rank, 4, true).unwrap();
                let bd = src.pack_expert_bank(0, "down", rank, 4, true).unwrap();
                let g_loc = eval_q8_bank(&bg, e, &x);
                let y_loc = eval_q8_bank(&bd, e, &g_loc);
                for j in 0..h {
                    y_tp4[j] += y_loc[j];
                }
            }
            let max_diff = y_ref
                .iter()
                .zip(&y_tp4)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "TP=4 MoE mismatch on expert {e}: {max_diff}");
        }

        // Verify uneven 32-aligned TP=3 sharding of 3D gate_exps and down_exps reproduces TP=1 exactly!
        for e in [0usize, 3, 7] {
            let g_ref = eval_q8_bank(&bank_g_tp1, e, &x);
            let y_ref = eval_q8_bank(&bank_d_tp1, e, &g_ref);
            let mut y_tp3 = vec![0.0f32; h];
            let mut ff_sum = 0usize;
            for rank in 0..3usize {
                let bg = src.pack_expert_bank(0, "gate", rank, 3, true).unwrap();
                let bd = src.pack_expert_bank(0, "down", rank, 3, true).unwrap();
                assert_eq!(bg.n_rows, bd.k_dim);
                assert_eq!(bg.n_rows % 32, 0);
                ff_sum += bg.n_rows as usize;
                let g_loc = eval_q8_bank(&bg, e, &x);
                let y_loc = eval_q8_bank(&bd, e, &g_loc);
                for j in 0..h {
                    y_tp3[j] += y_loc[j];
                }
            }
            assert_eq!(ff_sum, src.cfg.expert_ffn_dim);
            let max_diff = y_ref
                .iter()
                .zip(&y_tp3)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "TP=3 uneven MoE mismatch on expert {e}: {max_diff}");
        }

        // Verify PLE n-gram hash + shard-2 lookup
        let mut ple_out = vec![0.0f32; 16 * 32];
        src.read_ple_token_embedding(5, &[-1, 2], &mut ple_out).unwrap();
        assert!(ple_out.iter().all(|v| v.is_finite()));
        assert!(ple_out.iter().any(|&v| v > 0.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ple_ngram_hash_matches_strata_contract() {
        let ple = Qwen4PleConfig {
            layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            head_dim: 128,
            eos_token_id: 248044,
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            head_vocab_sizes: vec![
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ],
            head_offsets: vec![
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
                150002747,
            ],
        };
        // Check EOS cutting: if immediate predecessor is EOS, both s=1 and s=2 become EOS.
        let r1 = ple.compute_ngram_rows(100, &[42, 248044]);
        let r2 = ple.compute_ngram_rows(100, &[-1, 248044]);
        assert_eq!(r1, r2);
        // Check ordering: prev_oldest_first = [older, newer]
        let ra = ple.compute_ngram_rows(100, &[10, 20]);
        let rb = ple.compute_ngram_rows(100, &[20, 10]);
        assert_ne!(ra[0], rb[0]); // bigram uses newer predecessor
        for (h, &row) in ra.iter().enumerate() {
            assert!((row as u64) >= ple.head_offsets[h]);
            assert!((row as u64) < ple.head_offsets[h] + ple.head_vocab_sizes[h]);
        }
    }
}
