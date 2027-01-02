//! Deterministic TP-vs-Layer-Split-vs-Hybrid-Cold-CPU-MoE residency iron-rule planner.
//!
//! Decision rules:
//! 1. **Weights + KV fit in aggregate usable GPU VRAM** -> [`ResidencyStrategy::TensorParallel`]
//!    for low-latency decode (plus optional fixed-buffer pipelined prefill on long prompts
//!    over non-NVLink PCIe when the pipe buffer fits in VRAM headroom).
//! 2. **Weights + KV spill to host RAM (MoE model)** -> [`ResidencyStrategy::HybridColdCpuMoE`]
//!    (hot experts stay resident in GPU VRAM; cold misses execute on CPU threads sized strictly
//!    to the physical DDR memory-channel cap **without SMT**).
//! 3. **Weights + KV spill to host RAM (dense / non-MoE model)** ->
//!    [`ResidencyStrategy::LayerPipelineSplit`] (contiguous layer stages avoid straggler-rank
//!    synchronization stalls under Tensor Parallelism).
//!
//! ## Attribution & Primary Sources
//!
//! ### (a) Primary Scientific / Algorithmic Pioneers
//! - Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and
//!   Bryan Catanzaro (2019), *"Megatron-LM: Training Multi-Billion Parameter Language Models
//!   Using Model Parallelism"* (`arXiv:1909.08053`) — intra-layer Tensor Parallelism.
//! - Yanping Huang et al. (2019), *"GPipe: Efficient Training of Giant Neural Networks using
//!   Pipeline Parallelism"*, NeurIPS 2019 (`arXiv:1811.06965`), and Deepak Narayanan et al.
//!   (2019), *"PipeDream: Generalized Pipeline Parallelism for DNN Training"*, ACM SOSP 2019
//!   (`arXiv:1806.03377`) — inter-layer pipeline stage partitioning.
//! - John D. McCalpin (1995), *"A Survey of Memory Bandwidth and Machine Balance in Current
//!   High Performance Computers"*, IEEE TCCA Newsletter — memory-bandwidth saturation basis
//!   for capping CPU MoE workers to physical DDR channel concurrency rather than SMT threads.
//!
//! ### (b) Modern Open-Source Engineering Inspiration / Adaptation
//! - Alexey Fateev (`@superalesha`), *Tundra* — engineering adaptation of the deterministic
//!   TP-vs-layer-split residency iron rule and non-SMT DDR-channel CPU sizing. (Engineering
//!   adaptation, not the origin of TP, pipeline parallelism, or roofline bandwidth modeling.)
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use crate::maya_config::MayaConfig;

/// Default fixed pipe-buffer reservation per GPU (`32 MiB`) matching `dyalith-runtime`.
pub const DEFAULT_PIPE_PREFILL_BUF_MIB: usize = 32;
/// Default relay ring chunk count (`8`) matching `dyalith-runtime`.
pub const DEFAULT_PIPE_PREFILL_CHUNKS: usize = 8;
/// Default prompt-token threshold (`4,096`) activating pipe prefill on non-NVLink PCIe.
pub const DEFAULT_PIPE_PREFILL_MIN_TOKENS: usize = 4_096;
/// Conservative default threads per physical DDR memory channel (no SMT).
pub const DEFAULT_THREADS_PER_DDR_CHANNEL: usize = 2;

/// Top-level multi-device weight and execution residency strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyStrategy {
    /// All weights + KV fit in aggregate GPU VRAM; use TP for decode (+ optional PCIe pipe prefill).
    TensorParallel,
    /// Weights spill to host RAM without separable MoE experts; split contiguous layers across stages.
    LayerPipelineSplit,
    /// MoE weights spill to host RAM; keep hot experts in VRAM and run cold misses on DDR-capped CPU threads.
    HybridColdCpuMoE,
}

impl ResidencyStrategy {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TensorParallel => "tp",
            Self::LayerPipelineSplit => "layer-split",
            Self::HybridColdCpuMoE => "hybrid-cpu-moe",
        }
    }

    /// Parse an explicit strategy token (`tp`, `layer-split`, `hybrid-cpu-moe`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tp" | "tensor" | "tensor-parallel" | "tensor_parallel" => Ok(Self::TensorParallel),
            "layer-split" | "layer_split" | "pipeline" | "pp" => Ok(Self::LayerPipelineSplit),
            "hybrid-cpu-moe" | "hybrid_cpu_moe" | "cpu-moe" | "hybrid" => Ok(Self::HybridColdCpuMoE),
            other => Err(format!(
                "invalid residency_strategy '{other}' (expected auto|tp|layer-split|hybrid-cpu-moe)"
            )),
        }
    }

    /// Parse an optional strategy token where `"auto"` yields `Ok(None)`.
    pub fn parse_optional(s: &str) -> Result<Option<Self>, String> {
        if s.trim().eq_ignore_ascii_case("auto") || s.trim().is_empty() {
            Ok(None)
        } else {
            Self::parse(s).map(Some)
        }
    }
}

/// Hardware capacity profile consumed by [`plan_residency`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyHardwareProfile {
    /// Per-GPU total VRAM capacities in bytes (supports heterogeneous fleets).
    pub per_gpu_vram_bytes: Vec<u64>,
    /// Available host RAM in bytes for spilled weights / cold experts.
    pub host_ram_available_bytes: u64,
    /// True when GPUs are connected by NVLink/high-bandwidth fabric (disables PCIe pipe prefill).
    pub has_nvlink: bool,
    /// True when bidirectional posted-write P2P probe verified healthy peer links.
    pub p2p_bidirectional_ok: bool,
    /// Physical CPU core count (NEVER include SMT logical siblings!).
    pub physical_cpu_cores: usize,
    /// Total populated DDR memory channels across active CPU sockets.
    pub ddr_channels_total: usize,
    /// Concurrency multiplier per DDR channel (default `2`, saturates bandwidth without SMT thrash).
    pub threads_per_ddr_channel: usize,
    /// Physical cores reserved for HTTP/SSE I/O and per-GPU driver threads.
    pub reserved_io_and_driver_cores: usize,
}

impl ResidencyHardwareProfile {
    /// Convenience constructor for a homogeneous `gpu_count`-GPU host.
    pub fn uniform(
        gpu_count: usize,
        vram_bytes_each: u64,
        host_ram_available_bytes: u64,
        has_nvlink: bool,
        p2p_bidirectional_ok: bool,
        physical_cpu_cores: usize,
        ddr_channels_total: usize,
    ) -> Self {
        Self {
            per_gpu_vram_bytes: vec![vram_bytes_each; gpu_count],
            host_ram_available_bytes,
            has_nvlink,
            p2p_bidirectional_ok,
            physical_cpu_cores,
            ddr_channels_total,
            threads_per_ddr_channel: DEFAULT_THREADS_PER_DDR_CHANNEL,
            reserved_io_and_driver_cores: 1 + gpu_count,
        }
    }

    #[inline]
    pub fn gpu_count(&self) -> usize {
        self.per_gpu_vram_bytes.len()
    }
}

/// Model memory footprint and prompt workload description consumed by [`plan_residency`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFootprint {
    /// Total weight bytes across the entire model (including experts when MoE).
    pub total_weights_bytes: u64,
    /// Always-active non-expert weights (attention, norms, embeddings, dense layers, shared experts).
    pub non_expert_weights_bytes: u64,
    /// Routed MoE expert weight bytes (`0` for dense models).
    pub expert_weights_bytes: u64,
    /// Total KV cache footprint in bytes across all layers/context.
    pub kv_cache_bytes_total: u64,
    /// Per-GPU safety reserve in bytes (driver/scratch/kernel bank).
    pub vram_reserve_bytes_per_gpu: u64,
    /// Fixed per-GPU pipe buffer size in bytes (`0` disables pipe prefill).
    pub pipe_buf_bytes_per_gpu: u64,
    /// True for Mixture-of-Experts architectures supporting VRAM-hot / CPU-cold expert split.
    pub is_moe: bool,
    /// Expected prompt token count for prefill mode selection.
    pub prompt_tokens: usize,
    /// Minimum prompt token count to activate non-NVLink PCIe pipe prefill.
    pub pipe_prefill_min_tokens: usize,
}

/// Deterministic residency plan produced by [`plan_residency`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidencyPlan {
    pub strategy: ResidencyStrategy,
    pub auto_strategy: ResidencyStrategy,
    pub strategy_overridden: bool,
    /// True when long-prompt prefill on non-NVLink PCIe should use the fixed pipe-buffer relay.
    pub use_pipe_prefill: bool,
    pub pipe_buf_bytes_per_gpu: u64,
    pub aggregate_usable_vram_bytes: u64,
    pub required_gpu_bytes: u64,
    pub vram_spill_bytes: u64,
    pub host_ram_ok: bool,
    /// VRAM headroom available for hot MoE experts under [`ResidencyStrategy::HybridColdCpuMoE`].
    pub hot_expert_vram_budget_bytes: u64,
    /// Routed expert bytes remaining in host RAM under [`ResidencyStrategy::HybridColdCpuMoE`].
    pub cold_expert_ram_bytes: u64,
    /// Selected CPU MoE worker thread count (`0` when not `HybridColdCpuMoE`).
    pub cpu_moe_threads: usize,
    /// DDR memory-channel non-SMT ceiling computed for the host.
    pub cpu_ddr_channel_cap: usize,
    pub cpu_override_exceeds_ddr_cap: bool,
    pub reason: String,
}

/// Compute the non-SMT physical-core ceiling capped to DDR memory-channel concurrency.
pub fn compute_ddr_cpu_thread_cap(hw: &ResidencyHardwareProfile) -> usize {
    if hw.physical_cpu_cores == 0 {
        return 0;
    }
    let avail_phys = hw
        .physical_cpu_cores
        .saturating_sub(hw.reserved_io_and_driver_cores)
        .max(1);
    let ddr_cap = hw
        .ddr_channels_total
        .saturating_mul(hw.threads_per_ddr_channel);
    if ddr_cap == 0 {
        avail_phys
    } else {
        avail_phys.min(ddr_cap).max(1)
    }
}

/// Apply the deterministic TP-vs-Layer-Split-vs-Hybrid-Cold-CPU-MoE iron rule.
pub fn plan_residency(
    hw: &ResidencyHardwareProfile,
    model: &ModelFootprint,
    explicit_strategy: Option<ResidencyStrategy>,
    explicit_cpu_threads: Option<usize>,
) -> Result<ResidencyPlan, String> {
    let gpu_count = hw.gpu_count();
    if gpu_count == 0 {
        return Err("residency planner requires at least 1 GPU".to_string());
    }
    if model.non_expert_weights_bytes.saturating_add(model.expert_weights_bytes)
        > model.total_weights_bytes.saturating_add(1)
        && model.total_weights_bytes > 0
    {
        return Err(format!(
            "model footprint inconsistent: non_expert ({}) + expert ({}) > total ({})",
            model.non_expert_weights_bytes,
            model.expert_weights_bytes,
            model.total_weights_bytes
        ));
    }

    let aggregate_usable_vram_bytes: u64 = hw
        .per_gpu_vram_bytes
        .iter()
        .map(|&v| v.saturating_sub(model.vram_reserve_bytes_per_gpu))
        .sum();
    let required_gpu_bytes = model
        .total_weights_bytes
        .saturating_add(model.kv_cache_bytes_total);
    let fits_in_vram = required_gpu_bytes <= aggregate_usable_vram_bytes;
    let vram_spill_bytes = required_gpu_bytes.saturating_sub(aggregate_usable_vram_bytes);

    let non_nvlink_pcie = gpu_count > 1 && !hw.has_nvlink;
    let pipe_buf_total = model.pipe_buf_bytes_per_gpu.saturating_mul(gpu_count as u64);
    let wants_pipe_prefill = non_nvlink_pcie
        && model.pipe_buf_bytes_per_gpu > 0
        && model.prompt_tokens >= model.pipe_prefill_min_tokens;
    // Never let an optional 32 MiB pipe buffer push a VRAM-resident model into spill mode!
    let pipe_fits_in_headroom = if fits_in_vram {
        required_gpu_bytes.saturating_add(pipe_buf_total) <= aggregate_usable_vram_bytes
    } else {
        pipe_buf_total <= aggregate_usable_vram_bytes
    };
    let use_pipe_prefill = wants_pipe_prefill && pipe_fits_in_headroom;
    let effective_pipe_buf_per_gpu = if use_pipe_prefill {
        model.pipe_buf_bytes_per_gpu
    } else {
        0
    };
    let effective_pipe_total = effective_pipe_buf_per_gpu.saturating_mul(gpu_count as u64);

    let auto_strategy = if fits_in_vram {
        ResidencyStrategy::TensorParallel
    } else if model.is_moe && model.expert_weights_bytes > 0 {
        ResidencyStrategy::HybridColdCpuMoE
    } else {
        ResidencyStrategy::LayerPipelineSplit
    };

    let strategy = explicit_strategy.unwrap_or(auto_strategy);
    let strategy_overridden = strategy != auto_strategy;

    let cpu_ddr_channel_cap = compute_ddr_cpu_thread_cap(hw);
    let (hot_expert_vram_budget_bytes, cold_expert_ram_bytes, cpu_moe_threads, cpu_override_exceeds_ddr_cap) =
        match strategy {
            ResidencyStrategy::HybridColdCpuMoE => {
                let non_exp_and_kv = model
                    .non_expert_weights_bytes
                    .saturating_add(model.kv_cache_bytes_total)
                    .saturating_add(effective_pipe_total);
                let budget = aggregate_usable_vram_bytes.saturating_sub(non_exp_and_kv);
                let hot = budget.min(model.expert_weights_bytes);
                let cold = model.expert_weights_bytes.saturating_sub(hot);
                let chosen_threads = explicit_cpu_threads.unwrap_or(cpu_ddr_channel_cap);
                let exceeds = explicit_cpu_threads
                    .map(|t| cpu_ddr_channel_cap > 0 && t > cpu_ddr_channel_cap)
                    .unwrap_or(false);
                (hot, cold, chosen_threads, exceeds)
            }
            ResidencyStrategy::TensorParallel | ResidencyStrategy::LayerPipelineSplit => {
                (0, 0, 0, false)
            }
        };

    let host_ram_ok = match strategy {
        ResidencyStrategy::HybridColdCpuMoE => cold_expert_ram_bytes <= hw.host_ram_available_bytes,
        ResidencyStrategy::TensorParallel => vram_spill_bytes == 0 || vram_spill_bytes <= hw.host_ram_available_bytes,
        ResidencyStrategy::LayerPipelineSplit => vram_spill_bytes <= hw.host_ram_available_bytes,
    };

    let link_note = if hw.has_nvlink {
        "nvlink"
    } else if hw.p2p_bidirectional_ok {
        "pcie-p2p"
    } else {
        "pcie-host-bounce"
    };
    let reason = match strategy {
        ResidencyStrategy::TensorParallel => {
            if use_pipe_prefill {
                format!(
                    "weights+KV fit aggregate VRAM -> TP decode + {}-MiB/GPU pipe prefill ({link_note}, prompt={} tok)",
                    effective_pipe_buf_per_gpu / (1024 * 1024),
                    model.prompt_tokens
                )
            } else {
                format!("weights+KV fit aggregate VRAM -> TP ({link_note})")
            }
        }
        ResidencyStrategy::LayerPipelineSplit => format!(
            "weights+KV spill {} MiB past aggregate VRAM -> layer pipeline split avoids TP straggler stalls",
            vram_spill_bytes / (1024 * 1024)
        ),
        ResidencyStrategy::HybridColdCpuMoE => format!(
            "MoE spills {} MiB past aggregate VRAM -> hot VRAM experts + cold CPU MoE ({cpu_moe_threads} non-SMT threads, DDR cap {cpu_ddr_channel_cap})",
            vram_spill_bytes / (1024 * 1024)
        ),
    };

    Ok(ResidencyPlan {
        strategy,
        auto_strategy,
        strategy_overridden,
        use_pipe_prefill,
        pipe_buf_bytes_per_gpu: effective_pipe_buf_per_gpu,
        aggregate_usable_vram_bytes,
        required_gpu_bytes,
        vram_spill_bytes,
        host_ram_ok,
        hot_expert_vram_budget_bytes,
        cold_expert_ram_bytes,
        cpu_moe_threads,
        cpu_ddr_channel_cap,
        cpu_override_exceeds_ddr_cap,
        reason,
    })
}

/// Convenience helper pulling optional overrides and pipe-buffer knobs directly from [`MayaConfig`].
pub fn plan_residency_from_config(
    cfg: &MayaConfig,
    hw: &ResidencyHardwareProfile,
    mut model: ModelFootprint,
) -> Result<ResidencyPlan, String> {
    model.pipe_buf_bytes_per_gpu = (cfg.pipe_prefill_buf_mib as u64).saturating_mul(1024 * 1024);
    model.pipe_prefill_min_tokens = cfg.pipe_prefill_min_tokens;
    let override_strategy = if !cfg.cpu_cold_moe && cfg.residency_strategy.is_none() && model.is_moe {
        // Honor explicit `--no-cpu-cold-moe` when strategy is left on auto.
        let base = plan_residency(hw, &model, None, cfg.cpu_moe_threads)?;
        if base.auto_strategy == ResidencyStrategy::HybridColdCpuMoE {
            Some(ResidencyStrategy::LayerPipelineSplit)
        } else {
            None
        }
    } else {
        cfg.residency_strategy
    };
    plan_residency(hw, &model, override_strategy, cfg.cpu_moe_threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn weights_fitting_vram_choose_tp_and_auto_pipe_prefill_on_long_pcie_prompts() {
        let hw_pcie = ResidencyHardwareProfile::uniform(4, 32 * GIB, 256 * GIB, false, false, 48, 12);
        let short_model = ModelFootprint {
            total_weights_bytes: 70 * GIB,
            non_expert_weights_bytes: 70 * GIB,
            expert_weights_bytes: 0,
            kv_cache_bytes_total: 8 * GIB,
            vram_reserve_bytes_per_gpu: 1 * GIB,
            pipe_buf_bytes_per_gpu: 32 * MIB,
            is_moe: false,
            prompt_tokens: 1_024,
            pipe_prefill_min_tokens: 4_096,
        };
        let p_short = plan_residency(&hw_pcie, &short_model, None, None).unwrap();
        assert_eq!(p_short.strategy, ResidencyStrategy::TensorParallel);
        assert!(!p_short.use_pipe_prefill);
        assert_eq!(p_short.cpu_moe_threads, 0);
        assert!(p_short.host_ram_ok);

        let long_model = ModelFootprint {
            prompt_tokens: 16_384,
            ..short_model
        };
        let p_long = plan_residency(&hw_pcie, &long_model, None, None).unwrap();
        assert_eq!(p_long.strategy, ResidencyStrategy::TensorParallel);
        assert!(p_long.use_pipe_prefill);
        assert_eq!(p_long.pipe_buf_bytes_per_gpu, 32 * MIB);

        // NVLink disables PCIe pipe prefill even for 32K prompts.
        let hw_nvlink = ResidencyHardwareProfile::uniform(4, 32 * GIB, 256 * GIB, true, true, 48, 12);
        let long_32k = ModelFootprint {
            prompt_tokens: 32_768,
            ..short_model
        };
        let p_nv = plan_residency(&hw_nvlink, &long_32k, None, None).unwrap();
        assert_eq!(p_nv.strategy, ResidencyStrategy::TensorParallel);
        assert!(!p_nv.use_pipe_prefill);
    }

    #[test]
    fn tight_vram_fit_does_not_falsely_spill_because_of_optional_pipe_buffer() {
        let hw = ResidencyHardwareProfile::uniform(4, 32 * GIB, 64 * GIB, false, true, 16, 4);
        let tight = ModelFootprint {
            total_weights_bytes: 120 * GIB,
            non_expert_weights_bytes: 120 * GIB,
            expert_weights_bytes: 0,
            kv_cache_bytes_total: 4 * GIB,
            vram_reserve_bytes_per_gpu: 1 * GIB, // aggregate usable = 124 GiB exact!
            pipe_buf_bytes_per_gpu: 32 * MIB,
            is_moe: false,
            prompt_tokens: 8_192,
            pipe_prefill_min_tokens: 4_096,
        };
        let p = plan_residency(&hw, &tight, None, None).unwrap();
        assert_eq!(p.strategy, ResidencyStrategy::TensorParallel);
        assert!(!p.use_pipe_prefill);
        assert_eq!(p.vram_spill_bytes, 0);
    }

    #[test]
    fn dense_spill_chooses_layer_pipeline_split_to_avoid_tp_stragglers() {
        let hw = ResidencyHardwareProfile::uniform(4, 24 * GIB, 128 * GIB, false, false, 32, 8);
        let big_dense = ModelFootprint {
            total_weights_bytes: 140 * GIB,
            non_expert_weights_bytes: 140 * GIB,
            expert_weights_bytes: 0,
            kv_cache_bytes_total: 8 * GIB,
            vram_reserve_bytes_per_gpu: 1 * GIB,
            pipe_buf_bytes_per_gpu: 32 * MIB,
            is_moe: false,
            prompt_tokens: 8_192,
            pipe_prefill_min_tokens: 4_096,
        };
        let p = plan_residency(&hw, &big_dense, None, None).unwrap();
        assert_eq!(p.strategy, ResidencyStrategy::LayerPipelineSplit);
        assert!(p.use_pipe_prefill);
        assert_eq!(p.vram_spill_bytes, 56 * GIB);
        assert!(p.host_ram_ok);
        assert_eq!(p.cpu_moe_threads, 0);
    }

    #[test]
    fn moe_spill_chooses_hybrid_cold_cpu_moe_sized_to_ddr_channel_cap_without_smt() {
        // Dual Xeon-like: 48 physical cores (NOT 96 SMT), 12 DDR channels -> 24 threads @ 2/ch.
        let hw = ResidencyHardwareProfile::uniform(4, 32 * GIB, 512 * GIB, false, true, 48, 12);
        let moe = ModelFootprint {
            total_weights_bytes: 360 * GIB,
            non_expert_weights_bytes: 20 * GIB,
            expert_weights_bytes: 340 * GIB,
            kv_cache_bytes_total: 4 * GIB,
            vram_reserve_bytes_per_gpu: 1 * GIB, // usable = 124 GiB
            pipe_buf_bytes_per_gpu: 32 * MIB,
            is_moe: true,
            prompt_tokens: 16_384,
            pipe_prefill_min_tokens: 4_096,
        };
        let p = plan_residency(&hw, &moe, None, None).unwrap();
        assert_eq!(p.strategy, ResidencyStrategy::HybridColdCpuMoE);
        assert_eq!(p.cpu_ddr_channel_cap, 24);
        assert_eq!(p.cpu_moe_threads, 24);
        assert!(!p.cpu_override_exceeds_ddr_cap);
        assert!(p.host_ram_ok);
        assert!(p.hot_expert_vram_budget_bytes > 99 * GIB);
        assert_eq!(
            p.hot_expert_vram_budget_bytes + p.cold_expert_ram_bytes,
            340 * GIB
        );

        // Many-core but low-channel desktop (32 physical cores, 2 DDR channels) caps to 4 threads!
        let hw_2ch = ResidencyHardwareProfile::uniform(2, 16 * GIB, 128 * GIB, false, false, 32, 2);
        assert_eq!(compute_ddr_cpu_thread_cap(&hw_2ch), 4);
        let p_over = plan_residency(&hw_2ch, &moe, None, Some(16)).unwrap();
        assert_eq!(p_over.cpu_moe_threads, 16);
        assert!(p_over.cpu_override_exceeds_ddr_cap);
    }

    #[test]
    fn maya_config_integration_and_strategy_parsing_and_validation() {
        assert_eq!(ResidencyStrategy::parse("tp").unwrap(), ResidencyStrategy::TensorParallel);
        assert_eq!(
            ResidencyStrategy::parse("layer-split").unwrap(),
            ResidencyStrategy::LayerPipelineSplit
        );
        assert_eq!(
            ResidencyStrategy::parse("hybrid-cpu-moe").unwrap(),
            ResidencyStrategy::HybridColdCpuMoE
        );
        assert_eq!(ResidencyStrategy::parse_optional("auto").unwrap(), None);
        assert!(ResidencyStrategy::parse("bogus").is_err());

        let mut cfg = MayaConfig::default();
        cfg.cpu_cold_moe = false;
        let hw = ResidencyHardwareProfile::uniform(4, 32 * GIB, 512 * GIB, false, true, 48, 12);
        let moe = ModelFootprint {
            total_weights_bytes: 360 * GIB,
            non_expert_weights_bytes: 20 * GIB,
            expert_weights_bytes: 340 * GIB,
            kv_cache_bytes_total: 4 * GIB,
            vram_reserve_bytes_per_gpu: 1 * GIB,
            pipe_buf_bytes_per_gpu: 0,
            is_moe: true,
            prompt_tokens: 16_384,
            pipe_prefill_min_tokens: 0,
        };
        let p = plan_residency_from_config(&cfg, &hw, moe).unwrap();
        assert_eq!(p.strategy, ResidencyStrategy::LayerPipelineSplit);
        assert!(p.strategy_overridden);
        assert_eq!(p.pipe_buf_bytes_per_gpu, 32 * MIB);
    }
}
