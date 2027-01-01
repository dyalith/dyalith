//! Zero-cost static-dispatch model architecture contract for Dyalith.
//!
//! Describes model geometry, KV-cache topology, MoE routing dimensions, and
//! special token IDs without dynamic dispatch or heap allocation.

use crate::{expert_layout, kv_layout, tokens};

/// Architectural KV-cache topology for a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvArchLayout {
    pub num_backbone_layers: usize,
    pub num_mtp_layers: usize,
    pub head_dim: usize,
    pub index_head_dim: usize,
    pub window_size: usize,
    pub window_ring_cap: usize,
    pub kv_source_ratios: &'static [usize],
}

/// Core special token IDs used across runtime boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokenIds {
    pub think_start: u32,
    pub think_end: u32,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub eot: Option<u32>,
}

/// Routed MoE expert geometry and optional TP=1 2-bit-scale slot footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertDims {
    pub hidden_dim: usize,
    pub moe_inter_dim: usize,
    pub n_routed_experts: usize,
    pub top_k: usize,
    pub expert_bytes_2bit_tp1: Option<usize>,
}

/// Static-dispatch descriptor implemented by supported model architectures.
pub trait ModelArchitecture: Send + Sync + 'static {
    fn model_family(&self) -> &'static str;
    fn num_backbone_layers(&self) -> usize;
    fn num_mtp_layers(&self) -> usize;

    fn total_layers(&self) -> usize {
        self.num_backbone_layers() + self.num_mtp_layers()
    }

    fn hidden_dim(&self) -> usize;
    fn moe_inter_dim(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn n_heads(&self) -> usize;
    fn head_dim(&self) -> usize;
    fn n_routed_experts(&self) -> usize;
    fn top_k(&self) -> usize;
    fn has_engram(&self) -> bool;
    fn has_hyper_connections(&self) -> bool;
    fn kv_layout(&self) -> KvArchLayout;
    fn special_tokens(&self) -> SpecialTokenIds;

    fn expert_dims(&self) -> ExpertDims {
        ExpertDims {
            hidden_dim: self.hidden_dim(),
            moe_inter_dim: self.moe_inter_dim(),
            n_routed_experts: self.n_routed_experts(),
            top_k: self.top_k(),
            expert_bytes_2bit_tp1: None,
        }
    }
}

/// Zero-sized descriptor for the `DeepSeek-V4.1-Flash` architecture.
///
/// Reuses KV, token, and expert layout constants directly from `dyalith-spec`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeepSeekV4FlashArch;

impl DeepSeekV4FlashArch {
    pub const MODEL_FAMILY: &'static str = "deepseek-v4.1-flash";
    pub const HIDDEN_DIM: usize = 5120;
    pub const MOE_INTER_DIM: usize = 2304;
    pub const VOCAB_SIZE: usize = 129_280;
    pub const N_HEADS: usize = 64;
    pub const N_ROUTED_EXPERTS: usize = 384;
    pub const TOP_K: usize = 6;
    pub const EXPERT_LAYOUT_2BIT_TP1: expert_layout::Expert2BitLayout =
        expert_layout::Expert2BitLayout::new(Self::HIDDEN_DIM, Self::MOE_INTER_DIM, 0);
}

impl ModelArchitecture for DeepSeekV4FlashArch {
    fn model_family(&self) -> &'static str {
        Self::MODEL_FAMILY
    }

    fn num_backbone_layers(&self) -> usize {
        kv_layout::NUM_BACKBONE_LAYERS
    }

    fn num_mtp_layers(&self) -> usize {
        kv_layout::NUM_MTP_LAYERS
    }

    fn hidden_dim(&self) -> usize {
        Self::HIDDEN_DIM
    }

    fn moe_inter_dim(&self) -> usize {
        Self::MOE_INTER_DIM
    }

    fn vocab_size(&self) -> usize {
        Self::VOCAB_SIZE
    }

    fn n_heads(&self) -> usize {
        Self::N_HEADS
    }

    fn head_dim(&self) -> usize {
        kv_layout::HEAD_DIM
    }

    fn n_routed_experts(&self) -> usize {
        Self::N_ROUTED_EXPERTS
    }

    fn top_k(&self) -> usize {
        Self::TOP_K
    }

    fn has_engram(&self) -> bool {
        true
    }

    fn has_hyper_connections(&self) -> bool {
        true
    }

    fn kv_layout(&self) -> KvArchLayout {
        KvArchLayout {
            num_backbone_layers: kv_layout::NUM_BACKBONE_LAYERS,
            num_mtp_layers: kv_layout::NUM_MTP_LAYERS,
            head_dim: kv_layout::HEAD_DIM,
            index_head_dim: kv_layout::INDEX_HEAD_DIM,
            window_size: kv_layout::WINDOW_SIZE,
            window_ring_cap: kv_layout::WINDOW_RING_CAP,
            kv_source_ratios: &kv_layout::KV_SOURCE_RATIOS,
        }
    }

    fn special_tokens(&self) -> SpecialTokenIds {
        // `bos`/`eos`/`eot` remain `None` until promoted into `dyalith_spec::tokens`.
        SpecialTokenIds {
            think_start: tokens::THINK_START_ID,
            think_end: tokens::THINK_END_ID,
            bos: None,
            eos: None,
            eot: None,
        }
    }

    fn expert_dims(&self) -> ExpertDims {
        ExpertDims {
            hidden_dim: Self::HIDDEN_DIM,
            moe_inter_dim: Self::MOE_INTER_DIM,
            n_routed_experts: Self::N_ROUTED_EXPERTS,
            top_k: Self::TOP_K,
            expert_bytes_2bit_tp1: Some(Self::EXPERT_LAYOUT_2BIT_TP1.vram_slot_bytes()),
        }
    }
}

/// Data-driven MoE architecture descriptor for generic families (e.g., Qwen-MoE, Llama-MoE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenericMoeDescriptor {
    pub model_family: &'static str,
    pub num_backbone_layers: usize,
    pub num_mtp_layers: usize,
    pub hidden_dim: usize,
    pub moe_inter_dim: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub top_k: usize,
    pub has_engram: bool,
    pub has_hyper_connections: bool,
    pub kv_layout: KvArchLayout,
    pub special_tokens: SpecialTokenIds,
    pub expert_bytes_2bit_tp1: Option<usize>,
}

impl ModelArchitecture for GenericMoeDescriptor {
    fn model_family(&self) -> &'static str {
        self.model_family
    }

    fn num_backbone_layers(&self) -> usize {
        self.num_backbone_layers
    }

    fn num_mtp_layers(&self) -> usize {
        self.num_mtp_layers
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn moe_inter_dim(&self) -> usize {
        self.moe_inter_dim
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn n_heads(&self) -> usize {
        self.n_heads
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn n_routed_experts(&self) -> usize {
        self.n_routed_experts
    }

    fn top_k(&self) -> usize {
        self.top_k
    }

    fn has_engram(&self) -> bool {
        self.has_engram
    }

    fn has_hyper_connections(&self) -> bool {
        self.has_hyper_connections
    }

    fn kv_layout(&self) -> KvArchLayout {
        self.kv_layout
    }

    fn special_tokens(&self) -> SpecialTokenIds {
        self.special_tokens
    }

    fn expert_dims(&self) -> ExpertDims {
        ExpertDims {
            hidden_dim: self.hidden_dim,
            moe_inter_dim: self.moe_inter_dim,
            n_routed_experts: self.n_routed_experts,
            top_k: self.top_k,
            expert_bytes_2bit_tp1: self.expert_bytes_2bit_tp1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn describe_arch<M: ModelArchitecture>(
        m: &M,
    ) -> (&'static str, usize, usize, usize, bool, bool, &'static [usize]) {
        (
            m.model_family(),
            m.total_layers(),
            m.hidden_dim(),
            m.n_routed_experts(),
            m.has_engram(),
            m.has_hyper_connections(),
            m.kv_layout().kv_source_ratios,
        )
    }

    fn assert_arch_bounds<M: ModelArchitecture + Copy>() {}

    #[test]
    fn deepseek_v4_flash_matches_spec_constants() {
        let arch = DeepSeekV4FlashArch;
        assert_eq!(arch.model_family(), "deepseek-v4.1-flash");
        assert_eq!(arch.num_backbone_layers(), kv_layout::NUM_BACKBONE_LAYERS);
        assert_eq!(arch.num_mtp_layers(), kv_layout::NUM_MTP_LAYERS);
        assert_eq!(arch.total_layers(), kv_layout::TOTAL_LAYERS);
        assert_eq!(arch.hidden_dim(), 5120);
        assert_eq!(arch.moe_inter_dim(), 2304);
        assert_eq!(arch.vocab_size(), 129_280);
        assert_eq!(arch.n_heads(), 64);
        assert_eq!(arch.head_dim(), kv_layout::HEAD_DIM);
        assert_eq!(arch.n_routed_experts(), 384);
        assert_eq!(arch.top_k(), 6);
        assert!(arch.has_engram());
        assert!(arch.has_hyper_connections());

        let kv = arch.kv_layout();
        assert_eq!(
            kv,
            KvArchLayout {
                num_backbone_layers: kv_layout::NUM_BACKBONE_LAYERS,
                num_mtp_layers: kv_layout::NUM_MTP_LAYERS,
                head_dim: kv_layout::HEAD_DIM,
                index_head_dim: kv_layout::INDEX_HEAD_DIM,
                window_size: kv_layout::WINDOW_SIZE,
                window_ring_cap: kv_layout::WINDOW_RING_CAP,
                kv_source_ratios: &kv_layout::KV_SOURCE_RATIOS,
            }
        );

        let toks = arch.special_tokens();
        assert_eq!(toks.think_start, tokens::THINK_START_ID);
        assert_eq!(toks.think_end, tokens::THINK_END_ID);
        assert_eq!(toks.bos, None);
        assert_eq!(toks.eos, None);
        assert_eq!(toks.eot, None);

        let exp = DeepSeekV4FlashArch::EXPERT_LAYOUT_2BIT_TP1;
        assert_eq!(exp.w1_bytes, expert_layout::EXP_W1_BYTES);
        assert_eq!(exp.raw_s1_u8_bytes(), expert_layout::EXP_S1_BYTES);
        assert_eq!(exp.w2_bytes, expert_layout::EXP_W2_BYTES);
        assert_eq!(exp.raw_s2_u8_bytes(), expert_layout::EXP_S2_BYTES);
        assert_eq!(
            exp.w1_bytes * 2 + exp.raw_s1_u8_bytes() * 2 + exp.w2_bytes + exp.raw_s2_u8_bytes(),
            expert_layout::EXP_TOTAL_BYTES
        );
        assert_eq!(
            arch.moe_inter_dim() * (arch.hidden_dim() / 4),
            expert_layout::EXP_Q2_W1_BYTES
        );
        assert_eq!(
            arch.hidden_dim() * (arch.moe_inter_dim() / 4),
            expert_layout::EXP_Q2_W2_BYTES
        );
        assert_eq!(
            arch.expert_dims(),
            ExpertDims {
                hidden_dim: 5120,
                moe_inter_dim: 2304,
                n_routed_experts: 384,
                top_k: 6,
                expert_bytes_2bit_tp1: Some(exp.vram_slot_bytes()),
            }
        );
    }

    #[test]
    fn generic_dispatch_supports_deepseek_and_synthetic_qwen_moe() {
        const QWEN_RATIOS: &[usize] = &[1];
        let qwen = GenericMoeDescriptor {
            model_family: "qwen-moe-synthetic",
            num_backbone_layers: 28,
            num_mtp_layers: 0,
            hidden_dim: 2048,
            moe_inter_dim: 1408,
            vocab_size: 151_936,
            n_heads: 16,
            head_dim: 128,
            n_routed_experts: 60,
            top_k: 4,
            has_engram: false,
            has_hyper_connections: false,
            kv_layout: KvArchLayout {
                num_backbone_layers: 28,
                num_mtp_layers: 0,
                head_dim: 128,
                index_head_dim: 0,
                window_size: 0,
                window_ring_cap: 0,
                kv_source_ratios: QWEN_RATIOS,
            },
            special_tokens: SpecialTokenIds {
                think_start: 151_667,
                think_end: 151_668,
                bos: Some(151_643),
                eos: Some(151_645),
                eot: None,
            },
            expert_bytes_2bit_tp1: None,
        };

        const DS_RATIOS: &[usize] = &kv_layout::KV_SOURCE_RATIOS;
        assert_eq!(
            describe_arch(&DeepSeekV4FlashArch),
            (
                "deepseek-v4.1-flash",
                kv_layout::TOTAL_LAYERS,
                5120,
                384,
                true,
                true,
                DS_RATIOS,
            )
        );
        assert_eq!(
            describe_arch(&qwen),
            ("qwen-moe-synthetic", 28, 2048, 60, false, false, QWEN_RATIOS)
        );
        assert_eq!(qwen.expert_dims().expert_bytes_2bit_tp1, None);
        assert_eq!(qwen.special_tokens().bos, Some(151_643));
        assert_eq!(qwen.special_tokens().eos, Some(151_645));
    }

    #[test]
    fn architecture_types_are_copy_send_sync_static() {
        assert_arch_bounds::<DeepSeekV4FlashArch>();
        assert_arch_bounds::<GenericMoeDescriptor>();
    }
}
