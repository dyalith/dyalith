//! Dyalith exact vocab-shard sampling, speculative tree verification, zero-entropy coupling, and steering.

pub mod sampling;
pub mod univer_caltree;
pub mod zero_entropy_spec;

pub use zero_entropy_spec::{
    expected_tokens_per_round, normalized_entropy_and_top1, ze_bonus_sample, ze_draft_sample,
    ze_verify_batch, ze_verify_step, AdaptiveDraftWindow, DraftWindowConfig, DraftWindowReason,
    ExactSparseDist, ExecutionTier, Philox4x32, WindowDecision, WindowObservation,
    ZeCouplingMode, ZeStepOutcome, ZeVerifyBatchOutcome,
};
