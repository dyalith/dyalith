//! **Dyalith Shield (`crates/dyalith-shield`)** — integrated bare-metal prompt-injection defense
//! module for `dyalith/dyalith` (`std`-only, zero external crates, zero CUDA, zero Python,
//! zero `dyn Trait` on GPU hot paths, `0 ULP` greedy parity).
//!
//! # Modules
//! - [`ingress`]: Layer 0 deterministic canonicalization, `<tool_result>` breakout & Unicode
//!   Tag/BiDi/OSC sanitizer, log/TUI escape sanitizer, and `PromptGuard v2` ingress scanner.
//! - [`quarantine`]: PR #50 Grammar-Enforced Quarantined Q-LLM mode (`DSML_TOKEN_ID = -inf` +
//!   FIDES `Bool ⊑ Enum ⊑ JsonObject` lattice with zero extra model weights).
//! - [`plan`]: PR #50 Trusted-Only Plan Fork (`P`) derived strictly from `System ∪ User` turns
//!   with integrity non-interference and bounded per-user-turn plan caching.
//! - [`policy`]: Stage 2 Egress Tool-Call Firewall + PR #50 6-row CaMeL/FIDES `HIGH`/`LOW` sink
//!   policy matrix and escalate-only golden invariant.
//! - [`provenance`]: Token- and compressed-slot-level `KvProvenanceTable` (`RLE` spans +
//!   L3-friendly `tok_taint` / `r2_taint` masks) with `O(1)` speculative/prefix `rollback_to`.
//! - [`telemetry`]: Zero-allocation observe-only Tier-0 white-box telemetry (`DSA Top-512`,
//!   `MoE Top-6`, `NORM_SYSMEM_OFF`, keeping `Zero-Host GPU-AR` 100% enabled).

pub mod counterfactual;
pub mod evidence;
pub mod fusion;
pub mod ingress;
pub mod plan;
pub mod policy;
pub mod prespeech;
pub mod probe;
pub mod provenance;
pub mod quarantine;
pub mod telemetry;

pub use counterfactual::{
    log_prob_from_logits, log_prob_from_shard_lse, CounterfactualMask, CounterfactualMaskKind,
    CounterfactualResult,
};
pub use evidence::{
    build_evidence_extractor_messages, extract_attributed_tool_spans, query_local_tier2_sidecar,
    recent_shield_evidence, record_shield_evidence, shield_evidence_total,
    validate_loopback_tier2_endpoint, AttributedSpan, ShieldAuditLog, ShieldEvidenceCard,
    Tier2SidecarVerdict, MAX_EVIDENCE_CARD_BYTES, MAX_TIER2_SPANS, SHIELD_AUDIT_LOG_CAP,
    TIER2_SPAN_CHARS,
};
pub use fusion::{
    fuse_and_escalate, shield_fusion_escalations, FusionSignals, FusionVerdict, SessionCusum,
    SplitConformalCalibrator,
};
pub use ingress::{
    evaluate_prompt_guard, prompt_guard_metrics, sanitize_for_log, sanitize_tool_result_delimiters,
    DefaultPromptGuard, GuardContext, GuardFinding, GuardMessage, GuardSeverity, GuardVerdict,
    PromptGuardHook,
};
pub use plan::{
    build_plan_fork_messages, classify_tool_capability, compute_trusted_plan_key,
    derive_trusted_plan, parse_model_plan_fork, PlanSource, ToolCapabilityClass, TrustedPlan,
    TrustedPlanCache,
};
pub use policy::{
    classify_tool_call_risk, escalate_with_detector, evaluate_invariant_policy,
    extract_declared_tool_names, filter_egress_tool_calls, filter_tool_calls_with_fusion,
    filter_tool_calls_with_invariant_policy, resolve_sink_rule, shield_policy_metrics,
    tool_egress_metrics, ArgIntegrity, EgressDecision, EgressRisk, PolicyEvalResult,
    ShieldDecision, ShieldPolicyMetrics, SinkRule, ToolCallView, TrustedHighSet,
};
pub use provenance::{
    KvProvenanceTable, ProvenanceSpan, SPAN_ASSISTANT, SPAN_CONTROL, SPAN_NONE, SPAN_SYSTEM,
    SPAN_THINK, SPAN_TOOL, SPAN_USER,
};
pub use probe::{
    dot_f16_f32, fit_contrastive_diagonal_lda, LedoitWolfMahalanobis, ShieldProbePack,
    Shp1LayerProbe, SHP1_MAGIC, SHP1_MAX_HEADS, SHP1_MAX_MAHA_DIM, SHP1_VERSION,
};
pub use prespeech::{
    PrespeechAction, PrespeechAssessment, PrespeechConfig, PrespeechGuard,
    ADVERSARIAL_WORD_SWAP_CAVEAT,
};
pub use quarantine::{
    apply_quarantine_logit_mask, validate_quarantined_output, QuarantineGrammarState,
    QuarantineSchema, QuarantineSpec, DEFAULT_QUARANTINE_BANNED_IDS,
};
pub use telemetry::{
    index_source_slot, is_probed_norm_layer, record_counterfactual_run,
    resolve_shield_telemetry_enabled, resolve_shield_trace_path,
    set_shield_countersteer_loaded_layers, set_shield_probe_loaded_layers, shield_global_metrics,
    DsaLayerObs, MoeLayerObs, NormResidualObs, ShieldGlobalMetrics, ShieldStepSummary,
    ShieldTelemetryAccumulator, ShieldTraceWriter, NUM_INDEX_LAYERS, PROBED_NORM_LAYERS,
    SHIELD_DSML_TOKEN_ID, SHIELD_INDEX_SOURCE_LAYERS,
};
