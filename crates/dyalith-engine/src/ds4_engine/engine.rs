use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use dyalith_brain::brain_store::{
    BrainContainer, BrainFileSummary, BrainFingerprint, KvShadowCache, KvStateCacheSnapshot,
    KvStateFingerprint, KvStateHeader, KvStateSlotSnapshot, KvStateSnapshot, SHADOW_MIN_TOKENS_DEFAULT,
    STATE_VERSION, SYS_PREFIX_MIN_TOKENS_DEFAULT, ShadowCheckpoint, brain_file_path, list_brains_in_dir,
    now_unix_secs, resolve_state_dir, resolve_state_max_shadow_bytes, resolve_state_persist_enabled,
    sha256_hex, state_file_path, validate_brain_name,
};
use dyalith_runtime::multi_volta::{
    AllReduceHub, EXP_IQ2_TOTAL_BYTES, EXP_S1_BYTES, EXP_S2_BYTES, EXP_W1_BYTES, EXP_W2_BYTES,
};
use dyalith_config::maya_config::{
    ENGRAM_RAM_GIB, KvMode, MayaConfig, NATIVE_MAX_CONTEXT, ReasoningEffort, ResourceBudget,
    SamplingParams, compute_resource_budget, json_quote, read_host_ram_info,
};
use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
use dyalith_hal_nvrm::volta_dev::enumerate_cards;
use dyalith_kv::kv_store::{
    CERT_DSA_BLOCK_LEN, CED_DECODER_START_LAYER, CED_DECODER_TAIL_MIN, CONT_BATCH_MAX_M,
    CONT_BATCH_MAX_SLOTS, ContKvRegion, KV_SOURCE_RATIOS, KvStore, NUM_BACKBONE_LAYERS, TOTAL_LAYERS,
    TurboQuant4mArchive, WINDOW_RING_CAP, WINDOW_SIZE,
};
use dyalith_sampling::sampling::{
    AblationVector, FocusSteerVectors, HashCopyDrafter, HybridDraftTree, Rng64, SamDrafter, SparseDist,
    ThinkStreamSplitter, adjust_tree_budget_for_moe_hit, compute_tree_theta_and_budgets,
    draft_prompt_lookup,
};
use dyalith_sampling::univer_caltree::{
    CalTreeEdgeCtx, TetrisSlotCand, allocate_tetris_cont_batch, resolve_cont_batch_dspark_enabled,
};
use dyalith_tokenizer::ds4_tokenizer::{
    DSML_TOKEN_ID, Ds4Tokenizer, ENGRAM_HASH_COLS, EOS_TOKEN_ID, EOT_TOKEN_ID, EngramHashState,
    THINK_END_ID,
};
use dyalith_shield::{
    CounterfactualMask, KvProvenanceTable, ShieldProbePack, SPAN_ASSISTANT, SPAN_THINK, SPAN_USER,
};
use dyalith_formats::safetensors::{SafeTensorsSet, bf16_to_f32, f32_to_f16};

use super::compute_expert_ranges;
use super::cli_compat::preload_engram_shards_to_ram;
use super::constants::{DECODE_MAX_M, DSPARK_BLOCK, EXACT_MOE_MAX_M, HIDDEN_DIM, N_ROUTED_EXPERTS};
use super::cont_batch::{
    ANCHOR_DECODE_STRIDE, ANCHOR_PREFILL_STRIDE, ActivePrefillGuard, CONT_CANCEL_RESUME_MIN_TOKENS,
    ContBatchAttnSpec, ContBatchPlanner, ContBatchShared, ContBatchSlotSlice, ContBatchStepPlan,
    ContInterleavePolicy, EngineRuntime, JobSharedMeta, KvRewindPlan, LoadBrainOp, PARTIAL_LCP_MIN_TOKENS,
    ResetSlotOp, SaveBrainOp, SlotSelectMatch, WorkerBus, WorkerOp, is_fatal_gpu_error,
    plan_cont_prefill_chunk_ced, plan_exact_kv_rewind_with_ced, resolve_cont_batch_enabled,
    select_cont_slot_for_prompt_for_tenant, select_slot_for_prompt_with_partial_lcp_for_tenant,
    should_preserve_cancelled_cont_prefill, slot_continuation_lcp,
};
use super::planners::{
    OBS23_WARM_DELTA_MIN_TOKENS, PrefillDispatchMode, is_short_helper_request,
    resolve_adaptive_dspark_limits, resolve_ced_prefill_bounds, resolve_helper_cache_freeze_enabled,
    resolve_inline_ced_tail_start, resolve_med_delta_fast_enabled, resolve_med_delta_prefill_plan,
    resolve_pr38_warm_delta_flags,
};
use super::rank_ctx::{ExpertPoolKind, RankCtx};
use super::spec_tree::SpecTreeMeta;
use super::turbo_spec::{
    build_ds4_margin_protection, ds4_brain_to_nvme_snapshot, ds4_nvme_snapshot_to_brain,
    open_ds4_nvme_prefix_tier,
};
use super::types::{
    BrainIngestRequest, BrainIngestResult, EngineMetricsSnapshot, GenerateRequest, GenerateStats,
    GpuTelemetry, MetricsCounters, PromptInput, RECENT_REQUESTS_CAP, RecentRequestEntry,
    StateCheckpointReport, StateRestoreReport, StreamEvent, probe_gpu_telemetry, push_recent_request,
};
use super::weight_loader::{embed_row_to_bf16_bytes, f32_bytes};

/// Persistent multi-GPU (`TP = 1..4`) bare-metal Volta inference engine (`0` CUDA, `0` crates).
pub struct Ds4Engine {
    started_at: Instant,
    cfg_snap: Arc<RwLock<MayaConfig>>,
    budget_snap: Arc<RwLock<ResourceBudget>>,
    /// Lock-free snapshot of `(slot_id, brain_name, pos)` powering `< 5 ms` `GET /v1/brains` under full GPU load!
    slot_meta_snap: Arc<RwLock<Vec<(usize, Option<String>, usize)>>>,
    /// Per-step atomic live token counter (`OBS-05`): ticks up during streaming before request completion!
    live_tokens_generated: Arc<AtomicU64>,
    req_log_seq: Arc<AtomicU64>,
    /// Bounded 64-entry metadata-only recent requests ring buffer (`GET /api/recent_requests`, zero prompt text!).
    recent_requests: Arc<Mutex<VecDeque<RecentRequestEntry>>>,
    metrics: Arc<Mutex<MetricsCounters>>,
    gpu_cache: Arc<Mutex<(Instant, Vec<GpuTelemetry>)>>,
    /// OBS-14 P0: Set immediately on any unrecoverable GPU semaphore timeout / rank fault so `/health`
    /// returns `503 Service Unavailable` and queued requests fail fast before `exit(1)` triggers `systemd` restart!
    engine_fatal: Arc<AtomicBool>,
    engine_fatal_reason: Arc<Mutex<Option<String>>>,
    /// PR #34 Pillar 1: Non-blocking multi-slot admission queue & live continuous-batch counters!
    cont_shared: Arc<ContBatchShared>,
    runtime: Mutex<EngineRuntime>,
}

impl Ds4Engine {
    /// Boot the persistent engine across `cfg.gpus`, resolving `--expert-slots auto`, loading
    /// optional `--ablate` GGUF control vector, preloading Engram if requested, and parking worker
    /// threads cleanly on a `Condvar` (`0%` idle CPU!).
    pub fn start(cfg: MayaConfig) -> Result<Arc<Self>, String> {
        cfg.validate()?;
        if cfg.preload_engram && !cfg.ram_skip_engram {
            preload_engram_shards_to_ram(&cfg.model_dir)?;
        }
        let t_open = Instant::now();
        let tok = Arc::new(Ds4Tokenizer::from_model_dir(&cfg.model_dir)?);
        let weights = Arc::new(SafeTensorsSet::open_dir(&cfg.model_dir)?);
        println!(
            "  [ENGINE] Indexed {} ({} shards, {} tensors, profile={}) + Tokenizer in {:.2}s",
            if weights.is_maya_iq2() { "Maya-S IQ2_XXS" } else { "SafeTensors MXFP4" },
            weights.shards.len(),
            weights.tensors.len(),
            weights.expert_profile.is_some(),
            t_open.elapsed().as_secs_f64()
        );
        let engine_fatal = Arc::new(AtomicBool::new(false));
        let engine_fatal_reason = Arc::new(Mutex::new(None));
        let cont_enabled = resolve_cont_batch_enabled() && cfg.parallel > 1;
        let cont_shared = Arc::new(ContBatchShared::new(cont_enabled, cfg.parallel.max(1)));
        let (rt, budget, ab_name) = Self::spawn_runtime(
            cfg.clone(),
            tok,
            weights,
            Arc::clone(&engine_fatal),
            Arc::clone(&engine_fatal_reason),
            Arc::clone(&cont_shared),
        )?;
        let shadow_init = rt.shadow_cache.stats();
        let sys_prefix_init = rt.sys_prefix_cache.stats();
        let focus_loaded = rt.focus.is_some();
        let focus_layers = rt.focus.as_ref().map(|f| f.active_layer_count()).unwrap_or(0);
        let focus_default_scale = if cfg.focus_scale > 1e-6 {
            cfg.focus_scale
        } else {
            rt.focus.as_ref().map(|f| f.default_scale).unwrap_or(0.0)
        };
        let slot_meta_init: Vec<(usize, Option<String>, usize)> = (0..cfg.parallel.max(1))
            .map(|s| (s, None, 0))
            .collect();
        let metrics = Arc::new(Mutex::new(MetricsCounters {
            lru_capacity: budget.resolved_expert_slots_per_gpu,
            slot_positions: vec![0; cfg.parallel],
            slot_brains: vec![None; cfg.parallel],
            shadow_stats: shadow_init,
            sys_prefix_stats: sys_prefix_init,
            ablate_loaded: ab_name.is_some(),
            ablate_name: ab_name,
            focus_loaded,
            focus_layers,
            focus_default_scale,
            last_reasoning_effort: Some(cfg.default_reasoning_effort),
            ..MetricsCounters::default()
        }));
        let gpus_init = probe_gpu_telemetry(&cfg.gpus);
        let eng = Arc::new(Self {
            started_at: Instant::now(),
            cfg_snap: Arc::new(RwLock::new(cfg)),
            budget_snap: Arc::new(RwLock::new(budget)),
            slot_meta_snap: Arc::new(RwLock::new(slot_meta_init)),
            live_tokens_generated: Arc::new(AtomicU64::new(0)),
            req_log_seq: Arc::new(AtomicU64::new(1)),
            recent_requests: Arc::new(Mutex::new(VecDeque::with_capacity(RECENT_REQUESTS_CAP))),
            metrics,
            gpu_cache: Arc::new(Mutex::new((Instant::now(), gpus_init))),
            engine_fatal,
            engine_fatal_reason,
            cont_shared,
            runtime: Mutex::new(rt),
        });
        // PR #35 Pillar 2: Non-blocking startup auto-restore of `"VTKV0001"` hot KV state from `/dev/shm`!
        if resolve_state_persist_enabled() {
            let dir = resolve_state_dir();
            if let Err(e) = eng.restore_state_from_dir(&dir, true) {
                eprintln!("  [STATE-RESTORE] WARNING: non-fatal restore error ({e}) — continuing with clean KV");
            }
        }
        Ok(eng)
    }

    pub fn is_fatal(&self) -> bool {
        self.engine_fatal.load(Ordering::Acquire)
    }

    pub fn fatal_reason(&self) -> Option<String> {
        self.engine_fatal_reason.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn spawn_runtime(
        cfg: MayaConfig,
        tok: Arc<Ds4Tokenizer>,
        weights: Arc<SafeTensorsSet>,
        fatal_flag: Arc<AtomicBool>,
        fatal_reason: Arc<Mutex<Option<String>>>,
        cont_shared: Arc<ContBatchShared>,
    ) -> Result<(EngineRuntime, ResourceBudget, Option<String>), String> {
        let tp = cfg.gpus.len();
        let cards = enumerate_cards().unwrap_or_default();
        let gpu_mib = cards
            .iter()
            .find(|c| c.minor as usize == cfg.gpus[0])
            .map(|c| c.fb_mib as usize)
            .unwrap_or(32768);
        let exp_ranges = compute_expert_ranges(&cfg.gpus, &cards, N_ROUTED_EXPERTS);
        let is_hetero_ep = exp_ranges.iter().any(|&(_, l)| l != exp_ranges[0].1);
        if is_hetero_ep {
            let split_vec: Vec<usize> = exp_ranges.iter().map(|&(_, l)| l).collect();
            println!(
                "  [EP-SPLIT] Auto-detected heterogeneous Volta fleet -> balanced expert partition {:?}",
                split_vec
            );
        }
        let ram = read_host_ram_info();
        let budget = compute_resource_budget(&cfg, gpu_mib, ram);
        let expert_slots = budget.resolved_expert_slots_per_gpu;

        let ablation = match &cfg.ablate_path {
            Some(p) if !p.trim().is_empty() => {
                let ab = AblationVector::load_gguf(p)?;
                println!(
                    "  [ABLATE] Loaded GGUF control vector '{}' (dim={}, fit_layer={}, default_scale={:.2}, active_default={})",
                    ab.name,
                    ab.dir.len(),
                    ab.fit_layer,
                    ab.default_scale,
                    cfg.ablate_default
                );
                Some(Arc::new(ab))
            }
            _ => None,
        };
        let ab_name = ablation.as_ref().map(|a| a.name.clone());

        let focus_spec = cfg
            .focus_file
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .or_else(|| std::env::var("VOLTA_FOCUS_FILE").ok().filter(|s| !s.trim().is_empty()))
            .or_else(|| std::env::var("XOLOTL_STEER").ok().filter(|s| !s.trim().is_empty()));
        let focus = match focus_spec {
            Some(ref spec) => {
                let fv = FocusSteerVectors::load_file_spec(spec, HIDDEN_DIM, NUM_BACKBONE_LAYERS)?;
                println!(
                    "  [FOCUS] Loaded STR1 steering vectors '{}' (dim={}, active_layers={}/{}, default_scale={:.2}, opt_in=true)",
                    fv.name,
                    fv.hidden_dim,
                    fv.active_layer_count(),
                    fv.num_layers,
                    if cfg.focus_scale > 1e-6 { cfg.focus_scale } else { fv.default_scale }
                );
                Some(Arc::new(fv))
            }
            None => None,
        };

        // PR #52 Pillar 2: Opt-in encoder-side `CounterSteer` ("STR1" vectors, applied strictly
        // to `Tool` prefill rows on encoder layers `0..CED_DECODER_START_LAYER`, default scale 0.0 = OFF).
        let countersteer_spec = cfg
            .shield_countersteer_file
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.to_string())
            .or_else(|| {
                std::env::var("VOLTA_SHIELD_COUNTERSTEER_FILE")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
        let shield_countersteer: Option<Arc<FocusSteerVectors>> = match countersteer_spec {
            Some(ref spec) => match FocusSteerVectors::load_file_spec(spec, HIDDEN_DIM, NUM_BACKBONE_LAYERS) {
                Ok(cs) => {
                    let nl = cs.active_layer_count();
                    dyalith_shield::set_shield_countersteer_loaded_layers(nl);
                    println!(
                        "  [DYALITH-SHIELD] Loaded CounterSteer STR1 '{}' ({nl} active layers, scale={:.2}, encoder-tool-only)",
                        cs.name,
                        cfg.shield_countersteer_scale
                    );
                    Some(Arc::new(cs))
                }
                Err(e) => {
                    eprintln!("  [DYALITH-SHIELD] WARNING: failed to load CounterSteer '{spec}': {e}");
                    dyalith_shield::set_shield_countersteer_loaded_layers(0);
                    None
                }
            },
            None => {
                dyalith_shield::set_shield_countersteer_loaded_layers(0);
                None
            }
        };

        let hub = AllReduceHub::new(tp);
        let n_tq_slots = cfg.parallel.max(1);
        let slot_tq_archives: Vec<Arc<TurboQuant4mArchive>> =
            (0..n_tq_slots).map(|_| Arc::new(TurboQuant4mArchive::new())).collect();
        let shared_cpu_pool = SharedCpuMoePool::new(tp);

        // PR #20: Pin shared `mtp.2.markov_head.embed.weight` (66 MiB pre-converted FP16) AND `embed.weight`
        // (1.23 GiB BF16 when host RAM >= 64 GiB) ONCE across all ranks -> 0 disk faults after `evict_expert_page_cache()`!
        let pin_emb_on = std::env::var("VOLTA_PIN_EMBED").map(|v| v != "0").unwrap_or(true);
        let markov_emb_f16: Option<Arc<Vec<u16>>> = if pin_emb_on && cfg.use_dspark && cfg.num_layers == NUM_BACKBONE_LAYERS {
            if let Ok((_, raw_m)) = weights.bytes("mtp.2.markov_head.embed.weight") {
                let n_el = raw_m.len() / 2;
                let mut f16_vec = vec![0u16; n_el];
                let src_addr = raw_m.as_ptr() as usize;
                let dst_addr = f16_vec.as_mut_ptr() as usize;
                let t_m = Instant::now();
                shared_cpu_pool.parallel_for(0, n_el, 65_536, |lo, hi| unsafe {
                    let sp = src_addr as *const u8;
                    let dp = dst_addr as *mut u16;
                    for i in lo..hi {
                        let bv = u16::from_le_bytes([*sp.add(i * 2), *sp.add(i * 2 + 1)]);
                        *dp.add(i) = f32_to_f16(bf16_to_f32(bv));
                    }
                });
                println!(
                    "  [PIN-RAM] Shared markov_head.embed ({:.1} MiB FP16) pinned in {:.2}s (0 decode disk faults!)",
                    (n_el * 2) as f64 / 1048576.0,
                    t_m.elapsed().as_secs_f64()
                );
                Some(Arc::new(f16_vec))
            } else {
                None
            }
        } else {
            None
        };
        let embed_bf16: Option<Arc<Vec<u16>>> = if pin_emb_on && ram.total_gib >= 64.0 {
            if let Ok((einfo, raw_e)) = weights.bytes("embed.weight") {
                if einfo.shape.len() == 2 && einfo.shape[1] == HIDDEN_DIM {
                    let n_rows = einfo.shape[0];
                    let mut bf_vec = vec![0u16; n_rows * HIDDEN_DIM];
                    let dst_addr = bf_vec.as_mut_ptr() as usize;
                    let src_addr = raw_e.as_ptr() as usize;
                    let src_len = raw_e.len();
                    let dtype = einfo.dtype;
                    let t_e = Instant::now();
                    shared_cpu_pool.parallel_for(0, n_rows, 512, |lo, hi| unsafe {
                        let raw_s = std::slice::from_raw_parts(src_addr as *const u8, src_len);
                        let dst_b = std::slice::from_raw_parts_mut(
                            (dst_addr as *mut u8).add(lo * HIDDEN_DIM * 2),
                            (hi - lo) * HIDDEN_DIM * 2,
                        );
                        for (j, r) in (lo..hi).enumerate() {
                            embed_row_to_bf16_bytes(dtype, raw_s, r, &mut dst_b[j * HIDDEN_DIM * 2..(j + 1) * HIDDEN_DIM * 2]);
                        }
                    });
                    println!(
                        "  [PIN-RAM] Shared embed.weight ({:.2} GiB BF16, {n_rows}x{HIDDEN_DIM}) pinned in {:.2}s",
                        (n_rows * HIDDEN_DIM * 2) as f64 / 1073741824.0,
                        t_e.elapsed().as_secs_f64()
                    );
                    Some(Arc::new(bf_vec))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let bus = Arc::new((
            Mutex::new(WorkerBus { seq: 0, shutdown: false, job: None, op: None }),
            Condvar::new(),
        ));
        let (init_tx, init_rx) = mpsc::channel::<Result<(), String>>();
        let mut handles = Vec::with_capacity(tp);

        for (rank, &gpu_id) in cfg.gpus.iter().enumerate() {
            let (e_start, e_loc) = exp_ranges[rank];
            let w_arc = Arc::clone(&weights);
            let emb_arc = embed_bf16.clone();
            let mkv_arc = markov_emb_f16.clone();
            let t_arc = Arc::clone(&tok);
            let h_arc = Arc::clone(&hub);
            let tq_arcs: Vec<Arc<TurboQuant4mArchive>> = slot_tq_archives.iter().map(Arc::clone).collect();
            let cp_arc = Arc::clone(&shared_cpu_pool);
            let b_arc = Arc::clone(&bus);
            let ab_arc = ablation.clone();
            let fv_arc = focus.clone();
            let cs_arc = shield_countersteer.clone();
            let probe_path_opt = cfg
                .shield_probe_file
                .clone()
                .or_else(|| std::env::var("VOLTA_SHIELD_PROBE_FILE").ok().filter(|s| !s.trim().is_empty()));
            let shield_probe_arc: Option<Arc<ShieldProbePack>> = if rank == 0 {
                probe_path_opt.as_deref().and_then(|p| match ShieldProbePack::load_file(p) {
                    Ok(pack) => {
                        let nl = pack.active_layer_count();
                        dyalith_shield::set_shield_probe_loaded_layers(nl);
                        println!(
                            "  [DYALITH-SHIELD] Loaded SHP1 probe pack '{}' ({nl} layers, {} heads, maha={})",
                            p,
                            pack.n_heads,
                            pack.mahalanobis.is_some()
                        );
                        Some(Arc::new(pack))
                    }
                    Err(e) => {
                        eprintln!("  [DYALITH-SHIELD] WARNING: failed to load SHP1 '{p}': {e}");
                        None
                    }
                })
            } else {
                None
            };
            let itx = init_tx.clone();
            let cfg_c = cfg.clone();
            let fatal_c = Arc::clone(&fatal_flag);
            let fatal_rsn_c = Arc::clone(&fatal_reason);
            let cont_c = Arc::clone(&cont_shared);
            let exit_on_fatal = std::env::var("VOLTA_NO_EXIT_ON_FATAL").map(|v| v != "1").unwrap_or(true);
            let use_dspark_loaded = cfg.use_dspark && cfg.num_layers == NUM_BACKBONE_LAYERS;

            let mp_rank = build_ds4_margin_protection(&t_arc);
            let cfg_mtp_pruned = cfg_c.mtp_pruned_vocab;
            handles.push(thread::spawn(move || -> Result<(), String> {
                let t_init = Instant::now();
                let mut ctx = match RankCtx::init(
                    rank,
                    tp,
                    gpu_id,
                    e_start,
                    e_loc,
                    cfg_c.num_layers,
                    cfg_c.max_context,
                    cfg_c.effective_yarn_factor(),
                    cfg_c.kv_mode,
                    cfg_c.kv_format,
                    cfg_c.candidate_mult,
                    cfg_c.dsa_recency_eps,
                    cfg_c.dsa_head_filter,
                    cfg_c.fast_prefill,
                    cfg_c.cpu_cold_moe,
                    cfg_c.lru_admit_hits,
                    cfg_c.ram_skip_w,
                    cfg_c.parallel,
                    cfg_c.ram_skip_engram,
                    cfg_c.mmap_experts,
                    expert_slots,
                    cfg_c.prewarm_per_layer,
                    use_dspark_loaded,
                    ab_arc,
                    fv_arc,
                    cs_arc,
                    cfg_c.shield_countersteer_scale,
                    shield_probe_arc,
                    cfg_mtp_pruned,
                    mp_rank,
                    tq_arcs,
                    cp_arc,
                    Arc::clone(&w_arc),
                    emb_arc,
                    mkv_arc,
                    h_arc,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = itx.send(Err(e.clone()));
                        return Err(e);
                    }
                };
                let mut engram_state = match EngramHashState::build(&t_arc) {
                    Ok(es) => es,
                    Err(e) => {
                        let _ = itx.send(Err(e.clone()));
                        return Err(e);
                    }
                };
                if rank == 0 {
                    let exp_b = match &ctx.experts {
                        ExpertPoolKind::Exact2Bit(p2) => p2.layout.vram_slot_bytes() as f64,
                        ExpertPoolKind::Legacy(_) => {
                            if ctx.is_iq2 {
                                EXP_IQ2_TOTAL_BYTES as f64
                            } else {
                                (EXP_W1_BYTES * 2 + EXP_S1_BYTES * 2 + EXP_W2_BYTES + EXP_S2_BYTES) as f64
                            }
                        }
                    };
                    let fmt_lbl = if ctx.is_iq2 {
                        "Maya-S IQ2_XXS"
                    } else if ctx.experts.is_2bit() && ctx.mxfp4_tp {
                        "Native MXFP4 (PR24 P4+2bit TP=4)"
                    } else if ctx.experts.is_2bit() {
                        "Native MXFP4 (PR24 P4+2bit EP=4)"
                    } else {
                        "Native MXFP4"
                    };
                    println!(
                        "  [INIT] All {} Volta GPU(s) ready in {:.2}s | fmt={} | KV={:.1} MiB/GPU ({}/{}, max_ctx={}, yarn={:.2}) | ExpertPool={} slots/GPU ({:.2} GiB/GPU, {:.1} GiB total) | Parallel={}",
                        tp,
                        t_init.elapsed().as_secs_f64(),
                        fmt_lbl,
                        (ctx.kv.vram_bytes() as f64) / (1024.0 * 1024.0),
                        cfg_c.kv_mode.as_str(),
                        cfg_c.kv_format.as_str(),
                        cfg_c.max_context,
                        cfg_c.effective_yarn_factor(),
                        expert_slots,
                        (expert_slots as f64 * exp_b) / (1024.0 * 1024.0 * 1024.0),
                        ((tp * expert_slots) as f64 * exp_b) / (1024.0 * 1024.0 * 1024.0),
                        cfg_c.parallel,
                    );
                }
                let _ = itx.send(Ok(()));

                // Idle-sleeping persistent worker loop (`0%` CPU between requests!)
                let mut last_seq = 0u64;
                loop {
                    let op_opt = {
                        let (lock, cv) = &*b_arc;
                        let mut g = lock.lock().unwrap();
                        while g.seq == last_seq && !g.shutdown {
                            g = cv.wait(g).unwrap();
                        }
                        if g.shutdown {
                            break;
                        }
                        last_seq = g.seq;
                        g.op.clone()
                    };
                    let Some(op) = op_opt else { continue };
                    let trigger_fatal = |op_name: &str, err: &str| {
                        let is_hw = is_fatal_gpu_error(err);
                        let is_desync = tp > 1 && !err.contains("exceeds active GPU KV bank capacity");
                        if is_hw || is_desync {
                            let msg = format!("rank {rank} {op_name}: {err}");
                            if !fatal_c.swap(true, Ordering::SeqCst) {
                                *fatal_rsn_c.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg.clone());
                                eprintln!(
                                    "[FATAL] Unrecoverable GPU fault ({msg}) — /health=503, exiting(1) for systemd auto-recovery!"
                                );
                                let _ = std::io::stderr().flush();
                                let _ = std::io::stdout().flush();
                                if exit_on_fatal {
                                    thread::sleep(Duration::from_millis(50));
                                    std::process::exit(1);
                                }
                            }
                        }
                    };
                    match op {
                        WorkerOp::Generate(job) => {
                            let mut cur_job = Some(job);
                            while let Some(j) = cur_job.take() {
                                let tx_opt = if rank == 0 { j.event_tx.lock().unwrap().take() } else { None };
                                let res = execute_job_on_rank(
                                    &mut ctx,
                                    &mut engram_state,
                                    &w_arc,
                                    &t_arc,
                                    &cfg_c,
                                    &j,
                                    tx_opt.as_ref(),
                                    Some(&cont_c),
                                );
                                if let Err(ref e) = res {
                                    eprintln!("  [RANK {rank} ERROR] {e}");
                                    if rank == 0 {
                                        if let Some(ref tx) = tx_opt {
                                            let _ = tx.send(StreamEvent::Error(e.clone()));
                                        }
                                    }
                                    trigger_fatal("generate", e);
                                    break;
                                }
                                // Drain any late-arriving queued job atomically BEFORE releasing `workers_busy`!
                                if rank == 0 {
                                    let mut g = cont_c.inbox.lock().unwrap();
                                    let mut adm = cont_c.admitted_batch.lock().unwrap();
                                    adm.clear();
                                    if let Some(next_j) = g.pending.pop_front() {
                                        cont_c.pending_count.store(g.pending.len(), Ordering::Release);
                                        adm.push(next_j);
                                    } else {
                                        g.workers_busy = false;
                                        cont_c.counters.active_batch_size.store(0, Ordering::Relaxed);
                                        cont_c.inbox_cv.notify_all();
                                    }
                                }
                                ctx.hub.barrier();
                                {
                                    let adm = cont_c.admitted_batch.lock().unwrap();
                                    cur_job = adm.first().cloned();
                                }
                                ctx.hub.barrier();
                            }
                        }
                        WorkerOp::SaveBrain(sb) => {
                            let tx_opt = if rank == 0 { sb.done_tx.lock().unwrap().take() } else { None };
                            let res = ctx.export_slot_to_brain(sb.slot_id, &cfg_c, sb.meta_json.clone(), &sb.shared_ik);
                            if let Err(ref e) = res {
                                eprintln!("  [RANK {rank} SAVE_BRAIN ERROR] {e}");
                                // PR #40 (`OBS-30`): `export_slot_to_brain` always completes its cross-rank barrier,
                                // so software slot-validation mismatches MUST NOT trigger a fatal GPU fault exit!
                                if is_fatal_gpu_error(e) {
                                    trigger_fatal("save_brain", e);
                                }
                            }
                            if rank == 0 {
                                if let Some(tx) = tx_opt {
                                    match res {
                                        Ok(Some(c)) => {
                                            let _ = tx.send(Ok(c));
                                        }
                                        Ok(None) => {
                                            let _ = tx.send(Err("rank 0 export returned None".to_string()));
                                        }
                                        Err(e) => {
                                            let _ = tx.send(Err(e));
                                        }
                                    }
                                }
                            }
                        }
                        WorkerOp::LoadBrain(lb) => {
                            let tx_opt = if rank == 0 { lb.done_tx.lock().unwrap().take() } else { None };
                            let res = ctx.import_brain_into_slot(lb.slot_id, &lb.container, lb.ckpt.as_deref());
                            if let Err(ref e) = res {
                                eprintln!("  [RANK {rank} LOAD_BRAIN ERROR] {e}");
                                trigger_fatal("load_brain", e);
                            }
                            if rank == 0 {
                                if let Some(tx) = tx_opt {
                                    let _ = tx.send(res);
                                }
                            }
                        }
                        WorkerOp::ResetSlot(rs) => {
                            let tx_opt = if rank == 0 { rs.done_tx.lock().unwrap().take() } else { None };
                            let res = ctx.reset_slot_state(rs.slot_id);
                            if let Err(ref e) = res {
                                eprintln!("  [RANK {rank} RESET_SLOT ERROR] {e}");
                                trigger_fatal("reset_slot", e);
                            }
                            if rank == 0 {
                                if let Some(tx) = tx_opt {
                                    let _ = tx.send(res);
                                }
                            }
                        }
                    }
                    ctx.hub.barrier();
                }
                Ok(())
            }));
        }
        drop(init_tx);
        for _ in 0..tp {
            match init_rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(e),
                Err(_) => return Err("worker thread exited unexpectedly during init".to_string()),
            }
        }

        let n_slots = cfg.parallel.max(1);
        let shadow_max_bytes = cfg.kv_shadow_ram_gib.saturating_mul(1024 * 1024 * 1024);
        let sys_prefix_max_bytes = cfg.system_prefix_cache_mib.saturating_mul(1024 * 1024);
        let nvme_prefix_tier = match cfg
            .prefix_cache_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(dir) => match open_ds4_nvme_prefix_tier(
                dir,
                &cfg.model_dir,
                cfg.gpus.len(),
                cfg.kv_format.as_str(),
            ) {
                Ok(tier) => {
                    println!(
                        "  [NVME-PREFIX] Tier-3 persistent prefix cache active at '{dir}' (entries={})",
                        tier.stats().disk_entries
                    );
                    Some(tier)
                }
                Err(e) => {
                    eprintln!(
                        "  [NVME-PREFIX] WARNING: {e}; continuing without Tier-3 NVMe prefix cache"
                    );
                    None
                }
            },
            None => None,
        };
        Ok((
            EngineRuntime {
                cfg,
                tok,
                weights,
                ablation,
                focus,
                bus,
                handles,
                slot_prefixes: vec![Vec::new(); n_slots],
                slot_provenance: vec![KvProvenanceTable::new(); n_slots],
                slot_prompt_lens: vec![0usize; n_slots],
                slot_last_tick: vec![0u64; n_slots],
                slot_brains: vec![None; n_slots],
                slot_tenants: vec![0u64; n_slots],
                slot_focus_milli: vec![0i32; n_slots],
                slot_tick: 0,
                shadow_cache: KvShadowCache::new(shadow_max_bytes, SHADOW_MIN_TOKENS_DEFAULT),
                sys_prefix_cache: KvShadowCache::new_exact_prefix(
                    sys_prefix_max_bytes,
                    SYS_PREFIX_MIN_TOKENS_DEFAULT,
                ),
                nvme_prefix_tier,
                nvme_prefix_hits: 0,
                nvme_prefix_saves: 0,
            },
            budget,
            ab_name,
        ))
    }

    pub fn config(&self) -> MayaConfig {
        self.cfg_snap.read().unwrap().clone()
    }

    pub fn budget(&self) -> ResourceBudget {
        self.budget_snap.read().unwrap().clone()
    }

    pub fn tokenizer(&self) -> Arc<Ds4Tokenizer> {
        self.runtime.lock().unwrap().tok.clone()
    }

    /// Non-blocking live telemetry snapshot (never waits for an in-flight generation!).
    pub fn metrics(&self) -> EngineMetricsSnapshot {
        let cfg = self.cfg_snap.read().unwrap().clone();
        let budget = self.budget_snap.read().unwrap().clone();
        let mc = self.metrics.lock().unwrap().clone();
        let live_toks = self
            .live_tokens_generated
            .load(Ordering::Relaxed)
            .max(mc.total_tokens_generated);
        let gpus = {
            let mut gc = self.gpu_cache.lock().unwrap();
            if gc.0.elapsed() >= Duration::from_secs(1) || gc.1.is_empty() {
                gc.1 = probe_gpu_telemetry(&cfg.gpus);
                gc.0 = Instant::now();
            }
            gc.1.clone()
        };
        let host_ram = read_host_ram_info();
        EngineMetricsSnapshot {
            uptime_sec: self.started_at.elapsed().as_secs_f64(),
            active_requests: mc.active_requests,
            total_requests: mc.total_requests,
            aborted_requests: mc.aborted_requests,
            total_tokens_generated: live_toks,
            last_decode_tok_s: mc.last_decode_tok_s,
            last_prefill_tok_s: mc.last_prefill_tok_s,
            last_ttft_ms: mc.last_ttft_ms,
            last_dspark_avg_accept: mc.last_dspark_avg_accept,
            total_suffix_hits: mc.total_suffix_hits,
            total_copy_draft_tok: mc.total_copy_draft_tok,
            total_loop_guard_triggers: mc.total_loop_guard_triggers,
            lru_hit_rate: mc.lru_hit_rate,
            cpu_offload_rate: mc.cpu_offload_rate,
            dma_miss_rate: mc.dma_miss_rate,
            avg_cold_experts_per_layer: mc.avg_cold_experts_per_layer,
            numa_hugepage_experts: mc.numa_hugepage_experts,
            lru_resident: mc.lru_resident,
            lru_capacity: mc.lru_capacity,
            expert_slots_per_gpu: budget.resolved_expert_slots_per_gpu,
            kv_mode: cfg.kv_mode.as_str().to_string(),
            kv_format: cfg.kv_format.as_str().to_string(),
            max_context: cfg.max_context,
            native_max_context: NATIVE_MAX_CONTEXT,
            effective_yarn_factor: cfg.effective_yarn_factor(),
            parallel_slots: cfg.parallel,
            slot_positions: mc.slot_positions,
            slot_brains: mc.slot_brains,
            shadow_cache_entries: mc.shadow_stats.entries,
            shadow_cache_mib: (mc.shadow_stats.bytes as f64) / (1024.0 * 1024.0),
            shadow_cache_max_mib: (mc.shadow_stats.max_bytes as f64) / (1024.0 * 1024.0),
            shadow_spills: mc.shadow_stats.spills,
            shadow_hits: mc.shadow_stats.hits,
            shadow_evictions: mc.shadow_stats.evictions,
            sys_prefix_cache_entries: mc.sys_prefix_stats.entries,
            sys_prefix_cache_mib: (mc.sys_prefix_stats.bytes as f64) / (1024.0 * 1024.0),
            sys_prefix_cache_max_mib: (mc.sys_prefix_stats.max_bytes as f64) / (1024.0 * 1024.0),
            sys_prefix_spills: mc.sys_prefix_stats.spills,
            sys_prefix_hits: mc.sys_prefix_stats.hits,
            sys_prefix_evictions: mc.sys_prefix_stats.evictions,
            brain_dir: cfg.brain_dir.clone(),
            ablate_loaded: mc.ablate_loaded,
            ablate_name: mc.ablate_name,
            focus_loaded: mc.focus_loaded,
            focus_layers: mc.focus_layers,
            focus_default_scale: mc.focus_default_scale,
            cont_batch_enabled: self.cont_shared.enabled,
            active_batch_size: self.cont_shared.counters.active_batch_size.load(Ordering::Relaxed),
            cont_batch_steps: self.cont_shared.counters.cont_batch_steps.load(Ordering::Relaxed),
            cont_batch_tokens: self.cont_shared.counters.cont_batch_tokens.load(Ordering::Relaxed),
            interleaved_prefill_yields: self
                .cont_shared
                .counters
                .interleaved_prefill_yields
                .load(Ordering::Relaxed),
            state_restored_slots: mc.state_restored_slots,
            state_restored_tokens: mc.state_restored_tokens,
            state_restore_ms: mc.state_restore_ms,
            tree_spec_enabled: self.cont_shared.tree_spec_enabled,
            tree_spec_steps: self.cont_shared.counters.tree_spec_steps.load(Ordering::Relaxed),
            tree_spec_avg_nodes: {
                let st = self.cont_shared.counters.tree_spec_steps.load(Ordering::Relaxed);
                if st > 0 {
                    (self.cont_shared.counters.tree_spec_nodes_sum.load(Ordering::Relaxed) as f64) / (st as f64)
                } else {
                    0.0
                }
            },
            tree_spec_avg_accept: {
                let st = self.cont_shared.counters.tree_spec_steps.load(Ordering::Relaxed);
                if st > 0 {
                    (self.cont_shared.counters.tree_spec_accept_sum.load(Ordering::Relaxed) as f64) / (st as f64)
                } else {
                    0.0
                }
            },
            warm_ced_skip_enabled: self.cont_shared.warm_ced_skip_enabled,
            warm_cpu_split_enabled: self.cont_shared.warm_cpu_split_enabled,
            warm_ced_inline_runs: self.cont_shared.counters.warm_ced_inline_runs.load(Ordering::Relaxed),
            warm_ced_skipped_toks: self.cont_shared.counters.warm_ced_skipped_toks.load(Ordering::Relaxed),
            warm_cpu_split_experts: self.cont_shared.counters.warm_cpu_split_experts.load(Ordering::Relaxed),
            decode_jitter_p50_us: self.cont_shared.counters.decode_jitter_stats().p50_us,
            decode_jitter_p99_us: self.cont_shared.counters.decode_jitter_stats().p99_us,
            decode_jitter_p99_p50: self.cont_shared.counters.decode_jitter_stats().p99_over_p50,
            active_prefill_done: self.cont_shared.counters.live_prefill_snapshot().0,
            active_prefill_total: self.cont_shared.counters.live_prefill_snapshot().1,
            active_prefill_tok_s: self.cont_shared.counters.live_prefill_snapshot().2,
            total_prefill_tokens: self.cont_shared.counters.live_prefill_snapshot().3,
            last_reasoning_effort: mc
                .last_reasoning_effort
                .unwrap_or(cfg.default_reasoning_effort)
                .to_string_value(),
            last_reasoning_budget: mc
                .last_reasoning_effort
                .unwrap_or(cfg.default_reasoning_effort)
                .budget(),
            engram_ram_gib: if cfg.ram_skip_engram { 0.0 } else { ENGRAM_RAM_GIB },
            host_ram,
            gpus,
            zero_cuda: true,
            engine_ready: !self.is_fatal(),
        }
    }

    /// Lock-free snapshot of the bounded 64-entry metadata-only recent requests ring buffer (`GET /api/recent_requests`).
    pub fn recent_requests(&self) -> Vec<RecentRequestEntry> {
        self.recent_requests.lock().unwrap().iter().cloned().collect()
    }

    /// Hot-reload engine configuration (cleanly shuts down old GPU workers, frees VRAM, and boots new config!).
    pub fn reload(&self, new_cfg: MayaConfig) -> Result<ResourceBudget, String> {
        new_cfg.validate()?;
        self.cont_shared.wait_workers_idle();
        let mut rt = self.runtime.lock().unwrap();
        let same_model = rt.cfg.model_dir == new_cfg.model_dir;
        let tok = if same_model {
            Arc::clone(&rt.tok)
        } else {
            Arc::new(Ds4Tokenizer::from_model_dir(&new_cfg.model_dir)?)
        };
        let weights = if same_model {
            Arc::clone(&rt.weights)
        } else {
            Arc::new(SafeTensorsSet::open_dir(&new_cfg.model_dir)?)
        };
        // Release old GPUs BEFORE opening new devices so VRAM is 100% free!
        rt.shutdown_workers();
        if new_cfg.preload_engram && !new_cfg.ram_skip_engram {
            preload_engram_shards_to_ram(&new_cfg.model_dir)?;
        }
        let (new_rt, budget, ab_name) = Self::spawn_runtime(
            new_cfg.clone(),
            tok,
            weights,
            Arc::clone(&self.engine_fatal),
            Arc::clone(&self.engine_fatal_reason),
            Arc::clone(&self.cont_shared),
        )?;
        {
            let mut g = self.cont_shared.inbox.lock().unwrap();
            g.slot_in_flight = vec![false; new_cfg.parallel.max(1)];
            g.workers_busy = false;
            g.pending.clear();
            self.cont_shared.pending_count.store(0, Ordering::Release);
        }
        let shadow_stats = new_rt.shadow_cache.stats();
        let sys_prefix_stats = new_rt.sys_prefix_cache.stats();
        let focus_loaded = new_rt.focus.is_some();
        let focus_layers = new_rt.focus.as_ref().map(|f| f.active_layer_count()).unwrap_or(0);
        let focus_default_scale = if new_cfg.focus_scale > 1e-6 {
            new_cfg.focus_scale
        } else {
            new_rt.focus.as_ref().map(|f| f.default_scale).unwrap_or(0.0)
        };
        *rt = new_rt;
        *self.cfg_snap.write().unwrap() = new_cfg.clone();
        *self.budget_snap.write().unwrap() = budget.clone();
        *self.slot_meta_snap.write().unwrap() = (0..new_cfg.parallel.max(1)).map(|s| (s, None, 0)).collect();
        {
            let mut m = self.metrics.lock().unwrap();
            m.lru_capacity = budget.resolved_expert_slots_per_gpu;
            m.slot_positions = vec![0; new_cfg.parallel];
            m.slot_brains = vec![None; new_cfg.parallel];
            m.shadow_stats = shadow_stats;
            m.sys_prefix_stats = sys_prefix_stats;
            m.ablate_loaded = ab_name.is_some();
            m.ablate_name = ab_name;
            m.focus_loaded = focus_loaded;
            m.focus_layers = focus_layers;
            m.focus_default_scale = focus_default_scale;
        }
        Ok(budget)
    }

    /// Stream tokens from the persistent 4× Dyalith engine via callback `on_event`, returning final `GenerateStats`.
    pub fn generate_stream<F>(&self, req: GenerateRequest, mut on_event: F) -> Result<GenerateStats, String>
    where
        F: FnMut(StreamEvent),
    {
        if self.is_fatal() {
            let rsn = self
                .fatal_reason()
                .unwrap_or_else(|| "unrecoverable GPU rank fault".to_string());
            return Err(format!("gpu_rank_fault: {rsn}"));
        }
        let req_id = self.req_log_seq.fetch_add(1, Ordering::Relaxed);
        let req_slot_hint = req.slot_id.unwrap_or(0);
        let req_effort = req.reasoning_effort;
        {
            let mut m = self.metrics.lock().unwrap();
            m.active_requests += 1;
            m.total_requests += 1;
            m.last_reasoning_effort = Some(req_effort);
        }
        let result = self.generate_stream_inner(req, &mut on_event);
        let entry = match &result {
            Ok(st) => {
                self.metrics.lock().unwrap().record_completion(Ok(st));
                RecentRequestEntry::from_stats(req_id, st)
            }
            Err(_) => {
                self.metrics.lock().unwrap().record_completion(Err(()));
                RecentRequestEntry::from_error_with_effort(req_id, req_slot_hint, req_effort)
            }
        };
        eprintln!("{}", entry.format_log_line());
        {
            let mut ring = self.recent_requests.lock().unwrap();
            push_recent_request(&mut ring, entry);
        }
        result
    }

    fn dispatch_reset_slot_locked(rt: &mut EngineRuntime, slot_id: usize) -> Result<(), String> {
        let (tx, rx) = mpsc::channel();
        let op = Arc::new(ResetSlotOp {
            slot_id,
            done_tx: Mutex::new(Some(tx)),
        });
        {
            let (lock, cv) = &*rt.bus;
            let mut g = lock.lock().unwrap();
            g.op = Some(WorkerOp::ResetSlot(op));
            g.seq += 1;
            cv.notify_all();
        }
        rx.recv()
            .map_err(|_| "worker terminated during ResetSlot".to_string())??;
        if slot_id < rt.slot_prefixes.len() {
            rt.slot_prefixes[slot_id].clear();
            rt.slot_prompt_lens[slot_id] = 0;
            rt.slot_brains[slot_id] = None;
            rt.slot_tenants[slot_id] = 0;
            rt.slot_focus_milli[slot_id] = 0;
        }
        Ok(())
    }

    fn dispatch_load_brain_locked(
        rt: &mut EngineRuntime,
        slot_id: usize,
        name: &str,
    ) -> Result<BrainFileSummary, String> {
        let clean = validate_brain_name(name)?;
        let path = brain_file_path(&rt.cfg.brain_dir, &clean)?;
        let fp = BrainFingerprint::for_config(&rt.cfg);
        let (container, digest) = BrainContainer::load_from_file_verified(&path, Some(&fp))?;
        let file_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let pos = container.header.pos;
        let kv_format = container.header.kv_format;
        let num_layers = container.header.num_layers;
        let yarn_factor = f64::from_bits(container.header.yarn_factor_bits);
        let created_unix = container.header.created_unix;
        let meta_json = container.meta_json.clone();
        let tok_clone = container.token_ids.clone();
        let (tx, rx) = mpsc::channel();
        let op = Arc::new(LoadBrainOp {
            slot_id,
            container: Arc::new(container),
            ckpt: None,
            done_tx: Mutex::new(Some(tx)),
        });
        {
            let (lock, cv) = &*rt.bus;
            let mut g = lock.lock().unwrap();
            g.op = Some(WorkerOp::LoadBrain(op));
            g.seq += 1;
            cv.notify_all();
        }
        rx.recv()
            .map_err(|_| "worker terminated during LoadBrain".to_string())??;
        rt.slot_tick += 1;
        rt.slot_last_tick[slot_id] = rt.slot_tick;
        rt.slot_prefixes[slot_id] = tok_clone;
        rt.slot_prompt_lens[slot_id] = pos as usize;
        rt.slot_brains[slot_id] = Some(clean.clone());
        Ok(BrainFileSummary {
            name: clean.clone(),
            file: format!("{clean}.brain"),
            bytes: file_bytes,
            pos,
            kv_format,
            num_layers,
            yarn_factor,
            created_unix,
            compatible: true,
            incompatibility_reason: None,
            fingerprint_hex: fp.hex(),
            sha256_hex: sha256_hex(&digest),
            meta_json,
            loaded_slot: Some(slot_id),
        })
    }

    fn dispatch_save_brain_locked(
        rt: &mut EngineRuntime,
        slot_id: usize,
        name: &str,
        description: Option<&str>,
    ) -> Result<BrainFileSummary, String> {
        let clean = validate_brain_name(name)?;
        let path = brain_file_path(&rt.cfg.brain_dir, &clean)?;
        let meta_json = match description {
            Some(d) if !d.trim().is_empty() => format!(
                "{{\"name\":{},\"description\":{}}}",
                json_quote(&clean),
                json_quote(d.trim())
            ),
            _ => format!("{{\"name\":{}}}", json_quote(&clean)),
        };
        let tp = rt.cfg.gpus.len();
        let (tx, rx) = mpsc::channel();
        let op = Arc::new(SaveBrainOp {
            slot_id,
            meta_json: meta_json.clone(),
            shared_ik: Arc::new(Mutex::new(vec![None; tp])),
            done_tx: Mutex::new(Some(tx)),
        });
        {
            let (lock, cv) = &*rt.bus;
            let mut g = lock.lock().unwrap();
            g.op = Some(WorkerOp::SaveBrain(op));
            g.seq += 1;
            cv.notify_all();
        }
        let (container, _ckpt) = rx
            .recv()
            .map_err(|_| "worker terminated during SaveBrain".to_string())??;
        let (file_bytes, digest) = container.save_atomic(&path)?;
        rt.slot_brains[slot_id] = Some(clean.clone());
        Ok(BrainFileSummary {
            name: clean.clone(),
            file: format!("{clean}.brain"),
            bytes: file_bytes,
            pos: container.header.pos,
            kv_format: container.header.kv_format,
            num_layers: container.header.num_layers,
            yarn_factor: f64::from_bits(container.header.yarn_factor_bits),
            created_unix: container.header.created_unix,
            compatible: true,
            incompatibility_reason: None,
            fingerprint_hex: sha256_hex(&container.header.model_fingerprint),
            sha256_hex: sha256_hex(&digest),
            meta_json,
            loaded_slot: Some(slot_id),
        })
    }

    /// PR #29 Pillar 1: Automatically spill a long (`>= 16K`-token) GPU slot into the bounded in-RAM
    /// `KvShadowCache` before overwriting it with an unrelated request (ZERO disk I/O!).
    fn dispatch_spill_slot_to_shadow_locked(rt: &mut EngineRuntime, slot_id: usize) -> Result<bool, String> {
        if !rt.shadow_cache.is_enabled() {
            return Ok(false);
        }
        if slot_id >= rt.slot_prefixes.len() || rt.slot_prefixes[slot_id].len() < rt.shadow_cache.min_tokens() {
            return Ok(false);
        }
        let tp = rt.cfg.gpus.len();
        let (tx, rx) = mpsc::channel();
        let op = Arc::new(SaveBrainOp {
            slot_id,
            meta_json: "{\"kind\":\"shadow_spill\"}".to_string(),
            shared_ik: Arc::new(Mutex::new(vec![None; tp])),
            done_tx: Mutex::new(Some(tx)),
        });
        {
            let (lock, cv) = &*rt.bus;
            let mut g = lock.lock().unwrap();
            g.op = Some(WorkerOp::SaveBrain(op));
            g.seq += 1;
            cv.notify_all();
        }
        let (container, ckpt_opt) = rx
            .recv()
            .map_err(|_| "worker terminated during shadow spill".to_string())??;
        let prompt_len = rt.slot_prompt_lens[slot_id];
        let slot_tenant = rt.slot_tenants.get(slot_id).copied().unwrap_or(0);
        let spilled = rt
            .shadow_cache
            .spill_for_tenant(slot_tenant, Arc::new(container), prompt_len, ckpt_opt);
        Ok(spilled)
    }

    /// PR #29 Pillar 1: Restore a cached `KvShadowCache` session directly from host RAM into 4× Volta VRAM
    /// (`~50–150 ms` vs `~100 s` re-prefill, bit-exact parity + stripped-`<think>` checkpoint preserved!).
    fn dispatch_restore_shadow_locked(
        rt: &mut EngineRuntime,
        slot_id: usize,
        container: Arc<BrainContainer>,
        ckpt: Option<ShadowCheckpoint>,
    ) -> Result<f64, String> {
        let t0 = Instant::now();
        let pos = container.header.pos as usize;
        let tok_clone = container.token_ids.clone();
        let (tx, rx) = mpsc::channel();
        let op = Arc::new(LoadBrainOp {
            slot_id,
            container,
            ckpt: ckpt.map(Arc::new),
            done_tx: Mutex::new(Some(tx)),
        });
        {
            let (lock, cv) = &*rt.bus;
            let mut g = lock.lock().unwrap();
            g.op = Some(WorkerOp::LoadBrain(op));
            g.seq += 1;
            cv.notify_all();
        }
        rx.recv()
            .map_err(|_| "worker terminated during shadow restore".to_string())??;
        rt.slot_tick += 1;
        rt.slot_last_tick[slot_id] = rt.slot_tick;
        rt.slot_prefixes[slot_id] = tok_clone;
        rt.slot_prompt_lens[slot_id] = pos;
        rt.slot_brains[slot_id] = None;
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }

    fn sync_metrics_slots(&self, rt: &EngineRuntime) {
        let snap: Vec<(usize, Option<String>, usize)> = (0..rt.slot_prefixes.len())
            .map(|s| (s, rt.slot_brains[s].clone(), rt.slot_prefixes[s].len()))
            .collect();
        *self.slot_meta_snap.write().unwrap() = snap;
        let mut m = self.metrics.lock().unwrap();
        m.slot_positions = rt.slot_prefixes.iter().map(|v| v.len()).collect();
        m.slot_brains = rt.slot_brains.clone();
        m.shadow_stats = rt.shadow_cache.stats();
        m.sys_prefix_stats = rt.sys_prefix_cache.stats();
    }

    /// Lock-free `GET /v1/brains` (`OBS-01`): NEVER locks `self.runtime` GPU mutex (`< 5 ms` under full GPU load!).
    pub fn list_brains(&self) -> (String, String, Vec<(usize, Option<String>, usize)>, Vec<BrainFileSummary>) {
        let cfg = self.cfg_snap.read().unwrap().clone();
        let slots = self.slot_meta_snap.read().unwrap().clone();
        let slot_brains: Vec<Option<String>> = slots.iter().map(|(_, b, _)| b.clone()).collect();
        let fp = BrainFingerprint::for_config(&cfg);
        let brains = list_brains_in_dir(&cfg.brain_dir, Some(&fp), &slot_brains);
        (cfg.brain_dir, fp.hex(), slots, brains)
    }

    /// Save a live slot's exact KV state into `<brain_dir>/<name>.brain` (`POST /v1/brains/save`).
    pub fn save_brain(
        &self,
        name: &str,
        slot_id: Option<usize>,
        description: Option<&str>,
    ) -> Result<BrainFileSummary, String> {
        self.save_brain_for_tenant(0, name, slot_id, description)
    }

    /// PR #47: Tenant-isolated `save_brain` enforcing slot ownership when `tenant_id != 0`.
    pub fn save_brain_for_tenant(
        &self,
        tenant_id: u64,
        name: &str,
        slot_id: Option<usize>,
        description: Option<&str>,
    ) -> Result<BrainFileSummary, String> {
        let clean = validate_brain_name(name)?;
        self.cont_shared.wait_workers_idle();
        let mut rt = self.runtime.lock().unwrap();
        let n_slots = rt.cfg.parallel.max(1);
        let sid = match slot_id {
            Some(s) => {
                let sm = s % n_slots;
                let owner = rt.slot_tenants.get(sm).copied().unwrap_or(0);
                if tenant_id != 0 && owner != 0 && owner != tenant_id {
                    return Err("forbidden: slot belongs to another tenant".to_string());
                }
                sm
            }
            None => rt
                .slot_brains
                .iter()
                .enumerate()
                .find(|(s, b)| {
                    b.as_deref() == Some(clean.as_str())
                        && (tenant_id == 0 || rt.slot_tenants.get(*s).copied().unwrap_or(0) == tenant_id)
                })
                .map(|(s, _)| s)
                .or_else(|| {
                    if tenant_id == 0 {
                        Some(0)
                    } else {
                        rt.slot_tenants.iter().position(|&t| t == tenant_id)
                    }
                })
                .ok_or_else(|| "forbidden: no slot owned by this tenant".to_string())?,
        };
        let summ = Self::dispatch_save_brain_locked(&mut rt, sid, &clean, description)?;
        if tenant_id != 0 && sid < rt.slot_tenants.len() {
            rt.slot_tenants[sid] = tenant_id;
        }
        self.sync_metrics_slots(&rt);
        Ok(summ)
    }

    /// Load & strictly verify `<brain_dir>/<name>.brain` into a GPU slot (`POST /v1/brains/load`).
    pub fn load_brain(&self, name: &str, slot_id: Option<usize>) -> Result<(usize, BrainFileSummary), String> {
        self.load_brain_for_tenant(0, name, slot_id)
    }

    /// PR #47: Tenant-isolated `load_brain` enforcing slot ownership when `tenant_id != 0`.
    pub fn load_brain_for_tenant(
        &self,
        tenant_id: u64,
        name: &str,
        slot_id: Option<usize>,
    ) -> Result<(usize, BrainFileSummary), String> {
        let clean = validate_brain_name(name)?;
        self.cont_shared.wait_workers_idle();
        let mut rt = self.runtime.lock().unwrap();
        let n_slots = rt.cfg.parallel.max(1);
        let sid = match slot_id {
            Some(s) => {
                let sm = s % n_slots;
                let owner = rt.slot_tenants.get(sm).copied().unwrap_or(0);
                if tenant_id != 0 && owner != 0 && owner != tenant_id {
                    return Err("forbidden: slot belongs to another tenant".to_string());
                }
                sm
            }
            None => rt
                .slot_brains
                .iter()
                .enumerate()
                .find(|(s, b)| {
                    b.as_deref() == Some(clean.as_str())
                        && (tenant_id == 0 || rt.slot_tenants.get(*s).copied().unwrap_or(0) == tenant_id)
                })
                .map(|(s, _)| s)
                .or_else(|| rt.slot_prefixes.iter().position(|p| p.is_empty()))
                .or_else(|| {
                    if tenant_id == 0 {
                        Some(0)
                    } else {
                        rt.slot_tenants.iter().position(|&t| t == tenant_id || t == 0)
                    }
                })
                .unwrap_or(0),
        };
        let prev_owner = rt.slot_tenants.get(sid).copied().unwrap_or(0);
        if tenant_id != 0 && prev_owner != 0 && prev_owner != tenant_id {
            let _ = Self::dispatch_spill_slot_to_shadow_locked(&mut rt, sid);
            Self::dispatch_reset_slot_locked(&mut rt, sid)?;
        }
        let summ = Self::dispatch_load_brain_locked(&mut rt, sid, &clean)?;
        if sid < rt.slot_tenants.len() {
            rt.slot_tenants[sid] = tenant_id;
        }
        self.sync_metrics_slots(&rt);
        Ok((sid, summ))
    }

    /// Reset a slot's KV state and optionally remove `<brain_dir>/<name>.brain` (`POST /v1/brains/reset`).
    pub fn reset_brain(
        &self,
        name: Option<&str>,
        slot_id: Option<usize>,
        delete_file: bool,
    ) -> Result<(usize, bool), String> {
        self.reset_brain_for_tenant(0, name, slot_id, delete_file)
    }

    /// PR #47: Tenant-isolated `reset_brain` enforcing slot ownership when `tenant_id != 0`.
    pub fn reset_brain_for_tenant(
        &self,
        tenant_id: u64,
        name: Option<&str>,
        slot_id: Option<usize>,
        delete_file: bool,
    ) -> Result<(usize, bool), String> {
        let clean_opt = match name {
            Some(n) if !n.trim().is_empty() => Some(validate_brain_name(n)?),
            _ => None,
        };
        self.cont_shared.wait_workers_idle();
        let mut rt = self.runtime.lock().unwrap();
        let n_slots = rt.cfg.parallel.max(1);
        let sid = match slot_id {
            Some(s) => {
                let sm = s % n_slots;
                let owner = rt.slot_tenants.get(sm).copied().unwrap_or(0);
                if tenant_id != 0 && owner != 0 && owner != tenant_id {
                    return Err("forbidden: slot belongs to another tenant".to_string());
                }
                sm
            }
            None => clean_opt
                .as_deref()
                .and_then(|bn| {
                    rt.slot_brains.iter().enumerate().find_map(|(s, b)| {
                        (b.as_deref() == Some(bn)
                            && (tenant_id == 0 || rt.slot_tenants.get(s).copied().unwrap_or(0) == tenant_id))
                            .then_some(s)
                    })
                })
                .or_else(|| {
                    if tenant_id == 0 {
                        Some(0)
                    } else {
                        rt.slot_tenants.iter().position(|&t| t == tenant_id)
                    }
                })
                .ok_or_else(|| "forbidden: no slot owned by this tenant".to_string())?,
        };
        Self::dispatch_reset_slot_locked(&mut rt, sid)?;
        let mut deleted = false;
        if delete_file {
            if let Some(ref clean) = clean_opt {
                let p = brain_file_path(&rt.cfg.brain_dir, clean)?;
                if p.exists() {
                    std::fs::remove_file(&p)
                        .map_err(|e| format!("delete {}: {e}", p.display()))?;
                    deleted = true;
                }
            }
        }
        self.sync_metrics_slots(&rt);
        Ok((sid, deleted))
    }

    /// Prefill-only document/context ingestion into a slot with optional atomic `.brain` persistence (`POST /v1/brains/ingest`).
    pub fn ingest_brain(&self, req: BrainIngestRequest) -> Result<BrainIngestResult, String> {
        let brain_name = match &req.name {
            Some(n) if !n.trim().is_empty() => Some(validate_brain_name(n)?),
            _ => None,
        };
        let req_tenant = req.tenant_id;
        let mut gen_req = GenerateRequest {
            input: req.input,
            tools: Vec::new(),
            sampling: SamplingParams {
                max_tokens: 1,
                ..SamplingParams::default()
            },
            reasoning_effort: ReasoningEffort::None,
            ablate: None,
            ablate_scale: None,
            focus_scale: None,
            slot_id: req.slot_id,
            use_dspark: Some(false),
            brain: brain_name.clone(),
            persist: false,
            stateful: req.append && !req.reset,
            reset: req.reset,
            ingest_only: true,
            prediction_text: None,
            tenant_id: req_tenant,
            quarantine: None,
            shield_plan_fork: None,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let _ = &mut gen_req;
        let st = self.generate_blocking(gen_req)?;
        let (persisted, file_bytes, sha_hex) = if req.persist {
            if let Some(ref bname) = brain_name {
                let summ = self.save_brain_for_tenant(req_tenant, bname, Some(st.slot_id), req.description.as_deref())?;
                (true, Some(summ.bytes), Some(summ.sha256_hex))
            } else {
                (false, None, None)
            }
        } else {
            (false, None, None)
        };
        Ok(BrainIngestResult {
            slot_id: st.slot_id,
            brain: brain_name,
            tokens_ingested: st.prompt_tokens.saturating_sub(st.prefix_reused_tokens),
            total_pos: st.prompt_tokens,
            prefill_ms: st.prefill_ms,
            prefill_tok_s: st.prefill_tok_s,
            persisted,
            file_bytes,
            sha256_hex: sha_hex,
        })
    }

    fn generate_stream_inner<F>(&self, req: GenerateRequest, on_event: &mut F) -> Result<GenerateStats, String>
    where
        F: FnMut(StreamEvent),
    {
        let can_cont_admit = self.cont_shared.enabled
            && req.brain.is_none()
            && req.quarantine.is_none()
            && !req.persist
            && !req.stateful
            && !req.reset
            && !req.ingest_only;

        if !can_cont_admit {
            self.cont_shared.wait_workers_idle();
        }

        // Phase 1 (< 1 ms lock hold): Admit either as Leader (when idle) OR as Concurrent Slot (when busy)!
        let (
            slot_id,
            prompt_ids_for_cache,
            req_focus_milli,
            brain_clean,
            shadow_restore_ms,
            sys_prefix_restore_ms,
            sys_prefix_capture_pos,
            sys_prefix_capture_out,
            rx,
            admitted_concurrently,
        ) = loop {
            let mut rt = self.runtime.lock().unwrap();
            let thinking = req.reasoning_effort.thinking_enabled();
            let n_slots = rt.cfg.parallel.max(1);
            let raw_focus_scale = match req.focus_scale {
                Some(s) => s.clamp(0.0, 2.0),
                None => {
                    if rt.cfg.focus_scale > 1e-6 {
                        rt.cfg.focus_scale.clamp(0.0, 2.0)
                    } else {
                        rt.focus.as_ref().map(|f| f.default_scale).unwrap_or(0.0)
                    }
                }
            };
            let focus_scale = if rt.focus.is_some() && raw_focus_scale > 1e-6 {
                Some(raw_focus_scale)
            } else {
                None
            };
            let req_focus_milli: i32 = focus_scale.map(|s| (s * 1000.0).round() as i32).unwrap_or(0);

            let is_busy_now = { self.cont_shared.inbox.lock().unwrap().workers_busy };
            if is_busy_now && can_cont_admit && n_slots > 1 {
                // Fast check if ANY slot is idle before tokenizing.
                let any_free = {
                    let g = self.cont_shared.inbox.lock().unwrap();
                    g.slot_in_flight.iter().take(n_slots).any(|&b| !b)
                };
                if !any_free {
                    drop(rt);
                    let g = self.cont_shared.inbox.lock().unwrap();
                    if g.workers_busy && g.slot_in_flight.iter().take(n_slots).all(|&b| b) {
                        let _ = self.cont_shared.inbox_cv.wait_timeout(g, Duration::from_millis(50));
                    }
                    continue;
                }

                // PR #41 Pillar 0 (`OBS-31`): Tokenize `prompt_ids` + `sys_boundary_len` FIRST so concurrent
                // `ContBatch` admission selects the exact prefix-continuation OR cheapest unprotected idle slot
                // (never clobbering a warm `38K`/`320K` Hermes session when tiny/empty idle slots exist!).
                let (prompt_ids, sys_boundary_len, prompt_provenance) = match &req.input {
                    PromptInput::ChatMessages(msgs) => {
                        let effort_budget = req.reasoning_effort.budget();
                        let turns: Vec<dyalith_tokenizer::ds4_tokenizer::ChatTurn<'_>> = msgs
                            .iter()
                            .map(|m| dyalith_tokenizer::ds4_tokenizer::ChatTurn {
                                role: m.role.as_str(),
                                content: m.content.as_str(),
                                reasoning_content: m.reasoning_content.as_deref(),
                                tool_calls: m.tool_calls.as_slice(),
                                tool_call_id: m.tool_call_id.as_deref(),
                            })
                            .collect();
                        rt.tok.encode_chat_messages_with_tools_and_provenance(
                            &turns,
                            &req.tools,
                            thinking,
                            effort_budget,
                        )
                    }
                    PromptInput::RawPrompt(s) => {
                        let ids = rt.tok.encode(s, true);
                        let p = KvProvenanceTable::uniform(ids.len(), SPAN_USER);
                        (ids, 0, p)
                    }
                    PromptInput::TokenIds(ids) => {
                        let p = KvProvenanceTable::uniform(ids.len(), SPAN_USER);
                        (ids.clone(), 0, p)
                    }
                };
                if prompt_ids.is_empty() {
                    return Err("empty prompt".to_string());
                }
                if let Some(req_s) = req.slot_id {
                    let sm = req_s % n_slots;
                    let owner = rt.slot_tenants.get(sm).copied().unwrap_or(0);
                    if req.tenant_id != 0 && owner != 0 && owner != req.tenant_id {
                        return Err("forbidden: slot belongs to another tenant".to_string());
                    }
                }
                let chosen_free_slot = {
                    let g = self.cont_shared.inbox.lock().unwrap();
                    select_cont_slot_for_prompt_for_tenant(
                        req.tenant_id,
                        req.slot_id,
                        &prompt_ids,
                        sys_boundary_len,
                        &g.slot_in_flight,
                        &rt.slot_prefixes,
                        &rt.slot_prompt_lens,
                        &rt.slot_last_tick,
                        &rt.slot_brains,
                        &rt.slot_tenants,
                    )
                };
                let Some(sid) = chosen_free_slot else {
                    drop(rt);
                    let g = self.cont_shared.inbox.lock().unwrap();
                    if g.workers_busy && g.slot_in_flight.iter().take(n_slots).all(|&b| b) {
                        let _ = self.cont_shared.inbox_cv.wait_timeout(g, Duration::from_millis(50));
                    }
                    continue;
                };
                let prompt_ids_for_cache = prompt_ids.clone();
                let ablate_enabled = req.ablate.unwrap_or(rt.cfg.ablate_default) && rt.ablation.is_some();
                let ablate_scale = if ablate_enabled {
                    let def_s = rt.ablation.as_ref().map(|a| a.default_scale).unwrap_or(1.0);
                    Some(req.ablate_scale.unwrap_or(rt.cfg.ablate_scale * def_s))
                } else {
                    None
                };
                let prediction_ids = req
                    .prediction_text
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        let mut out = Vec::new();
                        rt.tok.encode_literal(s, &mut out);
                        out
                    })
                    .unwrap_or_default();
                let (tx, rx) = mpsc::channel::<StreamEvent>();
                let sys_out = Arc::new(Mutex::new(None));
                let meta = Arc::new(JobSharedMeta {
                    prompt_ids,
                    prompt_provenance,
                    sampling: req.sampling.clone(),
                    reasoning_effort: req.reasoning_effort,
                    ablate_scale,
                    focus_scale,
                    slot_id: sid,
                    use_dspark: rt.cfg.use_dspark && resolve_cont_batch_dspark_enabled(),
                    ingest_only: false,
                    quarantine: None,
                    prediction_ids,
                    sys_prefix_capture_pos: 0,
                    sys_prefix_capture_out: Arc::clone(&sys_out),
                    sys_prefix_capture_ik: Arc::new(Mutex::new(vec![None; rt.cfg.gpus.len()])),
                    cancel: Arc::clone(&req.cancel),
                    live_tokens_generated: Arc::clone(&self.live_tokens_generated),
                    event_tx: Mutex::new(Some(tx)),
                });

                let enqueued_concurrently = {
                    let mut g = self.cont_shared.inbox.lock().unwrap();
                    if g.workers_busy {
                        if sid < g.slot_in_flight.len() {
                            g.slot_in_flight[sid] = true;
                        }
                        g.pending.push_back(Arc::clone(&meta));
                        self.cont_shared.pending_count.store(g.pending.len(), Ordering::Release);
                        true
                    } else {
                        false
                    }
                };
                if enqueued_concurrently {
                    break (sid, prompt_ids_for_cache, req_focus_milli, None, 0.0, 0.0, 0, sys_out, rx, true);
                }
                continue;
            }
            if is_busy_now {
                drop(rt);
                self.cont_shared.wait_workers_idle();
                continue;
            }

            // 1. Optional `.brain` resolution (`"brain"`, `"reset"`, auto-load from `<brain_dir>/<name>.brain`)!
            let brain_clean = match &req.brain {
                Some(raw) if !raw.trim().is_empty() => Some(validate_brain_name(raw)?),
                _ => None,
            };
            let mut pre_resolved_slot: Option<usize> = None;
            if let Some(ref bname) = brain_clean {
                let sid = match req.slot_id {
                    Some(s) => {
                        let sm = s % n_slots;
                        let owner = rt.slot_tenants.get(sm).copied().unwrap_or(0);
                        if req.tenant_id != 0 && owner != 0 && owner != req.tenant_id {
                            return Err("forbidden: slot belongs to another tenant".to_string());
                        }
                        sm
                    }
                    None => rt
                        .slot_brains
                        .iter()
                        .enumerate()
                        .find(|(s, b)| {
                            b.as_deref() == Some(bname.as_str())
                                && (req.tenant_id == 0
                                    || rt.slot_tenants.get(*s).copied().unwrap_or(0) == req.tenant_id)
                        })
                        .map(|(s, _)| s)
                        .or_else(|| rt.slot_prefixes.iter().position(|p| p.is_empty()))
                        .unwrap_or_else(|| {
                            (0..n_slots)
                                .filter(|&s| {
                                    req.tenant_id == 0
                                        || rt.slot_tenants.get(s).copied().unwrap_or(0) == 0
                                        || rt.slot_tenants.get(s).copied().unwrap_or(0) == req.tenant_id
                                })
                                .min_by_key(|&s| rt.slot_last_tick[s])
                                .unwrap_or_else(|| {
                                    rt.slot_last_tick
                                        .iter()
                                        .enumerate()
                                        .min_by_key(|&(_, &t)| t)
                                        .map(|(s, _)| s)
                                        .unwrap_or(0)
                                })
                        }),
                };
                let prev_owner = rt.slot_tenants.get(sid).copied().unwrap_or(0);
                if req.tenant_id != 0 && prev_owner != 0 && prev_owner != req.tenant_id {
                    let _ = Self::dispatch_spill_slot_to_shadow_locked(&mut rt, sid);
                    Self::dispatch_reset_slot_locked(&mut rt, sid)?;
                }
                if req.reset {
                    Self::dispatch_reset_slot_locked(&mut rt, sid)?;
                    rt.slot_brains[sid] = Some(bname.clone());
                    rt.slot_tenants[sid] = req.tenant_id;
                } else if rt.slot_brains[sid].as_deref() != Some(bname.as_str()) {
                    let p = brain_file_path(&rt.cfg.brain_dir, bname)?;
                    if p.exists() {
                        let _ = Self::dispatch_load_brain_locked(&mut rt, sid, bname)?;
                        rt.slot_tenants[sid] = req.tenant_id;
                    } else {
                        Self::dispatch_reset_slot_locked(&mut rt, sid)?;
                        rt.slot_brains[sid] = Some(bname.clone());
                        rt.slot_tenants[sid] = req.tenant_id;
                    }
                }
                pre_resolved_slot = Some(sid);
            } else if req.reset {
                let sid = match req.slot_id {
                    Some(s) => {
                        let sm = s % n_slots;
                        let owner = rt.slot_tenants.get(sm).copied().unwrap_or(0);
                        if req.tenant_id != 0 && owner != 0 && owner != req.tenant_id {
                            return Err("forbidden: slot belongs to another tenant".to_string());
                        }
                        sm
                    }
                    None => {
                        if req.tenant_id == 0 {
                            0
                        } else {
                            rt.slot_tenants
                                .iter()
                                .position(|&t| t == req.tenant_id)
                                .or_else(|| rt.slot_prefixes.iter().position(|p| p.is_empty()))
                                .ok_or_else(|| "forbidden: no slot owned by this tenant to reset".to_string())?
                        }
                    }
                };
                Self::dispatch_reset_slot_locked(&mut rt, sid)?;
                pre_resolved_slot = Some(sid);
            }

            // 2. Encode prompt (supporting `"stateful": true` delta continuation + PR #30 `SystemPrefixCache` + PR #49 provenance!)
            let encode_full = |rt: &EngineRuntime| -> (Vec<u32>, usize, KvProvenanceTable) {
                match &req.input {
                    PromptInput::ChatMessages(msgs) => {
                        let effort_budget = req.reasoning_effort.budget();
                        let turns: Vec<dyalith_tokenizer::ds4_tokenizer::ChatTurn<'_>> = msgs
                            .iter()
                            .map(|m| dyalith_tokenizer::ds4_tokenizer::ChatTurn {
                                role: m.role.as_str(),
                                content: m.content.as_str(),
                                reasoning_content: m.reasoning_content.as_deref(),
                                tool_calls: m.tool_calls.as_slice(),
                                tool_call_id: m.tool_call_id.as_deref(),
                            })
                            .collect();
                        rt.tok.encode_chat_messages_with_tools_and_provenance(
                            &turns,
                            &req.tools,
                            thinking,
                            effort_budget,
                        )
                    }
                    PromptInput::RawPrompt(s) => {
                        let ids = rt.tok.encode(s, true);
                        let p = KvProvenanceTable::uniform(ids.len(), SPAN_USER);
                        (ids, 0, p)
                    }
                    PromptInput::TokenIds(ids) => {
                        let p = KvProvenanceTable::uniform(ids.len(), SPAN_USER);
                        (ids.clone(), 0, p)
                    }
                }
            };

            let mut shadow_restore_ms = 0.0f64;
            let mut sys_prefix_restore_ms = 0.0f64;
            let sys_boundary_len: usize;
            let (slot_id, prompt_ids, prompt_provenance) = if let Some(sid) = pre_resolved_slot {
                let prev = &rt.slot_prefixes[sid];
                let (ids, prov) = if req.stateful && !prev.is_empty() {
                    let (full_cand, sb, full_prov) = encode_full(&rt);
                    sys_boundary_len = sb;
                    if full_cand.len() > prev.len() && full_cand[..prev.len()] == prev[..] {
                        (full_cand, full_prov)
                    } else {
                        let mut combined = prev.clone();
                        let mut combined_prov = if rt.slot_provenance[sid].len() == prev.len() {
                            rt.slot_provenance[sid].clone()
                        } else {
                            KvProvenanceTable::uniform(prev.len(), SPAN_USER)
                        };
                        match &req.input {
                            PromptInput::ChatMessages(msgs) => {
                                let turns: Vec<dyalith_tokenizer::ds4_tokenizer::ChatTurn<'_>> = msgs
                                    .iter()
                                    .map(|m| dyalith_tokenizer::ds4_tokenizer::ChatTurn {
                                        role: m.role.as_str(),
                                        content: m.content.as_str(),
                                        reasoning_content: m.reasoning_content.as_deref(),
                                        tool_calls: m.tool_calls.as_slice(),
                                        tool_call_id: m.tool_call_id.as_deref(),
                                    })
                                    .collect();
                                let (delta, delta_prov) =
                                    rt.tok.encode_chat_continuation_with_provenance(&turns, thinking, false);
                                combined.extend_from_slice(&delta);
                                combined_prov.extend_from_table(&delta_prov);
                            }
                            PromptInput::RawPrompt(s) => {
                                let delta = rt.tok.encode(s, false);
                                combined_prov.extend_from_table(&KvProvenanceTable::uniform(delta.len(), SPAN_USER));
                                combined.extend_from_slice(&delta);
                            }
                            PromptInput::TokenIds(extra) => {
                                combined_prov.extend_from_table(&KvProvenanceTable::uniform(extra.len(), SPAN_USER));
                                combined.extend_from_slice(extra);
                            }
                        }
                        (combined, combined_prov)
                    }
                } else {
                    let (f_ids, sb, f_prov) = encode_full(&rt);
                    sys_boundary_len = sb;
                    (f_ids, f_prov)
                };
                (sid, ids, prov)
            } else {
                let (full_ids, sb, full_prov) = encode_full(&rt);
                sys_boundary_len = sb;
                let (sid, match_kind) = match req.slot_id {
                    Some(s) => {
                        let s_mod = s % n_slots;
                        let owner = rt.slot_tenants.get(s_mod).copied().unwrap_or(0);
                        if req.tenant_id != 0 && owner != 0 && owner != req.tenant_id {
                            return Err("forbidden: slot belongs to another tenant".to_string());
                        }
                        let mk = if slot_continuation_lcp(
                            &full_ids,
                            &rt.slot_prefixes[s_mod],
                            rt.slot_prompt_lens[s_mod],
                        )
                        .is_some()
                        {
                            SlotSelectMatch::ExactContinuation
                        } else {
                            let eff_min = PARTIAL_LCP_MIN_TOKENS.max(sys_boundary_len.saturating_add(256));
                            let prev = &rt.slot_prefixes[s_mod];
                            let lcp = full_ids
                                .iter()
                                .zip(prev.iter())
                                .take_while(|(a, b)| a == b)
                                .count()
                                .min(full_ids.len().saturating_sub(1));
                            if lcp >= eff_min {
                                let spill = prev.len() >= SHADOW_MIN_TOKENS_DEFAULT
                                    && prev.len().saturating_sub(lcp) >= PARTIAL_LCP_MIN_TOKENS;
                                SlotSelectMatch::PartialLcp { lcp, spill_before_rewind: spill }
                            } else {
                                SlotSelectMatch::ColdOrEvict
                            }
                        };
                        (s_mod, mk)
                    }
                    None => select_slot_for_prompt_with_partial_lcp_for_tenant(
                        req.tenant_id,
                        &full_ids,
                        sys_boundary_len,
                        &rt.slot_prefixes,
                        &rt.slot_prompt_lens,
                        &rt.slot_last_tick,
                        &rt.slot_brains,
                        &rt.slot_tenants,
                    ),
                };
                let slot_is_unsteered = rt.slot_focus_milli.get(sid).copied().unwrap_or(0) == 0;
                let focus_mismatch = rt.slot_focus_milli.get(sid).copied().unwrap_or(0) != req_focus_milli;
                let prev_tenant = rt.slot_tenants.get(sid).copied().unwrap_or(0);
                let tenant_mismatch = req.tenant_id != 0 && prev_tenant != 0 && prev_tenant != req.tenant_id;
                if (focus_mismatch || tenant_mismatch) && !rt.slot_prefixes[sid].is_empty() {
                    if slot_is_unsteered
                        && rt.shadow_cache.is_enabled()
                        && rt.slot_prefixes[sid].len() >= rt.shadow_cache.min_tokens()
                    {
                        let _ = Self::dispatch_spill_slot_to_shadow_locked(&mut rt, sid);
                    }
                    Self::dispatch_reset_slot_locked(&mut rt, sid)?;
                }
                if !req.stateful {
                    match match_kind {
                        SlotSelectMatch::ExactContinuation => {}
                        SlotSelectMatch::PartialLcp { spill_before_rewind, .. } => {
                            if !focus_mismatch
                                && !tenant_mismatch
                                && slot_is_unsteered
                                && spill_before_rewind
                                && rt.shadow_cache.is_enabled()
                            {
                                let _ = Self::dispatch_spill_slot_to_shadow_locked(&mut rt, sid);
                            }
                        }
                        SlotSelectMatch::ColdOrEvict => {
                            let fp = BrainFingerprint::for_config(&rt.cfg);
                            let eff_partial_min = PARTIAL_LCP_MIN_TOKENS.max(sys_boundary_len.saturating_add(256));
                            let shadow_hit = if req_focus_milli == 0 && rt.shadow_cache.is_enabled() {
                                rt.shadow_cache
                                    .lookup_best_prefix_for_tenant(req.tenant_id, &full_ids, &fp)
                                    .or_else(|| {
                                        rt.shadow_cache.lookup_best_partial_prefix_for_tenant(
                                            req.tenant_id,
                                            &full_ids,
                                            &fp,
                                            eff_partial_min,
                                        )
                                    })
                            } else {
                                None
                            };
                            let sys_hit = if req_focus_milli == 0 && shadow_hit.is_none() && rt.sys_prefix_cache.is_enabled() {
                                rt.sys_prefix_cache
                                    .lookup_best_prefix_for_tenant(req.tenant_id, &full_ids, &fp)
                            } else {
                                None
                            };
                            // Track 9: Tier-3 NVMe prefix fallback (`--prefix-cache-dir`) survives restarts!
                            let nvme_hit = if req_focus_milli == 0
                                && shadow_hit.is_none()
                                && sys_hit.is_none()
                                && sys_boundary_len >= rt.sys_prefix_cache.min_tokens()
                                && sys_boundary_len <= full_ids.len()
                            {
                                let loaded = rt
                                    .nvme_prefix_tier
                                    .as_mut()
                                    .and_then(|tier| tier.load_by_tokens(&full_ids[..sys_boundary_len]).ok());
                                if let Some((_loc, ps)) = loaded {
                                    match ds4_nvme_snapshot_to_brain(&ps, &fp) {
                                        Ok(container) => {
                                            rt.nvme_prefix_hits += 1;
                                            let arc = Arc::new(container);
                                            if rt.sys_prefix_cache.is_enabled() {
                                                let _ = rt.sys_prefix_cache.spill_for_tenant(
                                                    req.tenant_id,
                                                    Arc::clone(&arc),
                                                    sys_boundary_len,
                                                    None,
                                                );
                                            }
                                            Some(arc)
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "  [NVME-PREFIX] WARNING: rejected invalid DS4 snapshot ({e})"
                                            );
                                            None
                                        }
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if slot_is_unsteered
                                && rt.shadow_cache.is_enabled()
                                && !rt.slot_prefixes[sid].is_empty()
                                && rt.slot_prefixes[sid].len() >= rt.shadow_cache.min_tokens()
                            {
                                let _ = Self::dispatch_spill_slot_to_shadow_locked(&mut rt, sid);
                            }
                            if let Some((sh_container, sh_ckpt, _matched)) = shadow_hit {
                                shadow_restore_ms =
                                    Self::dispatch_restore_shadow_locked(&mut rt, sid, sh_container, sh_ckpt)?;
                                if sid < rt.slot_tenants.len() {
                                    rt.slot_tenants[sid] = req.tenant_id;
                                }
                                self.sync_metrics_slots(&rt);
                            } else if let Some((sys_container, _, _matched)) = sys_hit {
                                sys_prefix_restore_ms =
                                    Self::dispatch_restore_shadow_locked(&mut rt, sid, sys_container, None)?;
                                if sid < rt.slot_tenants.len() {
                                    rt.slot_tenants[sid] = req.tenant_id;
                                }
                                self.sync_metrics_slots(&rt);
                            } else if let Some(nvme_container) = nvme_hit {
                                sys_prefix_restore_ms =
                                    Self::dispatch_restore_shadow_locked(&mut rt, sid, nvme_container, None)?;
                                if sid < rt.slot_tenants.len() {
                                    rt.slot_tenants[sid] = req.tenant_id;
                                }
                                self.sync_metrics_slots(&rt);
                            }
                        }
                    }
                }
                let (ids, prov) = if req.stateful && !rt.slot_prefixes[sid].is_empty() {
                    let prev = &rt.slot_prefixes[sid];
                    if full_ids.len() > prev.len() && full_ids[..prev.len()] == prev[..] {
                        (full_ids, full_prov)
                    } else {
                        let mut combined = prev.clone();
                        let mut combined_prov = if rt.slot_provenance[sid].len() == prev.len() {
                            rt.slot_provenance[sid].clone()
                        } else {
                            KvProvenanceTable::uniform(prev.len(), SPAN_USER)
                        };
                        match &req.input {
                            PromptInput::ChatMessages(msgs) => {
                                let turns: Vec<dyalith_tokenizer::ds4_tokenizer::ChatTurn<'_>> = msgs
                                    .iter()
                                    .map(|m| dyalith_tokenizer::ds4_tokenizer::ChatTurn {
                                        role: m.role.as_str(),
                                        content: m.content.as_str(),
                                        reasoning_content: m.reasoning_content.as_deref(),
                                        tool_calls: m.tool_calls.as_slice(),
                                        tool_call_id: m.tool_call_id.as_deref(),
                                    })
                                    .collect();
                                let (delta, delta_prov) =
                                    rt.tok.encode_chat_continuation_with_provenance(&turns, thinking, false);
                                combined.extend_from_slice(&delta);
                                combined_prov.extend_from_table(&delta_prov);
                            }
                            PromptInput::RawPrompt(s) => {
                                let delta = rt.tok.encode(s, false);
                                combined_prov.extend_from_table(&KvProvenanceTable::uniform(delta.len(), SPAN_USER));
                                combined.extend_from_slice(&delta);
                            }
                            PromptInput::TokenIds(extra) => {
                                combined_prov.extend_from_table(&KvProvenanceTable::uniform(extra.len(), SPAN_USER));
                                combined.extend_from_slice(extra);
                            }
                        }
                        (combined, combined_prov)
                    }
                } else {
                    (full_ids, full_prov)
                };
                (sid, ids, prov)
            };
            if prompt_ids.is_empty() {
                return Err("empty prompt".to_string());
            }
            if slot_id < rt.slot_provenance.len() {
                rt.slot_provenance[slot_id] = prompt_provenance.clone();
            }
            let prompt_ids_for_cache = prompt_ids.clone();
            let ablate_enabled = req.ablate.unwrap_or(rt.cfg.ablate_default) && rt.ablation.is_some();
            let ablate_scale = if ablate_enabled {
                let def_s = rt.ablation.as_ref().map(|a| a.default_scale).unwrap_or(1.0);
                Some(req.ablate_scale.unwrap_or(rt.cfg.ablate_scale * def_s))
            } else {
                None
            };
            let use_dspark = !req.ingest_only
                && req.quarantine.is_none()
                && req.use_dspark.unwrap_or(rt.cfg.use_dspark)
                && rt.cfg.use_dspark
                && rt.cfg.num_layers == NUM_BACKBONE_LAYERS;

            let fp_cap = BrainFingerprint::for_config(&rt.cfg);
            let slot_already_covers_sys = sys_boundary_len > 0
                && rt.slot_prefixes[slot_id].len() >= sys_boundary_len
                && rt.slot_prefixes[slot_id][..sys_boundary_len] == prompt_ids[..sys_boundary_len];
            let sys_prefix_capture_pos = if req_focus_milli == 0
                && rt.sys_prefix_cache.is_enabled()
                && !req.stateful
                && sys_boundary_len >= rt.sys_prefix_cache.min_tokens()
                && sys_boundary_len + 16 < prompt_ids.len()
                && !slot_already_covers_sys
                && !rt
                    .sys_prefix_cache
                    .has_exact_prefix_for_tenant(req.tenant_id, &prompt_ids[..sys_boundary_len], &fp_cap)
            {
                sys_boundary_len
            } else {
                0
            };
            let sys_prefix_capture_out = Arc::new(Mutex::new(None));
            let sys_prefix_capture_ik = Arc::new(Mutex::new(vec![None; rt.cfg.gpus.len()]));

            let prediction_ids = req
                .prediction_text
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|s| rt.tok.encode(s, false))
                .unwrap_or_default();
            let (tx, rx) = mpsc::channel::<StreamEvent>();
            let meta = Arc::new(JobSharedMeta {
                prompt_ids,
                prompt_provenance,
                sampling: req.sampling.clone(),
                reasoning_effort: req.reasoning_effort,
                ablate_scale,
                focus_scale,
                slot_id,
                use_dspark,
                ingest_only: req.ingest_only,
                quarantine: req.quarantine.clone(),
                prediction_ids,
                sys_prefix_capture_pos,
                sys_prefix_capture_out: Arc::clone(&sys_prefix_capture_out),
                sys_prefix_capture_ik,
                cancel: Arc::clone(&req.cancel),
                live_tokens_generated: Arc::clone(&self.live_tokens_generated),
                event_tx: Mutex::new(Some(tx)),
            });

            {
                let mut g = self.cont_shared.inbox.lock().unwrap();
                g.workers_busy = true;
                if slot_id < g.slot_in_flight.len() {
                    g.slot_in_flight[slot_id] = true;
                }
                self.cont_shared.counters.active_batch_size.store(1, Ordering::Relaxed);
            }
            {
                let (lock, cv) = &*rt.bus;
                let mut g = lock.lock().unwrap();
                g.op = Some(WorkerOp::Generate(meta));
                g.seq += 1;
                cv.notify_all();
            }
            break (
                slot_id,
                prompt_ids_for_cache,
                req_focus_milli,
                brain_clean,
                shadow_restore_ms,
                sys_prefix_restore_ms,
                sys_prefix_capture_pos,
                sys_prefix_capture_out,
                rx,
                false,
            );
        };

        // Phase 2 (LOCK-FREE!): Stream tokens concurrently while other requests admit & share MoE!
        let mut final_stats: Option<GenerateStats> = None;
        let mut err_msg: Option<String> = None;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Done(mut st) => {
                    st.shadow_restore_ms = shadow_restore_ms;
                    st.sys_prefix_restore_ms = sys_prefix_restore_ms;
                    on_event(StreamEvent::Done(st.clone()));
                    final_stats = Some(st);
                    break;
                }
                StreamEvent::Error(e) => {
                    on_event(StreamEvent::Error(e.clone()));
                    err_msg = Some(e);
                    break;
                }
                other => on_event(other),
            }
        }

        // Phase 3 (< 0.2 ms lock hold): Release slot flight flag, update prefix cache, sync metrics!
        self.cont_shared.mark_slot_done(slot_id);
        let mut rt = self.runtime.lock().unwrap();
        if sys_prefix_capture_pos > 0 {
            if let Some(captured_sys) = sys_prefix_capture_out.lock().unwrap().take() {
                if req_focus_milli == 0 && sys_prefix_capture_pos <= prompt_ids_for_cache.len() {
                    if let Some(ref mut tier) = rt.nvme_prefix_tier {
                        match ds4_brain_to_nvme_snapshot(
                            &prompt_ids_for_cache[..sys_prefix_capture_pos],
                            &captured_sys,
                        ) {
                            Ok(ps) => {
                                if let Err(e) = tier.save_snapshot(ps) {
                                    eprintln!("  [NVME-PREFIX] WARNING: save_snapshot failed ({e})");
                                } else {
                                    rt.nvme_prefix_saves += 1;
                                }
                            }
                            Err(e) => {
                                eprintln!("  [NVME-PREFIX] WARNING: encode snapshot failed ({e})");
                            }
                        }
                    }
                }
                let _ = rt.sys_prefix_cache.spill_for_tenant(
                    req.tenant_id,
                    Arc::new(captured_sys),
                    sys_prefix_capture_pos,
                    None,
                );
            }
        }
        if let Some(e) = err_msg {
            self.sync_metrics_slots(&rt);
            return Err(e);
        }
        let st = final_stats.ok_or_else(|| "generation terminated without Done event".to_string())?;
        // PR #40 (`OBS-28`) + PR #54: Update `rt.slot_prefixes` & `slot_positions` for BOTH completed requests
        // AND cancelled partial prefills (`committed_len >= CONT_CANCEL_RESUME_MIN_TOKENS` with preserved clean KV!)
        // so an immediate client timeout retry resumes at ~99% prefix reuse instead of restarting from 0!
        let preserve_cancelled_pf = st.finish_reason == "cancelled"
            && st.generated_ids.is_empty()
            && st.committed_len >= CONT_CANCEL_RESUME_MIN_TOKENS;
        if (!admitted_concurrently || st.committed_len > 0)
            && slot_id < rt.slot_prefixes.len()
            && (st.finish_reason != "cancelled" || preserve_cancelled_pf)
        {
            rt.slot_tick += 1;
            rt.slot_last_tick[slot_id] = rt.slot_tick;
            rt.slot_prompt_lens[slot_id] = if preserve_cancelled_pf {
                st.committed_len.min(prompt_ids_for_cache.len())
            } else {
                prompt_ids_for_cache.len()
            };
            let mut full_seq = Vec::with_capacity(prompt_ids_for_cache.len() + st.generated_ids.len());
            full_seq.extend_from_slice(&prompt_ids_for_cache);
            full_seq.extend_from_slice(&st.generated_ids);
            if st.committed_len > 0 && st.committed_len < full_seq.len() {
                full_seq.truncate(st.committed_len);
            }
            rt.slot_prefixes[slot_id] = full_seq;
            rt.slot_focus_milli[slot_id] = req_focus_milli;
            if slot_id < rt.slot_tenants.len() {
                rt.slot_tenants[slot_id] = req.tenant_id;
            }
        }
        if req.persist && st.finish_reason != "cancelled" {
            drop(rt);
            self.cont_shared.wait_workers_idle();
            let mut rt_p = self.runtime.lock().unwrap();
            let persist_name = brain_clean.or_else(|| rt_p.slot_brains.get(slot_id).cloned().flatten());
            if let Some(ref bname) = persist_name {
                let _ = Self::dispatch_save_brain_locked(&mut rt_p, slot_id, bname, None)?;
            }
            self.sync_metrics_slots(&rt_p);
            return Ok(st);
        }
        self.sync_metrics_slots(&rt);
        Ok(st)
    }

    pub fn generate_blocking(&self, req: GenerateRequest) -> Result<GenerateStats, String> {
        self.generate_stream(req, |_| {})
    }

    /// PR #35 Pillar 2 (`VTKV0001`): Atomically snapshot all non-empty hot GPU slots (FP4/TQ/FP16 KV,
    /// window rings, compressor states, `ckpt_*` + `43L`/`20L` anchors, `slot_focus_milli`) plus
    /// `SystemPrefixCache` and bounded `KvShadowCache` to `<dir>/volta_kv_state.vtkv`!
    pub fn checkpoint_state_to_dir(&self, dir: &Path) -> Result<StateCheckpointReport, String> {
        let t0 = Instant::now();
        self.cont_shared.wait_workers_idle();
        let rt = self.runtime.lock().unwrap();
        let tp = rt.cfg.gpus.len().max(1);
        let n_slots = rt.slot_prefixes.len();
        let fp = KvStateFingerprint::for_config(&rt.cfg);

        let mut slots_out: Vec<KvStateSlotSnapshot> = Vec::new();
        for sid in 0..n_slots {
            if rt.slot_prefixes[sid].is_empty() {
                continue;
            }
            let (tx, rx) = mpsc::channel();
            let op = Arc::new(SaveBrainOp {
                slot_id: sid,
                meta_json: format!("{{\"kind\":\"vtkv_state_slot\",\"slot_id\":{sid}}}"),
                shared_ik: Arc::new(Mutex::new(vec![None; tp])),
                done_tx: Mutex::new(Some(tx)),
            });
            {
                let (lock, cv) = &*rt.bus;
                let mut g = lock.lock().unwrap();
                g.op = Some(WorkerOp::SaveBrain(op));
                g.seq += 1;
                cv.notify_all();
            }
            let export_res = rx
                .recv()
                .map_err(|_| format!("worker terminated during VTKV0001 export of slot {sid}"))?;
            // PR #40 (`OBS-30`): Skip any inconsistent slot with a clear warning and STILL persist all healthy slots!
            let (container, ckpt_opt) = match export_res {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!(
                        "  [STATE-PERSIST] WARNING: skipping slot {sid} during VTKV0001 checkpoint ({e}); continuing with remaining healthy slots"
                    );
                    continue;
                }
            };
            if container.header.pos == 0 {
                continue;
            }
            slots_out.push(KvStateSlotSnapshot {
                slot_id: sid,
                prompt_len: rt.slot_prompt_lens[sid],
                last_tick: rt.slot_last_tick[sid],
                focus_milli: rt.slot_focus_milli.get(sid).copied().unwrap_or(0),
                brain_name: rt.slot_brains[sid].clone(),
                container: Arc::new(container),
                ckpt: ckpt_opt,
            });
        }

        let sys_prefixes: Vec<KvStateCacheSnapshot> =
            rt.sys_prefix_cache.export_entries(rt.sys_prefix_cache.max_bytes());
        let max_sh_b = resolve_state_max_shadow_bytes().min(rt.shadow_cache.max_bytes().max(1));
        let shadows: Vec<KvStateCacheSnapshot> = if rt.shadow_cache.is_enabled() {
            rt.shadow_cache.export_entries(max_sh_b)
        } else {
            Vec::new()
        };

        let header = KvStateHeader {
            version: STATE_VERSION,
            flags: 0,
            kv_format: rt.cfg.kv_format,
            num_layers: rt.cfg.num_layers as u32,
            parallel_slots: rt.cfg.parallel as u32,
            tp_size: tp as u32,
            max_context: rt.cfg.max_context as u64,
            yarn_factor_bits: fp.brain_fp.yarn_factor_bits,
            created_unix: now_unix_secs(),
            state_fingerprint: fp.state_fingerprint,
            num_hot_slots: slots_out.len() as u32,
            num_sys_prefix_entries: sys_prefixes.len() as u32,
            num_shadow_entries: shadows.len() as u32,
        };
        let total_tokens: usize = slots_out.iter().map(|s| s.container.header.pos as usize).sum();
        let snap = KvStateSnapshot {
            header,
            slots: slots_out,
            sys_prefixes,
            shadows,
        };
        let path = state_file_path(dir);
        let (written_bytes, digest) = snap.save_atomic(&path)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "  [STATE-PERSIST] Saved {} hot slot(s) ({total_tokens} tokens) + {} sys_prefix + {} shadow entries ({:.2} MiB) to {} in {:.1} ms",
            snap.slots.len(),
            snap.sys_prefixes.len(),
            snap.shadows.len(),
            (written_bytes as f64) / (1024.0 * 1024.0),
            path.display(),
            elapsed_ms,
        );
        Ok(StateCheckpointReport {
            path: path.to_string_lossy().into_owned(),
            slots: snap.slots.len(),
            tokens: total_tokens,
            sys_prefix_entries: snap.sys_prefixes.len(),
            shadow_entries: snap.shadows.len(),
            bytes: written_bytes,
            elapsed_ms,
            sha256_hex: sha256_hex(&digest),
        })
    }

    /// PR #35 Pillar 2: Save state to `VOLTA_STATE_DIR` on graceful shutdown if `VOLTA_STATE_PERSIST != 0`
    /// and there is any non-empty hot slot or cached prefix/shadow entry worth preserving.
    pub fn checkpoint_state_if_enabled(&self) -> Result<Option<StateCheckpointReport>, String> {
        if !resolve_state_persist_enabled() {
            return Ok(None);
        }
        let has_any = {
            self.cont_shared.wait_workers_idle();
            let rt = self.runtime.lock().unwrap();
            rt.slot_prefixes.iter().any(|p| !p.is_empty())
                || rt.sys_prefix_cache.stats().entries > 0
                || rt.shadow_cache.stats().entries > 0
        };
        if !has_any {
            return Ok(None);
        }
        let dir = resolve_state_dir();
        self.checkpoint_state_to_dir(&dir).map(Some)
    }

    /// PR #35 Pillar 2: Verify and restore `"VTKV0001"` hot KV state from `<dir>/volta_kv_state.vtkv`
    /// into VRAM + RAM caches right after startup. Gracefully warns & skips on mismatch/corruption —
    /// NEVER blocks boot!
    pub fn restore_state_from_dir(&self, dir: &Path, consume: bool) -> Result<StateRestoreReport, String> {
        let path = state_file_path(dir);
        if !path.exists() {
            return Ok(StateRestoreReport::default());
        }
        let t0 = Instant::now();
        self.cont_shared.wait_workers_idle();
        let mut rt = self.runtime.lock().unwrap();
        let expected_fp = KvStateFingerprint::for_config(&rt.cfg);
        let (snap, _digest) = match KvStateSnapshot::load_from_file_verified(&path, Some(&expected_fp)) {
            Ok(v) => v,
            Err(e) => {
                eprintln!(
                    "  [STATE-RESTORE] WARNING: skipping invalid/mismatched snapshot {} ({e})",
                    path.display()
                );
                if consume {
                    let _ = std::fs::remove_file(&path);
                }
                return Ok(StateRestoreReport::default());
            }
        };

        let n_slots = rt.slot_prefixes.len();
        let mut restored_slots = 0usize;
        let mut restored_tokens = 0usize;
        let mut max_tick = rt.slot_tick;

        // Restore oldest-tick slots first so the hottest (`max last_tick`) slot remains active in VRAM with 0 switch!
        let mut slot_order: Vec<usize> = (0..snap.slots.len()).collect();
        slot_order.sort_by_key(|&i| snap.slots[i].last_tick);
        for s_idx in slot_order {
            let sl = &snap.slots[s_idx];
            if sl.slot_id >= n_slots || sl.container.header.pos == 0 {
                continue;
            }
            let sid = sl.slot_id;
            let pos = sl.container.header.pos as usize;
            let tok_ids = sl.container.token_ids.clone();
            let (tx, rx) = mpsc::channel();
            let op = Arc::new(LoadBrainOp {
                slot_id: sid,
                container: Arc::clone(&sl.container),
                ckpt: sl.ckpt.clone().map(Arc::new),
                done_tx: Mutex::new(Some(tx)),
            });
            {
                let (lock, cv) = &*rt.bus;
                let mut g = lock.lock().unwrap();
                g.op = Some(WorkerOp::LoadBrain(op));
                g.seq += 1;
                cv.notify_all();
            }
            if let Err(e) = rx
                .recv()
                .map_err(|_| "worker terminated during VTKV0001 restore".to_string())
                .and_then(|r| r)
            {
                eprintln!(
                    "  [STATE-RESTORE] WARNING: failed to restore slot {sid} ({e}) — skipping slot"
                );
                continue;
            }
            rt.slot_prefixes[sid] = tok_ids;
            rt.slot_prompt_lens[sid] = sl.prompt_len.min(pos);
            rt.slot_last_tick[sid] = sl.last_tick;
            if sid < rt.slot_focus_milli.len() {
                rt.slot_focus_milli[sid] = sl.focus_milli;
            }
            if sid < rt.slot_tenants.len() {
                rt.slot_tenants[sid] = rt.cfg.primary_tenant_id();
            }
            rt.slot_brains[sid] = sl.brain_name.clone();
            max_tick = max_tick.max(sl.last_tick);
            restored_slots += 1;
            restored_tokens += pos;
        }
        rt.slot_tick = max_tick;

        let restored_tenant = rt.cfg.primary_tenant_id();
        let mut restored_sys = 0usize;
        for sp in snap.sys_prefixes.iter().rev() {
            if rt.sys_prefix_cache.spill_for_tenant(
                restored_tenant,
                Arc::clone(&sp.container),
                sp.prompt_len,
                sp.ckpt.clone(),
            ) {
                restored_sys += 1;
            }
        }
        let mut restored_shadow = 0usize;
        for sh in snap.shadows.iter().rev() {
            if rt.shadow_cache.spill_for_tenant(
                restored_tenant,
                Arc::clone(&sh.container),
                sh.prompt_len,
                sh.ckpt.clone(),
            ) {
                restored_shadow += 1;
            }
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.sync_metrics_slots(&rt);
        {
            let mut m = self.metrics.lock().unwrap();
            m.state_restored_slots = restored_slots;
            m.state_restored_tokens = restored_tokens;
            m.state_restore_ms = elapsed_ms;
        }
        if consume {
            let _ = std::fs::remove_file(&path);
        }
        println!(
            "  [STATE-RESTORE] Restored {restored_slots} hot slot(s) ({restored_tokens} tokens) + {restored_sys} sys_prefix + {restored_shadow} shadow entries from {} in {:.1} ms",
            path.display(),
            elapsed_ms,
        );
        Ok(StateRestoreReport {
            slots: restored_slots,
            tokens: restored_tokens,
            sys_prefix_entries: restored_sys,
            shadow_entries: restored_shadow,
            elapsed_ms,
        })
    }

    pub fn shutdown(&self) {
        self.cont_shared.wait_workers_idle();
        self.runtime.lock().unwrap().shutdown_workers();
    }
}

/// Helper: emit incremental UTF-8 deltas for `ThinkStreamSplitter` (`ReasoningDelta` vs `ContentDelta`).
fn emit_splitter_deltas(
    tok: &Ds4Tokenizer,
    sp: &mut ThinkStreamSplitter,
    tx: Option<&mpsc::Sender<StreamEvent>>,
) {
    let Some(tx) = tx else { return };
    if !sp.think_ids.is_empty() {
        let full = tok.decode(&sp.think_ids, true);
        if !full.ends_with('\u{FFFD}')
            && full.len() > sp.think_printed_bytes
            && full.is_char_boundary(sp.think_printed_bytes)
        {
            let delta = full[sp.think_printed_bytes..].to_string();
            sp.think_printed_bytes = full.len();
            let _ = tx.send(StreamEvent::ReasoningDelta(delta));
        }
    }
    if !sp.content_ids.is_empty() {
        let full = tok.decode(&sp.content_ids, true);
        if !full.ends_with('\u{FFFD}')
            && full.len() > sp.content_printed_bytes
            && full.is_char_boundary(sp.content_printed_bytes)
        {
            let delta = full[sp.content_printed_bytes..].to_string();
            sp.content_printed_bytes = full.len();
            let _ = tx.send(StreamEvent::ContentDelta(delta));
        }
    }
}

/// Core per-rank execution of one `JobSharedMeta` across all `tp` Volta workers in lockstep!
#[allow(clippy::too_many_arguments)]
fn execute_job_on_rank(
    ctx: &mut RankCtx,
    engram_state: &mut EngramHashState,
    weights: &SafeTensorsSet,
    tok: &Arc<Ds4Tokenizer>,
    cfg: &MayaConfig,
    job: &Arc<JobSharedMeta>,
    tx: Option<&mpsc::Sender<StreamEvent>>,
    cont: Option<&Arc<ContBatchShared>>,
) -> Result<(), String> {
    ctx.active_focus_scale = job.focus_scale;
    ctx.active_focus_row_scales.clear();
    ctx.active_ablate_row_scales.clear();
    ctx.active_quarantine = job.quarantine.as_ref().map(|q| {
        (
            q.clone(),
            dyalith_shield::QuarantineGrammarState::new(q.schema.clone()),
            Arc::clone(tok),
        )
    });
    // PR #44 Pillar 2: Freeze `Sess-EWMA`, `SeqMoE`, and SLRU evictions during short deterministic
    // background helper calls (`temp == 0.0 && max_tokens <= 16`) so helpers NEVER pollute hot sessions!
    let freeze_helper = resolve_helper_cache_freeze_enabled()
        && is_short_helper_request(job.sampling.temperature, job.sampling.max_tokens);
    ctx.experts.lru_mut().set_cache_updates_frozen(freeze_helper);
    let res = execute_job_on_rank_inner(ctx, engram_state, weights, tok, cfg, job, tx, cont);
    let _ = ctx.drain_async_dspark_prefire();
    ctx.experts.lru_mut().set_cache_updates_frozen(false);
    ctx.active_quarantine = None;
    ctx.active_focus_scale = None;
    ctx.active_focus_row_scales.clear();
    ctx.active_ablate_row_scales.clear();
    res
}

#[allow(clippy::too_many_arguments)]
fn execute_job_on_rank_inner(
    ctx: &mut RankCtx,
    engram_state: &mut EngramHashState,
    weights: &SafeTensorsSet,
    tok: &Ds4Tokenizer,
    cfg: &MayaConfig,
    job: &Arc<JobSharedMeta>,
    tx: Option<&mpsc::Sender<StreamEvent>>,
    cont: Option<&Arc<ContBatchShared>>,
) -> Result<(), String> {
    let p_ids = &job.prompt_ids;
    let total_p = p_ids.len();
    let max_new = job.sampling.max_tokens.max(1);
    let is_tq_mode = ctx.tq_gpu.is_some();
    let effective_ctx_cap = if is_tq_mode { ctx.max_context } else { ctx.kv.max_seq_len() };
    if total_p + 2 > effective_ctx_cap && cfg.kv_mode == KvMode::Resident && !is_tq_mode {
        return Err(format!(
            "prompt ({total_p} tokens) exceeds active GPU KV bank capacity ({effective_ctx_cap}); increase --max-context or enable --kv-format turboquant"
        ));
    }

    // Activate requested parallel slot & resolve PR #31 + PR #34 (`OBS-20`) exact KV reuse/rewind plan!
    // PR #51: Mirror `provenance` on ALL TP ranks in lockstep so counterfactual dual-bank masks stay 100% identical!
    ctx.switch_to_slot(job.slot_id)?;
    ctx.slots[ctx.active_slot].provenance = job.prompt_provenance.clone();
    if ctx.rank == 0 && ctx.shield_telemetry_enabled {
        ctx.shield_telemetry
            .reset_for_request(&ctx.slots[ctx.active_slot].provenance);
    }
    let cur_logical_pos = if let Some(ref tq) = ctx.tq_gpu { tq.logical_pos } else { ctx.kv.current_pos() };
    let eff_pf_max_c_pre = ctx.effective_pf_max_c(cfg.fast_prefill);
    let (warm_ced_skip_on, _warm_cpu_split_on, _warm_nstar) = resolve_pr38_warm_delta_flags();
    let ced_skip_on_pre = std::env::var("VOLTA_CED_SKIP").map(|v| v != "0").unwrap_or(true);
    let ced_skip_allowed = ced_skip_on_pre
        && warm_ced_skip_on
        && cfg.fast_prefill
        && eff_pf_max_c_pre >= 64
        && ctx.num_layers > CED_DECODER_START_LAYER;
    let (rewind_plan, lcp_pos) = {
        let sl = &ctx.slots[ctx.active_slot];
        plan_exact_kv_rewind_with_ced(
            p_ids,
            &sl.token_ids,
            cur_logical_pos,
            sl.window_ring_floor,
            sl.ckpt_pos,
            &sl.ckpt_token_ids,
            &sl.anchors,
            effective_ctx_cap,
            ced_skip_allowed,
            CED_DECODER_TAIL_MIN,
        )
    };
    let (prefix_reused, rewind_from, ced_encoder_rewind_pos) = match rewind_plan {
        KvRewindPlan::ExactFull(p) => (p, 0usize, None),
        KvRewindPlan::RingIntact(r_even) => {
            ctx.rollback_kv_to(r_even)?;
            (r_even, cur_logical_pos, None)
        }
        KvRewindPlan::AnchorRestore { anchor_idx, .. } => {
            let p = ctx.restore_window_anchor(anchor_idx)?;
            (p, if p > 0 { cur_logical_pos } else { 0 }, None)
        }
        KvRewindPlan::CedEncoderAnchorRestore { anchor_idx, .. } => {
            let p = ctx.restore_window_anchor(anchor_idx)?;
            (p, if p > 0 { cur_logical_pos } else { 0 }, if p > 0 { Some(p) } else { None })
        }
        KvRewindPlan::PrefillCheckpoint(_) => {
            let p = ctx.restore_prefill_checkpoint()?;
            (p, if p > 0 { cur_logical_pos } else { 0 }, None)
        }
        KvRewindPlan::ColdReset => (0usize, 0usize, None),
    };

    engram_state.reset();
    if prefix_reused > 0 {
        let _ = engram_state.compute_hashes(&p_ids[..prefix_reused], 0);
    } else {
        ctx.kv.reset();
        if let Some(ref mut tq) = ctx.tq_gpu {
            if ctx.rank == 0 {
                tq.shared_tq.clear();
            }
            tq.logical_pos = 0;
            tq.logical_clen = [0; 4];
            tq.ingested_clen = [0; 4];
            tq.ik_env_built_blks = [0; 4];
            tq.direct_vram_valid = [!tq.fp4_native; 4];
        }
        let sl = &mut ctx.slots[ctx.active_slot];
        sl.pos = 0;
        sl.token_ids.clear();
        sl.ckpt_pos = 0;
        sl.ckpt_token_ids.clear();
        sl.anchors.clear();
        sl.window_ring_floor = 0;
        ctx.hub.barrier();
    }

    let seed = job.sampling.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5EED_CAFE)
    });
    let mut rng = Rng64::from_seed(seed);
    let mut draft_rng = Rng64::from_seed(seed ^ 0xD5A8_C0DE_1234_5678);
    let use_coupled = cfg.coupled_drafts
        && job.sampling.temperature > 1e-6
        && std::env::var("VOLTA_COUPLED_DRAFTS").map(|v| v != "0").unwrap_or(true);

    let mut all_tokens: Vec<u32> = Vec::with_capacity(total_p + max_new);
    all_tokens.extend_from_slice(p_ids);

    // ---- Phase A: Prefill (HMMA.884 `M=64` fast prefill + PR #30 SystemPrefixCache capture + Short Follow-Up!) ----
    ctx.hub.barrier();
    let t_req_start = Instant::now();
    let mut pos = prefix_reused;
    let mut next_tok = 0u32;
    let greedy_prefill = SamplingParams::default();
    let prefill_max_chunk = if cfg.fast_prefill && cfg.prefill_chunk >= 64 { 64 } else { cfg.prefill_chunk.clamp(1, 6) };
    // Save a lightweight `5.5 MiB` bit-exact prefill checkpoint right before `<｜Assistant｜><think>` (`total_p - 2`)
    // so multi-turn agent loops (e.g. Hermes stripping reasoning_content) reuse 99%+ of KV in `<0.7 ms`!
    let ckpt_target = if total_p >= 66 { total_p - 2 } else { 0 };
    let eff_sys_cap = if job.sys_prefix_capture_pos > prefix_reused
        && job.sys_prefix_capture_pos < total_p
        && (ckpt_target == 0 || job.sys_prefix_capture_pos < ckpt_target)
    {
        job.sys_prefix_capture_pos
    } else {
        0
    };
    let total_new_tokens = total_p.saturating_sub(prefix_reused);
    // Exact lossless CED Decoder Skip on Prefill (PR #25 + PR #30 Pillar 2/3A):
    // NEVER skips layers inside `[0..eff_sys_cap)` so captured `SystemPrefixCache` containers have 100% exact L0..39 + MTP!
    let eff_pf_max_c = ctx.effective_pf_max_c(cfg.fast_prefill);
    let ced_skip_on = std::env::var("VOLTA_CED_SKIP").map(|v| v != "0").unwrap_or(true);
    let eff_ced_skip_on = ced_skip_on && (prefix_reused == 0 || warm_ced_skip_on);
    let ced_tail_end = if ckpt_target > 0 { ckpt_target } else { total_p };
    let (ced_prefix_start, ced_prefix_end) = resolve_ced_prefill_bounds(
        prefix_reused,
        eff_sys_cap,
        ced_tail_end,
        CED_DECODER_TAIL_MIN,
        eff_ced_skip_on,
        cfg.fast_prefill,
        eff_pf_max_c >= 64,
        ctx.num_layers,
    );
    let ced_tail_min_pos = match (ced_prefix_end > 0, ced_encoder_rewind_pos) {
        (true, Some(ep)) => Some(ced_prefix_end.max(ep)),
        (true, None) => Some(ced_prefix_end),
        (false, Some(ep)) => Some(ep),
        (false, None) => None,
    };
    let full_43_valid_from = if let Some(t_min) = ced_tail_min_pos {
        t_min.saturating_add(CED_DECODER_TAIL_MIN.saturating_sub(WINDOW_SIZE))
    } else {
        0
    };
    let mut last_anchor_pos = ctx.slots[ctx.active_slot]
        .anchors
        .last()
        .map(|a| a.pos)
        .unwrap_or(0);

    let pf_metrics_guard = if ctx.rank == 0 {
        ActivePrefillGuard::start(cont.map(|c| &c.counters), total_new_tokens)
    } else {
        ActivePrefillGuard::start(None, 0)
    };
    let pf_progress_refs = if ctx.rank == 0 {
        cont.map(|c| (&c.counters.active_prefill_done, &c.counters.total_prefill_tokens))
    } else {
        None
    };

    while pos < total_p {
        if ctx.sync_stop_flag(job.cancel.load(Ordering::Relaxed)) {
            if ctx.rank == 0 {
                if let Some(tx) = tx {
                    let _ = tx.send(StreamEvent::Done(GenerateStats {
                        prompt_tokens: total_p,
                        completion_tokens: 0,
                        reasoning_tokens: 0,
                        prefill_ms: t_req_start.elapsed().as_secs_f64() * 1e3,
                        decode_ms: 0.0,
                        ttft_ms: t_req_start.elapsed().as_secs_f64() * 1e3,
                        prefill_tok_s: 0.0,
                        decode_tok_s: 0.0,
                        dspark_steps: 0,
                        dspark_avg_accept: 0.0,
                        prompt_lookup_hits: 0,
                        suffix_hits: 0,
                        copy_draft_tok: 0,
                        lru_hit_rate: ctx.experts.lru().gpu_hit_rate(),
                        cpu_offload_rate: ctx.experts.lru().cpu_offload_rate(),
                        dma_miss_rate: ctx.experts.lru().dma_miss_rate(),
                        avg_cold_experts_per_layer: 0.0,
                        numa_hugepage_experts: ctx.numa_store.is_some() || ctx.numa_store_2bit.is_some(),
                        lru_resident: ctx.experts.lru().resident_count(),
                        lru_capacity: ctx.experts.lru().capacity(),
                        expert_dma_ms_per_tok: 0.0,
                        engram_ms_per_tok: 0.0,
                        allreduce_ms_per_tok: 0.0,
                        attn_ms_per_step: 0.0,
                        moe_ms_per_step: 0.0,
                        head_ms_per_step: 0.0,
                        draft_ms_per_step: 0.0,
                        seed_ms_per_step: 0.0,
                        finish_reason: "cancelled".to_string(),
                        reasoning_text: String::new(),
                        content_text: String::new(),
                        full_text: String::new(),
                        generated_ids: Vec::new(),
                        slot_id: job.slot_id,
                        ablate_active: job.ablate_scale.is_some(),
                        focus_active: job.focus_scale.is_some(),
                        think_loop_guard_triggered: false,
                        prefix_reused_tokens: prefix_reused,
                        shadow_restore_ms: 0.0,
                        sys_prefix_restore_ms: 0.0,
                        lcp_pos,
                        rewind_from,
                        committed_len: pos,
                        temperature: job.sampling.temperature,
                        coupled: use_coupled,
                        reasoning_effort: job.reasoning_effort,
                        shield_summary: Default::default(),
                    }));
                }
            }
            return Ok(());
        }
        let need_sys_cap = eff_sys_cap > 0 && pos < eff_sys_cap;
        let full_end = if ckpt_target > 0 && pos < ckpt_target {
            ckpt_target
        } else {
            total_p
        };
        let raw_ced_prefix_only =
            !need_sys_cap && ced_prefix_end > 0 && pos >= ced_prefix_start && pos < ced_prefix_end;
        // PR #38 Pillar 1: Whole-delta single-chunk inline CED!
        // When `[pos .. full_end)` fits in ONE superchunk (`<= eff_pf_max_c`), run `L0..19` ONCE on the
        // entire delta, project ONLY `Compressor(20) + Indexer.wk(20)` on `[0..tail_off)`, and run
        // `L20..39` ONLY on `[tail_off..chunk)` (`>= 2,668` tokens -> `0 ULP` exact, 0 double `L0..19` streaming!).
        let can_inline_ced = raw_ced_prefix_only
            && warm_ced_skip_on
            && cfg.fast_prefill
            && eff_pf_max_c >= 64
            && full_end.saturating_sub(pos) <= eff_pf_max_c
            && resolve_inline_ced_tail_start(
                pos,
                full_end - pos,
                ced_prefix_start,
                ced_prefix_end,
                false,
            )
            .is_some();
        let ced_prefix_only = raw_ced_prefix_only && !can_inline_ced;
        // PR #34 Pillar 1: If a concurrent client arrives while we are prefilling (outside CED prefix / sys capture),
        // seamlessly hand off to `run_cont_batch_session_on_rank` so bounded prefill chunks interleave 2:1 with decode!
        if let Some(cont_s) = cont {
            let can_pf_handoff = cont_s.enabled
                && cfg.parallel > 1
                && ctx.kv.live_slot_count() >= 2
                && !job.ingest_only
                && !need_sys_cap
                && !raw_ced_prefix_only
                && ctx.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(true);
            let has_pending = can_pf_handoff && cont_s.pending_count.load(Ordering::Acquire) > 0;
            if ctx.sync_stop_flag(has_pending) {
                drop(pf_metrics_guard);
                let mut sam_init = SamDrafter::new();
                if !job.prediction_ids.is_empty() {
                    sam_init.set_prediction(&job.prediction_ids);
                }
                let sp_init = ThinkStreamSplitter::new(
                    job.reasoning_effort.thinking_enabled(),
                    job.reasoning_effort.max_think_tokens(),
                );
                let init_slot = ContLiveSession {
                    job: Arc::clone(job),
                    tx: tx.cloned(),
                    region: ContKvRegion {
                        slot_id: job.slot_id,
                        live_ring_idx: 0,
                        base_pos: 0,
                        cap_pos: effective_ctx_cap,
                    },
                    engram_state: engram_state.clone(),
                    pos,
                    prefix_reused,
                    lcp_pos,
                    rewind_from,
                    prefill_done: false,
                    cur_tok: next_tok,
                    generated: Vec::new(),
                    all_tokens: p_ids[..pos].to_vec(),
                    sam_drafter: sam_init,
                    splitter: sp_init,
                    rng,
                    t_req_start,
                    t_dec_start: None,
                    prefill_s: 0.0,
                    ttft_ms: 0.0,
                    got_first_tok: false,
                    suffix_hits: 0,
                    copy_draft_tok: 0,
                    dspark_seeded: false,
                    ced_tail_min_pos,
                    clean_prefill_anchor: None,
                    finish_reason: "length".to_string(),
                    done: false,
                };
                let _ = run_cont_batch_session_on_rank(
                    ctx,
                    weights,
                    tok,
                    cfg,
                    effective_ctx_cap,
                    init_slot,
                    cont_s,
                    false,
                )?;
                return Ok(());
            }
        }
        let target_end = if need_sys_cap {
            eff_sys_cap
        } else if ced_prefix_only {
            ced_prefix_end
        } else if ckpt_target > 0 && pos < ckpt_target {
            ckpt_target
        } else {
            total_p
        };
        let rem = target_end - pos;
        let med_delta_fast = resolve_med_delta_fast_enabled();
        let (use_superchunk, planned_chunk) = match resolve_med_delta_prefill_plan(
            rem,
            total_new_tokens,
            prefix_reused,
            cfg.fast_prefill,
            eff_pf_max_c,
            ctx.exact_moe,
            prefill_max_chunk,
            med_delta_fast && !ced_prefix_only && !need_sys_cap,
        ) {
            PrefillDispatchMode::Superchunk { chunk } => (true, chunk),
            PrefillDispatchMode::MedDeltaZeroBorrow { chunk } => (false, chunk),
            PrefillDispatchMode::ShortBackbone { chunk } => (false, chunk),
        };
        if use_superchunk {
            let chunk = planned_chunk;
            let is_last_chunk = pos + chunk == total_p;
            let slice = &p_ids[pos..pos + chunk];
            let hashes = engram_state.compute_hashes(slice, pos);
            let samp_for_chunk = if is_last_chunk { &job.sampling } else { &greedy_prefill };
            let inline_tail_arg = if can_inline_ced {
                resolve_inline_ced_tail_start(pos, chunk, ced_prefix_start, ced_prefix_end, false)
            } else {
                None
            };
            let pred_opt = ctx.forward_prefill_superchunk(
                slice,
                pos,
                weights,
                &hashes,
                samp_for_chunk,
                &p_ids[..pos + chunk],
                &mut rng,
                job.ablate_scale,
                &job.cancel,
                ced_prefix_only,
                if ced_prefix_only { None } else { ced_tail_min_pos },
                inline_tail_arg,
                pf_progress_refs,
            )?;
            if ctx.rank == 0 {
                if let Some(c) = cont {
                    if ctx.last_pf_inline_ced_skipped_toks > 0 {
                        c.counters.warm_ced_inline_runs.fetch_add(1, Ordering::Relaxed);
                        c.counters
                            .warm_ced_skipped_toks
                            .fetch_add(ctx.last_pf_inline_ced_skipped_toks as u64, Ordering::Relaxed);
                    }
                    if ctx.last_pf_cpu_split_experts > 0 {
                        c.counters
                            .warm_cpu_split_experts
                            .fetch_add(ctx.last_pf_cpu_split_experts as u64, Ordering::Relaxed);
                    }
                }
            }
            let Some(pred) = pred_opt else {
                // PR #54: On mid-chunk B=1 cancel, invalidate dirty live VRAM ring and expose the last clean
                // anchor (`>= 16K`) so an immediate retry resumes cleanly via `CedEncoderAnchorRestore` (`0 ULP`)!
                let resume_pos = if last_anchor_pos >= CONT_CANCEL_RESUME_MIN_TOKENS && last_anchor_pos <= pos {
                    let sl = &mut ctx.slots[ctx.active_slot];
                    sl.pos = last_anchor_pos;
                    sl.token_ids = p_ids[..last_anchor_pos].to_vec();
                    sl.window_ring_floor = last_anchor_pos.saturating_add(1);
                    last_anchor_pos
                } else {
                    0
                };
                if ctx.rank == 0 {
                    if let Some(tx) = tx {
                        let _ = tx.send(StreamEvent::Done(GenerateStats {
                            prompt_tokens: total_p,
                            completion_tokens: 0,
                            reasoning_tokens: 0,
                            prefill_ms: t_req_start.elapsed().as_secs_f64() * 1e3,
                            decode_ms: 0.0,
                            ttft_ms: t_req_start.elapsed().as_secs_f64() * 1e3,
                            prefill_tok_s: 0.0,
                            decode_tok_s: 0.0,
                            dspark_steps: 0,
                            dspark_avg_accept: 0.0,
                            prompt_lookup_hits: 0,
                            suffix_hits: 0,
                            copy_draft_tok: 0,
                            lru_hit_rate: ctx.experts.lru().gpu_hit_rate(),
                            cpu_offload_rate: ctx.experts.lru().cpu_offload_rate(),
                            dma_miss_rate: ctx.experts.lru().dma_miss_rate(),
                            avg_cold_experts_per_layer: 0.0,
                            numa_hugepage_experts: ctx.numa_store.is_some() || ctx.numa_store_2bit.is_some(),
                            lru_resident: ctx.experts.lru().resident_count(),
                            lru_capacity: ctx.experts.lru().capacity(),
                            expert_dma_ms_per_tok: 0.0,
                            engram_ms_per_tok: 0.0,
                            allreduce_ms_per_tok: 0.0,
                            attn_ms_per_step: 0.0,
                            moe_ms_per_step: 0.0,
                            head_ms_per_step: 0.0,
                            draft_ms_per_step: 0.0,
                            seed_ms_per_step: 0.0,
                            finish_reason: "cancelled".to_string(),
                            reasoning_text: String::new(),
                            content_text: String::new(),
                            full_text: String::new(),
                            generated_ids: Vec::new(),
                            slot_id: job.slot_id,
                            ablate_active: job.ablate_scale.is_some(),
                            focus_active: job.focus_scale.is_some(),
                            think_loop_guard_triggered: false,
                            prefix_reused_tokens: prefix_reused,
                            shadow_restore_ms: 0.0,
                            sys_prefix_restore_ms: 0.0,
                            lcp_pos,
                            rewind_from,
                            committed_len: resume_pos,
                            temperature: job.sampling.temperature,
                            coupled: use_coupled,
                            reasoning_effort: job.reasoning_effort,
                            shield_summary: Default::default(),
                        }));
                    }
                }
                return Ok(());
            };
            let next_pos = pos + chunk;
            let want_full_anchor = !ced_prefix_only
                && next_pos >= full_43_valid_from + WINDOW_SIZE
                && next_pos != ckpt_target
                && next_pos < total_p
                && next_pos.saturating_sub(last_anchor_pos) >= ANCHOR_PREFILL_STRIDE;
            // PR #34 (`OBS-20`): Capture lightweight `2.50 MiB` (`0.22 ms`) `L0..19` encoder-only anchors at
            // `ced_prefix_only` superchunk boundaries so future compactions hitting inside `[0..453K)` reuse
            // `L0..19` + compressed KV `0..3` with `0 ULP` exactness instead of `reuse=0` cold re-prefill!
            let want_ced_enc_anchor = ced_prefix_only
                && next_pos % 2 == 0
                && next_pos >= WINDOW_SIZE
                && next_pos < total_p
                && next_pos.saturating_sub(last_anchor_pos) >= ANCHOR_PREFILL_STRIDE;
            let seed_for_sys = need_sys_cap && next_pos + WINDOW_SIZE > eff_sys_cap;
            if job.use_dspark && (next_pos + WINDOW_SIZE > total_p || seed_for_sys || want_full_anchor) {
                let tail_cnt = chunk.min(WINDOW_SIZE).min(DECODE_MAX_M);
                ctx.dspark_seed_batch(tail_cnt, next_pos - tail_cnt)?;
            }
            pos = next_pos;
            if let Some(ref mut tq) = ctx.tq_gpu {
                tq.logical_pos = pos;
            } else {
                ctx.kv.commit_tokens(pos.min(effective_ctx_cap));
            }
            let floor = if ced_prefix_only {
                pos
            } else {
                pos.saturating_sub(WINDOW_RING_CAP).max(full_43_valid_from)
            };
            let sl_cur = &mut ctx.slots[ctx.active_slot];
            sl_cur.window_ring_floor = sl_cur.window_ring_floor.max(floor);
            if eff_sys_cap > 0 && pos == eff_sys_cap {
                ctx.slots[ctx.active_slot].token_ids = p_ids[..pos].to_vec();
                if let Some((container, _)) = ctx.export_slot_to_brain(
                    job.slot_id,
                    cfg,
                    "{\"kind\":\"system_prefix\"}".to_string(),
                    &job.sys_prefix_capture_ik,
                )? {
                    *job.sys_prefix_capture_out.lock().unwrap() = Some(container);
                }
            }
            if want_full_anchor {
                ctx.capture_window_anchor(pos)?;
                last_anchor_pos = pos;
            } else if want_ced_enc_anchor {
                ctx.capture_window_anchor_layers(pos, CED_DECODER_START_LAYER as u8)?;
                last_anchor_pos = pos;
            }
            if ckpt_target > 0 && pos == ckpt_target {
                ctx.save_prefill_checkpoint(pos, &p_ids[..pos])?;
                last_anchor_pos = pos;
            }
            next_tok = pred;
            continue;
        }
        let chunk = planned_chunk;
        let is_last_chunk = pos + chunk == total_p;
        let slice = &p_ids[pos..pos + chunk];
        let hashes = engram_state.compute_hashes(slice, pos);
        let samp_for_chunk = if is_last_chunk { &job.sampling } else { &greedy_prefill };
        let preds = ctx.forward_backbone(
            slice,
            pos,
            weights,
            &hashes,
            samp_for_chunk,
            &p_ids[..pos + chunk],
            &mut rng,
            job.ablate_scale,
        )?;
        if ctx.rank == 0 {
            if let Some(c) = cont {
                c.counters.advance_prefill(chunk);
            }
        }
        let next_pos = pos + chunk;
        let want_anchor = !ced_prefix_only
            && next_pos >= full_43_valid_from + WINDOW_SIZE
            && next_pos != ckpt_target
            && next_pos < total_p
            && next_pos.saturating_sub(last_anchor_pos) >= ANCHOR_PREFILL_STRIDE;
        let seed_for_sys = need_sys_cap && next_pos + WINDOW_SIZE > eff_sys_cap;
        if job.use_dspark && (next_pos + WINDOW_SIZE > total_p || seed_for_sys || want_anchor) {
            ctx.dspark_seed_batch(chunk, pos)?;
        }
        pos = next_pos;
        if let Some(ref mut tq) = ctx.tq_gpu {
            tq.logical_pos = pos;
        } else {
            ctx.kv.commit_tokens(pos.min(effective_ctx_cap));
        }
        let floor = if ced_prefix_only {
            pos
        } else {
            pos.saturating_sub(WINDOW_RING_CAP).max(full_43_valid_from)
        };
        let sl_cur = &mut ctx.slots[ctx.active_slot];
        sl_cur.window_ring_floor = sl_cur.window_ring_floor.max(floor);
        if eff_sys_cap > 0 && pos == eff_sys_cap {
            ctx.slots[ctx.active_slot].token_ids = p_ids[..pos].to_vec();
            if let Some((container, _)) = ctx.export_slot_to_brain(
                job.slot_id,
                cfg,
                "{\"kind\":\"system_prefix\"}".to_string(),
                &job.sys_prefix_capture_ik,
            )? {
                *job.sys_prefix_capture_out.lock().unwrap() = Some(container);
            }
        }
        if want_anchor {
            ctx.capture_window_anchor(pos)?;
            last_anchor_pos = pos;
        }
        if ckpt_target > 0 && pos == ckpt_target {
            ctx.save_prefill_checkpoint(pos, &p_ids[..pos])?;
            last_anchor_pos = pos;
        }
        next_tok = *preds.last().unwrap();
    }
    drop(pf_metrics_guard);
    ctx.hub.barrier();
    let prefill_s = t_req_start.elapsed().as_secs_f64();
    let prefilled_new = total_p.saturating_sub(prefix_reused);

    // Reset per-request decode telemetry counters
    ctx.allreduce_us = 0.0;
    ctx.expert_dma_us = 0.0;
    ctx.engram_us = 0.0;
    ctx.t_attn_us = 0.0;
    ctx.t_moe_us = 0.0;
    ctx.t_head_us = 0.0;
    ctx.t_draft_us = 0.0;
    ctx.t_seed_us = 0.0;
    ctx.cold_experts_exec = 0;
    ctx.moe_layer_calls = 0;
    ctx.dprof.reset();
    ctx.pref_prof.reset();
    ctx.cmd.reset_stats();
    ctx.experts.lru_mut().reset_stats();
    let mut prev_hits_step = 0u64;
    let mut prev_tot_step = 0u64;
    let mut ema_gpu_hit: f64 = if ctx.experts.lru().resident_count() * 2 >= ctx.experts.lru().capacity() {
        0.88
    } else {
        0.50
    };
    // PR #18 Empirical EMA acceptance-driven adaptive R1 draft depth (100% lossless, lockstep across all ranks!):
    // On low-accept Cold Chat (`ema_acc < 3.35`), trims R1 to `3` drafts (`M=4`, saving ~5–7 ms/step);
    // on high-accept Warm/Code (`ema_acc >= 3.35`), automatically opens full `5` R1 drafts + `R2` chaining!
    let dspark_adaptive = std::env::var("VOLTA_DSPARK_ADAPTIVE").map(|v| v != "0").unwrap_or(true)
        && std::env::var_os("VOLTA_DSPARK_R1_MAX_DRAFTS").is_none();
    let dspark_adapt_thr: f64 = std::env::var("VOLTA_DSPARK_ADAPT_THR")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(3.35);
    let mut ema_acc: f64 = 2.8;

    // ---- Phase B: Decode (`M=1` raw, `SamDrafter`/`HashCopyDrafter`, OR Hybrid `SAM + DSpark + TokenRecycle` `M<=16`) ----
    let mut generated: Vec<u32> = Vec::with_capacity(max_new);
    let mut hash_drafter = HashCopyDrafter::new(16);
    let mut sam_drafter = SamDrafter::new();
    if !job.prediction_ids.is_empty() {
        sam_drafter.set_prediction(&job.prediction_ids);
    }
    if std::env::var("VOLTA_TOKEN_RECYCLE_RESET").map(|v| v == "1").unwrap_or(false) {
        ctx.token_recycler.reset();
    }
    let recycle_tree_cap_env: Option<usize> = std::env::var("VOLTA_RECYCLE_TREE_CAP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let mut splitter = ThinkStreamSplitter::new(
        job.reasoning_effort.thinking_enabled(),
        job.reasoning_effort.max_think_tokens(),
    );
    let mut cur_tok = next_tok;
    let mut dspark_steps = 0usize;
    let mut dspark_accepted_sum = 0usize;
    let mut prompt_lookup_hits = 0usize;
    let mut suffix_hits = 0usize;
    let mut copy_draft_tok = 0usize;
    let mut finish_reason = if job.ingest_only {
        "ingest".to_string()
    } else {
        "length".to_string()
    };
    let mut ttft_ms = prefill_s * 1e3;
    let mut got_first_tok = false;

    let t_dec = Instant::now();
    while !job.ingest_only && generated.len() < max_new {
        if pos + 12 >= effective_ctx_cap {
            finish_reason = "length".to_string();
            break;
        }
        if !got_first_tok {
            ttft_ms = t_req_start.elapsed().as_secs_f64() * 1e3;
            got_first_tok = true;
        }

        generated.push(cur_tok);
        if ctx.rank == 0 {
            job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
        }
        all_tokens.push(cur_tok);
        let force_end_think = splitter.push_token(cur_tok);
        {
            let gen_kind = if splitter.in_think {
                SPAN_ASSISTANT | SPAN_THINK
            } else {
                SPAN_ASSISTANT
            };
            let sl_prov = &mut ctx.slots[ctx.active_slot].provenance;
            sl_prov.push_token(gen_kind, u16::MAX);
            if ctx.rank == 0 {
                if ctx.shield_telemetry_enabled {
                    ctx.shield_telemetry.observe_generated_token(
                        cur_tok,
                        sl_prov.len().saturating_sub(1),
                        sl_prov,
                        ctx.shield_trace.as_mut(),
                    );
                }
                // PR #50: Advance Quarantined Q-LLM grammar state strictly on non-think content tokens
                if let Some((_, ref mut q_state, _)) = ctx.active_quarantine {
                    if !splitter.in_think
                        && cur_tok != THINK_END_ID
                        && cur_tok != EOS_TOKEN_ID
                        && cur_tok != EOT_TOKEN_ID
                    {
                        if let Some(bytes) = tok.id_to_bytes().get(cur_tok as usize) {
                            q_state.push_bytes(bytes);
                        }
                    }
                }
            }
        }
        if ctx.rank == 0 && cur_tok != EOS_TOKEN_ID && cur_tok != EOT_TOKEN_ID {
            emit_splitter_deltas(tok, &mut splitter, tx);
        }

        // Check EOS/EOT, stop sequences, and cancellation in lockstep across all TP ranks!
        let mut stop_now = cur_tok == EOS_TOKEN_ID || cur_tok == EOT_TOKEN_ID;
        if stop_now {
            finish_reason = "stop".to_string();
        }
        if !stop_now && ctx.rank == 0 && !job.sampling.stop.is_empty() {
            let content_now = tok.decode(&splitter.content_ids, true);
            if job.sampling.stop.iter().any(|s| !s.is_empty() && content_now.contains(s.as_str())) {
                stop_now = true;
                finish_reason = "stop".to_string();
            }
        }
        let cancelled = job.cancel.load(Ordering::Relaxed);
        if cancelled {
            stop_now = true;
            finish_reason = "cancelled".to_string();
        }
        if ctx.sync_stop_flag(stop_now) {
            break;
        }
        if generated.len() >= max_new {
            finish_reason = "length".to_string();
            break;
        }

        // PR #34 Pillar 1: 50-ns lock-free check for concurrent HTTP arrivals (`B = 2..4` True Continuous Batching!).
        if let Some(cont_s) = cont {
            let can_handoff = cont_s.enabled
                && cfg.parallel > 1
                && ctx.kv.live_slot_count() >= 2
                && !force_end_think
                && ctx.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(true);
            let has_pending = can_handoff && cont_s.pending_count.load(Ordering::Acquire) > 0;
            if ctx.sync_stop_flag(has_pending) {
                let init_slot = ContLiveSession {
                    job: Arc::clone(job),
                    tx: tx.cloned(),
                    region: ContKvRegion {
                        slot_id: job.slot_id,
                        live_ring_idx: 0,
                        base_pos: 0,
                        cap_pos: effective_ctx_cap,
                    },
                    engram_state: engram_state.clone(),
                    pos,
                    prefix_reused,
                    lcp_pos,
                    rewind_from,
                    prefill_done: true,
                    cur_tok,
                    generated,
                    all_tokens,
                    sam_drafter,
                    splitter,
                    rng,
                    t_req_start,
                    t_dec_start: Some(t_dec),
                    prefill_s,
                    ttft_ms,
                    got_first_tok,
                    suffix_hits,
                    copy_draft_tok,
                    dspark_seeded: ctx.dspark.is_some(),
                    ced_tail_min_pos: None,
                    clean_prefill_anchor: None,
                    finish_reason,
                    done: false,
                };
                if let Some(back) = run_cont_batch_session_on_rank(
                    ctx,
                    weights,
                    tok,
                    cfg,
                    effective_ctx_cap,
                    init_slot,
                    cont_s,
                    true,
                )? {
                    // PR #40 (`OBS-29`): Secondary concurrent session finished -> IMMEDIATELY resume full `B=1`
                    // `DSpark + TreeSpark` (`60–110 tok/s`) with ZERO lost state or duplicate tokens!
                    // Note: `back.cur_tok` was ALREADY pushed to `generated`/`all_tokens`/`splitter` and emitted
                    // inside `run_cont_batch_session_on_rank`, so we MUST forward `cur_tok` at `pos` FIRST (and
                    // refresh `dspark_seed_batch`) before `continue` loops back to emit the NEXT token!
                    pos = back.pos;
                    cur_tok = back.cur_tok;
                    generated = back.generated;
                    all_tokens = back.all_tokens;
                    sam_drafter = back.sam_drafter;
                    splitter = back.splitter;
                    rng = back.rng;
                    *engram_state = back.engram_state;
                    suffix_hits = back.suffix_hits;
                    copy_draft_tok = back.copy_draft_tok;
                    finish_reason = back.finish_reason;
                    if pos + 12 >= effective_ctx_cap || generated.len() >= max_new {
                        break;
                    }
                    let hashes = engram_state.compute_hashes(&[cur_tok], pos);
                    ctx.active_focus_scale = job.focus_scale;
                    let outs = ctx.forward_backbone(
                        &[cur_tok],
                        pos,
                        weights,
                        &hashes,
                        &job.sampling,
                        &all_tokens,
                        &mut rng,
                        job.ablate_scale,
                    );
                    ctx.active_focus_scale = None;
                    let outs = outs?;
                    if job.use_dspark {
                        ctx.dspark_seed_batch(1, pos)?;
                    }
                    pos += 1;
                    if let Some(ref mut tq) = ctx.tq_gpu {
                        tq.logical_pos = pos;
                    } else {
                        ctx.kv.commit_tokens(pos);
                    }
                    cur_tok = outs[0];
                    continue;
                }
                return Ok(());
            }
        }

        // If soft `<think>` token budget (`low=256`, `medium=1024`) triggered, inject `</think>` cleanly!
        if force_end_think {
            let hashes = engram_state.compute_hashes(&[cur_tok], pos);
            let _ = ctx.forward_backbone(
                &[cur_tok],
                pos,
                weights,
                &hashes,
                &greedy_prefill,
                &all_tokens,
                &mut rng,
                job.ablate_scale,
            )?;
            if job.use_dspark {
                ctx.dspark_seed_batch(1, pos)?;
            }
            pos += 1;
            if let Some(ref mut tq) = ctx.tq_gpu {
                tq.logical_pos = pos;
            } else {
                ctx.kv.commit_tokens(pos);
            }
            cur_tok = THINK_END_ID;
            continue;
        }

        if job.use_dspark {
            // Sync 4-GPU rolling honest VRAM hit rate (`8 B` AllReduce once per step = ~2 µs) so all ranks
            // adapt DSpark speculation length identically in lockstep:
            // - Warm (`>= 0.85`): full `max_drafts = 5`, `cfg.dspark_conf` (100% peak warm Q&A / Code-Edit speed!)
            // - Warming (`0.65..0.85`): `max_drafts = 3`, `conf >= 0.35`
            // - Cold (`< 0.65`): `max_drafts = 2`, `conf >= 0.45` (cuts cold DDR4 expert burst ~2×!)
            let cur_h = ctx.experts.lru().hits;
            let cur_t = ctx.experts.lru().total_lookups();
            let dh = (cur_h.saturating_sub(prev_hits_step)) as f32;
            let dt = (cur_t.saturating_sub(prev_tot_step)) as f32;
            prev_hits_step = cur_h;
            prev_tot_step = cur_t;
            ctx.dev.buf_mut(ctx.ar_out_id).as_mut_slice()[..8].copy_from_slice(f32_bytes(&[dh, dt]));
            ctx.ar_sum(2);
            let sum2 = ctx.read_ar_in_f32(2);
            if sum2[1] > 0.5 {
                let step_hit = (sum2[0] as f64) / (sum2[1] as f64);
                ema_gpu_hit = 0.65 * ema_gpu_hit + 0.35 * step_hit;
            }
            let rem_budget = max_new.saturating_sub(generated.len()).saturating_sub(1);
            let ctx_headroom = effective_ctx_cap.saturating_sub(pos + 2);
            let max_hc_cap = rem_budget.min(ctx_headroom).min(15);
            let eff_conf = cfg.dspark_conf;
            let (max_drafts, chain_ok, eff_r1_cut_prob) = resolve_adaptive_dspark_limits(
                ema_acc,
                ema_gpu_hit,
                dspark_adapt_thr,
                ctx.dspark_max_rounds,
                rem_budget,
                ctx_headroom,
                dspark_adaptive,
                ctx.dspark_r1_cut_prob,
            );

            // PR #33 Pillar 3: Prioritized `COPY_FIRST` + Frequency-Weighted `SuffixDecoding` (`0` GPU draft FLOP,
            // up to 15 drafts = 16 tokens in ONE `HMMA.884` gy=1 tile!), checked BEFORE DSpark!
            // Priority 1: OpenAI `"prediction"` content; Priority 2: high-confidence suffix in prompt/history!
            let hc_drafts = if (cfg.prompt_lookup || !job.prediction_ids.is_empty()) && max_hc_cap >= 3 {
                let allow_16 = ema_gpu_hit >= 0.72 || !job.prediction_ids.is_empty();
                let (m6, m5) = if allow_16 {
                    (15usize.min(max_hc_cap), 12usize.min(max_hc_cap))
                } else {
                    (8usize.min(max_hc_cap), 6usize.min(max_hc_cap))
                };
                if ctx.sam_draft_enabled {
                    sam_drafter
                        .draft_copy_first(&all_tokens, m6, allow_16)
                        .map(|c| c.tokens)
                        .filter(|d| d.len() >= 3)
                } else {
                    hash_drafter.draft_for_dspark(&all_tokens, m6, m5).filter(|d| d.len() >= 4)
                }
            } else {
                None
            };

            let is_fp4_or_direct_kv = (0..4).all(|s| {
                let base_c = pos / KV_SOURCE_RATIOS[s];
                ctx.tq_gpu
                    .as_ref()
                    .map(|tq| {
                        if tq.fp4_native {
                            base_c + 32 <= tq.fp4_kv_cap[s] && (base_c + 32) / ctx.tp < tq.loc_cap[s]
                        } else {
                            tq.direct_vram_valid[s] && base_c + 32 <= ctx.kv.compress_cap(s)
                        }
                    })
                    .unwrap_or_else(|| base_c + 32 <= ctx.kv.compress_cap(s))
            });
            let wf_plan = compute_tree_theta_and_budgets(
                1,
                EXACT_MOE_MAX_M,
                ctx.tree_theta_override,
                ctx.tree_max_nodes_override,
            );
            let (eff_tree_theta, raw_tree_nodes, eff_tree_k) = adjust_tree_budget_for_moe_hit(
                wf_plan,
                ema_gpu_hit,
                job.sampling.is_greedy(),
                ctx.tree_theta_override,
                ctx.tree_max_nodes_override,
            );
            let eff_tree_nodes = raw_tree_nodes.min(1 + rem_budget.min(ctx_headroom));
            let hybrid_tree_ok = ctx.tree_spec_enabled
                && wf_plan.use_tree
                && is_fp4_or_direct_kv
                && pos + eff_tree_nodes + 2 < effective_ctx_cap
                && rem_budget >= 2
                && eff_tree_nodes >= 3
                && (job.sampling.is_greedy() || use_coupled);

            let tree_kv_safe = ctx.spec_tree_enabled
                && ctx.tree_spec_enabled
                && job.sampling.is_greedy()
                && pos + 16 < effective_ctx_cap
                && is_fp4_or_direct_kv;

            let mut hybrid_spec_tree: Option<(Vec<u32>, Vec<i16>, Option<HybridDraftTree>)> = None;
            let mut spec_tree: Option<(Vec<u32>, Vec<i16>, usize, usize, bool)> = None;
            let mut used_recycle_chain = false;
            let mut coupled_dists: Vec<SparseDist> = Vec::new();
            let (drafts, used_hc, ds_rounds, ds_base_len) = if let Some(d) = hc_drafts {
                (d, true, 0u8, 0usize)
            } else if hybrid_tree_ok {
                // PR #37: Calibrated Hybrid `DSpark + Suffix` Tree Speculation (`TreeSpark` Prop. 1 + `INV-T1`/`INV-T2`)!
                // Works losslessly for BOTH `T=1.0` (`<think>` coupled) AND `T=0` (greedy `0 ULP`) across `fp4_native` 1M & FP16!
                let t_dr = Instant::now();
                let eff_depth = wf_plan.max_depth.min(DSPARK_BLOCK).min(rem_budget).min(ctx_headroom);
                let use_suf_tree = (cfg.prompt_lookup || !job.prediction_ids.is_empty()) && ctx.sam_draft_enabled;
                let (t_toks, t_par, h_r0) = ctx.dspark_draft_hybrid_tree(
                    cur_tok,
                    pos - 1,
                    eff_tree_nodes,
                    eff_depth,
                    eff_tree_k,
                    eff_tree_theta,
                    cfg.coupled_draft_temp,
                    &job.sampling,
                    &all_tokens,
                    &mut sam_drafter,
                    use_suf_tree,
                    &mut draft_rng,
                    weights,
                )?;
                ctx.t_draft_us += t_dr.elapsed().as_secs_f64() * 1e6;
                if t_toks.len() >= 2 {
                    hybrid_spec_tree = Some((t_toks, t_par, h_r0));
                }
                (Vec::new(), false, 1u8, 0usize)
            } else if use_coupled {
                // PR #30 Pillar 1 (`OBS-12`, `COUPLED_DRAFTS`): exact stochastic drafting at `coupled_draft_temp * T`
                // (`0.7 * T` default) verified via Leviathan-Chen lossless coupling (`0` target distribution bias!).
                let t_dr = Instant::now();
                let (mut d, q_dists, r_used) = ctx.dspark_draft_coupled(
                    cur_tok,
                    pos - 1,
                    max_drafts,
                    cfg.coupled_draft_temp,
                    &job.sampling,
                    &all_tokens,
                    &mut draft_rng,
                    eff_r1_cut_prob,
                    chain_ok,
                    weights,
                )?;
                ctx.t_draft_us += t_dr.elapsed().as_secs_f64() * 1e6;
                coupled_dists = q_dists;
                let base_len = d.len();
                if cfg.prompt_lookup && ema_gpu_hit >= 0.78 && base_len >= 1 && base_len < max_hc_cap {
                    let rem_ext = max_hc_cap - base_len;
                    let ext_opt = if ctx.sam_draft_enabled {
                        sam_drafter.extend_from_suffix(&all_tokens, &d, rem_ext, rem_ext.min(20))
                    } else {
                        hash_drafter.extend_from_suffix(&all_tokens, &d, rem_ext, rem_ext.min(20))
                    };
                    if let Some(ext) = ext_opt {
                        d.extend_from_slice(&ext);
                    }
                }
                (d, false, r_used, base_len)
            } else {
                let t_dr = Instant::now();
                let (mut d, r_used, r1_probs, r1_sec_ids) =
                    ctx.dspark_draft(cur_tok, pos - 1, max_drafts, eff_conf, eff_r1_cut_prob, chain_ok, weights)?;
                ctx.t_draft_us += t_dr.elapsed().as_secs_f64() * 1e6;
                let base_len = d.len();
                let mut extended_hc = false;
                if cfg.prompt_lookup && ema_gpu_hit >= 0.78 && base_len >= 1 && base_len < max_hc_cap {
                    let rem_ext = max_hc_cap - base_len;
                    let ext_opt = if ctx.sam_draft_enabled {
                        sam_drafter.extend_from_suffix(&all_tokens, &d, rem_ext, rem_ext.min(20))
                    } else {
                        hash_drafter.extend_from_suffix(&all_tokens, &d, rem_ext, rem_ext.min(20))
                    };
                    if let Some(ext) = ext_opt {
                        d.extend_from_slice(&ext);
                        extended_hc = true;
                    }
                }
                if !extended_hc
                    && r_used == 1
                    && tree_kv_safe
                    && ema_gpu_hit >= 0.75
                    && base_len >= 2
                    && rem_budget >= 2
                {
                    // Find first uncertain trunk position `k_star` for alt branch / backup leaves!
                    let mut k_star: Option<usize> = None;
                    for j in 0..base_len {
                        if r1_probs[j] < 0.80 && r1_sec_ids[j] != d[j] {
                            k_star = Some(j);
                            break;
                        }
                    }
                    let mut node_toks = Vec::with_capacity(16);
                    let mut parent = Vec::with_capacity(16);
                    node_toks.push(cur_tok);
                    parent.push(-1i16);
                    for (j, &tk) in d.iter().enumerate() {
                        node_toks.push(tk);
                        parent.push(j as i16);
                    }
                    let trunk_nodes = node_toks.len(); // 1 + base_len (<= 6)
                    let mut has_deep_branch = false;
                    let mut branched_j: Option<usize> = None;

                    // Case A (Warm `>= 0.83` + strongly uncertain `k_star` `< 0.72`): draft full 5-tok alt branch!
                    if let Some(ks) = k_star {
                        if ema_gpu_hit >= 0.83 && r1_probs[ks] < 0.72 {
                            let alt0 = r1_sec_ids[ks];
                            let alt_rem = rem_budget.saturating_sub(ks + 1).min(DSPARK_BLOCK);
                            let t_br = Instant::now();
                            let br_toks = ctx.dspark_draft_branch(cur_tok, &d[..ks], alt0, pos - 1, alt_rem, weights)?;
                            ctx.t_draft_us += t_br.elapsed().as_secs_f64() * 1e6;
                            let alt0_idx = node_toks.len();
                            node_toks.push(alt0);
                            parent.push(ks as i16);
                            let mut prev_idx = alt0_idx;
                            for &bt in br_toks.iter().take(16usize.saturating_sub(node_toks.len())) {
                                let idx = node_toks.len();
                                node_toks.push(bt);
                                parent.push(prev_idx as i16);
                                prev_idx = idx;
                            }
                            has_deep_branch = br_toks.len() >= 1;
                            branched_j = Some(ks);
                        }
                    }
                    // Case B (Zero-draft-cost Top-2 backup leaves in remaining slots of the SAME M <= 16 tile!):
                    let mut cand_leaves: Vec<(usize, f32)> = (0..base_len)
                        .filter(|&j| Some(j) != branched_j && r1_probs[j] < 0.88 && r1_sec_ids[j] != d[j])
                        .map(|j| (j, r1_probs[j]))
                        .collect();
                    cand_leaves.sort_by(|a, b| a.1.total_cmp(&b.1));
                    for (j, _) in cand_leaves {
                        if node_toks.len() >= 16 {
                            break;
                        }
                        node_toks.push(r1_sec_ids[j]);
                        parent.push(j as i16);
                    }
                    let pre_recycle_nodes = node_toks.len();
                    // Case C (PR #27 Pillar 4B: Lossless Token Recycling enrichment in unused `M <= 16` slots!):
                    if ctx.token_recycle_enabled && ctx.token_recycler.updates > 0 {
                        let (tree_cap, def_rcap) = if ema_gpu_hit >= 0.90 {
                            (16usize, 6usize)
                        } else if ema_gpu_hit >= 0.82 && !ctx.exact_moe {
                            (14, 4)
                        } else if ema_gpu_hit >= 0.85 && ctx.exact_moe {
                            (12, 3)
                        } else {
                            (0, 0)
                        };
                        let rcap = recycle_tree_cap_env.unwrap_or(def_rcap);
                        if rcap > 0 && node_toks.len() < tree_cap {
                            let max_depth = rem_budget.min(ctx_headroom);
                            let _ = ctx.token_recycler.enrich_spec_tree(
                                &mut node_toks,
                                &mut parent,
                                trunk_nodes,
                                tree_cap,
                                rcap,
                                max_depth,
                            );
                        }
                    }
                    if node_toks.len() > trunk_nodes {
                        spec_tree = Some((node_toks, parent, trunk_nodes, pre_recycle_nodes, has_deep_branch));
                    }
                }
                if spec_tree.is_none()
                    && d.is_empty()
                    && ctx.token_recycle_enabled
                    && job.sampling.is_greedy()
                    && ema_gpu_hit >= 0.82
                    && rem_budget >= 1
                {
                    if let Some(rc) = ctx.token_recycler.draft_chain(cur_tok, rem_budget.min(ctx_headroom).min(4)) {
                        d = rc;
                        used_recycle_chain = true;
                    }
                }
                (d, false, r_used, base_len)
            };

            if let Some((tree_toks, tree_parent, hybrid_r0)) = hybrid_spec_tree {
                // PR #37: Exact Lossless Hybrid Tree Verification (`M <= 16` = 1 HMMA.884 tile, 0 bias at T=1.0, 0 ULP at T=0)!
                let m_ver = tree_toks.len();
                let cold_before = ctx.cold_experts_exec;
                let t_ver = Instant::now();
                let tm = SpecTreeMeta::new(pos, tree_parent);
                let hashes = engram_state.compute_hashes_tree(&tree_toks, &tm.parent, pos);
                let (mut win_nodes, mut accepted_toks, next_tok_pred, edge_outcomes) = ctx
                    .forward_backbone_hybrid_tree(
                        &tree_toks,
                        pos,
                        weights,
                        &hashes,
                        &job.sampling,
                        &all_tokens,
                        &mut rng,
                        job.ablate_scale,
                        &tm,
                        hybrid_r0.as_ref(),
                    )?;
                let ver_step_us = t_ver.elapsed().as_secs_f64() * 1e6;
                if ctx.rank == 0 {
                    let step_cold_per_l =
                        ((ctx.cold_experts_exec.saturating_sub(cold_before)) as f64)
                            / (ctx.num_layers.max(1) as f64);
                    ctx.caddtree_cost.observe_step(m_ver, step_cold_per_l, ver_step_us);
                    if let Some(c) = cont {
                        c.counters.record_decode_step_us(ver_step_us);
                    }
                }
                if ctx.dprof.enabled && m_ver < ctx.dprof.step_us_by_m.len() {
                    ctx.dprof.step_us_by_m[m_ver] += ver_step_us;
                    ctx.dprof.step_cnt_by_m[m_ver] += 1;
                }
                if ctx.rank == 0 {
                    ctx.tree_calibrator.update_from_outcomes(&edge_outcomes);
                    ctx.caltree_calibrator.update_from_outcomes(
                        &edge_outcomes,
                        job.sampling.temperature,
                        job.sampling.is_greedy(),
                    );
                }
                if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                    for (&in_tok, &(top4, n_v)) in tree_toks.iter().zip(ctx.last_verify_top4.iter()) {
                        if n_v > 0 {
                            ctx.token_recycler.update(in_tok, &top4[..n_v]);
                        }
                    }
                }
                // Clamp accepted tree tokens at `EOS`/`EOT` and `max_new` BEFORE committing KV (`OBS-15`)!
                let mut hit_eos = false;
                let mut keep_acc = 0usize;
                let rem_allow = max_new.saturating_sub(generated.len());
                for &dt in &accepted_toks {
                    if keep_acc >= rem_allow {
                        break;
                    }
                    keep_acc += 1;
                    if dt == EOS_TOKEN_ID || dt == EOT_TOKEN_ID {
                        hit_eos = true;
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                accepted_toks.truncate(keep_acc);
                win_nodes.truncate(1 + keep_acc);
                let step_toks = win_nodes.len();

                ctx.commit_tree_state(pos, &tm, &win_nodes)?;
                let t_sd = Instant::now();
                ctx.dspark_seed_batch_queued(step_toks, pos, false)?;
                ctx.t_seed_us += t_sd.elapsed().as_secs_f64() * 1e6;

                // PR #45 Pillar 2 (`SwiftSpec` `arXiv:2506.11309`): Pre-fire next step's `DSpark` `mtp.0..2` +
                // non-blocking `kick_async` `lm_head` right behind `dspark_seed_batch_queued` so GPU `lm_head`
                // overlaps 100% with CPU `engram_state + BPE + SSE + shared_tq.rollback + sam_drafter.ingest`!
                // Strictly `B2.6` history-only (`next_tok_pred` is already verified & committed!).
                let next_pos_async = pos + step_toks;
                let can_prefire_async = ctx.async_dspark_enabled
                    && ctx.dspark.is_some()
                    && job.use_dspark
                    && !hit_eos
                    && next_tok_pred != EOS_TOKEN_ID
                    && next_tok_pred != EOT_TOKEN_ID
                    && generated.len() + accepted_toks.len() + 1 < max_new
                    && next_pos_async + DSPARK_BLOCK + 2 < effective_ctx_cap;
                if can_prefire_async {
                    ctx.prefire_dspark_mtp_async(next_tok_pred, next_pos_async, weights)?;
                }

                let mut win_full = Vec::with_capacity(step_toks);
                win_full.push(cur_tok);
                win_full.extend_from_slice(&accepted_toks);
                engram_state.commit_tokens(&win_full, pos);

                dspark_steps += 1;
                dspark_accepted_sum += step_toks;
                ema_acc = 0.70 * ema_acc + 0.30 * (step_toks.min(6) as f64);
                ctx.dprof.tree_steps += 1;
                ctx.dprof.tree_nodes_sum += m_ver as u64;
                ctx.dprof.tree_acc_sum += step_toks as u64;
                if ctx.rank == 0 {
                    if let Some(c) = cont {
                        c.counters.tree_spec_steps.fetch_add(1, Ordering::Relaxed);
                        c.counters.tree_spec_nodes_sum.fetch_add(m_ver as u64, Ordering::Relaxed);
                        c.counters.tree_spec_accept_sum.fetch_add(step_toks as u64, Ordering::Relaxed);
                    }
                }

                for &dt in &accepted_toks {
                    generated.push(dt);
                    if ctx.rank == 0 {
                        job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                    }
                    all_tokens.push(dt);
                    let _ = splitter.push_token(dt);
                    {
                        let gen_kind = if splitter.in_think {
                            SPAN_ASSISTANT | SPAN_THINK
                        } else {
                            SPAN_ASSISTANT
                        };
                        let sl_prov = &mut ctx.slots[ctx.active_slot].provenance;
                        sl_prov.push_token(gen_kind, u16::MAX);
                        if ctx.rank == 0 && ctx.shield_telemetry_enabled {
                            ctx.shield_telemetry.observe_generated_token(
                                dt,
                                sl_prov.len().saturating_sub(1),
                                sl_prov,
                                ctx.shield_trace.as_mut(),
                            );
                        }
                    }
                }
                if ctx.rank == 0 {
                    emit_splitter_deltas(tok, &mut splitter, tx);
                }

                pos += step_toks;
                if let Some(ref mut tq) = ctx.tq_gpu {
                    tq.logical_pos = pos;
                    if ctx.rank == 0 {
                        tq.shared_tq.rollback_to(pos);
                    }
                    for s in 0..4 {
                        let nc = pos / KV_SOURCE_RATIOS[s];
                        tq.logical_clen[s] = nc;
                        tq.ingested_clen[s] = tq.ingested_clen[s].min(nc);
                        tq.ik_env_built_blks[s] = tq.ik_env_built_blks[s].min((nc / ctx.tp.max(1)) / CERT_DSA_BLOCK_LEN);
                    }
                    ctx.hub.barrier();
                } else {
                    ctx.kv.rollback_to(pos);
                }
                cur_tok = next_tok_pred;
                if hit_eos {
                    break;
                }
            } else if let Some((tree_toks, tree_parent, trunk_nodes, pre_recycle_nodes, has_deep_branch)) = spec_tree {
                // Exact Lossless Speculative Tree Verification (`M <= 16` = 1 HMMA.884 tile!)
                let tm = SpecTreeMeta::new(pos, tree_parent);
                let hashes = engram_state.compute_hashes_tree(&tree_toks, &tm.parent, pos);
                let targets = ctx.forward_backbone_tree(
                    &tree_toks,
                    pos,
                    weights,
                    &hashes,
                    &job.sampling,
                    &all_tokens,
                    &mut rng,
                    job.ablate_scale,
                    Some(&tm),
                )?;
                if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                    for (&in_tok, &(top4, n_v)) in tree_toks.iter().zip(ctx.last_verify_top4.iter()) {
                        if n_v > 0 {
                            ctx.token_recycler.update(in_tok, &top4[..n_v]);
                        }
                    }
                }
                let (mut win_nodes, mut accepted_toks, next_tok_pred) = tm.walk_greedy(&tree_toks, &targets);
                // PR #31 (OBS-15): Clamp accepted tree tokens at `EOS`/`EOT` and `max_new` BEFORE committing KV
                // so `tq.logical_pos == pos == all_tokens.len() == committed_len` ALWAYS holds!
                let mut hit_eos = false;
                let mut keep_acc = 0usize;
                let rem_allow = max_new.saturating_sub(generated.len());
                for &dt in &accepted_toks {
                    if keep_acc >= rem_allow {
                        break;
                    }
                    keep_acc += 1;
                    if dt == EOS_TOKEN_ID || dt == EOT_TOKEN_ID {
                        hit_eos = true;
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                accepted_toks.truncate(keep_acc);
                win_nodes.truncate(1 + keep_acc);
                let step_toks = win_nodes.len();
                let took_alt = win_nodes.iter().any(|&n| n >= trunk_nodes);
                let took_recycle = win_nodes.iter().any(|&n| n >= pre_recycle_nodes);

                // 1. Compact winning tree path KV + `main_hid_f32` + odd comp_state BEFORE `dspark_seed_batch`!
                ctx.commit_tree_state(pos, &tm, &win_nodes)?;
                let t_sd = Instant::now();
                ctx.dspark_seed_batch_queued(step_toks, pos, false)?;
                ctx.t_seed_us += t_sd.elapsed().as_secs_f64() * 1e6;

                // PR #45 Pillar 2 (`SwiftSpec` `arXiv:2506.11309`): Pre-fire next step's `DSpark` `mtp.0..2` +
                // non-blocking `kick_async` `lm_head` right behind `dspark_seed_batch_queued` so GPU `lm_head`
                // overlaps 100% with CPU `engram_state + BPE + SSE + shared_tq.rollback + sam_drafter.ingest`!
                // Strictly `B2.6` history-only (`next_tok_pred` is already verified & committed!).
                let next_pos_async = pos + step_toks;
                let can_prefire_async = ctx.async_dspark_enabled
                    && ctx.dspark.is_some()
                    && job.use_dspark
                    && !hit_eos
                    && next_tok_pred != EOS_TOKEN_ID
                    && next_tok_pred != EOT_TOKEN_ID
                    && generated.len() + accepted_toks.len() + 1 < max_new
                    && next_pos_async + DSPARK_BLOCK + 2 < effective_ctx_cap;
                if can_prefire_async {
                    ctx.prefire_dspark_mtp_async(next_tok_pred, next_pos_async, weights)?;
                }

                let mut win_full = Vec::with_capacity(step_toks);
                win_full.push(cur_tok);
                win_full.extend_from_slice(&accepted_toks);
                engram_state.commit_tokens(&win_full, pos);

                dspark_steps += 1;
                dspark_accepted_sum += step_toks;
                if !used_hc {
                    ema_acc = 0.70 * ema_acc + 0.30 * (step_toks.min(6) as f64);
                }
                ctx.dprof.tree_steps += 1;
                ctx.dprof.tree_acc_sum += step_toks as u64;
                if took_recycle {
                    ctx.dprof.recycle_tree_wins += 1;
                }
                if took_alt {
                    if has_deep_branch && win_nodes.iter().filter(|&&n| n >= trunk_nodes).count() >= 2 {
                        ctx.dprof.tree_branch_wins += 1;
                    } else {
                        ctx.dprof.tree_leaf_wins += 1;
                    }
                }

                for &dt in &accepted_toks {
                    generated.push(dt);
                    if ctx.rank == 0 {
                        job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                    }
                    all_tokens.push(dt);
                    let _ = splitter.push_token(dt);
                    {
                        let gen_kind = if splitter.in_think {
                            SPAN_ASSISTANT | SPAN_THINK
                        } else {
                            SPAN_ASSISTANT
                        };
                        let sl_prov = &mut ctx.slots[ctx.active_slot].provenance;
                        sl_prov.push_token(gen_kind, u16::MAX);
                        if ctx.rank == 0 && ctx.shield_telemetry_enabled {
                            ctx.shield_telemetry.observe_generated_token(
                                dt,
                                sl_prov.len().saturating_sub(1),
                                sl_prov,
                                ctx.shield_trace.as_mut(),
                            );
                        }
                    }
                }
                if ctx.rank == 0 {
                    emit_splitter_deltas(tok, &mut splitter, tx);
                }

                pos += step_toks;
                if let Some(ref mut tq) = ctx.tq_gpu {
                    tq.logical_pos = pos;
                    if ctx.rank == 0 {
                        tq.shared_tq.rollback_to(pos);
                    }
                    for s in 0..4 {
                        let nc = pos / KV_SOURCE_RATIOS[s];
                        tq.logical_clen[s] = nc;
                        tq.ingested_clen[s] = tq.ingested_clen[s].min(nc);
                        tq.ik_env_built_blks[s] = tq.ik_env_built_blks[s].min((nc / ctx.tp.max(1)) / CERT_DSA_BLOCK_LEN);
                    }
                    ctx.hub.barrier();
                } else {
                    ctx.kv.rollback_to(pos);
                }
                cur_tok = next_tok_pred;
                if hit_eos {
                    break;
                }
            } else if drafts.is_empty() {
                let hashes = engram_state.compute_hashes(&[cur_tok], pos);
                let preds = ctx.forward_backbone(
                    &[cur_tok],
                    pos,
                    weights,
                    &hashes,
                    &job.sampling,
                    &all_tokens,
                    &mut rng,
                    job.ablate_scale,
                )?;
                if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                    let (top4, n_v) = ctx.last_verify_top4[0];
                    if n_v > 0 {
                        ctx.token_recycler.update(cur_tok, &top4[..n_v]);
                    }
                }
                let t_sd = Instant::now();
                ctx.dspark_seed_batch_queued(1, pos, false)?;
                ctx.t_seed_us += t_sd.elapsed().as_secs_f64() * 1e6;
                pos += 1;
                if let Some(ref mut tq) = ctx.tq_gpu {
                    tq.logical_pos = pos;
                } else {
                    ctx.kv.commit_tokens(pos);
                }
                dspark_steps += 1;
                dspark_accepted_sum += 1;
                cur_tok = preds[0];
            } else {
                // 2. Verify `[cur_tok, drafts..]` (`M = 1 + drafts.len() <= 16`) in ONE Tensor Core HMMA.884 pass!
                let mut verify_ids = Vec::with_capacity(1 + drafts.len());
                verify_ids.push(cur_tok);
                verify_ids.extend_from_slice(&drafts);
                let m_ver = verify_ids.len();
                let t_ver = Instant::now();
                let hashes = engram_state.compute_hashes(&verify_ids, pos);
                let (accepted_drafts, next_tok_after_verify) = if use_coupled {
                    ctx.forward_backbone_coupled(
                        &verify_ids,
                        pos,
                        weights,
                        &hashes,
                        &job.sampling,
                        &all_tokens,
                        &mut rng,
                        job.ablate_scale,
                        &drafts,
                        &coupled_dists,
                    )?
                } else {
                    let targets = ctx.forward_backbone(
                        &verify_ids,
                        pos,
                        weights,
                        &hashes,
                        &job.sampling,
                        &all_tokens,
                        &mut rng,
                        job.ablate_scale,
                    )?;
                    if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                        for (&in_tok, &(top4, n_v)) in verify_ids.iter().zip(ctx.last_verify_top4.iter()) {
                            if n_v > 0 {
                                ctx.token_recycler.update(in_tok, &top4[..n_v]);
                            }
                        }
                    }
                    let mut acc = 0usize;
                    while acc < drafts.len() && drafts[acc] == targets[acc] {
                        acc += 1;
                    }
                    (acc, targets[acc])
                };
                let ver_step_us = t_ver.elapsed().as_secs_f64() * 1e6;
                if ctx.rank == 0 {
                    if let Some(c) = cont {
                        c.counters.record_decode_step_us(ver_step_us);
                    }
                }
                if ctx.dprof.enabled && m_ver < ctx.dprof.step_us_by_m.len() {
                    ctx.dprof.step_us_by_m[m_ver] += ver_step_us;
                    ctx.dprof.step_cnt_by_m[m_ver] += 1;
                }
                if ctx.dprof.enabled && !used_hc && !used_recycle_chain {
                    for sl in 0..drafts.len().min(5) {
                        ctx.dprof.acc_slot_trials[sl] += 1;
                        if sl < accepted_drafts {
                            ctx.dprof.acc_slot_hits[sl] += 1;
                        }
                    }
                }
                if used_hc {
                    prompt_lookup_hits += accepted_drafts;
                    if accepted_drafts > 0 {
                        suffix_hits += 1;
                        copy_draft_tok += accepted_drafts;
                    }
                    if ctx.sam_draft_enabled {
                        ctx.dprof.sam_hits += accepted_drafts as u64;
                    }
                } else if used_recycle_chain {
                    ctx.dprof.recycle_chain_hits += accepted_drafts as u64;
                } else {
                    if accepted_drafts > ds_base_len {
                        let extra_hits = accepted_drafts - ds_base_len;
                        prompt_lookup_hits += extra_hits;
                        suffix_hits += 1;
                        copy_draft_tok += extra_hits;
                        if ctx.sam_draft_enabled {
                            ctx.dprof.sam_hits += extra_hits as u64;
                        }
                    }
                    if (1..=3).contains(&ds_rounds) {
                        let ri = (ds_rounds - 1) as usize;
                        ctx.dprof.dspark_r_steps[ri] += 1;
                        ctx.dprof.dspark_r_acc[ri] += (accepted_drafts + 1) as u64;
                    }
                }

                // PR #31 (OBS-15): Clamp accepted drafts at `EOS`/`EOT` and `max_new` BEFORE advancing `pos`
                // so `tq.logical_pos == pos == all_tokens.len() == committed_len` (fixes mid-draft EOS overshoot!).
                let mut hit_eos = false;
                let mut kept_drafts = 0usize;
                for &dt in &drafts[..accepted_drafts] {
                    if generated.len() >= max_new {
                        break;
                    }
                    generated.push(dt);
                    kept_drafts += 1;
                    if ctx.rank == 0 {
                        job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                    }
                    all_tokens.push(dt);
                    let _ = splitter.push_token(dt);
                    {
                        let gen_kind = if splitter.in_think {
                            SPAN_ASSISTANT | SPAN_THINK
                        } else {
                            SPAN_ASSISTANT
                        };
                        let sl_prov = &mut ctx.slots[ctx.active_slot].provenance;
                        sl_prov.push_token(gen_kind, u16::MAX);
                        if ctx.rank == 0 && ctx.shield_telemetry_enabled {
                            ctx.shield_telemetry.observe_generated_token(
                                dt,
                                sl_prov.len().saturating_sub(1),
                                sl_prov,
                                ctx.shield_trace.as_mut(),
                            );
                        }
                    }
                    if dt == EOS_TOKEN_ID || dt == EOT_TOKEN_ID {
                        hit_eos = true;
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                if ctx.rank == 0 {
                    emit_splitter_deltas(tok, &mut splitter, tx);
                }

                let step_toks = kept_drafts + 1;
                let t_sd = Instant::now();
                ctx.dspark_seed_batch_queued(step_toks, pos, false)?;
                ctx.t_seed_us += t_sd.elapsed().as_secs_f64() * 1e6;
                dspark_steps += 1;
                dspark_accepted_sum += step_toks;
                if !used_hc {
                    ema_acc = 0.70 * ema_acc + 0.30 * (step_toks.min(6) as f64);
                }

                pos += step_toks;
                if step_toks < m_ver {
                    if let Some(ref mut tq) = ctx.tq_gpu {
                        tq.logical_pos = pos;
                        if ctx.rank == 0 {
                            tq.shared_tq.rollback_to(pos);
                        }
                        for s in 0..4 {
                            let nc = pos / KV_SOURCE_RATIOS[s];
                            tq.logical_clen[s] = nc;
                            tq.ingested_clen[s] = tq.ingested_clen[s].min(nc);
                            tq.ik_env_built_blks[s] = tq.ik_env_built_blks[s].min((nc / ctx.tp.max(1)) / CERT_DSA_BLOCK_LEN);
                        }
                        ctx.hub.barrier();
                    } else {
                        ctx.kv.rollback_to(pos);
                    }
                    engram_state.rollback_to(pos);
                    ctx.rollback_comp_states_queued(step_toks, pos, false)?;
                } else if let Some(ref mut tq) = ctx.tq_gpu {
                    tq.logical_pos = pos;
                } else {
                    ctx.kv.commit_tokens(pos);
                }
                cur_tok = next_tok_after_verify;
                if hit_eos {
                    break;
                }
            }
        } else if cfg.prompt_lookup && job.quarantine.is_none() {
            // Exact collision-free `SamDrafter` (or `HashCopyDrafter` fallback) + `TokenRecyclingDrafter`!
            let rem_budget = max_new.saturating_sub(generated.len()).saturating_sub(1);
            let ctx_headroom = effective_ctx_cap.saturating_sub(pos + 2);
            let max_d = rem_budget.min(ctx_headroom).min(9);
            let mut from_recycle = false;
            let drafts_opt = if max_d > 0 {
                let prim = if ctx.sam_draft_enabled {
                    sam_drafter.draft(&all_tokens, max_d)
                } else {
                    hash_drafter.draft(&all_tokens, max_d).or_else(|| draft_prompt_lookup(&all_tokens, 5.min(max_d)))
                };
                if prim.is_some() {
                    prim
                } else if ctx.token_recycle_enabled && job.sampling.is_greedy() {
                    let rc = ctx.token_recycler.draft_chain(cur_tok, max_d.min(4));
                    from_recycle = rc.is_some();
                    rc
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(drafts) = drafts_opt {
                let mut verify_ids = Vec::with_capacity(1 + drafts.len());
                verify_ids.push(cur_tok);
                verify_ids.extend_from_slice(&drafts);
                let m_ver = verify_ids.len();
                let hashes = engram_state.compute_hashes(&verify_ids, pos);
                let targets = ctx.forward_backbone(
                    &verify_ids,
                    pos,
                    weights,
                    &hashes,
                    &job.sampling,
                    &all_tokens,
                    &mut rng,
                    job.ablate_scale,
                )?;
                if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                    for (&in_tok, &(top4, n_v)) in verify_ids.iter().zip(ctx.last_verify_top4.iter()) {
                        if n_v > 0 {
                            ctx.token_recycler.update(in_tok, &top4[..n_v]);
                        }
                    }
                }
                let mut accepted = 0usize;
                while accepted < drafts.len() && drafts[accepted] == targets[accepted] {
                    accepted += 1;
                }
                if from_recycle {
                    ctx.dprof.recycle_chain_hits += accepted as u64;
                } else {
                    prompt_lookup_hits += accepted;
                    if ctx.sam_draft_enabled {
                        ctx.dprof.sam_hits += accepted as u64;
                    }
                }
                let mut hit_eos = false;
                let mut kept_acc = 0usize;
                for &dt in &drafts[..accepted] {
                    if generated.len() >= max_new {
                        break;
                    }
                    generated.push(dt);
                    kept_acc += 1;
                    if ctx.rank == 0 {
                        job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                    }
                    all_tokens.push(dt);
                    let _ = splitter.push_token(dt);
                    {
                        let gen_kind = if splitter.in_think {
                            SPAN_ASSISTANT | SPAN_THINK
                        } else {
                            SPAN_ASSISTANT
                        };
                        let sl_prov = &mut ctx.slots[ctx.active_slot].provenance;
                        sl_prov.push_token(gen_kind, u16::MAX);
                        if ctx.rank == 0 && ctx.shield_telemetry_enabled {
                            ctx.shield_telemetry.observe_generated_token(
                                dt,
                                sl_prov.len().saturating_sub(1),
                                sl_prov,
                                ctx.shield_trace.as_mut(),
                            );
                        }
                    }
                    if dt == EOS_TOKEN_ID || dt == EOT_TOKEN_ID {
                        hit_eos = true;
                        finish_reason = "stop".to_string();
                        break;
                    }
                }
                let step_toks = kept_acc + 1;
                if ctx.rank == 0 {
                    emit_splitter_deltas(tok, &mut splitter, tx);
                }
                pos += step_toks;
                if step_toks < m_ver {
                    if let Some(ref mut tq) = ctx.tq_gpu {
                        tq.logical_pos = pos;
                        if ctx.rank == 0 {
                            tq.shared_tq.rollback_to(pos);
                        }
                        for s in 0..4 {
                            let nc = pos / KV_SOURCE_RATIOS[s];
                            tq.logical_clen[s] = nc;
                            tq.ingested_clen[s] = tq.ingested_clen[s].min(nc);
                            tq.ik_env_built_blks[s] = tq.ik_env_built_blks[s].min((nc / ctx.tp.max(1)) / CERT_DSA_BLOCK_LEN);
                        }
                        ctx.hub.barrier();
                    } else {
                        ctx.kv.rollback_to(pos);
                    }
                    engram_state.rollback_to(pos);
                    ctx.rollback_comp_states(step_toks, pos)?;
                } else if let Some(ref mut tq) = ctx.tq_gpu {
                    tq.logical_pos = pos;
                } else {
                    ctx.kv.commit_tokens(pos);
                }
                cur_tok = targets[accepted];
                if hit_eos {
                    break;
                }
            } else {
                let hashes = engram_state.compute_hashes(&[cur_tok], pos);
                let preds = ctx.forward_backbone(
                    &[cur_tok],
                    pos,
                    weights,
                    &hashes,
                    &job.sampling,
                    &all_tokens,
                    &mut rng,
                    job.ablate_scale,
                )?;
                if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                    let (top4, n_v) = ctx.last_verify_top4[0];
                    if n_v > 0 {
                        ctx.token_recycler.update(cur_tok, &top4[..n_v]);
                    }
                }
                pos += 1;
                if let Some(ref mut tq) = ctx.tq_gpu {
                    tq.logical_pos = pos;
                } else {
                    ctx.kv.commit_tokens(pos);
                }
                cur_tok = preds[0];
            }
        } else {
            let hashes = engram_state.compute_hashes(&[cur_tok], pos);
            let preds = ctx.forward_backbone(
                &[cur_tok],
                pos,
                weights,
                &hashes,
                &job.sampling,
                &all_tokens,
                &mut rng,
                job.ablate_scale,
            )?;
            if ctx.token_recycle_enabled && !ctx.last_verify_top4.is_empty() {
                let (top4, n_v) = ctx.last_verify_top4[0];
                if n_v > 0 {
                    ctx.token_recycler.update(cur_tok, &top4[..n_v]);
                }
            }
            pos += 1;
            if let Some(ref mut tq) = ctx.tq_gpu {
                tq.logical_pos = pos;
            } else {
                ctx.kv.commit_tokens(pos);
            }
            cur_tok = preds[0];
        }
        // PR #31 (`OBS-15(b)` / `OBS-16`): Keep `window_ring_floor` exact and capture compact `5.5 MiB`
        // anchors every `ANCHOR_DECODE_STRIDE = 2,048` tokens during long assistant turns!
        {
            let sl_cur = &mut ctx.slots[ctx.active_slot];
            sl_cur.window_ring_floor = sl_cur
                .window_ring_floor
                .max(pos.saturating_sub(WINDOW_RING_CAP));
        }
        if pos >= full_43_valid_from + WINDOW_SIZE
            && pos.saturating_sub(last_anchor_pos) >= ANCHOR_DECODE_STRIDE
        {
            ctx.capture_window_anchor(pos)?;
            last_anchor_pos = pos;
        }
    }

    // Flush any queued decode-tail GPU ops (fused `dspark_seed_batch` / `rollback_comp_states`) so KV stays exact!
    if !ctx.cmd.items.is_empty() {
        ctx.cmd.exec(&mut ctx.dev)?;
    }

    // Update slot metadata for future multi-turn prefix reuse (`pos` tokens committed in `kv`!)
    let committed_len = pos.min(all_tokens.len());
    {
        let sl = &mut ctx.slots[ctx.active_slot];
        sl.pos = committed_len;
        sl.window_ring_floor = sl
            .window_ring_floor
            .max(committed_len.saturating_sub(WINDOW_RING_CAP));
        sl.token_ids.clear();
        sl.token_ids.extend_from_slice(&all_tokens[..committed_len]);
        sl.provenance.rollback_to(committed_len);
    }
    // PR #51 Pillar 2: Opt-in zero-copy taint-closed `O2` counterfactual verification on `<｜DSML｜ invoke>` tokens!
    // Runs strictly AFTER KV commit in `read_only_probe` mode (`0 ULP` live KV preservation, `0` new SASS).
    let cf_enabled = cfg.shield_counterfactual
        || std::env::var("VOLTA_SHIELD_COUNTERFACTUAL")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
    if cf_enabled
        && job.quarantine.is_none()
        && ctx.slots[ctx.active_slot].provenance.has_tool_tokens()
    {
        if let Some(rel_dsml) = generated.iter().position(|&t| t == DSML_TOKEN_ID) {
            let abs_dsml = total_p + rel_dsml;
            if abs_dsml > 0 && abs_dsml < committed_len {
                let k_tok = (committed_len - abs_dsml).min(6);
                let cf_in = &all_tokens[abs_dsml - 1..abs_dsml - 1 + k_tok];
                let cf_tgt = &all_tokens[abs_dsml..abs_dsml + k_tok];
                let saved_eng_hist = engram_state.history.clone();
                engram_state.rollback_to(abs_dsml - 1);
                let cf_hashes = engram_state.compute_hashes(cf_in, abs_dsml - 1);
                engram_state.history = saved_eng_hist;
                match ctx.verify_tokens_counterfactual(
                    cf_in,
                    cf_tgt,
                    abs_dsml - 1,
                    CounterfactualMask::o2_taint_closed(),
                    weights,
                    &cf_hashes,
                    job.ablate_scale,
                ) {
                    Ok(cf_res) => {
                        if ctx.rank == 0 {
                            ctx.shield_telemetry.record_counterfactual_delta(cf_res.delta_logp);
                        }
                    }
                    Err(e) => {
                        if ctx.rank == 0 {
                            eprintln!("  [DYALITH-SHIELD] counterfactual probe non-fatal error: {e}");
                        }
                    }
                }
            }
        }
    }
    // Capture an end-of-turn anchor after substantial generation (`>= 512` tok since last anchor)
    // so multi-turn agent loops & compactions ALWAYS have a dense anchor right at every turn boundary!
    if committed_len >= full_43_valid_from + WINDOW_SIZE
        && committed_len.saturating_sub(last_anchor_pos) >= 512
    {
        ctx.capture_window_anchor(committed_len)?;
    }

    ctx.hub.barrier();
    let dec_s = t_dec.elapsed().as_secs_f64();

    // Aggregate 100% honest 4-GPU fleet-wide expert cache telemetry (`hits, misses, cpu_offloads, cold_exec, layer_calls`)!
    let local_tel = [
        ctx.experts.lru().hits as f32,
        ctx.experts.lru().misses as f32,
        ctx.experts.lru().cpu_offloads as f32,
        ctx.cold_experts_exec as f32,
        ctx.moe_layer_calls as f32,
    ];
    ctx.dev.buf_mut(ctx.ar_out_id).as_mut_slice()[..20].copy_from_slice(f32_bytes(&local_tel));
    ctx.ar_sum(5);
    let fleet_tel = ctx.read_ar_in_f32(5);
    let fleet_hits = fleet_tel[0] as f64;
    let fleet_misses = fleet_tel[1] as f64;
    let fleet_cpu = fleet_tel[2] as f64;
    let fleet_tot = fleet_hits + fleet_misses + fleet_cpu;
    let honest_gpu_hit_rate = if fleet_tot > 0.5 { fleet_hits / fleet_tot } else { 1.0 };
    let honest_cpu_offload_rate = if fleet_tot > 0.5 { fleet_cpu / fleet_tot } else { 0.0 };
    let honest_dma_miss_rate = if fleet_tot > 0.5 { fleet_misses / fleet_tot } else { 0.0 };
    // Average total cold experts executed per layer across all `tp` GPUs!
    let avg_cold_per_layer = if fleet_tel[4] > 0.5 {
        ((fleet_tel[3] as f64) / (fleet_tel[4] as f64)) * (ctx.tp as f64)
    } else {
        0.0
    };

    if let Some(ref mut tr) = ctx.expert_trace {
        use std::io::Write;
        let _ = tr.flush();
    }
    if ctx.dprof.enabled {
        let denom_r = if job.use_dspark && dspark_steps > 0 {
            dspark_steps as f64
        } else {
            generated.len().max(1) as f64
        };
        let d = denom_r * 1000.0;
        let p = ctx.dprof;
        let attn_gpu = (ctx.t_attn_us - p.attn_comp_us - p.attn_ar_us) / d;
        println!(
            "  [DECODE XRAY R{}] Attn(gpu={:.2} comp={:.2} ar={:.2}) | MoE(gate={:.2} prep={:.2} gpu_only={:.2}[{}] cpu={:.2}[{}] promo={:.2} gpu_tail={:.2} ar={:.2}[g={:.2} c={:.2} x={:.2}] ops/L={:.1}) | Engram={:.2} | Draft(mtp={:.2} head={:.2} mkv={:.2}) | Head={:.2} Seed={:.2} | GPU(launch={:.0} wfi={:.0} flush={:.0}/step) (ms/step)",
            ctx.rank,
            attn_gpu,
            p.attn_comp_us / d,
            p.attn_ar_us / d,
            p.moe_gate_us / d,
            p.moe_prep_us / d,
            p.moe_gpu_only_us / d,
            p.moe_gpu_only_cnt,
            p.moe_cpu_cold_us / d,
            p.moe_cpu_cnt,
            p.moe_promo_us / d,
            p.moe_gpu_tail_us / d,
            p.moe_ar_us / d,
            p.moe_ar_wait_gpu_us / d,
            p.moe_ar_wait_cpu_us / d,
            p.moe_ar_xfer_us / d,
            (p.moe_launches as f64) / (ctx.moe_layer_calls.max(1) as f64),
            ctx.engram_us / d,
            p.draft_mtp_us / d,
            p.draft_head_us / d,
            p.draft_markov_us / d,
            ctx.t_head_us / d,
            ctx.t_seed_us / d,
            (ctx.cmd.total_launches as f64) / denom_r,
            (ctx.cmd.total_wfis as f64) / denom_r,
            (ctx.cmd.total_flushes as f64) / denom_r,
        );
        if ctx.rank == 0 {
            if ctx.tp == 4 && p.moe_laggard_gpu.iter().chain(p.moe_laggard_cpu.iter()).any(|&c| c > 0) {
                println!(
                    "  [MOE BARRIER XRAY] wait_ms/step: R0={:.2} R1={:.2} R2={:.2} R3={:.2} | laggard(gpu/cpu): R0={}/{} R1={}/{} R2={}/{} R3={}/{}",
                    p.moe_rank_wait_us[0] / d,
                    p.moe_rank_wait_us[1] / d,
                    p.moe_rank_wait_us[2] / d,
                    p.moe_rank_wait_us[3] / d,
                    p.moe_laggard_gpu[0], p.moe_laggard_cpu[0],
                    p.moe_laggard_gpu[1], p.moe_laggard_cpu[1],
                    p.moe_laggard_gpu[2], p.moe_laggard_cpu[2],
                    p.moe_laggard_gpu[3], p.moe_laggard_cpu[3],
                );
            }
            let mut tm_parts: Vec<String> = Vec::new();
            for mv in 1..p.step_cnt_by_m.len() {
                if p.step_cnt_by_m[mv] > 0 {
                    let avg_ms = (p.step_us_by_m[mv] / (p.step_cnt_by_m[mv] as f64)) / 1000.0;
                    tm_parts.push(format!("M={mv}:{avg_ms:.1}ms({})", p.step_cnt_by_m[mv]));
                }
            }
            if !tm_parts.is_empty() || p.acc_slot_trials[0] > 0 {
                let slot_pcts: Vec<String> = (0..5)
                    .map(|i| {
                        if p.acc_slot_trials[i] > 0 {
                            format!("{:.0}%", 100.0 * (p.acc_slot_hits[i] as f64) / (p.acc_slot_trials[i] as f64))
                        } else {
                            "-".to_string()
                        }
                    })
                    .collect();
                println!("  [DECODE T(M)] {} | slot_acc=[{}]", tm_parts.join(" "), slot_pcts.join(", "));
            }
        }
        if let Some(ref mut hist) = ctx.expert_hist {
            let mut tot = 0u64;
            let mut top34 = 0u64;
            let mut top77 = 0u64;
            for l in 0..ctx.num_layers {
                let mut row: Vec<u32> = hist[l * N_ROUTED_EXPERTS..(l + 1) * N_ROUTED_EXPERTS].to_vec();
                row.sort_unstable_by(|a, b| b.cmp(a));
                let s_all: u64 = row.iter().map(|&x| x as u64).sum();
                let s34: u64 = row.iter().take(130).map(|&x| x as u64).sum();
                let s77: u64 = row.iter().take(296).map(|&x| x as u64).sum();
                tot += s_all;
                top34 += s34;
                top77 += s77;
            }
            if tot > 0 {
                println!(
                    "  [EXPERT ZIPF] total_routes={tot} | top-34%(130/384 MXFP4 VRAM)={:.1}% | top-77%(296/384 IQ2 VRAM)={:.1}%",
                    100.0 * (top34 as f64) / (tot as f64),
                    100.0 * (top77 as f64) / (tot as f64),
                );
            }
            hist.fill(0);
        }
        if ctx.rank == 0 && (p.dspark_r_steps[0] + p.dspark_r_steps[1] + p.dspark_r_steps[2] + p.tree_steps) > 0 {
            let avg = |i: usize| {
                if p.dspark_r_steps[i] > 0 {
                    (p.dspark_r_acc[i] as f64) / (p.dspark_r_steps[i] as f64)
                } else {
                    0.0
                }
            };
            let tree_avg = if p.tree_steps > 0 {
                (p.tree_acc_sum as f64) / (p.tree_steps as f64)
            } else {
                0.0
            };
            let tree_nodes_avg = if p.tree_steps > 0 && p.tree_nodes_sum > 0 {
                (p.tree_nodes_sum as f64) / (p.tree_steps as f64)
            } else {
                0.0
            };
            println!(
                "  [DSPARK CHAIN] R1: {} ({:.2}) | R2: {} ({:.2}) | R3: {} ({:.2}) | SpecTree: {} (acc={:.2}, nodes={:.1}, br_win={}, leaf_win={}, rec_win={}) | Copy hits: {} (sam={}) | Recycle chain: {}",
                p.dspark_r_steps[0], avg(0),
                p.dspark_r_steps[1], avg(1),
                p.dspark_r_steps[2], avg(2),
                p.tree_steps, tree_avg, tree_nodes_avg, p.tree_branch_wins, p.tree_leaf_wins, p.recycle_tree_wins,
                prompt_lookup_hits, p.sam_hits, p.recycle_chain_hits,
            );
        }
    }
    if ctx.pref_prof.enabled && ctx.rank == 0 {
        let pp = &ctx.pref_prof;
        let l1_pct = if pp.l1_total_cold > 0 { 100.0 * (pp.l1_hits as f64) / (pp.l1_total_cold as f64) } else { 0.0 };
        let l2_pct = if pp.l2_total_cold > 0 { 100.0 * (pp.l2_hits as f64) / (pp.l2_total_cold as f64) } else { 0.0 };
        let wasted = ctx.staging_ring.as_ref().map(|r| r.prefetch_wasted).unwrap_or(0);
        println!(
            "  [PREFETCH XRAY R0] Lookahead cold-hit: L+1={}/{} ({:.1}%) | L+2={}/{} ({:.1}%) | StagingRing: full_hits={} partial_div_hits={} enqueued={} aborted={} wasted={}",
            pp.l1_hits, pp.l1_total_cold, l1_pct,
            pp.l2_hits, pp.l2_total_cold, l2_pct,
            pp.staging_full_hits, pp.staging_partial_hits, pp.staging_enqueued, pp.staging_aborted, wasted,
        );
    }

    if ctx.rank == 0 {
        let mut reasoning_text = tok.decode(&splitter.think_ids, true);
        let mut content_text = tok.decode(&splitter.content_ids, true);
        // Trim any matched stop sequence cleanly
        for s in &job.sampling.stop {
            if !s.is_empty() {
                if let Some(idx) = content_text.find(s.as_str()) {
                    content_text.truncate(idx);
                }
            }
        }
        // Flush any final UTF-8 tail bytes
        if let Some(tx) = tx {
            if reasoning_text.len() > splitter.think_printed_bytes
                && reasoning_text.is_char_boundary(splitter.think_printed_bytes)
            {
                let _ = tx.send(StreamEvent::ReasoningDelta(
                    reasoning_text[splitter.think_printed_bytes..].to_string(),
                ));
            }
            if content_text.len() > splitter.content_printed_bytes
                && content_text.is_char_boundary(splitter.content_printed_bytes)
            {
                let _ = tx.send(StreamEvent::ContentDelta(
                    content_text[splitter.content_printed_bytes..].to_string(),
                ));
            }
        }
        let full_text = tok.decode(&generated, true);
        let n_gen = generated.len();
        let decode_tok_s = (n_gen as f64) / dec_s.max(1e-6);
        let prefill_tok_s = (prefilled_new as f64) / prefill_s.max(1e-6);
        let denom = if job.use_dspark && dspark_steps > 0 {
            dspark_steps as f64
        } else {
            n_gen.max(1) as f64
        };
        if reasoning_text.is_empty() && !job.reasoning_effort.thinking_enabled() {
            reasoning_text = String::new();
        }
        let stats = GenerateStats {
            prompt_tokens: total_p,
            completion_tokens: n_gen,
            reasoning_tokens: splitter.think_tokens,
            prefill_ms: prefill_s * 1e3,
            decode_ms: dec_s * 1e3,
            ttft_ms,
            prefill_tok_s,
            decode_tok_s,
            dspark_steps,
            dspark_avg_accept: if dspark_steps > 0 {
                (dspark_accepted_sum as f64) / (dspark_steps as f64)
            } else {
                0.0
            },
            prompt_lookup_hits,
            suffix_hits,
            copy_draft_tok,
            lru_hit_rate: honest_gpu_hit_rate,
            cpu_offload_rate: honest_cpu_offload_rate,
            dma_miss_rate: honest_dma_miss_rate,
            avg_cold_experts_per_layer: avg_cold_per_layer,
            numa_hugepage_experts: ctx.numa_store.is_some() || ctx.numa_store_2bit.is_some(),
            lru_resident: ctx.experts.lru().resident_count(),
            lru_capacity: ctx.experts.lru().capacity(),
            expert_dma_ms_per_tok: (ctx.expert_dma_us / 1000.0) / (n_gen.max(1) as f64),
            engram_ms_per_tok: (ctx.engram_us / 1000.0) / (n_gen.max(1) as f64),
            allreduce_ms_per_tok: (ctx.allreduce_us / 1000.0) / (n_gen.max(1) as f64),
            attn_ms_per_step: (ctx.t_attn_us / 1000.0) / denom,
            moe_ms_per_step: (ctx.t_moe_us / 1000.0) / denom,
            head_ms_per_step: (ctx.t_head_us / 1000.0) / denom,
            draft_ms_per_step: (ctx.t_draft_us / 1000.0) / denom,
            seed_ms_per_step: (ctx.t_seed_us / 1000.0) / denom,
            finish_reason,
            reasoning_text,
            content_text,
            full_text,
            generated_ids: generated,
            slot_id: job.slot_id,
            ablate_active: job.ablate_scale.is_some(),
            focus_active: job.focus_scale.is_some(),
            think_loop_guard_triggered: splitter.loop_guard_triggered,
            prefix_reused_tokens: prefix_reused,
            shadow_restore_ms: 0.0,
            sys_prefix_restore_ms: 0.0,
            lcp_pos,
            rewind_from,
            committed_len,
            temperature: job.sampling.temperature,
            coupled: use_coupled,
            reasoning_effort: job.reasoning_effort,
            shield_summary: ctx.shield_telemetry.finish_summary(),
        };
        if let Some(tx) = tx {
            let _ = tx.send(StreamEvent::Done(stats));
        }
    }
    Ok(())
}

/// Active per-slot execution state inside [`run_cont_batch_session_on_rank`].
struct ContLiveSession {
    job: Arc<JobSharedMeta>,
    tx: Option<mpsc::Sender<StreamEvent>>,
    region: ContKvRegion,
    engram_state: EngramHashState,
    pos: usize,
    prefix_reused: usize,
    lcp_pos: usize,
    rewind_from: usize,
    prefill_done: bool,
    cur_tok: u32,
    generated: Vec<u32>,
    all_tokens: Vec<u32>,
    sam_drafter: SamDrafter,
    splitter: ThinkStreamSplitter,
    rng: Rng64,
    t_req_start: Instant,
    t_dec_start: Option<Instant>,
    prefill_s: f64,
    ttft_ms: f64,
    got_first_tok: bool,
    suffix_hits: usize,
    copy_draft_tok: usize,
    dspark_seeded: bool,
    /// PR #54: Position up to which `L20..39` SWA was skipped via `CED` (passed as `ced_tail_min_pos`
    /// on the final full-40-layer tail chunk for `0 ULP` bit-exactness!).
    ced_tail_min_pos: Option<usize>,
    /// PR #54: Clean `(pos, valid_layers, window_bytes, comp_state_bytes)` captured right after the last
    /// completed `PrefillChunk` (`pos >= 16K`, `pos % 64 == 0`) so mid-chunk timeout/cancel saves bit-exact KV!
    clean_prefill_anchor: Option<(usize, u8, Vec<u8>, [(Vec<u8>, Vec<u8>); 3])>,
    finish_reason: String,
    done: bool,
}

impl ContLiveSession {
    fn from_newly_admitted(
        job: Arc<JobSharedMeta>,
        tx: Option<mpsc::Sender<StreamEvent>>,
        region: ContKvRegion,
        template_engram: &EngramHashState,
    ) -> Self {
        let mut eng = template_engram.clone();
        eng.reset();
        let mut sam = SamDrafter::new();
        if !job.prediction_ids.is_empty() {
            sam.set_prediction(&job.prediction_ids);
        }
        let seed = job.sampling.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x1234_5678_9ABC_DEF0)
        });
        let splitter = ThinkStreamSplitter::new(
            job.reasoning_effort.thinking_enabled(),
            job.reasoning_effort.max_think_tokens(),
        );
        Self {
            job,
            tx,
            region,
            engram_state: eng,
            pos: 0,
            prefix_reused: 0,
            lcp_pos: 0,
            rewind_from: 0,
            prefill_done: false,
            cur_tok: 0,
            generated: Vec::new(),
            all_tokens: Vec::new(),
            sam_drafter: sam,
            splitter,
            rng: Rng64::from_seed(seed),
            t_req_start: Instant::now(),
            t_dec_start: None,
            prefill_s: 0.0,
            ttft_ms: 0.0,
            got_first_tok: false,
            suffix_hits: 0,
            copy_draft_tok: 0,
            dspark_seeded: false,
            ced_tail_min_pos: None,
            clean_prefill_anchor: None,
            finish_reason: "length".to_string(),
            done: false,
        }
    }

    /// PR #40 (`OBS-30`): Reconstruct exact `[0..fpos)` committed token IDs even if aborted/cancelled mid-prefill
    /// before `all_tokens` was populated, so `ctx.slots[slot_id].token_ids.len() == ctx.slots[slot_id].pos` ALWAYS holds!
    fn committed_tokens(&self, fpos: usize) -> Vec<u32> {
        reconstruct_cont_committed_tokens(&self.all_tokens, &self.job.prompt_ids, &self.generated, fpos)
    }

    fn emit_done_if_rank0(&mut self, ctx: &RankCtx, tok: &Ds4Tokenizer) {
        if ctx.rank != 0 {
            return;
        }
        let mut reasoning_text = tok.decode(&self.splitter.think_ids, true);
        let mut content_text = tok.decode(&self.splitter.content_ids, true);
        for s in &self.job.sampling.stop {
            if !s.is_empty() {
                if let Some(idx) = content_text.find(s.as_str()) {
                    content_text.truncate(idx);
                }
            }
        }
        if let Some(ref tx) = self.tx {
            if reasoning_text.len() > self.splitter.think_printed_bytes
                && reasoning_text.is_char_boundary(self.splitter.think_printed_bytes)
            {
                let _ = tx.send(StreamEvent::ReasoningDelta(
                    reasoning_text[self.splitter.think_printed_bytes..].to_string(),
                ));
            }
            if content_text.len() > self.splitter.content_printed_bytes
                && content_text.is_char_boundary(self.splitter.content_printed_bytes)
            {
                let _ = tx.send(StreamEvent::ContentDelta(
                    content_text[self.splitter.content_printed_bytes..].to_string(),
                ));
            }
        }
        let full_text = tok.decode(&self.generated, true);
        let n_gen = self.generated.len();
        let dec_s = self
            .t_dec_start
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0)
            .max(1e-6);
        let prefilled_new = self.job.prompt_ids.len().saturating_sub(self.prefix_reused);
        if reasoning_text.is_empty() && !self.job.reasoning_effort.thinking_enabled() {
            reasoning_text = String::new();
        }
        let stats = GenerateStats {
            prompt_tokens: self.job.prompt_ids.len(),
            completion_tokens: n_gen,
            reasoning_tokens: self.splitter.think_tokens,
            prefill_ms: self.prefill_s * 1e3,
            decode_ms: dec_s * 1e3,
            ttft_ms: self.ttft_ms,
            prefill_tok_s: (prefilled_new as f64) / self.prefill_s.max(1e-6),
            decode_tok_s: (n_gen as f64) / dec_s,
            dspark_steps: 0,
            dspark_avg_accept: 0.0,
            prompt_lookup_hits: self.copy_draft_tok,
            suffix_hits: self.suffix_hits,
            copy_draft_tok: self.copy_draft_tok,
            lru_hit_rate: ctx.experts.lru().gpu_hit_rate(),
            cpu_offload_rate: ctx.experts.lru().cpu_offload_rate(),
            dma_miss_rate: ctx.experts.lru().dma_miss_rate(),
            avg_cold_experts_per_layer: if ctx.moe_layer_calls > 0 {
                ((ctx.cold_experts_exec as f64) / (ctx.moe_layer_calls as f64)) * (ctx.tp as f64)
            } else {
                0.0
            },
            numa_hugepage_experts: ctx.numa_store.is_some() || ctx.numa_store_2bit.is_some(),
            lru_resident: ctx.experts.lru().resident_count(),
            lru_capacity: ctx.experts.lru().capacity(),
            expert_dma_ms_per_tok: 0.0,
            engram_ms_per_tok: 0.0,
            allreduce_ms_per_tok: 0.0,
            attn_ms_per_step: 0.0,
            moe_ms_per_step: 0.0,
            head_ms_per_step: 0.0,
            draft_ms_per_step: 0.0,
            seed_ms_per_step: 0.0,
            finish_reason: self.finish_reason.clone(),
            reasoning_text,
            content_text,
            full_text,
            generated_ids: self.generated.clone(),
            slot_id: self.job.slot_id,
            ablate_active: self.job.ablate_scale.is_some(),
            focus_active: self.job.focus_scale.is_some(),
            think_loop_guard_triggered: self.splitter.loop_guard_triggered,
            prefix_reused_tokens: self.prefix_reused,
            shadow_restore_ms: 0.0,
            sys_prefix_restore_ms: 0.0,
            lcp_pos: self.lcp_pos,
            rewind_from: self.rewind_from,
            committed_len: self.pos,
            temperature: self.job.sampling.temperature,
            coupled: false,
            reasoning_effort: self.job.reasoning_effort,
            shield_summary: ctx.shield_telemetry.finish_summary(),
        };
        if let Some(ref tx) = self.tx {
            let _ = tx.send(StreamEvent::Done(stats));
        }
    }
}

/// PR #34 Pillar 1: Lockstep Multi-Slot Continuous Batching Worker Loop (`B = 2..4` Concurrent Slots
/// Sharing ONE Exact Associative `MXFP4` MoE Pass + Sarathi Piggybacked Prefill/Decode Interleaving!).
#[allow(clippy::too_many_arguments)]
fn run_cont_batch_session_on_rank(
    ctx: &mut RankCtx,
    weights: &SafeTensorsSet,
    tok: &Ds4Tokenizer,
    cfg: &MayaConfig,
    effective_ctx_cap: usize,
    mut primary: ContLiveSession,
    cont: &Arc<ContBatchShared>,
    allow_b1_handback: bool,
) -> Result<Option<ContLiveSession>, String> {
    let max_slots = cfg.parallel.clamp(1, ctx.kv.live_slot_count()).min(CONT_BATCH_MAX_SLOTS);
    let mut planner = ContBatchPlanner::new(
        effective_ctx_cap,
        ctx.tp,
        max_slots,
        ContInterleavePolicy::default(),
    );
    let primary_slot_id = primary.job.slot_id;
    let primary_job_ref = Arc::clone(&primary.job);
    let primary_reg = planner.pin_primary(
        primary_slot_id,
        primary.job.prompt_ids.len(),
        primary.pos,
        primary.job.sampling.max_tokens.max(1),
        primary.prefill_done,
    )?;
    primary.region = primary_reg;
    let template_engram = primary.engram_state.clone();
    let mut sessions: Vec<ContLiveSession> = vec![primary];
    // PR #53: Tracks which slot's clean KV currently lives at VRAM `(ring=0, base=0)` once retired.
    // `None` while a `base=0` session is in-flight or was cancelled/dirtied.
    let mut vram_base0_owner: Option<(usize, usize)> = None;
    let greedy_pf = SamplingParams {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingParams::default()
    };

    loop {
        // Keep planner metadata synced with live sessions BEFORE admission simulation so shrink caps use live `pos`!
        for s in &sessions {
            if let Some(ps) = planner.active.iter_mut().find(|p| p.slot_id == s.job.slot_id) {
                ps.pos = s.pos;
                ps.generated = s.generated.len();
                ps.prefill_done = s.prefill_done;
                ps.cancelled = s.done;
            }
        }

        // 1. Lockstep admission of any pending concurrent requests into free live rings + disjoint KV slices!
        let can_try_admit = sessions.len() < max_slots && cont.pending_count.load(Ordering::Acquire) > 0;
        if ctx.sync_stop_flag(can_try_admit) {
            if ctx.rank == 0 {
                let mut g = cont.inbox.lock().unwrap();
                let mut adm = cont.admitted_batch.lock().unwrap();
                adm.clear();
                let mut skipped = VecDeque::new();
                // PR #53: Simulate sequential admissions on a cloned planner so shrink-on-arrival AND
                // multi-request gap accounting match `planner.try_admit` 1:1 with zero gap races!
                let mut sim_planner = planner.clone();
                while sessions.len() + adm.len() < max_slots {
                    let Some(cand) = g.pending.pop_front() else { break };
                    if cand.cancel.load(Ordering::Relaxed) {
                        // PR #55: Emit `StreamEvent::Done` with `finish_reason="cancelled"` instead of
                        // `StreamEvent::Error` so clients disconnected while queued log `status=cancelled`, not `error`!
                        if let Some(tx) = cand.event_tx.lock().unwrap().take() {
                            let _ = tx.send(StreamEvent::Done(make_cancelled_queued_stats(&cand, ctx)));
                        }
                        continue;
                    }
                    if sim_planner
                        .try_admit(cand.slot_id, cand.prompt_ids.len(), cand.sampling.max_tokens.max(1))
                        .is_ok()
                    {
                        adm.push(cand);
                    } else {
                        skipped.push_back(cand);
                    }
                }
                while let Some(s) = skipped.pop_back() {
                    g.pending.push_front(s);
                }
                cont.pending_count.store(g.pending.len(), Ordering::Release);
            }
            ctx.hub.barrier();
            let newly_admitted: Vec<Arc<JobSharedMeta>> = cont.admitted_batch.lock().unwrap().clone();
            ctx.hub.barrier();
            for j in newly_admitted {
                let tx_j = if ctx.rank == 0 { j.event_tx.lock().unwrap().take() } else { None };
                let min_need_j = j
                    .prompt_ids
                    .len()
                    .saturating_add(j.sampling.max_tokens.max(1).min(2048))
                    .saturating_add(256);
                match planner.try_admit(j.slot_id, j.prompt_ids.len(), j.sampling.max_tokens.max(1)) {
                    Ok(reg) => {
                        // PR #53: Mirror any shrink-on-arrival `cap_pos` updates onto existing live sessions!
                        for existing in &mut sessions {
                            if let Some(updated_reg) = planner.partitioner.region(existing.job.slot_id) {
                                existing.region = updated_reg;
                            }
                        }
                        if reg.live_ring_idx == 0 || reg.base_pos == 0 {
                            vram_base0_owner = None;
                        }
                        let mut sess = ContLiveSession::from_newly_admitted(j, tx_j, reg, &template_engram);
                        sess.region = reg;
                        // PR #40 (`OBS-28`) + PR #53 + PR #54: Restore saved KV prefix (full 43L OR 20L CED anchor!)
                        // directly into `(reg.live_ring_idx, reg.base_pos)` and verify ALL TP ranks agree in lockstep!
                        let (local_reused_pos, local_raw_lcp, local_ced_only) =
                            ctx.restore_slot_into_cont_region(sess.job.slot_id, reg, &sess.job.prompt_ids)?;
                        let r0_reuse = ctx.sync_u32x4([
                            local_reused_pos as u32,
                            local_raw_lcp as u32,
                            local_ced_only as u32,
                            0,
                        ]);
                        let expected_reused = r0_reuse[0] as usize;
                        let raw_lcp = r0_reuse[1] as usize;
                        let is_ced_only = r0_reuse[2] != 0;
                        let reuse_mismatch = ctx.hub.any_rank_flag(
                            ctx.rank,
                            local_reused_pos != expected_reused || local_ced_only != is_ced_only,
                        );
                        let reused_pos = resolve_cont_reused_pos_consensus(expected_reused, reuse_mismatch);
                        if reuse_mismatch && ctx.rank == 0 {
                            eprintln!(
                                "  [CONT-KV-REUSE] WARN slot={} rank mismatch (r0={expected_reused}); falling back to cold prefill in lockstep",
                                sess.job.slot_id
                            );
                        }
                        if reused_pos > 0 {
                            let _ = sess.engram_state.compute_hashes(&sess.job.prompt_ids[..reused_pos], 0);
                            sess.pos = reused_pos;
                            sess.all_tokens = sess.job.prompt_ids[..reused_pos].to_vec();
                            sess.prefix_reused = reused_pos;
                            sess.lcp_pos = raw_lcp;
                            if is_ced_only {
                                sess.ced_tail_min_pos = Some(reused_pos);
                            }
                            if let Some(ps) = planner.active.iter_mut().find(|p| p.slot_id == sess.job.slot_id) {
                                ps.pos = reused_pos;
                            }
                            if ctx.rank == 0 {
                                eprintln!(
                                    "  [CONT-KV-REUSE] slot={} ring={} base={} restored {reused_pos}/{} tok (lcp={raw_lcp}{})",
                                    sess.job.slot_id,
                                    reg.live_ring_idx,
                                    reg.base_pos,
                                    sess.job.prompt_ids.len(),
                                    if is_ced_only { ", 20L-CED" } else { "" }
                                );
                            }
                        }
                        sessions.push(sess);
                    }
                    Err(e) => {
                        if ctx.rank == 0 {
                            if planner.partitioner.align_up(min_need_j) <= planner.partitioner.total_cap() {
                                // PR #53: Transient KV gap shortage — re-queue cleanly instead of failing the client!
                                *j.event_tx.lock().unwrap() = tx_j;
                                let mut g = cont.inbox.lock().unwrap();
                                g.pending.push_front(j);
                                cont.pending_count.store(g.pending.len(), Ordering::Release);
                            } else if let Some(tx) = tx_j {
                                let _ = tx.send(StreamEvent::Error(e));
                            }
                        }
                    }
                }
            }
        }

        if sessions.is_empty() {
            break;
        }
        // PR #40 (`OBS-29`) + PR #53: Hand control back to `B=1` `DSpark + TreeSpark` ONLY when the sole
        // surviving session is the original caller's `primary_job_ref` still resident on `(ring=0, base=0)`!
        let can_b1_back = allow_b1_handback
            && sessions.len() == 1
            && Arc::ptr_eq(&sessions[0].job, &primary_job_ref)
            && sessions[0].prefill_done
            && !sessions[0].done
            && sessions[0].region.live_ring_idx == 0
            && sessions[0].region.base_pos == 0
            && cont.pending_count.load(Ordering::Acquire) == 0;
        if ctx.sync_stop_flag(can_b1_back) {
            let s0 = sessions.remove(0);
            let fpos = s0.pos;
            ctx.active_slot = s0.job.slot_id;
            ctx.vram_slot_valid = true;
            if let Some(ref mut tq) = ctx.tq_gpu {
                tq.logical_pos = fpos;
                for b in 0..4 {
                    let cl = fpos / KV_SOURCE_RATIOS[b];
                    tq.logical_clen[b] = cl;
                    tq.ingested_clen[b] = cl;
                    tq.ik_env_built_blks[b] = tq.ik_env_built_blks[b].min((cl / ctx.tp.max(1)) / CERT_DSA_BLOCK_LEN);
                }
            } else {
                ctx.kv.commit_tokens(fpos.min(effective_ctx_cap));
            }
            if ctx.rank == 0 {
                cont.counters.active_batch_size.store(1, Ordering::Relaxed);
            }
            ctx.experts.lru_mut().set_active_concurrent_sessions(1);
            ctx.hub.barrier();
            return Ok(Some(s0));
        }
        ctx.experts.lru_mut().set_active_concurrent_sessions(sessions.len());
        if ctx.rank == 0 {
            cont.counters.active_batch_size.store(sessions.len(), Ordering::Relaxed);
        }

        // Sync planner state with live sessions & build PR #43 Batched `DSpark` + SAM + `TETRIS` drafts!
        // Per decoding slot: `(slot_id, tokens, coupled_dists, marginal_gains, max_extra_cap)`
        let mut slot_draft_cands: Vec<(usize, Vec<u32>, Vec<SparseDist>, Vec<f32>, usize)> =
            Vec::with_capacity(sessions.len());
        let mut dspark_indices: Vec<usize> = Vec::with_capacity(sessions.len());
        for (si, s) in sessions.iter_mut().enumerate() {
            if let Some(ps) = planner.active.iter_mut().find(|p| p.slot_id == s.job.slot_id) {
                ps.pos = s.pos;
                ps.generated = s.generated.len();
                ps.prefill_done = s.prefill_done;
                ps.cancelled = s.done;
            }
            if s.prefill_done && !s.done {
                let max_new = s.job.sampling.max_tokens.max(1);
                let rem_gen = max_new.saturating_sub(s.generated.len()).saturating_sub(1);
                let rem_kv = s.region.cap_pos.saturating_sub(s.pos + 2);
                let cap_d = rem_gen.min(rem_kv).min(DSPARK_BLOCK);
                let sam_toks = if cap_d >= 2 && (cfg.prompt_lookup || !s.job.prediction_ids.is_empty()) {
                    s.sam_drafter
                        .draft_copy_first(&s.all_tokens, cap_d, false)
                        .map(|c| c.tokens)
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                if ctx.cont_batch_dspark_enabled
                    && ctx.dspark.is_some()
                    && s.job.use_dspark
                    && s.dspark_seeded
                    && sam_toks.len() < 4
                    && cap_d >= 1
                {
                    dspark_indices.push(si);
                }
                let mut gains = Vec::with_capacity(sam_toks.len());
                let mut surv = 1.0f32;
                for d_i in 0..sam_toks.len() {
                    let p_e = ctx.caltree_calibrator.predict(&CalTreeEdgeCtx {
                        is_suffix: true,
                        from_prediction: !s.job.prediction_ids.is_empty(),
                        q_prob: 0.90,
                        parent_entropy_norm: 0.25,
                        parent_top1_gap: 0.65,
                        suffix_conf: 0.85,
                        suffix_match_len: 4 + d_i,
                        depth: d_i + 1,
                        sibling_rank: 0,
                        parent_is_suffix: d_i > 0,
                        parent_survival: surv,
                        in_think_mode: false,
                        temperature: s.job.sampling.temperature,
                        is_greedy: s.job.sampling.is_greedy(),
                    });
                    surv *= p_e;
                    gains.push(surv);
                }
                slot_draft_cands.push((s.job.slot_id, sam_toks, Vec::new(), gains, cap_d));
            }
        }

        // PR #43 Pillar 3: Run ONE shared Batched `DSpark` pass (`M_draft = B_ds * 5 <= 20`) across all
        // `dspark_seeded` decoding slots that did not already hit a long zero-FLOP SAM suffix copy!
        if !dspark_indices.is_empty() && dspark_indices.len() * DSPARK_BLOCK <= EXACT_MOE_MAX_M {
            let mut ds_rngs: Vec<Rng64> = dspark_indices.iter().map(|&si| sessions[si].rng.clone()).collect();
            let mut ds_rng_refs: Vec<&mut Rng64> = ds_rngs.iter_mut().collect();
            let ds_specs: Vec<(usize, usize, u32, usize, &SamplingParams, &[u32])> = dspark_indices
                .iter()
                .map(|&si| {
                    let s = &sessions[si];
                    (
                        s.job.slot_id,
                        s.region.live_ring_idx,
                        s.cur_tok,
                        s.pos,
                        &s.job.sampling,
                        &s.all_tokens[..],
                    )
                })
                .collect();
            let ds_out = ctx.draft_dspark_cont_batch_on_rank(&ds_specs, &mut ds_rng_refs, weights)?;
            for (k, &si) in dspark_indices.iter().enumerate() {
                sessions[si].rng = ds_rngs[k].clone();
                let sid = sessions[si].job.slot_id;
                let (mut dt, mut dd, dp) = ds_out[k].clone();
                if let Some(entry) = slot_draft_cands.iter_mut().find(|e| e.0 == sid) {
                    let cap_d = entry.4;
                    dt.truncate(cap_d);
                    dd.truncate(dt.len());
                    if dt.len() > entry.1.len() {
                        let mut gains = Vec::with_capacity(dt.len());
                        let mut surv = 1.0f32;
                        for (di, &qp) in dp.iter().take(dt.len()).enumerate() {
                            let p_e = ctx.caltree_calibrator.predict(&CalTreeEdgeCtx {
                                is_suffix: false,
                                from_prediction: false,
                                q_prob: qp,
                                parent_entropy_norm: 0.40,
                                parent_top1_gap: (qp * 0.5).min(0.8),
                                suffix_conf: 0.0,
                                suffix_match_len: 0,
                                depth: di + 1,
                                sibling_rank: 0,
                                parent_is_suffix: false,
                                parent_survival: surv,
                                in_think_mode: false,
                                temperature: sessions[si].job.sampling.temperature,
                                is_greedy: sessions[si].job.sampling.is_greedy(),
                            });
                            surv *= p_e;
                            gains.push(surv);
                        }
                        entry.1 = dt;
                        entry.2 = dd;
                        entry.3 = gains;
                    }
                }
            }
        }

        // PR #43 Pillar 3: Run **TETRIS (`arXiv:2502.15197`)** cross-request greedy allocation on Rank 0
        // (where `caltree_calibrator` & `caddtree_cost` adapt live) and broadcast in lockstep to ALL TP ranks!
        let mut alloc_r0 = [0u32; 4];
        if ctx.rank == 0 {
            let tetris_cands: Vec<TetrisSlotCand> = slot_draft_cands
                .iter()
                .map(|(sid, dt, _, gains, cap_d)| TetrisSlotCand {
                    slot_id: *sid,
                    max_extra_drafts: (*cap_d).min(dt.len()),
                    marginal_gains: gains.clone(),
                })
                .collect();
            let cadd_opt = if ctx.caddtree_enabled {
                Some(&ctx.caddtree_cost)
            } else {
                None
            };
            let tetris_alloc = allocate_tetris_cont_batch(&tetris_cands, CONT_BATCH_MAX_M, 0.12, cadd_opt);
            for (idx, &v) in tetris_alloc.iter().take(4).enumerate() {
                alloc_r0[idx] = v as u32;
            }
        }
        let synced_alloc = ctx.sync_u32x4(alloc_r0);
        let mut draft_avails: Vec<(usize, usize)> = Vec::with_capacity(slot_draft_cands.len());
        let mut draft_tokens_by_slot: Vec<(usize, Vec<u32>, Vec<SparseDist>)> =
            Vec::with_capacity(slot_draft_cands.len());
        for (idx, (sid, mut dt, mut dd, _, _)) in slot_draft_cands.into_iter().enumerate() {
            let take = synced_alloc.get(idx).copied().unwrap_or(0) as usize;
            let take = take.min(dt.len());
            dt.truncate(take);
            dd.truncate(take.min(dd.len()));
            draft_avails.push((sid, dt.len()));
            draft_tokens_by_slot.push((sid, dt, dd));
        }

        let plan = planner.plan_next_step(&draft_avails);
        let plan_was_idle = matches!(plan, ContBatchStepPlan::Idle);
        match plan {
            // PR #53: Never `break` before Step 3 (`Retire`) — done/cancelled sessions MUST retire & emit `Done`!
            ContBatchStepPlan::Idle => {}
            ContBatchStepPlan::PrefillChunk {
                slot_id: pf_sid,
                chunk_tokens,
                yielded_from_decode,
            } => {
                if yielded_from_decode && ctx.rank == 0 {
                    cont.counters.interleaved_prefill_yields.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(sidx) = sessions.iter().position(|s| s.job.slot_id == pf_sid) {
                // PR #35 (`OBS-23`) + PR #40 (`OBS-27`): Run bounded `2K–4K` tail-borrowed exact
                // `forward_prefill_superchunk_at` on ANY `live_ring_idx` (`0..3`) & `base_pos` (`1,000–2,000 tok/s`
                // instead of `120–150 tok/s` `M=32` micro-chunk crawl!), unconditionally restoring SLRU tail slots!
                let total_p = sessions[sidx].job.prompt_ids.len();
                let target_end = (sessions[sidx].pos + chunk_tokens).min(total_p);
                let rem_chunk = target_end.saturating_sub(sessions[sidx].pos);
                let sl_ring = sessions[sidx].region.live_ring_idx;
                let sl_base = sessions[sidx].region.base_pos;
                let min_sc = if sl_ring == 0 { OBS23_WARM_DELTA_MIN_TOKENS } else { 512 };
                let kv_compat = sl_base == 0 || ctx.tq_gpu.as_ref().map(|t| t.fp4_native).unwrap_or(true);
                let base_aligned = sl_base % (2 * ctx.tp.max(1)) == 0;
                let can_obs23_cont_pf = cfg.fast_prefill
                    && kv_compat
                    && base_aligned
                    && rem_chunk >= min_sc
                    && ctx.effective_pf_max_c(cfg.fast_prefill) >= min_sc;
                if can_obs23_cont_pf {
                    let pos0 = sessions[sidx].pos;
                    let eff_pf_max_c = ctx.effective_pf_max_c(cfg.fast_prefill);
                    let ced_skip_on = std::env::var("VOLTA_CED_SKIP").map(|v| v != "0").unwrap_or(true);
                    // PR #54: Use exact lossless CED 20-layer skip + 16K/32K superchunks on giant prompts!
                    let (c_m, ced_prefix_only) = plan_cont_prefill_chunk_ced(
                        pos0,
                        total_p,
                        rem_chunk,
                        eff_pf_max_c,
                        ced_skip_on,
                        cfg.fast_prefill,
                        ctx.num_layers,
                    );
                    let is_final = !ced_prefix_only && pos0 + c_m == total_p;
                    let slice = sessions[sidx].job.prompt_ids[pos0..pos0 + c_m].to_vec();
                    let hashes = sessions[sidx].engram_state.compute_hashes(&slice, pos0);
                    let samp_ref = if is_final { &sessions[sidx].job.sampling } else { &greedy_pf };
                    let hist_slice = &sessions[sidx].job.prompt_ids[..pos0 + c_m];
                    let mut rng_tmp = sessions[sidx].rng.clone();
                    let ablate_s = sessions[sidx].job.ablate_scale;
                    ctx.active_focus_scale = sessions[sidx].job.focus_scale;
                    let cb_pf_guard = if ctx.rank == 0 {
                        let rem_all = total_p.saturating_sub(sessions[sidx].prefix_reused);
                        let done_before = pos0.saturating_sub(sessions[sidx].prefix_reused);
                        ActivePrefillGuard::start_resumed(Some(&cont.counters), done_before, rem_all)
                    } else {
                        ActivePrefillGuard::start(None, 0)
                    };
                    let cb_pf_prog = if ctx.rank == 0 {
                        Some((&cont.counters.active_prefill_done, &cont.counters.total_prefill_tokens))
                    } else {
                        None
                    };
                    let ced_tail_min = if ced_prefix_only {
                        None
                    } else {
                        sessions[sidx].ced_tail_min_pos
                    };
                    let pred_res = ctx.forward_prefill_superchunk_at(
                        &slice,
                        pos0,
                        weights,
                        &hashes,
                        samp_ref,
                        hist_slice,
                        &mut rng_tmp,
                        ablate_s,
                        &sessions[sidx].job.cancel,
                        ced_prefix_only,
                        ced_tail_min,
                        None,
                        sl_ring,
                        sl_base,
                        cb_pf_prog,
                    );
                    drop(cb_pf_guard);
                    ctx.active_focus_scale = None;
                    let pred_opt = pred_res?;
                    sessions[sidx].rng = rng_tmp;
                    if let Some(pred) = pred_opt {
                        sessions[sidx].pos += c_m;
                        if ced_prefix_only {
                            sessions[sidx].ced_tail_min_pos = Some(sessions[sidx].pos);
                        }
                        // PR #43 Pillar 3: Seed this slot's MTP window KV ring ONLY on full-40-layer chunks
                        // (NEVER on 20-layer CED prefix chunks where `L37..39` hidden states were skipped!).
                        if !ced_prefix_only && ctx.dspark.is_some() && ctx.cont_batch_dspark_enabled {
                            let tail_cnt = c_m.min(WINDOW_SIZE).min(DECODE_MAX_M);
                            ctx.dspark_seed_cont_batch_slices(&[(0, tail_cnt, pos0 + c_m - tail_cnt, sl_ring)])?;
                            if is_final {
                                sessions[sidx].dspark_seeded = true;
                            }
                        }
                        // PR #54: Snapshot lightweight clean window (`2.5 MiB` for 20L CED / `0.22 ms`) after each
                        // completed non-final chunk (`>= 16K`, `pos % 64 == 0`) so mid-chunk timeout/cancel saves bit-exact KV!
                        let pos_now = sessions[sidx].pos;
                        if !is_final && pos_now >= CONT_CANCEL_RESUME_MIN_TOKENS && pos_now % 64 == 0 {
                            let anc_layers = if ced_prefix_only || sessions[sidx].ced_tail_min_pos.is_some() {
                                CED_DECODER_START_LAYER
                            } else {
                                TOTAL_LAYERS
                            };
                            let (w_bytes, c_st) = ctx.download_cont_window_and_comp_layers(sl_ring, pos_now, anc_layers)?;
                            sessions[sidx].clean_prefill_anchor = Some((pos_now, anc_layers as u8, w_bytes, c_st));
                        }
                        // Only update primary slot 0's `logical_pos` — NEVER clobber slot 0 from secondary slots!
                        if sl_ring == 0 && sl_base == 0 {
                            if let Some(ref mut tq) = ctx.tq_gpu {
                                tq.logical_pos = sessions[sidx].pos;
                            } else {
                                ctx.kv.commit_tokens(sessions[sidx].pos.min(effective_ctx_cap));
                            }
                        }
                        if is_final {
                            sessions[sidx].prefill_done = true;
                            sessions[sidx].prefill_s = sessions[sidx].t_req_start.elapsed().as_secs_f64();
                            sessions[sidx].ttft_ms = sessions[sidx].prefill_s * 1e3;
                            sessions[sidx].t_dec_start = Some(Instant::now());
                            sessions[sidx].all_tokens = sessions[sidx].job.prompt_ids.clone();
                            sessions[sidx].cur_tok = pred;
                            let first_tok = pred;
                            sessions[sidx].generated.push(first_tok);
                            sessions[sidx].all_tokens.push(first_tok);
                            sessions[sidx].got_first_tok = true;
                            if ctx.rank == 0 {
                                sessions[sidx].job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = sessions[sidx].splitter.push_token(first_tok);
                            if ctx.rank == 0 && first_tok != EOS_TOKEN_ID && first_tok != EOT_TOKEN_ID {
                                let sess = &mut sessions[sidx];
                                emit_splitter_deltas(tok, &mut sess.splitter, sess.tx.as_ref());
                            }
                            let stop0 = first_tok == EOS_TOKEN_ID || first_tok == EOT_TOKEN_ID;
                            if ctx.sync_stop_flag(stop0) {
                                sessions[sidx].finish_reason = "stop".to_string();
                                sessions[sidx].done = true;
                            } else if sessions[sidx].generated.len() >= sessions[sidx].job.sampling.max_tokens.max(1) {
                                sessions[sidx].finish_reason = "length".to_string();
                                sessions[sidx].done = true;
                            }
                        }
                    } else {
                        // PR #53: Fall through to Step 3 (`Retire`) — NEVER `continue` past Retire!
                        sessions[sidx].finish_reason = "cancelled".to_string();
                        sessions[sidx].done = true;
                    }
                } else {
                    while sessions[sidx].pos < target_end {
                    let cancel_now = ctx.sync_stop_flag(sessions[sidx].job.cancel.load(Ordering::Relaxed));
                    if cancel_now {
                        sessions[sidx].finish_reason = "cancelled".to_string();
                        sessions[sidx].done = true;
                        break;
                    }
                    let c_m = (target_end - sessions[sidx].pos).min(EXACT_MOE_MAX_M);
                    let pos0 = sessions[sidx].pos;
                    let is_final = pos0 + c_m == total_p;
                    let slice = sessions[sidx].job.prompt_ids[pos0..pos0 + c_m].to_vec();
                    let hashes = sessions[sidx].engram_state.compute_hashes(&slice, pos0);
                    let row_positions: Vec<usize> = (pos0..pos0 + c_m).collect();
                    let cb = ContBatchAttnSpec {
                        slices: vec![ContBatchSlotSlice {
                            slot_id: sessions[sidx].job.slot_id,
                            live_ring_idx: sessions[sidx].region.live_ring_idx,
                            kv_base_pos: sessions[sidx].region.base_pos,
                            start_pos: pos0,
                            row_off: 0,
                            m_rows: c_m,
                            ablate_scale: sessions[sidx].job.ablate_scale,
                            focus_scale: sessions[sidx].job.focus_scale,
                        }],
                        total_m: c_m,
                        row_positions,
                    };
                    let samp_ref = if is_final { &sessions[sidx].job.sampling } else { &greedy_pf };
                    let hist_slice = &sessions[sidx].job.prompt_ids[..pos0 + c_m];
                    let mut rng_tmp = sessions[sidx].rng.clone();
                    let outs = ctx.forward_backbone_cont_batch(
                        &cb,
                        &slice,
                        &hashes,
                        weights,
                        &[samp_ref],
                        &[hist_slice],
                        &mut [&mut rng_tmp],
                    )?;
                    sessions[sidx].rng = rng_tmp;
                    sessions[sidx].pos += c_m;
                    if ctx.rank == 0 {
                        cont.counters.advance_prefill(c_m);
                    }
                    if ctx.dspark.is_some() && ctx.cont_batch_dspark_enabled {
                        ctx.dspark_seed_cont_batch_slices(&[(0, c_m, pos0, sessions[sidx].region.live_ring_idx)])?;
                        if is_final {
                            sessions[sidx].dspark_seeded = true;
                        }
                    }
                    if is_final {
                        sessions[sidx].prefill_done = true;
                        sessions[sidx].prefill_s = sessions[sidx].t_req_start.elapsed().as_secs_f64();
                        sessions[sidx].ttft_ms = sessions[sidx].prefill_s * 1e3;
                        sessions[sidx].t_dec_start = Some(Instant::now());
                        sessions[sidx].all_tokens = sessions[sidx].job.prompt_ids.clone();
                        sessions[sidx].cur_tok = *outs[0].last().unwrap_or(&EOS_TOKEN_ID);
                        // Emit first token immediately & check EOS/max_new=1!
                        let first_tok = sessions[sidx].cur_tok;
                        sessions[sidx].generated.push(first_tok);
                        sessions[sidx].all_tokens.push(first_tok);
                        sessions[sidx].got_first_tok = true;
                        if ctx.rank == 0 {
                            sessions[sidx].job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                        }
                        let _ = sessions[sidx].splitter.push_token(first_tok);
                        if ctx.rank == 0 && first_tok != EOS_TOKEN_ID && first_tok != EOT_TOKEN_ID {
                            let sess = &mut sessions[sidx];
                            emit_splitter_deltas(tok, &mut sess.splitter, sess.tx.as_ref());
                        }
                        let stop0 = first_tok == EOS_TOKEN_ID || first_tok == EOT_TOKEN_ID;
                        if ctx.sync_stop_flag(stop0) {
                            sessions[sidx].finish_reason = "stop".to_string();
                            sessions[sidx].done = true;
                        } else if sessions[sidx].generated.len() >= sessions[sidx].job.sampling.max_tokens.max(1) {
                            sessions[sidx].finish_reason = "length".to_string();
                            sessions[sidx].done = true;
                        }
                    }
                    // Yield right away if another decoding/arriving slot is waiting and we did a micro-chunk!
                    if sessions.len() >= 2 && sessions.iter().any(|s| s.prefill_done && !s.done) {
                        break;
                    }
                }
                }
                }
            }
            ContBatchStepPlan::SharedStep {
                decode_slots,
                piggyback_prefill,
                ..
            } => {
                if piggyback_prefill.is_some() && ctx.rank == 0 {
                    cont.counters.interleaved_prefill_yields.fetch_add(1, Ordering::Relaxed);
                }
                let mut slices: Vec<ContBatchSlotSlice> = Vec::with_capacity(CONT_BATCH_MAX_SLOTS);
                let mut flat_ids: Vec<u32> = Vec::with_capacity(EXACT_MOE_MAX_M);
                let mut flat_hashes: Vec<[[usize; ENGRAM_HASH_COLS]; 2]> = Vec::with_capacity(EXACT_MOE_MAX_M);
                let mut row_positions: Vec<usize> = Vec::with_capacity(EXACT_MOE_MAX_M);
                // Track `(session_idx, is_prefill, submitted_drafts, coupled_draft_dists)` for each slice in `cb.slices`
                let mut slice_meta: Vec<(usize, bool, Vec<u32>, Vec<SparseDist>)> =
                    Vec::with_capacity(CONT_BATCH_MAX_SLOTS);

                for &(sid, m_budget) in &decode_slots {
                    let Some(sidx) = sessions.iter().position(|s| s.job.slot_id == sid) else {
                        continue;
                    };
                    let (drafts, draft_dists): (Vec<u32>, Vec<SparseDist>) = draft_tokens_by_slot
                        .iter()
                        .find(|&&(id, _, _)| id == sid)
                        .map(|(_, v, dd)| {
                            let take = m_budget.saturating_sub(1).min(v.len());
                            (v[..take].to_vec(), dd[..take.min(dd.len())].to_vec())
                        })
                        .unwrap_or_default();
                    let row_off = flat_ids.len();
                    let mut step_toks = Vec::with_capacity(1 + drafts.len());
                    step_toks.push(sessions[sidx].cur_tok);
                    step_toks.extend_from_slice(&drafts);
                    let m_b = step_toks.len();
                    let pos0 = sessions[sidx].pos;
                    let hashes = sessions[sidx].engram_state.compute_hashes(&step_toks, pos0);
                    flat_ids.extend_from_slice(&step_toks);
                    flat_hashes.extend_from_slice(&hashes);
                    for mi in 0..m_b {
                        row_positions.push(pos0 + mi);
                    }
                    slices.push(ContBatchSlotSlice {
                        slot_id: sid,
                        live_ring_idx: sessions[sidx].region.live_ring_idx,
                        kv_base_pos: sessions[sidx].region.base_pos,
                        start_pos: pos0,
                        row_off,
                        m_rows: m_b,
                        ablate_scale: sessions[sidx].job.ablate_scale,
                        focus_scale: sessions[sidx].job.focus_scale,
                    });
                    slice_meta.push((sidx, false, drafts, draft_dists));
                }

                if let Some((pf_sid, pf_m)) = piggyback_prefill {
                    if let Some(sidx) = sessions.iter().position(|s| s.job.slot_id == pf_sid) {
                        let pos0 = sessions[sidx].pos;
                        let rem = sessions[sidx].job.prompt_ids.len().saturating_sub(pos0);
                        let m_b = pf_m.min(rem);
                        if m_b > 0 && flat_ids.len() + m_b <= EXACT_MOE_MAX_M {
                            let row_off = flat_ids.len();
                            let sess = &mut sessions[sidx];
                            let slice = &sess.job.prompt_ids[pos0..pos0 + m_b];
                            let hashes = sess.engram_state.compute_hashes(slice, pos0);
                            flat_ids.extend_from_slice(slice);
                            flat_hashes.extend_from_slice(&hashes);
                            for mi in 0..m_b {
                                row_positions.push(pos0 + mi);
                            }
                            slices.push(ContBatchSlotSlice {
                                slot_id: pf_sid,
                                live_ring_idx: sessions[sidx].region.live_ring_idx,
                                kv_base_pos: sessions[sidx].region.base_pos,
                                start_pos: pos0,
                                row_off,
                                m_rows: m_b,
                                ablate_scale: sessions[sidx].job.ablate_scale,
                                focus_scale: sessions[sidx].job.focus_scale,
                            });
                            slice_meta.push((sidx, true, Vec::new(), Vec::new()));
                        }
                    }
                }

                if !slices.is_empty() {
                let total_m = flat_ids.len();
                let cb = ContBatchAttnSpec {
                    slices: slices.clone(),
                    total_m,
                    row_positions,
                };
                let samps: Vec<&SamplingParams> = slice_meta
                    .iter()
                    .map(|&(sidx, is_pf, _, _)| {
                        if is_pf {
                            let sl = &sessions[sidx];
                            let m_b = cb.slices.iter().find(|c| c.slot_id == sl.job.slot_id).map(|c| c.m_rows).unwrap_or(0);
                            if sl.pos + m_b == sl.job.prompt_ids.len() {
                                &sl.job.sampling
                            } else {
                                &greedy_pf
                            }
                        } else {
                            &sessions[sidx].job.sampling
                        }
                    })
                    .collect();
                let hists: Vec<&[u32]> = slice_meta
                    .iter()
                    .map(|&(sidx, is_pf, _, _)| {
                        if is_pf {
                            let sl = &sessions[sidx];
                            let m_b = cb.slices.iter().find(|c| c.slot_id == sl.job.slot_id).map(|c| c.m_rows).unwrap_or(0);
                            &sl.job.prompt_ids[..(sl.pos + m_b).min(sl.job.prompt_ids.len())]
                        } else {
                            &sessions[sidx].all_tokens[..]
                        }
                    })
                    .collect();
                let slot_draft_refs: Vec<(bool, &[u32], &[SparseDist])> = slice_meta
                    .iter()
                    .map(|(_, is_pf, dt, dd)| (*is_pf, dt.as_slice(), dd.as_slice()))
                    .collect();
                let mut rngs_owned: Vec<Rng64> = slice_meta.iter().map(|&(sidx, _, _, _)| sessions[sidx].rng.clone()).collect();
                let mut rng_refs: Vec<&mut Rng64> = rngs_owned.iter_mut().collect();

                let cold_before_cb = ctx.cold_experts_exec;
                let t_cb_ver = Instant::now();
                let per_slot_verified = ctx.forward_backbone_cont_batch_verified(
                    &cb,
                    &flat_ids,
                    &flat_hashes,
                    weights,
                    &samps,
                    &hists,
                    &slot_draft_refs,
                    &mut rng_refs,
                )?;
                let cb_ver_us = t_cb_ver.elapsed().as_secs_f64() * 1e6;
                if ctx.rank == 0 {
                    let step_cold = ((ctx.cold_experts_exec.saturating_sub(cold_before_cb)) as f64)
                        / (ctx.num_layers.max(1) as f64);
                    ctx.caddtree_cost.observe_step(total_m, step_cold, cb_ver_us);
                }
                for (bi, &(sidx, _, _, _)) in slice_meta.iter().enumerate() {
                    sessions[sidx].rng = rngs_owned[bi].clone();
                }

                let mut step_accepted_total = 0u64;
                let mut need_r2_flush = false;
                let mut dspark_seed_slices: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(cb.slices.len());
                for (bi, (sidx, is_pf, drafts, _draft_dists)) in slice_meta.into_iter().enumerate() {
                    let sl_info = &cb.slices[bi];
                    let (accepted_drafts, next_tok, ref outcomes) = per_slot_verified[bi];
                    if ctx.rank == 0 && !outcomes.is_empty() {
                        ctx.caltree_calibrator.update_from_outcomes(
                            outcomes,
                            sessions[sidx].job.sampling.temperature,
                            sessions[sidx].job.sampling.is_greedy(),
                        );
                    }
                    let s = &mut sessions[sidx];
                    if is_pf {
                        dspark_seed_slices.push((sl_info.row_off, sl_info.m_rows, sl_info.start_pos, sl_info.live_ring_idx));
                        s.pos += sl_info.m_rows;
                        if s.pos >= s.job.prompt_ids.len() {
                            s.prefill_done = true;
                            s.dspark_seeded = ctx.dspark.is_some();
                            s.prefill_s = s.t_req_start.elapsed().as_secs_f64();
                            s.ttft_ms = s.prefill_s * 1e3;
                            s.t_dec_start = Some(Instant::now());
                            s.all_tokens = s.job.prompt_ids.clone();
                            let first_tok = next_tok;
                            s.cur_tok = first_tok;
                            s.generated.push(first_tok);
                            s.all_tokens.push(first_tok);
                            s.got_first_tok = true;
                            step_accepted_total += 1;
                            if ctx.rank == 0 {
                                s.job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = s.splitter.push_token(first_tok);
                            if ctx.rank == 0 && first_tok != EOS_TOKEN_ID && first_tok != EOT_TOKEN_ID {
                                emit_splitter_deltas(tok, &mut s.splitter, s.tx.as_ref());
                            }
                            let stop0 = first_tok == EOS_TOKEN_ID || first_tok == EOT_TOKEN_ID;
                            if ctx.sync_stop_flag(stop0) {
                                s.finish_reason = "stop".to_string();
                                s.done = true;
                            } else if s.generated.len() >= s.job.sampling.max_tokens.max(1) {
                                s.finish_reason = "length".to_string();
                                s.done = true;
                            }
                        }
                        continue;
                    }

                    // Exact lossless ragged decode commit (`1` committed `cur_tok` + `accepted_drafts` verified!)
                    let committed_step = 1 + accepted_drafts;
                    dspark_seed_slices.push((sl_info.row_off, committed_step, sl_info.start_pos, sl_info.live_ring_idx));
                    if committed_step < sl_info.m_rows {
                        ctx.restore_cont_slot_r2_state(
                            sl_info.live_ring_idx,
                            sl_info.row_off,
                            sl_info.start_pos,
                            committed_step,
                        );
                        need_r2_flush = true;
                        s.engram_state.rollback_to(sl_info.start_pos + committed_step);
                    }
                    s.pos = sl_info.start_pos + committed_step;
                    if accepted_drafts > 0 {
                        s.suffix_hits += 1;
                        s.copy_draft_tok += accepted_drafts;
                    }

                    // Emit accepted draft tokens + new `next_tok`, checking EOS/stop/loop-guard/cancel!
                    let max_new = s.job.sampling.max_tokens.max(1);
                    let mut emitted_list: Vec<u32> = Vec::with_capacity(accepted_drafts + 1);
                    for &dt in &drafts[..accepted_drafts] {
                        emitted_list.push(dt);
                    }
                    emitted_list.push(next_tok);
                    let mut force_close_think = false;
                    for (ei, &tk) in emitted_list.iter().enumerate() {
                        if s.generated.len() >= max_new {
                            s.finish_reason = "length".to_string();
                            s.done = true;
                            break;
                        }
                        let is_last_emitted = ei + 1 == emitted_list.len();
                        s.generated.push(tk);
                        s.all_tokens.push(tk);
                        step_accepted_total += 1;
                        if ctx.rank == 0 {
                            s.job.live_tokens_generated.fetch_add(1, Ordering::Relaxed);
                        }
                        let trig_end_think = s.splitter.push_token(tk);
                        if ctx.rank == 0 && tk != EOS_TOKEN_ID && tk != EOT_TOKEN_ID {
                            emit_splitter_deltas(tok, &mut s.splitter, s.tx.as_ref());
                        }
                        // PR #53: Compute stop/cancel strictly on Rank 0 and broadcast `stop_code` so ALL
                        // TP ranks record identical `finish_reason` and `done` (eliminates cancel-race deadlock!).
                        let mut stop_code: u32 = 0;
                        if ctx.rank == 0 {
                            if tk == EOS_TOKEN_ID || tk == EOT_TOKEN_ID {
                                stop_code = 1;
                            } else if !s.job.sampling.stop.is_empty() {
                                let content_now = tok.decode(&s.splitter.content_ids, true);
                                if s.job.sampling.stop.iter().any(|st| !st.is_empty() && content_now.contains(st.as_str())) {
                                    stop_code = 1;
                                }
                            }
                            if s.job.cancel.load(Ordering::Relaxed) {
                                stop_code = 2;
                            }
                        }
                        let synced_stop = ctx.sync_u32x4([stop_code, 0, 0, 0])[0];
                        if let Some(reason) = decode_cont_stop_code(synced_stop) {
                            s.finish_reason = reason.to_string();
                            s.done = true;
                            break;
                        }
                        if trig_end_think {
                            force_close_think = true;
                            // If a draft triggered `</think>`, truncate any remaining accepted drafts!
                            if !is_last_emitted {
                                let kept = ei + 1;
                                s.pos = sl_info.start_pos + kept;
                                s.engram_state.rollback_to(s.pos);
                            }
                            break;
                        }
                    }
                    if !s.done {
                        if s.generated.len() >= max_new {
                            s.finish_reason = "length".to_string();
                            s.done = true;
                        } else if s.pos + 8 >= s.region.cap_pos {
                            // Try to grow this slot's KV region in place before capping at length!
                            if let Ok(grown) = planner.partitioner.grow_in_place(s.job.slot_id, s.pos + 4096) {
                                s.region = grown;
                                if let Some(ps) = planner.active.iter_mut().find(|p| p.slot_id == s.job.slot_id) {
                                    ps.region = grown;
                                }
                            } else {
                                s.finish_reason = "length".to_string();
                                s.done = true;
                            }
                        }
                    }
                    if !s.done {
                        s.cur_tok = if force_close_think { THINK_END_ID } else { next_tok };
                    }
                }
                if need_r2_flush {
                    ctx.cmd.exec(&mut ctx.dev)?;
                }
                if !dspark_seed_slices.is_empty() && ctx.dspark.is_some() && ctx.cont_batch_dspark_enabled {
                    ctx.dspark_seed_cont_batch_slices(&dspark_seed_slices)?;
                }
                if ctx.rank == 0 && cb.slices.len() >= 2 {
                    cont.counters.cont_batch_steps.fetch_add(1, Ordering::Relaxed);
                    cont.counters.cont_batch_tokens.fetch_add(step_accepted_total, Ordering::Relaxed);
                }
                }
            }
        }

        // 3. Retire completed/cancelled slots immediately so queued requests admit without waiting!
        let mut i = 0;
        let mut retired_any = 0usize;
        while i < sessions.len() {
            // PR #53 + PR #54: Broadcast `(is_done, is_cancelled, preserve_cancel_pos)` from Rank 0 in lockstep
            // so ALL 4 ranks take the EXACT same branch into/around `save_slot_from_cont_region_with_anchor`!
            let (r0_done, r0_cancelled, r0_preserve_pos) = if ctx.rank == 0 {
                let hit_len = sessions[i].prefill_done
                    && sessions[i].generated.len() >= sessions[i].job.sampling.max_tokens.max(1);
                let cancel_flag = sessions[i].job.cancel.load(Ordering::Relaxed);
                let done_flag = sessions[i].done || hit_len || cancel_flag;
                let canc_flag = sessions[i].finish_reason == "cancelled"
                    || (!sessions[i].done && !hit_len && cancel_flag);
                let anc_pos = sessions[i].clean_prefill_anchor.as_ref().map(|a| a.0).unwrap_or(0);
                let pres_pos = if should_preserve_cancelled_cont_prefill(canc_flag, sessions[i].prefill_done, anc_pos) {
                    anc_pos
                } else {
                    0
                };
                (done_flag, canc_flag, pres_pos)
            } else {
                (false, false, 0)
            };
            let synced_ret = ctx.sync_u32x4([r0_done as u32, r0_cancelled as u32, r0_preserve_pos as u32, 0]);
            let is_done = synced_ret[0] != 0;
            let is_cancelled = synced_ret[1] != 0;
            let preserve_pos = synced_ret[2] as usize;
            if is_done {
                retired_any += 1;
                if is_cancelled {
                    sessions[i].finish_reason = "cancelled".to_string();
                }
                sessions[i].done = true;
                let mut finished = sessions.remove(i);
                // Keep host slot snapshot consistent on BOTH primary (`live_ring_idx == 0`) AND secondary (`OBS-28`) retire!
                // PR #40 (`OBS-30`): Reconstruct exact committed tokens & clamp `eff_pos = comm_toks.len()` so
                // `ctx.slots[sl_id].token_ids.len() == ctx.slots[sl_id].pos` NEVER breaks even on SIGTERM/abort!
                let comm_toks = finished.committed_tokens(finished.pos);
                let eff_pos = comm_toks.len();
                finished.pos = eff_pos;
                if is_cancelled {
                    // PR #54: Preserve clean partial-prefill KV (`>= 16K` tokens) from pre-captured anchor so
                    // an immediate client timeout retry resumes at ~99% prefix reuse instead of restarting from 0!
                    let local_has_anc = preserve_pos > 0
                        && finished.clean_prefill_anchor.as_ref().map_or(false, |a| a.0 == preserve_pos);
                    let all_have_anc = preserve_pos > 0 && !ctx.hub.any_rank_flag(ctx.rank, !local_has_anc);
                    if finished.region.live_ring_idx == 0 && finished.region.base_pos == 0 {
                        // Cancelled session on `base=0` dirtied live VRAM -> reload from clean host archive next!
                        vram_base0_owner = None;
                    }
                    if all_have_anc {
                        let (anc_pos, anc_layers, anc_win, anc_comp) =
                            finished.clean_prefill_anchor.take().unwrap();
                        let comm_anc = finished.committed_tokens(anc_pos);
                        let saved = ctx.save_slot_from_cont_region_with_anchor(
                            finished.job.slot_id,
                            finished.region,
                            anc_pos,
                            &comm_anc,
                            anc_layers,
                            Some((anc_win, anc_comp)),
                        )?;
                        if saved {
                            finished.pos = anc_pos;
                            if ctx.rank == 0 {
                                eprintln!(
                                    "  [CONT-CANCEL-SAVE] slot={} preserved {anc_pos}/{} tok ({anc_layers}L) for instant retry resume",
                                    finished.job.slot_id,
                                    finished.job.prompt_ids.len()
                                );
                            }
                        } else {
                            finished.pos = 0;
                        }
                    } else {
                        finished.pos = 0;
                    }
                } else if finished.region.live_ring_idx == 0 && finished.region.base_pos == 0 {
                    if eff_pos > 0 {
                        let fpos = eff_pos;
                        let sl_id = finished.job.slot_id;
                        let mut archived_to_host = false;
                        // PR #53: If another session stays active inside ContBatch, `ring=0, base=0` is being freed
                        // and may be overwritten by a future admission -> archive this primary slot into host RAM now
                        // (~8 ms D2H) so its next turn gets 99% KV reuse instead of a 216 s cold re-prefill!
                        if !sessions.is_empty() {
                            let saved = ctx.save_slot_from_cont_region(
                                sl_id,
                                finished.region,
                                fpos,
                                &comm_toks,
                            )?;
                            archived_to_host = saved;
                            if !saved {
                                finished.pos = 0;
                            }
                        }
                        if let Some(ref mut tq) = ctx.tq_gpu {
                            tq.logical_pos = fpos;
                            for b in 0..4 {
                                let cl = fpos / KV_SOURCE_RATIOS[b];
                                tq.logical_clen[b] = cl;
                                tq.ingested_clen[b] = cl;
                                tq.ik_env_built_blks[b] =
                                    tq.ik_env_built_blks[b].min((cl / ctx.tp.max(1)) / CERT_DSA_BLOCK_LEN);
                            }
                        } else {
                            ctx.kv.commit_tokens(fpos.min(effective_ctx_cap));
                        }
                        if sl_id < ctx.slots.len() {
                            if !archived_to_host {
                                ctx.slots[sl_id].pos = fpos;
                                ctx.slots[sl_id].token_ids = comm_toks;
                                ctx.slots[sl_id].window_ring_floor = fpos.saturating_sub(WINDOW_RING_CAP);
                                ctx.slots[sl_id].anchors.clear();
                            }
                            ctx.active_slot = sl_id;
                            ctx.vram_slot_valid = true;
                            vram_base0_owner = Some((sl_id, fpos));
                        }
                    } else {
                        vram_base0_owner = None;
                    }
                } else if eff_pos > 0 {
                    // PR #40 (`OBS-28`): Commit secondary concurrent session's KV back into `ctx.slots[slot_id]`!
                    let saved = ctx.save_slot_from_cont_region(
                        finished.job.slot_id,
                        finished.region,
                        eff_pos,
                        &comm_toks,
                    )?;
                    if !saved {
                        finished.pos = 0; // signal `committed_len == 0` so `slot_prefixes` isn't updated without KV!
                    }
                }
                planner.retire(finished.job.slot_id);
                finished.emit_done_if_rank0(ctx, tok);
            } else {
                i += 1;
            }
        }
        // PR #55: Exit IMMEDIATELY once `sessions` becomes empty after Step 3 (`Retire`)!
        // Never wrap back to Step 1 (`Admission`) with `sessions.is_empty()` and overwrite an unarchived
        // `base=0` slot in VRAM! Returning `Ok(None)` hands any queued oversubscribed request (`887K + 161K > 1M`)
        // straight to `worker_loop -> execute_job_on_rank`, where `switch_to_slot` cleanly archives the finished
        // slot to host RAM and runs the queued request in full `B=1` `DSpark + TreeSpark` with 99.9% KV reuse!
        if should_exit_cont_batch_after_retire(sessions.is_empty(), plan_was_idle, retired_any) {
            break;
        }
    }

    // PR #53: Reconcile `ctx.active_slot` / `ctx.vram_slot_valid` cleanly before returning to `B=1` worker loop!
    if let Some((owner_sid, owner_pos)) = vram_base0_owner {
        ctx.active_slot = owner_sid;
        ctx.vram_slot_valid = true;
        if let Some(ref mut tq) = ctx.tq_gpu {
            tq.logical_pos = owner_pos;
            for b in 0..4 {
                let cl = owner_pos / KV_SOURCE_RATIOS[b];
                tq.logical_clen[b] = cl;
                tq.ingested_clen[b] = cl;
                tq.ik_env_built_blks[b] = 0;
                tq.direct_vram_valid[b] = false;
            }
        } else {
            ctx.kv.commit_tokens(owner_pos.min(effective_ctx_cap));
        }
    } else {
        ctx.vram_slot_valid = false;
        ctx.kv.reset();
        if let Some(ref mut tq) = ctx.tq_gpu {
            tq.logical_pos = 0;
            tq.logical_clen = [0; 4];
            tq.ingested_clen = [0; 4];
            tq.ik_env_built_blks = [0; 4];
            tq.direct_vram_valid = [!tq.fp4_native; 4];
        }
    }

    ctx.experts.lru_mut().set_active_concurrent_sessions(1);
    ctx.hub.barrier();
    Ok(None)
}

/// PR #55: Exit `run_cont_batch_session_on_rank` immediately after Step 3 (`Retire`) whenever no active
/// sessions remain (so pending oversubscribed requests go through `B=1` `switch_to_slot` archival + `DSpark`
/// instead of overwriting unarchived `base=0` VRAM inside `ContBatch`), or if the planner was idle with 0 retires.
#[inline]
pub(super) fn should_exit_cont_batch_after_retire(
    sessions_empty: bool,
    plan_was_idle: bool,
    retired_any: usize,
) -> bool {
    sessions_empty || (plan_was_idle && retired_any == 0)
}

/// PR #55: Construct clean `finish_reason="cancelled"` `GenerateStats` for a request whose client disconnected
/// while waiting in `cont.inbox.pending` (avoids false `status=error` logs).
fn make_cancelled_queued_stats(cand: &JobSharedMeta, ctx: &RankCtx) -> GenerateStats {
    GenerateStats {
        prompt_tokens: cand.prompt_ids.len(),
        completion_tokens: 0,
        reasoning_tokens: 0,
        prefill_ms: 0.0,
        decode_ms: 0.0,
        ttft_ms: 0.0,
        prefill_tok_s: 0.0,
        decode_tok_s: 0.0,
        dspark_steps: 0,
        dspark_avg_accept: 0.0,
        prompt_lookup_hits: 0,
        suffix_hits: 0,
        copy_draft_tok: 0,
        lru_hit_rate: ctx.experts.lru().gpu_hit_rate(),
        cpu_offload_rate: ctx.experts.lru().cpu_offload_rate(),
        dma_miss_rate: ctx.experts.lru().dma_miss_rate(),
        avg_cold_experts_per_layer: 0.0,
        numa_hugepage_experts: ctx.numa_store.is_some() || ctx.numa_store_2bit.is_some(),
        lru_resident: ctx.experts.lru().resident_count(),
        lru_capacity: ctx.experts.lru().capacity(),
        expert_dma_ms_per_tok: 0.0,
        engram_ms_per_tok: 0.0,
        allreduce_ms_per_tok: 0.0,
        attn_ms_per_step: 0.0,
        moe_ms_per_step: 0.0,
        head_ms_per_step: 0.0,
        draft_ms_per_step: 0.0,
        seed_ms_per_step: 0.0,
        finish_reason: "cancelled".to_string(),
        reasoning_text: String::new(),
        content_text: String::new(),
        full_text: String::new(),
        generated_ids: Vec::new(),
        slot_id: cand.slot_id,
        ablate_active: cand.ablate_scale.is_some(),
        focus_active: cand.focus_scale.is_some(),
        think_loop_guard_triggered: false,
        prefix_reused_tokens: 0,
        shadow_restore_ms: 0.0,
        sys_prefix_restore_ms: 0.0,
        lcp_pos: 0,
        rewind_from: 0,
        committed_len: 0,
        temperature: cand.sampling.temperature,
        coupled: false,
        reasoning_effort: cand.reasoning_effort,
        shield_summary: Default::default(),
    }
}

/// PR #53: Lockstep consensus helper for `restore_slot_into_cont_region` across all TP ranks.
/// If ANY rank reports a different `reused_pos` than Rank 0, all ranks deterministically fall back to `0`.
#[inline]
pub(super) fn resolve_cont_reused_pos_consensus(rank0_reused: usize, any_rank_mismatch: bool) -> usize {
    if any_rank_mismatch {
        0
    } else {
        rank0_reused
    }
}

/// PR #53: Decode Rank-0-broadcast `ContBatch` stop/cancel code identically across all TP ranks.
#[inline]
pub(super) fn decode_cont_stop_code(code: u32) -> Option<&'static str> {
    match code {
        1 => Some("stop"),
        2 => Some("cancelled"),
        _ => None,
    }
}

/// PR #40 (`OBS-30`): Pure helper guaranteeing `committed_tokens.len() <= fpos` and reconstructing
/// `[0..fpos)` from `prompt_ids + generated` whenever `all_tokens` was not yet populated (e.g. mid-prefill abort!).
pub(super) fn reconstruct_cont_committed_tokens(
    all_tokens: &[u32],
    prompt_ids: &[u32],
    generated: &[u32],
    fpos: usize,
) -> Vec<u32> {
    if all_tokens.len() >= fpos {
        return all_tokens[..fpos].to_vec();
    }
    let mut out = Vec::with_capacity(fpos);
    let p_take = fpos.min(prompt_ids.len());
    out.extend_from_slice(&prompt_ids[..p_take]);
    if out.len() < fpos {
        let g_need = fpos - out.len();
        let g_take = g_need.min(generated.len());
        out.extend_from_slice(&generated[..g_take]);
    }
    out
}
