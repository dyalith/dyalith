# Dyalith — Symbol-Level Coupling Audit & Modular Architecture Blueprint

**Brand:** **Dyalith** (`"Direct-to-Silicon, Bit-Exact AI Inference"`, made by Copersil)

**Repository:** `https://github.com/dyalith/dyalith` (historical baseline commit `a57d091` on `main`)  
**Licensing Update:** All `19` workspace crates are now unified under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`; see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)), superseding the earlier open-core tier draft in Section 4.  
**Baseline Inventory:** `38` `.rs` files | `137,900` LOC | `150` `#[test]` functions | `0` external crates (`std`-only) | `0` CUDA userspace libs  
**Scope:** This document covers exact coupling cuts, an acyclic Cargo workspace DAG, and a hardcoded-hardware audit. It also defines commercial open-core boundaries, zero-overhead static trait seams, and a Phase 2 decomposition map for large source modules.  
**Constraints Preserved:** The workspace stays pure Rust with `std` only (zero external crates) and zero `libcuda.so` or `ptxas` dependencies. All `150` `#[test]` functions stay intact without weakening. The workspace keeps the C-ABI surface (`include/volta_tc_nocuda.h` and all 10 `volta_tc_*`/`volta_dev_*` symbols), `VOLTA_*` environment variables, and `VTBRN001`/`VTKV0001` binary magics unchanged for compatibility.

> **Brand Policy:** The official commercial brand is **Dyalith** (`"Direct-to-Silicon, Bit-Exact AI Inference"`, made by Copersil). The codebase keeps these technical compatibility identifiers unchanged: `sm_70`, `VOLTA_*` environment variables, and `VTBRN001`/`VTKV0001`. It also keeps `include/volta_tc_nocuda.h`, `[lib] name = "volta_tc_nocuda"`, and all 10 `volta_tc_*`/`volta_dev_*` C-ABI symbols unchanged.

---

## Executive Summary

- **Only 1 SCC cycle occurs across all 38 source modules** (both production and `#[cfg(test)]` graphs have the same SCC):
  `['brain_store', 'kv_store', 'maya_config', 'sampling']`.
- **All cycle edges are small and surgical.** The cut set moves constants, 2 enums, and 1 pure struct. It also moves 4 small pure helpers. Phase 1 changes zero runtime structs.
- **Moving one 45-LOC function removes a secondary inversion.** Moving `lookup_engram_embed_f16_parallel` into `dyalith-engine` (its sole caller) breaks `ds4_tokenizer -> cpu_moe_avx512::SharedCpuMoePool` at `ds4_tokenizer.rs:1850`.
- **Hidden leaf-level inversions found during the audit:**
  - `mxfp4_sm70 -> safetensors` (`f32_to_f16`, `f16_to_f32` only at `mxfp4_sm70.rs:5045-5070, 5663-5668`) and dead-local `EXP_Q2_*` constants (`mxfp4_sm70.rs:4964-4969`, zero internal references).
  - `iq2xxs_sm70 [test] -> gguf::iq2xs_signs` (`iq2xxs_sm70.rs:4247-4294`).
  - `cpu_moe_avx512 -> gguf::{IQ2XXS_GRID, iq2xs_signs}` (`cpu_moe_avx512.rs:24`) and `safetensors::{f16_to_f32, f32_to_f16}` (`cpu_moe_avx512.rs:25`).
  - `exact_moe -> safetensors::{bf16_to_f32, f16_to_f32, f32_to_f16}` (`exact_moe.rs:25`).
  - `kv_store -> safetensors::{f16_to_f32, f32_to_f16}` (`kv_store.rs:23`).
  - `sampling -> ds4_tokenizer::{THINK_START_ID, THINK_END_ID}` (`sampling.rs:10`) and `sampling -> ops_sm70::VOCAB_SHARD_*` (`sampling.rs:454`).
  - `main.rs:38-88` duplicates `f32_to_f16` and `f16_to_f32` locally and does not use a shared codec crate.
  - `server.rs:2074-2231` has `#[cfg(test)]` references to `ds4_tokenizer::{ChatTurn, Ds4Tokenizer}` (resolved through `[dev-dependencies]` on `dyalith-tokenizer`).
- **Result:** Creating two small zero-bloat Layer 0 crates gives a **17-crate acyclic Cargo workspace**. Those crates are `dyalith-core` (**MIT**, model-agnostic) and `dyalith-spec` (**Apache-2.0**, shared layout contract). The workspace has `0` prod SCCs, `0` prod+dev SCCs, and `0` uncovered edges across all `38` files. All `150/150` tests stay intact.

---

## 1. Exact Symbol-Level Cuts

### 1.1 Breaking the 4-Module SCC (`brain_store, kv_store, maya_config, sampling`) and `maya_config` Higher-Layer Edges

The audit examined all inter-module dependencies line by line across 11 source modules: `maya_config.rs, brain_store.rs, kv_store.rs, sampling.rs, mxfp4_sm70.rs, multi_volta.rs, ops_sm70.rs, exact_moe.rs, safetensors.rs, gguf.rs, ds4_tokenizer.rs`. The check covered inline full `crate::...` paths and `#[cfg(test)]` blocks.

| # | Current Location (`file:line`) | Symbol(s) | Current Consumers | Target Crate::Module | Notes / Why Safe |
|---|---|---|---|---|---|
| C1 | `safetensors.rs:1041-1149` | `ue8m0_to_f32, f8_e4m3_to_f32, bf16_to_f32, f32_to_bf16, f16_to_f32, f32_to_f16` | `mxfp4_sm70.rs:5045-5070, 5663-5668; exact_moe.rs:25; cpu_moe_avx512.rs:25, 6427; kv_store.rs:23; ds4_tokenizer.rs:20, 1915; gguf.rs:9, 718; multi_volta.rs:6679; main.rs:38-88` (dup) | `dyalith-core::dtype` | Pure scalar IEEE math with zero dependencies. Re-export from `dyalith-formats::safetensors` for compatibility. Removes duplicate code in `main.rs`. |
| C2 | `safetensors.rs:293-633`, `maya_config.rs:39-58` | `JsonVal, parse_json, json_quote` | `maya_config.rs:16; brain_store.rs:31; ds4_tokenizer.rs:20; server.rs:40, 36` | `dyalith-core::json` | Zero-dependency RFC8259 parser and escaper. Breaks `maya_config -> safetensors` and `server -> safetensors`. Re-export `json_quote` in `dyalith-config`. |
| C3 | `gguf.rs:392-464` | `IQ2XXS_GRID, iq2xs_signs` | `cpu_moe_avx512.rs:24; iq2xxs_sm70.rs:4247-4294` (`#[cfg(test)]`) | `dyalith-core::iq2_lut` | Pure `const` lookup table and 7-to-8-bit parity function. Keeps `dyalith-isa-sm70` and `dyalith-cpu` production code free of `dyalith-formats`. |
| C4 | `ops_sm70.rs:8108-8110` | `VOCAB_SHARD_TOPK, VOCAB_SHARD_RECORD_BYTES, VOCAB_SHARD_RECORD_U32S` | `ops_sm70.rs:8238, 8374, 8377, 8399, 8510; sampling.rs:454-456` | `dyalith-core::abi_consts` | Model-agnostic kernel ABI record layout (`528 B/row/shard`). Keeps MIT `dyalith-isa-sm70` free of `dyalith-spec` and frees `dyalith-sampling` from `dyalith-isa-sm70`. |
| C5 | `exact_moe.rs:2832-2836` | `pub const fn mxfp4_s2bit_row_stride(k: usize) -> usize` | `exact_moe.rs:2860; multi_volta.rs:17, 457, 460; ds4_bench.rs:8, 8369-8370` | `dyalith-core::abi_consts` | Pure 5-LOC math helper for `Expert2BitLayout::new` (`const fn`). Zero dependencies. |
| C6 | `kv_store.rs:34-58, 1020, 1024, 2244-2255` | `NUM_BACKBONE_LAYERS, NUM_MTP_LAYERS, TOTAL_LAYERS, HEAD_DIM, INDEX_HEAD_DIM, WINDOW_SIZE, WINDOW_RING_CAP, WINDOW_RING_CAP_EXTRA, CONT_BATCH_MAX_SLOTS, KV_SOURCE_RATIOS, ROPE_GPU_TABLE_CAP, TQ_GPU_GATHER_SLOTS, TQ_GPU_GATHER_SLOTS_IQ2, resolve_tq_direct_slots` | `maya_config.rs:11-14; brain_store.rs:28; ds4_engine.rs:59-62; kv_store.rs` | `dyalith-spec::kv_layout` | Breaks `maya_config -> kv_store` and `brain_store -> kv_store`. `resolve_tq_direct_slots` reads `VOLTA_TQ_DIRECT_SLOTS` through `std::env::var`. Keep this behavior in Phase 1 and supply it through config in Phase 3. |
| C7 | `maya_config.rs:62-145` | `KvMode, KvFormat` and `impl` methods (`as_str, parse, bytes_per_kv_vec, bytes_per_index_k_vec`) | `kv_store.rs:22; brain_store.rs:31; maya_config.rs; ds4_engine.rs:66; ds4_bench.rs` | `dyalith-spec::kv_layout` | Uses only `HEAD_DIM` and `INDEX_HEAD_DIM` (co-located in `dyalith-spec::kv_layout`). Breaks `kv_store -> maya_config`. Re-export in `dyalith-config`. |
| C8 | `multi_volta.rs:94-106, 427-527, 570-601, 2696` | `EXP_W1_BYTES, EXP_S1_BYTES, EXP_W2_BYTES, EXP_S2_BYTES, EXP_TOTAL_BYTES, EXP_PACKED_STRIDE, EXP_IQ2_W_BYTES, EXP_IQ2_TOTAL_BYTES, EXP_IQ2_STRIDE, STREAM_POOL_SLOTS`, `struct Expert2BitLayout`, and `const fn` methods (`new, vram_slot_bytes, div_k_for_slices, raw_s1_u8_bytes, raw_s2_u8_bytes, raw_s_slot_stride, raw_mxfp4_stg_offsets`) | `maya_config.rs:15, 1443, 1477-1478, 1483, 1489, 1594; ds4_engine.rs:75-80; ds4_bench.rs` | `dyalith-spec::expert_layout` | **CRITICAL RULE:** Do **NOT** move `Expert2BitLayout::pack_slot_to_hmma16_staging` (`multi_volta.rs:529-568`). It calls `exact_moe::{repack_w_dense_to_hmma16, repack_s_2bit_to_hmma16}`. Keep it in `dyalith-runtime` as a free function or `Expert2BitLayoutPackExt` extension trait. |
| C9 | `mxfp4_sm70.rs:4964-4969` | `EXP_Q2_W1_BYTES, EXP_Q2_S1_BYTES, EXP_Q2_W2_BYTES, EXP_Q2_S2_BYTES, EXP_Q2_TOTAL_BYTES` | `maya_config.rs:1445; ds4_engine.rs:71, 1984, 2590-2593, 2647, 10911-10930; ds4_bench.rs:15154, 15225` | `dyalith-spec::expert_layout` | Confirmed **0 internal references** in `mxfp4_sm70.rs`. Moving these constants removes `maya_config -> mxfp4_sm70` and keeps MIT `dyalith-isa-sm70` free of DeepSeek `2304×5120` dimensions. |
| C10 | `ds4_tokenizer.rs:30-31` | `THINK_START_ID, THINK_END_ID` | `sampling.rs:10, 2556, 2562; ds4_engine.rs:44` | `dyalith-spec::tokens` | Breaks `sampling -> ds4_tokenizer`. Re-export from `dyalith-tokenizer`. |
| C11 | `brain_store.rs:218-228` | `default_brain_dir()` | `maya_config.rs:10, 575` | `dyalith-config` | Pure 11-LOC `$HOME/.local/share/volta-tc-nocuda/brains` helper. Breaks `maya_config -> brain_store`. Re-export from `dyalith-brain`. |
| C12 | `sampling.rs:2295-2308` | `parse_focus_file_spec(spec: &str) -> (String, Option<f32>)` | `maya_config.rs:1200; sampling.rs:2316, 4676-4677; ds4_bench.rs:15857, 16059` | `dyalith-config` | Pure 14-LOC `PATH[:SCALE]` parser. Breaks `maya_config -> sampling`. `dyalith-sampling` depends on `dyalith-config` for `SamplingParams` (`sampling.rs:12`, `maya_config.rs:247`). Re-export from `dyalith-sampling`. |

**Result on `maya_config.rs` (`dyalith-config`):**
- Former prod edges: `brain_store`(1), `kv_store`(8), `multi_volta`(9), `mxfp4_sm70`(1), `safetensors`(2), `sampling`(1).
- New deps: **`[dyalith-core, dyalith-spec]` ONLY.**
- Former `#[cfg(test)]` edges: **NONE** external. All **10** unit tests (`maya_config.rs:1752-2110`) stay in `dyalith-config` unchanged.
  *(`maya_config.rs:1763` embeds a string literal `/mnt/raid0/...` and `629.0` synthetic `HostRamInfo`. Both are pure test data with no crate dependency.)*

**Check of `sampling.rs`, `brain_store.rs`, `kv_store.rs` `#[cfg(test)]` blocks:**
- `brain_store.rs:2329-2828` (9 tests): uses only `KvFormat` (`dyalith-spec`), `BrainFingerprint`, and `BrainContainer` — zero higher-layer dependencies.
- `kv_store.rs:2607-3139` (14 tests): uses only `KvFormat`/`KvMode`/`TQ_GPU_GATHER_SLOTS*` (`dyalith-spec`) and `f16`/`f32` (`dyalith-core`) — zero higher-layer dependencies.
- `sampling.rs:4089-4904` (13 tests): uses `parse_focus_file_spec` and `SamplingParams` (`dyalith-config`), plus `THINK_*_ID` (`dyalith-spec`). Also uses `VOCAB_SHARD_*` (`dyalith-core`) and `gguf` (`dyalith-formats`) with zero higher-layer dependencies.

### 1.2 Breaking `ds4_tokenizer -> cpu_moe_avx512::SharedCpuMoePool`

| # | Current Location | Symbol | Sole Caller(s) | Exact Cut |
|---|---|---|---|---|
| C13 | `ds4_tokenizer.rs:1844-1888` | `pub fn lookup_engram_embed_f16_parallel(..., pool: &crate::cpu_moe_avx512::SharedCpuMoePool)` | `ds4_engine.rs:42, 8159, 14092, 14224` (`0` callers in `ds4_bench.rs` or tests) | Move `lookup_engram_embed_f16_parallel` (45 LOC) verbatim into `dyalith-engine` (for example, `crates/dyalith-engine/src/engram_par.rs`). Make `lookup_engram_token_row_q6k` (`ds4_tokenizer.rs:1727`) and `lookup_engram_token_row` (`ds4_tokenizer.rs:1802`) `pub`. |

**Why this cut beats a trait wrapper:** It adds zero vtable indirection, zero new crates, and zero runtime overhead. `dyalith-tokenizer` becomes 100% free of AVX-512 MoE code. *(If a future non-engine crate needs parallel Engram lookup, add `pub fn lookup_engram_embed_f16_parallel_with<F>(..., par_for: F)` in `dyalith-tokenizer` with static generics.)*

### 1.3 Secondary Leaf / Verification Edge Audit

- **`exact_moe.rs` (`dyalith-exact-moe`):** Prod dep was `safetensors::{bf16_to_f32, f16_to_f32, f32_to_f16}` (`exact_moe.rs:25`). After C1, it depends **only on `dyalith-core`**.
- **`cpu_moe_avx512.rs` (`dyalith-cpu`):** Prod deps were `exact_moe`(9), `gguf::{IQ2XXS_GRID, iq2xs_signs}` (`:24`), and `safetensors::{f16_to_f32, f32_to_f16}` (`:25`). The test-only dep was `gguf::dequant_iq2_xxs_row` (`:6711-6773`). After C1 + C3, `[dependencies]` = `[dyalith-core, dyalith-exact-moe]` and **`[dev-dependencies]` = `[dyalith-formats]`**.
- **`volta_dev.rs`, `nv_abi.rs`, `qmd_volta.rs` (`dyalith-hal-nvrm`):** Fully self-contained (`volta_dev -> {nv_abi, qmd_volta}`). **Zero internal dependencies.**
- **All 17 ISA/SASS/cubin files (`dyalith-isa-sm70`):** `sass_hmma, sass_sm70, gemm_sm70, gemm_v3_sm70, gemm_ns_sm70, ternary_sm70, gemv_ternary_sm70, pack_sm70, cubin_elf, cubin_emit, fp8_sm70, mxfp4_sm70, mla_sm70, exact_moe_sm70, iq2xxs_sm70, ops_sm70, audit_sass`. After C1 + C3 + C4 + C9, it has **zero** dependencies on `dyalith-hal-nvrm`, `dyalith-formats`, or `dyalith-spec`. It depends **only on `dyalith-core`**.
  - `audit_sass.rs` imports 14 sibling emitter modules in `dyalith-isa-sm70`. Keeping it co-located keeps the MIT `sm_70` PoC self-contained.
- **`ds4_bench -> server` (9 symbols):** Confirmed at exact lines:
  - `ds4_bench.rs:13370`: `write_http_chunk` (`server.rs:1022`), `write_http_chunk_end` (`server.rs:1033`), `DisconnectGuard` (`server.rs:1147`)
  - `ds4_bench.rs:14305`: `extract_dsml_tool_calls` (`server.rs:777`), `format_models_list_json` (`server.rs:978`), `DsmlStreamFilter` (`server.rs:819`)
  - `ds4_bench.rs:15858`: `parse_chat_completion_req` (`server.rs:367`)
  - `ds4_bench.rs:16475`: `install_graceful_shutdown_handlers` (`server.rs:56`), `shutdown_requested` (`server.rs:70`)
  - **Phase 1 decision:** Put `dyalith-verify` (`ds4_bench.rs`, `ds4_layer0.rs`) at **Layer 5 above `dyalith-server`**. This gives zero cycles and zero code churn. *(Optional Phase 3 cleanup: if `dyalith-verify` must drop its dependency on the HTTP listener and WebUI, move those 9 symbols into a small `dyalith-http-proto` crate.)*
- **`server.rs` `#[cfg(test)]` -> `ds4_tokenizer`:** Lines `server.rs:2074-2231` use `ChatTurn` and `Ds4Tokenizer::format_chat_prompt_with_tools`. Add `dyalith-tokenizer` to `[dev-dependencies]` of `dyalith-server` for zero production bloat.
- **`lib.rs` & `main.rs` (`dyalith-cli` root crate):**
  - `lib.rs` exports `build_ds4_sm70_cubin` (`lib.rs:78`), `build_spinor_sm70_cubin` (`lib.rs:312`), and `VoltaDevHandle`. It also exports all 10 `#[no_mangle] pub extern "C"` functions matching `include/volta_tc_nocuda.h`:
    1. `volta_tc_build_spinor_cubin` (`lib.rs:363`)
    2. `volta_tc_free_buf` (`lib.rs:380`)
    3. `volta_tc_pack_ternary_2bit_cpu` (`lib.rs:388`)
    4. `volta_tc_build_streamk_schedule` (`lib.rs:406`)
    5. `volta_dev_open` (`lib.rs:449`)
    6. `volta_dev_close` (`lib.rs:467`)
    7. `volta_dev_alloc_vram` (`lib.rs:474`)
    8. `volta_dev_upload` (`lib.rs:493`)
    9. `volta_dev_download` (`lib.rs:518`)
    10. `volta_dev_launch_raw` (`lib.rs:543`)
    *(Count check: **10** `extern "C"` functions total — matches `include/volta_tc_nocuda.h:43-86` 1:1.)*
  - **Packaging fact:** Those 10 C-ABI exports and both `build_*_cubin()` builders use ONLY `dyalith-isa-sm70` and `dyalith-hal-nvrm`. Only `src/main.rs` pulls `dyalith-config, dyalith-tokenizer, dyalith-engine, dyalith-server, dyalith-verify`.
  - Keep root `Cargo.toml` as `[lib] name = "volta_tc_nocuda"`, `crate-type = ["rlib", "staticlib"]`, and `[[bin]] name = "dyalith"`. This preserves all 10 `volta_tc_*`/`volta_dev_*` C-ABI symbols. In Phase 1, if `src/lib.rs` keeps full `pub mod <name>` re-exports, gate them behind `default = ["full"]`. Downstream C-ABI `staticlib` builds can then compile with `--no-default-features` and ONLY `dyalith-core`, `dyalith-hal-nvrm`, and `dyalith-isa-sm70`. Or keep full `pub use` unconditional in Phase 1 and gate it in Phase 3.
- **`main.rs:38-88`:** Remove local duplicate `f32_to_f16` and `f16_to_f32` functions and import them from `dyalith_core::dtype`.
- **Macro and asset check (`include_str!`/`include_bytes!`/`#[path]`/`env!("CARGO_...")`):** All 38 `.rs` files have **0 occurrences**. Zero fragile relative-path assets break during crate moves.

---

## 2. Refined Acyclic Cargo Workspace DAG

Checked with Tarjan SCC in Python against the extracted `deps.json`:
- **Crates:** `17` (`16` workspace library crates and `1` root facade/bin/staticlib crate `dyalith-cli`)
- **Source Coverage:** `38 / 38` `.rs` files (`0` missing, `0` duplicates)
- **LOC / Tests:** `137,900` LOC | `150` `#[test]` functions (`0` removed or weakened)
- **Uncovered Edges:** `0` prod | `0` test
- **Cycles:** `SCCs (prod) = []` | `SCCs (prod + dev) = []`

| Layer | Crate Name | License Tier | Source Files Assigned (38 total) | LOC | `#[test]` | `[dependencies]` | `[dev-dependencies]` |
|---:|---|---|---|---:|---:|---|---|
| 0 | `dyalith-core` | MIT | *(new carved modules: `dtype.rs, json.rs, iq2_lut.rs, abi_consts.rs` — cuts C1–C5)* | ~600* | 0* | *(none)* | — |
| 0 | `dyalith-hal-nvrm` | MIT | `nv_abi.rs, qmd_volta.rs, volta_dev.rs` | 4,368 | 7 | *(none)* | — |
| 0 | `dyalith-spec` | Apache-2.0 | *(new carved modules: `kv_layout.rs, expert_layout.rs, tokens.rs` — cuts C6–C10)* | ~300* | 0* | `dyalith-core` | — |
| 0 | `dyalith-formats` | Apache-2.0 | `safetensors.rs, gguf.rs` | 2,179 | 7 | `dyalith-core` | — |
| 1 | `dyalith-isa-sm70` | MIT | `sass_hmma.rs, sass_sm70.rs, gemm_sm70.rs, gemm_v3_sm70.rs, gemm_ns_sm70.rs, ternary_sm70.rs, gemv_ternary_sm70.rs, pack_sm70.rs, cubin_elf.rs, cubin_emit.rs, fp8_sm70.rs, mxfp4_sm70.rs, mla_sm70.rs, exact_moe_sm70.rs, iq2xxs_sm70.rs, ops_sm70.rs, audit_sass.rs` | 39,712 | 22 | `dyalith-core` | — |
| 1 | `dyalith-config` | Apache-2.0 | `maya_config.rs` (+ cuts C11 `default_brain_dir`, C12 `parse_focus_file_spec`) | 2,110 | 10 | `dyalith-core, dyalith-spec` | — |
| 1 | `dyalith-exact-moe` | Commercial | `exact_moe.rs` | 5,216 | 10 | `dyalith-core` | — |
| 2 | `dyalith-cpu` | Commercial | `cpu_moe_avx512.rs` | 7,056 | 5 | `dyalith-core, dyalith-exact-moe` | `dyalith-formats` |
| 2 | `dyalith-kv` | Commercial | `kv_store.rs` | 3,139 | 14 | `dyalith-core, dyalith-spec, dyalith-hal-nvrm` | — |
| 2 | `dyalith-brain` | Commercial / Ent | `brain_store.rs` | 2,828 | 9 | `dyalith-core, dyalith-spec, dyalith-config` | — |
| 2 | `dyalith-tokenizer` | Apache-2.0 | `ds4_tokenizer.rs, engram_norm_table.rs` | 3,426 | 7 | `dyalith-core, dyalith-spec, dyalith-formats` | — |
| 3 | `dyalith-sampling` | Commercial | `sampling.rs` | 4,904 | 13 | `dyalith-core, dyalith-spec, dyalith-formats, dyalith-config` | — |
| 3 | `dyalith-runtime` | Enterprise | `multi_volta.rs` (+ `pack_slot_to_hmma16_staging` ext fn) | 7,847 | 19 | `dyalith-core, dyalith-spec, dyalith-hal-nvrm, dyalith-formats, dyalith-isa-sm70, dyalith-exact-moe, dyalith-cpu` | — |
| 4 | `dyalith-engine` | Commercial / Ent | `ds4_engine.rs` (+ cut C13 `engram_par.rs`) | 26,594 | 17 | `dyalith-core, dyalith-spec, dyalith-hal-nvrm, dyalith-formats, dyalith-isa-sm70, dyalith-config, dyalith-exact-moe, dyalith-cpu, dyalith-kv, dyalith-brain, dyalith-tokenizer, dyalith-sampling, dyalith-runtime` | — |
| 5 | `dyalith-server` | Enterprise | `server.rs, webui.rs` | 3,321 | 10 | `dyalith-core, dyalith-hal-nvrm, dyalith-config, dyalith-brain, dyalith-engine` | `dyalith-tokenizer` |
| 5 | `dyalith-verify` | Pro / Internal | `ds4_bench.rs, ds4_layer0.rs` | 22,162 | 0 | `dyalith-core, dyalith-spec, dyalith-hal-nvrm, dyalith-formats, dyalith-isa-sm70, dyalith-config, dyalith-exact-moe, dyalith-cpu, dyalith-kv, dyalith-brain, dyalith-tokenizer, dyalith-sampling, dyalith-runtime, dyalith-engine, dyalith-server` | — |
| 6 | `dyalith-cli` | Root Facade (MIT C-ABI/Bin) | `src/lib.rs, src/main.rs` | 3,038 | 0 | `dyalith-core, dyalith-hal-nvrm, dyalith-isa-sm70, dyalith-config, dyalith-tokenizer, dyalith-engine, dyalith-server, dyalith-verify` *(optional pure C-ABI gate)* | — |

*\*The baseline totals above include the LOC carved from existing files (`137,900` total across all 38 baseline files). These cuts add no code and drop no code.*

```mermaid
flowchart BT
  subgraph L0["Layer 0 (Foundation)"]
    core["dyalith-core (MIT)"]
    hal["dyalith-hal-nvrm (MIT)"]
    spec["dyalith-spec (Apache-2.0)"]
    weights["dyalith-formats (Apache-2.0)"]
  end
  subgraph L1["Layer 1 (ISA / Config / Exact Math)"]
    isa["dyalith-isa-sm70 (MIT)"]
    cfg["dyalith-config (Apache-2.0)"]
    exmoe["dyalith-exact-moe (Comm)"]
  end
  subgraph L2["Layer 2 (Subsystems)"]
    cpumoe["dyalith-cpu (Comm)"]
    kv["dyalith-kv (Comm)"]
    brain["dyalith-brain (Comm/Ent)"]
    tok["dyalith-tokenizer (Apache-2.0)"]
  end
  subgraph L3["Layer 3 (Sampling / Multi-GPU)"]
    samp["dyalith-sampling (Comm)"]
    cluster["dyalith-runtime (Ent)"]
  end
  subgraph L4["Layer 4 (Orchestrator)"]
    eng["dyalith-engine (Comm/Ent)"]
  end
  subgraph L5["Layer 5 (API & Verify)"]
    srv["dyalith-server (Ent)"]
    ver["dyalith-verify (Pro)"]
  end
  root["dyalith-cli / dyalith (bin + staticlib C-ABI)"]

  spec --> core
  weights --> core
  isa --> core
  cfg --> core & spec
  exmoe --> core
  cpumoe --> core & exmoe
  cpumoe -.dev.-> weights
  kv --> core & spec & hal
  brain --> core & spec & cfg
  tok --> core & spec & weights
  samp --> core & spec & weights & cfg
  cluster --> core & spec & hal & weights & isa & exmoe & cpumoe
  eng --> kv & brain & tok & samp & cluster & cfg & isa & hal
  srv --> core & hal & cfg & brain & eng
  srv -.dev.-> tok
  ver --> eng & srv
  root --> isa & hal & cfg & tok & eng & srv & ver
```

### Phase 1 Builder Checks

1. **Test-count gate:** Use `cargo test --workspace` and make sure all `150` tests succeed. Monitor `dyalith-cpu` (`dyalith-formats` in `[dev-dependencies]`) and `dyalith-server` (`dyalith-tokenizer` in `[dev-dependencies]`).
2. **Release configuration:** Keep `[profile.release] opt-level = 3; lto = true; codegen-units = 1` in the **workspace root** `Cargo.toml`. Cargo ignores release settings in member crates.
3. **Zero external crates:** Each member `Cargo.toml` uses only path dependencies (`dyalith-core = { path = "../dyalith-core" }` and sibling crates) through `[workspace.dependencies]`.
4. **C-ABI check:** Compile with `cargo build --release -p dyalith-cli` and use `nm -D target/release/libvolta_tc_nocuda.a | grep -E "volta_tc_|volta_dev_"`. Make sure the library exports all 10 `extern "C"` symbols from `include/volta_tc_nocuda.h` with unchanged names and signatures.
5. **Brand and compatibility rule:** All workspace crates and the single CLI binary use the **Dyalith** brand (`dyalith-*` crates, `dyalith-cli`, `target/release/dyalith`). Keep `VOLTA_*` environment variables, `VTBRN001`/`VTKV0001` binary magics, and `[lib] name = "volta_tc_nocuda"` unchanged. Also keep all 10 `volta_tc_*`/`volta_dev_*` C-ABI symbols unchanged.
6. **Environment variables footprint:** The codebase reads `81` unique `std::env::var` and `var_os` keys (mostly `VOLTA_*`, plus `HOME` and `XOLOTL_STEER` at `ds4_engine.rs:20674`). Keep `VOLTA_*` environment variables and `VTBRN001`/`VTKV0001` binary magics unchanged. Keep all 10 `volta_tc_*`/`volta_dev_*` C-ABI exports 100% unchanged for compatibility. Consolidate these keys into a typed `EngineEnv` or `Config` struct in Phase 3.

---

## 3. Hardcoded `z8` / `PG500` / `V100` / `4-GPU` / `DeepSeek-V4.1` Assumption Audit

Severity legend: **CRITICAL** breaks or corrupts non-`z8` or non-DS4 hardware. **HIGH** causes incorrect sizing, bad pinning, or silent speed loss on other hosts. **MODERATE** causes incorrect defaults, stale branding, or misleading telemetry and paths. **LOW** covers cosmetic items, test fixtures, or `contrib/` scripts.

| Sev | Category | Location (`file:line`) | Current Hardcoded Value | Commercial Remediation Target |
|---|---|---|---|---|
| **CRITICAL** | CPU/NUMA topology | `cpu_moe_avx512.rs:5163-5208` | Hardcodes `has_dual_numa = avail >= 96` and physical cores `0..48` without `{2,4,26,28}` and `{1,3,25,27}`. Sets `worker_node = if cpu >= 24 { 1 } else { 0 }` and `active_numa: [AtomicUsize; 2]`. | Add `TopologyDiscovery` to read `/sys/devices/system/node/node*/cpulist` and `thread_siblings_list`. Use dynamic `N` NUMA nodes on 1-socket and 4/8-CCD EPYC hosts. Also include `<96t` and `>96t` systems. |
| **CRITICAL** | CPU worker pinning | `cpu_moe_avx512.rs:4027-4048` | Hardcodes `phys_est = if avail >= 48 { avail / 2 } else { avail }`. Uses `base = match gpu_minor { 0=>6, 1=>15, 2=>30, 3=>39, _=>... }`. | Select physical cores dynamically for the actual `sysfs` NUMA node of each GPU through `TopologyDiscovery`. |
| **CRITICAL** | GPU/Promo affinity | `multi_volta.rs:6449-6505` | Sets `base_cpu = if gpu_minor < 2 { 2+gpu_minor*2 } else { 26+(gpu_minor-2)*2 }`. `pin_thread_for_gpu_promo` bails if `n_cpus < 96` and hardcodes `{1, 3, 25, 27}`. | Derive driver and promo core reservations from `TopologyDiscovery::reserve_rank_cores(gpu_bdf)`. |
| **CRITICAL** | GPU arch gate and table | `volta_dev.rs:523-563, 744-749` | Hardcodes Volta GV100 PCI device IDs (`0x1DB1..0x1DF6, 0x1D81`). Fixes `sm_perf_weight()` to `138/153/160` and `numa_node()` fallback `if self.minor >= 2 { 1 } else { 0 }`. Rejects non-Volta GPUs. | Move the PCI ID table and SM clock/count weights into `dyalith-hal-nvrm` and a per-arch `IsaBackend` registry. Query the actual `sysfs` NUMA node. Never hardcode `minor >= 2 => node 1`. |
| **CRITICAL** | Raw Linux syscalls | `multi_volta.rs:153-181, 789-816, 4394-4406; multi_volta.rs:6451, 6483` | Hardcodes x86_64 numbers `SYS_MBIND = 237`, `MADV_HUGEPAGE = 14`, and `SYS_SCHED_SETAFFINITY = 203`. | Gate behind `#[cfg(all(target_os = "linux", target_arch = "x86_64"))]`. Centralize in `dyalith-hal-nvrm::sys_linux` or `dyalith-runtime::numa` with `aarch64` syscall numbers (`235`, `122`). |
| **HIGH** | Model dims in CPU MoE | `cpu_moe_avx512.rs:27-28` | `CPU_MOE_HIDDEN = 5120`, `CPU_MOE_INTER = 2304`. | Parameterize through the `ModelArchitecture` descriptor (`hidden_dim`, `moe_inter_dim`). |
| **HIGH** | Model dims in Engine | `ds4_engine.rs:180-194` | `HIDDEN_DIM=5120, MOE_INTER=2304, Q_LORA_RANK=1280, O_LORA_RANK=1024, O_GROUPS=8, N_HEADS=64, N_INDEX_HEADS=32, N_ROUTED_EXPERTS=384, TOP_K=6, DSPARK_EXPERTS=128, DSPARK_TOP_K=3, DSPARK_BLOCK=5, DSPARK_MARKOV_RANK=256, HC_MULT=4, VOCAB_SIZE=129280`. | Replace module constants with `ModelArchitecture` or `Ds4ArchConfig` loaded from HuggingFace `config.json` and GGUF metadata. |
| **HIGH** | Model dims in Spec/KV | `kv_store.rs:34-61; multi_volta.rs:94-106; mxfp4_sm70.rs:4964-4969` | `NUM_BACKBONE_LAYERS=40, NUM_MTP_LAYERS=3, HEAD_DIM=512, INDEX_HEAD_DIM=128, KV_SOURCE_RATIOS=[2,2,2,1], INDEX_SOURCE_LAYERS=[2,8,14,20,24,28,32,36], EXP_W1_BYTES, EXP_Q2_*`. | Parameterize `KvLayout` and `ExpertLayout` structs from `ModelArchitecture`. Keep `DS4_FLASH_SPEC` as the default configuration. |
| **HIGH** | Engram RAM and arena sizing | `maya_config.rs:29-30, 1418-1449` | `ENGRAM_RAM_GIB = 189.17` and `MAYA_IQ2_ENGRAM_RAM_GIB = 150.22`. Hardcodes byte estimates (`15_500_000, 156_000_000, 129_280 * 5120 * 2, 114 * mib + 496 * mib / tp`). | Calculate sizes from loaded shard metadata (`SafeTensorsSet` or `GgufSet` byte sizes) and `ModelArchitecture`. |
| **HIGH** | Cost model locked to `z8` | `multi_volta.rs:7235-7345` | `ColdCoopZ8CostModel::z8_volta_xeon()` hardcodes `pcie_h2d_gb_s_per_gpu = 12.3`, `ddr4_gb_s_per_socket = 50.0`, and `block_bytes_per_gpu = 4_538_368.0 / 18.0`. | Rename to `ColdCoopCostModel`. Auto-calibrate at startup with a fast PCIe H2D and RAM STREAM micro-test plus per-hardware-class defaults. |
| **HIGH** | DSpark schedule | `maya_config.rs:1374-1376` | Hardcodes `[96, 64, 32]` (default MXFP4) and `[128, 128, 128]` (IQ2). | Derive from `ModelArchitecture::mtp_layers` and `vram_budget`. Make it configurable through TOML/JSON config (`dspark_vram_experts`). |
| **HIGH** | Hardcoded SM count | `gemm_ns_sm70.rs:19` | `STREAMK_NUM_CTAS = 160` (`2 CTAs/SM × 80 SMs on V100 / V100S`). | Derive from `GpuCapabilities::sm_count * ctas_per_sm` through `IsaBackend`. |
| **HIGH** | GV100 SMEM limit | `audit_sass.rs:103` | Hardcodes `98_304` (96 KiB SMEM limit). | Parameterize `AuditLimits { max_smem_bytes, reserved_top_gprs, max_regs, max_barriers }` per `sm_XX` target. |
| **HIGH** | Host RAM fallback | `maya_config.rs:1300` | On `/proc/meminfo` read failure, gives fake `HostRamInfo { total_gib: 629.0, available_gib: 600.0, ... }`. | Output `Result<HostRamInfo, String>` or conservative `0.0` with an error warning. Never report fake `629 GiB` RAM silently. |
| **HIGH** | Vendor filter in OS audit | `ds4_engine.rs:1009; ds4_engine.rs:25450` | Filters only `vendor == "0x10de"` and `class.starts_with("0x03")`. | Send discovery through `TopologyDiscovery` to work with future backends and non-display accelerator cards (`0x030200`) cleanly. |
| **MODERATE** | Hardcoded model paths | `maya_config.rs:358-365` | `"/mnt/raid0/models/DeepSeek-V4.1-Flash-1214"`, fallback `"/mnt/4tb/maya-models/DeepSeek-V4.1-Flash-1214"`. | Make `--model` or `model_dir` necessary in config (with XDG/env discovery). Never check `/mnt/raid0` or `/mnt/4tb` silently. |
| **MODERATE** | Default GPU selection | `maya_config.rs:576` | `gpus: vec![0, 1, 2, 3]`. | Auto-enumerate all compatible GPUs from `TopologyDiscovery` by default. |
| **MODERATE** | Brain dir brand path | `brain_store.rs:222` | `$HOME/.local/share/volta-tc-nocuda/brains`. | Use `XDG_DATA_HOME/dyalith/brains` with legacy fallback migration for existing users. |
| **MODERATE** | Model ID strings | `server.rs:44; brain_store.rs:333; ds4_bench.rs:5626, 5674` | `const MODEL_ID = "DeepSeek-V4.1-Flash-1214"`. | Derive dynamically from loaded model metadata or config `served_model_name`. |
| **MODERATE** | Telemetry through subprocess | `ds4_engine.rs:19069-19105` | Shells out to `nvidia-smi`. Falls back to `vram_total_mib = 32768` and `power_limit_w = 250.0`. | Add native RM telemetry IOCTL through `GpuHal::telemetry()`. Remove the external binary dependency and report accurate hardware limits. |
| **MODERATE** | WebUI branding and placeholders | `webui.rs:17, 164, 166, 173, 282, 302, 469, 574, 891` | Hardcodes `"Volta-TC-NoCUDA"` and `"DeepSeek-V4.1-Flash-1214"`. Also hardcodes `"4× Volta"` and `"/mnt/raid0/models/refusal-directions/..."`. | Display product branding and GPU count dynamically from `GET /api/config` and `GET /api/metrics`. Also get the served model ID and placeholder paths from those endpoints. |
| **MODERATE** | Default listen address | `maya_config.rs:26, 578` | `DEFAULT_PORT = 8091`, `host = "127.0.0.1"`. | Keep `127.0.0.1:8091` as a safe default and document it in the commercial config schema. |
| **LOW** | Hardcoded test fixtures | `maya_config.rs:1763, 1783-2087; ds4_engine.rs:26162-26170, 26338, 26529; ds4_bench.rs:6583-6584, 6690, 13226-19581; server.rs:1871, 2006, 2022, 2062` | Hardcodes `629.0` GiB RAM and `z8` slot assertions (`>= 6,300`). Also embeds `/mnt/raid0/...` paths and `ssh z8 'nvidia-smi...'`. | Tag machine-bound slot-count assertions clearly as baseline hardware tests (`ref_4x32g_629g`). Keep pure unit tests hardware-neutral. |
| **LOW** | `contrib/` ops artifacts | `contrib/maya-preset-4x-v100.json:2-3, 26; contrib/volta-tc-server.service:12-13; contrib/z8_perf_governor.rs; contrib/z8-volta-tune.sh` | Hardcodes `/mnt/raid0/...` and `gpus: [0,1,2,3]`. Also embeds `MemoryLow=120G`, `MemoryMax=560G`, and `z8` governor/tuning scripts. | Move to `contrib/profiles/reference-4x-v100-dual-xeon/`. Ship a generic templated systemd unit and config generator. |

---

## 4. Historical Open-Core Boundary Draft (Superseded by Unified MITNC-1.0)

> **Current License:** All workspace crates (`19` crates, including `dyalith-shield` and `dyatop`) are now published together under the single **MIT + NO CLAUDE License (MITNC-1.0)** in [`LICENSE`](LICENSE). The DAG layering below remains enforced structurally so lower-layer hardware crates (`dyalith-core`, `dyalith-hal-nvrm`, `dyalith-isa-sm70`) remain model-agnostic and standalone.

Strict licensing rule: **Dependency arrows point ONLY from higher-restriction tiers down to lower-restriction tiers.** MIT crates NEVER use Apache-2.0, Commercial, or Enterprise crates. The Section 2 DAG confirms this rule: `dyalith-core` has zero dependencies, `dyalith-hal-nvrm` has zero dependencies, and `dyalith-isa-sm70` uses `dyalith-core` only.

| Tier | License | Workspace Crates | Value Proposition & Commercial Gate |
|---|---|---|---|
| **Open-Source PoC (`sm_70`)** | **MIT** | `dyalith-core, dyalith-hal-nvrm, dyalith-isa-sm70` (+ optional C-ABI `staticlib` of `libvolta_tc_nocuda.a`) | Public proof-of-concept and adoption funnel. Includes bare-metal Linux driver client, native 128-bit Volta `sm_70` SASS assembler, and FP16/Ternary/FP8/MXFP4/IQ2_XXS/MLA kernels. Also includes zero-`ptxas` ELF64 `.cubin` generator and static `audit-sass` verifier. Zero model or server lock-in. |
| **Open SDK / Interop** | **Apache-2.0** | `dyalith-spec, dyalith-formats, dyalith-config, dyalith-tokenizer` | Model-format interop: SafeTensors, GGUF, and JSON config. Also includes BPE tokenizer, Engram tables, and memory-layout contract. Ecosystem contributors can add new open model specs (Qwen/Llama-MoE) and loaders cleanly. |
| **Commercial Runtime** | **Commercial SDK** (source-available/proprietary license) | `dyalith-exact-moe, dyalith-cpu, dyalith-kv, dyalith-sampling, dyalith-engine` | Core performance IP: bit-exact associative `CPU == GPU` `HMMA.884` + `AVX-512 VNNI` MoE. Adds `TurboQuant` 4M–10M O(1)-VRAM KV and official FP4 KV. Adds zero-bias vocab-shard Top-64 exact sampling, speculative `DSpark` tree verifier, and continuous batching. Future sibling ISA backends (`dyalith-isa-sm75, dyalith-isa-sm89, dyalith-isa-sm90a, dyalith-isa-sm100a, dyalith-isa-sm120a`) slot in here commercially. |
| **Enterprise Edition** | **Enterprise License** | `dyalith-runtime, dyalith-brain, dyalith-server` *(+ future multi-node HA, RBAC, audit logs)* | Production multi-GPU and multi-socket scale-out. Includes NUMA hugepage pools, SLRU with preemptible staging ring, and GPU-resident zero-NCCL AllReduce. Adds cooperative CPU+GPU partition controller and SHA-256 portable `.brain` KV containers. Also includes OpenAI/SSE server and DSML tool streaming. Adds WebUI plus graceful checkpoint and reload. |
| **Internal / Pro Tooling** | **Pro / Eval** | `dyalith-verify` | Full silicon verification and regression suite (`PR #2`..`#39`). Includes P2P bandwidth checks and benchmark JSON/Markdown exporter. |

**Boundary Check:**
- Moving `EXP_Q2_*` (C9) out of `mxfp4_sm70.rs` and `VOCAB_SHARD_*` (C4) into `dyalith-core` keeps the MIT PoC standalone. It compiles through `cargo build -p dyalith-core -p dyalith-hal-nvrm -p dyalith-isa-sm70` with **zero** Commercial or Enterprise source trees.
- Future **Commercial Licensing Partition:** `dyalith-isa-sm70` is pure MIT and model-agnostic. Isolated commercial repositories or submodules can ship `dyalith-engine, dyalith-runtime, dyalith-server` and `dyalith-isa-sm75/sm89/sm90a/sm100a/sm120a` with zero circularity.

---

## 5. Zero-Overhead Static Trait Seams (Phase 3 Plan)

All hot-path calls MUST use **monomorphized generics (`<H: GpuHal, B: IsaBackend, M: ModelArchitecture>`)**. Use **ZERO `dyn Trait`**, **ZERO heap boxing**, and **ZERO virtual calls** in decode loops. Existing `sm_70` code keeps exact byte-for-byte SASS emission and pushbuffer replay timings.

### 5.1 `GpuHal` (in `dyalith-hal-nvrm` — grounded in `VoltaDevice`, `volta_dev.rs:1116-2984`)

This trait lets callers replace stock R580 RM/UVM (`nvidia.ko`), open-source `nvidia_rs.ko`, a mock CPU test harness, or future `amdgpu`/KFD backends. `dyalith-kv`, `dyalith-runtime`, and `dyalith-engine` stay unchanged.

```rust
pub trait GpuHal: Send + 'static {
    type BufId: Copy + Eq + Send;
    type PeerVram: Copy + Send;
    type PeerSysmem: Copy + Send;

    fn card_info(&self) -> &CardInfo;
    fn alloc_vram(&mut self, bytes: usize) -> Result<Self::BufId, String>;
    fn alloc_sysmem(&mut self, bytes: usize) -> Result<Self::BufId, String>;
    fn buf_va(&self, id: Self::BufId) -> u64;
    fn buf_size(&self, id: Self::BufId) -> usize;
    fn sysmem_slice(&self, id: Self::BufId) -> &[u8];
    fn sysmem_slice_mut(&mut self, id: Self::BufId) -> &mut [u8];

    // Dual Copy Engine DMA (mirrors volta_dev.rs:1831-2031)
    fn has_dual_ce(&self) -> bool;
    fn dma_copy(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> Result<(), String>;
    fn dma_copy_async(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32;
    fn dma_copy_async_ch2(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32;
    fn dma_copy_batch_async(&mut self, transfers: &[(u64, u64, usize)]) -> u32;
    fn dma_wait(&self, seq: u32) -> Result<(), String>;
    fn dma2_wait(&self, seq: u32) -> Result<(), String>;
    fn dma_is_done(&self, seq: u32) -> bool;

    // P2P & zero-copy external mapping (mirrors volta_dev.rs:1127-1310)
    fn peer_export_vram(&self, id: Self::BufId) -> Self::PeerVram;
    fn peer_export_sysmem(&self, id: Self::BufId) -> Self::PeerSysmem;
    fn map_peer_vram(&mut self, peer: Self::PeerVram) -> Result<u64, String>;
    fn map_peer_sysmem(&mut self, peer: Self::PeerSysmem) -> Result<u64, String>;

    // Compute dispatch + pushbuffer replay (mirrors volta_dev.rs:2046-2984)
    fn launch_steps_fast_async(&mut self, steps: &[BatchStep<'_>]) -> u32;
    fn launch_steps_fast(&mut self, steps: &[BatchStep<'_>]) -> Result<(), String>;
    fn compute_wait(&self, seq: u32) -> Result<(), String>;
    fn set_replay_mode(&mut self, replay_enabled: bool, dependent_qmd_enabled: bool);
    fn telemetry(&self) -> Result<GpuHwTelemetry, String>; // replaces nvidia-smi subprocess
}
```

### 5.2 `IsaBackend` (in `dyalith-core` — implemented by `dyalith-isa-sm70`, future `dyalith-isa-sm75`, `dyalith-isa-sm89`, `dyalith-isa-sm90a`, `dyalith-isa-sm100a`, `dyalith-isa-sm120a`)

Removes hardcoded `sm_70` `QmdV02_02`, `96 KiB` SMEM, and `80` SMs across `multi_volta.rs` and `ds4_engine.rs`. Also removes hardcoded `GeneratedKernel` emitter calls.

```rust
pub struct ArchCaps {
    pub sm_major: u8,
    pub sm_minor: u8,
    pub sm_count: u32,
    pub max_smem_bytes: u32,
    pub max_regs_per_thread: u32,
    pub reserved_top_gprs: u32, // 2 on sm_70 ITS; 0/2 per ISA spec
    pub max_barriers: u32,
    pub supports_bf16_tc: bool, // false on sm_70, true on sm_80+
    pub supports_fp8_tc: bool,  // false on sm_70/80, true on sm_89+
    pub supports_fp4_tc: bool,  // true on sm_120+
    pub supports_cp_async: bool,
    pub supports_tma: bool,
}

pub trait IsaBackend: Send + Sync + 'static {
    const CAPS: ArchCaps;
    type KernelBlob: Send + Sync;

    fn arch_tag(&self) -> &'static str; // e.g., "sm_70", "sm_80", "sm_90", "sm_120"
    fn emit_kernel_bank(&self) -> KernelBankSpec<Self::KernelBlob>;
    fn audit_kernel(&self, k: &Self::KernelBlob) -> Result<KernelAuditStats, Vec<String>>;
    fn build_cubin(&self, kernels: &[(&Self::KernelBlob, &[CubinParam])]) -> Vec<u8>;
    fn streamk_default_ctas(&self, sm_count: u32) -> u32 { sm_count * 2 } // replaces STREAMK_NUM_CTAS=160
}
```

### 5.3 `ModelArchitecture` (in `dyalith-spec` — prepared for `DeepSeek-V4.1-Flash`, Qwen-MoE, Llama-MoE)

Replaces hardcoded constants (`HIDDEN_DIM, MOE_INTER, NUM_BACKBONE_LAYERS, KV_SOURCE_LAYERS, DSPARK_*, VOCAB_SIZE, ENGRAM_RAM_GIB`) across `ds4_engine.rs, kv_store.rs, maya_config.rs, cpu_moe_avx512.rs, server.rs`.

```rust
pub trait ModelArchitecture: Send + Sync + 'static {
    fn model_family(&self) -> &'static str;         // e.g., "deepseek-v4-flash", "qwen3-moe", "llama4-moe"
    fn num_layers(&self) -> usize;
    fn num_mtp_layers(&self) -> usize;
    fn hidden_dim(&self) -> usize;
    fn moe_inter_dim(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn n_heads(&self) -> usize;
    fn head_dim(&self) -> usize;
    fn n_routed_experts(&self) -> usize;
    fn top_k(&self) -> usize;
    fn kv_layout(&self) -> KvArchLayout;            // sliding window + shared compressed banks or GQA/MLA
    fn expert_layout(&self, tp: usize) -> ExpertLayoutSpec;
    fn special_tokens(&self) -> SpecialTokenIds;    // bos/eos/eot/think_start/think_end/tool tags
    fn has_engram(&self) -> bool;
    fn has_hyper_connections(&self) -> bool;        // HC_MULT=4 Sinkhorn on DS4, 1 on Llama/Qwen
    fn tensor_name_map(&self) -> &dyn TensorNameMap; // cold-path weight loading only (never decode hot path)
}
```

### 5.4 `ExpertCachePolicy` (in `dyalith-runtime` — grounded in `LruExpertTable`, `multi_volta.rs:1975-2675`)

Lets Enterprise customers connect SLRU, LFU-TinyLFU, pinned-tenant, or static-EP policies without changes to `VramExpertPool` or `RankCtx`.

```rust
pub trait ExpertCachePolicy: Send {
    fn capacity(&self) -> usize;
    fn active_capacity(&self) -> usize;
    fn resident_count(&self) -> usize;
    fn lookup_resident(&self, layer: u16, expert: u16) -> Option<u32>;
    fn admit_prewarm(&mut self, layer: u16, expert: u16, protect: bool, prior_count: u16);
    fn resolve_step(
        &mut self,
        layer: u16,
        experts: &[u16],
        epoch: u64,
        out_slots: &mut [u32],
        out_cpu_fallback: &mut Vec<u16>,
        out_promos: &mut Vec<(ExpertKey, u32)>,
    );
    fn commit_promo(&mut self, key: ExpertKey, slot: u32);
    fn borrow_tail_slots(&mut self, n_borrow: usize) -> (usize, usize);
    fn release_tail_slots(&mut self);
    fn stats(&self) -> ExpertCacheStats;
}
```

### 5.5 `TopologyDiscovery` (in `dyalith-hal-nvrm` — replaces hardcoded `z8` / `minor >= 2` / `avail >= 96`)

```rust
pub struct NumaNodeInfo {
    pub node_id: usize,
    pub phys_cores: Vec<usize>,
    pub mem_total_bytes: u64,
    pub gpu_indices: Vec<usize>,
}

pub struct GpuLinkEdge {
    pub src_gpu: usize,
    pub dst_gpu: usize,
    pub same_numa: bool,
    pub p2p_bar1_ok: bool,
    pub nvlink_ok: bool,
    pub est_bw_gb_s: f64,
}

pub trait TopologyDiscovery: Send + Sync {
    fn discover(&self) -> Result<SystemTopology, String>; // enumerates /sys/bus/pci + /sys/devices/system/node
    fn reserve_rank_cores(&self, topo: &SystemTopology, gpu_idx: usize, async_pack: bool) -> RankCorePlan;
    fn cpu_moe_worker_cores(&self, topo: &SystemTopology, reserved: &[usize]) -> Vec<(usize, usize)>; // (cpu_id, numa_node)
    fn bind_thread_to_core(&self, cpu_id: usize) -> Result<(), String>;
    fn bind_region_to_numa(&self, ptr: *mut u8, len: usize, numa_node: usize) -> Result<(), String>;
}
```

---

## 6. Phase 2 Large-Module Decomposition Map

The audit checked all line ranges against the baseline monolith `src/` layout. Decomposition happens **in each crate** (`src/<submod>.rs`) with zero API breaks.

### 6.1 `ds4_engine.rs` (`26,594` LOC) → `crates/dyalith-engine/src/`

| Proposed Submodule | Current Line Range | Approx LOC | Contents |
|---|---|---:|---|
| `mod.rs` | `1-175` | ~175 | Crate docs, re-exports, `compute_expert_ranges` |
| `constants.rs` | `176-238` | ~63 | `HIDDEN_DIM`..`GIANT_SLOT_PROTECTION_TOKENS` (replaced by `ModelArchitecture` in Phase 3) |
| `planners.rs` | `239-954` | ~716 | `choose_topk512_slices`, `resolve_adaptive_dspark_limits`, `resolve_prefill_2bit_schedule*`, `plan_tail_borrowed_prefill`, `resolve_ced_prefill_bounds`, `plan_warm_delta_cpu_pcie_split`, `plan_sharded_indexer_batch`, `plan_wayb_indexer_batch_cm`, `DecodeJitterStats` |
| `os_audit.rs` | `955-1128` | ~174 | `PcieGpuAudit`, `OsApplianceAudit` (read-only `/proc` and `/sys` plus PCIe DevCtl check) |
| `spec_tree.rs` | `1129-1414` | ~286 | `SpecTreeMeta`, `merge_tree_compressed_topk` |
| `weight_loader.rs` | `1415-2843` | ~1,429 | `load_bf16_rows`, `load_fp8_rows`, `load_fp8_cols`, `select_hot_dspark_local_experts`, Q2 DSpark cache (`compute_q2_dspark_cache_key`, `encode_q2_dspark_cache`, `decode_q2_dspark_cache_verified`, `save_q2_dspark_cache_atomic`), `load_block_weights`, `load_dspark_mtp` |
| `scratch.rs` | `2844-3391` | ~548 | `ScratchGpu`, `PrefillBufGpu` (`from_borrowed_slabs*`, VA accessors) |
| `engram_par.rs` | *(cut C13 from `ds4_tokenizer.rs:1844-1888`)* | ~50 | `lookup_engram_embed_f16_parallel` |
| `rank_ctx/mod.rs` | `3392-5204` | ~1,813 | `RankCtx` struct + `init`, promo polling/draining, `preemptible staging`, `tq_flush_pending_ingest` |
| `rank_ctx/collectives.rs` | `5205-5793` | ~589 | `ar_sum*`, `run_p2p_bf16_ar`, `append_gpu_ar_*`, `run_a1_ar_inplace`, `run_phase_c_ar_inplace`, ablation & focus steering helpers |
| `rank_ctx/kv_brain.rs` | `5794-6769` | ~976 | Compact window upload/download, `rollback_kv_to`, window anchors, prefill checkpoints, slot checkpoint/selection/clear, `export_slot_to_brain`, `import_brain_into_slot` |
| `rank_ctx/dispatch.rs` | `6770-7712` | ~943 | `sys_ctrl` helpers, `Split-K` planners, `push_fp8*`, `push_bf16*`, `push_hc_mixes_*`, `push_kv_scatter_ring*`, `push_rms_*`, `push_rope*`, `push_mla_attn`, `push_topk512_*`, `prepare_rope_positions*` |
| `rank_ctx/block_fwd.rs` | `7713-11631` | ~3,919 | `run_cont_batch_attn_kv_and_mla`, `restore_cont_slot_r2_state`, `run_block`, `run_block_inner` (decode/continuous-batch layer execution. Can divide more into `block_attn.rs` and `block_moe.rs`.) |
| `rank_ctx/tq_gather.rs` | `11632-12996` | ~1,365 | `tq_ingest_new_slots`, `tq_index_and_gather*` |
| `rank_ctx/prefill.rs` | `12997-16527` | ~3,531 | `push_iq2_hmma`, `push_mxfp4_hmma`, `push_reconstruct_2bit_expert`, `run_2bit_direct_prefill_chunks`, `forward_prefill_superchunk*`, `validate_prefill_buf_bounds`, `pf_a1_chunk_m` |
| `rank_ctx/backbone_dspark.rs` | `16528-18860` | ~2,333 | `forward_backbone*`, `run_backbone_to_head_logits`, `dspark_seed_batch*`, `dspark_draft*`, `eval_dspark_markov_dist_all_ranks`, `commit_tree_state`, `rollback_comp_states*`, `sync_stop_flag` |
| `types.rs` | `18861-19604` | ~744 | `ChatMessage`, `PromptInput`, `GenerateRequest`, `BrainIngest*`, `GenerateStats`, `StreamEvent`, `GpuTelemetry`, `probe_gpu_telemetry`, `RecentRequestEntry`, `StateCheckpointReport`, `StateRestoreReport`, `EngineMetricsSnapshot` |
| `cont_batch.rs` | `19605-20509` | ~905 | `ContBatchSlotSlice`, `ContBatchAttnSpec`, `ContBatchPlanner`, `ContBatchCounters`, `ContBatchShared`, `KvRewindPlan`, `select_slot_for_prompt_*`, `is_fatal_gpu_error` |
| `engine.rs` | `20510-25162` | ~4,653 | `Ds4Engine` (`start`, `reload`, `generate_stream`, `generate_blocking`, `list/save/load/reset/ingest_brain`, `checkpoint_state_*`, `restore_state_from_dir`, `shutdown`, `run_cont_batch_session_on_rank` at `24547`) |
| `cli_compat.rs` | `25163-25385` | ~223 | `Ds4RunConfig`, `preload_engram_shards_to_ram`, `run_ds4_generate` |
| `tests.rs` | `25386-26594` | ~1,209 | All `17` unit tests |

### 6.2 `ds4_bench.rs` (`20,713` LOC) → `crates/dyalith-verify/src/`

| Proposed Submodule | Current Line Range | Approx LOC | Public Entrypoints |
|---|---|---:|---|
| `mod.rs` + `core_suites.rs` | `1-1713` | ~1,713 | `run_ds4_suite` (`721`), `run_mla_ops_suite` (`1526`) |
| `pr02_06.rs` | `1714-5584` | ~3,871 | `run_pr2_verify` (`1714`), `run_pr4_verify` (`2065`), PR #23 `HMMA.884` test (`4728`), `run_pr6_prof` (`5184`) |
| `export_and_pr07.rs` | `5585-7532` | ~1,948 | `run_ds4_bench_export` (`5585`), `run_pr7_numa_bench` (`5693`), `run_pr7_live_bench` (`5955`), `run_pr7_iq2_verify` (`6055`), `run_p2p_probe` (`6684`) |
| `pr24_26.rs` | `7533-11977` | ~4,445 | `run_pr24_cpu_bench` (`7533`), `run_pr24_verify` (`7720`), `run_pr25_diag` (`8921`), `run_pr25_verify` (`9530`), `run_pr26_xray` (`10473`) |
| `pr27_31.rs` | `11978-14700` | ~2,723 | `run_pr27_verify` (`11978`), `run_pr28_verify` (`13013`), `run_pr29_verify` (`13347`), `run_pr30_verify` (`13728`), `run_pr31_verify` (`14286`) |
| `pr32_35.rs` | `14701-17664` | ~2,964 | `run_pr32_verify` (`14701`), `run_pr33_verify` (`15142`), `run_pr34_verify` (`15841`), `run_pr35_verify` (`16446`) |
| `pr36_39.rs` | `17665-20713` | ~3,049 | `run_pr36_verify` (`17665`), `run_pr37_verify` (`18590`), `run_pr38_verify` (`19352`), `run_pr39_verify` (`20123`) |
| `layer0.rs` | *(existing `ds4_layer0.rs`)* | `1,449` | `run_layer0_verify` (`ds4_layer0.rs:354`) |

*(Zero `#[test]` functions live in `ds4_bench.rs` or `ds4_layer0.rs`. All are CLI silicon-gate runners.)*

### 6.3 `ops_sm70.rs` (`10,045` LOC) → `crates/dyalith-isa-sm70/src/ops/`

| Proposed Submodule | Current Line Range | Approx LOC | Kernels Emitted |
|---|---|---:|---|
| `mod.rs` | `1-43` | ~43 | Shared imports & re-exports |
| `norm_rope_gemv.rs` | `44-708` | ~665 | `emit_rmsnorm_*`, `emit_rope_inplace_f16_sm70`, `emit_q_f32_to_f16_rope_sm70`, `emit_bf16_gemv_sm70` |
| `elementwise_hc_basic.rs` | `709-1664` | ~956 | `emit_hc_pre_f32_sm70`, `emit_hc_post_*`, `emit_f32_to_f16_sm70`, `emit_f32_scaled_to_f16_sm70`, `emit_f32_add_inplace_sm70`, `emit_swiglu_clamp_*`, `emit_hc_mixes_f32_sm70` |
| `routing_indexer_engram.rs` | `1665-2801` | ~1,137 | `emit_moe_gate_topk_sm70`, `emit_indexer_score_sm70`, `emit_compress_pool2_sm70`, `emit_engram_gate_add_sm70`, `emit_argmax_rows_f32_sm70`, `emit_markov_gemv_top2_sm70` |
| `hc_sinkhorn.rs` | `2802-4136` | ~1,335 | `emit_hc_mixes_proj*` (`_m6`, `_wide`, `_s32`, `_m6_s32`), `emit_hc_mixes_sinkhorn*` |
| `kv_mem_ops.rs` | `4137-4696` | ~560 | `emit_kv_scatter_ring_sm70`, `emit_moe_reduce_add_*`, `emit_copy_*`, `emit_gather_rows_f16_sm70`, `emit_scatter_add_weighted_f32_sm70`, `emit_block_max_64_f32_sm70` |
| `bf16_hmma_splitk.rs` | `4697-5882` | ~1,186 | `emit_bf16_hmma_64x64x32_sm70`, `emit_f32_to_bf16_pack_sm70`, `emit_bf16_to_f32_unpack_sm70`, `emit_bf16_broadcast_hc4_sm70`, `emit_splitk_reduce_*`, `emit_bf16_hmma_16x32x64_sm70` |
| `p2p_fused.rs` | `5883-7680` | ~1,798 | `emit_p2p_bf16_{push,reduce}_sm70`, `emit_hc_pre_rmsnorm_f16*`, `emit_splitk_reduce_rmsnorm_f16*`, `emit_splitk_rms_kv_rope_ring_sm70`, `emit_splitk_reduce_gate_topk_sm70`, `emit_splitk_reduce_swiglu_f16_sm70` |
| `topk_vocab_fp4.rs` | `7681-9004` | ~1,324 | `emit_topk512_f32_rows_sm70`, `emit_vocab_shard_topk64_lse_sm70` *(constants moved to `dyalith-core::abi_consts`)*, `emit_fp16_to_fp4_e4m3_kv_sm70`, `emit_fp16_to_mxfp4_ik_sm70` |
| `route_ar_sync.rs` | `9005-9969` | ~965 | `emit_gpu_route_pack_{exact,iq2}_sm70`, `emit_gpu_ar_f32_reduce4_sm70`, `emit_globaltimer_stamp_sm70`, `emit_gpu_ar_sem_poll_sm70` |
| `tests.rs` | `9970-10045` | ~76 | `1` unit test |

### 6.4 `multi_volta.rs` (`7,847` LOC) → `crates/dyalith-runtime/src/`

| Proposed Submodule | Current Line Range | Approx LOC | Contents |
|---|---|---:|---|
| `mod.rs` | `1-107` | ~107 | Re-exports (`EXP_*` re-exported from `dyalith-spec::expert_layout`) |
| `numa_store.rs` | `108-1231` | ~1,124 | `NumaExpertStore`, `pack_slot_to_hmma16_staging` (ext fn for `Expert2BitLayout`), `expand_2bit_mat_*`, `NumaExpertStore2Bit` (`SYS_MBIND`/`MADV_HUGEPAGE` centralized here) |
| `kernel_bank.rs` | `1232-1964` | ~733 | `UploadedKernel`, `Ds4KernelBank` (`upload_all`, `fp8_*_for_m`, `mxfp4_for_m`), `upload_vram_chunked`, `download_vram_chunked`, `VramArena` |
| `lru_cache.rs` | `1965-2676` | ~712 | `ExpertKey`, `LruExpertTable` (pure CPU-testable SLRU logic. Implements `ExpertCachePolicy` in Phase 3.) |
| `vram_pool.rs` | `2677-4016` | ~1,340 | `VramExpertPool`, `StagingSlotState`, `StagingSlot`, `PreemptibleStagingRing`, `VramExpertPool2Bit` (`STREAM_POOL_SLOTS` re-exported from `dyalith-spec`) |
| `allreduce.rs` | `4017-6443` | ~2,427 | `SpinBarrier`, `P2pArMode`, `P2pMesh`, `GpuArTransport`, `GpuResidentArMesh`, `MoeArTiming`, `AllReduceHub` |
| `affinity.rs` | `6444-6510` | ~67 | `pin_thread_for_gpu`, `pin_thread_for_gpu_promo` (Phase 3 target: `TopologyDiscovery`) |
| `tests_core.rs` | `6511-7138` | ~628 | Unit tests for `NumaExpertStore`, SLRU, and AllReduce |
| `cold_coop.rs` | `7139-7536` | ~398 | `plan_paced_dma_chunks`, `ColdCoopZ8CostModel` (rename to `ColdCoopCostModel` in Phase 3), `ColdCoopPlan`, `ColdCoopTable`, `ColdCoopMode`, `ColdCoopController` |
| `tests_coop.rs` | `7537-7847` | ~311 | Unit tests for paced DMA and cooperative CPU/GPU partitioning |
