# Dyalith — Modular Cargo Workspace Migration Report

> **Dyalith** — *Bare-Metal, Bit-Exact AI Inference* (created by Copersil)
>
> **Status Note:** This document records the historical Phase 1–4 monolith-to-workspace
> migration (`17` crates). The workspace has since grown to `19` crates (`dyalith-shield`
> and `dyatop` added), and **all crates are unified under the MIT + No Claude or OpenAI
> License (`MIT-NoClaude-OpenAI-1.0`, see [`LICENSE`](LICENSE))**.

- **Repository:** `https://github.com/dyalith/dyalith`
- **Git Ref:** `main` (root commit: `a57d091`, PR #39)
- **Production Safety:** Legacy monolith workspace stayed untouched during migration. Migration ran locally with zero SSH and zero GPU access.
- **Toolchain:** `rustc 1.100.1` and `cargo 1.100.1`
- **Release Settings:** Single static LTO binary (`opt-level = 3`, `lto = true`, `codegen-units = 1`)

---

## 1. Commit Chain

| Commit | Phase | Scope |
|---|---|---|
| `a57d091` | Baseline | Monolith crate (`38` `.rs` modules, `137,900` LOC, `150` tests, `222` kernels) |
| `8102e5a` | Phase 1 | `17`-crate acyclic workspace, removed sole SCC cycle and `ds4_tokenizer -> cpu_moe_avx512`, added `ARCHITECTURE_BLUEPRINT.md` |
| `e2bfb02` | Phase 2 | Divided `4` mega-modules (`65,058` LOC) into `49` cohesive submodules (`107` `.rs` modules total) |
| `ec96c22` | Phase 3 | Added `6` zero-cost static-generic seams and multi-arch IR / exactness contract, `+19` tests (`169/169`) |
| `93a8f12` | Phase 4 | Official **Dyalith** brand sweep (`dyalith-*` crates, `target/release/dyalith` binary, updated docs) |

---

## 2. Verification Scorecard (Baseline vs Dyalith)

| Gate | Baseline (`a57d091`) | Current Dyalith (Phase 4) | Result |
|---|---|---|---|
| `cargo test --release --workspace` | `150` OK, `0` errors, `0` ignored | **`169` OK, `0` errors, `0` ignored** (`35` targets, `0` warnings) | **OK** |
| `cargo build --release --workspace` | `11 MiB` (`volta-tc-nocuda`) | **`11,587,568` B (`11.05 MiB`)** (`target/release/dyalith`, `0` warnings) | **OK** |
| `--audit-sass` | `222` kernels, `96,792` insns (`1512.4 KiB`), `0` violations | **Exact parity** (`222` kernels, `96,792` insns, `10,132` HMMA.884, `0` violations) | **OK** |
| MIT standalone check | N/A | `dyalith-core`, `dyalith-hal-nvrm`, `dyalith-isa-sm70`: `0` errors, `0` warnings (`0.01s`) | **OK** |
| Workspace DAG (`cargo metadata`) | `1` crate (`1` module SCC) | **`17` `dyalith-*` crates, `8` layers (`L0..L7`), `0` cycles**, MIT→MIT only | **OK** |
| External crates (`Cargo.lock`) | `0` | **`0`** (`17` path packages, `0` `source =`, `0` `checksum =`) | **OK** |
| Dynamic libs (`ldd`) | `0` CUDA | **`0` CUDA** (`linux-vdso`, `libgcc_s`, `libm`, `libc`, `ld-linux`) | **OK** |
| C-ABI (`libvolta_tc_nocuda.a`) | `10/10` `extern "C"` | **`10/10` `extern "C"`** (`67,355,956` B staticlib, header unchanged) | **OK** |
| Repo hygiene | Clean | **`0` `.py` scripts**, **`0` legacy crate refs**, **`0` rejected brand hits** | **OK** |

---

## 3. Workspace Architecture (`17` Crates, `8` Acyclic Layers)

| Layer | Crate | Structural Tier | Tests | Role |
|---:|---|---|---:|---|
| L0 | `dyalith-core` | Foundation | `5` | Scalar codecs, RFC8259 JSON, IQ2 LUT, ABI consts, `ir_contract.rs` |
| L1 | `dyalith-hal-nvrm` | Foundation | `11` | Bare-metal RM/UVM client, `GpuHal`, `TopologyDiscovery`, `LinuxSysfsTopology` |
| L1 | `dyalith-isa-sm70` | Foundation | `25` | `sm_70` SASS assembler, `ops_sm70/` (`11` modules), `.cubin`, `audit_sass`, `Sm70Backend` |
| L1 | `dyalith-spec` | Interop / SDK | `3` | Shared layout contract, `ModelArchitecture`, `DeepSeekV4FlashArch`, `GenericMoeDescriptor` |
| L1 | `dyalith-formats` | Interop / SDK | `7` | SafeTensors and GGUF parsers and loaders |
| L1 | `dyalith-exact-moe` | Core Engine | `10` | Bit-exact associative `HMMA.884` and `BinnedAcc16` MoE math |
| L2 | `dyalith-config` | Interop / SDK | `13` | Pure config parsing (`maya_config`), `DeploymentProfile`, strict `parse_proc_meminfo` |
| L2 | `dyalith-cpu` | Core Engine | `5` | AVX-512 / VNNI CPU MoE worker pool (`dev-dep: dyalith-formats`) |
| L2 | `dyalith-kv` | Core Engine | `14` | `TurboQuant`, FP4, and `CED` KV cache pools |
| L2 | `dyalith-tokenizer` | Interop / SDK | `7` | BPE tokenizer and Engram norm table (decoupled from CPU MoE) |
| L3 | `dyalith-brain` | Runtime & API | `9` | Portable SHA-256 `VTBRN001` / `VTKV0001` containers and shadow cache |
| L3 | `dyalith-runtime` | Runtime & API | `20` | Multi-GPU NUMA pools, SLRU, P2P/GPU AllReduce (`multi_volta/`), `ExpertCachePolicy` |
| L3 | `dyalith-sampling` | Core Engine | `13` | Exact zero-bias vocab-shard Top-64, DSpark/TreeSpark checkers, drafters |
| L4 | `dyalith-engine` | Core Engine | `17` | Orchestrator (`ds4_engine/` `20` modules) and `engram_par.rs` |
| L5 | `dyalith-server` | Runtime & API | `10` | OpenAI/SSE API, DSML tool streaming, WebUI (`dev-dep: dyalith-tokenizer`) |
| L6 | `dyalith-verify` | Verification | `0` | Hardware test and regression suites (`ds4_bench/` `8` modules, `ds4_layer0.rs`) |
| L7 | `dyalith-cli` | Root Facade | `0` | Thin CLI entrypoint (`target/release/dyalith`) and `libvolta_tc_nocuda.a` C-ABI |

**Total:** `169` unit tests across `15` tested library crates (`0` errors, `0` ignored).

---

## 4. Mega-Module Decomposition Summary

| Initial Source | Baseline LOC | New Module Directory | Modules |
|---|---:|---|---:|
| `ds4_engine.rs` | `26,596` | `crates/dyalith-engine/src/ds4_engine/` | `20` |
| `ds4_bench.rs` | `20,714` | `crates/dyalith-verify/src/ds4_bench/` | `8` |
| `ops_sm70.rs` | `10,044` | `crates/dyalith-isa-sm70/src/ops_sm70/` | `11` |
| `multi_volta.rs` | `7,704` | `crates/dyalith-runtime/src/multi_volta/` | `10` |
| **Total** | **`65,058`** | — | **`49`** |

The largest single `.rs` module is now `crates/dyalith-cpu/src/cpu_moe_avx512.rs` (`7,056` LOC).

---

## 5. Multi-Arch and Commercial Readiness Seams (Phase 3)

Phase 3 follows the multi-arch zero-CUDA roadmap (`B4.1–B4.3`):

- **`dyalith-core::ir_contract`:** Static `ArchCaps` descriptors include `sm_70` (Volta), `sm_75` (Turing, `OpenRmGsp`), `sm_80` (Ampere, `CpAsync`), `sm_89` (Ada, FP8), `sm_90a` (Hopper, `Wgmma`, `Tma`). Blackwell targets include **`sm_100a`** (`Tcgen05Mma`, `TMEM`, `Tma`). Consumer Blackwell **`sm_120a`** uses warp `MmaSyncM16n8k64Mxf4BlockScale` and `Tma` with no `tcgen05`.
- **Exactness Contract:** `ExactnessObligation` checks `|Σ| < 2^(acc_bits-1)` in `i128` (`s8×s8→s32` verified for `K <= 131_071`). `FpCharacterizationGate` needs `>= 1e8` random MMAs with `0` mismatches before enabling FP/MX paths, paired with `OzakiBase13Mxfp4Spec`.
- **Zero-Cost Static-Generic Traits:** `IsaBackend` (`Sm70Backend`, ZST `0` B), `GpuHal` (`VoltaDevice`), `TopologyDiscovery` (`LinuxSysfsTopology`). Model and runtime traits add `ModelArchitecture`, `ExpertCachePolicy`, and `DeploymentProfile` with strict `parse_proc_meminfo`.
- **Backwards Compatibility:** All `VOLTA_*` env vars, `VTBRN001`/`VTKV0001` magics, and `include/volta_tc_nocuda.h` stay unchanged. `libvolta_tc_nocuda.a` (`10/10` C-ABI symbols), CLI flags (`--suite-v2`), and `sm_70` SASS output also stay unchanged.

---

## 6. Pre-Existing Notes and Follow-Up Items

1. **Debug-only test overflow (Fixed):** `crates/dyalith-cpu/src/cpu_moe_avx512.rs` (`test_iq2_q15_quantization_exact_and_no_overflow`) now uses `wrapping_mul` and passes in both debug and release builds.
2. **CLI `--help` / `--version` (Fixed):** `src/main.rs` now handles `-h`/`--help` and `-V`/`--version`, and `--print-systemd-unit` defaults to `/usr/local/bin/dyalith` and `%h/.config/dyalith/config.json`.
3. **Architecture follow-ups:** Configure `dyalith-cli` default features to compile standalone C-ABI `libvolta_tc_nocuda.a` with `--no-default-features`. Add `dyalith-isa-sm75` (`IMMA s8` and `OpenRmGsp`) as the first sibling backend. Use `TopologyDiscovery` and `DeploymentProfile` in `dyalith-runtime`, `dyalith-cpu`, `dyalith-config` to retire remaining host-specific assumptions from `ARCHITECTURE_BLUEPRINT.md` Section 3.
4. **Unified licensing (Completed):** All `19` workspace crates inherit `license-file = "LICENSE"` (**MIT + No Claude or OpenAI License (`MIT-NoClaude-OpenAI-1.0`)**, `SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`) via `[workspace.package]`. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
