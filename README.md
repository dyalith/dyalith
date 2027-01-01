<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img alt="Dyalith — Bare-Metal, Bit-Exact AI Inference Engine" src="assets/hero-dark.svg" width="880">
</picture>

<br/>

[![CI](https://github.com/dyalith/dyalith/actions/workflows/ci.yml/badge.svg)](https://github.com/dyalith/dyalith/actions/workflows/ci.yml)
![Pure Rust](https://img.shields.io/badge/Rust-std--only%20%C2%B7%200%20crates-ea580c?style=flat-square&logo=rust&logoColor=white)
![Zero CUDA](https://img.shields.io/badge/CUDA-0%20libs%20%C2%B7%200%20ptxas-0891b2?style=flat-square)
![SASS Audit](https://img.shields.io/badge/SASS%20Audit-229%2F229%20PASS-0e7490?style=flat-square)
[![License: MIT-NoClaude-OpenAI-1.0](https://img.shields.io/badge/License-MIT--NoClaude--OpenAI--1.0-dc2626?style=flat-square)](LICENSE)

<h4>
  <a href="https://dyalith.ai">Website</a> &nbsp;·&nbsp;
  <a href="#verify-in-30-seconds">Quick Verify</a> &nbsp;·&nbsp;
  <a href="#verified-production-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#multi-architecture-zero-cuda-roadmap">Roadmap</a> &nbsp;·&nbsp;
  <a href="#foundations-and-prior-art">Foundations</a> &nbsp;·&nbsp;
  <a href="#operate-and-serve">Serve</a> &nbsp;·&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;·&nbsp;
  <a href="LICENSE">License</a>
</h4>

</div>

---

**Dyalith** is a pure-Rust (`std`-only) modular GPU inference engine featuring a native 128-bit `sm_70` SASS assembler, a static kernel verifier, an OpenAI/SSE server with integrated prompt-injection defense (`dyalith-shield`), and a live `btop`-style terminal monitor (`dyatop`).

The `19`-crate acyclic workspace has **zero external crates**, **zero Python**, and **zero CUDA user-space libraries** (`libcuda.so`, `libcublas.so`, `libcudart.so`, `libnccl.so`, `libnvrtc.so`, and `ptxas` are absent at compile time and runtime). It compiles into single static LTO binaries (`dyalith` ~13 MiB, `dyatop` ~668 KiB) that talk directly to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` via Linux `ioctl` and MMIO `BAR0` doorbells.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Dyalith verified benchmarks on NVIDIA Volta vs CUDA and cuBLAS" src="assets/benchmarks-dark.svg" width="880">
</picture>
</div>

> [!NOTE]
> **Supported Hardware Today:** Live GPU execution currently targets **Linux x86_64 + NVIDIA Volta (`sm_70`: V100 / V100S / PG500 / TITAN V)** on Linux `nvidia.ko` (R580+), with multi-arch exact-integer IR contracts in place for Turing through Blackwell (`sm_75`–`sm_120a`).
> **No GPU is required** to build and verify the workspace: all 229 unit tests, `ldd` zero-CUDA verification, `--audit-sass` (229 kernels), `--pr52-verify` (Dyalith Shield), `--export-ds4-cubin`, and `--pr24-cpu-bench` (AVX-512 exact MoE) run completely offline on CPU.

---

## Verify in 30 Seconds

No CUDA toolkit, no Python environment, and no crates.io downloads required:

```bash
# 1. Run all 229 workspace unit tests (debug or release, warnings denied)
RUSTFLAGS="-D warnings" cargo test --release --workspace

# 2. Build static LTO binaries and confirm zero CUDA linkage
RUSTFLAGS="-D warnings" cargo build --release --workspace
ldd target/release/dyalith

# 3. Statically verify all 229 hand-emitted sm_70 SASS kernels (0 CUDA, 0 nvdisasm)
./target/release/dyalith --audit-sass

# 4. Run offline Dyalith Shield red-team & parity gates (4/4 gates, <1 ms)
./target/release/dyalith --pr52-verify
```

Expected linkage & static SASS audit output:

```text
$ ldd target/release/dyalith
    linux-vdso.so.1
    libgcc_s.so.1 => /usr/lib/libgcc_s.so.1
    libm.so.6     => /usr/lib/libm.so.6
    libc.so.6     => /usr/lib/libc.so.6
    /lib64/ld-linux-x86-64.so.2

$ ./target/release/dyalith --audit-sass
=== VOLTA sm_70 STATIC SASS AUDITOR (--audit-sass, ZERO CUDA / ZERO nvdisasm) ===
  Kernels audited : 229
  Instructions    : 99304 (1551.6 KiB raw sm_70 SASS)
  HMMA.884 insns  : 10196
  .reuse insns    : 15682
  Min GPR headroom: 0 (tightest: sass_hmma_16x16x16_sm70 (max=R29, regs=32))
  PASS: 0 violations across all 229 kernels
```

---

## Why Dyalith

- **Unmodified `SafeTensors` & `GGUF` — Beyond Legacy CUDA Limits:** Loads stock Hugging Face `SafeTensors` shards (and `GGUF`) directly with zero offline conversion or Python tooling, executing native **`MXFP4` (`E2M1` + `E8M0`)**, deterministic **`BF16`**, and **`FP4` / `TurboQuant` KV** on 2017 `sm_70` Volta GPUs where official CUDA / cuBLAS lack native `MXFP4` and `BF16` Tensor Core support (normally gated to Ampere `sm_80` / Blackwell `sm_100`).
- **Bit-Exact Associative `MXFP4` MoE (`0 ULP`):** Dyadic `P=4` 2-bit math, a 256 KiB deterministic `BF16` SiLU LUT, and associative integer superaccumulators (`BinnedAcc16`) deliver **0 / 5,120 diffs (`0 ULP`)** across GPUs, `AVX-512 VNNI` CPU workers, and batch sizes `M = 1..32`.
- **Direct-to-Silicon GPU Execution:** Talks straight to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` via Linux `ioctl`, MMIO `BAR0` doorbells, dual Copy Engine async DMA, GPU-resident Zero-Host AllReduce, and hand-assembled 128-bit `sm_70` SASS.
- **Statically Checked Machine Code (`--audit-sass`):** Decodes and audits every emitted 128-bit SASS instruction across all 229 kernels (Volta top-2 reserved ITS GPRs, vector register alignment, `TABLES_opex` scheduling, `.reuse` legality, branch bounds, SMEM/barrier limits) with **0 violations** and zero `nvdisasm`.
- **Production Scale on Live Silicon (`1M–10.5M` Context):** Executes unmodified 476 GiB Native 4-bit `MXFP4` `DeepSeek-V4.1-Flash-1214` (40 layers, 384+1 experts, 3-layer `DSpark`, 189.17 GiB `Engram`, 1M `FP4` KV) and `IQ2_XXS` `Maya-S` up to **10.5M (`10,485,760`) `TurboQuant` context** on 4× 32 GiB Volta PCIe Gen3 GPUs with **0 XIDs** and **0 / 0 / 0 / 0 ECC errors**.
- **Integrated Security & Live Telemetry:** Ships pure-Rust OpenAI/SSE serving + embedded zero-CDN WebUI, `dyalith-shield` (KV provenance tracking, quarantined Q-LLM grammar, trusted plan fork, egress tool firewall), and `dyatop` (live `btop`-style Braille-waveform monitor).

### Beyond Legacy CUDA on 2017 Volta (`sm_70`)

| Capability | Legacy CUDA / cuBLAS on Volta (`sm_70`) | Dyalith (Pure Rust · 0 CUDA) |
| --- | --- | --- |
| **Native `MXFP4` (`E2M1`+`UE8M0`)** | Unsupported (gated to Blackwell `sm_100`+) | Native `sm_70` SASS `P=4` 2-bit unpack → `HMMA.884`, **876 GB/s** (~97% HBM2), **0 ULP** |
| **`FP8 E4M3FN` + `UE8M0` (32×32)** | Unsupported (gated to Ada/Hopper `sm_89`/`sm_90`+) | Hand-emitted `sm_70` FP8 `HMMA` kernels (`16×16×128` / `16×32×128`), zero FP16 upcast |
| **Native `BF16` Tensor Cores** | Unsupported (gated to Ampere `sm_80`+); errors or forces FP16/FP32 cast | Native `sm_70` `BF16` `HMMA` (`64×64×32`, `16×32×64`) + exact 256 KiB `BF16` SiLU LUT |
| **Direct `SafeTensors` & `GGUF`** | Requires Python, PyTorch, CUDA toolkit, or offline conversion | Zero-copy `mmap` stock Hugging Face `SafeTensors` + `GGUF` (`F32/F16/BF16/FP8/MXFP4/Q8/Q6/Q4/IQ2_XXS/IQ1_S`), **284.1 tok/s** `IQ2_XXS` |
| **Volta Lifecycle (CUDA 12.8 / 13+)** | Deprecated / dropped by modern CUDA toolchains | Immune: direct Linux `nvidia.ko` `ioctl` + `BAR0` MMIO, **229/229** verified `sm_70` SASS kernels |
| **2-Bit Ternary GEMM vs cuBLAS** | No native 2-bit Tensor Core kernel | **77.94 TF** (+19.1% vs cuBLAS FP16), **97.01 eff TF** (1.48×) `X@Xᵀ`, **6.75 µs** (4.16×) decode |
| **Multi-GPU (No NVLink) + CPU** | NCCL stalls on PCIe Gen3 host sync; non-deterministic GPU/CPU drift | Zero-Host PCIe `BAR1` P2P AllReduce (**13.7–38.5 µs**, **37×** less wait) + `43× AVX-512` 5th rank at **0 ULP** |
| **10.5M Context & KV Security** | OOMs or requires multi-node cluster; no KV-level prompt-injection guard | **10.5M** TurboQuant KV (**582.7 µs**/step, 1.24M hot), 189 GiB pinned `Engram`, 50.8 ms `.brain`, `dyalith-shield` (0.0% ASR) |

---

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="Dyalith Direct-to-Silicon Pipeline Architecture" src="assets/architecture-dark.svg" width="880">
</picture>
</div>

Dyalith separates **compile-time modularity** (19 crates across 8 acyclic DAG layers, zero-cost static generics) from **runtime deployment** (single static LTO binary with zero IPC overhead).

<details>
<summary><strong>Explore the 19-crate workspace DAG (8 layers, 0 cycles, 0 external crates)</strong></summary>

| Layer | Crate(s) | Role |
| :---: | --- | --- |
| **L0** | `dyalith-core` | Scalar codecs, RFC8259 JSON, IQ2 LUT, multi-arch IR, `IsaBackend`, `ExactnessObligation` |
| **L1** | `dyalith-hal-nvrm`, `dyalith-isa-sm70`, `dyalith-formats`, `dyalith-spec` | `/dev/nvidia*` `ioctl`, QMD, `GpuHal`, `sm_70` SASS, `--audit-sass`, SafeTensors/GGUF, `ModelArchitecture` |
| **L2** | `dyalith-exact-moe`, `dyalith-config`, `dyalith-shield` | `P=4+2bit` MXFP4 math, `BinnedAcc16`, config & budget planner, prompt-injection & KV provenance defense |
| **L3** | `dyalith-cpu`, `dyalith-kv`, `dyalith-sampling`, `dyalith-tokenizer` | NUMA `AVX-512 VNNI` pool, `1M` FP4 / `10.5M` TurboQuant KV, TreeSpark samplers, BPE + Engram hash |
| **L4** | `dyalith-brain`, `dyalith-runtime` | `#![forbid(unsafe_code)]` SHA-256 `.brain` / `VTKV0001`, `TP=1..4`, Zero-Host AR, `ExpertCachePolicy` |
| **L5** | `dyalith-engine` | 40-layer `DeepSeek-V4.1-Flash` engine (20 submodules: `prefill`, `block_fwd`, `cont_batch`, `spec_tree`) |
| **L6** | `dyalith-server`, `dyalith-verify`, `dyatop` | Pure-Rust HTTP/1.1 + SSE OpenAI server, WebUI, silicon test suites, live `btop`-style console monitor |
| **L7** | `dyalith-cli` (root `.`) | Thin CLI entrypoint for `dyalith` binary and `libvolta_tc_nocuda.a` C-ABI |

</details>

---

## Verified Production Benchmarks

**Reference Rig:** 4× Volta 32 GiB (128 GiB HBM2, PCIe Gen3 ×16, no NVLink) · Dual Intel Xeon Gold 6240R (48C/96T, AVX-512 VNNI) · 640 GiB DDR4-2400 ECC · 2× NVMe RAID0 · Linux R580 `nvidia.ko`.

### End-to-End Inference (`DeepSeek-V4.1-Flash-1214`, `0 ULP` Exact `GPU == CPU`)

| Format / Mode | Workload | Decode | Prefill / Latency | Notes |
| --- | --- | ---: | ---: | --- |
| **IQ2_XXS** (GGUF) | Code / Warm / 80K Cold | **284.1 / 115.4 tok/s** | **3,834 tok/s** (20.9 s) | 95%–99% VRAM hit, 0 CUDA |
| **IQ2_XXS** (10.5M TQ) | Live Agent (300K / 829K ctx) | **188.6 / 102.2 tok/s** | **3,580 / 3,326 tok/s** (`pk 4,460`) | 1,020 gen @ 188.6 (15.44× acc); 1.14M+ live across hot slots, 99.2% hit |
| **MXFP4** (Cold) | Cold (248K / 488K / 813K) | 45–82.6 tok/s | **2,537 / 2,987 / 3,647 tok/s** | Peak **5,224 tok/s** @ 813K (741 W); **3.4×–5.1× vs CUDA** |
| **MXFP4** (Live) | Coding (90K / 277K / 1M ctx) | **111.9 / 107.1 tok/s** | 182–795 ms TTFT | Peak **142.3 tok/s** (1M FP4 KV, 1.01M–1.24M hot across 4 slots), `0 ULP` |
| **MXFP4** (Warm) | Inline CED (8K / 16K / 32K) | — | **1,520 / 2,020 / 2,713 tok/s** | 5.38 / 8.03 / 12.11 s, `0 ULP` |
| **MXFP4** (Tree) | Lossless TreeSpark (`T=0 / T=1`) | **58.5–68.8 / 50.3 tok/s** | — | 1.52× / 1.20× lossless (`TVD=0/1`, 16/16 SHA-16 match) |
| **MXFP4** (`B=2..4`) | Continuous (`B=2/4`) | **47.5 / 55.9 agg** | 87 ms (`B=1`) | 3.30× MoE scaling (`B=4`) |
| **Single-V100S SASS** | `2304³ / 4096³` GEMM & MoE | **876 GB/s** (~97% HBM2) | **97.01 eff TF** (1.48× cuBLAS) | 77.94 TF (+19.1% vs cuBLAS FP16); 6.75 µs decode GEMV (4.16× FP16 floor) |
| **Zero-Host AR** | `M = 1/4/6/12` (40L) | — | **13.7–38.5 µs** | **37×** less host wait |
| **10.5M KV & `.brain`** | TurboQuant + SHA-256 Persistence | **1.24M hot** (4 slots) | **582.7 µs** (10M step) | 50.8 ms `.brain`, ~3.0 s `VTKV0001` warm recovery |
| **63-Task Suite** | Sealed `bwrap` (`T=1.0`) | **62 / 63 (98.4%)** | 242 / 243 checks | Matches CUDA baseline, 0 bad JSON |

<details>
<summary><strong>Single V100S kernel microbenchmarks & 4× Volta resource footprint</strong></summary>

#### Kernel Microbenchmarks (`V100S-PCIE-32GB`, FP16 / 2-Bit → FP32, `max_abs = 0.00e0`)
- **Prefill (`M >= 128`):** `2304³` Fused 2-bit Ternary achieves **77.94 TF (+19.1% vs cuBLAS FP16)**; Symmetric `X@X^T` achieves **97.01 eff TF (1.48×)**; `4096³` Fused 2-bit achieves **93.00 TF (94.1% of cuBLAS FP16)** at 8× smaller weights.
- **Decode (`M = 1..32`):** `1×6912×2304` executes in **6.75 µs** (594.5 GB/s, **4.16×** vs FP16 HBM2 floor); `32×6912×2304` executes in **32.4 µs** (31.49 TFLOP/s vs ~40 µs cuBLAS).
- **Exact `MXFP4` MoE (`W13 g1`):** `V100S` achieves **876 GB/s** (~97% of physical HBM2 peak).

#### Resource Footprint (4× Volta 32 GiB)
- **VRAM (32,007 / 32,768 MiB per GPU):** Each GPU holds **6,332 exact `MXFP4` expert slots** (26.75 GiB/GPU, 107.0 GiB total = 41.2%). Warm GPU hit rate reaches 80%–99% with 0.00% sync DMA misses (`COPY2` async promo).
- **Host RAM (640 GiB DDR4-2400):** 259.7 GiB NUMA-pinned (`mbind`) 2 MiB hugepages hold `MXFP4-TP4-2bit` weights; **189.17 GiB `Engram`** stays 100.0% resident with 0 decode disk faults, plus 8 GiB `KvShadowCache` and 2 GiB `SystemPrefixCache`.
- **Warm Boot:** Full 4-GPU boot completes in 169–180 s (`VTQ2DSP1` SHA-256 `Q2` DSpark cache loads in ~3.2 s; `VTKV0001` `/dev/shm` hot-KV recovery completes in ~3.0 s).

</details>

### Live Silicon Telemetry (`dyatop`)

<div align="center">
  <img alt="dyatop live console capture: 832.9K / 10.5M context, 102.2 tok/s decode at 829K ctx, 4x Volta PCIe with cuda_maps=0, nv_fds=7, ECC 0" src="assets/dyatop-live-832k.webp" width="880">
  <br/>
  <sub>Unedited <code>dyatop</code> capture on 4× Volta 32 GiB PCIe (<code>cuda_maps=0</code>, <code>nv_fds=7</code>, <code>ECC 0</code>): <code>832.9K / 10,485K</code> active slot (<code>1.11M</code> live across 2 hot slots), <b>102.2 tok/s</b> decode at <code>829K</code> context (<code>6.90×</code> accept), <code>98.5%–99.2%</code> GPU expert cache hit, <code>189.2 GiB</code> pinned Engram.</sub>
</div>

---

## Multi-Architecture Zero-CUDA Roadmap

`dyalith-core::ir_contract` defines hardware capabilities and `0 ULP` exactness contracts across NVIDIA GPU generations while keeping existing `sm_70` behavior unchanged:

| Step | Target | Tensor MMA & Async Path | Control Plane | Exactness Contract (`0 ULP`) |
| :---: | --- | --- | --- | --- |
| **Live** | **`sm_70`** (Volta) | `HMMA.884` + `IDP4A` (229 kernels) | Proprietary RM `ioctl` (R580) | Dyadic `P=4` 2-bit + `BinnedAcc16` |
| **1** | **`sm_75`** (Turing) | `IMMA s8×s8→s32` (no weight planes) | Open GPU Kernel Modules + GSP | Exact `i32` sum (`K·128² < 2³¹`) |
| **2** | **`sm_80/86/89`** | `m16n8k32 s8`, `cp.async`, FP8 (`sm_89`) | Open GPU Kernel Modules + GSP | Exact `s8→s32` + checked stall tables |
| **3** | **`sm_90a`** (Hopper) | `wgmma s8`, TMA | Open GPU Kernel Modules + GSP | Exact `wgmma s8` + TMA schedule IR |
| **4** | **`sm_120a`** | Warp `mma.sync` `mxf4`, TMA (no `tcgen05`) | Open Modules + GSP | `>= 10⁸` gate + radix-13 Ozaki |
| **5** | **`sm_100a`** | `tcgen05.mma` (`i8`, `mxf4`), TMEM, TMA | Open Modules + GSP | Exact `i8` / checked `mxf4` |

---

## Operate and Serve

```bash
# Inspect CLI options and version
./target/release/dyalith --help
./target/release/dyatop --help

# Start OpenAI/SSE server and embedded WebUI (default: http://127.0.0.1:8091)
./target/release/dyalith --serve --config ~/.config/dyalith/config.json

# Launch live btop-style console monitor
./target/release/dyatop --url http://127.0.0.1:8091 --theme classic

# Print systemd user unit or preview VRAM and RAM budget
./target/release/dyalith --print-systemd-unit
./target/release/dyalith --budget --config ~/.config/dyalith/config.json

# Run pure-CPU AVX-512 exact MoE parity benchmark (0 GPU required)
./target/release/dyalith --pr24-cpu-bench

# Run live Volta silicon test suites (PR #34 .. PR #46)
./target/release/dyalith --probe
./target/release/dyalith --pr39-verify --gpu 0
./target/release/dyalith --pr36-verify
```

Deployment helpers live in `contrib/` (systemd user unit, example preset, and reference 4× Volta Linux PCIe/NUMA tuning).
C++20 callers can include `include/volta_tc_nocuda.h` and link `target/release/libvolta_tc_nocuda.a` (`-lpthread -ldl -lm`).

---

## Foundations and Prior Art

Dyalith builds on a deep mathematical and systems lineage — spanning the **Soviet & Russian mathematical and computing schools**, exact computer arithmetic, ultra-long-context LLM architectures, lossless speculative trees, and bare-metal GPU tooling. See **[FOUNDATIONS.md](FOUNDATIONS.md)** for the complete crate-by-crate bibliography (35+ verified primary sources).

- **Soviet & Russian Mathematical & Computing Lineage:**
  - **Balanced Ternary & Signed-Digit Arithmetic:** N. P. Brusentsov, S. L. Sobolev, & E. A. Zhogolev (*Setun*, MSU, 1958–1965) → native 2-bit `{-1, 0, +1}` `sm_70` SASS kernels and balanced signed-digit `MXFP4` planes.
  - **Carry-Free Modular Arithmetic:** I. Ya. Akushskii & D. I. Yuditskii (*Machine Arithmetic in Residue Classes*, 1968) → carry-free integer superaccumulators (`BinnedAcc16`/`BinnedAcc24`) and Ozaki-II RNS/CRT limb contracts.
  - **Morphable-Precision & Tagged Architectures:** M. A. Kartsev (M-10 [1973] / M-13 [1984], NIIVK) and V. S. Burtsev & B. A. Babayan (*Elbrus-1/2*, ITMiVT, 1978–1985) → multi-format bare-metal execution (`2-bit`, `IQ2_XXS`, `MXFP4`, `FP8`, `BF16`) and per-token `HIGH`/`LOW` KV provenance tagging (`dyalith-shield`).
  - **Analysis, Coding, Probability & Control:** L. M. Bregman (*Zh. Vychisl. Mat. Mat. Fiz.*, 1967 — iterative KL/Sinkhorn projections in `hc_sinkhorn.rs`), G. A. Kabatyanskii & V. I. Levenshtein (*Probl. Peredachi Inf.*, 1978 — spherical/$E_8$ packing bounds in `IQ2_XXS` & `TurboQuant`), A. N. Tikhonov (*Doklady AN SSSR*, 1963 — regularized Mahalanobis inversion), V. Vovk, A. Gammerman, & G. Shafer (*Algorithmic Learning in a Random World*, 2005 — Split Conformal calibration in `dyalith-shield`), A. A. Markov (*Kazan*, 1906 — `DSpark`/`PCTree` Markov draft heads), V. M. Glushkov (1962) & A. P. Ershov (1958) (static machine-code verification & finite automata), and L. V. Kantorovich (1939/1948 — makespan CPU/PCIe scheduling).
- **Exact Arithmetic & Tensor Core Math:** U. Kulisch (2013), P. Ahrens, J. Demmel, & H. D. Nguyen (*ACM TOMS*, 2020 — ReproBLAS), S. Collange et al. (*ExBLAS*, 2015), K. Ozaki et al. (*Numerical Algorithms*, 2012), Ootomo et al., FP4 radix-13 (`arXiv:2608.06812`), M. Fasi & N. J. Higham (2021), Khattak & Mikaitis (`arXiv:2512.07004`), R. Sinkhorn & P. Knopp (1967).
- **Model Architecture & Ultra-Long Context:** DeepSeek-V4.1-Flash CED/CSA2/DSpark/Engram (`arXiv:2609.19969`), YOCO (`arXiv:2405.05254`), and TurboQuant 3-bit Lloyd-Max + 1-bit WHT-QJL (`arXiv:2504.19874`).
- **Speculative Decoding & MoE Caching:** `TreeSpark` (`arXiv:2609.22098`), `UniVer` (`arXiv:2605.04543`), `Traversal Verification` (`arXiv:2505.12398`), `PCTree` (`arXiv:2608.02123`), `SwiftSpec` (`arXiv:2506.11309`), `AdaSpark` (`arXiv:2610.05774`), `CalTree-LR` (`arXiv:2612.31111`), `TETRIS` (`arXiv:2502.15197`), `SuffixDecoding` (`arXiv:2411.04975`); `SeqMoE` (`arXiv:2609.12978`), `Next-Use` (`arXiv:2611.15842`), `Ferry` (`arXiv:2612.14885`), trace replay (`arXiv:2608.07911`).
- **Security & Bare-Metal GPU Pioneers:** `CaMeL`/`FIDES`, *Influence Is Not Authority* (`arXiv:2608.29942`), Abe & Lee (`arXiv:2612.34443`), O. Ledoit & M. Wolf (*J. Multivar. Anal.*, 2004); Z. Jia et al. (`arXiv:1804.06826`), `tinygrad` (`NV=1`), `MaxAs`, `TuringAs`, `CuAssembler`, `alesha-pro/llm.asm`.

---

## Security & License

- **Security:** See [SECURITY.md](SECURITY.md) for vulnerability disclosure and operator hardening guidance.
- **License (Source-Available):** Licensed under the **MIT + No Claude or OpenAI License (`MIT-NoClaude-OpenAI-1.0`)** (`SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`). This is a source-available license (not OSI-approved open source) that grants MIT-style permissions to everyone except Anthropic and OpenAI as defined in Section 2. See [LICENSE](LICENSE) for full terms and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream format and ABI attributions.

---

<div align="center">
  <sub>Created by Copersil.</sub>
</div>
