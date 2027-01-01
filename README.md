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
![SASS Audit](https://img.shields.io/badge/SASS%20Audit-229%20sm__70%20%2B%2054%20sm__120a%20PASS-0e7490?style=flat-square)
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

**Dyalith** is a pure-Rust (`std`-only) modular GPU inference engine featuring native 128-bit **`sm_70` (Volta)** and **`sm_120a` (Blackwell)** SASS assemblers, static kernel verifiers, an OpenAI/SSE server with integrated prompt-injection defense (`dyalith-shield`), and a live `btop`-style terminal monitor (`dyatop`).

The `20`-crate acyclic workspace has **zero external crates**, **zero Python**, and **zero CUDA user-space libraries** (`libcuda.so`, `libcublas.so`, `libcudart.so`, `libnccl.so`, `libnvrtc.so`, and `ptxas` are absent at compile time and runtime). It compiles into single static LTO binaries (`dyalith` ~13 MiB, `dyatop` ~668 KiB) that talk directly to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` via Linux `ioctl` and MMIO `BAR0` doorbells.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Dyalith verified benchmarks on NVIDIA Volta vs CUDA and cuBLAS" src="assets/benchmarks-dark.svg" width="880">
</picture>
</div>

> [!NOTE]
> **Supported Hardware Today:** Live zero-CUDA GPU execution targets both **NVIDIA Volta (`sm_70`: V100 / V100S / PG500 / TITAN V)** on Linux `nvidia.ko` (R580+) and **NVIDIA Consumer/Workstation Blackwell (`sm_120a`: GeForce RTX 5080 / 5090 / RTX PRO Blackwell, GB20x)** on Linux Open GPU Kernel Modules + GSP (R615/R620+), with multi-arch exact-integer IR contracts in place across `sm_75`–`sm_100a`.
> **No GPU is required** to build and verify the workspace: all 246 unit tests, `ldd` zero-CUDA verification, `--audit-sass` (229 `sm_70` kernels), `--audit-sass-sm120` (54 `sm_120a` kernels), `--pr52-verify` (Dyalith Shield), `--export-ds4-cubin`, and `--pr24-cpu-bench` (AVX-512 exact MoE) run completely offline on CPU.

---

## Verify in 30 Seconds

No CUDA toolkit, no Python environment, and no crates.io downloads required:

```bash
# 1. Run all 246 workspace unit tests (debug or release, warnings denied)
RUSTFLAGS="-D warnings" cargo test --release --workspace

# 2. Build static LTO binaries and confirm zero CUDA linkage
RUSTFLAGS="-D warnings" cargo build --release --workspace
ldd target/release/dyalith

# 3. Statically verify all hand-emitted sm_70 (229) and sm_120a (54) SASS kernels (0 CUDA, 0 nvdisasm)
./target/release/dyalith --audit-sass
./target/release/dyalith --audit-sass-sm120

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

Dyalith separates **compile-time modularity** (20 crates across 8 acyclic DAG layers, zero-cost static generics) from **runtime deployment** (single static LTO binary with zero IPC overhead).

<details>
<summary><strong>Explore the 20-crate workspace DAG (8 layers, 0 cycles, 0 external crates)</strong></summary>

| Layer | Crate(s) | Role |
| :---: | --- | --- |
| **L0** | `dyalith-core` | Scalar codecs, RFC8259 JSON, IQ2 LUT, multi-arch IR, `IsaBackend`, `ExactnessObligation` |
| **L1** | `dyalith-hal-nvrm`, `dyalith-isa-sm70`, `dyalith-isa-sm120`, `dyalith-formats`, `dyalith-spec` | `/dev/nvidia*` `ioctl`, `QmdV02_02` & `QmdV05_00`, `GpuHal`, `sm_70` & `sm_120a` SASS, static auditors, SafeTensors/GGUF, `ModelArchitecture` (`DeepSeekV4FlashArch`, `DenseGqaArch`) |
| **L2** | `dyalith-exact-moe`, `dyalith-config`, `dyalith-shield` | `P=4+2bit` MXFP4 math, `BinnedAcc16`, config & budget planner, prompt-injection & KV provenance defense |
| **L3** | `dyalith-cpu`, `dyalith-kv`, `dyalith-sampling`, `dyalith-tokenizer` | NUMA `AVX-512 VNNI` pool, `1M` FP4 / `10.5M` TurboQuant KV, TreeSpark samplers, BPE + Engram hash |
| **L4** | `dyalith-brain`, `dyalith-runtime` | `#![forbid(unsafe_code)]` SHA-256 `.brain` / `VTKV0001`, multi-arch `arch_dispatch`, `TP=1..4`, Zero-Host AR, `ExpertCachePolicy` |
| **L5** | `dyalith-engine` | 40-layer `DeepSeek-V4.1-Flash` engine (`ds4_engine`) + Blackwell `sm_120a` GQA (`sm120_engine`) & real `Qwen3.5` hybrid DeltaNet+GQA GGUF engine (`qwen35_sm120_engine`) |
| **L6** | `dyalith-server`, `dyalith-verify`, `dyatop` | Pure-Rust HTTP/1.1 + SSE OpenAI server, WebUI, Volta & Blackwell silicon suites, live `btop`-style console monitor |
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

### Live Blackwell (`sm_120a`) Silicon Benchmarks (RTX 5080 GB203, 0 CUDA)

**Blackwell Test Rig:** NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16 GiB GDDR7 @ 960 GB/s) · AMD Ryzen 7 9800X3D · Linux Open GPU Kernel Modules `620.85.02` + GSP · `QmdV05_00` (`0xCEC0` / `0xCAB5` / `0xCA6F` / `0xC661`).

#### Real-Model Head-to-Head: `Qwen3.5-9B-Q4_K_M.gguf` vs `llama.cpp` CUDA (Same RTX 5080 & GGUF)

Full 32-layer hybrid architecture (**24 Gated DeltaNet recurrent layers + 8 Full Gated GQA `d=256` layers with QK-Norm, partial NeoX RoPE & 8-warp Split-K FlashDecoding + 248K vocab LM head + 2-stage GPU argmax**), losslessly repacked from stock `Q4_K_M` GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` → `5.20 GiB` VRAM in `1.97 s`), executing **381 fused pure-Rust `sm_120a` SASS ops per token** via `ReplayTemplate` + `QmdV05_00::DEPENDENT_QMD` hardware chaining, GPU-resident `Q4` embeddings, pinned sysmem token I/O (0 CE DMAs/tok), **`HMMA.16816.BF16` Tensor Core prefill**, and **V100S-ported `SamDrafter` lossless speculative decoding** verified in a **single GDDR7 weight pass** via fused `M = 16 / 32` `Q4/Q5/Q6 → BF16 → HMMA.16816.F32.BF16` kernels with zero-copy ping-pong DeltaNet checkpointing and exact rollback:

| Engine / Mode | Backend & Workload | Throughput | Latency | Notes |
| --- | --- | ---: | ---: | --- |
| **Dyalith `--sm120-qwen35`** (Raw `M=1` `tg128`, 0 spec) | Pure Rust `sm_120a` (**0 CUDA, 0 crates**) | **140.09 tok/s** | **7.14 ms/tok** | **+17.6% vs `llama-bench` CUDA**, **781.5 GB/s** GDDR7 (**81.4%** peak); `142.33 tok/s` cold chat |
| **`llama.cpp` `llama-bench`** (`-ngl 99 -n 128 -r 3`) | CUDA + cuBLAS + CUDA Graphs (`tg128`) | 119.16 ± 0.19 tok/s | 8.39 ms/tok | Stock `llama.cpp` CUDA (`feefb92`) on identical RTX 5080 & GGUF |
| **Dyalith `SamDrafter`** (`CHAT COLD`, lossless spec) | Pure Rust `sm_120a` (cold prose, 64 toks) | **142.50 tok/s** | **7.02 ms/tok** | **0% slowdown** vs `142.33 tok/s` raw `M=1` (`1.03×/step`, **100% exact greedy parity**) |
| **Dyalith `SamDrafter`** (`CODE EDIT`, `SuffixDecoding`) | Pure Rust `sm_120a` (fused `M=16/32` HMMA) | **987.85 tok/s** | **1.01 ms/tok** | **7.19×** vs raw `M=1` (`11.58×/step`, `M1=8 M16=3 M32=8 rb=4`, **100% exact parity**, `2,441 tok/s` prefill) |
| **Dyalith `COPY_FIRST`** (OpenAI `prediction`) | Pure Rust `sm_120a` (fused `M=16/32` HMMA) | **1,138.29 tok/s** | **0.88 ms/tok** | **8.28×** vs raw `M=1` (`12.94×/step`, `M1=8 M16=3 M32=6 rb=3`, **100% exact parity**) |
| **Dyalith TC Prefill** (26-tok / `pp128` / `pp512`) | Pure Rust `sm_120a` (`HMMA.16816.BF16`) | **1,846 / 1,871 / 3,297 tok/s** | 14.1 / 68.4 / 155.3 ms | **12.7×–22.4×** vs sequential decode; `llama-bench` CUDA: `4,231 ± 644` (`pp128`) / `6,047 ± 482` (`pp512`) |

#### Blackwell (`sm_120a`) Kernel & Synthetic Transformer Suites (`0 CUDA`)

| Suite / Kernel | Shape / Workload | Precision / Exactness | Measured Speed | Notes |
| --- | --- | --- | ---: | --- |
| **`OMMA.SF.16864`** (`--sm120-suite`) | `4096×4096×16384` / `4096³` MXFP4 | **`0.00e0`** (**2.15B** MMAs / 0 err) | **429.61 / 404.93 TFLOP/s** | `1.280 / 0.339 ms`, `regs=128`, 2 CTAs/SM, `FpCharacterizationGate` cleared |
| **`IMMA.16832.S8`** (`--sm120-suite`) | `4096³` INT8 GEMM (`128×128×64`) | **`0 ULP`** exact `s8×s8→s32` | **291.96 TOP/s** (`0.471 ms`) | `regs=128`, 2 CTAs/SM, `ExactnessObligation` proven |
| **`HMMA.16816.F32`** (`--sm120-suite`) | `4096³` FP16 / BF16 GEMM | **`0.00e0`** exact vs FP32 | **102.47 / 102.43 TFLOP/s** | `1.341 / 1.342 ms`, `regs=128`, 2 CTAs/SM |
| **Fused `M=16/32` Quant→HMMA** (`--sm120-qwen35`) | `4096×4096` `Q4`/`Q5`/`Q6` → `HMMA.16816.BF16` | `max_abs = 4.20e-5..4.96e-5` | **`14.5 / 23.0 µs`** (`Q4`) | **723 GB/s** (`M=16`) / **457 GB/s** (`M=32`) single-pass GDDR7, double-buffered XOR SMEM |
| **Quantized GEMVs (`Q4`/`Q5`/`Q6`/`Q8`)** (`--sm120-qwen35`) | `32768×4096` uncached (>64 MiB L2) | `max_abs = 1.18e-5..1.07e-4` | **890.1–900.3 GB/s GDDR7** | **92.7%–93.8%** of peak GDDR7 (zero-`I2FP` IEEE-754 unpack + 0-conflict SMEM `x`-tile) |
| **`deltanet_step_d128_f32_sm120`** (`--sm120-qwen35`) | `32H × 128 × 128` Gated DeltaNet | `max_abs = 1.02e-8` | **`3.90–4.19 µs`** | Register-resident state recurrence (`4,096` warps, 0 SMEM) |
| **`gemv_bf16_f32_sm120`** (`--sm120-ops`) | `14336×4096` BF16 decode GEMV | `max_abs = 2.21e-6` | **899.5 GB/s GDDR7** (`130.6 µs`) | **93.7%** of RTX 5080 960 GB/s peak |
| **`attention_causal_multi` (Split-K)** (`--sm120-qwen35`) | `16Q/4KV`, `d=256`, 8-warp Split-K | `max_abs = 2.98e-8..5.96e-8` | `8,320 B` SMEM | Multi-token causal FlashDecoding + fused sigmoid gate |
| **`Sm120GqaEngine` Q8 / BF16** (`--sm120-infer-bench`) | 32L Llama-3-8B (`6.51 / 13.00 GiB`) | `max_abs = 4.47e-6 / 2.15e-6` | **103.66 / 59.06 tok/s** | **724.1 / 824.5 GB/s** GDDR7 (85.9% peak), `513` kernels / 1 doorbell |
| **PCIe DMA (`0xCAB5`)** (`--probe`) | 16 MiB H2D / D2H roundtrip | **bit-exact** | **43.14 / 51.41 GB/s** | Dual dedicated async Copy Engines |

---

## Multi-Architecture Zero-CUDA Roadmap

`dyalith-core::ir_contract` defines hardware capabilities and `0 ULP` exactness contracts across NVIDIA GPU generations while keeping existing `sm_70` behavior unchanged:

| Step | Target | Tensor MMA & Async Path | Control Plane | Exactness Contract (`0 ULP`) |
| :---: | --- | --- | --- | --- |
| **Live** | **`sm_70`** (Volta) | `HMMA.884` + `IDP4A` (229 kernels) | Proprietary RM `ioctl` (R580) | Dyadic `P=4` 2-bit + `BinnedAcc16` |
| **Live** | **`sm_120a`** (Blackwell) | `OMMA.SF.16864` MXFP4, `IMMA.16832` S8, `HMMA.16816` + Fused `M=16/32` Quant→HMMA + Qwen3.5/GQA Engines (54 kernels) | Open Modules + GSP (R615/R620+) | Exact `s8→s32` + `2.15B`-MMA `FpCharacterizationGate` |
| **1** | **`sm_75`** (Turing) | `IMMA s8×s8→s32` (no weight planes) | Open GPU Kernel Modules + GSP | Exact `i32` sum (`K·128² < 2³¹`) |
| **2** | **`sm_80/86/89`** | `m16n8k32 s8`, `cp.async`, FP8 (`sm_89`) | Open GPU Kernel Modules + GSP | Exact `s8→s32` + checked stall tables |
| **3** | **`sm_90a`** (Hopper) | `wgmma s8`, TMA | Open GPU Kernel Modules + GSP | Exact `wgmma s8` + TMA schedule IR |
| **4** | **`sm_100a`** | `tcgen05.mma` (`i8`, `mxf4`), TMEM, TMA | Open Modules + GSP | Exact `i8` / checked `mxf4` |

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

# Run live Volta & Blackwell silicon test suites
./target/release/dyalith --probe
./target/release/dyalith --sm120-suite --iters 50         # Blackwell sm_120a Tensor Core suite
./target/release/dyalith --sm120-ops --iters 50           # Blackwell sm_120a inference primitives & GDDR7 BW
./target/release/dyalith --sm120-infer-bench --iters 40   # Blackwell sm_120a GQA Transformer verify & bench
./target/release/dyalith --sm120-qwen35 Qwen3.5-9B-Q4_K_M.gguf --prompt "Explain GPUs:" --max-new 128 # Real Qwen3.5-9B GGUF inference (0 CUDA)
./target/release/dyalith --pr39-verify --gpu 0            # Volta sm_70 silicon verification
./target/release/dyalith --pr36-verify
```

Deployment helpers live in `contrib/` (systemd user unit, example preset, and reference 4× Volta Linux PCIe/NUMA tuning).
C++20 callers can include `include/volta_tc_nocuda.h` and link `target/release/libvolta_tc_nocuda.a` (`-lpthread -ldl -lm`).

---

## Foundations

The table below shows the highest-impact scientific works behind Dyalith in sequence from highest to lowest effect. See **[FOUNDATIONS.md](FOUNDATIONS.md)** for the full ranked table of 47 works with crate links and priority notes.

| Rank | Country | Author | Year | Work | Effect on Dyalith |
| --- | --- | --- | --- | --- | --- |
| 1 | 🇨🇳 China | DeepSeek-AI | 2026 | *DeepSeek-V4.1-Flash* (`arXiv:2609.19969`) | 40-layer MoE backbone, CED skip, CSA2 index, 288-byte FP4 KV, DSpark, and Engram |
| 2 | 🇺🇸 USA | Z. Jia, M. Maggioni, B. Staiger, and D. P. Scarpazza | 2018 | *Dissecting the NVIDIA Volta GPU Architecture* (`arXiv:1804.06826`) | Volta `sm_70` latencies, `.reuse` rules, and `HMMA.884` layouts for 229 SASS kernels |
| 3 | 🇬🇧 UK | M. Fasi, N. J. Higham, M. Mikaitis, and S. Pranesh | 2021 | *Numerical behavior of NVIDIA tensor cores* (*PeerJ CS* 7:e330) | Exact `HMMA.884` integer bounds for `0 ULP` math |
| 4 | 🇺🇸 USA | P. Ahrens, J. Demmel, and H. D. Nguyen | 2020 | *Algorithms for Efficient Reproducible Floating Point Summation* (*ACM TOMS* 46(3)) | Fixed-grid binned `i64` exact summation (`BinnedAcc16`, `BinnedAcc24`) |
| 5 | ☭ USSR | N. P. Brusentsov, S. L. Sobolev, and E. A. Zhogolev | 1958–1965 | *Small digital computing machine "Setun"* (*Setun*, 1958) | Balanced ternary `{-1, 0, +1}` 2-bit SASS GEMM and signed-digit `MXFP4` planes |
| 6 | ☭ USSR | I. Ya. Akushskii and D. I. Yuditskii | 1960–1968 | *Machine Arithmetic in Residue Classes* (*T-340A*, 1960–1963; Moscow, 1968) | Carry-free integer superaccumulators and Ozaki-II RNS limb contracts |
| 7 | 🇯🇵 Japan / 🇩🇪 Germany | K. Ozaki, T. Ogita, S. Oishi, and S. M. Rump | 2012 | *Error-free transformations of matrix multiplication* (*Numerical Algorithms* 59(1)) | Error-free matrix splits onto hardware MMA units |
| 8 | 🇩🇪 Germany | U. Kulisch | 2013 | *Computer Arithmetic and Validity* (De Gruyter) | Exact superaccumulators for order-independent dot products |
| 9 | 🇫🇷 France | S. Collange, D. Defour, S. Graillat, and R. Iakymchuk | 2015 | *ExBLAS* (*Parallel Computing* 49:83–97) | Parallel CPU and GPU superaccumulator reductions |
| 10 | ☭ USSR | M. A. Kartsev | 1967–1984 | *Computational Systems and Synchronous Arithmetic* (*M-10*, 1973; *M-13*, 1984) | Variable-width multi-format execution (`2-bit`, `IQ2_XXS`, `MXFP4`, `FP8`, `BF16`) |
| 11 | ☭ USSR | A. P. Ershov and V. M. Glushkov | 1958–1962 | *Programming Program for the BESM* (1958) and *Synthesis of Digital Automata* (1962) | Static 128-bit SASS verifier (`--audit-sass`) and finite-state grammar guard |
| 12 | 🇺🇸 USA | G. Hotz and tinygrad contributors | 2023–2026 | *tinygrad (`NV=1` direct `/dev/nvidia*` runtime)* | Direct Linux NVRM and UVM `ioctl` HAL without `libcuda.so` |
| 13 | 🇺🇸 USA | A. Zandieh, M. Daliri, M. Hadian, and V. Mirrokni | 2025 | *TurboQuant* (`arXiv:2504.19874`) | 3-bit Lloyd-Max and 1-bit WHT-QJL KV compression up to `10.5M` tokens |
| 14 | 🇨🇳 China | Y. Sun, L. Dong, F. Wei et al. | 2024 | *You Only Cache Once* (`YOCO`, `arXiv:2405.05254`) | Cross-decoder shared 4-source KV cache layout |
| 15 | ☭ USSR | G. V. Sheleikhovskii and L. M. Bregman | 1930s / 1967 | *Convergence of Sheleikhovskii's method* and *Bregman relaxation* (*Zh. Vychisl. Mat. Mat. Fiz.* 7(1), 7(3)) | Iterative matrix scaling (~30 years before Sinkhorn–Knopp) for Hyper-Connections SASS |
| 18 | ☭ USSR | G. A. Kabatyanskii and V. I. Levenshtein | 1978 | *Bounds for packings on a sphere and in space* (*Probl. Peredachi Inf.* 14(1)) | High-dimensional sphere-packing bounds for `IQ2_XXS` E8 and spherical KV vectors |
| 19 | ⬛🟨⬜ Russian Empire | G. F. Voronoy | 1908 | *Nouvelles applications des paramètres continus* (*J. Reine Angew. Math.*) | `n`-dimensional lattice Voronoi cells for E8 and vector quantization |
| 22 | 🇯🇵 Japan | Y. Weng, Q. Hu, and T. Yairi | 2026 | *UniVer* (`arXiv:2605.04543`) | Exact rational (`BigRat`) lossless speculative tree verifier |
| 25 | ⬛🟨⬜ Russian Empire | A. A. Markov | 1906 | *Extension of the law of large numbers to dependent quantities* (*Kazan*, 1906) | Parent-conditioned Markov transitions in DSpark and PCTree draft heads |
| 29 | ☭ USSR | L. V. Kantorovich | 1939 / 1948 | *Mathematical Methods of Organizing and Planning Production* (Leningrad, 1939) | Linear programming (8 years before Dantzig) behind CPU/GPU makespan scheduling |
| 40–45 | ☭ USSR / 🇬🇧 UK / 🇷🇺 Russia | V. S. Burtsev, B. A. Babayan, V. Vovk, A. N. Tikhonov, V. N. Vapnik, A. Ya. Chervonenkis, and A. N. Shiryaev | 1943–2005 | *Elbrus-1/2*, *Algorithmic Randomness*, *Regularization*, *Generalized Portrait*, and *Quickest Detection* | Hardware-tagged KV provenance, Split Conformal bounds, `L2` covariance shrinkage, `SHP1` probes, and drift checks (`dyalith-shield`) |

Full ranked bibliography (Ranks 1–47): **[FOUNDATIONS.md](FOUNDATIONS.md)** — also at **[dyalith.ai/foundations](https://dyalith.ai/foundations)**.

---

## Security & License

- **Security:** See [SECURITY.md](SECURITY.md) for vulnerability disclosure and operator hardening guidance.
- **License (Source-Available):** Licensed under the **MIT + No Claude or OpenAI License (`MIT-NoClaude-OpenAI-1.0`)** (`SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`). This is a source-available license (not OSI-approved open source) that grants MIT-style permissions to everyone except Anthropic and OpenAI as defined in Section 2. See [LICENSE](LICENSE) for full terms and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream format and ABI attributions.

---

<div align="center">
  <sub>Created by Copersil.</sub>
</div>
