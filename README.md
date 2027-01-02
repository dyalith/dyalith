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
![SASS Audit](https://img.shields.io/badge/SASS%20Audit-657%20kernels%20%C2%B7%2010%20archs%20PASS-0e7490?style=flat-square)
[![License: MIT-NoClaude-OpenAI-1.0](https://img.shields.io/badge/License-MIT--NoClaude--OpenAI--1.0-dc2626?style=flat-square)](LICENSE)

<h4>
  <a href="https://dyalith.ai">Website</a> &nbsp;·&nbsp;
  <a href="#verify-in-30-seconds">Quick Verify</a> &nbsp;·&nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#10-architecture-matrix">10-Arch Matrix</a> &nbsp;·&nbsp;
  <a href="#foundations">Foundations</a> &nbsp;·&nbsp;
  <a href="ACKNOWLEDGMENTS.md">Acknowledgments</a> &nbsp;·&nbsp;
  <a href="#operate-and-serve">Serve</a> &nbsp;·&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;·&nbsp;
  <a href="LICENSE">License</a>
</h4>

</div>

---

**Dyalith** is a pure-Rust (`std`-only) modular GPU inference engine. It ships native pure-Rust SASS assemblers, ELF64 cubin emitters, and offline static auditors for **10 NVIDIA architectures** (`sm_50`, `sm_52`, `sm_60`, `sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120a`), an OpenAI/SSE server with prompt-injection defense (`dyalith-shield`), and a live terminal monitor (`dyatop`).

The `24`-crate acyclic workspace (`23` library/monitor crates plus the root CLI) has **zero external crates**, **zero Python**, and **zero CUDA user-space libraries** (`libcuda.so`, `libcublas.so`, `libcudart.so`, `libnccl.so`, `libnvrtc.so`, and `ptxas` are absent at compile time and runtime). It compiles into single static binaries that talk directly to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` via Linux `ioctl` and MMIO doorbells.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Dyalith verified benchmarks on NVIDIA Volta vs CUDA and cuBLAS" src="assets/benchmarks-dark.svg" width="880">
</picture>
</div>

> [!NOTE]
> **Supported Hardware Status:** Three architectures are **`[LIVE SILICON VERIFIED]`** today: **Pascal `sm_61`** (GTX 1070 8 GB), **Volta `sm_70`** (4× Tesla V100 / PG500 32 GiB), and **Blackwell `sm_120a`** (RTX 5080 16 GiB). Seven more architectures (`sm_50`, `sm_52`, `sm_60`, `sm_75`, `sm_80`, `sm_86`, `sm_89`) are **`[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]`**.
> **No GPU is required** to build and verify the workspace: all **411** unit tests, `ldd` zero-CUDA verification, all **10** static SASS audits (**657** kernels, **0** violations), `--verify-ds4-turbo` (6/6 CPU gates), `--pr52-verify` (Dyalith Shield), and `--pr24-cpu-bench` run offline on CPU.

---

## Verify in 30 Seconds

No CUDA toolkit, no Python environment, and no crates.io downloads required:

```bash
# 1. Run all 411 workspace unit tests (warnings denied)
RUSTFLAGS="-D warnings" cargo test --workspace

# 2. Build release binary and confirm zero CUDA linkage and zero external crates
RUSTFLAGS="-D warnings" cargo build --release --bin dyalith
grep -c 'source =' Cargo.lock || true   # must be 0
ldd target/release/dyalith

# 3. Statically verify all 657 kernels across 10 NVIDIA architectures (0 CUDA, 0 nvdisasm)
for flag in --audit-sass-sm50 --audit-sass-sm52 --audit-sass-sm60 --audit-sass-sm61 \
            --audit-sass --audit-sass-sm75 --audit-sass-sm80 --audit-sass-sm86 \
            --audit-sass-sm89 --audit-sass-sm120; do
  ./target/release/dyalith "$flag"
done

# 4. Run offline CPU verification gates (DS4 Turbo + Dyalith Shield)
./target/release/dyalith --verify-ds4-turbo
./target/release/dyalith --pr52-verify
```

Expected linkage & Volta `sm_70` static SASS audit output:

```text
$ ldd target/release/dyalith
    linux-vdso.so.1
    libgcc_s.so.1 => /usr/lib/libgcc_s.so.1
    libm.so.6     => /usr/lib/libm.so.6
    libc.so.6     => /usr/lib/libc.so.6
    /lib64/ld-linux-x86-64.so.2

$ ./target/release/dyalith --audit-sass
=== VOLTA sm_70 STATIC SASS AUDITOR (--audit-sass, ZERO CUDA / ZERO nvdisasm) ===
  Kernels audited : 382
  Instructions    : 133592 (2087.4 KiB raw sm_70 SASS)
  Min GPR headroom: 0 (tightest: sass_hmma_16x16x16_sm70 (max=R29, regs=32))
  PASS: 0 violations across all 382 kernels
```

---

## Why Dyalith

- **Unmodified `SafeTensors` & `GGUF` — Beyond Legacy CUDA Limits:** Loads stock Hugging Face `SafeTensors` shards (and `GGUF`) directly with zero offline conversion or Python tooling, executing native **`MXFP4` (`E2M1` + `E8M0`)**, deterministic **`BF16`**, and **`FP4` / `TurboQuant` KV** on 2017 `sm_70` Volta GPUs where official CUDA / cuBLAS lack native `MXFP4` and `BF16` Tensor Core support (normally gated to Ampere `sm_80` / Blackwell `sm_100`).
- **Bit-Exact Associative `MXFP4` MoE (`0 ULP`):** Dyadic `P=4` 2-bit math, a 256 KiB deterministic `BF16` SiLU LUT, and associative integer superaccumulators (`BinnedAcc16`) deliver **0 / 5,120 diffs (`0 ULP`)** across GPUs, `AVX-512 VNNI` CPU workers, and batch sizes `M = 1..32`.
- **Direct-to-Silicon GPU Execution:** Talks straight to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` via Linux `ioctl`, MMIO `BAR0` doorbells, dual Copy Engine async DMA, GPU-resident Zero-Host AllReduce, and hand-assembled 128-bit `sm_70` SASS.
- **Statically Checked Machine Code (`--audit-sass`):** Decodes and audits every emitted 128-bit SASS instruction across all 382 Volta `sm_70` kernels (top-2 reserved ITS GPRs, vector register alignment, `TABLES_opex` scheduling, `.reuse` legality, branch bounds, SMEM/barrier limits) with **0 violations** and zero `nvdisasm` — 657 audited kernels across 10 architectures.
- **Production Scale on Live Silicon (`1M–10.5M` Context):** Executes unmodified 476 GiB Native 4-bit `MXFP4` `DeepSeek-V4.1-Flash-1214` (40 layers, 384+1 experts, 3-layer `DSpark`, 189.17 GiB `Engram`, 1M `FP4` KV) and `IQ2_XXS` `Maya-S` up to **10.5M (`10,485,760`) `TurboQuant` context** on 4× 32 GiB Volta PCIe Gen3 GPUs with **0 XIDs** and **0 / 0 / 0 / 0 ECC errors**.
- **Integrated Security & Live Telemetry:** Ships pure-Rust OpenAI/SSE serving + embedded zero-CDN WebUI, `dyalith-shield` (KV provenance tracking, quarantined Q-LLM grammar, trusted plan fork, egress tool firewall), and `dyatop` (live `btop`-style Braille-waveform monitor).

### Beyond Legacy CUDA on 2017 Volta (`sm_70`)

| Capability | Legacy CUDA / cuBLAS on Volta (`sm_70`) | Dyalith (Pure Rust · 0 CUDA) |
| --- | --- | --- |
| **Native `MXFP4` (`E2M1`+`UE8M0`)** | Unsupported (gated to Blackwell `sm_100`+) | Native `sm_70` SASS `P=4` 2-bit unpack → `HMMA.884`, **876 GB/s** (~97% HBM2), **0 ULP** |
| **`FP8 E4M3FN` + `UE8M0` (32×32)** | Unsupported (gated to Ada/Hopper `sm_89`/`sm_90`+) | Hand-emitted `sm_70` FP8 `HMMA` kernels (`16×16×128` / `16×32×128`), zero FP16 upcast |
| **Native `BF16` Tensor Cores** | Unsupported (gated to Ampere `sm_80`+); errors or forces FP16/FP32 cast | Native `sm_70` `BF16` `HMMA` (`64×64×32`, `16×32×64`) + exact 256 KiB `BF16` SiLU LUT |
| **Direct `SafeTensors` & `GGUF`** | Requires Python, PyTorch, CUDA toolkit, or offline conversion | Zero-copy `mmap` stock Hugging Face `SafeTensors` + `GGUF` (`F32/F16/BF16/FP8/MXFP4/Q8/Q6/Q4/IQ2_XXS/IQ1_S`), **284.1 tok/s** `IQ2_XXS` |
| **Volta Lifecycle (CUDA 12.8 / 13+)** | Deprecated / dropped by modern CUDA toolchains | Immune: direct Linux `nvidia.ko` `ioctl` + `BAR0` MMIO, **382/382** verified `sm_70` SASS kernels |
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

Dyalith separates **compile-time modularity** (24 crates across 8 acyclic DAG layers, zero-cost static generics) from **runtime deployment** (single static LTO binary with zero IPC overhead).

<details>
<summary><strong>Explore the 24-crate workspace DAG (8 layers, 0 cycles, 0 external crates)</strong></summary>

| Layer | Crate(s) | Role |
| :---: | --- | --- |
| **L0** | `dyalith-core` | Scalar codecs, RFC8259 JSON, IQ2 LUT, multi-arch IR, `IsaBackend`, `ExactnessObligation` |
| **L1** | `dyalith-hal-nvrm`, `dyalith-isa-sm6x`, `dyalith-isa-sm70`, `dyalith-isa-sm75`, `dyalith-isa-sm8x`, `dyalith-isa-sm89`, `dyalith-isa-sm120`, `dyalith-formats`, `dyalith-spec` | `/dev/nvidia*` `ioctl`, `QmdV02_02` & `QmdV05_00`, `GpuHal`, 10-arch SASS assemblers & static auditors (`sm_50`/`52`/`60`/`61`/`70`/`75`/`80`/`86`/`89`/`120a`), SafeTensors/GGUF/EXL3, `ModelArchitecture` |
| **L2** | `dyalith-exact-moe`, `dyalith-config`, `dyalith-shield` | `P=4+2bit` MXFP4 math, `BinnedAcc16`, config & budget planner, prompt-injection & KV provenance defense |
| **L3** | `dyalith-cpu`, `dyalith-kv`, `dyalith-sampling`, `dyalith-tokenizer` | NUMA `AVX-512 VNNI` pool, `1M` FP4 / `10.5M` TurboQuant KV, TreeSpark samplers, BPE + Engram hash |
| **L4** | `dyalith-brain`, `dyalith-runtime` | `#![forbid(unsafe_code)]` SHA-256 `.brain` / `VTKV0001`, multi-arch `arch_dispatch`, `TP=1..4`, Zero-Host AR, `ExpertCachePolicy` |
| **L5** | `dyalith-engine` | 40-layer `DeepSeek-V4.1-Flash` engine (`ds4_engine`) + Blackwell `sm_120a` `Qwen3.5` hybrid GGUF (`qwen35_sm120_engine`), Dense GQA GGUF (`dense_gqa_sm120_engine`: Qwen2.5/Qwen3/Llama-3/Mistral), and native `W4A16_NVFP4`/`FP8`/`BF16` SafeTensors (`nvfp4_sm120_engine`) |
| **L6** | `dyalith-server`, `dyalith-verify`, `dyatop` | Pure-Rust HTTP/1.1 + SSE OpenAI server (Volta `Ds4Engine` + Blackwell `--serve-sm120`), WebUI, Volta & Blackwell silicon suites, live `btop`-style console monitor |
| **L7** | `dyalith-cli` (root `.`) | Thin CLI entrypoint for `dyalith` binary and `libvolta_tc_nocuda.a` C-ABI |

</details>

---

## Verified Production Benchmarks

> **Full live-silicon benchmark ledger:** See **[BENCHMARKS.md](BENCHMARKS.md)** (also at **[dyalith.ai/benchmarks](https://dyalith.ai/benchmarks)**) for the complete hardware matrix, 10-architecture audit split, 4-way Hermes stress logs, `Qwen3.5`/`Qwen3.8`/`Qwen4` matrices, `DeepSeek-V4.1-Flash` 3-arm A/B, and Pascal GTX 1070 results.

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
- **Warm Boot:** Full 4-GPU boot completes in 169–180 s (`VTQ2DSP1` SHA-256 `Q2` DSpark cache loads in ~3.2 s; `VTKV0001` shared-memory hot-KV recovery completes in ~3.0 s).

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

Full 32-layer hybrid architecture (**24 Gated DeltaNet recurrent layers + 8 Full Gated GQA `d=256` layers with QK-Norm, partial NeoX RoPE, 8-warp Split-K FlashDecoding & SMEM-tiled `Br=8` causal FlashAttention + 248K vocab LM head + 2-stage GPU argmax**), losslessly repacked from stock `Q4_K_M` GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` → `5.20 GiB` weights + `260.7 MiB` state in `1.97 s`), executing **349 fused pure-Rust `sm_120a` SASS ops per token** via `ReplayTemplate` + `QmdV05_00::DEPENDENT_QMD` hardware chaining, fused `M=1` `gate||up+SwiGLU` GEMV, GPU-resident `Q4` embeddings, pinned sysmem token I/O (0 CE DMAs/tok), **L2-weight-local `64×64×64` `LDSM.16.M88.4` + `Q4/Q5/Q6/Q8 × Q8_1 → IMMA.16832.S8.S8` INT8 Tensor Core prefill** (exceeding RTX 5080's entire BF16 peak at **122.9 TF** Q4 / **116.8 TF** Q5) + 4-row-per-warp `deltanet_slim_multi` + 2D time-tiled `conv1d_silu_multi` + `vec4` `swiglu_packed`, **V100S-ported `SamDrafter` lossless speculative decoding** verified in a single GDDR7 pass via fused `M = 16 / 32` `HMMA.16816` kernels, **`Q8_G32` 3.56× compressed KV cache** (up to 128K context ceiling), **tenant-isolated host-RAM prefix cache + OpenAI `tools`/`tool_calls` zero-leak SSE serving (`--serve-sm120`)**, plus **native Blackwell Dense GQA GGUF (`--sm120-gqa`: Qwen2.5/Qwen3/Llama-3/Mistral)** and **native `W4A16_NVFP4` + `FP8_E4M3` + `BF16` SafeTensors (`--sm120-nvfp4`)** (**88 audited `sm_120a` kernels**):

| Engine / Mode | Backend & Workload | Throughput | Latency | Notes |
| --- | --- | ---: | ---: | --- |
| **Dyalith `--sm120-qwen35`** (Raw `M=1` `tg128`, 0 spec) | Pure Rust `sm_120a` (**0 CUDA, 0 crates**) | **140.99 tok/s** | **7.09 ms/tok** | **+14.2%–18.3% vs `llama-bench` CUDA**, **786.6 GB/s** GDDR7 (**81.9%** peak); `141.53` Run 1 / `143.51` cold chat |
| **`llama.cpp` `llama-bench`** (`-ngl 99 -n 128 -r 3`) | CUDA + cuBLAS + CUDA Graphs (`tg128`) | 119.16–123.5 tok/s | 8.10–8.39 ms/tok | Stock `llama.cpp` CUDA on identical RTX 5080 & GGUF |
| **Dyalith Fused `IMMA` Prefill** (`pp128`) | Pure Rust `sm_120a` (`LDSM` + `IMMA.16832.S8`) | **4,792.3 tok/s** | **26.71 ms** | **+13.3% faster than `llama-bench` CUDA (`4,231 ± 644 tok/s`)**, 0 BF16 weight VRAM |
| **Dyalith Fused `IMMA` Prefill** (`pp512`) | Pure Rust `sm_120a` (`LDSM` + `IMMA.16832.S8`) | **6,623.1 tok/s** | **77.31 ms** | **+9.5% faster than `llama-bench` CUDA (`6,047 ± 482 tok/s`)**, L2-local CTA scheduling |
| **Dyalith `SamDrafter`** (`CHAT COLD`, lossless spec) | Pure Rust `sm_120a` (cold prose, 60 toks) | **143.70 tok/s** | **6.96 ms/tok** | **0% slowdown** vs `143.51 tok/s` raw `M=1` (`1.03×/step`, **100% exact greedy parity**) |
| **Dyalith `SamDrafter`** (`CODE EDIT`, `SuffixDecoding`) | Pure Rust `sm_120a` (fused `M=16/32` HMMA) | **1,009.83 tok/s** | **0.99 ms/tok** | **7.30×** vs raw `M=1` (`11.58×/step`, `M1=8 M16=3 M32=8 rb=4`, **100% exact parity**, **`6,165 tok/s`** prefill) |
| **Dyalith `COPY_FIRST`** (OpenAI `prediction`) | Pure Rust `sm_120a` (fused `M=16/32` HMMA) | **1,164.87 tok/s** | **0.86 ms/tok** | **8.42×** vs raw `M=1` (`12.94×/step`, **100% exact parity**; **807.6 tok/s** live over HTTP SSE `--serve-sm120`) |

#### Blackwell (`sm_120a`) Kernel & Synthetic Transformer Suites (`0 CUDA`)

| Suite / Kernel | Shape / Workload | Precision / Exactness | Measured Speed | Notes |
| --- | --- | --- | ---: | --- |
| **`OMMA.SF.16864`** (`--sm120-suite`) | `4096×4096×16384` / `4096³` MXFP4 | **`0.00e0`** (**2.15B** MMAs / 0 err) | **429.61 / 404.93 TFLOP/s** | `1.280 / 0.339 ms`, `regs=128`, 2 CTAs/SM, `FpCharacterizationGate` cleared |
| **`IMMA.16832.S8`** (`--sm120-suite`) | `4096³` INT8 GEMM (`128×128×64`) | **`0 ULP`** exact `s8×s8→s32` | **291.96 TOP/s** (`0.471 ms`) | `regs=128`, 2 CTAs/SM, `ExactnessObligation` proven |
| **`HMMA.16816.F32`** (`--sm120-suite`) | `4096³` FP16 / BF16 GEMM | **`0.00e0`** exact vs FP32 | **102.47 / 102.43 TFLOP/s** | `1.341 / 1.342 ms`, `regs=128`, 2 CTAs/SM |
| **Fused `64×64×64` `Q4/5/6 × Q8_1` `IMMA`** (`--sm120-qwen35`) | `512×4096×4096` `LDSM` + `IMMA.16832.S8` + `I2FP` | `q8_err = 8.6e-8..7.6e-6` | **122.9 / 116.8 / 88.0 TFLOP/s** | `4 CTAs/SM`, `20 KiB` SMEM, L2-local CTA grid, **Q4/Q5 exceed BF16 TC peak (`112.6 TF`)** |
| **Fused `64×64×32` Quant→HMMA** (`--sm120-qwen35`) | `512×4096×4096` `Q4`/`Q5`/`Q6` → `HMMA.16816.BF16` | **`diff = 0.00e0`** | **82.6 / 80.8 / 66.0 TFLOP/s** | `5 CTAs/SM`, `16 KiB` SMEM, true double-buffered, **0 BF16 weight VRAM** (`59.4 TF` Q4 at `M=128`) |
| **Fused `128×128×32` Quant→HMMA** (`--sm120-qwen35`) | `512×4096×4096` `Q4`/`Q5`/`Q6` → `HMMA.16816.BF16` | `max_abs = 2.86e-5` | **72.8 / 71.8 / 67.7 TFLOP/s** | `2 CTAs/SM`, `32 KiB` SMEM, wave-selected for `cta_128 >= 384`, **0 BF16 weight VRAM** |
| **Fused `M=16/32` Quant→HMMA** (`--sm120-qwen35`) | `4096×4096` `Q4`/`Q5`/`Q6` → `HMMA.16816.BF16` | `max_abs = 4.20e-5..4.96e-5` | **`14.5 / 23.1 µs`** (`Q4`) | **724 GB/s** (`M=16`) / **455 GB/s** (`M=32`) single-pass GDDR7, double-buffered XOR SMEM |
| **Quantized GEMVs (`Q4`/`Q5`/`Q6`/`Q8`)** (`--sm120-qwen35`) | `32768×4096` uncached (>64 MiB L2) | `max_abs = 1.18e-5..1.07e-4` | **890.6–900.1 GB/s GDDR7** | **92.8%–93.8%** of peak GDDR7 (zero-`I2FP` IEEE-754 unpack + 0-conflict SMEM `x`-tile) |
| **`deltanet_step` + `prep/slim`** (`--sm120-qwen35`) | `32H × 128 × 128` Gated DeltaNet (`M=1` / `M≥2`) | `max_abs = 1.02e-8 / 2.24e-8` | **`3.94 µs`** (`M=1`) | Register-resident state recurrence (`M≥2` splits L2-norm+`MUFU` out of recurrence) |
| **`gemv_bf16_f32_sm120`** (`--sm120-ops`) | `14336×4096` BF16 decode GEMV | `max_abs = 2.21e-6` | **899.5 GB/s GDDR7** (`130.6 µs`) | **93.7%** of RTX 5080 960 GB/s peak |
| **`attention_causal_multi` (Split-K)** (`--sm120-qwen35`) | `16Q/4KV`, `d=256`, 8-warp Split-K | `max_abs = 2.98e-8..5.96e-8` | `8,320 B` SMEM | Multi-token causal FlashDecoding + fused sigmoid gate |
| **`Q8_G32` KV + `d=256` Split-K / `Br=8`** (`--sm120-qwen35`) | Per-32-elem INT8 KV (3.56× smaller, 128K ctx) | `splitk = 1.86e-8`, `br8 = 3.35e-8` | 3 live `sm_120a` kernels | `q_err = 1.97e-3` (exact INT8 rounding) |
| **Native `d=128` GQA + `NVFP4`/`FP8`/`BF16`** (`--sm120-native-verify`) | 10 kernels: NeoX/QK-norm/Interleaved RoPE, `d=128` Split-K/`Br=8`, `W4A16_NVFP4`, `FP8_E4M3`, `BF16` | `gemv = 0.00e0..8.94e-8`, `hmma = 3.51e-4..5.27e-3` | **10/10 LIVE PASS** | 3 KiB SMEM `E2M1x2`+`FP8_E4M3` LUTs, feeds `102.7 TF` `HMMA128` |
| **`Sm120GqaEngine` Q8 / BF16** (`--sm120-infer-bench`) | 32L Llama-3-8B (`6.51 / 13.00 GiB`) | `max_abs = 4.47e-6 / 2.15e-6` | **103.66 / 59.06 tok/s** | **724.1 / 824.5 GB/s** GDDR7 (85.9% peak), `513` kernels / 1 doorbell |
| **PCIe DMA (`0xCAB5`)** (`--probe`) | 16 MiB H2D / D2H roundtrip | **bit-exact** | **43.14 / 51.41 GB/s** | Dual dedicated async Copy Engines |

### Live Pascal (`sm_61`) Silicon Benchmarks (GTX 1070 8 GB, 0 CUDA)

| Model / Format | Backend | Decode Speed | Notes |
| --- | --- | ---: | --- |
| **`Qwen3.5-9B-Q4_K_M`** (GGUF) | Pure Rust `sm_61` (**0 CUDA, 0 crates**) | **33.03–35.57 tok/s** | Live GP104 hazard fixes (`yield`, `RRO.EX2`, `CVT` stall) + `SealKV4` auto KV |
| **`Qwen3.5-0.8B` (SafeTensors BF16)** | Pure Rust `sm_61` (**0 CUDA, 0 crates**) | **117.15–129.52 tok/s** | Direct unmodified SafeTensors BF16 on 2016 Pascal |

### Live Volta (`sm_70`) `Qwen3.5` / `Qwen3.8` vs `llama.cpp` CUDA (`95/95` Live Kernels PASS)

| Model / Format | `tg128` (`TP=1`) | `tg128` (`TP=4`) | `pp512` (`TP=4`) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`Qwen3.5-9B-Q4_K_M`** | **145.59 tok/s** (**+31.1%** vs `llama.cpp` CUDA) | **247.70 tok/s** (**2.31×** vs `llama.cpp` CUDA) | **2,948.45 tok/s** (**+4.2%** vs `llama.cpp` CUDA) | `CHUNK_M=512` `HMMA.884` + coalesced BF16 3-peer AllReduce, `16/16` greedy parity |
| **`Qwen3.5-27B-UD-IQ4_XS`** (`13.00 GiB`) | **54.03 tok/s** (**+30.7%** vs `llama.cpp` CUDA) | **101.14 tok/s** (**2.47×** vs `llama.cpp` CUDA) | **1,137.35 tok/s** (**+40.4%** vs `llama.cpp` CUDA) | Native `IQ4_XS` dequant-to-FP16 + `HMMA.884`, `16/16` greedy parity |
| **`Qwen3.5-9B-BF16`** | **1,972 tok/s** (`pp512`) | **155.02 tok/s** (**2,461.5 GB/s** agg HBM2) | **2,822.88 tok/s** | Direct zero-scratch BF16 `HMMA.884 64×64×32`, `16/16` greedy parity |

Live 4-way Hermes Agent verification: **`4/4 EXACT`** tool-call completions in **`32 s`** / **`41 s`** on 4× V100 PCIe Gen3 (0 CUDA, 0 XIDs).

### Live 4× V100 Head-to-Head: `Qwen4-35B-A3B-Q8_0` (`qwen4exp`, 0 CUDA vs CUDA)

| Engine | Backend | `tg128` Decode | `pp512` | `pp2048` | VRAM / GPU | Load Time |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| **Dyalith (`--qwen35moe`)** | Pure Rust `sm_70` (**0 CUDA, 0 crates**) | **`112.02 tok/s`** (`8.93 ms/tok`) | `109.58 tok/s` (`4,672.4 ms`, token-by-token) | `106.57 tok/s` (`19,217.8 ms`, token-by-token) | `9.41 GiB × 4` (+383.9 MiB state) | `6.97 s` (warm) / `329.56 s` (cold HDD) |
| **`llama.cpp-qwen4` (`b1-525dba5`)** | CUDA + cuBLAS (`-ngl 99 -sm layer`) | `87.4 tok/s` (`79.7–84.3` other prompts) | **`1,294.6 t/s`** | **`2,466.7 t/s`** | `9,780 / 9,832 / 8,942 / 7,712 MiB` | ~10–15 s |
| **`llama.cpp` CUDA** | CUDA + cuBLAS | Unsupported | Unsupported | Unsupported | `unknown pre-tokenizer type: 'qwen4'` | — |
| **Strata (`strata-native` v0.1.45.7)** | CUDA 12 | Shape mismatch | Shape mismatch | Shape mismatch | `layer 0 blob is 3342336 B but its formats make 5222400` (`ff_exp=800` build; `strata-qwen4-runtime` absent) | — |
| **`strata-inkling` (`v0.1.71`)** | CUDA 12.9 | Unsupported | Unsupported | Unsupported | `Inkling-2-Mini Shape Engine` (`unknown option: --pack`) | — |

Dyalith decode runs **+28.2% to +32.9% faster** than `llama.cpp-qwen4` CUDA on identical 4× V100 GPUs and GGUF weights. Batched Tensor-Core prefill for `qwen35moe`/`qwen4exp` is planned next.

### Live 4× V100 A/B: `DeepSeek-V4.1-Flash` Maya-S `IQ2_XXS` (`DYALITH_DS4_FUSED=0` vs `1`)

| Arm | Boot Time | `parity` (`8` tok) | `tg128` (`128` tok) | `pp512` (`685` prompt tok) | VRAM / GPU | Parity vs A |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **A: `DYALITH_DS4_FUSED=0`** | `76.26 s` | `79.58 tok/s` (`ar=4.091 ms`) | `74.36 tok/s` (`acc=2.67`, `ar=2.628 ms`) | `813.73 tok/s` (`dt=1.066 s`, uncached) | `32,102 MiB × 4` | baseline |
| **B: `DYALITH_DS4_FUSED=1`** | `76.37 s` | **`85.05 tok/s`** (`ar=3.747 ms`) | **`76.00 tok/s`** (`acc=2.78`, `ar=2.546 ms`) | `dt=0.290 s` (prefix-cache hit) | `32,102 MiB × 4` | **exact match** (`parity`, `tg128`) |
| **B2: `FUSED=1 --mtp-pruned-vocab 40500`** | `76.34 s` | **`85.12 tok/s`** (`ar=3.831 ms`) | `75.19 tok/s` (`acc=2.72`, `ar=2.598 ms`) | `dt=0.287 s` (prefix-cache hit) | `32,102 MiB × 4` | exact match (`parity`) |

All 3 arms reported `zero_cuda: true`, `engine_ready: true`, `120` `/api/metrics` keys, **0 XIDs**, and released all 4 V100 GPUs to `1 MiB` on shutdown. Arms B and B2 used the live-silicon fix in `ds4_turbo_sm70.rs` (`L593`/`L739` `stall(1)` → `stall(6)` before `imad`).

---

## 10-Architecture Matrix

All 10 NVIDIA architectures compile cleanly from pure Rust (`std`-only) and pass offline static SASS audits with **0 violations** (**657 total kernels**).

| Arch | Generation | Audited Kernels | Status | Community Verify Commands |
| --- | --- | ---: | --- | --- |
| **`sm_50`** | Maxwell (GM107/GM108: GTX 750 Ti) | 20 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm50` · `--verify-maxwell` |
| **`sm_52`** | Maxwell (GM200/204/206: GTX 980 Ti, M40) | 20 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm52` · `--verify-maxwell` |
| **`sm_60`** | Pascal (GP100: Tesla P100 12/16 GB) | 21 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm60` · `--verify-pascal` |
| **`sm_61`** | Pascal (GP102/104/106: GTX 1070, 1080 Ti, P40) | 23 | **`[LIVE SILICON VERIFIED]`** (GTX 1070 8 GB) | `--audit-sass-sm61` · `--verify-pascal` |
| **`sm_70`** | Volta (GV100: V100 / V100S / PG500) | **382** | **`[LIVE SILICON VERIFIED]`** (4× V100 32 GiB) | `--audit-sass` · `--qwen35-verify` · `--verify-qwen35moe` |
| **`sm_75`** | Turing (TU10x/TU11x: T4, RTX 2080 Ti, CMP 30/40/50HX) | 30 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm75` · `--verify-turing` |
| **`sm_80`** | Ampere (GA100: A100 40/80 GB, A30, CMP 170HX) | 24 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm80` · `--verify-ampere` |
| **`sm_86`** | Ampere (GA102..107: RTX 3090, A6000, A40, A10) | 23 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm86` · `--verify-ampere` |
| **`sm_89`** | Ada Lovelace (AD10x: RTX 4090/4060, L40S, L4, FP8 `QMMA`) | 26 | `[STATICALLY-AUDITED + NVDISASM-VERIFIED — CALL FOR SILICON TESTERS]` | `--audit-sass-sm89` · `--verify-ada` |
| **`sm_120a`** | Blackwell (GB20x: RTX 5080 / 5090 / PRO) | **88** | **`[LIVE SILICON VERIFIED]`** (RTX 5080 16 GiB) | `--audit-sass-sm120` · `--sm120-suite` · `--sm120-native-verify` · `--serve-sm120` |

If you own Maxwell, Tesla P100, Turing, Ampere, or Ada Lovelace hardware on Linux, please run the matching `--verify-*` command and share the output in a GitHub issue.

---

## Operate and Serve

```bash
# Inspect CLI options and version
./target/release/dyalith --help
./target/release/dyatop --help

# Start OpenAI/SSE server and embedded WebUI (default: http://localhost:8091)
./target/release/dyalith --serve --config ~/.config/dyalith/config.json

# Start Blackwell sm_120a OpenAI/SSE + WebUI server directly on a Qwen3.5 GGUF (0 CUDA, live dyatop compatible)
./target/release/dyalith --serve-sm120 Qwen3.5-9B-Q4_K_M.gguf --host 127.0.0.1 --port 8091
# (Passing a Qwen3.5 .gguf file to `--serve --model-dir Qwen3.5-9B-Q4_K_M.gguf` also auto-routes to Blackwell when present)

# Launch live btop-style console monitor (works with both Volta --serve and Blackwell --serve-sm120)
./target/release/dyatop --url http://localhost:8091 --theme classic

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
./target/release/dyalith --sm120-gqa Qwen2.5-7B-Instruct.Q4_K_M.gguf --prompt "Explain GPUs:" --max-new 128 # Native Dense GQA GGUF (Qwen2.5/Qwen3/Llama-3/Mistral)
./target/release/dyalith --sm120-nvfp4 Ornith-1.5-9B-NVFP4/ --prompt "Explain GPUs:" --max-new 128 # Native W4A16_NVFP4 + FP8 + BF16 SafeTensors (0 CUDA)
./target/release/dyalith --sm120-native-verify            # Live silicon verify of all 10 Blackwell Dense GQA & NVFP4/FP8/BF16 kernels
./target/release/dyalith --pr39-verify --gpu 0            # Volta sm_70 silicon verification
./target/release/dyalith --pr36-verify
```

Deployment helpers live in `contrib/` (systemd user unit, example preset, and reference 4× Volta Linux PCIe/NUMA tuning).
C++20 callers can include `include/volta_tc_nocuda.h` and link `target/release/libvolta_tc_nocuda.a` (`-lpthread -ldl -lm`).

---

## Foundations

The table below shows the highest-impact scientific works behind Dyalith in sequence from highest to lowest effect. See **[FOUNDATIONS.md](FOUNDATIONS.md)** for the full ranked table of 57 works with crate links and priority notes.

| Rank | Country | Author | Year | Work | Effect on Dyalith |
| --- | --- | --- | --- | --- | --- |
| 1 | 🇨🇳 China | DeepSeek-AI | 2026 | *DeepSeek-V4.1-Flash* (`arXiv:2609.19969`) | 40-layer MoE backbone, CED skip, CSA2 index, 288-byte FP4 KV, DSpark, and Engram |
| 2 | 🇺🇸 USA | Z. Jia, M. Maggioni, B. Staiger, and D. P. Scarpazza | 2018 | *Dissecting the NVIDIA Volta GPU Architecture* (`arXiv:1804.06826`) | Volta `sm_70` latencies, `.reuse` rules, and `HMMA.884` layouts for 382 SASS kernels |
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

Full ranked bibliography (Ranks 1–57): **[FOUNDATIONS.md](FOUNDATIONS.md)** — also at **[dyalith.ai/foundations](https://dyalith.ai/foundations)**.

Contributors and open-source engineering adaptations are credited separately in **[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)**. Release attribution rules live in **[.agents/rules/release-attribution.md](.agents/rules/release-attribution.md)**.

---

## Security & License

- **Security:** See [SECURITY.md](SECURITY.md) for vulnerability disclosure and operator hardening guidance.
- **License (Source-Available):** Licensed under the **MIT + No Claude or OpenAI License (`MIT-NoClaude-OpenAI-1.0`)** (`SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`). This is a source-available license (not OSI-approved open source) that grants MIT-style permissions to everyone except Anthropic and OpenAI as defined in Section 2. See [LICENSE](LICENSE) for full terms and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream format and ABI attributions.

---

<div align="center">
  <sub>Created by Copersil.</sub>
</div>
