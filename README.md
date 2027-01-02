<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
  <img alt="Dyalith: Bare-Metal, Bit-Exact AI Inference Engine" src="assets/hero-dark.svg" width="880">
</picture>

<br/>

[![CI](https://github.com/dyalith/dyalith/actions/workflows/ci.yml/badge.svg)](https://github.com/dyalith/dyalith/actions/workflows/ci.yml)
![Pure Rust](https://img.shields.io/badge/Rust-std--only%20%C2%B7%200%20crates-ea580c?style=flat-square&logo=rust&logoColor=white)
![Zero CUDA or ROCm](https://img.shields.io/badge/CUDA%20%2F%20ROCm-0%20libs%20%C2%B7%200%20ptxas-0891b2?style=flat-square)
![ISA Audit](https://img.shields.io/badge/ISA%20Audit-841%20kernels%20%C2%B7%2017%20archs%20PASS-0e7490?style=flat-square)
[![License: MIT-NoClaude-OpenAI-1.0](https://img.shields.io/badge/License-MIT--NoClaude--OpenAI--1.0-dc2626?style=flat-square)](LICENSE)

<h4>
  <a href="https://dyalith.ai">Website</a> &nbsp;·&nbsp;
  <a href="#check-in-30-seconds">Quick Check</a> &nbsp;·&nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#17-architecture-matrix">17-Arch Matrix</a> &nbsp;·&nbsp;
  <a href="#foundations">Foundations</a> &nbsp;·&nbsp;
  <a href="ACKNOWLEDGMENTS.md">Acknowledgments</a> &nbsp;·&nbsp;
  <a href="#operate-and-serve">Serve</a> &nbsp;·&nbsp;
  <a href="SECURITY.md">Security</a> &nbsp;·&nbsp;
  <a href="LICENSE">License</a>
</h4>

</div>

---

**Dyalith** bypasses CUDA and ROCm to run AI models directly on Linux GPUs. It builds native SASS and AMDGPU ISA assemblers, ELF64 emitters, and offline auditors for **17 architectures across NVIDIA and AMD** (**841 kernels**, **0 violations**). It includes an OpenAI/SSE server, prompt-injection defense (`dyalith-shield`), and the `dyatop` console tool.

The **28-crate** workspace (`27` crates plus the root CLI) doesn't use external crates, Python, CUDA, or ROCm libraries (`libcuda`, `libcublas`, `libcudart`, `libnccl`, `ptxas`, `rocm`, `hip`, `hsa`, `llvm`). It talks straight to `/dev/nvidiactl`, `/dev/nvidia*`, `/dev/nvidia-uvm`, and `/dev/kfd` through Linux `ioctl`, MMIO doorbells, and HSA AQL packets.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
  <img alt="Dyalith measured benchmarks on NVIDIA Volta vs CUDA and cuBLAS" src="assets/benchmarks-dark.svg" width="880">
</picture>
</div>

> [!NOTE]
> **Hardware Status (v0.5.1):** **7 architectures run LIVE on physical GPUs** (`6` NVIDIA and `1` AMD). Those are `sm_61`, `sm_70`, `sm_80`, `sm_86`, `sm_89`, `sm_120a`, and AMD `gfx950` (Instinct MI350X).
> **10 architectures pass static audit and need hardware testers**: `sm_50`, `sm_52`, `sm_60`, `sm_75`, `gfx906`, `gfx90a`, `gfx942`, `gfx1030`, `gfx1100`, and `gfx1200`.
> **CPU-only checks work without a GPU:** run all **541 unit tests**, `ldd` linkage checks, **17** static audits (**841 kernels**, **0 violations**), `--verify-ds4-turbo`, and `--pr52-verify` offline.

---

## Check in 30 Seconds

Run these commands without CUDA, ROCm, Python, or crates.io downloads:

```bash
# 1. Run all 541 workspace unit tests (warnings denied)
RUSTFLAGS="-D warnings" cargo test --workspace

# 2. Build the universal 17-arch binary (14.0 MiB) and confirm zero GPU runtime libs
RUSTFLAGS="-D warnings" cargo build --release --bin dyalith
grep -c 'source =' Cargo.lock || true   # must be 0
ldd target/release/dyalith

# 3. Audit all 665 NVIDIA SASS kernels (10 archs) and 176 AMD ISA kernels (7 archs)
for flag in --audit-sass-sm50 --audit-sass-sm52 --audit-sass-sm60 --audit-sass-sm61 \
            --audit-sass --audit-sass-sm75 --audit-sass-sm80 --audit-sass-sm86 \
            --audit-sass-sm89 --audit-sass-sm120 --audit-amd; do
  ./target/release/dyalith "$flag"
done

# 4. Auto-detect installed NVIDIA or AMD GPUs and run matching hardware checks
./target/release/dyalith --probe
./target/release/dyalith --verify
```

Expected linkage and static audit output:

```text
$ ldd target/release/dyalith
    linux-vdso.so.1
    libgcc_s.so.1 => /lib/x86_64-linux-gnu/libgcc_s.so.1
    libm.so.6     => /lib/x86_64-linux-gnu/libm.so.6
    libc.so.6     => /lib/x86_64-linux-gnu/libc.so.6
    /lib64/ld-linux-x86-64.so.2

$ ./target/release/dyalith --audit-sass
  Kernels audited : 384
  Instructions    : 133768 (2090.1 KiB raw sm_70 SASS)
  Min GPR headroom: 0 (tightest: sass_hmma_16x16x16_sm70 (max=R29, regs=32))
  PASS: 0 violations across all 384 kernels

$ ./target/release/dyalith --audit-amd
  HAL (dyalith-hal-amdkfd): PASS (0 violations)
  ISA totals: gfx906=24, gfx90a=24, gfx942=26, gfx950=30, gfx1030=24, gfx1100=23, gfx1200=25
[PASS] 176/176 kernels across 7 AMD archs passed static audit with 0 violations!
```

### Modular Slim Builds

Build only the backend your hardware needs:

| Profile | Cargo Flags | Binary Size | Live Check |
| --- | --- | ---: | --- |
| **AMD CDNA lean** | `--no-default-features --features amd-cdna,verify` | **914 KiB** | **7/7 PASS** on Instinct MI350X (`gfx950`) |
| **NVIDIA Volta** | `--no-default-features --features nvidia-sm70` | **8.2 MiB** | Volta `sm_70` engine and server |
| **Universal (all 17 archs)** | default (`all`) | **14.0 MiB** | Down from `18.8 MiB`; **7/7 PASS** on MI350X, **12/12 PASS** on A100 |

---

## Why Dyalith

- **One Binary for NVIDIA and AMD:** `--probe`, `--verify`, and `--serve` detect `/dev/nvidiactl` and `/dev/kfd` automatically without architecture flags.
- **Stock `SafeTensors` and `GGUF` on Legacy Silicon:** Loads unmodified model files and runs native `MXFP4`, `BF16`, and `FP4` KV on 2017 Volta GPUs.
- **Bit-Exact `MXFP4` Math (`0 ULP`):** `P=4` 2-bit math and `BinnedAcc16` accumulators match across GPUs, `AVX-512` CPUs, and batch sizes `M = 1..32`.
- **Direct Kernel I/O:** Uses `/dev/nvidia*` and `/dev/kfd` directly via MMIO doorbells, Copy Engine DMA, `BAR1` P2P AllReduce, and HSA AQL queues.
- **Audited Machine Code:** Checks every emitted SASS and AMD ISA kernel offline for hazards, registers, branches, and spills (`841 / 841`, `0` violations).
- **10.5M Context and Defense:** Runs 476 GiB `DeepSeek-V4.1-Flash-1214` on 4x V100 PCIe 32 GiB with `dyalith-shield` and `dyatop`.

### Beyond Legacy CUDA on 2017 Volta (`sm_70`)

| Capability | Legacy CUDA / cuBLAS on Volta | Dyalith (Pure Rust · 0 CUDA) |
| --- | --- | --- |
| **Native `MXFP4` (`E2M1`+`UE8M0`)** | Unsupported (gated to Blackwell `sm_100`+) | Native `sm_70` SASS `P=4` unpack to `HMMA.884`, **876 GB/s**, **0 ULP** |
| **`FP8 E4M3FN` + `UE8M0`** | Unsupported (gated to Ada/Hopper) | Native `sm_70` FP8 `HMMA` kernels, zero FP16 upcast |
| **Native `BF16` Tensor Cores** | Unsupported (gated to Ampere `sm_80`+) | Native `sm_70` `BF16` `HMMA` plus exact 256 KiB `BF16` SiLU table |
| **Direct `SafeTensors` and `GGUF`** | Needs Python or offline conversion | Zero-copy `mmap` stock files, **284.1 tok/s** `IQ2_XXS` |
| **Volta Support (CUDA 13+)** | Dropped by newer CUDA releases | Immune: direct `nvidia.ko` `ioctl` and **384/384** audited `sm_70` kernels |
| **2-Bit Ternary GEMM** | No native 2-bit Tensor Core kernel | **77.94 TF** (+19.1% vs cuBLAS FP16), **97.01 eff TF** (1.48x) `X@X^T` |
| **Multi-GPU (No NVLink)** | NCCL waits on PCIe host sync | Zero-Host PCIe `BAR1` P2P AllReduce (**13.7-38.5 us**, **37x** less wait) |
| **10.5M Context and Security** | Needs a multi-node cluster | **10.5M** TurboQuant KV, 189 GiB pinned `Engram`, `dyalith-shield` |

---

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
  <img alt="Dyalith Direct-to-Silicon Pipeline Architecture" src="assets/architecture-dark.svg" width="880">
</picture>
</div>

Dyalith keeps compile-time crates modular (**28** crates across **8** acyclic layers) and compiles to one static LTO binary.

<details>
<summary><strong>Explore the 28-crate workspace DAG (8 layers, 0 cycles, 0 external crates)</strong></summary>

| Layer | Crate(s) | Role |
| :---: | --- | --- |
| **L0** | `dyalith-core` | Scalar codecs, RFC8259 JSON, IQ2 lookup table, multi-arch IR, `IsaBackend`, `ExactnessObligation` |
| **L1** | `dyalith-hal-nvrm`, `dyalith-hal-amdkfd`, `dyalith-isa-sm6x`, `dyalith-isa-sm70`, `dyalith-isa-sm75`, `dyalith-isa-sm8x`, `dyalith-isa-sm89`, `dyalith-isa-sm120`, `dyalith-isa-vega-rdna2`, `dyalith-isa-cdna`, `dyalith-isa-rdna`, `dyalith-formats`, `dyalith-spec` | `/dev/nvidia*` `ioctl` (`QmdV02_02`, `QmdV02_03`, `QmdV02_04`, `QmdV03_00`, `QmdV05_00`), `/dev/kfd` ABI `1.23` and HSA AQL, 10 NVIDIA SASS assemblers, 7 AMD ISA assemblers, SafeTensors/GGUF/EXL3, `ModelArchitecture` |
| **L2** | `dyalith-exact-moe`, `dyalith-config`, `dyalith-shield` | `P=4+2bit` MXFP4 math, `BinnedAcc16`, memory planner, prompt-injection and KV origin-tag defense |
| **L3** | `dyalith-cpu`, `dyalith-kv`, `dyalith-sampling`, `dyalith-tokenizer` | NUMA `AVX-512 VNNI` pool, `1M` FP4 / `10.5M` TurboQuant KV, TreeSpark samplers, BPE and Engram hash |
| **L4** | `dyalith-brain`, `dyalith-runtime` | `#![forbid(unsafe_code)]` SHA-256 `.brain` / `VTKV0001`, multi-arch `arch_dispatch`, `TP=1..4`, Zero-Host AR, `ExpertCachePolicy` |
| **L5** | `dyalith-engine` | 40-layer `DeepSeek-V4.1-Flash`, `Qwen4`/`Qwen3.5` MoE and dense engines across Volta, Pascal, Turing, Ampere, Ada, and Blackwell (`qwen35_sm120_engine`, `dense_gqa_sm120_engine`, `nvfp4_sm120_engine`) |
| **L6** | `dyalith-server`, `dyalith-verify`, `dyatop` | Pure-Rust HTTP/1.1 and SSE OpenAI server, embedded WebUI, live hardware suites, `btop`-style terminal monitor |
| **L7** | `dyalith-cli` (root `.`) | Auto-detecting `dyalith` CLI binary and `libvolta_tc_nocuda.a` C-ABI |

</details>

---

## Measured Benchmarks (Largest Model First)

> **Full hardware ledger:** See **[BENCHMARKS.md](BENCHMARKS.md)** and **[dyalith.ai/benchmarks](https://dyalith.ai/benchmarks)** for complete tables, `TP=1/2/3/4` Volta scaling, and A100, RTX A4000, L4, MI350X, Blackwell, and Pascal results.

### Summary Results on Live Silicon

Models appear strictly from largest to smallest.

| Model | Size / Type | Hardware | Decode | Highlight |
| --- | --- | --- | ---: | --- |
| **`DeepSeek-V4.1-Flash-1214`** | 476 GiB MoE | 4x V100 PCIe 32 GiB (`sm_70`) | **102.2-284.1 tok/s** | `10.5M` TurboQuant / `1M` FP4 KV; `79.2 tok/s` warm `TP=4` server |
| **`Qwen4-35B-A3B-Q8_0`** | 35B MoE | 4x V100 PCIe 32 GiB (`sm_70`) | **112.0 tok/s** | Beats `llama.cpp-qwen4` CUDA (`87.4 tok/s`, +28.2%) |
| **`Qwen3.8-27B-UD-IQ4_XS`** | 27B Dense | 4x V100 PCIe 32 GiB (`sm_70`) | **101.1 tok/s** | **2.47x** vs `llama.cpp` CUDA (`41.0 tok/s`); **89.2 tok/s** at `TP=3` |
| **`Qwen3.5-9B-Q4_K_M`** | 9B Hybrid | 4x V100 PCIe 32 GiB (`sm_70`) | **247.7 tok/s** | **2.31x** vs `llama.cpp` CUDA (`107.3 tok/s`); **248.1 tok/s** clean re-run |
| **`Qwen3.5-9B-Q4_K_M`** | 9B Hybrid | RTX 5080 16 GiB (`sm_120a`) | **141 tok/s** raw | **6,623 tok/s** 512-tok prompt, **4,792 tok/s** 128-tok prompt; **1,000.1-1,152.3 tok/s** lossless speculative decode |
| **`Qwen3.5-9B-Q4_K_M`** | 9B Hybrid | 2016 GTX 1070 8 GiB (`sm_61`) | **33.0-35.6 tok/s** | Fits in `5.49 GiB` VRAM with SealKV4 auto KV |
| **`Llama-3 8B` (Synthetic GQA)** | 8B Dense | RTX 5080 16 GiB (`sm_120a`) | **103.7 tok/s** Q8 | `59.1 tok/s` BF16; **513 kernels** per doorbell |
| **`Qwen3.5-0.8B` (BF16)** | 0.8B Hybrid | 4x V100 / GTX 1070 | **598.0 / 129.5 tok/s** | `TP=1..4` scaling from `429.3` to `598.0 tok/s` on Volta |

### Blackwell `sm_120a` Additions (v0.5.1)

RTX 5080 (`sm_120a`) includes **88 audited kernels** with these updates from `@Svette`:

- **Fused `LDSM`/`IMMA` prefill:** reaches **6,623 tok/s** (512 tok) and **4,792 tok/s** (128 tok) with `Br=8` FlashAttention.
- **Fused `M=1` SwiGLU GEMV:** reaches **141 tok/s** raw decode on `Qwen3.5-9B-Q4_K_M`.
- **Server features:** adds `Q8_G32` KV cache (128K context) and a 2 GiB tenant-isolated LRU prefix cache (`Sm120PrefixCache`).
- **Streaming and `dyatop`:** adds OpenAI `tool_calls` SSE streaming. Updates `dyatop` for fractional Celsius and NVIDIA/AMD titles.
- **Native model engines:** adds 10 `sm_120a` kernels (`native_models_sm120.rs`), `--sm120-gqa` (GGUF), `--sm120-nvfp4` (SafeTensors), and `--sm120-native-verify`.

### Live Silicon Compute Suites (Zero CUDA, Zero ROCm)

These 4 newly tested GPUs passed bare-metal HAL, DMA, compute, and Matrix/Tensor Core kernel checks. Full LLM benchmarks on these targets are next.

| GPU | Arch | Suite Result | Key Measured Facts |
| --- | --- | --- | --- |
| **AMD Instinct MI350X** (`287.98 GiB` HBM3e) | `gfx950` (CDNA 4) | **7/7 PASS** | `v_mfma_f32_16x16x32_f16` `0.00e0` exact, `63.49 GB/s` GTT (`914 KiB` lean & `13.7 MiB` universal), `rocm/hip/hsa/cuda/llvm_maps=0` |
| **NVIDIA A100 80 GB PCIe** (`0xC6C0`, `QmdV02_04`) | `sm_80` (Ampere DC) | **12/12 PASS** | `DMMA` FP64 64/64 exact, `HMMA` FP16/BF16 & `IMMA` INT8 128/128 exact, `LDGSTS`, DMA `26.73 / 24.94 GB/s` |
| **NVIDIA L4 24 GB** (`0xC9C0`) | `sm_89` (Ada Lovelace) | **11/11 PASS** | All 4 FP8 `QMMA.16832` variants 128/128 exact, `HMMA`, `IMMA`, `LDGSTS`, DMA `13.30 / 13.16 GB/s` |
| **NVIDIA RTX A4000 16 GB** (`0xC7C0`, `QmdV03_00`) | `sm_86` (Ampere) | **PASS** | `smoke`, `vec_add`, `gemv_bf16`, `LDGSTS`, `HMMA` FP16/BF16, `IMMA` INT8 128/128 exact, DMA `12.04 / 13.12 GB/s` |

### Live Silicon Telemetry (`dyatop`)

<div align="center">
  <img alt="dyatop live console capture: 832.9K / 10.5M context, 102.2 tok/s decode at 829K ctx, 4x Volta PCIe with zero CUDA maps" src="assets/dyatop-live-832k.webp" width="880">
  <br/>
  <sub>Unedited <code>dyatop</code> capture (4x Volta 32 GiB PCIe, <code>cuda_maps=0</code>, <code>ECC 0</code>). Active slot: <code>832.9K / 10,485K</code> (<code>1.11M</code> live). Decode: <b>102.2 tok/s</b> at <code>829K</code> ctx, <code>98.5%-99.2%</code> hit rate, <code>189.2 GiB</code> Engram.</sub>
</div>

---

## 17-Architecture Matrix

All **17 architectures** across NVIDIA (**10**, **665** kernels) and AMD (**7**, **176** kernels) pass offline static audits with **0 violations** (**841 total kernels**).

### Live-Tested on Physical GPUs (7 of 17)

| Vendor | Arch | Hardware Tested | Kernels | Scope Tested | Commands |
| --- | --- | --- | ---: | --- | --- |
| **NVIDIA** | **`sm_70`** | 4x Tesla V100 PCIe 32 GiB | **384** | **LIVE**: 476 GiB DeepSeek, 35B Qwen4, 27B, 9B, 0.8B, `TP=1..4` | `--audit-sass` · `--verify` |
| **NVIDIA** | **`sm_120a`** | RTX 5080 16 GiB | **88** | **LIVE**: `6,623 tok/s` prefill, 9B `141 tok/s`, 128K `Q8_G32` KV, prefix cache, tools, Dense GQA & NVFP4/FP8 | `--audit-sass-sm120` · `--sm120-native-verify` · `--serve-sm120` |
| **NVIDIA** | **`sm_80`** | A100 80 GB PCIe (`QmdV02_04`) | **24** | **LIVE (12/12 PASS)**: HAL, DMA, `DMMA`/`HMMA`/`IMMA`, `LDGSTS` | `--audit-sass-sm80` · `--verify-ampere` |
| **NVIDIA** | **`sm_86`** | RTX A4000 16 GB (`QmdV03_00`) | **23** | **LIVE (PASS)**: HAL, DMA, `HMMA`/`IMMA`, `LDGSTS` | `--audit-sass-sm86` · `--verify-ampere` |
| **NVIDIA** | **`sm_89`** | NVIDIA L4 24 GB | **30** | **LIVE (11/11 PASS)**: 4x FP8 `QMMA.16832`, `HMMA`/`IMMA`, `LDGSTS`, DMA | `--audit-sass-sm89` · `--verify-ada` |
| **NVIDIA** | **`sm_61`** | 2016 GTX 1070 8 GiB | **25** | **LIVE**: 9B `35.6 tok/s`, 0.8B BF16 `129.5 tok/s`, OpenAI/SSE | `--audit-sass-sm61` · `--verify-pascal` |
| **AMD** | **`gfx950`** | Instinct MI350X (`287.98 GiB`) | **30** | **LIVE (7/7 PASS)**: `/dev/kfd`, AQL, `v_mfma_f32_16x16x32_f16`, 0 ROCm | `--audit-isa-gfx950` · `--amd-live-smoke` |

### Static Audit Only: Call for Hardware Testers (10 of 17)

These 10 backends pass static audits with **0 violations**, but have not run on physical hardware yet.

| Vendor | Arch | Target GPUs | Kernels | Community Test Commands |
| --- | --- | --- | ---: | --- |
| **NVIDIA** | **`sm_50`** | Maxwell (GTX 750 Ti, Quadro M1200) | 20 | `--audit-sass-sm50` · `--verify-maxwell` |
| **NVIDIA** | **`sm_52`** | Maxwell (GTX 980 Ti, Tesla M40) | 20 | `--audit-sass-sm52` · `--verify-maxwell` |
| **NVIDIA** | **`sm_60`** | Pascal DC (Tesla P100 12/16 GB) | 21 | `--audit-sass-sm60` · `--verify-pascal` |
| **NVIDIA** | **`sm_75`** | Turing (Tesla T4, RTX 2080 Ti) | 30 | `--audit-sass-sm75` · `--verify-turing` |
| **AMD** | **`gfx906`** | Vega 20 (Instinct MI50, Radeon VII) | 24 | `--audit-isa-gfx906` · `--amd-live-smoke` |
| **AMD** | **`gfx90a`** | CDNA 2 (Instinct MI210, MI250X) | 24 | `--audit-isa-gfx90a` · `--amd-live-smoke` |
| **AMD** | **`gfx942`** | CDNA 3 (Instinct MI300X, MI325X) | 26 | `--audit-isa-gfx942` · `--amd-live-smoke` |
| **AMD** | **`gfx1030`** | RDNA 2 (RX 6800, RX 6900 XT) | 24 | `--audit-isa-gfx1030` · `--amd-live-smoke` |
| **AMD** | **`gfx1100`** | RDNA 3 (RX 7900 XTX, Strix Halo) | 23 | `--audit-isa-gfx1100` · `--amd-live-smoke` |
| **AMD** | **`gfx1200`** | RDNA 4 (RX 9070, RX 9070 XT) | 25 | `--audit-isa-gfx1200` · `--amd-live-smoke` |

If you own any of these 10 GPUs on Linux, run `./target/release/dyalith --verify` and share the output in a [GitHub issue](https://github.com/dyalith/dyalith/issues).

---

## Operate and Serve

```bash
# Auto-detect installed NVIDIA or AMD GPUs and probe them
./target/release/dyalith --probe

# Auto-detect installed GPUs and run the matching live hardware suite
./target/release/dyalith --verify

# Start the OpenAI/SSE server and embedded WebUI (auto-selects backend)
./target/release/dyalith --serve --config ~/.config/dyalith/config.json

# Launch live btop-style console monitor (auto-discovers active servers and CLI runs)
./target/release/dyatop --theme classic

# Build lean single-vendor binaries
cargo build --release --no-default-features --features amd-cdna,verify   # 914 KiB
cargo build --release --no-default-features --features nvidia-sm70      # 8.2 MiB

# Explicit legacy aliases remain available
./target/release/dyalith --amd-probe
./target/release/dyalith --amd-live-smoke
./target/release/dyalith --serve-sm120 Qwen3.5-9B-Q4_K_M.gguf --host 127.0.0.1 --port 8091
./target/release/dyalith --sm120-gqa Qwen2.5-7B-Instruct.Q4_K_M.gguf --prompt "Explain GPUs:" --max-new 128
./target/release/dyalith --sm120-nvfp4 Qwen3.5-9B-NVFP4/ --prompt "Explain GPUs:" --max-new 128
./target/release/dyalith --sm120-native-verify
```

Deployment helpers live in `contrib/` (systemd user unit, example config, and PCIe/NUMA tuning). C++20 callers can include `include/volta_tc_nocuda.h` and link `target/release/libvolta_tc_nocuda.a`.

---

## Foundations

Dyalith separates **primary scientific pioneers** from **code contributors and engineering references**. See **[FOUNDATIONS.md](FOUNDATIONS.md)** for **66 primary works**. See **[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)** for contributor credits (Ivan Vetrohonov, `@Svette`) and engineering references (NVIDIA `open-gpu-doc`, Linux `amdkfd`, HSA AQL, LLVM AMDGPU, `Strata`, `Basalt-Ada`, `ExLlamaV3`, `powderluv/plasm`, `warpgrid`, `BLACKADDER`, `magneto`, `llama.cpp`, and `tinygrad`).

Release attribution rules live in **[.agents/rules/release-attribution.md](.agents/rules/release-attribution.md)**.

---

## Security & License

- **Security:** See [SECURITY.md](SECURITY.md) for vulnerability disclosure and hardening notes.
- **License (Source-Available):** Licensed under **MIT + No Claude or OpenAI License (`MIT-NoClaude-OpenAI-1.0`)** (`SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`). This grants MIT-style permissions to everyone except Anthropic and OpenAI as defined in Section 2. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

<div align="center">
  <sub>Created by Copersil.</sub>
</div>
