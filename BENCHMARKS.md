# Dyalith v0.4.0 — Public Live-Silicon Benchmark Ledger

> **Zero CUDA · Zero External Crates · Zero Estimates.**
> Every measurement in this ledger was recorded directly on physical hardware using pure `std` Rust Dyalith (`RUSTFLAGS="-D warnings"`, `0` external crates in `Cargo.lock`, `ldd` linked solely against `libc`, `libm`, and `libgcc_s`). Values are reported verbatim with no extrapolations.
>
> Live web edition: **[dyalith.ai/benchmarks](https://dyalith.ai/benchmarks)** · Release: **[v0.4.0](https://github.com/dyalith/dyalith/releases/tag/v0.4.0)** · Foundations: **[FOUNDATIONS.md](FOUNDATIONS.md)** · Credits: **[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)**

---

## Contents

1. [Test Hardware Matrix (Public Specs)](#1-test-hardware-matrix-public-specs)
2. [10-Architecture Static SASS Audit & Silicon Verification Matrix (`626` Kernels)](#2-10-architecture-static-sass-audit--silicon-verification-matrix)
3. [Blackwell (`sm_120a`, RTX 5080 16 GiB) — PR #4 by Sergey Vetrogonov](#3-blackwell-sm_120a-rtx-5080-16-gib--pr-4-by-sergey-vetrogonov)
4. [Volta (`sm_70`, 1× & 4× V100) — Full `Qwen3.5` / `Qwen3.8` Matrix vs `llama.cpp` CUDA](#4-volta-sm_70-1-and-4-v100--full-qwen35--qwen38-matrix-vs-llamacpp-cuda)
5. [4-Way Concurrent Hermes Agent Tool-Calling & Prefix Cache Stress Suite (`4× V100 TP=4`)](#5-4-way-concurrent-hermes-agent-tool-calling--prefix-cache-stress-suite)
6. [Volta (`sm_70`, 4× V100) — Modular `qwen35moe` / `qwen4exp` (`Qwen4-35B-A3B-Q8_0`) vs `llama.cpp-qwen4` CUDA](#6-volta-sm_70-4-v100--modular-qwen35moe--qwen4exp-vs-llamacpp-qwen4-cuda)
7. [Volta (`sm_70`, 4× V100) — `DeepSeek-V4.1-Flash` (`ds4_engine`) Production & Fused Kernel 3-Arm A/B](#7-volta-sm_70-4-v100--deepseek-v41-flash-ds4_engine-production--3-arm-ab)
8. [Pascal (`sm_61`, Physical 2016 GeForce GTX 1070 8 GB, Headless, `0 CUDA`)](#8-pascal-sm_61-physical-2016-geforce-gtx-1070-8-gb-headless-0-cuda)
9. [Attribution & Primary Scientific Foundations](#9-attribution--primary-scientific-foundations)

---

## 1. Test Hardware Matrix (Public Specs)

| Platform | GPUs | Peak Memory BW | CPU / RAM / Storage | Architecture & Driver | Comparison Baselines |
| --- | --- | --- | --- | --- | --- |
| **Volta Workstation** | 4× NVIDIA Tesla V100 / PG500 32 GiB PCIe Gen3 ×16 (2× `PG500-216` + 2× `V100S-PCIE-32GB`, no NVLink) | ~876 GB/s per GPU (~3.5 TB/s aggregate HBM2) | Dual Intel Xeon Gold 6240R (48C/96T, AVX-512 VNNI), 640 GiB DDR4-2400 ECC, 2× NVMe RAID0 (+ spinning SATA HDD for cold large-model test) | Volta `sm_70`, Linux R580 `nvidia.ko` (0 CUDA user-space libs in Dyalith) | `llama.cpp` CUDA (`-fa 1`), `llama.cpp-qwen4` CUDA, Strata CUDA |
| **Blackwell Rig** *(PR #4 by Sergey Vetrogonov)* | NVIDIA GeForce RTX 5080 16 GiB (GB203, 84 SMs) | 960 GB/s GDDR7 | AMD Ryzen 7 9800X3D | Blackwell `sm_120a`, Linux Open GPU Kernel Modules R620 (`620.85.02`) + GSP (`QmdV05_00`: `0xCEC0` / `0xCAB5` / `0xCA6F` / `0xC661`) | `llama.cpp` `llama-bench` CUDA (`-ngl 99 -n 128 -r 3`) |
| **Pascal Rig** | NVIDIA GeForce GTX 1070 8 GiB (GP104, `0x1b81`, 15 SMs, headless) | 256 GB/s GDDR5 | Linux host, headless GPU (idle VRAM `35 / 8,192 MiB`) | Pascal `sm_61`, Linux R580 `nvidia.ko` (`580.159.03`, 0 CUDA toolkit) | Reference `fp32/off` parity baseline (CUDA 13 dropped Pascal) |

---

## 2. 10-Architecture Static SASS Audit & Silicon Verification Matrix

The unified **Dyalith v0.4.0** release binary contains **626 statically audited pure-Rust GPU kernels** across **10 NVIDIA architectures (2014–2026)** with **0 violations**, **0 external crates**, and **0 CUDA libraries** (`ldd` links only `libc.so.6`, `libm.so.6`, `libgcc_s.so.1`, and `ld-linux-x86-64.so.2`). All **406** offline workspace unit tests pass with `RUSTFLAGS="-D warnings"`, alongside **6/6** `--verify-ds4-turbo` CPU gates and **4/4** `--pr52-verify` Dyalith Shield gates.

### 2A. Live-Silicon Verified Architectures (3 of 10)

| Arch | Generation | Tested Hardware | Audited Kernels | Status & Highlights | Audit / Verify Commands |
| --- | --- | --- | ---: | --- | --- |
| **`sm_61`** | Pascal GP102/104/106 | GeForce GTX 1070 8 GiB (headless) | **23 / 23** (0 viol.; `IDP4A` + EXL3) | **LIVE SILICON VERIFIED** — `18/18` gates (19 kernels) PASS, `Qwen3.5-9B-Q4_K_M`, `Qwen3.5-0.8B` BF16 SafeTensors, HTTP/SSE `tool_calls`, `0` XIDs | `--audit-sass-sm61` · `--verify-pascal` |
| **`sm_70`** | Volta GV100 | 4× Tesla V100 / PG500 32 GiB PCIe | **382 / 382** (`133,592` insns, `2,087.4 KiB`, 0 viol.) | **LIVE SILICON VERIFIED** — `95/95` Qwen3.5 kernels PASS, 1× & 4× V100, 4-way Hermes `4/4`, `Qwen4-35B-A3B`, `DeepSeek-V4.1-Flash` `10.5M` TQ / `1M` MXFP4, `0` XIDs | `--audit-sass` · `--qwen35-verify` · `--verify-qwen35moe` |
| **`sm_120a`** | Blackwell GB20x | GeForce RTX 5080 16 GiB (PR #4) | **57 / 57** (0 viol.; `OMMA`/`IMMA`/`HMMA`, `QMDV05_00`, `M=16/32` spec, EXL3) | **LIVE SILICON VERIFIED** — `140.09` raw / `987.85–1,138.29 tok/s` lossless (`8.28×`), `OMMA.SF` `429.61 TFLOP/s` | `--audit-sass-sm120` · `--sm120-suite` |

### 2B. Statically-Audited + `nvdisasm`-Verified — NOT Yet Tested on Physical Hardware (7 of 10 · Call for Silicon Testers)

> These seven backends pass offline pure-Rust static SASS audits with **0 violations** and clean `nvdisasm` decoding where indicated, but have **not yet been executed on physical GPUs**. If you own Maxwell, Tesla P100, Turing, Ampere, or Ada Lovelace hardware on Linux, please run the matching commands below and share the output in a [GitHub issue](https://github.com/dyalith/dyalith/issues).

| Arch | Generation | Target GPUs | Audited Kernels | Status | Audit / Verify Commands |
| --- | --- | --- | ---: | --- | --- |
| **`sm_50`** | Maxwell 1st Gen | GTX 750 Ti, Quadro M1200 | **20 / 20** (0 viol.; `IDP4A=0`, `HFMA2=0`) | Statically-audited + `nvdisasm`-verified *(untested on hardware)* | `--audit-sass-sm50` · `--verify-maxwell` |
| **`sm_52`** | Maxwell 2nd Gen | Tesla M40 24 GB, M60, TITAN X, GTX 980 Ti | **20 / 20** (0 viol.; `IDP4A=0`, `HFMA2=0`) | Statically-audited + `nvdisasm`-verified *(untested on hardware)* | `--audit-sass-sm52` · `--verify-maxwell` |
| **`sm_60`** | Pascal GP100 | Tesla P100 12/16 GB (`HFMA2`, `IDP4A=0`) | **21 / 21** (0 viol.; `IDP4A=0`) | Statically-audited + `nvdisasm`-verified *(untested on hardware)* | `--audit-sass-sm60` · `--verify-pascal` |
| **`sm_75`** | Turing TU10x/TU11x | Tesla T4, RTX 2080 Ti (incl. 22 GB mod), RTX 2060/2070/2080 | **30 / 30** (`5,014` insns, `QMDV02_03`, 0 viol.) | Statically-audited + `nvdisasm -b SM75` (`0 ???`) *(untested on hardware)* | `--audit-sass-sm75` · `--verify-turing` |
| **`sm_80`** | Ampere GA100 | A100 40/80 GB, A30, CMP 170HX (`QMDV03_00`) | **24 / 24** (`HMMA`/`IMMA`/`DMMA`/`LDGSTS`, 0 viol.) | Statically-audited + `nvdisasm -b SM80` (`0 ???`) *(untested on hardware)* | `--audit-sass-sm80` · `--verify-ampere` |
| **`sm_86`** | Ampere GA102–107 | RTX 3090/3080/3060, A6000, A40, A10, CMP 90HX | **23 / 23** (`HMMA`/`IMMA`/`LDGSTS`, 0 viol.) | Statically-audited + `nvdisasm -b SM86` (`0 ???`) *(untested on hardware)* | `--audit-sass-sm86` · `--verify-ampere` |
| **`sm_89`** | Ada Lovelace AD10x | RTX 4090/4080/4060, L40S, L4 (`QMDV03_00`) | **26 / 26** (`2,896` insns, native FP8 `QMMA.16832`, 0 viol.) | Statically-audited + `nvdisasm -b SM89` (`0 ???`) *(untested on hardware)* | `--audit-sass-sm89` · `--verify-ada` |

**Total:** `20 + 20 + 21 + 23 + 382 + 30 + 24 + 23 + 26 + 57` = **`626 / 626` kernels · `0` violations**.

---

## 3. Blackwell (`sm_120a`, RTX 5080 16 GiB) — PR #4 by Sergey Vetrogonov

Tested on NVIDIA GeForce RTX 5080 (GB203, `sm_120a`, 84 SMs, 16 GiB GDDR7 @ 960 GB/s), AMD Ryzen 7 9800X3D, Linux Open GPU Kernel Modules `620.85.02` + GSP, `QmdV05_00` (`0xCEC0` / `0xCAB5` / `0xCA6F` / `0xC661`).

### 3A. Real-Model Head-to-Head: `Qwen3.5-9B-Q4_K_M.gguf` vs `llama.cpp` CUDA

Full 32-layer hybrid architecture (24 Gated DeltaNet recurrent layers + 8 Full Gated GQA `d=256` layers with QK-Norm, partial NeoX RoPE, 8-warp Split-K FlashDecoding, 248K vocab LM head, and 2-stage GPU argmax), losslessly repacked from stock `Q4_K_M` GGUF (`5.20 GiB` VRAM in `1.97 s`). Runs **381 fused pure-Rust `sm_120a` SASS ops/token** via `ReplayTemplate` + `QmdV05_00::DEPENDENT_QMD`, GPU-resident `Q4` embeddings, pinned sysmem token I/O (0 CE DMAs/tok), `HMMA.16816.BF16` Tensor Core prefill, and V100S-ported `SamDrafter` lossless speculative decoding verified in a single GDDR7 pass via fused `M=16/32` `Q4/Q5/Q6 -> BF16 -> HMMA.16816.F32.BF16` kernels.

| Engine / Mode | Backend & Workload | Throughput | Latency | Measured Notes |
| --- | --- | ---: | ---: | --- |
| **Dyalith `--sm120-qwen35`** (Raw `M=1` `tg128`, 0 spec) | Pure Rust `sm_120a` (**0 CUDA, 0 crates**) | **140.09 tok/s** | **7.14 ms/tok** | **+17.6% vs `llama-bench` CUDA** · **781.5 GB/s** GDDR7 (**81.4%** peak); `142.33 tok/s` cold chat |
| **`llama.cpp` `llama-bench`** (`-ngl 99 -n 128 -r 3`) | CUDA + cuBLAS + CUDA Graphs (`tg128`) | 119.16 ± 0.19 tok/s | 8.39 ms/tok | Stock `llama.cpp` CUDA on identical RTX 5080 & GGUF |
| **Dyalith `SamDrafter`** (`CHAT COLD`, lossless spec) | Pure Rust `sm_120a` (cold prose, 64 toks) | **142.50 tok/s** | **7.02 ms/tok** | **0% slowdown** vs `142.33 tok/s` raw `M=1` (`1.03×/step`, **100% exact greedy parity**) |
| **Dyalith `SamDrafter`** (`CODE EDIT`, `SuffixDecoding`) | Pure Rust `sm_120a` (fused `M=16/32` HMMA) | **987.85 tok/s** | **1.01 ms/tok** | **7.19×** vs raw `M=1` (`11.58×/step`, `M1=8 M16=3 M32=8 rb=4`, **100% exact parity**, `2,441 tok/s` prefill) |
| **Dyalith `COPY_FIRST`** (OpenAI `prediction`) | Pure Rust `sm_120a` (fused `M=16/32` HMMA) | **1,138.29 tok/s** | **0.88 ms/tok** | **8.28×** vs raw `M=1` (`12.94×/step`, `M1=8 M16=3 M32=6 rb=3`, **100% exact parity**) |
| **Dyalith TC Prefill** (26-tok / `pp128` / `pp512`) | Pure Rust `sm_120a` (`HMMA.16816.BF16`) | **1,846 / 1,871 / 3,297 tok/s** | 14.1 / 68.4 / 155.3 ms | **12.7×–22.4×** vs seq decode · `llama-bench` CUDA: `4,231 ± 644` (`pp128`) / `6,047 ± 482` (`pp512`) |

### 3B. Blackwell (`sm_120a`) Kernel, Bandwidth & Synthetic Transformer Suites

| Suite / Kernel | Shape / Workload | Precision / Exactness | Measured Speed | Notes |
| --- | --- | --- | ---: | --- |
| **`OMMA.SF.16864`** (`--sm120-suite`) | `4096×4096×16384` / `4096³` MXFP4 | **`0.00e0`** (2.15B MMAs / 0 err) | **429.61 / 404.93 TFLOP/s** | `1.280 / 0.339 ms`, `regs=128`, 2 CTAs/SM, `FpCharacterizationGate` cleared |
| **`IMMA.16832.S8`** (`--sm120-suite`) | `4096³` INT8 GEMM (`128×128×64`) | **`0 ULP`** exact `s8×s8→s32` | **291.96 TOP/s** (`0.471 ms`) | `regs=128`, 2 CTAs/SM, `ExactnessObligation` proven |
| **`HMMA.16816.F32`** (`--sm120-suite`) | `4096³` FP16 / BF16 GEMM | **`0.00e0`** exact vs FP32 | **102.47 / 102.43 TFLOP/s** | `1.341 / 1.342 ms`, `regs=128`, 2 CTAs/SM |
| **Fused `M=16/32` Quant→HMMA** | `4096×4096` `Q4`/`Q5`/`Q6` → `HMMA.16816.BF16` | `max_abs = 4.20e-5..4.96e-5` | **`14.5 / 23.0 µs`** (`Q4`) | **723 GB/s** (`M=16`) / **457 GB/s** (`M=32`) single-pass GDDR7, double-buffered XOR SMEM |
| **Quantized GEMVs (`Q4`/`Q5`/`Q6`/`Q8`)** | `32768×4096` uncached (>64 MiB L2) | `max_abs = 1.18e-5..1.07e-4` | **890.1–900.3 GB/s GDDR7** | **92.7%–93.8%** of peak GDDR7 (zero-`I2FP` IEEE-754 unpack + 0-conflict SMEM `x`-tile) |
| **`deltanet_step_d128_f32_sm120`** | `32H × 128 × 128` Gated DeltaNet | `max_abs = 1.02e-8` | **`3.90–4.19 µs`** | Register-resident state recurrence (`4,096` warps, 0 SMEM) |
| **`gemv_bf16_f32_sm120`** (`--sm120-ops`) | `14336×4096` BF16 decode GEMV | `max_abs = 2.21e-6` | **899.5 GB/s GDDR7** (`130.6 µs`) | **93.7%** of 960 GB/s peak |
| **`attention_causal_multi` (Split-K)** | `16Q/4KV`, `d=256`, 8-warp Split-K | `max_abs = 2.98e-8..5.96e-8` | `8,320 B` SMEM | Multi-token causal FlashDecoding + fused sigmoid gate |
| **`Sm120GqaEngine` Q8 / BF16** | 32L Llama-3-8B (`6.51 / 13.00 GiB`) | `max_abs = 4.47e-6 / 2.15e-6` | **103.66 / 59.06 tok/s** | **724.1 / 824.5 GB/s** GDDR7 (**85.9%** peak), `513` kernels / 1 doorbell |
| **PCIe DMA (`0xCAB5`)** (`--probe`) | 16 MiB H2D / D2H roundtrip | **bit-exact** | **43.14 / 51.41 GB/s** | Dual dedicated async Copy Engines |

*(Note: Combined uncached GEMV peak spans **890–901 GB/s** GDDR7 across `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`.)*

---

## 4. Volta (`sm_70`, 1× and 4× V100) — Full `Qwen3.5` / `Qwen3.8` Matrix vs `llama.cpp` CUDA

> **Dyalith v0.4.0 (`95/95` live Volta `sm_70` `Qwen3.5` kernels PASS, `--max-context 65536`, `16/16` exact greedy parity vs `llama.cpp` CUDA `-fa 1`):**
> - **Volta GPUs:** GPU 0 & 3 = `Tesla PG500-216` (32 GiB), GPU 1 & 2 = `Tesla V100S-PCIE-32GB` (32 GiB), no NVLink.
> - **VRAM compression:** `Qwen3.8-27B-UD-IQ4_XS.gguf` dropped from `17.89 GiB` (early baseline) to **`13.00 GiB`** — leaner than `llama.cpp` CUDA (`13.36 GiB`).
> - **Volta `HMMA` chunked prefill + coalesced BF16 3-peer BAR1 AllReduce:** accelerated `pp512` by **11.2×–29.9×** over the `M=1` baseline; Dyalith beats `llama.cpp` CUDA on **both `tg128` and `pp512` (`TP=4`)**.
> - **Live 1× V100 `IDP.4A` 16-w/lane GEMV microbench bandwidth:** `Q6_G16 = 973.4 GB/s`, `Q4_G32 = 962.0 GB/s`, `Q5_G32 = 953.3 GB/s`, `Q3_G16 = 842.8 GB/s`, `IQ4_XS = 838.0 GB/s`, `IQ2_G16 = 744.9 GB/s`, `IQ3_XXS = 711.3 GB/s`, `IQ3_S = 664.7 GB/s`, `BF16 = 1,017–1,025 GB/s`.

### 4A. Full Verbatim Dyalith v0.4.0 Matrix vs `llama.cpp` CUDA (`-fa 1`)

| Model | Config | `llama.cpp` CUDA (`-fa 1`) `tg128` / `pp512` / `pp2048` | Dyalith (0 CUDA) `tg128` | Dyalith `pp512` / `pp2048` (vs `M=1` `pp512`) | Dyalith `tg128` vs `llama.cpp` | Dyalith `pp512` vs `llama.cpp` | Eff. BW (`tg128`) / Warm Load |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| **`Qwen3.5-9B-Q4_K_M`** (`5.20 GiB`) | 1× GPU 0 (PG500) | `109.22` / `2,804.27` / `2,790.91` | **141.06 tok/s** (`7.09 ms`) | `2,413.51` / `2,001.13` | **+29.1%** | -13.9% | `787.0 GB/s` / `3.68 s` |
| **`Qwen3.5-9B-Q4_K_M`** (`5.20 GiB`) | 1× GPU 1 (V100S) | `111.03` / `2,879.45` / `2,871.00` | **145.59 tok/s** (`6.87 ms`) | `2,498.89` / `2,063.05` | **+31.1%** | -13.2% | `812.3 GB/s` / `3.63 s` |
| **`Qwen3.5-9B-Q4_K_M`** (`1.30 GiB/GPU`) | **4× V100 (`TP=4`)** | `107.26` / `2,829.71` / `5,978.85` | **247.70 tok/s** (`4.04 ms`) | **`2,948.45`** / `2,811.25` *(11.5× vs `255.5`)* | **+130.9% (2.31×)** | **+4.2% WIN** | `1,382.8 GB/s` / `1.52 s` |
| **`Qwen3.8-27B-UD-IQ4_XS`** (`13.00 GiB`) | 1× GPU 0 (PG500) | `40.55` / `833.29` / `824.25` | **49.97 tok/s** (`20.01 ms`) | `707.98` / `600.29` | **+23.2%** | -15.0% | `697.6 GB/s` / `8.82 s` |
| **`Qwen3.8-27B-UD-IQ4_XS`** (`13.00 GiB`) | 1× GPU 1 (V100S) | `41.34` / `852.35` / `845.22` | **54.03 tok/s** (`18.51 ms`) | `788.19` / `655.51` | **+30.7%** | -7.5% | `754.2 GB/s` / `8.87 s` |
| **`Qwen3.8-27B-UD-IQ4_XS`** (`3.25 GiB/GPU`) | **4× V100 (`TP=4`)** | `41.00` / `809.88` / `1,492.66` | **101.14 tok/s** (`9.89 ms`) | **`1,137.35`** / `1,072.20` *(11.2× vs `101.4`)* | **+146.7% (2.47×)** | **+40.4% WIN** | `1,412.6 GB/s` / `3.22 s` |
| **`Qwen/Qwen3.5-9B` BF16 ST** (`14.79 GiB`) | 1× GPU 0 (PG500) | — | **59.17 tok/s** (`16.90 ms`) | `1,817.44` / `1,574.62` | — | — | `939.4 GB/s` / `7.39 s` |
| **`Qwen/Qwen3.5-9B` BF16 ST** (`14.79 GiB`) | 1× GPU 1 (V100S) | — | **60.88 tok/s** (`16.43 ms`) | `1,968.21` / `1,693.97` *(29.9× vs `65.8`)* | — | — | **966.5 GB/s** / `7.45 s` |
| **`Qwen/Qwen3.5-9B` BF16 ST** (`3.70 GiB/GPU`) | **4× V100 (`TP=4`)** | — | **155.02 tok/s** (`6.45 ms`) | **`2,822.88`** / `2,699.66` *(17.1× vs `165.1`)* | — | — | **2,461.5 GB/s** / `3.54 s` |

### 4B. Baseline-to-v0.4.0 Decode Progression (`sm_70`, Zero-Host BAR1 GPU-AR)

| Model | Early Baseline `TP=1` / `TP=4` | v0.4.0 `TP=1` (V100S) / `TP=4` | Gain (`TP=4`) | Notes |
| --- | --- | --- | ---: | --- |
| **`Qwen3.5-9B-Q4_K_M`** | `103.33` / `166.05 tok/s` | `145.59` / **`247.70 tok/s`** | **+49.2%** | `16/16` exact greedy parity vs `llama.cpp` CUDA |
| **`Qwen3.8-27B-UD-IQ4_XS`** | `30.33` (`17.89 GiB`) / `62.54 tok/s` | `54.03` (`13.00 GiB`) / **`101.14 tok/s`** | **+61.7%** | `-4.89 GiB` VRAM via compact sub-4b repacking, `16/16` parity |
| **`Qwen/Qwen3.5-9B` BF16 ST** | `55.93` / `123.37 tok/s` | `60.88` / **`155.02 tok/s`** | **+25.7%** | `16/16` exact greedy parity, `2,461.5 GB/s` agg HBM2 |
| **`Qwen/Qwen3.5-0.8B` BF16 ST** | — / `422.56 tok/s` (`2.37 ms/tok`) | — / *(baseline ref)* | — | 24L tied BF16 SafeTensors (`1.62 GiB`) |

---

## 5. 4-Way Concurrent Hermes Agent Tool-Calling & Prefix Cache Stress Suite

Executed live on 4× V100 (`TP=4` Zero-Host BAR1 GPU-AR, `--max-context 65536`, exact Qwen2/3/3.5 BPE pre-tokenizer, `0 CUDA`, clean `SIGTERM` release to `1 MiB` / `0%` GPU):

| Model | Format | Context / Warm Load | Direct Turn-1/2 Tool Call + SSE | Prefix Cache Hit | 4× Parallel Wall Time | Artifact Pass Rate | `/api/metrics` Totals |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| **`Qwen/Qwen3.5-9B`** | BF16 SafeTensors (`14.79 GiB`) | `65,536` / `3.59 s` | `PASS` (`{'city': 'Tokyo'}` + SSE) | `260` cached tokens | **32 s** | **4/4 EXACT** (`fib.py=6765`, `SUM=150 AVG=30`, `sha256`, `PASS_ADD_42`) | `requests=19`, `tool_calls=13`, `hits=17`, **`cached_tokens=78,484`** (`snapshots=10`, `pinned=2`) |
| **`Qwen3.8-27B-UD-IQ4_XS`** | GGUF (`13.01 GiB`) | `65,536` / `3.15 s` | `PASS` (`{'city': 'Tokyo'}` + SSE) | `260` cached tokens | **41 s** (`exit 0,0,0,0`) | **4/4 EXACT** (`fib.py=6765`, `SUM=150 AVG=30`, `sha256`, `PASS_ADD_42`) | `requests=17`, `tool_calls=11`, `hits=15`, **`cached_tokens=68,720`** (`snapshots=5`, `pinned=2`) |

---

## 6. Volta (`sm_70`, 4× V100) — Modular `qwen35moe` / `qwen4exp` vs `llama.cpp-qwen4` CUDA

First live 4× V100 silicon run of **`Qwen4-35B-A3B-abliterated-Q8_0`** (`38.23 GB` + `21.76 GB` PLE shard, 40 layers, 256 experts top-8, `hc=4`, 16-head n-gram PLE, **0 CUDA**). `--verify-qwen35moe` passed on live V100 (`BF16` MoE residual reduced `3.217 → 3.28e-7`).

| Engine | Backend | `tg128` Decode | `pp512` | `pp2048` | VRAM / GPU | Load Time & Status |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **Dyalith (`--qwen35moe`)** | Pure Rust `sm_70` (**0 CUDA, 0 crates**) | **112.02 tok/s** (`8.93 ms/tok`) | `109.58 tok/s` (`4,672.4 ms`, token-by-token) | `106.57 tok/s` (`19,217.8 ms`, token-by-token) | `9.41 GiB × 4` (+383.9 MiB state, `max_seq=1.14M`) | `6.97 s` warm / `329.56 s` cold HDD |
| **`llama.cpp-qwen4` CUDA** | CUDA + cuBLAS (`-ngl 99 -sm layer`) | `87.4 tok/s` (`79.7–84.3` long prompts) | **1,294.6 tok/s** | **2,466.7 tok/s** | `9,780 / 9,832 / 8,942 / 7,712 MiB` | ~10–15 s load |
| **`llama.cpp` CUDA** | CUDA + cuBLAS | Unsupported | Unsupported | Unsupported | — | `unknown pre-tokenizer type: 'qwen4'` |
| **Strata (`strata-native` v0.1.45.7)** | CUDA 12 | Shape mismatch | Shape mismatch | Shape mismatch | — | `layer 0 blob is 3342336 B` (`ff_exp=800` build; rejects `ff_exp=512` pack) |
| **`strata-inkling` (`v0.1.71`)** | CUDA 12.9 | Unsupported | Unsupported | Unsupported | — | Targets `Inkling-2-Mini` (`unknown option: --pack`) |

- **Decode Advantage:** Dyalith `TP=4` runs **+28.2% to +32.9% faster** than `llama.cpp-qwen4` CUDA on identical 4× V100 GPUs and GGUF weights.
- **Prefill Disclosure:** Dyalith `qwen35moe` / `qwen4exp` prefill currently executes **token-by-token** (`109.58` / `106.57 tok/s` vs `1,294.6` / `2,466.7 tok/s` batched CUDA). Batched Tensor-Core prefill for `qwen35moe`/`qwen4exp` is planned for the next release cycle.

---

## 7. Volta (`sm_70`, 4× V100) — `DeepSeek-V4.1-Flash` (`ds4_engine`) Production & 3-Arm A/B

### 7A. Flagship Production Metrics (`10.5M` TurboQuant / `1M` MXFP4, `0 ULP` Exact `GPU == CPU`)

| Format / Mode | Workload | Decode | Prefill / Latency | Notes |
| --- | --- | ---: | ---: | --- |
| **`IQ2_XXS` (GGUF)** | Code / Warm / 80K Cold | **284.1 / 115.4 tok/s** | **3,834 tok/s** (20.9 s) | 95%–99% VRAM expert hit, 0 CUDA |
| **`IQ2_XXS` (`10.5M` TQ)** | Live Agent (`300K / 829K` ctx) | **188.6 / 102.2 tok/s** | **3,580 / 3,326 tok/s** (`pk 4,460`) | 1,020 gen @ 188.6 (`15.44×` acc); 1.14M+ live across hot slots, 99.2% hit |
| **Native `MXFP4` (Cold)** | Cold (`248K / 488K / 813K`) | 45–82.6 tok/s | **2,537 / 2,987 / 3,647 tok/s** | Peak **5,224 tok/s** @ 813K (741 W); **3.4×–5.1×** vs CUDA |
| **Native `MXFP4` (Live)** | Coding (`90K / 277K / 1M` ctx) | **111.9 / 107.1 tok/s** | 182–795 ms TTFT | Peak **142.3 tok/s** (`1M` FP4 KV, `1.01M–1.24M` hot across 4 slots), `0 ULP` |
| **Native `MXFP4` (Warm)** | Inline CED (`8K / 16K / 32K`) | — | **1,520 / 2,020 / 2,713 tok/s** | 5.38 / 8.03 / 12.11 s, `0 ULP` |
| **Native `MXFP4` (Tree)** | Lossless TreeSpark (`T=0 / T=1`) | **58.5–68.8 / 50.3 tok/s** | — | `1.52× / 1.20×` lossless (`TVD=0/1`, `16/16` SHA-16 match) |
| **Native `MXFP4` (`B=2..4`)** | Continuous Batching (`B=2 / B=4`) | **47.5 / 55.9 agg** | 87 ms (`B=1`) | `3.30×` MoE scaling (`B=4`) |
| **Single-V100S SASS** | `2304³ / 4096³` GEMM & `MXFP4` MoE | **876 GB/s** (~97% HBM2) | **97.01 eff TF** (1.48× cuBLAS) | `77.94 TF` (+19.1% vs cuBLAS FP16); `4096³` 2-bit `93.00 TF`; `6.75 µs` decode GEMV (4.16× FP16 floor); `32×6912×2304` `32.4 µs` (31.49 TFLOP/s) |
| **Zero-Host BAR1 AR** | `M = 1/4/6/12` (40 layers) | — | **13.7–38.5 µs** | **37×** less host wait |
| **`10.5M` KV & `.brain`** | TurboQuant + SHA-256 Persistence | **1.24M hot** (4 slots) | **582.7 µs** (10M step) | `50.8 ms` `.brain`, `~3.0 s` `VTKV0001` shared-memory warm recovery |
| **63-Task Quality Suite** | Sealed `bwrap` (`T=1.0`) | **62 / 63 (98.4%)** | 242 / 243 checks | Matches CUDA baseline, 0 malformed JSON |

- **Resource footprint (4× Volta 32 GiB):** `32,007 / 32,768 MiB` per GPU (`6,332` expert slots/GPU, `26.75 GiB/GPU`, `107.0 GiB` total = 41.2%); `259.7 GiB` NUMA-pinned 2 MiB hugepages; `189.17 GiB` `Engram` 100% resident (0 decode disk faults); `8 GiB` `KvShadowCache` + `2 GiB` `SystemPrefixCache`; warm boot `169–180 s` (`VTQ2DSP1` `~3.2 s`, `VTKV0001` `~3.0 s`).

### 7B. Fused Kernel 3-Arm Live A/B (`Maya-S IQ2_XXS`, `ds4_turbo_sm70.rs` RAW-Hazard Fix)

After fixing two live-silicon `shf_l stall(1) -> imad` RAW hazards (`stall(1)` → `stall(6)`) in `ds4_turbo_sm70.rs`, all three arms reported `zero_cuda: true`, `engine_ready: true`, **`120` `/api/metrics` keys**, **`0 XIDs`**, and cleanly released all 4 V100 GPUs to `1 MiB` on shutdown:

| Arm | Boot Time | `parity` (`8` tok) | `tg128` (`128` tok) | `ar_ms` (`tg128`) | `p99` Decode Jitter | `pp512` (`685` tok) | Exact Parity vs Arm A | VRAM / GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Arm A (`DYALITH_DS4_FUSED=0`)** | `76.26 s` | `79.58 tok/s` (`acc=4.0`, `ar=4.091 ms`) | `74.36 tok/s` (`1.814 s`, `acc=2.67`) | `2.628 ms` | `44.72 ms` | `813.73 tok/s` (`1.066 s`, uncached) | baseline | `32,102 MiB × 4` |
| **Arm B (`DYALITH_DS4_FUSED=1`)** | `76.37 s` | **85.05 tok/s** (**+6.9%**, `ar=3.747 ms`) | **76.00 tok/s** (**+2.2%**, `1.768 s`, `acc=2.78`) | **2.546 ms** (-3.1%) | **41.77 ms** (**-6.6%**) | `0.290 s` (prefix-cache hit) | **True / True (128/128 exact)** | `32,102 MiB × 4` |
| **Arm B2 (`FUSED=1 --mtp-pruned-vocab 40500`)** | `76.34 s` | **85.12 tok/s** (**+7.0%**, `ar=3.831 ms`) | `75.19 tok/s` (`1.789 s`, `acc=2.72`) | `2.598 ms` | `42.52 ms` | `0.287 s` (prefix-cache hit) | `True` / prefix match | `32,102 MiB × 4` |

---

## 8. Pascal (`sm_61`, Physical 2016 GeForce GTX 1070 8 GB, Headless, `0 CUDA`)

Measured directly on a headless 2016 **NVIDIA GeForce GTX 1070 8 GiB** (`GP104`, `0x1b81`, 15 SMs, 256 GB/s GDDR5, Linux R580 `580.159.03`, `0` CUDA toolkit, `35 / 8,192 MiB` idle, **`0 XIDs`**):

- **PCIe DMA Engine (`0xC1B5`):** **`H2D = 12.47 GB/s | D2H = 12.45 GB/s | bit-exact = true`**.
- **18 / 18 Live-Silicon Pascal `sm_61` Gates (19 kernels) PASS** (`QMDV02_01` + `0xC1C0`, `max_abs <= 1.81e-6`, `0` XIDs):
  - `gemv_bf16_sm_61` (`4096×4096`): **`225.7–228.9 GB/s`** (**`88.2%–89.4%`** of 256 GB/s GDDR5 peak).
  - `gemv_q4g32_sm61` (`4096×12288`): **`198.0–199.3 GB/s`** (**`77.3%–77.8%`** peak).
  - Native `IDP.4A.U8.S8` (`3.65 µs`) / `IDP.4A.S8.S8` (`3.71 µs`), `deltanet_step_d128` (`6.50 µs`, `1.82e-8`), `attention_decode_d256_gated` (`10.75 µs`, `8.21e-9`), exact `argmax`.
- **OpenAI `--serve` HTTP/SSE + `tool_calls`** (`Qwen3.5-9B-Q4_K_M`, headless GTX 1070): `/health`, `/v1/models`, JSON, SSE, and `tool_calls` (`get_weather`) ALL **`200 OK` PASS** (`5,491 / 8,192 MiB` peak VRAM, `39.6 W`, `57 °C`, `0` XIDs).

| GPU | Arch | Model & Mode | `pp` / Cold–Warm Load / Peak VRAM | `tg128` (`--release`, headless) | Eff. BW (`%` of 256 GB/s) | Parity & Stability |
| --- | --- | --- | --- | ---: | --- | --- |
| GeForce GTX 1070 8 GiB | `sm_61` | **18/18 Pascal `sm_61` gates** (19 kernels) | DMA `12.47 / 12.45 GB/s` | `2.05–11.39 µs` | **`225.7–228.9 GB/s`** BF16 (`88–89%`) / **`198–199 GB/s`** Q4 (`77%`) | **18/18 PASS** (`<= 1.81e-6`, `0` XIDs) |
| GeForce GTX 1070 8 GiB | `sm_61` | **`Qwen3.5-9B-Q4_K_M.gguf`** (`auto/auto`: **`SealKV4` `max_seq=216,064`** + `disk-mmap` `-0.53 GiB`) | `pp9=37.3` / `pp123=38.1` / `pp549=30.5` · `12.37s`/`4.95s` · **`5,491 MiB`** (`2.7 GiB` free) | **33.03 tok/s** (`30.28 ms/tok`; `35.00` `tg16`) | **184.2 GB/s** (`72.0%`) (`195.3` `tg16`) | **100% char-for-char parity** vs `fp32/off`, `--serve` `tool_calls` PASS, `0` XIDs |
| GeForce GTX 1070 8 GiB | `sm_61` | **`Qwen3.5-9B-Q4_K_M.gguf`** (`fp32/off`, `max_seq=2048`) | `5,611 MiB` peak VRAM | **35.57 tok/s** (`28.12 ms/tok`) | **198.4 GB/s** (`77.5%`) | Baseline reference, `0` XIDs |
| GeForce GTX 1070 8 GiB | `sm_61` | **`Qwen/Qwen3.5-0.8B`** (Full-Weight **BF16 SafeTensors**, `auto/auto`: `SealKV4` `max_seq=1.60M` + `mmap` `-0.47 GiB`) | `pp9=173.0` / `pp123=160.8` / `pp549=114.4` · `4.09s`/`1.51s` · **`1,545 MiB`** (`6.6 GiB` free) | **117.15 tok/s** (`8.54 ms/tok`; `127.44` `tg16`) | **176.4 GB/s** (`68.9%`) (`191.9` `tg16`) | Coherent BF16 generation on 2016 Pascal, `0` XIDs |
| GeForce GTX 1070 8 GiB | `sm_61` | **`Qwen/Qwen3.5-0.8B`** (Full-Weight **BF16 SafeTensors**, `fp32/off`) | `1,584 MiB` peak VRAM | **129.52 tok/s** (`7.72 ms/tok`) | **195.0 GB/s** (`76.2%`) | Coherent BF16 reference, `0` XIDs |
| Tesla M40 24 GiB *(target)* | `sm_52` | `Qwen3.8-27B-UD-IQ4_XS.gguf` | *queued* | *queued* | *queued* | *Call for silicon testers* |

---

## 9. Attribution & Primary Scientific Foundations

Dyalith keeps **primary scientific and mathematical pioneers** strictly separate from **code contributors and open-source engineering adaptations**:

- **[FOUNDATIONS.md](FOUNDATIONS.md)** *(also at [dyalith.ai/foundations](https://dyalith.ai/foundations))*: Ranked table of **57 verified primary scientific works** (including Soviet/Russian Empire, European, Asian, and American foundational works with original years and titles).
- **[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)** *(also at [dyalith.ai/foundations#acknowledgments](https://dyalith.ai/foundations#acknowledgments))*: Credits **Ivan Vetrohonov** (founder and lead architect), **Sergey Vetrogonov** (Blackwell `sm_120a` bring-up PR #2/#3 & PR #4), and every open-source engine, author, and paper whose engineering adaptations inspired Dyalith modules (`Strata` / `qwen4-opt` / `llm.asm`, `Basalt-Ada`, `ExLlamaV3` / `QTIP`, `powderluv/plasm` / `DFlash-2`, *Zero-Entropy Speculative Decoding*, `warpgrid 1.0`, `ReFrame`, `PhaseGlimmer`, `SGLang`, `llama.cpp` / `ik_llama.cpp` / `ggml`, `tinygrad`, NVIDIA `open-gpu-doc`, Mesa Nouveau, `envytools`, `MaxAs`, `TuringAs`, and `CuAssembler`).

---

<sub>Licensed under <a href="LICENSE">MIT-NoClaude-OpenAI-1.0</a> · Dyalith v0.4.0 · Created by Copersil.</sub>
