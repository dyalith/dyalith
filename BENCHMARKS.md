# Dyalith v0.5.1 Benchmarks

**Zero CUDA · Zero ROCm · Zero external crates · Zero estimates.**  
Pure `std` Rust. Values come from physical hardware; offline static-audit targets are marked separately.

Web edition: [dyalith.ai/benchmarks](https://dyalith.ai/benchmarks) · Foundations: [FOUNDATIONS.md](FOUNDATIONS.md) · Credits: [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)

**Volta rig note:** all 4x rows use the mixed 4-card rig — **2x V100S + 2x PG500, 32 GiB HBM2 each, no NVLink**. `1x`, `2x`, `3x` rows are subsets of the same 32 GiB Volta class. Single-card rows include **1x RTX 5080 16 GB** and **1x GTX 1070 8 GB**.

## Headline throughput

Models ordered strictly largest → smallest. CUDA numbers stay in their own columns; ratio/speedup stays in its own dedicated column.

| Model | Format / weights | GPU | Prefill tok/s | Decode tok/s | llama.cpp CUDA prefill tok/s | llama.cpp CUDA decode tok/s | Ratio (decode) | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **DeepSeek-V4.1-Flash — 476 GiB** | Native MXFP4 — stock HF SafeTensors | 4x Volta (2x V100S + 2x PG500; 32 GiB HBM2 each; no NVLink) | 3,647 (peak 5,224 @ 813K) | 45–82.6 (peak 142.3 @ 1M FP4 KV) | — | — | 3.4x–5.1x vs CUDA | Cold 248K/488K/813K; peak 5,224 tok/s at 813K, 741 W; 0 ULP |
| **DeepSeek-V4.1-Flash — 476 GiB** | IQ2_XXS GGUF | 4x Volta | 3,834 | 284.1 / 115.4 | — | — | — | Code / warm / 80K cold; 95%–99% VRAM expert hit |
| **DeepSeek-V4.1-Flash — 476 GiB** | IQ2_XXS (10.5M TurboQuant) | 4x Volta | 3,580 / 3,326 (pk 4,460) | 188.6 / 102.2 | — | — | — | Live agent 300K / 829K ctx; 1,020 gen at 188.6 (15.44x acc); 1.14M+ live hot slots |
| **Qwen4-35B-A3B — 35B MoE** | Q8_0 GGUF | 4x Volta | 109.58 / 106.57 (512 / 2048) | 112.02 | 1,294.6 / 2,466.7 (512 / 2048) | 87.4 | +28.2%–+32.9% | 40 layers, 256 experts top-8, 16-head n-gram PLE; token-by-token prefill; CUDA prefill faster |
| **Qwen3.8-27B** | UD-IQ4_XS GGUF | 4x Volta | 1,138.10 / 1,073.45 (512 / 2048) | 101.07 | — | 41.01 | 2.47x (v0.4.0) | 3.25 GiB x4; exact parity; v0.4.0 recorded 101.14 vs CUDA 41.00 |
| **Qwen3.5-9B** | Q4_K_M GGUF | 4x Volta | 2,977.86 / 2,827.26 (512 / 2048) | 248.07 | — | 107.26 | 2.31x (v0.4.0) | 1.30 GiB x4; v0.4.0 recorded 247.70 vs CUDA 107.26 |
| **Qwen3.5-9B** | BF16 SafeTensors | 4x Volta | 2,940.81 / 2,795.28 (512 / 2048) | 155.07 | — | — | — | 3.70 GiB x4 |
| **Qwen3.5-9B** | Q4_K_M GGUF | 1x RTX 5080 16 GB | 4,792 (128) / 6,623 (512) | 141.0 raw; 1,010–1,165 spec | 4,231 (128) / 6,047 (512) | 119.16 ± 0.19 | +14%–+18% (raw decode) | Fused INT8 IMMA prefill; prefill +13.3% / +9.5% vs CUDA; lossless spec 8.4x raw; Q8_G32 KV up to 128K ctx, 3.56x smaller KV |
| **Qwen3.5-9B** | Q4_K_M GGUF | 1x GTX 1070 8 GB | — | 33.03 (SealKV4 216K ctx) / 35.57 (FP32 KV) | — | — | — | 35.00 short; 100% match vs FP32; VRAM 5,491 / 5,611 MiB |
| **Llama-3 8B** | Q8 / BF16 | 1x RTX 5080 16 GB | — | 103.66 (Q8) / 59.06 (BF16) | — | — | — | 32 layers; Q8 6.51 GiB, BF16 13.00 GiB |
| **Qwen3.5-0.8B** | BF16 SafeTensors | 4x Volta | 13,336.29 / 12,231.41 (512 / 2048) | 598.00 | — | — | — | 0.35 GiB x4 |
| **Qwen3.5-0.8B** | BF16 SafeTensors | 1x GTX 1070 8 GB | — | 117.15 (SealKV4 1.60M ctx) / 129.52 (FP32 KV) | — | — | — | 127.44 short; VRAM 1,545 / 1,584 MiB |

## Volta 1x / 2x / 3x / 4x scaling

Clean TP scaling on 1–4 Volta 32 GiB PCIe cards. DeepSeek rows are serve LRU runs; smaller-model rows are warm OS page cache. CUDA baseline and ratio remain separate.

| Model | Format | GPU | Prefill tok/s | Decode tok/s | llama.cpp CUDA decode tok/s | Ratio (decode) | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **DeepSeek-V4.1-Flash — 476 GiB** | IQ2_XXS (10.5M TurboQuant) | 4x Volta | 363.90 | 79.20 | — | — | Serve warm LRU; exact parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | IQ2_XXS (10.5M TurboQuant) | 3x Volta | 141.64 | 48.56 | — | — | Serve warm LRU; baseline parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | IQ2_XXS (10.5M TurboQuant) | 2x Volta | 54.77 | 19.67 | — | — | Serve cold LRU; exact parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | IQ2_XXS (10.5M TurboQuant) | 1x Volta | 31.95 | 13.50 | — | — | Serve cold LRU; baseline parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | Native MXFP4 (64k FP4) | 4x Volta | 95.88 | 31.38 | — | — | Serve warm LRU; exact parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | Native MXFP4 (64k FP4) | 3x Volta | 63.07 | 22.53 | — | — | Serve warm LRU; baseline parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | Native MXFP4 (64k FP4) | 2x Volta | 40.01 | 14.72 | — | — | Serve cold LRU; exact parity |
| **DeepSeek-V4.1-Flash — 476 GiB** | Native MXFP4 (64k FP4) | 1x Volta | 23.43 | 9.03 | — | — | Serve cold LRU; baseline parity |
| **Qwen4-35B-A3B — 35B MoE** | Q8_0 | 2x Volta | 118.84 / 111.38 (512 / 2048) | 114.94 | 87.7 (short) | +31.1% (1.31x) | 16/16 exact parity |
| **Qwen4-35B-A3B — 35B MoE** | Q8_0 | 3x Volta | 111.38 / 104.28 (512 / 2048) | 108.70 | 89.3 (short) | +21.7% (1.22x) | 16/16 exact parity |
| **Qwen4-35B-A3B — 35B MoE** | Q8_0 | 4x Volta | 113.68 / 106.22 (512 / 2048) | 111.62 | 87.6 (short) | +27.4% (1.27x) | 16/16 exact parity; TP=1 exceeds 32 GiB VRAM |
| **Qwen3.8-27B** | UD-IQ4_XS | 1x Volta | 789.95 / 656.91 (512 / 2048) | 54.17 | 41.12 | 1.32x | 16/16 exact parity |
| **Qwen3.8-27B** | UD-IQ4_XS | 2x Volta | 1,130.90 / 1,009.74 (512 / 2048) | 80.92 | 41.11 | 1.97x | 16/16 exact parity |
| **Qwen3.8-27B** | UD-IQ4_XS (256-aligned) | 3x Volta | 1,094.33 / 974.15 (512 / 2048) | 89.17 | 41.87 | 2.13x | 16/16 exact parity |
| **Qwen3.8-27B** | UD-IQ4_XS | 4x Volta | 1,138.10 / 1,073.45 (512 / 2048) | 101.07 | 41.01 | 2.46x | 16/16 exact parity |
| **Qwen3.5-9B** | Q4_K_M | 1x Volta | 2,517.28 / 2,070.96 (512 / 2048) | 145.63 | 110.38 | 1.32x | 16/16 exact parity |
| **Qwen3.5-9B** | Q4_K_M | 2x Volta | 3,406.55 / 3,078.09 (512 / 2048) | 203.55 | 107.83 | 1.89x | 16/16 exact parity |
| **Qwen3.5-9B** | Q4_K_M | 3x Volta | 3,246.62 / 2,904.03 (512 / 2048) | 226.34 | 109.08 | 2.07x | 16/16 exact parity |
| **Qwen3.5-9B** | Q4_K_M | 4x Volta | 2,977.86 / 2,827.26 (512 / 2048) | 248.07 | 107.26 | 2.31x | 16/16 exact parity |
| **Qwen3.5-9B** | BF16 SafeTensors | 1x Volta | 1,973.02 / 1,693.59 (512 / 2048) | 60.87 | — | — | 16/16 exact parity |
| **Qwen3.5-9B** | BF16 SafeTensors | 2x Volta | 3,081.65 / 2,796.42 (512 / 2048) | 105.76 | — | — | 16/16 exact parity |
| **Qwen3.5-9B** | BF16 SafeTensors | 3x Volta | 2,998.62 / 2,700.51 (512 / 2048) | 130.87 | — | — | 16/16 exact parity |
| **Qwen3.5-9B** | BF16 SafeTensors | 4x Volta | 2,940.81 / 2,795.28 (512 / 2048) | 155.07 | — | — | 16/16 exact parity |
| **Qwen3.5-0.8B** | BF16 SafeTensors | 1x Volta | 13,522.26 / 9,982.65 (512 / 2048) | 429.34 | — | — | 16/16 exact parity |
| **Qwen3.5-0.8B** | BF16 SafeTensors | 2x Volta | 15,168.64 / 12,923.72 (512 / 2048) | 548.76 | — | — | 16/16 exact parity |
| **Qwen3.5-0.8B** | BF16 SafeTensors | 3x Volta | 13,145.38 / 11,460.78 (512 / 2048) | 575.44 | — | — | 16/16 exact parity |
| **Qwen3.5-0.8B** | BF16 SafeTensors | 4x Volta | 13,336.29 / 12,231.41 (512 / 2048) | 598.00 | — | — | 16/16 exact parity |

## Scope notes

- Dyalith v0.5.1 carries **841 statically audited kernels** across **17 GPU architectures** with **0 violations**: **665 NVIDIA SASS kernels across 10 targets** and **176 AMDGPU ISA kernels across 7 targets**. **541 unit tests pass**.
- **7 of 17 architectures are tested on physical GPUs**; the other **10 are offline static-audit-only targets**.
- Full LLM throughput is not yet in this ledger for A100 80 GB, RTX A4000 16 GB, L4 24 GB, or Instinct MI350X; those cards currently have HAL/DMA/compute suite results.
- On RTX 5080, full multi-GB throughput for Dense GQA GGUF and `W4A16_NVFP4` / `FP8` SafeTensors waits on free VRAM; **10/10 kernels PASS**.
- `Qwen4-35B-A3B` prefill is still token-by-token; decode is ahead of `llama.cpp-qwen4`, while prefill is behind CUDA. `TP=1` exceeds 32 GiB VRAM.
- `DeepSeek-V4.1-Flash` is the **476 GiB** model served as unmodified stock Hugging Face SafeTensors Native MXFP4, with IQ2_XXS variants also benchmarked.

---

# Technical appendix

<details>
<summary><strong>Hardware rigs, drivers, and methodology</strong></summary>

| Platform | GPUs | Peak memory BW | Host / driver | Backend | Scope |
| --- | --- | --- | --- | --- | --- |
| **Volta Workstation** | 4x 32 GiB Volta PCIe (mixed 2x V100S + 2x PG500; no NVLink) | ~876 GB/s per GPU (~3.5 TB/s HBM2) | Dual Xeon Gold 6240R (48C/96T, AVX-512), 640 GiB DDR4, 2x NVMe RAID0, Linux R580 | `sm_70` (0 CUDA) | LLM + OpenAI/SSE serving |
| **Blackwell Rig** *(with @Svette)* | GeForce RTX 5080 16 GiB (GB203, 84 SMs) | 960 GB/s GDDR7 | Ryzen 7 9800X3D, Open GPU Kernel Modules `620.85.02` + GSP | `sm_120a` (`QmdV05_00`, 0 CUDA) | LLM + OpenAI/SSE serving |
| **Ampere DC Host** | A100 80 GB PCIe (`0x20b5`, 108 SMs, `81,152 MiB` usable) | PCIe Gen4 HBM2e | Driver `595.112.07` | `sm_80` (`0xC6C0`, `QmdV02_04`, 0 CUDA) | HAL, DMA, compute suite |
| **Ampere Workstation** | RTX A4000 16 GB | GDDR6 | OpenRM `595.112.13` | `sm_86` (`0xC7C0`, `QmdV03_00`, 0 CUDA) | HAL, DMA, compute suite |
| **Ada Lovelace Host** | NVIDIA L4 24 GB | GDDR6 | OpenRM `595` | `sm_89` (`0xC9C0`, 0 CUDA) | HAL, DMA, FP8 compute suite |
| **Pascal Host** | 2016 GeForce GTX 1070 8 GiB (GP104, 15 SMs) | 256 GB/s GDDR5 | Linux R580 (`580.159.03`) | `sm_61` (0 CUDA) | LLM + OpenAI/SSE serving |
| **AMD CDNA 4 Host** | Instinct MI350X (`0x75a0`, 256 CUs, 8 XCC, `287.98 GiB` HBM3e) | HBM3e, 8192-bit bus | `/dev/kfd` ABI `1.23`, 64-bit doorbell v2.0 | `gfx950` (0 ROCm) | HAL, AQL, Matrix Core suite |

**Methodology:** pure `std` Rust with `RUSTFLAGS="-D warnings"`, `0` external crates in `Cargo.lock`, and `ldd` linked solely to `libc`, `libm`, and `libgcc_s`. No CUDA libraries, no ROCm libraries.

`dyalith --probe`, `dyalith --verify`, and `dyalith --serve` auto-detect NVIDIA (`/dev/nvidiactl`) and AMD (`/dev/kfd`) GPUs without architecture flags. Explicit flags (`--verify-*`, `--amd-probe`, `--amd-live-smoke`, `--serve-sm120`) remain aliases.

</details>

<details>
<summary><strong>7 architectures tested on physical GPUs (7 of 17)</strong></summary>

| Vendor | Arch | Hardware tested | Kernels | Result | Commands |
| --- | --- | --- | ---: | --- | --- |
| **NVIDIA** | `sm_70` | 4x 32 GiB Volta PCIe | 384 (`133,768` insns, `2,090.1 KiB`) | 95/95 Qwen3.5 kernels; TP=1..4; DeepSeek 476 GiB, Qwen4-35B, 27B, 9B, 0.8B | `--audit-sass` · `--verify` |
| **NVIDIA** | `sm_120a` | GeForce RTX 5080 16 GiB | 88 | 429.6 TF MXFP4; 122.9 TF INT8 prefill; 141.0 tok/s raw / 1,010 to 1,165 tok/s spec; 128K KV | `--audit-sass-sm120` · `--sm120-suite` |
| **NVIDIA** | `sm_80` | A100 80 GB PCIe (`QmdV02_04`) | 24 | 12/12 PASS: HAL, DMA, DMMA FP64, HMMA FP16/BF16, IMMA INT8, LDGSTS | `--audit-sass-sm80` · `--verify-ampere` |
| **NVIDIA** | `sm_86` | RTX A4000 16 GB (`QmdV03_00`) | 23 | PASS: HAL, DMA, HMMA FP16/BF16, IMMA INT8, LDGSTS | `--audit-sass-sm86` · `--verify-ampere` |
| **NVIDIA** | `sm_89` | NVIDIA L4 24 GB | 30 (`3,056` insns) | 11/11 PASS: 4x FP8 `QMMA.16832`, HMMA, IMMA, LDGSTS, DMA | `--audit-sass-sm89` · `--verify-ada` |
| **NVIDIA** | `sm_61` | 2016 GeForce GTX 1070 8 GiB | 25 | 18/18 gates; Qwen3.5-9B; Qwen3.5-0.8B BF16; OpenAI/SSE | `--audit-sass-sm61` · `--verify-pascal` |
| **AMD** | `gfx950` | Instinct MI350X (`287.98 GiB`) | 30 | 7/7 PASS: `/dev/kfd` ABI `1.23`, AQL, `v_mfma_f32_16x16x32_f16`, 0 ROCm | `--audit-isa-gfx950` · `--amd-live-smoke` |

</details>

<details>
<summary><strong>10 offline static-audit targets (10 of 17) — call for hardware testers</strong></summary>

These 10 backends pass offline static audits with **0 violations**, but have not executed on physical GPUs yet.

| Vendor | Arch | Target GPUs | Kernels | Audit and test commands |
| --- | --- | --- | ---: | --- |
| **NVIDIA** | `sm_50` | Maxwell 1st Gen (GTX 750 Ti, Quadro M1200) | 20 | `--audit-sass-sm50` · `--verify-maxwell` |
| **NVIDIA** | `sm_52` | Maxwell 2nd Gen (GTX 980 Ti, Tesla M40, M60) | 20 | `--audit-sass-sm52` · `--verify-maxwell` |
| **NVIDIA** | `sm_60` | Pascal GP100 (Tesla P100 12/16 GB) | 21 | `--audit-sass-sm60` · `--verify-pascal` |
| **NVIDIA** | `sm_75` | Turing (Tesla T4, RTX 2080 Ti, RTX 2060) | 30 | `--audit-sass-sm75` · `--verify-turing` |
| **AMD** | `gfx906` | Vega 20 (Instinct MI50, MI60, Radeon VII) | 24 | `--audit-isa-gfx906` · `--amd-live-smoke` |
| **AMD** | `gfx90a` | CDNA 2 (Instinct MI210, MI250X) | 24 | `--audit-isa-gfx90a` · `--amd-live-smoke` |
| **AMD** | `gfx942` | CDNA 3 (Instinct MI300X, MI325X) | 26 | `--audit-isa-gfx942` · `--amd-live-smoke` |
| **AMD** | `gfx1030` | RDNA 2 (RX 6800, RX 6900 XT) | 24 | `--audit-isa-gfx1030` · `--amd-live-smoke` |
| **AMD** | `gfx1100` | RDNA 3 (RX 7900 XT / XTX, Strix Halo) | 23 | `--audit-isa-gfx1100` · `--amd-live-smoke` |
| **AMD** | `gfx1200` | RDNA 4 (RX 9070, RX 9070 XT) | 25 (`1,061` insns) | `--audit-isa-gfx1200` · `--amd-live-smoke` |

**Totals:** NVIDIA `20 + 20 + 21 + 25 + 384 + 30 + 24 + 23 + 30 + 88 = 665`; AMD `24 + 24 + 26 + 30 + 24 + 23 + 25 = 176`; combined **841 / 841 kernels, 0 violations**.

</details>

<details>
<summary><strong>Modular build sizes and auto-detection</strong></summary>

| Cargo build profile | Flags | Size | Tested on hardware |
| --- | --- | ---: | --- |
| **AMD CDNA lean** | `--no-default-features --features amd-cdna,verify` | **914 KiB** | 7/7 PASS on Instinct MI350X (`gfx950`) |
| **NVIDIA Volta** | `--no-default-features --features nvidia-sm70` | **8.2 MiB** | Volta `sm_70` engine and server |
| **Universal (17 archs)** | default (`all`) | **13.7 MiB** (`14,337,968 B`, down from `18.8 MiB`) | 7/7 PASS MI350X, 12/12 PASS A100 |

</details>

<details>
<summary><strong>AMD CDNA 4 (gfx950, Instinct MI350X): 7/7 pass, zero ROCm</strong></summary>

Measured on AMD Instinct MI350X (`0x75a0`, `gfx_target_version=90500`, 256 CUs, 1,024 SIMDs, 8 XCC, Wave64, `160 KiB` LDS, `fclk=2,200 MHz`). The card reports `287.98 GiB` VRAM (`287.41 GiB` free) on an 8192-bit bus with 1 PCIe and 7 XGMI links (`76,000 MB/s` each). The pure-Rust AMDHSA ELF64 payload is `20,864` bytes (`30` kernels) with `userptr` queue BOs on `/dev/kfd` ABI `1.23`.

Runtime maps check, both before and after run, both binaries: `rocm_maps=0, hip_maps=0, hsa_maps=0, cuda_maps=0, llvm_maps=0`. `ldd` shows only `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, and `ld-linux-x86-64.so.2`.

| Step / kernel | Result | Lean `914 KiB` latency | Universal `13.7 MiB` latency |
| --- | --- | ---: | ---: |
| Zero-shader AQL `BARRIER_AND` | signal `1 -> 0` | `11.3 us` | `11.5 us` |
| 1/7 `smoke_noop_store` | exact magic `0x4459414C` (64 lanes) | `12.7 us` | `13.0 us` |
| 2/7 `residual_add_f32` | `max_abs_err=0.00e0` (`0 ULP`, 256 f32) | `12.6 us` | `12.7 us` |
| 3/7 `rmsnorm_f32` | `max_abs_err=3.58e-7` (`< 1e-4`, `dim=64`) | `13.5 us` | `13.0 us` |
| 4/7 `swiglu_f32` | `max_abs_err=4.77e-7` (`< 1e-3`, `n=64`) | `11.8 us` | `12.0 us` |
| 5/7 `gemv_f16_f32` | `err=3.58e-7` (`< 1e-2`, `k=64`) | `12.1 us` | `11.7 us` |
| 6/7 `gemv_s8_ubyte_unpack` | `err=9.54e-6` (`< 1e-3`, `words=64`) | `12.3 us` | `12.1 us` |
| 7/7 `mfma_f16_16x16x32` (`v_mfma_f32_16x16x32_f16`) | `max_abs_err=0.00e0` (`256/256` f32 `== 32.0`, `LDS=2 KiB`) | `12.3 us` | `12.1 us` |
| 100-iter host GTT `residual_add_f32` (`12.58 MB`) | median `198.2 us` / `200.5 us` | **63.49 GB/s** | **62.77 GB/s** |

This confirms HAL, AQL, DMA, and CDNA 4 Matrix Core execution on physical MI350X hardware. Full LLM benchmarks on AMD GPUs have not been run yet.

</details>

<details>
<summary><strong>NVIDIA Ampere and Ada compute suites (sm_80, sm_86, sm_89)</strong></summary>

All three GPUs auto-detect via `dyalith --probe` and `dyalith --verify` with `0` CUDA libraries in `ldd`. Full LLM inference benchmarks on these cards are next.

### Ampere DC (`sm_80`, A100 80 GB PCIe, `0x20b5`, `0xC6C0`, `QmdV02_04`): 12/12 PASS

Hardware: `108` SMs, `81,152 MiB` usable VRAM, `sm_version=0x802`, `sass=0x82`, `dual_ce=true`, classes `usermode=0xC561`, `gpfifo=0xC56F`, `compute=0xC6C0`, `dma=0xC6B5`, driver `595.112.07`.

| # | Check | Measured result |
| ---: | --- | --- |
| 1 | `smoke_write_tid_sm8x` | PASS |
| 2 | `vec_add_f32_sm8x` | PASS (`0.03 ms`) |
| 3 | `gemv_bf16_sm8x` | PASS (`8x64` exact) |
| 4 | `dmma_884_f64_sm80` | PASS (`64/64` exact `= 25.0`) |
| 5 | `probe_smem_alloc_only_sm8x` | PASS |
| 6 | `probe_smem_sts_lds_sm8x` | PASS |
| 7 | `probe_smem_bar_sync_sm8x` | PASS |
| 8 | `cp_async_copy_sm8x` (`LDGSTS.E.BYPASS.128`) | PASS |
| 9 | `hmma_16816_f32_sm8x` | PASS (`128/128` exact `= 18.5`) |
| 10 | `hmma_16816_bf16_sm8x` | PASS (`128/128` exact `= 30.5`) |
| 11 | `imma_16832_s8_sm8x` | PASS (`128/128` exact `= -92`) |
| 12 | DMA (`0xC6B5`) 16 MiB roundtrip | PASS (`H2D=26.73 GB/s`, `D2H=24.94 GB/s`, bit-exact) |

Probe 16 MiB DMA: `H2D=26.74 GB/s`, `D2H=25.00 GB/s`, bit-exact.

### Ampere (`sm_86`, RTX A4000 16 GB, `0xC7C0`, `QmdV03_00`): PASS

Passed `smoke`, `vec_add`, `gemv_bf16`, `LDGSTS.E.BYPASS.128`, `HMMA FP16/BF16` (`128/128` exact), `IMMA INT8` (`128/128` exact), and PCIe DMA (`H2D=12.04 GB/s`, `D2H=13.12 GB/s`, bit-exact, `0` CUDA).

### Ada Lovelace (`sm_89`, NVIDIA L4 24 GB, `0xC9C0`): 11/11 PASS

Passed all 4 FP8 `QMMA.16832` variants (`E4M3xE4M3`, `E5M2xE5M2`, `E4M3xE5M2`, `E5M2xE4M3`, `128/128` exact), `HMMA FP16/BF16`, `IMMA INT8`, `LDGSTS`, and PCIe DMA (`H2D=13.30 GB/s`, `D2H=13.16 GB/s`, bit-exact, `0` CUDA).

</details>

<details>
<summary><strong>Volta sm_70: DeepSeek-V4.1-Flash 476 GiB configurations, telemetry, and kernel microbenchmarks</strong></summary>

Reference rig: 4x 32 GiB Volta PCIe (128 GiB HBM2, no NVLink), dual Xeon Gold 6240R, 640 GiB DDR4-2400 ECC, 2x NVMe RAID0.

| Format / mode | Workload | Decode | Prefill / latency | Notes |
| --- | --- | ---: | ---: | --- |
| IQ2_XXS GGUF | Code / Warm / 80K cold | 284.1 / 115.4 tok/s | 3,834 tok/s (20.9 s) | 95%–99% VRAM expert hit, 0 CUDA |
| IQ2_XXS (`10.5M` TQ) | Live agent (300K / 829K ctx) | 188.6 / 102.2 tok/s | 3,580 / 3,326 tok/s (`pk 4,460`) | 1,020 gen at 188.6 (`15.44x` acc); 1.14M+ live hot slots |
| Native MXFP4 (Cold) | Cold (248K / 488K / 813K) | 45–82.6 tok/s | 2,537 / 2,987 / 3,647 tok/s | Peak 5,224 tok/s at 813K (741 W); 3.4x–5.1x vs CUDA |
| Native MXFP4 (Live) | Coding (90K / 277K / 1M ctx) | 111.9 / 107.1 tok/s | 182–795 ms TTFT | Peak 142.3 tok/s (1M FP4 KV), 0 ULP |
| Native MXFP4 (Warm) | Inline CED (8K / 16K / 32K) | — | 1,520 / 2,020 / 2,713 tok/s | 5.38 / 8.03 / 12.11 s, 0 ULP |
| Native MXFP4 (Tree) | Lossless TreeSpark (`T=0 / T=1`) | 58.5–68.8 / 50.3 tok/s | — | 1.52x / 1.20x lossless (`16/16` SHA-16 match) |
| Native MXFP4 (`B=2..4`) | Continuous batching (`B=2 / B=4`) | 47.5 / 55.9 agg tok/s | 87 ms (`B=1`) | 3.30x MoE scaling (`B=4`) |
| Single-V100S SASS | `2304^3 / 4096^3` GEMM and MoE | 876 GB/s (~97% HBM2) | 97.01 eff TF (1.48x cuBLAS) | 77.94 TF (+19.1% vs cuBLAS FP16); 6.75 us decode GEMV |
| Zero-Host BAR1 AR | `M = 1/4/6/12` (40 layers) | — | 13.7–38.5 us | 37x less host wait |
| `10.5M` KV and `.brain` | TurboQuant + SHA-256 persistence | 1.24M hot (4 slots) | 582.7 us (10M step) | 50.8 ms `.brain`, ~3.0 s `VTKV0001` warm recovery |
| 63-Task Quality Suite | Sealed sandbox (`T=1.0`) | 62 / 63 (98.4%) | 242 / 243 checks | Matches CUDA baseline, 0 bad JSON |

**Resource footprint:** `32,007 / 32,768 MiB` per GPU (`6,332` expert slots/GPU, `107.0 GiB` total = 41.2%), `259.7 GiB` NUMA-pinned 2 MiB hugepages, `189.17 GiB` `Engram` resident in RAM, warm boot `169–180 s`.

### Fused kernel 3-arm A/B (`Maya-S IQ2_XXS`)

| Arm | Boot | Short parity (8 tok) | Decode (128 tok) | AllReduce mean | `p99` jitter | Parity vs A |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Arm A (`DYALITH_DS4_FUSED=0`) | `76.26 s` | `79.58 tok/s` | `74.36 tok/s` (`acc=2.67`) | `2.628 ms` | `44.72 ms` | baseline |
| Arm B (`DYALITH_DS4_FUSED=1`) | `76.37 s` | 85.05 tok/s (+6.9%) | 76.00 tok/s (+2.2%) | 2.546 ms | 41.77 ms | 128/128 exact |
| Arm B2 (`FUSED=1 --mtp-pruned-vocab 40500`) | `76.34 s` | 85.12 tok/s (+7.0%) | 75.19 tok/s (`acc=2.72`) | 2.598 ms | 42.52 ms | exact match |

### Serve LRU scaling (`TP=1/2/3/4`) — boot, hit rate, AllReduce, parity

| Model variant | Mode | TP | Boot (s) | Hit % | Decode tok/s | Prefill tok/s | AR (ms) | Parity (24t) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ds4_iq2xxs_1m_tq` | Warm (`prewarm=70`) | 4 | 77.05 | 95.22% | 79.20 | 363.90 | 2.574 | exact |
| `ds4_iq2xxs_1m_tq` | Warm (`prewarm=70`) | 3 | 117.07 | 81.24% | 48.56 | 141.64 | 5.500 | baseline |
| `ds4_mxfp4_64k_fp4` | Warm (`prewarm=70`) | 4 | 139.08 | 72.13% | 31.38 | 95.88 | 3.687 | exact |
| `ds4_mxfp4_64k_fp4` | Warm (`prewarm=70`) | 3 | 161.10 | 59.21% | 22.53 | 63.07 | 4.103 | baseline |
| `ds4_iq2xxs_1m_tq` | Cold (`prewarm=0`) | 4 | 72.04 | 11.22% | 22.09 | 64.95 | 14.012 | exact |
| `ds4_iq2xxs_1m_tq` | Cold (`prewarm=0`) | 3 | 62.05 | 10.07% | 19.74 | 51.44 | 9.649 | exact |
| `ds4_iq2xxs_1m_tq` | Cold (`prewarm=0`) | 2 | 76.04 | 10.00% | 19.67 | 54.77 | 11.164 | exact |
| `ds4_iq2xxs_1m_tq` | Cold (`prewarm=0`) | 1 | 88.05 | 4.71% | 13.50 | 31.95 | 0.181 | baseline |
| `ds4_mxfp4_64k_fp4` | Cold (`prewarm=0`) | 4 | 123.06 | 12.61% | 14.87 | 38.11 | 16.117 | exact |
| `ds4_mxfp4_64k_fp4` | Cold (`prewarm=0`) | 3 | 136.07 | 10.64% | 15.79 | 37.04 | 4.911 | exact |
| `ds4_mxfp4_64k_fp4` | Cold (`prewarm=0`) | 2 | 165.09 | 7.91% | 14.72 | 40.01 | 15.554 | exact |
| `ds4_mxfp4_64k_fp4` | Cold (`prewarm=0`) | 1 | 143.07 | 4.95% | 9.03 | 23.43 | 1.061 | baseline |

</details>

<details>
<summary><strong>Volta sm_70: Qwen4-35B-A3B vs CUDA engines</strong></summary>

40 layers, 256 experts top-8, `hc=4`, 16-head n-gram PLE (`38.23 GB` + `21.76 GB` PLE shard, `Q8_0`), 0 CUDA.

| Engine | Backend | Decode (128 tok) | Prefill 512 | Prefill 2048 | VRAM / GPU | Notes |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **Dyalith (`--qwen35moe`)** | Pure Rust `sm_70` (0 CUDA) | 112.02 tok/s (`8.93 ms`) | 109.58 tok/s | 106.57 tok/s | `9.41 GiB x 4` | `6.97 s` warm load; token-by-token prefill |
| **`llama.cpp-qwen4`** | CUDA + cuBLAS (`-sm layer`) | 87.4 tok/s | 1,294.6 tok/s | 2,466.7 tok/s | `7.7–9.8 GiB` | ~10–15 s load |
| **`llama.cpp` CUDA** | CUDA + cuBLAS | unsupported | unsupported | unsupported | — | `unknown pre-tokenizer type: 'qwen4'` |
| **Strata (`v0.1.45.7`)** | CUDA 12 | shape mismatch | shape mismatch | shape mismatch | — | Rejects `ff_exp=512` pack |

Dyalith decode runs **+28.2% to +32.9% faster** than `llama.cpp-qwen4` CUDA on the same GPUs and weights. Next release adds batched Tensor-Core prefill for `qwen4exp`. `TP=1` exceeds 32 GiB VRAM.

</details>

<details>
<summary><strong>Volta sm_70: warm OS page-cache scaling detail (load, weights, ms/tok)</strong></summary>

Warm OS page cache, `16/16` exact parity.

| Model | TP | Load (s) | Weights | Decode tok/s | `ms/tok` | Prefill 512 tok/s | Prefill 2048 tok/s | CUDA baseline decode tok/s |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-Q8_0` | 2 | 9.07 | `18.34 GiB x 2` | 114.94 | 8.70 | 118.84 | 111.38 | 87.7 (short) |
| `Qwen4-35B-A3B-Q8_0` | 3 | 7.87 | `13.82 / 11.64 / 11.70 GiB` | 108.70 | 9.20 | 111.38 | 104.28 | 89.3 (short) |
| `Qwen4-35B-A3B-Q8_0` | 4 | 6.64 | `9.41 GiB x 4` | 111.62 | 8.96 | 113.68 | 106.22 | 87.6 (short) |
| `Qwen3.8-27B-UD-IQ4_XS` | 1 | 8.87 | `13.00 GiB` | 54.17 | 18.46 | 789.95 | 656.91 | 41.12 |
| `Qwen3.8-27B-UD-IQ4_XS` | 2 | 5.03 | `6.50 GiB x 2` | 80.92 | 12.36 | 1,130.90 | 1,009.74 | 41.11 |
| `Qwen3.8-27B-UD-IQ4_XS` (256-aligned) | 3 | 4.47 | `13.47 GiB` | 89.17 | 11.22 | 1,094.33 | 974.15 | 41.87 |
| `Qwen3.8-27B-UD-IQ4_XS` | 4 | 3.23 | `3.25 GiB x 4` | 101.07 | 9.89 | 1,138.10 | 1,073.45 | 41.01 |
| `Qwen3.5-9B-BF16` | 1 | 8.82 | `14.79 GiB` | 60.87 | 16.43 | 1,973.02 | 1,693.59 | — |
| `Qwen3.5-9B-BF16` | 2 | 5.47 | `7.39 GiB x 2` | 105.76 | 9.46 | 3,081.65 | 2,796.42 | — |
| `Qwen3.5-9B-BF16` | 3 | 3.98 | `14.79 GiB` | 130.87 | 7.64 | 2,998.62 | 2,700.51 | — |
| `Qwen3.5-9B-BF16` | 4 | 3.11 | `3.70 GiB x 4` | 155.07 | 6.45 | 2,940.81 | 2,795.28 | — |
| `Qwen3.5-9B-Q4_K_M` | 1 | 3.66 | `5.20 GiB` | 145.63 | 6.87 | 2,517.28 | 2,070.96 | 110.38 |
| `Qwen3.5-9B-Q4_K_M` | 2 | 2.13 | `2.60 GiB x 2` | 203.55 | 4.91 | 3,406.55 | 3,078.09 | 107.83 |
| `Qwen3.5-9B-Q4_K_M` | 3 | 1.79 | `5.29 GiB` | 226.34 | 4.42 | 3,246.62 | 2,904.03 | 109.08 |
| `Qwen3.5-9B-Q4_K_M` | 4 | 1.54 | `1.30 GiB x 4` | 248.07 | 4.03 | 2,977.86 | 2,827.26 | 107.26 |
| `Qwen3.5-0.8B-BF16` | 1 | 1.43 | `1.40 GiB` | 429.34 | 2.33 | 13,522.26 | 9,982.65 | — |
| `Qwen3.5-0.8B-BF16` | 2 | 0.97 | `0.70 GiB x 2` | 548.76 | 1.82 | 15,168.64 | 12,923.72 | — |
| `Qwen3.5-0.8B-BF16` | 3 | 0.92 | `1.41 GiB` | 575.44 | 1.74 | 13,145.38 | 11,460.78 | — |
| `Qwen3.5-0.8B-BF16` | 4 | 0.92 | `0.35 GiB x 4` | 598.00 | 1.67 | 13,336.29 | 12,231.41 | — |

Notes: earlier `v0.4.0` TP=4 runs recorded `247.70 tok/s` (`2.31x` vs CUDA `107.26 tok/s`) on `Qwen3.5-9B-Q4_K_M`, and `101.14 tok/s` (`2.47x` vs CUDA `41.00 tok/s`) on `Qwen3.8-27B-UD-IQ4_XS`. On `TP=3`, 256-element FFN alignment dropped `27B` VRAM from `16.62` to `13.47 GiB` and lifted decode from `82.19` to `89.17 tok/s`.

</details>

<details>
<summary><strong>Volta sm_70: Hermes 4-way agent stress suite</strong></summary>

Run on 4x 32 GiB Volta PCIe (`TP=4`, `--max-context 65536`, 0 CUDA, clean release to `1 MiB`).

| Model | Format | Load | Parallel wall time | Result | Cached tokens |
| --- | --- | ---: | ---: | --- | ---: |
| `Qwen3.8-27B-UD-IQ4_XS` | GGUF (`13.01 GiB`) | `3.15 s` | 41 s | 4/4 exact | `68,720` (`15` hits) |
| `Qwen3.5-9B` | BF16 SafeTensors (`14.79 GiB`) | `3.59 s` | 32 s | 4/4 exact | `78,484` (`17` hits) |

</details>

<details>
<summary><strong>Blackwell sm_120a (RTX 5080 16 GiB): Qwen3.5-9B detail, kernel suites, Dense GQA, and DMA</strong></summary>

Built with **@Svette** on GeForce RTX 5080 16 GiB (GB203, 84 SMs, 960 GB/s GDDR7). Host: Ryzen 7 9800X3D, Open GPU Kernel Modules `620.85.02`, `QmdV05_00`, 88 audited `sm_120a` kernels, 0 CUDA.

### Qwen3.5-9B token/s and latency detail

| Engine / mode | Backend and workload | Speed | Latency | Notes |
| --- | --- | ---: | ---: | --- |
| Dyalith `--sm120-qwen35` (raw) | Pure Rust `sm_120a` (0 CUDA) | 141.0 tok/s | `7.09 ms/tok` | +14% to +18% vs `llama.cpp` CUDA |
| `llama.cpp` `llama-bench` | CUDA + cuBLAS + graphs | `119.16 ± 0.19 tok/s` | `8.39 ms/tok` | Same RTX 5080 and GGUF |
| Dyalith fused INT8 IMMA prefill (128 tok) | `IMMA.16832` quantized | 4,792 tok/s | `26.7 ms` | +13.3% vs CUDA (`4,231 tok/s`) |
| Dyalith fused INT8 IMMA prefill (512 tok) | `IMMA.16832` quantized | 6,623 tok/s | `77.3 ms` | +9.5% vs CUDA (`6,047 tok/s`) |
| Dyalith lossless spec (suffix / prediction) | Fused `M=16/32` HMMA check | 1,010 to 1,165 tok/s | `0.86 to 0.99 ms/tok` | 8.4x vs raw, exact token parity |
| Dyalith `Q8_G32` KV serving | OpenAI/SSE, tool-call streaming | up to `128K` ctx | — | 3.56x smaller KV; 16 GiB GDDR7; tenant-isolated prefix + DeltaNet cache |

### Kernel, Dense GQA, SafeTensors, and DMA suites

| Suite / kernel | Workload | Exactness | Measured speed |
| --- | --- | --- | ---: |
| `OMMA.SF.16864` (`--sm120-suite`) | `4096x4096x16384` / `4096^3` MXFP4 | `0.00e0` (2.15B MMAs, 0 mismatch) | 429.61 / 404.93 TFLOP/s |
| Fused INT8 IMMA prefill | `Q4` / `Q5` quantized prefill | exact audit | 122.9 / 116.8 TFLOP/s (exceeds `112.6 TF` BF16 peak) |
| `IMMA.16832.S8` (`--sm120-suite`) | `4096^3` INT8 GEMM | `0 ULP` exact | 291.96 TOP/s (`0.471 ms`) |
| `HMMA.16816.F32` (`--sm120-suite`) | `4096^3` FP16 / BF16 GEMM | `0.00e0` exact | 102.47 / 102.43 TFLOP/s |
| Fused `64x64x32` quant to HMMA | `512x4096x4096` `Q4/Q5/Q6` | `0.00e0` | 82.6 / 80.7 / 66.0 TFLOP/s |
| Quantized GEMVs (`Q4/Q5/Q6/Q8`) | `32768x4096` uncached | `1.18e-5..1.07e-4` | 890.6–900.1 GB/s (92.8%–93.8% peak) |
| `Sm120GqaEngine` (Llama-3 8B Q8 / BF16) | 32 layers (`6.51 / 13.00 GiB`) | `4.47e-6 / 2.15e-6` | 103.66 / 59.06 tok/s (513 kernels / 1 doorbell) |
| Dense GQA GGUF & `W4A16_NVFP4` / `FP8` SafeTensors | `Qwen2.5`, `Qwen3`, `Llama-3`, `Mistral` | 10/10 kernels PASS | Full multi-GB throughput waits on free VRAM |
| PCIe DMA (`0xCAB5`) | 16 MiB H2D / D2H | bit-exact | 43.14 / 51.41 GB/s |

</details>

<details>
<summary><strong>Pascal sm_61 (2016 GeForce GTX 1070 8 GiB): low-level and serving detail</strong></summary>

Measured on a 2016 GeForce GTX 1070 8 GiB (GP104, 15 SMs, 256 GB/s GDDR5, Linux R580 `580.159.03`, 0 CUDA).

- PCIe DMA (`0xC1B5`): `H2D=12.47 GB/s`, `D2H=12.45 GB/s`, bit-exact.
- 18/18 Pascal kernel gates PASS: BF16 GEMV microbench reached `225.7–228.9 GB/s` (`88.2%–89.4%` of GDDR5 peak); Q4 GEMV reached `198.0–199.3 GB/s`.
- OpenAI/SSE serving (`--serve`): `/health`, `/v1/models`, JSON, SSE, and `tool_calls` all returned `200 OK` (`5,491 / 8,192 MiB` VRAM, `39.6 W`, `57 C`).

| Model | Mode | Peak VRAM | Decode tok/s | Effective BW | Parity |
| --- | --- | ---: | ---: | ---: | --- |
| `Qwen3.5-9B-Q4_K_M` | Auto `SealKV4` (`216K` ctx) + disk `mmap` | `5,491 MiB` | 33.03 (35.00 short) | 184.2 GB/s (72.0%) | 100% match vs FP32 |
| `Qwen3.5-9B-Q4_K_M` | FP32 KV (`2K` ctx) | `5,611 MiB` | 35.57 | 198.4 GB/s (77.5%) | baseline |
| `Qwen3.5-0.8B` (BF16 SafeTensors) | Auto `SealKV4` (`1.60M` ctx) + `mmap` | `1,545 MiB` | 117.15 (127.44 short) | 176.4 GB/s (68.9%) | coherent BF16 |
| `Qwen3.5-0.8B` (BF16 SafeTensors) | FP32 KV | `1,584 MiB` | 129.52 | 195.0 GB/s (76.2%) | baseline |

</details>

<details>
<summary><strong>Attribution and scientific foundations</strong></summary>

- [FOUNDATIONS.md](FOUNDATIONS.md): ranked list of **66 primary scientific works** (country, author, year, title, and subsystem).
- [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md): credits **@Svette** and open-source engineering references: NVIDIA `open-gpu-doc`, Mesa Nouveau/NVK, Linux `amdkfd`, HSA AQL, LLVM AMDGPU, `Strata`, `Basalt-Ada`, `ExLlamaV3`, `powderluv/plasm`, `warpgrid`, `BLACKADDER`, `magneto`, `Basalt-Pulse`, `MFlashKV`, `llama.cpp`, and `tinygrad`.

</details>

---

Licensed under [MIT-NoClaude-OpenAI-1.0](LICENSE) · Dyalith v0.5.1.
