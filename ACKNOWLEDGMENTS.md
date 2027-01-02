# Acknowledgments & Engineering Attributions

Dyalith builds its pure-Rust (`std`-only) runtime, zero-CUDA `/dev/nvidia*` and zero-ROCm `/dev/kfd` HALs, static SASS and AMDGPU ISA auditors, multi-generation GPU assemblers, and Zero-Host `BAR1` P2P AllReduce from scratch.

This file separates **code contributors and collaborators** from **open-source engineering projects and modern adaptations** that informed Dyalith modules. For the **initial mathematical and scientific pioneers** behind each algorithm (checked against primary sources), see [`FOUNDATIONS.md`](FOUNDATIONS.md). For license notices, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## 1. Code Contributors & Collaborators

| Contributor | Area / Contribution |
| --- | --- |
| **Ivan Vetrohonov (`vaderhatt`)** | Founder and architect: Volta `sm_70`, Maxwell, Pascal, Turing, Ampere, and Ada SASS backends, zero-CUDA `/dev/nvidia*` HAL, `ds4_engine`, `qwen35` engines, `dyalith-shield`, `dyatop`, and release builds. |
| **@Svette** | Blackwell `sm_120a` enablement and `Qwen3.5-9B` on RTX 5080 (`QmdV05_00`, `OMMA.SF`, `IMMA.16832`). V100S fusion adaptation with fused `M=16/32` HMMA speculative decode (`140` raw, `988-1,138 tok/s`). Added fused `LDSM` + `IMMA` prefill (`6,623 tok/s` at 512 tokens, `4,792 tok/s` at 128 tokens) and `M=1` SwiGLU GEMV (`141 tok/s`). Added `Q8_G32` 128K KV, prefix cache, `tool_calls` SSE, `dyatop` Blackwell updates, Dense GQA GGUF engine, and `W4A16_NVFP4`/`FP8`/`BF16` SafeTensors engine. Total is `88` `sm_120a` kernels, plus `--serve-sm120` and `dyalith.ai` design system. |
| **@nabbic** | Community hardware testing on GeForce RTX 2080 SUPER (`sm_75`, TU104, OpenRM `620.70.10`): DMA test, `Qwen3.5-9B-Q4_K_M` run (`~42.5 tok/s` at `150W`), and GitHub Issue #11 stall and scoreboard bug report (`smoke_write_tid_sm75`, `hmma_1688_smoke_sm75`). |
| **@bajaarbot** | Community hardware testing on GeForce RTX 4060 Ti 16 GB (`sm_89`, AD106) and GitHub Issue #9 test output (PCIe width display update in `ada_verify.rs`). |

---

## 2. Open-Source Engineering Implementations & Inspirations

> **Attribution Principle:** We credit each project and engineer below as an **engineering adaptation**, never as the mathematical inventor when earlier scientific work exists. Primary citations live in [`FOUNDATIONS.md`](FOUNDATIONS.md).

| Engineer / Team / Project | Repository / Reference | Inspired Dyalith Modules & Engineering Ideas | Primary Scientific Origin (see `FOUNDATIONS.md`) |
| --- | --- | --- | --- |
| **Alexey Fateev (`@superalesha`)** | *Strata / `qwen4-opt` / Tundra v0.3.1 / `alesha-pro/llm.asm`* | MoE `route_and_plan`, `Q8_INPLACE`, host-RAM PLE offload. 3-tier prefix cache (`NvmePrefixTier`), pruned draft vocabulary, P2P boot probe (`p2p_probe.rs`), and pipe prefill relay. Residency planner, `K8/V4` split KV, CoW snapshots, FROST codec, draft gate, vocabulary swap, and `sm_70` notes. | Kilburn et al. (1962), Belady (1966) / Denning (1968), Daley & Dennis (1968), Morrison (1968), Bobrow et al. (1972), Lloyd (1957/1982) / Max (1960), LBG (1980), Shannon (1948) / Zipf (1935), Huang et al. / Narayanan et al. / Shoeybi et al. (2019), Kartsev (1967-1984) |
| **Yash (`@Yash456k`)** | *Basalt-Ada* | Branchless `IDP4A` EXL3 trellis FP16/INT8 decode, mixed-bitrate `Bundle` CTA routing, 4 KiB SMEM union layout, zero-VRAM disk `mmap` token embeddings (`MmapEmbdTable`), and scalar residual tree speculative rejection (`MarginProtection`). | Marcellin & Fischer (1990), Sylvester (1867) / Hadamard (1893) / Walsh (1923), Daley & Dennis (1968), Stern et al. (2018) |
| **`turboderp` (`ExLlamaV3`) & Albert Tseng et al. (`QTIP`, Cornell, 2024)** | *ExLlamaV3 / QTIP* (`arXiv:2406.11235`) | EXL3 trellis quantization container (`exl3_trellis.rs`, rates `3..=8`) and Hadamard incoherence processing (`suh`/`svh`, FWHT-128). | Marcellin & Fischer (1990), Sylvester (1867) / Hadamard (1893) / Walsh (1923) |
| **Anush Elangovan (`@AnushElangovan`, `powderluv/plasm`) & `DFlash-2` authors** | *`powderluv/plasm` / `DFlash-2`* | `B=8` single-read block speculative verify GEMMs (`dflash_verify_sm70.rs`), batched `BAR1` AllReduce scheduling, and bare-metal GPU kernel design inspiration. | Stern et al. (2018), Leviathan et al. (2022), Chen et al. (2023) |
| **Morris Yau (`@MorrisYau`)** | *Zero-Entropy Speculative Decoding* (`arXiv:2612.25280`) | Fixed-RNG Philox deterministic target/verifier coupling (`zero_entropy_spec.rs`). | Doeblin (1938), Kantorovich (1942), Gumbel (1954), Vasershtein (1969), Dobrushin (1970) |
| **Daniel Polistchuck (`@danielpolist`)** | *warpgrid 1.0* | `SealKV int4_bms` block-min-scale asymmetric INT4 KV cache (`sealkv.rs`, `sealkv_sm70.rs`) and persistent SSD prefix caching. | Liu et al. (2024, *KIVI*), Kilburn et al. (1962) |
| **Yuvraj Singh Bhadoria (`@YuvrajInfer`)** | *ReFrame* | Elastic Expert-KV Typed Frame Rebinding (`elastic_frame_pool.rs`) for MoE serving under VRAM pressure. | Kantorovich (1939/1948), Kilburn et al. (1962) |
| **James Jackson (`@unifiedenergy11`)** | *PhaseGlimmer / `prespeech` (MIT)* | Zero-decompression MLA latent KV compression concepts informing `dyalith-kv`, and opt-in prefill-time ungroundedness/refusal early-halt probe (`prespeech.rs`, default disabled). | DeepSeek-AI (2024-2026), Zandieh et al. (2025, *TurboQuant*), Jaccard (1901) / Salton et al. (1975), Tikhonov (1943/1963), Vapnik et al. (1963) |
| **SGLang Team (L. Zheng et al.)** | *SGLang / Unified Radix Cache (URC)* | Hybrid linear-state + full-attention prefix sharing design across cached conversation prefixes (`cow_snapshot.rs`, `nvme_prefix_tier.rs`). | Morrison (1968, *PATRICIA*), Bobrow et al. (1972) |
| **`@Darkfibr3`** | *BLACKADDER v2.8.0* | AMD `v_cvt_f32_ubyte0..3` offset-binary packed INT8 decode at `VGPR <= 64`, `PRIV=0/VSP=0/SSP=0` zero-spill audit gates, and ring-batched indirect AQL MoE dispatch (`aql.rs`, `kernels_cdna.rs`, `kernels_rdna.rs`, `kernels_vega_rdna2.rs`). | Burks, Goldstine, & von Neumann (1946), IEEE 754, Shazeer et al. (2017) |
| **`@casual_joker`** | *magneto* | Dual-queue AMD aux-stream PCIe/XGMI P2P overlap via dedicated SDMA queue + HSA barrier signal handoff (`device.rs`). | HSA v1.2, IBM 709 / CDC 6600 DMA channels (1958-1964) |
| **`@Sedmio`** | *Basalt-Pulse* | L2-striped INT8 prefill scheduling and Split-K INT8 decode kernel layout (`frost_l2_sm61.rs`, `frost_l2_sm70.rs`). | Jia et al. (2018), Kartsev (1967-1984) |
| **MiniMax / `@OwnYourCompute`** | *`MFlashKV`* | 3-layer-ahead async 4 KiB paged sparse KV prefetcher over OS page cache / file-backed `mmap` (`mflash_prefetch.rs`). | Kilburn et al. (1962), Smith (1978), Fu et al. (1992) |
| **Georgi Gerganov, `llama.cpp`, `ik_llama.cpp`, & `ggml` contributors** | `ggml-org/ggml`, `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp` | GGUF v2/v3 container format, `IQ2_XXS` E8 magnitude table, and `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`IQ2_*` quantization format interoperability (`dyalith-formats`, `dyalith-core`). | Voronoy (1908), Kabatyanskii & Levenshtein (1978) |
| **George Hotz & `tinygrad` contributors** | `tinygrad` (`NV=1`) | Demonstrated direct Linux NVRM / UVM `ioctl` GPU submission without `libcuda.so`, informing `dyalith-hal-nvrm`. | - |
| **NVIDIA `open-gpu-doc` / `open-gpu-kernel-modules`, Mesa Nouveau (`gm107` / `nve4` / `nak`) & NVK, `envytools`, Scott Gray (`MaxAs`), `TuringAs`, & `CuAssembler` authors** | `clc6c0qmd.h`, `clc6c0.h`, `clc7c0qmd.h`, `clc7c0.h`, open GPU hardware docs | QMD bitfield specs (`QmdV02_04` on GA100 `sm_80` `0xC6C0`, `QmdV03_00` on `sm_86`/`sm_89`, `QmdV05_00` on `sm_120a`). RM constants and SASS encodings for 10 NVIDIA backends (`sm_50` to `sm_120a`). | Ershov (1958), Glushkov (1962), Jia et al. (2018) |
| **Linux Kernel `amdkfd` Contributors** | `drivers/gpu/drm/amd/amdkfd` & `include/uapi/linux/kfd_ioctl.h` | Kernel Fusion Driver ABI `1.23` ioctl structs, 48-bit GPUVM aperture rules, `USERPTR` queue buffer handling, and `amd_queue_v2_t` layout used in `dyalith-hal-amdkfd`. | Kilburn et al. (1962), Daley & Dennis (1968) |
| **HSA Foundation & AMD Open ISA Reference Guides** | *HSA AQL Specification* (2015); AMD ISA Guides (`gfx906` to `gfx1200`) | AQL packet and signal doorbell layout, AMDHSA metadata, `160 KiB` LDS rules, and CDNA 4 `v_mfma_f32_16x16x32_f16`. Covers `7` AMD architectures (`176` kernels; MI350X `gfx950` live `7/7`, zero ROCm). | Ershov (1958), Glushkov (1962) |
| **LLVM Project AMDGPU Backend Contributors** | `GCNHazardRecognizer.cpp`, `GCNSubtarget.h`, AMDHSA Code Object V3/V5 specs | `hasTransForwardingHazard` and `hasVDecCoExecHazard` wait-state rules for `gfx942` and `gfx950`, plus offline instruction-encoding and scratch-spill cross-checks in `dyalith-isa-cdna`, `dyalith-isa-vega-rdna2`, and `dyalith-isa-rdna`. | Chaitin et al. (1981), Briggs et al. (1994), Ershov (1958) |

---

## 3. What Dyalith Built From Scratch

- Pure-Rust (`std`-only) `28`-crate workspace (`Cargo.lock` has `0` `source =` entries). **`541` unit tests pass** with `RUSTFLAGS="-D warnings"`.
- Zero-CUDA `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` HAL (`ioctl`, `BAR0` MMIO doorbells, dual Copy Engine DMA).
- Zero-ROCm `/dev/kfd`, HSA AQL, and AMDHSA ELF64 HAL (`dyalith-hal-amdkfd`), tested live `7/7` on Instinct MI350X (`gfx950`).
- Pure-Rust SASS assemblers and static auditors for **10 NVIDIA architectures** (`665` kernels; `6` tested live on physical GPUs).
- Pure-Rust AMDGPU ISA assemblers and static auditors for **7 AMD architectures** (`176` kernels; MI350X `gfx950` tested live `7/7`).
- Auto-detecting CLI (`--probe`, `--verify`, `--serve`) with modular Cargo builds (`914 KiB` lean AMD, `8.2 MiB` Volta, `14.0 MiB` universal).
- Zero-Host PCIe `BAR1` P2P AllReduce (`TP=2..4` Volta) and bit-exact (`0 ULP`) `P=4` 2-bit `MXFP4` plus `BinnedAcc16` GPU and AVX-512 parity contracts.
- Integrated `dyalith-shield` prompt-injection defense and `dyatop` terminal telemetry monitor.
