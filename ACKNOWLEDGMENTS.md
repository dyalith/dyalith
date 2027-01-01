# Acknowledgments & Engineering Attributions

Dyalith builds its pure-Rust (`std`-only), zero-CUDA `/dev/nvidia*` runtime, static SASS auditors, multi-generation SASS assemblers, and Zero-Host `BAR1` P2P AllReduce from scratch.

This file separates **code contributors and collaborators** from **open-source engineering implementations and modern adaptations** that informed specific Dyalith modules. For the **original mathematical and scientific pioneers** behind each algorithm (verified to primary sources), see [`FOUNDATIONS.md`](FOUNDATIONS.md). For license compatibility notices, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## 1. Code Contributors & Collaborators

| Contributor | Area / Contribution |
| --- | --- |
| **Ivan Vetrohonov (`vaderhatt`)** | Founder and lead architect — Volta `sm_70` / Maxwell / Pascal / Turing / Ampere / Ada SASS backends, zero-CUDA `/dev/nvidia*` HAL, `ds4_engine`, `qwen35` engines, `dyalith-shield`, `dyatop`, release engineering. |
| **Sergey Vetrogonov** | Blackwell `sm_120a` bring-up & Qwen3.5 RTX 5080 (PR #2/#3: `QmdV05_00` / `OMMA.SF` / `IMMA.16832` / `Qwen3.5-9B`) and PR #4 (V100S fusion port, `HMMA.16816.BF16` Tensor Core prefill, and fused `M=16/32` HMMA lossless speculative decoding at `140` raw / `988–1,138 tok/s`). |

---

## 2. Open-Source Engineering Implementations & Inspirations

> **Attribution Principle:** Every project and engineer below is credited strictly as an **engineering implementation, adaptation, or inspiration** — never as the original mathematical inventor when an earlier scientific work exists. Original primary citations live in [`FOUNDATIONS.md`](FOUNDATIONS.md).

| Engineer / Team / Project | Repository / Reference | Inspired Dyalith Modules & Engineering Ideas | Primary Scientific Origin (see `FOUNDATIONS.md`) |
| --- | --- | --- | --- |
| **Alexey Fateev (`@superalesha`)** | *Strata / `qwen4-opt` / Tundra / `alesha-pro/llm.asm`* | Fused MoE `route_and_plan`, `Q8_INPLACE` quantized activation path, host-RAM PLE / n-gram offload (`ngram_rows` hash compatibility), 3-tier `VRAM -> RAM -> NVMe` prefix/KV cache (`NvmePrefixTier`), pruned MTP draft vocabulary (`PrunedDraftVocab`), and `sm_70` ISA reference notes. | Kilburn et al. (1962), Daley & Dennis (1968), Morrison (1968), Kartsev (1967–1984) |
| **Yash (`@Yash456k`)** | *Basalt-Ada* | Branchless `IDP4A` EXL3 trellis FP16/INT8 decode, mixed-bitrate `Bundle` CTA routing, 4 KiB SMEM union layout, zero-VRAM disk `mmap` token embeddings (`MmapEmbdTable`), and scalar residual tree speculative rejection (`MarginProtection`). | Marcellin & Fischer (1990), Sylvester (1867) / Hadamard (1893) / Walsh (1923), Daley & Dennis (1968), Stern et al. (2018) |
| **`turboderp` (`ExLlamaV3`) & Albert Tseng et al. (`QTIP`, Cornell, 2024)** | *ExLlamaV3 / QTIP* (`arXiv:2406.11235`) | EXL3 trellis quantization container (`exl3_trellis.rs`, rates `3..=8`) and Hadamard incoherence processing (`suh`/`svh`, FWHT-128). | Marcellin & Fischer (1990), Sylvester (1867) / Hadamard (1893) / Walsh (1923) |
| **Anush Elangovan (`@AnushElangovan`, `powderluv/plasm`) & `DFlash-2` authors** | *`powderluv/plasm` / `DFlash-2`* | `B=8` single-read block speculative verify GEMMs (`dflash_verify_sm70.rs`), batched `BAR1` AllReduce scheduling, and bare-metal GPU kernel design inspiration. | Stern et al. (2018), Leviathan et al. (2022), Chen et al. (2023) |
| **Morris Yau (`@MorrisYau`)** | *Zero-Entropy Speculative Decoding* (`arXiv:2612.25280`) | Fixed-RNG deterministic target/verifier coupling (`zero_entropy_spec.rs`). | Doeblin (1938), Kantorovich (1942), Gumbel (1954), Vasershtein (1969), Dobrushin (1970) |
| **Daniel Polistchuck (`@danielpolist`)** | *warpgrid 1.0* | `SealKV int4_bms` block-min-scale asymmetric INT4 KV cache (`sealkv.rs`, `sealkv_sm70.rs`) and persistent SSD prefix caching. | Liu et al. (2024, *KIVI*), Kilburn et al. (1962) |
| **Yuvraj Singh Bhadoria (`@YuvrajInfer`)** | *ReFrame* | Elastic Expert–KV Typed Frame Rebinding (`elastic_frame_pool.rs`) for MoE serving under VRAM pressure. | Kantorovich (1939/1948), Kilburn et al. (1962) |
| **James Jackson (`@unifiedenergy11`)** | *PhaseGlimmer* | Zero-decompression MLA latent KV compression concepts informing `dyalith-kv`. | DeepSeek-AI (2024–2026), Zandieh et al. (2025, *TurboQuant*) |
| **SGLang Team (L. Zheng et al.)** | *SGLang / Unified Radix Cache (URC)* | Hybrid linear-state + full-attention prefix sharing design across cached conversation prefixes. | Morrison (1968, *PATRICIA*) |
| **Georgi Gerganov, `llama.cpp`, `ik_llama.cpp`, & `ggml` contributors** | `ggml-org/ggml`, `ggml-org/llama.cpp`, `ikawrakow/ik_llama.cpp` | GGUF v2/v3 container format, `IQ2_XXS` E8 magnitude table, and `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`IQ2_*` quantization format interoperability (`dyalith-formats`, `dyalith-core`). | Voronoy (1908), Kabatyanskii & Levenshtein (1978) |
| **George Hotz & `tinygrad` contributors** | `tinygrad` (`NV=1`) | Demonstrated direct Linux NVRM / UVM `ioctl` GPU submission without `libcuda.so`, informing `dyalith-hal-nvrm`. | — |
| **NVIDIA `open-gpu-doc` / `open-gpu-kernel-modules`, Mesa Nouveau (`gm107` / `nve4` / `nak`), `envytools`, Scott Gray (`MaxAs`), `TuringAs`, & `CuAssembler` authors** | Open GPU hardware & ISA documentation | Register/QMD bitfield specs, RM class constants, and SASS encoding documentation enabling clean-room pure-Rust encoders and static auditors across Maxwell (`sm_50`/`sm_52`), Pascal (`sm_60`/`sm_61`), Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120a`). | Ershov (1958), Glushkov (1962), Jia et al. (2018) |

---

## 3. What Dyalith Built From Scratch

- Pure-Rust (`std`-only) `24`-crate acyclic workspace with **zero external crates** (`Cargo.lock` has `0` `source =` entries).
- Zero-CUDA `/dev/nvidiactl`, `/dev/nvidia*`, `/dev/nvidia-uvm` HAL (`ioctl` + `BAR0` MMIO doorbell submission + dual Copy Engine async DMA).
- Native pure-Rust SASS assemblers, ELF64 cubin emitters, and offline static auditors for **10 NVIDIA architectures** (`sm_50`, `sm_52`, `sm_60`, `sm_61`, `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120a`).
- Zero-Host PCIe `BAR1` P2P AllReduce (`TP=2..4` Volta) and bit-exact (`0 ULP`) `P=4` 2-bit `MXFP4` + `BinnedAcc16` GPU/AVX-512 parity contracts.
- Integrated `dyalith-shield` prompt-injection defense and `dyatop` terminal telemetry monitor.
