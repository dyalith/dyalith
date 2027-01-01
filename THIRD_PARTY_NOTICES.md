# Third-Party Notices & Format/ABI Attributions

Dyalith is implemented in pure Rust (`std`-only) with **zero external crates**
(`Cargo.lock` contains only workspace path packages), **zero Python**, and **zero CUDA
user-space libraries**.

To interoperate cleanly with open model formats, Linux kernel driver ABIs, and published
numerical algorithms, specific data tables, ABI definitions, and wire formats in this
repository conform to the following upstream specifications and open-source projects:

---

## 1. GGML / `llama.cpp` (`IQ2_XXS` Format Interoperability)

- **Scope:** `crates/dyalith-core/src/iq2_lut.rs` (`IQ2XXS_GRID` 256-entry E8-lattice
  magnitude grid and `iq2xs_signs` even-parity helper), plus clean-room GGUF v2/v3 parser
  and dequantizer interoperability in `crates/dyalith-formats/src/gguf.rs`.
- **Upstream Project:** [ggml-org/ggml](https://github.com/ggml-org/ggml) /
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Upstream License:** MIT License (`Copyright (c) 2023-2026 The ggml authors`).

## 2. Linux NVIDIA RM/UVM Kernel Driver ABI & Volta QMD Layout

- **Scope:** `crates/dyalith-hal-nvrm/src/nv_abi.rs` (Linux `/dev/nvidiactl`,
  `/dev/nvidia*`, `/dev/nvidia-uvm` `ioctl` escape numbers, class IDs, and `#[repr(C)]`
  ABI structs) and `crates/dyalith-hal-nvrm/src/qmd_volta.rs` (`NVC3C0_QMDV02_02`
  hardware bitfield coordinates).
- **Upstream References:**
  - [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)
    — dual-licensed MIT / GPL-2.0 (referenced for kernel ABI compatibility under MIT terms).
  - [Mesa 3D Graphics Library (`nouveau` / `nak`)](https://gitlab.freedesktop.org/mesa/mesa)
    — MIT License (referenced for Volta QMD bitfield verification).

## 3. DeepSeek-V4.1-Flash Model & Protocol Compatibility

- **Scope:** `crates/dyalith-tokenizer/`, `crates/dyalith-spec/`, and `crates/dyalith-server/`
  implement clean-room SafeTensors loading, Byte-Level BPE tokenization, Engram n-gram
  hashing, `MXFP4` / `FP4` KV layouts, and DSML tool-call streaming compatible with
  DeepSeek-V4.1-Flash model checkpoints.
- **Model Weights:** Model weights are NOT included in this repository and remain subject
  to their respective upstream model licenses (e.g., DeepSeek MIT / Model License).

## 4. Published Standards & Academic Algorithms (Clean-Room Implementations)

All cryptographic, serialization, quantization, and inference algorithms in this repository
are implemented from scratch in pure Rust from public specifications and research papers:

- **FIPS 180-4 SHA-256** (`crates/dyalith-brain/src/brain_store.rs`)
- **RFC 8259 JSON** (`crates/dyalith-core/src/json.rs`)
- **FNV-1a 64-bit hash** (`crates/dyalith-shield/src/plan.rs`)
- **Kulisch / Ozaki / ReproBLAS / ExBLAS exact summation** (`crates/dyalith-exact-moe/`)
- **TurboQuant (`arXiv:2504.19874`)** 3-bit Lloyd-Max + 1-bit WHT-QJL KV compression
  (`crates/dyalith-kv/src/kv_store.rs`)
- **TreeSpark (`arXiv:2609.22098`) / SuffixDecoding (`arXiv:2411.04975`)** speculative
  decoding (`crates/dyalith-sampling/`, `crates/dyalith-engine/`)
- **Volta `sm_70` ISA references:** Jia et al. (`arXiv:1804.06826`), `tinygrad`,
  `MaxAs`, `TuringAs`, `CuAssembler`, and `alesha-pro/llm.asm`.

## 5. License Template Attribution

- **Scope:** Root [`LICENSE`](LICENSE) (`MIT-NoClaude-OpenAI-1.0`,
  `SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0`).
- **Upstream Templates:**
  - [nentor/noco-licenses](https://github.com/nentor/noco-licenses) (`MIT-NoClaude-OpenAI-1.0`).
  - [the-shop/mitnc](https://github.com/the-shop/mitnc) (`MITNC-1.0`, `Copyright (c) 2026 The Shop`).
