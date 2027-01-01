# Dyalith

**Bare-Metal, Bit-Exact AI Inference Engine.**

Dyalith is a pure-Rust (`std`-only) modular GPU inference engine.
It includes a native Volta `sm_70` SASS assembler, a static kernel verifier, an OpenAI/SSE server with integrated prompt-injection defense (`dyalith-shield`), and a live terminal telemetry monitor (`dyatop`).
The workspace has **zero external crates**, **zero Python**, and **zero CUDA user-space libraries**.
Its `19`-crate acyclic Cargo workspace compiles into static LTO binaries (`dyalith` ~`13 MiB`, `dyatop` ~`671 KiB`).

`libcuda.so`, `libcublas.so`, `libcudart.so`, `libnccl.so`, `libnvrtc.so`, and `ptxas` are absent at compile time and runtime.
`ldd target/release/dyalith` links only `libc.so.6`, `libm.so.6`, and `libgcc_s.so.1`.

- **Bit-Exact Associative `MXFP4` MoE (`0 ULP`):** Dyadic `P=4` 2-bit math and exact associative integer superaccumulators give **`0 / 5,120` diffs (`0 ULP`)**. Results stay exact across GPUs, `AVX-512 VNNI` CPU workers, and batch sizes `M = 1..32`.
- **Bare-Metal Silicon Execution:** Dyalith talks directly to `/dev/nvidiactl`, `/dev/nvidia*`, and `/dev/nvidia-uvm` through Linux `ioctl`, MMIO `BAR0` doorbells, and hand-emitted 128-bit SASS. The `sm_70` backend operates in production; multi-arch exact-integer IR contracts cover `sm_75`, `sm_80/89`, `sm_90a`, `sm_100a`, and `sm_120a`.
- **Statically Checked Machine Code (`--audit-sass`):** The built-in static checker audits **`229 / 229` emitted `sm_70` SASS kernels** (`99,304` instructions, `1,551.6 KiB`). It verifies `10,196` `HMMA.884` and `15,682` `.reuse` instructions with **`0` violations** and zero `nvdisasm`.
- **Modular Zero-Dependency Workspace (`19` crates, `143` `.rs` files, `0` cycles, `0` external crates):** All **`229 / 229` unit tests** pass in both debug and release builds with `RUSTFLAGS="-D warnings"`, alongside `4 / 4` `dyalith-shield` adaptive red-team gates (`--pr52-verify`).
- **Measured on Live Silicon (`1M`–`10M` Context):** Dyalith runs unmodified **`476 GiB` Native 4-bit `MXFP4` `DeepSeek-V4.1-Flash-1214`** (`40` layers, `384+1` experts, `3`-layer `DSpark`, `189.17 GiB` `Engram`, `1M` `FP4` KV) and **`IQ2_XXS` `Maya-S`** up to **`10.5M` (`10,485,760`) `TurboQuant` context** on `4× 32 GiB` Volta PCIe Gen3 GPUs with **`0` XIDs** and **`0 / 0 / 0 / 0` ECC errors**.

---

## Verified Production Benchmarks (`4× Volta 32 GiB` PCIe Gen3 + Dual Xeon Gold 6240R)

GPUs: `4× Volta 32 GiB` (`128 GiB` HBM2, PCIe Gen3 ×16, no NVLink).
CPUs: Dual Intel Xeon Gold 6240R (`48C/96T`, AVX-512 VNNI).
Host memory and storage: `640 GiB` DDR4-2400 ECC, `2× NVMe` RAID0, Linux R580 `nvidia.ko`.

### End-to-End Inference (`DeepSeek-V4.1-Flash-1214`, `0 ULP` Exact `GPU == CPU` Math)

| Format / Mode | Workload | Decode | Prefill / TTFT | Notes |
| --- | --- | ---: | ---: | --- |
| **`MXFP4`** (Live) | Coding (`90K/277K` ctx) | **`111.9 / 107.1 tok/s`** | `182–795 ms` | `5,247` tok @ `111.9`, `320K+` ctx |
| **`MXFP4`** (Live) | Long (`266K–320K` ctx) | **`35–75 tok/s`** | **`1,414 tok/s`** (`13.9K`) | `14,431` tok @ `40.2`, `93.1%` hit |
| **`MXFP4`** (Tree) | `<think>` (`T=1.0`) | **`50.34 tok/s`** (`1.20×`) | — | Lossless (`TVD=0/1`, `acc +56.5%`) |
| **`MXFP4`** (Tree) | Greedy (`T=0.0`) | **`58.5–68.8 tok/s`** (`1.52×`) | — | Same SHA-16, `16/16` `0 ULP` |
| **`MXFP4`** (`B=2..4`) | Continuous (`B=2/4`) | **`47.5 / 55.9` agg** | `87 ms` `B=1` | `3.30×` MoE scaling (`B=4`) |
| **`MXFP4`** (Warm) | Inline CED (`8/16/32K`) | — | **`1,520 / 2,020 / 2,713 tok/s`** | `5.38 / 8.03 / 12.11 s`, `0 ULP` |
| **`MXFP4`** (Cold) | Cold (`248K / 488K`) | `45–82.6 tok/s` | **`2,537 / 2,987 tok/s`** | **`3.4–5.1×`** vs CUDA |
| **`IQ2_XXS`** (`10.5M` TQ) | Live (`256K` / `829K`–`839K`) | **`93.0 / 102.2 tok/s`** | **`3,199–3,326 tok/s`** (`256K`) | `1.11M` live across 2 slots, `99.2%` hit |
| **`IQ2_XXS`** (GGUF) | Code / Warm / `80K` | **`284.1 / 115.4 tok/s`** | **`3,834 tok/s`** (`20.9 s`) | `95%–99%` VRAM hit, `0` CUDA |
| **Zero-Host AR** | `M = 1/4/6/12` (`40L`) | — | **`13.7–38.5 µs`** | **`37×`** less host wait |
| **63-Task Suite** | Sealed `bwrap` (`T=1.0`) | **`62 / 63 (98.4%)`** | `242 / 243` checks | Equals CUDA baseline, `0` bad JSON |
| **KV & Cache** | `1M` Live / `10.5M` TQ | `1.24M` hot (`4` slots) | **`582.7 µs`** (`10M`) | `50.8 ms` `.brain`, `~3 s` `VTKV0001` |

### Resource Footprint (`4× Volta 32 GiB`)

- **VRAM (`32,007 / 32,768 MiB` per GPU):** Each GPU holds **`6,332` exact `MXFP4` expert slots** (`26.75 GiB/GPU`, **`107.0 GiB` total = `41.2%`**). Warm GPU hit rate reaches `80%–99%` with `0.00%` sync DMA misses (`COPY2` async promo).
- **Host RAM (`640 GiB` DDR4-2400):** `259.7 GiB` NUMA-pinned (`mbind`) 2 MiB hugepages hold `MXFP4-TP4-2bit` weights. **`189.17 GiB` `Engram`** stays `100.0%` resident with `0` decode disk faults, plus `8 GiB` `KvShadowCache` and `2 GiB` `SystemPrefixCache`.
- **Warm Boot:** Full 4-GPU boot completes in **`169–180 s`**. The `VTQ2DSP1` SHA-256 `Q2` DSpark cache loads in `~3.2 s`, and `VTKV0001` `/dev/shm` hot-KV recovery completes in `~3.0 s`.

---

## Modular Cargo Workspace Architecture (`19` Crates, `8` DAG Layers, `0` Cycles)

Dyalith separates **compile-time modularity** (zero-cost static-generic crate boundaries) from **runtime deployment** (static LTO binaries with zero IPC overhead).
See [ARCHITECTURE_BLUEPRINT.md](ARCHITECTURE_BLUEPRINT.md) and [MODULAR_MIGRATION_REPORT.md](MODULAR_MIGRATION_REPORT.md) for the coupling audit and module decomposition details.

| Layer | Crate(s) | Role |
| :---: | --- | --- |
| **L0** | `dyalith-core` | Scalar codecs, RFC8259 JSON, IQ2 LUT, multi-arch IR, `IsaBackend`, `ExactnessObligation` |
| **L1** | `dyalith-hal-nvrm`, `dyalith-isa-sm70`, `dyalith-formats`, `dyalith-spec` | `/dev/nvidia*` `ioctl`, QMD, `GpuHal`, `sm_70` SASS, `--audit-sass`, SafeTensors/GGUF, `ModelArchitecture` |
| **L2** | `dyalith-exact-moe`, `dyalith-config`, `dyalith-shield` | `P=4+2bit` MXFP4 math, `BinnedAcc16`, config & budget planner, prompt-injection & KV provenance defense |
| **L3** | `dyalith-cpu`, `dyalith-kv`, `dyalith-sampling`, `dyalith-tokenizer` | NUMA `AVX-512 VNNI` pool, `1M` FP4 / `10M` TurboQuant KV, TreeSpark samplers, BPE + Engram hash |
| **L4** | `dyalith-brain`, `dyalith-runtime` | `#![forbid(unsafe_code)]` SHA-256 `.brain` / `VTKV0001`, `TP=1..4`, Zero-Host AR, `ExpertCachePolicy` |
| **L5** | `dyalith-engine` | 40-layer `DeepSeek-V4.1-Flash` engine (`20` submodules: `prefill`, `block_fwd`, `cont_batch`, `spec_tree`) |
| **L6** | `dyalith-server`, `dyalith-verify`, `dyatop` | Pure-Rust HTTP/1.1 + SSE OpenAI server, WebUI, silicon test suites, live `btop`-style console monitor |
| **L7** | `dyalith-cli` (root `.`) | Thin CLI entrypoint for `dyalith` binary and `libvolta_tc_nocuda.a` C-ABI |

---

## Multi-Architecture Zero-CUDA Roadmap

`dyalith-core::ir_contract` defines hardware capabilities and `0 ULP` exactness contracts for NVIDIA GPU generations.
Existing `sm_70` behavior stays unchanged.

| Step | Target | Tensor MMA & Async Path | Control Plane | Exactness Contract (`0 ULP`) |
| :---: | --- | --- | --- | --- |
| **Live** | **`sm_70`** (Volta) | `HMMA.884` + `IDP4A` (`229` kernels) | Proprietary RM `ioctl` (R580) | Dyadic `P=4` 2-bit + `BinnedAcc16` |
| **1** | **`sm_75`** (Turing) | `IMMA s8×s8→s32` (no weight planes) | Open GPU Kernel Modules + GSP | Exact `i32` sum (`K·128² < 2³¹`) |
| **2** | **`sm_80/86/89`** | `m16n8k32 s8`, `cp.async`, FP8 (`sm_89`) | Open GPU Kernel Modules + GSP | Exact `s8→s32` + checked stall tables |
| **3** | **`sm_90a`** (Hopper) | `wgmma s8`, TMA | Open GPU Kernel Modules + GSP | Exact `wgmma s8` + TMA schedule IR |
| **4** | **`sm_120a`** | Warp `mma.sync` `mxf4`, TMA (no `tcgen05`) | Open Modules + GSP | `>= 10⁸` gate + radix-13 Ozaki |
| **5** | **`sm_100a`** | `tcgen05.mma` (`i8`, `mxf4`), TMEM, TMA | Open Modules + GSP | Exact `i8` / checked `mxf4` |

---

## Build, Verify, and Run

Run these commands from the repository root:

```bash
# Execute all 229 workspace unit tests (debug or release, warnings denied)
RUSTFLAGS="-D warnings" cargo test --release --workspace

# Compile static LTO binaries (`dyalith` and `dyatop`)
RUSTFLAGS="-D warnings" cargo build --release --workspace
ldd target/release/dyalith

# Inspect CLI options and version
./target/release/dyalith --help
./target/release/dyatop --help

# Execute static sm_70 SASS verifier (229 kernels, 0 CUDA, 0 nvdisasm)
./target/release/dyalith --audit-sass

# Execute Dyalith Shield security & parity gates (4/4 gates, CPU-only)
./target/release/dyalith --pr52-verify

# Start OpenAI/SSE server and embedded WebUI
./target/release/dyalith --serve --config ~/.config/dyalith/config.json

# Launch live btop-style console monitor
./target/release/dyatop --url http://127.0.0.1:8090 --theme classic

# Print systemd user unit or preview VRAM and RAM budget
./target/release/dyalith --print-systemd-unit
./target/release/dyalith --budget --config ~/.config/dyalith/config.json

# Execute live Volta silicon test suites (PR #34 .. PR #46)
./target/release/dyalith --pr39-verify --gpu 0
./target/release/dyalith --pr38-verify --gpu 0
./target/release/dyalith --pr37-verify --gpu 0
./target/release/dyalith --pr36-verify
./target/release/dyalith --pr34-verify --gpu 0
```

Deployment helpers live in `contrib/` (systemd user unit, example preset, and reference `4× Volta` Linux PCIe/NUMA tuning).
C++20 callers can include `include/volta_tc_nocuda.h` and link `target/release/libvolta_tc_nocuda.a` (`-lpthread -ldl -lm`).

---

## Kernel Microbenchmarks (Single `V100S-PCIE-32GB`, FP16 / 2-Bit → FP32)

All `19` initial `sm_70` GEMM, GEMV, and packer kernels achieve **`max_abs = 0.00e0`** against the CPU FP32 baseline:

- **Prefill (`M >= 128`):** `2304³` Fused 2-bit Ternary achieves **`77.94 TF (+19.1% vs cuBLAS FP16)`**. Symmetric `X@X^T` achieves **`97.01 eff TF (1.48×)`**. `4096³` Fused 2-bit achieves **`93.00 TF (94.1% of cuBLAS FP16)`** at `8×` smaller weights.
- **Decode (`M = 1..32`):** `1×6912×2304` executes in `6.75 µs` (`594.5 GB/s`, **`4.16×`** vs FP16 HBM2 floor). `32×6912×2304` executes in `32.4 µs` (`31.49 TFLOP/s` vs `~40 µs` cuBLAS).
- **Exact `MXFP4` MoE (`W13 g1`):** `V100S` achieves **`876 GB/s`** (`~97%` of physical HBM2 peak).

---

## Foundations and Prior Art

Dyalith builds on published numerical analysis, LLM architecture research, and bare-metal GPU tooling:

- **Exact Arithmetic:** Kulisch superaccumulators, ReproBLAS (Demmel and Nguyen), and ExBLAS (Collange et al.).
- **Matrix and Tensor Core Math:** Ozaki-I/II schemes (Ozaki et al., Ootomo et al., FP4 radix-13 `arXiv:2608.06812`). Tensor Core rounding studies by Fasi and Higham, and Khattak and Mikaitis (`arXiv:2512.07004`).
- **Model Architecture:** DeepSeek-V4.1-Flash CED/CSA2/DSpark/Engram (`arXiv:2609.19969`), YOCO (`arXiv:2405.05254`), and TurboQuant KV compression (`arXiv:2504.19874`).
- **Speculative Decoding:** TreeSpark (`arXiv:2609.22098`), PCTree (`arXiv:2608.02123`), AdaSpark (`arXiv:2610.05774`), SuffixDecoding (`arXiv:2411.04975`).
- **Bare-Metal GPU Pioneers:** `tinygrad` (`NV=1` `/dev/nvidia*`), `MaxAs`, `TuringAs`, `CuAssembler`, `alesha-pro/llm.asm`, Jia et al. (`arXiv:1804.06826`).

---

## Security & License

- **Security:** See [`SECURITY.md`](SECURITY.md) for vulnerability disclosure and operator hardening guidance.
- **License:** Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for full terms and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for upstream format and ABI attributions.

---

*Created by Copersil.*
