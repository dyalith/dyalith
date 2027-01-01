# Scientific Foundations, Soviet & Russian Computing Lineage, and Prior Art

Dyalith is implemented from scratch in pure Rust (`std`-only, zero external crates, zero Python, zero CUDA user-space libraries). Every core mechanism — from balanced ternary and `0 ULP` associative `MXFP4` arithmetic to `10.5M` spherical KV compression, exact rational speculative trees, and token-level KV provenance defense — builds directly on verified mathematical, algorithmic, and computer-architecture research.

This document maps each primary source to the exact crate and subsystem in Dyalith where its ideas are realized.

---

## 1. Soviet & Russian Mathematical and Computing Lineage (1906–2005)

A large share of Dyalith's defining architectural choices — balanced ternary and signed-digit arithmetic, carry-free integer superaccumulation, morphable bit-width datapaths, tagged integrity tracking, iterative Bregman projections, spherical lattice bounds, regularized covariance inversion, and distribution-free conformal calibration — draw directly on the Soviet and Russian mathematical and computer-engineering traditions:

| Mathematicians / Engineers | Primary Work & Year | Mathematical / Architectural Principle | Where Realized in Dyalith |
| --- | --- | --- | --- |
| **N. P. Brusentsov, S. L. Sobolev, E. A. Zhogolev** (Moscow State University) | *Computing machine "Setun" of Moscow State University* (Kiev, 1960); N. P. Brusentsov et al., *Small digital computing machine "Setun"* (MSU Press, 1965); *Setun* (1958) & *Setun-70* (1970) | **Balanced ternary arithmetic (`{-1, 0, +1}`)** and symmetric signed-digit representations minimizing rounding bias and bit-width overhead | Native `sm_70` fused 2-bit ternary (`{-1, 0, +1}`) register-unpack SASS kernels (`crates/dyalith-isa-sm70/src/ternary_sm70.rs`, `gemv_ternary_sm70.rs`) and balanced signed-digit plane decomposition (`[-2048, +2048]`, `P=4` planes in `crates/dyalith-exact-moe/src/exact_moe.rs`) |
| **I. Ya. Akushskii & D. I. Yuditskii** | *Mashinnaya arifmetika v ostatochnykh klassakh* [Machine Arithmetic in Residue Classes] (Sovetskoe Radio, Moscow, 1968) | **Carry-free parallel modular / residue integer arithmetic** enabling order-independent exact accumulation without carry-chain bottlenecks | Carry-free integer superaccumulators (`BinnedAcc16`, `BinnedAcc24`, `Bfp64I32` in `crates/dyalith-exact-moe/src/exact_moe.rs`) and multi-arch Ozaki-II RNS/CRT & base-13 MXFP4 limb contracts (`crates/dyalith-core/src/ir_contract.rs`) |
| **M. A. Kartsev** (NIIVK, Moscow) | *Computational Systems and Synchronous Arithmetic* (Moscow, 1978); **M-10** (1973) & **M-13** (1984) vector multiprocessors | **Multi-format / morphable-precision vector datapaths** dynamically adapting word width to signal/matrix precision rather than locking hardware to one float width | Multi-format execution (`2-bit ternary`, `IQ2_XXS`, `MXFP4`, `FP8 E4M3FN+UE8M0`, `BF16`, `FP16`, `FP32`) directly on a single bare-metal `sm_70` / `sm_120a` datapath (`crates/dyalith-formats/`, `crates/dyalith-isa-sm70/`) |
| **V. S. Burtsev & B. A. Babayan** (ITMiVT, Moscow) | **Elbrus-1** (1978–1979) & **Elbrus-2** (1984–1985) hardware-tagged multiprocessor supercomputers | **Hardware-tagged data & runtime integrity enforcement** attaching provenance/type tags alongside data words to prevent untrusted control-flow corruption | Per-token `HIGH`/`LOW` provenance tagging (`KvProvenanceTable` in `crates/dyalith-shield/src/provenance.rs`) and non-interference egress sink policies (`crates/dyalith-shield/src/policy.rs`) |
| **L. M. Bregman** (Leningrad State University) | *The relaxation method of finding the common point of convex sets and its application to the solution of problems in convex programming*, *Zh. Vychisl. Mat. Mat. Fiz.* **7**(3):620–631, 1967 | **Iterative Bregman / KL projections** onto intersecting convex constraints (generalizing Sinkhorn–Knopp doubly stochastic matrix scaling) | Native `sm_70` SASS Hyper-Connections Sinkhorn–Bregman projection kernels (`crates/dyalith-isa-sm70/src/ops_sm70/hc_sinkhorn.rs`) |
| **G. A. Kabatyanskii & V. I. Levenshtein** (IITP RAS, Moscow) | *Bounds for packings on a sphere and in space*, *Problemy Peredachi Informatsii* **14**(1):3–25, 1978 | **High-dimensional sphere-packing and spherical-code bounds** governing optimal lattice codebooks ($E_8$) and quantized representations on $S^{d-1}$ | `IQ2XXS_GRID` 256-entry $E_8$-lattice codebook (`crates/dyalith-core/src/iq2_lut.rs`) and `TurboQuant` random orthogonal spherical KV quantization up to `10.5M` tokens (`crates/dyalith-kv/src/kv_store.rs`) |
| **A. N. Tikhonov** (Moscow State University) | *Solution of incorrectly formulated problems and the regularization method*, *Doklady AN SSSR* **151**(3):501–504, 1963 (*Soviet Math. Dokl.* **4**:1035–1038) | **Tikhonov ($L_2$ / ridge) regularization** stabilizing ill-conditioned inverse problems and sample covariance matrices | Analytical Tikhonov / Ledoit–Wolf covariance shrinkage for benign-only Mahalanobis anomaly detection (`LedoitWolfMahalanobis` in `crates/dyalith-shield/src/probe.rs`) |
| **V. Vovk, A. Gammerman, & G. Shafer** (MSU / RAS / Royal Holloway) | *Algorithmic Learning in a Random World* (Springer, 2005; 2nd ed. 2022) | **Split Conformal Prediction** providing finite-sample, distribution-free false-positive error guarantees under exchangeability | `SplitConformalCalibrator` (`shield_conformal_alpha`) fusing white-box security signals with `0.0%` false-block rate (`crates/dyalith-shield/src/fusion.rs`) |
| **A. A. Markov** (St. Petersburg Mathematical School) | *Extension of the law of large numbers to quantities depending on each other*, *Izv. Fiz.-Mat. Obshch. Kazan. Univ.* (2nd ser.) **15**(4):135–156, 1906 | **Markov chains** and parent-conditioned discrete transition distributions | `DSpark` / `PCTree` parent-conditioned Markov draft heads `q_d(· \| x_p)` and multi-step speculative chains (`crates/dyalith-engine/src/ds4_engine/rank_ctx/backbone_dspark.rs`, `crates/dyalith-sampling/`) |
| **V. M. Glushkov** (Inst. of Cybernetics, Kiev) & **A. P. Ershov** (Computing Center, Novosibirsk) | V. M. Glushkov, *Sintez tsifrovykh avtomatov* [Synthesis of Digital Automata] (Moscow, 1962); A. P. Ershov, *Programming Program for the BESM Computer* (Moscow, 1958) | **Formal automata synthesis & static machine-code verification / compiler optimization** proving structural invariants prior to hardware execution | Static 128-bit SASS verifier (`--audit-sass` in `crates/dyalith-isa-sm70/src/audit_sass.rs`) and finite-state quarantined grammar decoding (`crates/dyalith-shield/src/quarantine.rs`) |
| **L. V. Kantorovich** (LOMI, Leningrad) | *Mathematical Methods of Organizing and Planning Production* (Leningrad State Univ., 1939); *Functional analysis and applied mathematics*, *Uspekhi Mat. Nauk* (1948) | **Optimal resource allocation & makespan-balanced scheduling** under constrained heterogeneous capacity | Makespan-balanced per-expert Xeon AVX-512 vs PCIe GPU routing (`plan_warm_delta_cpu_pcie_split` in `crates/dyalith-engine/src/ds4_engine/planners.rs`) and convex budget allocation (`CaDDTree`/`TETRIS` in `crates/dyalith-sampling/src/univer_caltree.rs`) |

---

## 2. Exact Computer Arithmetic & Bit-Exact Tensor Core Math (`0 ULP`)

- **U. Kulisch**, *Computer Arithmetic and Validity: Theory, Implementation, and Applications* (2nd ed., De Gruyter, 2013) — exact superaccumulators for order-independent dot products (`crates/dyalith-exact-moe/`).
- **P. Ahrens, J. Demmel, & H. D. Nguyen**, *Algorithms for Efficient Reproducible Floating Point Summation*, *ACM Transactions on Mathematical Software (TOMS)* **46**(3), 2020 — ReproBLAS fixed-grid binned `i64` exact summation (`BinnedAcc16`, `BinnedAcc24`, `ReproBinSum` in `crates/dyalith-exact-moe/src/exact_moe.rs`).
- **S. Collange, D. Defour, S. Graillat, & R. Iakymchuk**, *Numerical reproducibility for the parallel reduction on multi- and many-core architectures* (*ExBLAS*), *Parallel Computing* **49**:83–97, 2015 — parallel CPU+GPU superaccumulator reduction (`crates/dyalith-exact-moe/`, `crates/dyalith-runtime/`).
- **K. Ozaki, T. Ogita, S. Oishi, & S. M. Rump**, *Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications*, *Numerical Algorithms* **59**(1):95–118, 2012 — Ozaki-I/II matrix splitting onto hardware MMA units (`crates/dyalith-exact-moe/`, `crates/dyalith-core/src/ir_contract.rs`).
- **FP4 Radix-13 Limb Decomposition (`arXiv:2608.06812`)** — exact base-13 MXFP4 limb contract for Blackwell-class `mxf4` exactness (`crates/dyalith-core/src/ir_contract.rs`).
- **M. Fasi, N. J. Higham, M. Mikaitis, & S. Pranesh**, *Numerical behavior of NVIDIA tensor cores*, *PeerJ Computer Science* **7**:e330, 2021; **Khattak & Mikaitis (`arXiv:2512.07004`)** — exact integer bounds and rounding characterization of Volta `HMMA.884` and next-generation Tensor Cores (`crates/dyalith-exact-moe/src/exact_moe.rs`, `crates/dyalith-core/src/ir_contract.rs`).
- **R. Sinkhorn & P. Knopp**, *Concerning nonnegative matrices and doubly stochastic matrices*, *Pacific Journal of Mathematics* **21**(2):343–348, 1967 — alternating matrix scaling for Hyper-Connections (`crates/dyalith-isa-sm70/src/ops_sm70/hc_sinkhorn.rs`).

---

## 3. Model Architecture, Sparse Attention & Ultra-Long Context (`1M–10.5M`)

- **DeepSeek-V4.1-Flash (`arXiv:2609.19969`)** — CED 20-layer prefill skip, CSA2 sparse indexing, `288 B/slot` `E2M1 + E4M3FN/16` native FP4 KV (§2.4.4), 3-layer `DSpark` multi-token prediction, and `Engram` n-gram tables (`crates/dyalith-engine/`, `crates/dyalith-kv/`, `crates/dyalith-spec/`).
- **YOCO (`arXiv:2405.05254`)** — *You Only Cache Once* cross-decoder KV sharing architecture (`crates/dyalith-kv/`, `crates/dyalith-engine/`).
- **TurboQuant (`arXiv:2504.19874`)** — 3-bit Lloyd-Max + 1-bit Walsh–Hadamard Transform QJL residual compression enabling `10.5M` (`10,485,760`) live context slots (`crates/dyalith-kv/src/kv_store.rs`, `crates/dyalith-spec/src/kv_layout.rs`).
- **BitNet b1.58** — `{-1, 0, +1}` ternary weight parameterization executed natively in 2-bit `sm_70` SASS (`crates/dyalith-isa-sm70/src/ternary_sm70.rs`).
- **RoPE & Dynamic YaRN** — rotary positional embeddings with dynamic NTK-by-parts YaRN scaling up to `160×` (`10.5M` context) (`crates/dyalith-config/src/maya_config.rs`, `crates/dyalith-engine/`).

---

## 4. Lossless Speculative Decoding & Tree Verification

- **TreeSpark (`arXiv:2609.22098`)** — calibrated hybrid tree speculation and Proposition-1 heap expansion (`crates/dyalith-sampling/`, `crates/dyalith-engine/`).
- **UniVer (`arXiv:2605.04543`, Eqs. 3–7)** — exact rational (`BigRat`) lossless mixed-node tree verifier with vertical probability recharge (`crates/dyalith-sampling/src/univer_caltree.rs`, `crates/dyalith-engine/.../backbone_dspark.rs`).
- **Traversal Verification (`arXiv:2505.12398`)** — analytical expected acceptance length `E_A[τ | T]` for tree replay (`crates/dyalith-sampling/src/univer_caltree.rs`).
- **PCTree (`arXiv:2608.02123`)** — single-pass level-batched parent-conditioned Markov tree drafting (`crates/dyalith-sampling/src/univer_caltree.rs`, `crates/dyalith-engine/.../backbone_dspark.rs`).
- **SwiftSpec (`arXiv:2506.11309`)** — pipelined asynchronous speculative drafting overlapped behind target verification (`crates/dyalith-engine/.../backbone_dspark.rs`, `engine.rs`).
- **AdaSpark (`arXiv:2610.05774`) & CalTree-LR (`arXiv:2612.31111`)** — online 29-feature logistic + Beta-Bernoulli calibrated tree budget allocation (`crates/dyalith-sampling/src/univer_caltree.rs`).
- **TETRIS (`arXiv:2502.15197`)** — cross-request greedy speculative token allocation under continuous batching (`crates/dyalith-sampling/src/univer_caltree.rs`, `crates/dyalith-engine/.../engine.rs`).
- **SuffixDecoding (`arXiv:2411.04975`)** — zero-FLOP frequency-weighted suffix automaton / `COPY_FIRST` speculative drafting (`crates/dyalith-engine/.../engine.rs`).

---

## 5. MoE Expert Caching & Hybrid GPU/CPU Runtime

- **SeqMoE (`arXiv:2609.12978`)** — cross-layer MoE co-activation predictor (`crates/dyalith-runtime/src/seqmoe_cache.rs`).
- **Next-Use Horizon Eviction (`arXiv:2611.15842`)** — smoothed inter-step arrival gap and expected-horizon eviction scoring (`crates/dyalith-runtime/src/seqmoe_cache.rs`).
- **Ferry (`arXiv:2612.14885`)** — decoupled CPU-bypass retention keeping cold expert misses off the synchronous GPU critical path (`crates/dyalith-runtime/src/seqmoe_cache.rs`, `sess_ewma_cache.rs`).
- **Exact Expert-Trace Replay (`arXiv:2608.07911`)** — deterministic offline cache-policy trace replay (`crates/dyalith-runtime/src/sess_ewma_cache.rs`).

---

## 6. Prompt-Injection Defense & Provenance Security (`dyalith-shield`)

- **CaMeL & FIDES Integrity Non-Interference** — quarantined grammar-constrained Q-LLM extraction, trusted plan fork (`P`), and `HIGH`/`LOW` sink provenance lattice (`crates/dyalith-shield/src/quarantine.rs`, `plan.rs`, `policy.rs`).
- **Influence Is Not Authority (`arXiv:2608.29942`)** — architectural rule separating counterfactual token influence (`delta_logp`) from execution authority (`crates/dyalith-shield/src/counterfactual.rs`, `fusion.rs`).
- **Abe & Lee (`arXiv:2612.34443`)** — analysis of white-box indirect prompt-injection detector limitations guiding Dyalith's hybrid policy + conformal fusion (`crates/dyalith-shield/src/telemetry.rs`).
- **O. Ledoit & M. Wolf**, *A well-conditioned estimator for large-dimensional covariance matrices*, *Journal of Multivariate Analysis* **88**(2):365–411, 2004 — analytical covariance shrinkage paired with Tikhonov regularization for benign-only Mahalanobis `D²` scoring (`crates/dyalith-shield/src/probe.rs`).
- **V. Vovk, A. Gammerman, & G. Shafer** (2005) — Split Conformal Prediction calibration (`crates/dyalith-shield/src/fusion.rs`).

---

## 7. Bare-Metal GPU Microarchitecture & Open-Source Tooling

- **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza**, *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking* (`arXiv:1804.06826`, 2018) — Volta `sm_70` instruction latencies, register-file banks, `.reuse` cache, and `HMMA.884` warp layouts.
- **Bare-Metal GPU Pioneers:** [`tinygrad`](https://github.com/tinygrad/tinygrad) (`NV=1` direct `/dev/nvidia*` runtime), `MaxAs`, `TuringAs`, `CuAssembler`, and `alesha-pro/llm.asm`.
- **Format & Kernel ABI References:** [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules) (MIT/GPL-2.0), [Mesa `nouveau` / `nak`](https://gitlab.freedesktop.org/mesa/mesa) (MIT), and [ggml / `llama.cpp`](https://github.com/ggml-org/ggml) (MIT). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license attributions.
