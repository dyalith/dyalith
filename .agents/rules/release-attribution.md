# Mandatory Dyalith Release Attribution & Contributors Rule

**Rule Status:** ALWAYS-ON MANDATORY RELEASE GATE for every Dyalith release, PR, documentation update, website deploy (`dyalith.ai`), GitHub Release, and public announcement (X, LinkedIn, Reddit, HN, YouTube).

## Non-Negotiable Requirements

Before cutting ANY release, pushing to public `dyalith/dyalith`, publishing release notes, deploying `dyalith.ai`, or posting on social media:

1. **Credit Every Contributor & Engineering Inspiration Explicitly:**
   - **Code Contributors & Collaborators**: List every human PR author and collaborator (for example, Sergey Vetrogonov for Blackwell `sm_120a` / Qwen3.5 collaboration) with accurate GitHub/social attribution.
   - **Scientific Founders (`FOUNDATIONS.md`)**: Preserve and update the ranked list of scientific foundations (including Soviet and international foundational works, with Country, Author, Year, and Title — verifying original priority and never omitting credited pioneers).
   - **Open-Source Engines, Papers & Engineers Whose Techniques Inspired Dyalith Modules** (`ACKNOWLEDGMENTS.md`): Explicitly credit every author, handle, repository, and paper for every implemented algorithm or kernel idea, including:
     - **Alexey Fateev (`@superalesha`)** — *Strata / `qwen4-opt` / Tundra / `llm.asm`* (fused MoE `route_and_plan`, `Q8_INPLACE`, host-RAM PLE/n-gram offload, 3-tier `VRAM -> RAM -> NVMe` prefix/KV cache, pruned MTP draft vocab).
     - **Yash (`@Yash456k`)** — *Basalt-Ada* (branchless `IDP4A` EXL3 trellis FP16/INT8 decode, mixed-bitrate `Bundle` CTA routing, 4 KiB SMEM union, disk `mmap` zero-VRAM embeddings, scalar residual tree speculative rejection).
     - **ExLlamaV3 (`turboderp`) & QTIP (Albert Tseng et al., Cornell, 2024)** — EXL3 / QTIP trellis quantization & Hadamard incoherence processing (`suh`/`svh`, FWHT).
     - **Anush Elangovan (`@AnushElangovan`, `powderluv/plasm`) & DFlash-2 authors** — `DFlash-2` `B=8` single-read block speculative verify & bare-metal GPU kernel design.
     - **Morris Yau (`@MorrisYau`, `arXiv:2612.25280`)** — *Zero-Entropy Speculative Decoding* (fixed-RNG deterministic target/verifier coupling).
     - **Daniel Polistchuck (`@danielpolist`)** — *warpgrid 1.0* (`SealKV int4_bms` block-min-scale asymmetric INT4 KV cache, persistent SSD prefix cache).
     - **Yuvraj Singh Bhadoria (`@YuvrajInfer`)** — *ReFrame* (Elastic Expert–KV Typed Frame Rebinding for MoE serving).
     - **James Jackson (`@unifiedenergy11`)** — *PhaseGlimmer* (zero-decompression MLA latent KV compression).
     - **SGLang Team (Zheng et al.)** — *Unified Radix Cache (URC)* for hybrid linear + full-attention prefix sharing.
     - **Georgi Gerganov, `llama.cpp`, `ik_llama.cpp`, & `ggml` contributors** — GGUF container format and `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`IQ3_S`/`IQ3_XXS`/`IQ2_*` quantization specifications.
     - **NVIDIA `open-gpu-doc`, Mesa Nouveau (`gm107` / `nve4` / `nak`), `envytools`, Scott Gray (`MaxAs`), `TuringAs`, & `CuAssembler` authors** — open hardware register/QMD/SASS documentation enabling verified Maxwell (`sm_50`/`sm_52`), Pascal (`sm_60`/`sm_61`), Volta (`sm_70`), Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120a`) encoders.
2. **Mandatory Primary-Source Priority Verification (Anti-Hype / Anti-Credit-Theft Rule):**
   - **NEVER blindly trust an X post, blog, or GitHub repo claiming to have "invented" a technique.** Modern authors often either do not know the original literature or intentionally omit foundational works for hype.
   - Before crediting ANY technique in code comments, `FOUNDATIONS.md`, `ACKNOWLEDGMENTS.md`, `README.md`, `dyalith.ai`, or social posts, **trace and verify its true primary scientific/algorithmic origin** (Author, Year, Country, Original Paper/Book — including Soviet/Russian, European, Asian, and American pioneers).
   - **Always separate two distinct layers cleanly:**
     1. **Original Scientific / Algorithmic Pioneers** (for example: Sylvester 1867 / Hadamard 1893 / Walsh 1923 for FWHT; Doeblin 1938 maximal coupling, Kantorovich 1942 / Vasershtein 1969 / Dobrushin 1970 optimal transport, and Gumbel 1954 Gumbel-Max for coupled sampling; Widrow & Hoff 1960 Delta Rule / Schmidhuber 1992 Fast Weights for DeltaNet; Kilburn et al. 1962 Atlas paging & Daley & Dennis 1968 Multics `mmap`; Morrison 1968 PATRICIA radix tree; Bischof & Van Loan 1987 Compact WY; Marcellin & Fischer 1990 Trellis Coded Quantization & Tseng et al. 2024 QTIP; Stern et al. 2018, Leviathan et al. 2022, & Chen et al. 2023 Speculative Decoding; Liu et al. 2024 KIVI; Soviet pioneers Kolmogorov, Glushkov, Ershov, Kantorovich, Tikhonov, Brusentsov, Kartsev, Akushskii, Yuditskii, Sheleikhovskii, Bregman, Kabatyanskii, Levenshtein, Burtsev, Babayan, Vapnik, Chervonenkis, Shiryaev, and Russian Empire pioneers Voronoy and Markov).
     2. **Open-Source Engineering Implementations / Modern Adaptations** (explicitly credited as *engineering implementation / adaptation / inspiration*, NEVER misattributed as the original mathematical inventor).
3. **Audit Every New Release Against Git Diff:**
   - Inspect all new modules and commits since the previous release tag.
   - Verify every new technique has BOTH its verified primary scientific citation AND its open-source engineering inspiration accurately recorded in code doc-comments, `FOUNDATIONS.md`, `ACKNOWLEDGMENTS.md`, `README.md`, GitHub release notes, and `dyalith.ai`.
   - Never claim ownership of another author's algorithm or omit credit; clearly distinguish what Dyalith built from scratch (pure `std` Rust, zero-CUDA `/dev/nvidia*` HAL, static SASS auditors, multi-gen SASS assemblers, Zero-Host BAR1 P2P AllReduce) from the scientific and open-source techniques it builds upon.
4. **Repository Enforcement:**
   - Keep this rule file mirrored inside the repository at `.agents/rules/release-attribution.md` alongside `FOUNDATIONS.md` and `ACKNOWLEDGMENTS.md` so every development session and contributor automatically follows it.

---

# Mandatory Dyalith Multi-Channel Release & Update Registry

Every major Dyalith release, benchmark update, or architecture milestone MUST be synchronized consistently across **ALL** official Dyalith channels (requiring Ivan's explicit confirmation before any public push or post):

| # | Channel | Target / Account | What Must Be Updated on Release |
|---|---|---|---|
| 1 | **GitHub Dev (PRIVATE)** | Private development mirror | Feature branches, PRs, reviews, CI/SASS audit proof (kept private) |
| 2 | **GitHub Prod (PUBLIC)** | `dyalith/dyalith` | Synced release commit, `README.md`, `FOUNDATIONS.md`, `ACKNOWLEDGMENTS.md`, GitHub Release notes & tag |
| 3 | **Official Website** | `https://dyalith.ai` (Cloudflare Pages) | Benchmark tables, supported GPUs/models, features, scientific foundations, contributors/acknowledgments |
| 4 | **Hugging Face** | Dyalith HF Organization | Org profile, model/benchmark cards, verified configs & links |
| 5 | **X (Twitter)** | `@immortis` (`https://x.com/immortis`) | Release post/thread with verified benchmarks, demo media, and explicit `@handle` credits |
| 6 | **LinkedIn (Company)** | Dyalith Company Page | Official release post, benchmark highlights, and acknowledgments |
| 7 | **LinkedIn (Founder)** | Ivan Vetrohonov (personal profile) | Founder post / repost with engineering story and credits |
| 8 | **Reddit** | Official Dyalith Reddit communities: `r/dyalith`, `r/homelab`, `r/v100`, `r/LocalLLaMA`, `r/rust` | Community-tailored technical updates + pinned release post in `r/dyalith` |
| 9 | **Hacker News** | Show HN / technical write-up | Deep engineering post when cutting major milestones (no marketing fluff) |
| 10 | **YouTube** | Dyalith YouTube Channel | Live silicon hardware demos (`dyatop`, multi-GPU benchmarks, Shorts) with updated description & links |

> **Sync Rule:** Never update benchmark tables or release claims on only one platform. Prepare a synchronized multi-channel update checklist covering all 10 surfaces above and mark each channel done or explicitly deferred by Ivan.
