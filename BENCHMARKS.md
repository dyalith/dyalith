# Dyalith v0.5.1 Benchmarks

**Pure `std` Rust · 0 external crates · 0 CUDA · 0 ROCm.**  
All numbers come from physical GPUs. Web edition: [dyalith.ai/benchmarks](https://dyalith.ai/benchmarks) · Foundations: [FOUNDATIONS.md](FOUNDATIONS.md) · Credits: [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)

**Volta test box:** 4× 32 GiB PCIe cards (**2× V100S + 2× PG500**, no NVLink). `1x`, `2x`, and `3x` runs use subsets of the same 32 GiB cards.

## Model Throughput (Largest First)

| Model | GPUs | Prefill (`tok/s`) | Decode (`tok/s`) | `llama.cpp` CUDA (`tok/s`) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| **DeepSeek-V4.1-Flash 476 GiB** *(Native MXFP4 HF SafeTensors)* | 4× Volta | **2,537 – 3,647** *(peak 5,224)* | **45 – 82.6** cold / **107 – 112** live *(peak 142.3)* | — | **3.4× – 5.1×** cold prefill |
| **DeepSeek-V4.1-Flash 476 GiB** *(`IQ2_XXS`, `10.5M` TQ KV)* | 4× Volta | **3,326 – 3,834** *(peak 4,460)* | **102 – 188.6** live *(code 284.1)* | — | — |
| **Qwen4-35B-A3B** *(`Q8_0` MoE)* | 4× / 3× / 2× Volta | *(batched HMMA in v0.5.2)* | **112.0** / **108.7** / **114.9** | 87.4 / 89.3 / 87.7 | **1.28×** / **1.22×** / **1.31×** |
| **Qwen3.8-27B** *(`IQ4_XS`)* | 4× / 3× / 2× / 1× Volta | **1,138** / **1,094** / **1,131** / **790** | **101.1** / **89.2** / **80.9** / **54.2** | 41.0 / 41.9 / 41.1 / 41.1 | **2.46×** / **2.13×** / **1.97×** / **1.32×** |
| **Qwen3.5-9B** *(`Q4_K_M`)* | 4× / 3× / 2× / 1× Volta | **2,978** / **3,247** / **3,407** / **2,517** | **248.1** / **226.3** / **203.6** / **145.6** | 107.3 / 109.1 / 107.8 / 110.4 | **2.31×** / **2.07×** / **1.89×** / **1.32×** |
| **Qwen3.5-9B** *(`BF16` SafeTensors)* | 4× / 3× / 2× / 1× Volta | **2,941** / **2,999** / **3,082** / **1,973** | **155.1** / **130.9** / **105.8** / **60.9** | — | — |
| **Qwen3.5-9B** *(`Q4_K_M`, with `@Svette`)* | 1× RTX 5080 16 GB | **4,792** *(128t)* / **6,623** *(512t)* | **141.0** raw / **1,010 – 1,165** lossless spec | 119.2 decode *(4,231 / 6,047 prefill)* | **1.18×** decode / **+13.3% & +9.5%** prefill |
| **Llama-3 8B** *(`Q8` / `BF16`, with `@Svette`)* | 1× RTX 5080 16 GB | — | **103.7** / **59.1** | — | — |
| **Qwen3.5-9B** *(`Q4_K_M`)* | 1× GTX 1070 8 GB *(2016)* | — | **33.0 – 35.6** *(5.5 GiB VRAM, up to 216K ctx)* | — | — |
| **Qwen3.5-0.8B** *(`BF16` SafeTensors)* | 4× / 3× / 2× / 1× Volta | **13,336** / **13,145** / **15,169** / **13,522** | **598** / **575** / **549** / **429** | — | — |
| **Qwen3.5-0.8B** *(`BF16` SafeTensors)* | 1× GTX 1070 8 GB *(2016)* | — | **117.2 – 129.5** | — | — |

*Notes:*
- *DeepSeek-V4.1-Flash runs unmodified stock Hugging Face SafeTensors (`Native MXFP4`, 0 conversion, 0 ULP `GPU == CPU`) and `IQ2_XXS` up to `10.5M` TurboQuant KV (`62/63` quality suite).*
- *RTX 5080 (`sm_120a`, built with `@Svette`) also supports `128K` `Q8_G32` KV in 16 GB GDDR7, prefix caching, tool-call streaming, and native Dense GQA GGUF / `NVFP4`+`FP8` SafeTensors (`10/10` kernels pass; full multi-GB throughput pending free VRAM).*
- *Long-context `64K` / `256K` prefill scaling across all models and batched HMMA prefill for `Qwen4-35B-A3B` are being measured for `v0.5.2`.*

## Hardware Support Status (7 of 17 Architectures Live)

`841` statically audited kernels across `17` architectures (`665` NVIDIA SASS + `176` AMDGPU ISA), `0` violations, `542` unit tests pass.

| GPU | Arch | Live Status (0 CUDA, 0 ROCm) |
| --- | --- | --- |
| **4× Volta PCIe** (`2× V100S + 2× PG500`) | `sm_70` | Full LLM serving (`TP=1..4`, DeepSeek 476 GiB, Qwen4/3.8/3.5) |
| **GeForce RTX 5080 16 GB** | `sm_120a` | Full LLM serving (`429.6 TF` MXFP4, `122.9 TF` INT8 prefill, `128K` KV) |
| **GeForce GTX 1070 8 GB** *(2016)* | `sm_61` | Full LLM serving (`Qwen3.5-9B` in 5.5 GiB VRAM, `18/18` gates) |
| **NVIDIA A100 80 GB PCIe** | `sm_80` | `12/12` compute/DMA pass (`QmdV02_04`, FP64 DMMA, HMMA, IMMA, `cp.async`) |
| **NVIDIA RTX A4000 16 GB** | `sm_86` | Compute/DMA pass (`QmdV03_00`, HMMA, IMMA, `cp.async`) |
| **NVIDIA L4 24 GB** | `sm_89` | `11/11` compute/DMA pass (all 4 FP8 `QMMA.16832` variants, HMMA, IMMA) |
| **AMD Instinct MI350X 288 GB** | `gfx950` | `7/7` compute/Matrix Core pass over `/dev/kfd` (`v_mfma_f32_16x16x32_f16` exact, `0` ROCm) |

**10 offline static-audit targets** (not yet confirmed on physical hardware): Maxwell `sm_50`/`sm_52`, Pascal `sm_60` (P100), Turing `sm_75` (RTX 2080 SUPER fix merged in `#14`, awaiting re-test in `#11`), Vega 20 `gfx906`, CDNA 2/3 `gfx90a`/`gfx942`, RDNA 2/3/4 `gfx1030`/`gfx1100`/`gfx1200`. Run `dyalith --probe` and `dyalith --verify` if you own one of these cards.
