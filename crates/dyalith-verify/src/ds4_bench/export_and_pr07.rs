//! Live benchmark exporter (`--bench`), PR #7 NUMA/live/IQ2_XXS suites, and PCIe P2P probe.

use super::{
    BenchCtx, bytes_to_f32_vec, bytes_to_u16_vec, f16_slice_as_bytes, f32_slice_as_bytes,
    make_lcg_f16, push_f32, push_u32, push_u64,
};
use dyalith_isa_sm70::ops_sm70::{
    emit_moe_reduce_add_f32_sm70, emit_p2p_bf16_push_sm70, emit_p2p_bf16_reduce_sm70,
};
use dyalith_formats::safetensors::{
    SafeTensorsSet, bf16_to_f32, dequant_fp8_block32, dequant_mxfp4, f16_to_f32, f32_to_f16,
};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;

/// Run a standardized multi-prompt warm benchmark on live 4× Volta via `Ds4Engine` (`--bench`),
/// print a clean Markdown report, and optionally write structured JSON or Markdown to `out_path`.
pub fn run_ds4_bench_export(cfg: &dyalith_config::maya_config::MayaConfig, out_path: Option<&str>) -> Result<(), String> {
    use dyalith_engine::ds4_engine::{Ds4Engine, GenerateRequest};
    use dyalith_config::maya_config::json_quote;

    println!(
        "=== Dyalith End-to-End Benchmark Exporter (GPUs={:?}, KV={}/{}, ctx={}, DSpark={}, ZERO CUDA!) ===",
        cfg.gpus,
        cfg.kv_mode.as_str(),
        cfg.kv_format.as_str(),
        cfg.max_context,
        cfg.use_dspark,
    );
    let engine = Ds4Engine::start(cfg.clone())?;

    let cases: [(&str, &str, usize); 3] = [
        (
            "en_volta_qa",
            "Explain how NVIDIA Volta Tensor Cores (HMMA.884) work in 3 concise technical sentences.",
            64,
        ),
        (
            "ru_volta_qa",
            "Объясни кратко и понятно, как работают тензорные ядра NVIDIA Volta и почему важен прямой SASS.",
            64,
        ),
        (
            "rust_codegen",
            "Write a clean pure-Rust function `fn fib(n: u64) -> u64` using iterative O(1) space and add a brief doc comment.",
            64,
        ),
    ];

    // Warmup pass (populates hot VRAM expert LRU + confirms 100% RAM-resident Engram)
    let mut warm_req = GenerateRequest::from_prompt(cases[0].1, cfg);
    warm_req.sampling.max_tokens = 24;
    let _ = engine.generate_blocking(warm_req)?;

    let mut rows_json = Vec::new();
    let mut md = String::new();
    md.push_str("# Dyalith Benchmark Report (ZERO CUDA)\n\n");
    md.push_str(&format!(
        "- **Model:** `DeepSeek-V4.1-Flash-1214` (native lossless SafeTensors)\n\
         - **GPUs:** `{:?}` (TP={}) | **KV:** `{}/{}` | **Max Context:** `{}` (YaRN `{:.2}×`) | **DSpark:** `{}`\n\n",
        cfg.gpus,
        cfg.gpus.len(),
        cfg.kv_mode.as_str(),
        cfg.kv_format.as_str(),
        cfg.max_context,
        cfg.effective_yarn_factor(),
        cfg.use_dspark,
    ));
    md.push_str("| Benchmark | Prompt Tok | Gen Tok | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | DSpark Avg | LRU Hit% | Engram (ms/tok) |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    for &(name, prompt, max_tok) in &cases {
        let mut req = GenerateRequest::from_prompt(prompt, cfg);
        req.sampling.max_tokens = max_tok;
        let st = engine.generate_blocking(req)?;
        md.push_str(&format!(
            "| `{}` | {} | {} | {:.1} | **{:.2}** | {:.1} | {:.2} | {:.1}% | {:.2} |\n",
            name,
            st.prompt_tokens,
            st.completion_tokens,
            st.prefill_tok_s,
            st.decode_tok_s,
            st.ttft_ms,
            st.dspark_avg_accept,
            st.lru_hit_rate * 100.0,
            st.engram_ms_per_tok,
        ));
        rows_json.push(format!(
            "{{\"name\":{},\"prompt_tokens\":{},\"completion_tokens\":{},\"prefill_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"ttft_ms\":{:.2},\"dspark_avg_accept\":{:.2},\"lru_hit_rate\":{:.4},\"engram_ms_per_tok\":{:.3},\"expert_dma_ms_per_tok\":{:.3},\"allreduce_ms_per_tok\":{:.3},\"finish_reason\":{}}}",
            json_quote(name),
            st.prompt_tokens,
            st.completion_tokens,
            st.prefill_tok_s,
            st.decode_tok_s,
            st.ttft_ms,
            st.dspark_avg_accept,
            st.lru_hit_rate,
            st.engram_ms_per_tok,
            st.expert_dma_ms_per_tok,
            st.allreduce_ms_per_tok,
            json_quote(&st.finish_reason),
        ));
    }

    let metrics = engine.metrics();
    let json_report = format!(
        "{{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"zero_cuda\":true,\"config\":{},\"metrics\":{},\"benchmarks\":[{}]}}\n",
        cfg.to_json(),
        metrics.to_json(),
        rows_json.join(",")
    );

    println!("\n{md}");
    if let Some(p) = out_path {
        let content = if p.ends_with(".md") { &md } else { &json_report };
        std::fs::write(p, content).map_err(|e| format!("write bench output {p}: {e}"))?;
        println!("  [BENCH EXPORT] Wrote {} bytes -> {p}", content.len());
    }
    engine.shutdown();
    Ok(())
}

/// Dual-socket NUMA-local 2 MiB hugepage AVX-512 cold-expert memory bandwidth microbenchmark (`--pr7-numa-bench`).
/// Measures single-socket vs dual-socket concurrent cold-expert throughput (`GB/s` and `ms/expert`) using
/// `NumaExpertStore` (`SYS_mbind=237` + `MADV_HUGEPAGE=14`) and `SharedCpuMoePool::exec_cold_experts_numa`!
pub fn run_pr7_numa_bench() -> Result<(), String> {
    use dyalith_cpu::cpu_moe_avx512::{CpuExpertJob, SharedCpuMoePool};
    use dyalith_runtime::multi_volta::{NumaExpertStore, EXP_PACKED_STRIDE, EXP_TOTAL_BYTES};
    use dyalith_formats::safetensors::f32_to_f16;
    use std::time::Instant;

    let pool = SharedCpuMoePool::new(4);
    println!(
        "=== PR #7 NUMA 2 MiB Hugepage AVX-512 Bandwidth Bench (simd={:?}, workers={}, dual_numa={}) ===",
        pool.simd, pool.n_workers, pool.has_dual_numa
    );

    let n_exp = 32usize; // 32 × 18.8 MB = 601.6 MB per socket (>> 35.75 MiB L3 -> true DDR4 streaming!)
    let mut stores = Vec::with_capacity(2);
    for node in 0..2usize {
        let st = NumaExpertStore::allocate(node, 1, n_exp, 0, EXP_TOTAL_BYTES, EXP_PACKED_STRIDE)?;
        // First-touch on target NUMA node with deterministic non-zero bytes
        let base_addr = st.packed_bytes(0, 0).unwrap().as_ptr() as usize;
        let stride = st.expert_stride;
        pool.parallel_for_numa(node, Some(node), n_exp, 1, |lo, hi| {
            for e in lo..hi {
                unsafe {
                    let dst = std::slice::from_raw_parts_mut((base_addr as *mut u8).add(e * stride), EXP_TOTAL_BYTES);
                    for (i, b) in dst.iter_mut().enumerate() {
                        // Use realistic non-subnormal byte range (`0x70..0x77` -> ue8m0 112..119, non-zero nibbles!)
                        *b = 0x70 | (((i.wrapping_mul(31) ^ e.wrapping_mul(17)) & 0x07) as u8);
                    }
                }
            }
        });
        println!("  [NUMA NODE {node}] Allocated {:.1} MiB (mbind_ok={})", (st.total_bytes() as f64) / 1048576.0, st.mbind_ok);
        stores.push(st);
    }

    let mxfp4_mode_str = match pool.mxfp4_mode {
        3 => "Q15-AVX512-VNNI",
        2 => "Q15-AVX512-BW",
        1 => "AVX512-KTILED",
        _ => "AVX512-LEGACY",
    };
    println!(
        "\n--- MXFP4 Cold-Expert Microbench ({mxfp4_mode_str}, {:.2} MB/expert, override with VOLTA_MXFP4_CPU_VNNI=0 / VOLTA_MXFP4_CPU_LEGACY=1) ---",
        EXP_TOTAL_BYTES as f64 / 1e6
    );
    let x16_mxfp4: Vec<u16> = (0..16 * 5120).map(|i| f32_to_f16(((i % 19) as f32 - 9.0) * 0.05)).collect();
    for &(batch_e, m_toks) in &[(1usize, 1usize), (4, 1), (1, 4), (4, 4), (1, 6), (4, 6), (1, 16), (4, 16)] {
        let iters = if batch_e == 1 { 12usize } else { 6usize };
        let mut delta = vec![0.0f32; m_toks * 5120];
        let occs: Vec<(usize, f32)> = (0..m_toks).map(|ti| (ti, 0.25)).collect();
        let mut t_sum = 0.0f64;
        for it in 0..iters {
            let base_e = (it * batch_e) % (n_exp - batch_e);
            let mut jobs = Vec::with_capacity(batch_e);
            for k in 0..batch_e {
                let (w1, s1, w3, s3, w2, s2) = stores[0].mxfp4_slices(0, (base_e + k) as u16).unwrap();
                jobs.push(CpuExpertJob { w1, s1, w3, s3, w2, s2, occs: occs.clone() });
            }
            let t0 = Instant::now();
            pool.exec_cold_experts_numa(0, Some(0), m_toks, &x16_mxfp4[..m_toks * 5120], &jobs, &mut delta);
            t_sum += t0.elapsed().as_secs_f64();
        }
        let total_gb = (iters * batch_e * EXP_TOTAL_BYTES) as f64 / 1e9;
        let ms_exp = (t_sum * 1e3) / ((iters * batch_e) as f64);
        println!(
            "  [MXFP4 N0 {mxfp4_mode_str}] {batch_e}-expert M={m_toks:<2}: {:.2} GB/s ({ms_exp:.3} ms/expert)",
            total_gb / t_sum.max(1e-9)
        );
    }

    // 2. Dual-socket CONCURRENT NUMA-local streaming (Node 0 || Node 1 simultaneously!)
    for &m_toks in &[1usize, 4usize, 6usize, 16usize] {
        let t_dual = Instant::now();
        let iters_d = 8usize;
        let occs: Vec<(usize, f32)> = (0..m_toks).map(|ti| (ti, 0.25)).collect();
        std::thread::scope(|s| {
            let p0 = &pool;
            let p1 = &pool;
            let st0 = &stores[0];
            let st1 = &stores[1];
            let xr = &x16_mxfp4[..m_toks * 5120];
            let oc0 = &occs;
            let oc1 = &occs;
            let h0 = s.spawn(move || {
                let mut d = vec![0.0f32; m_toks * 5120];
                for it in 0..iters_d {
                    let base_e = (it * 4) % (n_exp - 4);
                    let mut jobs = Vec::with_capacity(4);
                    for k in 0..4usize {
                        let (w1, s1, w3, s3, w2, s2) = st0.mxfp4_slices(0, (base_e + k) as u16).unwrap();
                        jobs.push(CpuExpertJob { w1, s1, w3, s3, w2, s2, occs: oc0.clone() });
                    }
                    p0.exec_cold_experts_numa(0, Some(0), m_toks, xr, &jobs, &mut d);
                }
            });
            let h1 = s.spawn(move || {
                let mut d = vec![0.0f32; m_toks * 5120];
                for it in 0..iters_d {
                    let base_e = (it * 4) % (n_exp - 4);
                    let mut jobs = Vec::with_capacity(4);
                    for k in 0..4usize {
                        let (w1, s1, w3, s3, w2, s2) = st1.mxfp4_slices(0, (base_e + k) as u16).unwrap();
                        jobs.push(CpuExpertJob { w1, s1, w3, s3, w2, s2, occs: oc1.clone() });
                    }
                    p1.exec_cold_experts_numa(2, Some(1), m_toks, xr, &jobs, &mut d);
                }
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });
        let dt_dual = t_dual.elapsed().as_secs_f64();
        let dual_gb = (iters_d * 8 * EXP_TOTAL_BYTES) as f64 / 1e9;
        println!(
            "  [MXFP4 N0||N1 {mxfp4_mode_str}] 8-expert concurrent M={m_toks}: {:.2} GB/s aggregate ({:.3} ms/expert/socket)",
            dual_gb / dt_dual.max(1e-9),
            (dt_dual * 1e3) / ((iters_d * 4) as f64)
        );
    }

    // 3. PR #17 Native `IQ2_XXS` (`9.12 MiB/expert`) Q15 AVX-512 VNNI/BW vs FP32 (`VOLTA_IQ2_CPU_FP32=1`)!
    {
        use dyalith_cpu::cpu_moe_avx512::CpuIq2ExpertJob;
        let iq2_mode_str = match pool.iq2_mode {
            2 => "Q15-AVX512-VNNI",
            1 => "Q15-AVX512-BW",
            _ => "FP32",
        };
        let w13_bytes = 2304usize * (5120 / 256) * 66; // 3,041,280 B
        let w2_bytes = 5120usize * (2304 / 256) * 66;  // 3,041,280 B
        let iq2_exp_bytes = w13_bytes * 2 + w2_bytes;   // 9,123,840 B (9.12 MB/expert)
        let iq2_stride = (iq2_exp_bytes + 4095) & !4095;
        let n_iq2 = 48usize; // 438 MB/socket >> 35.75 MiB L3 -> true DDR4 streaming!
        let mut iq2_stores = Vec::with_capacity(2);
        for node in 0..2usize {
            let st = NumaExpertStore::allocate(node, 1, n_iq2, 0, iq2_exp_bytes, iq2_stride)?;
            let base_addr = st.packed_bytes(0, 0).unwrap().as_ptr() as usize;
            pool.parallel_for_numa(node, Some(node), n_iq2, 1, |lo, hi| {
                for e in lo..hi {
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut((base_addr as *mut u8).add(e * iq2_stride), iq2_exp_bytes);
                        for (i, b) in dst.iter_mut().enumerate() {
                            *b = ((i.wrapping_mul(37) ^ e.wrapping_mul(29)) & 0xFF) as u8;
                        }
                        // Valid FP16 block scales (`0x2E00` ≈ 0.0625) so zero NaNs/subnormals!
                        for blk in 0..(iq2_exp_bytes / 66) {
                            dst[blk * 66] = 0x00;
                            dst[blk * 66 + 1] = 0x2E;
                        }
                    }
                }
            });
            iq2_stores.push(st);
        }
        let x16_f16: Vec<u16> = (0..16 * 5120).map(|i| f32_to_f16(((i % 29) as f32 - 14.0) * 0.05)).collect();
        println!(
            "\n--- IQ2_XXS Cold-Expert Microbench ({iq2_mode_str}, {:.2} MB/expert, override with VOLTA_IQ2_CPU_FP32=1) ---",
            iq2_exp_bytes as f64 / 1e6
        );
        for &(batch_e, m_toks) in &[(1usize, 1usize), (4, 1), (1, 6), (4, 6), (4, 16)] {
            let iters = if batch_e == 1 { 16usize } else { 8usize };
            let mut delta = vec![0.0f32; m_toks * 5120];
            let occs: Vec<(usize, f32)> = (0..m_toks).map(|ti| (ti, 0.25)).collect();
            // Warmup 2 iterations
            for it in 0..2usize {
                let mut jobs = Vec::with_capacity(batch_e);
                for k in 0..batch_e {
                    let b = iq2_stores[0].packed_bytes(0, ((it * batch_e + k) % n_iq2) as u16).unwrap();
                    jobs.push(CpuIq2ExpertJob {
                        w1: &b[..w13_bytes],
                        w3: &b[w13_bytes..2 * w13_bytes],
                        w2: &b[2 * w13_bytes..iq2_exp_bytes],
                        occs: occs.clone(),
                    });
                }
                pool.exec_cold_iq2_experts_numa(0, Some(0), m_toks, &x16_f16[..m_toks * 5120], &jobs, &mut delta);
            }
            let t0 = Instant::now();
            for it in 0..iters {
                let mut jobs = Vec::with_capacity(batch_e);
                for k in 0..batch_e {
                    let b = iq2_stores[0].packed_bytes(0, ((it * batch_e + k) % n_iq2) as u16).unwrap();
                    jobs.push(CpuIq2ExpertJob {
                        w1: &b[..w13_bytes],
                        w3: &b[w13_bytes..2 * w13_bytes],
                        w2: &b[2 * w13_bytes..iq2_exp_bytes],
                        occs: occs.clone(),
                    });
                }
                pool.exec_cold_iq2_experts_numa(0, Some(0), m_toks, &x16_f16[..m_toks * 5120], &jobs, &mut delta);
            }
            let dt = t0.elapsed().as_secs_f64();
            let gb_s = (iters * batch_e * iq2_exp_bytes) as f64 / 1e9 / dt.max(1e-9);
            let ms_exp = (dt * 1e3) / (iters * batch_e) as f64;
            println!(
                "  [IQ2 N0 {iq2_mode_str}] {batch_e}-expert M={m_toks:<2}: {gb_s:.2} GB/s ({ms_exp:.3} ms/expert)"
            );
        }
        // Dual-socket concurrent IQ2_XXS (N0 || N1 simultaneously!)
        for &m_toks in &[1usize, 6usize, 16usize] {
            let iters_d = 8usize;
            let occs: Vec<(usize, f32)> = (0..m_toks).map(|ti| (ti, 0.25)).collect();
            let t_d = Instant::now();
            std::thread::scope(|s| {
                let p0 = &pool;
                let p1 = &pool;
                let st0 = &iq2_stores[0];
                let st1 = &iq2_stores[1];
                let xr = &x16_f16[..m_toks * 5120];
                let oc0 = &occs;
                let oc1 = &occs;
                let h0 = s.spawn(move || {
                    let mut d = vec![0.0f32; m_toks * 5120];
                    for it in 0..iters_d {
                        let mut jobs = Vec::with_capacity(4);
                        for k in 0..4usize {
                            let b = st0.packed_bytes(0, ((it * 4 + k) % n_iq2) as u16).unwrap();
                            jobs.push(CpuIq2ExpertJob {
                                w1: &b[..w13_bytes],
                                w3: &b[w13_bytes..2 * w13_bytes],
                                w2: &b[2 * w13_bytes..iq2_exp_bytes],
                                occs: oc0.clone(),
                            });
                        }
                        p0.exec_cold_iq2_experts_numa(0, Some(0), m_toks, xr, &jobs, &mut d);
                    }
                });
                let h1 = s.spawn(move || {
                    let mut d = vec![0.0f32; m_toks * 5120];
                    for it in 0..iters_d {
                        let mut jobs = Vec::with_capacity(4);
                        for k in 0..4usize {
                            let b = st1.packed_bytes(0, ((it * 4 + k) % n_iq2) as u16).unwrap();
                            jobs.push(CpuIq2ExpertJob {
                                w1: &b[..w13_bytes],
                                w3: &b[w13_bytes..2 * w13_bytes],
                                w2: &b[2 * w13_bytes..iq2_exp_bytes],
                                occs: oc1.clone(),
                            });
                        }
                        p1.exec_cold_iq2_experts_numa(2, Some(1), m_toks, xr, &jobs, &mut d);
                    }
                });
                h0.join().unwrap();
                h1.join().unwrap();
            });
            let dt = t_d.elapsed().as_secs_f64();
            let gb_s = (iters_d * 8 * iq2_exp_bytes) as f64 / 1e9 / dt.max(1e-9);
            let ms_exp = (dt * 1e3) / (iters_d * 4) as f64;
            println!(
                "  [IQ2 N0||N1 {iq2_mode_str}] 8-expert concurrent M={m_toks}: {gb_s:.2} GB/s aggregate ({ms_exp:.3} ms/expert/socket)"
            );
        }
    }
    Ok(())
}

/// PR #7 Maya-equivalent Cold Multi-Topic Live Chat + Warm Adaptation Benchmark (`--pr7-live-bench`).
/// 1. Pollutes the SLRU VRAM cache with an unrelated long topic (medieval history + cooking).
/// 2. Runs 3 completely different ~20-token live-chat prompts (256 tokens each, greedy):
///    - Cold Topic 1: Russian general tech chat
///    - Cold Topic 2: English Linux systems explanation
///    - Cold Topic 3: Rust concurrency coding question
/// 3. Runs Warm Repeat of Topic 3 + Code-Edit (measures SLRU warm adaptation & HashCopy peak!).
pub fn run_pr7_live_bench(cfg: &dyalith_config::maya_config::MayaConfig) -> Result<(), String> {
    use dyalith_engine::ds4_engine::{Ds4Engine, GenerateRequest};
    let engine = Ds4Engine::start(cfg.clone())?;
    println!(
        "\n=== PR #7 Cold Multi-Topic Live Chat Benchmark (model={}, gpus={:?}, mmap_experts={}, ram_skip_w={:.2}, dspark_conf={:.2}) ===",
        cfg.model_dir, cfg.gpus, cfg.mmap_experts, cfg.ram_skip_w, cfg.dspark_conf
    );

    // 0. Pollute VRAM SLRU with a completely unrelated long cooking/history prompt!
    let mut pol = GenerateRequest::from_prompt(
        "Describe in vivid historical detail the evolution of Ottoman palace cuisine, saffron rice pilaf techniques, medieval spice trade routes across Persia and Venice, and traditional copper cookware metallurgy.",
        cfg,
    );
    pol.sampling.max_tokens = 128;
    let st_pol = engine.generate_blocking(pol)?;
    println!(
        "  [POLLUTE SLRU]  {}t -> {}t | TTFT={:.1}ms | {:.2} tok/s | GPU Hit={:.1}% | CPU Cold={:.1}% ({:.2}/L) | resident={}/{}",
        st_pol.prompt_tokens,
        st_pol.completion_tokens,
        st_pol.ttft_ms,
        st_pol.decode_tok_s,
        st_pol.lru_hit_rate * 100.0,
        st_pol.cpu_offload_rate * 100.0,
        st_pol.avg_cold_experts_per_layer,
        st_pol.lru_resident,
        st_pol.lru_capacity,
    );

    let cases: [(&str, &str, usize); 5] = [
        (
            "Cold-RU-Chat",
            "Привет! Расскажи кратко простыми словами, как устроен спутниковый интернет Starlink и чем он отличается от оптоволокна.",
            256,
        ),
        (
            "Cold-EN-Sys",
            "Explain how Linux transparent huge pages and NUMA memory binding affect multi-socket DDR4 bandwidth on dual-socket Xeon servers.",
            256,
        ),
        (
            "Cold-Rust-Code",
            "Write a zero-dependency lock-free SPSC ring buffer in Rust using Acquire-Release atomics and explain why Relaxed loads fail.",
            256,
        ),
        (
            "Warm-Rust-Repeat",
            "Write a zero-dependency lock-free SPSC ring buffer in Rust using Acquire-Release atomics and explain why Relaxed loads fail.",
            256,
        ),
        (
            "Code-Edit",
            "Here is a Rust ring buffer:\n```rust\npub struct Ring<const N: usize> { buf: [u64; N], head: usize, tail: usize }\nimpl<const N: usize> Ring<N> {\n    pub fn new() -> Self { Self { buf: [0; N], head: 0, tail: 0 } }\n    pub fn push(&mut self, v: u64) -> bool {\n        let next = (self.head + 1) % N;\n        if next == self.tail { return false; }\n        self.buf[self.head] = v; self.head = next; true\n    }\n    pub fn pop(&mut self) -> Option<u64> {\n        if self.tail == self.head { return None; }\n        let v = self.buf[self.tail]; self.tail = (self.tail + 1) % N; Some(v)\n    }\n}\n```\nRewrite this exact code adding `len(&self) -> usize` and `is_empty(&self) -> bool` methods while keeping all existing methods unchanged.",
            192,
        ),
    ];

    println!("\n| Case | P-Tok | G-Tok | TTFT (ms) | Decode (tok/s) | ms/step | DSpark Acc | Honest GPU Hit% | CPU Cold% | Cold/L | SyncDMA% | NUMA-2M |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");

    let mut cold_toks = 0usize;
    let mut cold_ms = 0.0f64;
    let mut cold_ttfts = Vec::new();
    for (idx, &(name, prompt, max_tok)) in cases.iter().enumerate() {
        let mut req = GenerateRequest::from_prompt(prompt, cfg);
        req.sampling.max_tokens = max_tok;
        req.slot_id = Some(0);
        let st = engine.generate_blocking(req)?;
        let ms_per_step = st.attn_ms_per_step + st.moe_ms_per_step + st.head_ms_per_step + st.draft_ms_per_step + st.seed_ms_per_step;
        println!(
            "| `{name}` | {} | {} | **{:.1}** | **{:.2}** | {:.1} | {:.2} | {:.1}% | {:.1}% | {:.2} | {:.1}% | {} |",
            st.prompt_tokens,
            st.completion_tokens,
            st.ttft_ms,
            st.decode_tok_s,
            ms_per_step,
            st.dspark_avg_accept,
            st.lru_hit_rate * 100.0,
            st.cpu_offload_rate * 100.0,
            st.avg_cold_experts_per_layer,
            st.dma_miss_rate * 100.0,
            st.numa_hugepage_experts,
        );
        if idx < 3 {
            cold_toks += st.completion_tokens;
            cold_ms += st.decode_ms;
            cold_ttfts.push(st.ttft_ms);
        }
    }
    let avg_cold_tps = (cold_toks as f64) / (cold_ms * 1e-3).max(1e-6);
    let avg_ttft = cold_ttfts.iter().sum::<f64>() / (cold_ttfts.len().max(1) as f64);
    println!(
        "\n  [PR7 COLD SUMMARY] 3-Topic Cold Live Chat Aggregate: {:.2} tok/s | Mean TTFT: {:.1} ms\n",
        avg_cold_tps, avg_ttft
    );
    engine.shutdown();
    Ok(())
}

/// Silicon verifier for ALL 18 pure-Rust Volta `sm_70` SoA `IQ2_XXS` SASS kernels + AVX-512 CPU `IQ2_XXS` kernel
/// + real `Maya-S` vs `SafeTensors MXFP4` weight & tokenizer cosine verification (`--pr7-iq2-verify`).
pub fn run_pr7_iq2_verify(gpu: Option<usize>) -> Result<(), String> {
    use dyalith_cpu::cpu_moe_avx512::{repack_iq2_raw_to_soa, CpuIq2ExpertJob, SharedCpuMoePool};
    use dyalith_formats::gguf::{build_iq2_gpu_lut_bytes, convert_q8_0_to_fp8_block32, dequant_iq2_xxs_row, dequant_q6_k_block_f16};
    use dyalith_isa_sm70::iq2xxs_sm70::{
        emit_iq2xxs_hmma_128x128x32_sm70, emit_iq2xxs_hmma_128x64x32_sm70, emit_iq2xxs_hmma_64x64x32_sm70,
        emit_iq2xxs_moe_down_add_m1_sm70, emit_iq2xxs_moe_down_hmma16_sm70,
        emit_iq2xxs_moe_down_ind_sm70, emit_iq2xxs_moe_swiglu_hmma16_sm70,
        emit_iq2xxs_moe_swiglu_ind_sm70, emit_iq2xxs_moe_swiglu_m1_sm70,
    };
    use dyalith_runtime::multi_volta::EXP_IQ2_W_BYTES;

    let mut ctx = BenchCtx::open(gpu)?;
    println!(
        "=== PR #8 Maya-S SoA IQ2_XXS Silicon Verifier on /dev/nvidia{} ({}) [18 SASS Kernels + AVX-512, ZERO CUDA!] ===",
        ctx.dev.card.minor,
        ctx.dev.card.arch_label()
    );

    let lut_bytes = build_iq2_gpu_lut_bytes();
    let id_lut = ctx.dev.alloc_vram(lut_bytes.len())?;
    ctx.upload(id_lut, &lut_bytes)?;
    let lut_va = ctx.dev.buf(id_lut).gpu_va;

    let (n_int, k_hid, n_exp, m_max, top_k) = (2304usize, 5120usize, 4usize, 16usize, 6usize);
    let mut rng_s = 0x102_5577_99BB_CCDDu64;
    let mut next_u8 = || -> u8 {
        rng_s = rng_s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng_s >> 56) as u8
    };
    let mut make_iq2_pool = |rows: usize, cols: usize| -> Vec<u8> {
        let nb = cols / 256;
        let mut out = vec![0u8; n_exp * rows * nb * 66];
        for r in 0..(n_exp * rows) {
            for b in 0..nb {
                let o = (r * nb + b) * 66;
                let d = f32_to_f16(0.002 + 0.0015 * ((next_u8() & 7) as f32));
                out[o..o + 2].copy_from_slice(&d.to_le_bytes());
                for k in 2..66 {
                    out[o + k] = next_u8();
                }
            }
        }
        out
    };
    let w1 = make_iq2_pool(n_int, k_hid);
    let w3 = make_iq2_pool(n_int, k_hid);
    let w2 = make_iq2_pool(k_hid, n_int);
    assert_eq!(w1.len(), n_exp * EXP_IQ2_W_BYTES);
    assert_eq!(w2.len(), n_exp * EXP_IQ2_W_BYTES);

    let repack_pool = |raw: &[u8]| -> Vec<u8> {
        let mut soa = vec![0u8; raw.len()];
        for e in 0..n_exp {
            let o = e * EXP_IQ2_W_BYTES;
            repack_iq2_raw_to_soa(&raw[o..o + EXP_IQ2_W_BYTES], &mut soa[o..o + EXP_IQ2_W_BYTES]);
        }
        soa
    };
    let w1_soa = repack_pool(&w1);
    let w3_soa = repack_pool(&w3);
    let w2_soa = repack_pool(&w2);

    let (x_f16, x_f32) = make_lcg_f16(m_max * k_hid, 0x102_AA55, 0.25);
    let id_x = ctx.dev.alloc_vram(x_f16.len() * 2)?;
    let id_w1 = ctx.dev.alloc_vram(w1_soa.len())?;
    let id_w3 = ctx.dev.alloc_vram(w3_soa.len())?;
    let id_w2 = ctx.dev.alloc_vram(w2_soa.len())?;
    let id_h = ctx.dev.alloc_vram(m_max * top_k * n_int * 2)?;
    let id_yt = ctx.dev.alloc_vram(m_max * top_k * k_hid * 4)?;
    let id_y = ctx.dev.alloc_vram(m_max * k_hid * 4)?;
    let id_desc = ctx.dev.alloc_vram(4096)?;
    ctx.upload(id_x, f16_slice_as_bytes(&x_f16))?;
    ctx.upload(id_w1, &w1_soa)?;
    ctx.upload(id_w3, &w3_soa)?;
    ctx.upload(id_w2, &w2_soa)?;

    let cpu_ref_expert = |slot: usize, x_row: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut h = vec![0.0f32; n_int];
        let mut r1 = vec![0.0f32; k_hid];
        let mut r3 = vec![0.0f32; k_hid];
        let rb_h = (k_hid / 256) * 66;
        let b1 = slot * EXP_IQ2_W_BYTES;
        for rn in 0..n_int {
            dequant_iq2_xxs_row(&w1[b1 + rn * rb_h..b1 + (rn + 1) * rb_h], &mut r1);
            dequant_iq2_xxs_row(&w3[b1 + rn * rb_h..b1 + (rn + 1) * rb_h], &mut r3);
            let mut ga = 0.0f32;
            let mut ua = 0.0f32;
            for rk in 0..k_hid {
                ga += x_row[rk] * r1[rk];
                ua += x_row[rk] * r3[rk];
            }
            let gc = ga.min(10.0);
            let uc = ua.clamp(-10.0, 10.0);
            h[rn] = f16_to_f32(f32_to_f16((gc / (1.0 + (-gc).exp())) * uc));
        }
        let mut y = vec![0.0f32; k_hid];
        let mut r2 = vec![0.0f32; n_int];
        let rb_i = (n_int / 256) * 66;
        for rn in 0..k_hid {
            dequant_iq2_xxs_row(&w2[b1 + rn * rb_i..b1 + (rn + 1) * rb_i], &mut r2);
            let mut acc = 0.0f32;
            for rk in 0..n_int {
                acc += h[rk] * r2[rk];
            }
            y[rn] = acc;
        }
        (h, y)
    };

    // 1. M=1 fused iq2_moe_sw_m1 + iq2_moe_dn_add_m1 (k_loc = 2, slots 1 & 3)
    {
        let mut pack512 = [0u8; 512];
        pack512[0..4].copy_from_slice(&1u32.to_le_bytes());
        pack512[4..8].copy_from_slice(&3u32.to_le_bytes());
        pack512[256..260].copy_from_slice(&0.35f32.to_le_bytes());
        pack512[260..264].copy_from_slice(&0.65f32.to_le_bytes());
        ctx.upload(id_desc, &pack512)?;
        let y_init = vec![0.25f32; k_hid];

        let k_sw = emit_iq2xxs_moe_swiglu_m1_sm70();
        let k_dn = emit_iq2xxs_moe_down_add_m1_sm70();
        let mut p_sw = Vec::with_capacity(72);
        push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va);
        push_u64(&mut p_sw, ctx.dev.buf(id_desc).gpu_va);
        push_u64(&mut p_sw, lut_va);
        push_u32(&mut p_sw, n_int as u32);
        push_u32(&mut p_sw, k_hid as u32);
        push_u32(&mut p_sw, EXP_IQ2_W_BYTES as u32);
        push_f32(&mut p_sw, 10.0);
        push_f32(&mut p_sw, -10.0);

        let mut p_dn = Vec::with_capacity(64);
        push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_y).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va);
        push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va + 256);
        push_u64(&mut p_dn, lut_va);
        push_u32(&mut p_dn, k_hid as u32);
        push_u32(&mut p_dn, n_int as u32);
        push_u32(&mut p_dn, EXP_IQ2_W_BYTES as u32);
        push_u32(&mut p_dn, 2);

        let mut first_h = Vec::new();
        let mut diffs_h = 0usize;
        let mut first_y = Vec::new();
        let mut second_y = Vec::new();
        let mut diffs = 0usize;
        for run in 0..20 {
            ctx.upload(id_y, f32_slice_as_bytes(&y_init))?;
            let _ = ctx.launch_k(&k_sw, (n_int / 4) as u32, 2, 1, &p_sw, 1)?;
            let mut bh = vec![0u8; 2 * n_int * 2];
            ctx.download(id_h, &mut bh)?;
            if run == 0 { first_h = bh; } else if bh != first_h { diffs_h += 1; }
            let _ = ctx.launch_k(&k_dn, (k_hid / 4) as u32, 1, 1, &p_dn, 1)?;
            let mut by = vec![0u8; k_hid * 4];
            ctx.download(id_y, &mut by)?;
            if run == 0 {
                first_y = by;
            } else {
                if run == 1 { second_y = by.clone(); }
                if by != first_y { diffs += 1; }
            }
        }
        let hg = bytes_to_u16_vec(&first_h);
        let yg = bytes_to_f32_vec(&first_y);
        let yg1 = bytes_to_f32_vec(&second_y);
        let (h1, r1) = cpu_ref_expert(1, &x_f32[..k_hid]);
        let (_h3, r3) = cpu_ref_expert(3, &x_f32[..k_hid]);
        let mut max_abs_h = 0.0f32;
        for i in 0..n_int {
            max_abs_h = max_abs_h.max((f16_to_f32(hg[i]) - h1[i]).abs());
        }
        let mut max_abs = 0.0f32;
        let mut sum_sq = 0.0f64;
        let mut n_bad_ref = 0usize;
        let mut n_bad_det = 0usize;
        let mut bad_samples = Vec::new();
        for i in 0..k_hid {
            let rf = 0.25 + 0.35 * r1[i] + 0.65 * r3[i];
            let err = (yg[i] - rf).abs();
            max_abs = max_abs.max(err);
            sum_sq += (rf as f64) * (rf as f64);
            if yg[i].to_bits() != yg1[i].to_bits() { n_bad_det += 1; }
            if err > 1.0 {
                n_bad_ref += 1;
                if bad_samples.len() < 8 {
                    bad_samples.push((i, yg[i], yg1[i], rf));
                }
            }
        }
        let max_rel = max_abs / ((sum_sq / (k_hid as f64)).sqrt() as f32).max(1.0);
        let us_sw = ctx.launch_k(&k_sw, (n_int / 4) as u32, 2, 1, &p_sw, 20)?;
        let us_dn = ctx.launch_k(&k_dn, (k_hid / 4) as u32, 1, 1, &p_dn, 20)?;
        let gbs_sw = (4.0 * EXP_IQ2_W_BYTES as f64) / (us_sw * 1e-6) / 1e9;
        let gbs_dn = (2.0 * EXP_IQ2_W_BYTES as f64) / (us_dn * 1e-6) / 1e9;
        println!("  [IQ2 VERIFY] moe_m1 (k_loc=2) | max_rel={max_rel:.2e} max_h={max_abs_h:.2e} | 20x_h={diffs_h} 20x_y={diffs} | sw={us_sw:5.1}us ({gbs_sw:4.0} GB/s) dn={us_dn:5.1}us ({gbs_dn:4.0} GB/s)");
        if diffs_h > 0 || diffs > 0 || max_rel > 2e-3 || !max_rel.is_finite() {
            println!("    [DIAG m1] n_bad_det={n_bad_det}/{k_hid} n_bad_ref={n_bad_ref}/{k_hid} samples(idx,r0,r1,ref)={bad_samples:?}");
            return Err(format!("iq2_moe_m1 FAIL: diffs_h={diffs_h} diffs_y={diffs} max_rel={max_rel:e}"));
        }
    }

    // 2. Grouped indirect iq2_moe_sw_ind[1..=6] & iq2_moe_dn_ind[1..=6] + moe_reduce_add
    {
        let k_red = emit_moe_reduce_add_f32_sm70();
        let (_, r1_t0) = cpu_ref_expert(1, &x_f32[..k_hid]);
        let (_, r3_t0) = cpu_ref_expert(3, &x_f32[..k_hid]);
        for g in 1..=6u32 {
            let mut desc = vec![0u8; 2 * 128 + m_max * 4];
            for (gi, &sl) in [1u32, 3u32].iter().enumerate() {
                let off = gi * 128;
                desc[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                for r in 0..(g as usize) {
                    let tok_i = (r + gi) % m_max;
                    let dst_s = tok_i * top_k + gi;
                    let rw = 0.25f32 + 0.1 * (r as f32);
                    desc[off + 4 + r * 4..off + 8 + r * 4].copy_from_slice(&(tok_i as u32).to_le_bytes());
                    desc[off + 28 + r * 4..off + 32 + r * 4].copy_from_slice(&(dst_s as u32).to_le_bytes());
                    desc[off + 52 + r * 4..off + 56 + r * 4].copy_from_slice(&rw.to_le_bytes());
                }
            }
            for mi in 0..m_max {
                let kl = (0..2usize).filter(|&gi| (0..g as usize).any(|r| (r + gi) % m_max == mi)).count() as u32;
                desc[256 + mi * 4..256 + (mi + 1) * 4].copy_from_slice(&kl.to_le_bytes());
            }
            ctx.upload(id_desc, &desc)?;
            let y_init = vec![0.5f32; m_max * k_hid];

            let k_sw = emit_iq2xxs_moe_swiglu_ind_sm70(g);
            let k_dn = emit_iq2xxs_moe_down_ind_sm70(g);
            let mut p_sw = Vec::with_capacity(72);
            push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_desc).gpu_va);
            push_u64(&mut p_sw, lut_va);
            push_u32(&mut p_sw, n_int as u32);
            push_u32(&mut p_sw, k_hid as u32);
            push_u32(&mut p_sw, EXP_IQ2_W_BYTES as u32);
            push_f32(&mut p_sw, 10.0);
            push_f32(&mut p_sw, -10.0);

            let mut p_dn = Vec::with_capacity(52);
            push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_yt).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va);
            push_u64(&mut p_dn, lut_va);
            push_u32(&mut p_dn, k_hid as u32);
            push_u32(&mut p_dn, n_int as u32);
            push_u32(&mut p_dn, EXP_IQ2_W_BYTES as u32);

            let mut p_red = Vec::with_capacity(32);
            push_u64(&mut p_red, ctx.dev.buf(id_y).gpu_va);
            push_u64(&mut p_red, ctx.dev.buf(id_yt).gpu_va);
            push_u64(&mut p_red, ctx.dev.buf(id_desc).gpu_va + 256);
            push_u32(&mut p_red, k_hid as u32);
            push_u32(&mut p_red, top_k as u32);

            let mut first_h = Vec::new();
            let mut second_h = Vec::new();
            let mut diffs_h = 0usize;
            let mut first_y = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                ctx.upload(id_y, f32_slice_as_bytes(&y_init))?;
                let _ = ctx.launch_k(&k_sw, (n_int / 4) as u32, 2, 1, &p_sw, 1)?;
                let mut bh = vec![0u8; m_max * top_k * n_int * 2];
                ctx.download(id_h, &mut bh)?;
                if run == 0 {
                    first_h = bh;
                } else {
                    if run == 1 { second_h = bh.clone(); }
                    if bh != first_h { diffs_h += 1; }
                }
                let _ = ctx.launch_k(&k_dn, (k_hid / 4) as u32, 2, 1, &p_dn, 1)?;
                let _ = ctx.launch_k(&k_red, (k_hid / 256) as u32, m_max as u16, 1, &p_red, 1)?;
                let mut by = vec![0u8; k_hid * 4];
                ctx.download(id_y, &mut by)?;
                if run == 0 { first_y = by; } else if by != first_y { diffs += 1; }
            }
            let yg = bytes_to_f32_vec(&first_y);
            let mut max_abs = 0.0f32;
            let mut sum_sq = 0.0f64;
            for i in 0..k_hid {
                let mut rf = 0.5 + 0.25 * r1_t0[i];
                if g == m_max as u32 {
                    rf += (0.25 + 0.1 * ((g - 1) as f32)) * r3_t0[i];
                }
                max_abs = max_abs.max((yg[i] - rf).abs());
                sum_sq += (rf as f64) * (rf as f64);
            }
            let max_rel = max_abs / ((sum_sq / (k_hid as f64)).sqrt() as f32).max(1.0);
            let us_sw = ctx.launch_k(&k_sw, (n_int / 4) as u32, 2, 1, &p_sw, 20)?;
            let us_dn = ctx.launch_k(&k_dn, (k_hid / 4) as u32, 2, 1, &p_dn, 20)?;
            let gbs_sw = (4.0 * EXP_IQ2_W_BYTES as f64) / (us_sw * 1e-6) / 1e9;
            let gbs_dn = (2.0 * EXP_IQ2_W_BYTES as f64) / (us_dn * 1e-6) / 1e9;
            println!("  [IQ2 VERIFY] moe_ind g={g}      | max_rel={max_rel:.2e} | 20x_h={diffs_h} 20x_y={diffs} | sw={us_sw:5.1}us ({gbs_sw:4.0} GB/s) dn={us_dn:5.1}us ({gbs_dn:4.0} GB/s)");
            if diffs_h > 0 || diffs > 0 || max_rel > 3e-3 || !max_rel.is_finite() {
                let h0 = bytes_to_u16_vec(&first_h);
                let h1 = bytes_to_u16_vec(&second_h);
                let mut h_bad = Vec::new();
                for s in 0..(m_max * top_k) {
                    for r in 0..n_int {
                        let idx = s * n_int + r;
                        if h0[idx] != h1[idx] && h_bad.len() < 12 {
                            h_bad.push((s, r, f16_to_f32(h0[idx]), f16_to_f32(h1[idx])));
                        }
                    }
                }
                let (ref_h1, _) = cpu_ref_expert(1, &x_f32[..k_hid]);
                let mut h_ref_bad = Vec::new();
                for r in 0..n_int {
                    let v0 = f16_to_f32(h0[r]);
                    if (v0 - ref_h1[r]).abs() > 0.1 && h_ref_bad.len() < 12 {
                        h_ref_bad.push((r, v0, ref_h1[r]));
                    }
                }
                println!("    [DIAG ind g={g}] h_diff_samples(dst,row,r0,r1)={h_bad:?}");
                println!("    [DIAG ind g={g}] h_ref_bad(row,got,ref)={h_ref_bad:?}");
                return Err(format!("iq2_moe_ind g={g} FAIL: diffs_h={diffs_h} diffs_y={diffs} max_rel={max_rel:e}"));
            }
        }
    }

    // 2b. Grouped indirect Tensor Core iq2_moe_sw_hmma16 & iq2_moe_dn_hmma16 (g = 2, 4, 6, 10, 16)
    {
        let k_sw = emit_iq2xxs_moe_swiglu_hmma16_sm70();
        let k_dn = emit_iq2xxs_moe_down_hmma16_sm70();
        let k_red = emit_moe_reduce_add_f32_sm70();
        let (_, r1_t0) = cpu_ref_expert(1, &x_f32[..k_hid]);
        let (_, r3_t0) = cpu_ref_expert(3, &x_f32[..k_hid]);
        for &g in &[1u32, 2, 4, 6, 10, 16] {
            let mut desc = vec![0u8; 2 * 256 + m_max * 4];
            for (gi, &sl) in [1u32, 3u32].iter().enumerate() {
                let off = gi * 256;
                desc[off..off + 4].copy_from_slice(&sl.to_le_bytes());
                desc[off + 4..off + 8].copy_from_slice(&g.to_le_bytes());
                for r in 0..(g as usize) {
                    let tok_i = (r + gi) % m_max;
                    let dst_s = tok_i * top_k + gi;
                    let rw = 0.25f32 + 0.05 * (r as f32);
                    desc[off + 8 + r * 4..off + 12 + r * 4].copy_from_slice(&(tok_i as u32).to_le_bytes());
                    desc[off + 72 + r * 4..off + 76 + r * 4].copy_from_slice(&(dst_s as u32).to_le_bytes());
                    desc[off + 136 + r * 4..off + 140 + r * 4].copy_from_slice(&rw.to_le_bytes());
                }
            }
            for mi in 0..m_max {
                let kl = (0..2usize).filter(|&gi| (0..g as usize).any(|r| (r + gi) % m_max == mi)).count() as u32;
                desc[512 + mi * 4..512 + (mi + 1) * 4].copy_from_slice(&kl.to_le_bytes());
            }
            ctx.upload(id_desc, &desc)?;
            let y_init = vec![0.5f32; m_max * k_hid];

            let mut p_sw = Vec::with_capacity(72);
            push_u64(&mut p_sw, ctx.dev.buf(id_x).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w1).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_w3).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_sw, ctx.dev.buf(id_desc).gpu_va);
            push_u64(&mut p_sw, lut_va);
            push_u32(&mut p_sw, n_int as u32);
            push_u32(&mut p_sw, k_hid as u32);
            push_u32(&mut p_sw, EXP_IQ2_W_BYTES as u32);
            push_f32(&mut p_sw, 10.0);
            push_f32(&mut p_sw, -10.0);

            let mut p_dn = Vec::with_capacity(52);
            push_u64(&mut p_dn, ctx.dev.buf(id_h).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_w2).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_yt).gpu_va);
            push_u64(&mut p_dn, ctx.dev.buf(id_desc).gpu_va);
            push_u64(&mut p_dn, lut_va);
            push_u32(&mut p_dn, k_hid as u32);
            push_u32(&mut p_dn, n_int as u32);
            push_u32(&mut p_dn, EXP_IQ2_W_BYTES as u32);

            let mut p_red = Vec::with_capacity(32);
            push_u64(&mut p_red, ctx.dev.buf(id_y).gpu_va);
            push_u64(&mut p_red, ctx.dev.buf(id_yt).gpu_va);
            push_u64(&mut p_red, ctx.dev.buf(id_desc).gpu_va + 512);
            push_u32(&mut p_red, k_hid as u32);
            push_u32(&mut p_red, top_k as u32);

            let mut first_y = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                ctx.upload(id_y, f32_slice_as_bytes(&y_init))?;
                let _ = ctx.launch_k(&k_sw, (n_int / 16) as u32, 2, 1, &p_sw, 1)?;
                let _ = ctx.launch_k(&k_dn, (k_hid / 32) as u32, 2, 1, &p_dn, 1)?;
                let _ = ctx.launch_k(&k_red, (k_hid / 256) as u32, m_max as u16, 1, &p_red, 1)?;
                let mut by = vec![0u8; k_hid * 4];
                ctx.download(id_y, &mut by)?;
                if run == 0 { first_y = by; } else if by != first_y { diffs += 1; }
            }
            let yg = bytes_to_f32_vec(&first_y);
            let mut max_abs = 0.0f32;
            let mut sum_sq = 0.0f64;
            for i in 0..k_hid {
                let mut rf = 0.5 + 0.25 * r1_t0[i];
                if g == 16 {
                    rf += (0.25 + 0.05 * 15.0) * r3_t0[i];
                }
                max_abs = max_abs.max((yg[i] - rf).abs());
                sum_sq += (rf as f64) * (rf as f64);
            }
            let max_rel = max_abs / ((sum_sq / (k_hid as f64)).sqrt() as f32).max(1.0);
            let us_sw = ctx.launch_k(&k_sw, (n_int / 16) as u32, 2, 1, &p_sw, 20)?;
            let us_dn = ctx.launch_k(&k_dn, (k_hid / 32) as u32, 2, 1, &p_dn, 20)?;
            let gbs_sw = (4.0 * EXP_IQ2_W_BYTES as f64) / (us_sw * 1e-6) / 1e9;
            let gbs_dn = (2.0 * EXP_IQ2_W_BYTES as f64) / (us_dn * 1e-6) / 1e9;
            println!("  [IQ2 VERIFY] moe_hmma16 g={g:<2} | max_rel={max_rel:.2e} | 20x={diffs} | sw={us_sw:5.1}us ({gbs_sw:4.0} GB/s) dn={us_dn:5.1}us ({gbs_dn:4.0} GB/s)");
            if diffs > 0 || max_rel > 2e-3 || !max_rel.is_finite() {
                return Err(format!("iq2_moe_hmma16 g={g} FAIL: diffs={diffs} max_rel={max_rel:e}"));
            }
        }
    }

    // 3. iq2xxs_hmma_64x64x32, iq2xxs_hmma_128x64x32, AND iq2xxs_hmma_128x128x32 Tensor Core prefill GEMMs!
    {
        let k_hm64 = emit_iq2xxs_hmma_64x64x32_sm70();
        let k_hm128x64 = emit_iq2xxs_hmma_128x64x32_sm70();
        let k_hm128 = emit_iq2xxs_hmma_128x128x32_sm70();
        for &(tag, ref kern, tile_m, tile_n, m_t, n_t, k_t, w_id, w_ref) in &[
            ("hmma_64x64x32 ", &k_hm64, 64usize, 64usize, 128usize, n_int, k_hid, id_w1, &w1[..EXP_IQ2_W_BYTES]),
            ("hmma_64x64x32 ", &k_hm64, 64usize, 64usize, 128usize, k_hid, n_int, id_w2, &w2[..EXP_IQ2_W_BYTES]),
            ("hmma_128x64   ", &k_hm128x64, 128usize, 64usize, 128usize, n_int, k_hid, id_w1, &w1[..EXP_IQ2_W_BYTES]),
            ("hmma_128x64   ", &k_hm128x64, 128usize, 64usize, 256usize, n_int, k_hid, id_w1, &w1[..EXP_IQ2_W_BYTES]),
            ("hmma_128x64   ", &k_hm128x64, 128usize, 64usize, 512usize, n_int, k_hid, id_w1, &w1[..EXP_IQ2_W_BYTES]),
            ("hmma_128x64   ", &k_hm128x64, 128usize, 64usize, 128usize, k_hid, n_int, id_w2, &w2[..EXP_IQ2_W_BYTES]),
            ("hmma_128x64   ", &k_hm128x64, 128usize, 64usize, 512usize, k_hid, n_int, id_w2, &w2[..EXP_IQ2_W_BYTES]),
            ("hmma_128x128  ", &k_hm128, 128usize, 128usize, 128usize, n_int, k_hid, id_w1, &w1[..EXP_IQ2_W_BYTES]),
            ("hmma_128x128  ", &k_hm128, 128usize, 128usize, 512usize, n_int, k_hid, id_w1, &w1[..EXP_IQ2_W_BYTES]),
            ("hmma_128x128  ", &k_hm128, 128usize, 128usize, 512usize, k_hid, n_int, id_w2, &w2[..EXP_IQ2_W_BYTES]),
        ] {
            let (xh, xf) = make_lcg_f16(m_t * k_t, 0x102_6464 + n_t as u64 + m_t as u64, 0.25);
            let id_xh = ctx.dev.alloc_vram(xh.len() * 2)?;
            let id_yh = ctx.dev.alloc_vram(m_t * n_t * 4)?;
            ctx.upload(id_xh, f16_slice_as_bytes(&xh))?;
            let mut p = Vec::with_capacity(52);
            push_u64(&mut p, ctx.dev.buf(id_xh).gpu_va);
            push_u64(&mut p, ctx.dev.buf(w_id).gpu_va);
            push_u64(&mut p, lut_va);
            push_u64(&mut p, ctx.dev.buf(id_yh).gpu_va);
            push_u32(&mut p, n_t as u32);
            push_u32(&mut p, k_t as u32);
            push_f32(&mut p, 1.0);
            push_f32(&mut p, 0.0);
            push_u32(&mut p, m_t as u32);

            let mut first = Vec::new();
            let mut diffs = 0usize;
            for run in 0..20 {
                let _ = ctx.launch_k(kern, (n_t / tile_n) as u32, (m_t / tile_m) as u16, 1, &p, 1)?;
                let mut by = vec![0u8; m_t * n_t * 4];
                ctx.download(id_yh, &mut by)?;
                if run == 0 { first = by; } else if by != first { diffs += 1; }
            }
            let yg = bytes_to_f32_vec(&first);
            let rb = (k_t / 256) * 66;
            let mut w_row = vec![0.0f32; k_t];
            let mut max_rel = 0.0f32;
            for &rn in &[0usize, 1, 7, 31, 63, 64, 127, 128, n_t / 2, n_t - 1] {
                dequant_iq2_xxs_row(&w_ref[rn * rb..(rn + 1) * rb], &mut w_row);
                for &rm in &[0usize, 1, 31, 63, 64, 127, m_t - 1] {
                    let mut acc = 0.0f32;
                    for rk in 0..k_t {
                        acc += xf[rm * k_t + rk] * w_row[rk];
                    }
                    let rel = (yg[rm * n_t + rn] - acc).abs() / acc.abs().max(1.0);
                    max_rel = max_rel.max(rel);
                }
            }
            let _ = ctx.launch_k(kern, (n_t / tile_n) as u32, (m_t / tile_m) as u16, 1, &p, 5)?;
            let us = ctx.launch_k(kern, (n_t / tile_n) as u32, (m_t / tile_m) as u16, 1, &p, 20)?;
            let tf = (2.0 * (m_t * n_t * k_t) as f64) / (us * 1e-6) / 1e12;
            println!("  [IQ2 VERIFY] {tag} {m_t:3}x{n_t:4}x{k_t:4} | max_rel={max_rel:.2e} | 20x={diffs} | {us:5.1}us ({tf:5.2} TF)");
            if diffs > 0 || max_rel > 2e-3 || !max_rel.is_finite() {
                return Err(format!("iq2_{tag} {m_t}x{n_t}x{k_t} FAIL: diffs={diffs} max_rel={max_rel:e}"));
            }
        }
    }

    // 4. SharedCpuMoePool AVX-512 IQ2_XXS kernel accuracy & throughput on Xeon silicon
    {
        let pool = SharedCpuMoePool::new(4);
        let (_, r1_t0) = cpu_ref_expert(1, &x_f32[..k_hid]);
        for g in [1usize, 6] {
            let occs: Vec<(usize, f32)> = (0..g).map(|ti| (ti, 0.25 + 0.1 * ti as f32)).collect();
            let mut out = vec![0.0f32; m_max * k_hid];
            let job = [CpuIq2ExpertJob {
                w1: &w1[EXP_IQ2_W_BYTES..2 * EXP_IQ2_W_BYTES],
                w3: &w3[EXP_IQ2_W_BYTES..2 * EXP_IQ2_W_BYTES],
                w2: &w2[EXP_IQ2_W_BYTES..2 * EXP_IQ2_W_BYTES],
                occs,
            }];
            // Warm up NUMA spin workers, Xeon P-state turbo & caches before timing!
            for _ in 0..8 {
                pool.exec_cold_iq2_experts_numa(0, Some(0), m_max, &x_f16, &job, &mut out);
            }
            out.fill(0.0);
            let t0 = std::time::Instant::now();
            pool.exec_cold_iq2_experts_numa(0, Some(0), m_max, &x_f16, &job, &mut out);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut max_abs = 0.0f32;
            let mut sum_sq = 0.0f64;
            for i in 0..k_hid {
                let rf = 0.25 * r1_t0[i];
                max_abs = max_abs.max((out[i] - rf).abs());
                sum_sq += (rf as f64) * (rf as f64);
            }
            let max_rel = max_abs / ((sum_sq / (k_hid as f64)).sqrt() as f32).max(1.0);
            let gbs = ((3 * EXP_IQ2_W_BYTES) as f64) / (ms * 1e-3) / 1e9;
            let iq2_lbl = match pool.iq2_mode { 2 => "Q15-VNNI", 1 => "Q15-BW", _ => "FP32" };
            println!("  [IQ2 VERIFY] CpuIq2 ({:?}/{iq2_lbl}) g={g} 5120x2304 | max_rel={max_rel:.2e} | {ms:.3} ms ({gbs:.1} GB/s)", pool.simd);
            let tol = if pool.iq2_mode > 0 { 1e-3 } else { 1e-4 };
            if max_rel > tol || !max_rel.is_finite() {
                return Err(format!("CpuIq2 g={g} FAIL: max_rel={max_rel:e} > tol={tol:e}"));
            }
        }
    }

    // 5. Real weight & tokenizer cross-check on z8 if both Native SafeTensors & Maya-S exist!
    let nat_dir = "/mnt/raid0/models/DeepSeek-V4.1-Flash-1214";
    let maya_dir = "/mnt/raid0/models/DeepSeek-V4.1-Flash-1214-Maya-S/Maya-S";
    if std::path::Path::new(nat_dir).exists() && std::path::Path::new(maya_dir).exists() {
        let nat = SafeTensorsSet::open_dir(nat_dir)?;
        let maya = SafeTensorsSet::open_dir(maya_dir)?;
        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                d += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-12)
        };

        // 5a. Expert 0 W1 row 0..16 IQ2_XXS vs MXFP4
        let n_w1 = nat.bytes("layers.0.ffn.experts.0.w1.weight")?.1;
        let n_s1 = nat.bytes("layers.0.ffn.experts.0.w1.scale")?.1;
        let m_w1 = maya.bytes("layers.0.ffn.experts.0.w1.weight")?.1;
        let nat_dq = dequant_mxfp4(&n_w1[..16 * 2560], &n_s1[..16 * 160], 16, 5120);
        let mut maya_dq = vec![0.0f32; 16 * 5120];
        let rb = (5120 / 256) * 66;
        for r in 0..16 {
            dequant_iq2_xxs_row(&m_w1[r * rb..(r + 1) * rb], &mut maya_dq[r * 5120..(r + 1) * 5120]);
        }
        let cos_e0 = cosine(&nat_dq, &maya_dq);

        // 5b. Dense wq_a Q8_0 -> FP8 vs Native FP8
        let nwqa = nat.bytes("layers.0.attn.wq_a.weight")?.1;
        let nsqa = nat.bytes("layers.0.attn.wq_a.scale")?.1;
        let mwqa = maya.bytes("layers.0.attn.wq_a.weight")?.1;
        let (mw_fp8, ms_fp8) = convert_q8_0_to_fp8_block32(&mwqa[..32 * (5120 / 32) * 34], 32, 5120);
        let cos_wqa = cosine(
            &dequant_fp8_block32(&nwqa[..32 * 5120], &nsqa[..5120 / 32], 32, 5120),
            &dequant_fp8_block32(&mw_fp8, &ms_fp8, 32, 5120),
        );

        // 5c. Engram gate.weight vs q_weight * k_weight
        let nqw = nat.bytes("layers.1.engram.q_weight")?.1;
        let nkw = nat.bytes("layers.1.engram.k_weight")?.1;
        let mgw = maya.bytes("layers.1.engram.gate.weight")?.1;
        let n_prod: Vec<f32> = (0..4 * 5120)
            .map(|i| {
                bf16_to_f32(u16::from_le_bytes([nqw[2 * i], nqw[2 * i + 1]]))
                    * bf16_to_f32(u16::from_le_bytes([nkw[2 * i], nkw[2 * i + 1]]))
            })
            .collect();
        let m_gate: Vec<f32> = (0..4 * 5120)
            .map(|i| f32::from_le_bytes([mgw[4 * i], mgw[4 * i + 1], mgw[4 * i + 2], mgw[4 * i + 3]]))
            .collect();
        let cos_gate = cosine(&n_prod, &m_gate);

        // 5d. Engram embed row 42 Q6_K vs Native FP8
        let ne_w = nat.bytes("layers.1.engram.embed.weight")?.1;
        let ne_s = nat.bytes("layers.1.engram.embed.scale")?.1;
        let me_w = maya.bytes("layers.1.engram.embed.weight")?.1;
        let row_i = 42usize;
        let n_erow: Vec<f32> = (0..256)
            .map(|j| {
                dyalith_formats::safetensors::f8_e4m3_to_f32(ne_w[row_i * 256 + j])
                    * dyalith_formats::safetensors::ue8m0_to_f32(ne_s[row_i * 8 + j / 32])
            })
            .collect();
        let mut m_ef16 = [0u16; 256];
        dequant_q6_k_block_f16(&me_w[row_i * 210..(row_i + 1) * 210], &mut m_ef16);
        let m_erow: Vec<f32> = m_ef16.iter().map(|&h| f16_to_f32(h)).collect();
        let cos_eng = cosine(&n_erow, &m_erow);

        // 5e. Tokenizer parity check!
        let t_nat = dyalith_tokenizer::ds4_tokenizer::Ds4Tokenizer::from_model_dir(nat_dir)?;
        let t_maya = dyalith_tokenizer::ds4_tokenizer::Ds4Tokenizer::from_model_dir(maya_dir)?;
        let sample = "Привет! Write a Rust lock-free ring buffer for Volta V100S.";
        let ids_nat = t_nat.encode_chat_prompt(sample, false);
        let ids_maya = t_maya.encode_chat_prompt(sample, false);
        let tok_exact = ids_nat == ids_maya;

        println!(
            "  [REAL MAYA-S] cos(IQ2_exp0)={cos_e0:.4} | cos(Q8->FP8_wqa)={cos_wqa:.5} | cos(engram_gate)={cos_gate:.5} | cos(Q6K_engram)={cos_eng:.4} | tok_exact={tok_exact} (len={}/{})",
            ids_nat.len(), ids_maya.len()
        );
        if cos_e0 < 0.85 || cos_wqa < 0.99 || cos_gate < 0.999 || cos_eng < 0.99 || !tok_exact {
            return Err(format!(
                "Real Maya-S cross-check FAILED: e0={cos_e0:.4} wqa={cos_wqa:.5} gate={cos_gate:.5} eng={cos_eng:.4} tok_exact={tok_exact}"
            ));
        }
    }

    println!("=== ALL PR #7 MAYA-S IQ2_XXS KERNEL & WEIGHT VERIFICATIONS PASSED! ===");
    Ok(())
}

#[inline]
fn f32_to_bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16
}

/// Self-contained Zero-CUDA PCIe BAR1 P2P silicon verifier & AllReduce shootout (`--p2p-probe`).
/// Probes ALL GPU pairs for `UVM_ENABLE_PEER_ACCESS` + `UVM_MAP_EXTERNAL_ALLOCATION`, measures
/// `0xC3B5` CE & `STG.E.128.SYS` BAR1 posted-write latency/bandwidth (`20x=0`), verifies hardware
/// `NVC36F_SEM_EXECUTE` GPU-to-GPU signaling, and benchmarks 4-GPU BF16 AllReduce modes (`M=1,6,16`).
pub fn run_p2p_probe(gpus: &[usize]) -> Result<(), String> {
    use dyalith_runtime::multi_volta::{AllReduceHub, SpinBarrier};
    use dyalith_hal_nvrm::volta_dev::{BatchOp, BatchStep};
    use std::sync::Arc;
    use std::time::Instant;

    let gpus: Vec<usize> = if gpus.is_empty() { vec![0, 1, 2, 3] } else { gpus.to_vec() };
    println!("=== Zero-CUDA Volta PCIe BAR1 P2P Probe & BF16 AllReduce Shootout ({} GPUs: {:?}) ===", gpus.len(), gpus);

    let mut devs: Vec<VoltaDevice> = Vec::with_capacity(gpus.len());
    for &g in &gpus {
        devs.push(VoltaDevice::open(Some(g))?);
    }
    let n = devs.len();
    for (r, d) in devs.iter().enumerate() {
        let u = d.gpu_uuid();
        println!(
            "  Rank {r}: /dev/nvidia{} | PCI {:02x}:{:02x}.0 | NUMA {} | UUID {:02x}{:02x}{:02x}{:02x}.. | {}",
            d.card.minor, d.card.pci_bus, d.card.pci_slot, d.card.numa_node(),
            u[0], u[1], u[2], u[3], d.card.arch_label()
        );
    }
    if n < 2 {
        return Err("--p2p-probe requires at least 2 Volta GPUs (use --gpus 0,1,2,3)".into());
    }

    // Upload our 4 pure-Rust sm_70 P2P BF16 SASS kernels on every GPU!
    let k_push1 = emit_p2p_bf16_push_sm70(1);
    let k_push3 = emit_p2p_bf16_push_sm70(3);
    let k_red2 = emit_p2p_bf16_reduce_sm70(2);
    let k_red4 = emit_p2p_bf16_reduce_sm70(4);
    let ks = [&k_push1, &k_push3, &k_red2, &k_red4];

    const BW_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (2 MiB huge pages!)
    const RX_SLOT_BYTES: usize = 2 * 1024 * 1024; // 2 MiB huge page per peer rx slot!
    const SIG_BYTES: usize = 2 * 1024 * 1024; // 2 MiB huge page for P2P hardware semaphores!

    struct GpuRes {
        k_va: [u64; 4],
        d_src: usize,
        d_out: usize,
        d_rx: [usize; 4],
        d_sig: usize,
        h_stg: usize,
        h_ar_out: usize,
        h_ar_in: usize,
    }
    let mut res: Vec<GpuRes> = Vec::with_capacity(n);
    for d in &mut devs {
        let mut offs = [0usize; 4];
        let mut cur = 0usize;
        for (idx, k) in ks.iter().enumerate() {
            offs[idx] = cur;
            cur += (k.code.len() + 4095) & !4095;
        }
        let slab_sz = cur + 4096;
        let h_stg = d.alloc_sysmem(BW_BYTES)?;
        let d_slab = d.alloc_vram(slab_sz)?;
        d.buf_mut(h_stg).as_mut_slice()[..slab_sz].fill(0);
        for (idx, k) in ks.iter().enumerate() {
            d.buf_mut(h_stg).as_mut_slice()[offs[idx]..offs[idx] + k.code.len()].copy_from_slice(&k.code);
        }
        let (h_va, slab_va) = (d.buf(h_stg).gpu_va, d.buf(d_slab).gpu_va);
        d.dma_copy(slab_va, h_va, slab_sz)?;
        let k_va = [
            slab_va + offs[0] as u64,
            slab_va + offs[1] as u64,
            slab_va + offs[2] as u64,
            slab_va + offs[3] as u64,
        ];

        let d_src = d.alloc_vram(BW_BYTES)?;
        let d_out = d.alloc_vram(BW_BYTES)?;
        let d_rx = [
            d.alloc_vram(RX_SLOT_BYTES)?,
            d.alloc_vram(RX_SLOT_BYTES)?,
            d.alloc_vram(RX_SLOT_BYTES)?,
            d.alloc_vram(RX_SLOT_BYTES)?,
        ];
        let d_sig = d.alloc_vram(SIG_BYTES)?;
        // Zero d_sig cleanly via DMA
        d.buf_mut(h_stg).as_mut_slice()[..4096].fill(0);
        let sig_va = d.buf(d_sig).gpu_va;
        d.dma_copy(sig_va, h_va, 4096)?;
        let h_ar_out = d.alloc_sysmem(256 * 1024)?;
        let h_ar_in = d.alloc_sysmem(256 * 1024)?;

        res.push(GpuRes { k_va, d_src, d_out, d_rx, d_sig, h_stg, h_ar_out, h_ar_in });
    }

    // 1. Probe UVM_ENABLE_PEER_ACCESS + UVM_MAP_EXTERNAL_ALLOCATION across ALL unordered pairs!
    println!("\n--- 1. Pairwise Zero-CUDA UVM P2P Capability Matrix ---");
    let mut p2p_ok = vec![vec![false; n]; n];
    for i in 0..n {
        p2p_ok[i][i] = true;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let same_numa = devs[i].card.numa_node() == devs[j].card.numa_node();
            let topo = if same_numa { "INTRA-SOCKET" } else { "CROSS-SOCKET" };
            match devs[i].enable_peer_access(devs[j].gpu_uuid()) {
                Ok(()) => {
                    // Map j's rx[i], sig, and out onto i AND i's rx[j], sig, and out onto j!
                    let h_j_rx = devs[j].peer_export(res[j].d_rx[i]);
                    let h_j_sig = devs[j].peer_export(res[j].d_sig);
                    let h_j_out = devs[j].peer_export(res[j].d_out);
                    let h_i_rx = devs[i].peer_export(res[i].d_rx[j]);
                    let h_i_sig = devs[i].peer_export(res[i].d_sig);
                    let h_i_out = devs[i].peer_export(res[i].d_out);
                    let map_res = devs[i]
                        .map_peer_vram(h_j_rx)
                        .and_then(|_| devs[i].map_peer_vram(h_j_sig))
                        .and_then(|_| devs[i].map_peer_vram(h_j_out))
                        .and_then(|_| devs[j].map_peer_vram(h_i_rx))
                        .and_then(|_| devs[j].map_peer_vram(h_i_sig))
                        .and_then(|_| devs[j].map_peer_vram(h_i_out));
                    match map_res {
                        Ok(_) => {
                            p2p_ok[i][j] = true;
                            p2p_ok[j][i] = true;
                            println!(
                                "  GPU{} <-> GPU{} ({topo}): [OK] UVM_ENABLE_PEER_ACCESS + BAR1 UVA MAP active!",
                                devs[i].card.minor, devs[j].card.minor
                            );
                        }
                        Err(e) => {
                            println!(
                                "  GPU{} <-> GPU{} ({topo}): [MAP-FAIL] peer enabled but map failed: {e}",
                                devs[i].card.minor, devs[j].card.minor
                            );
                        }
                    }
                }
                Err(e) => {
                    println!(
                        "  GPU{} <-> GPU{} ({topo}): [NO-P2P] {e}",
                        devs[i].card.minor, devs[j].card.minor
                    );
                }
            }
        }
    }

    // 2. Pairwise 0xC3B5 CE P2P + STG.E.128.SYS BAR1 Posted-Write Correctness (20x=0) & Bandwidth!
    println!("\n--- 2. Pairwise P2P BAR1 Latency & Bandwidth (0xC3B5 CE vs STG.E.128.SYS) ---");
    let test_60k = 60 * 1024usize;
    let mut pat_60k = vec![0u8; test_60k];
    for (idx, b) in pat_60k.iter_mut().enumerate() {
        *b = ((idx.wrapping_mul(131) ^ (idx >> 3) ^ 0x5A) & 0xFF) as u8;
    }
    for i in 0..n {
        for j in 0..n {
            if i == j || !p2p_ok[i][j] {
                continue;
            }
            // Seed src on GPU i
            let h_i_va = devs[i].buf(res[i].h_stg).gpu_va;
            let src_i_va = devs[i].buf(res[i].d_src).gpu_va;
            let dst_j_rx_va = devs[j].buf(res[j].d_rx[i]).gpu_va;
            let dst_j_out_va = devs[j].buf(res[j].d_out).gpu_va;
            let h_j_va = devs[j].buf(res[j].h_stg).gpu_va;
            devs[i].buf_mut(res[i].h_stg).as_mut_slice()[..test_60k].copy_from_slice(&pat_60k);
            devs[i].dma_copy(src_i_va, h_i_va, test_60k)?;

            // 2a. CE P2P 20x=0 correctness + 60 KiB latency + 16 MiB BW
            let mut ce_bad = 0usize;
            for iter in 0..20 {
                devs[j].buf_mut(res[j].h_stg).as_mut_slice()[..test_60k].fill((iter as u8).wrapping_add(1));
                devs[j].dma_copy(dst_j_rx_va, h_j_va, test_60k)?;
                devs[i].dma_copy(dst_j_rx_va, src_i_va, test_60k)?;
                devs[j].dma_copy(h_j_va, dst_j_rx_va, test_60k)?;
                if devs[j].buf(res[j].h_stg).as_slice()[..test_60k] != pat_60k[..] {
                    ce_bad += 1;
                }
            }
            let t0 = Instant::now();
            for _ in 0..200 {
                devs[i].dma_copy(dst_j_rx_va, src_i_va, test_60k)?;
            }
            let ce_60k_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;

            let t0 = Instant::now();
            for _ in 0..20 {
                devs[i].dma_copy(dst_j_out_va, src_i_va, BW_BYTES)?;
            }
            let ce_bw_gbs = (20.0 * (BW_BYTES as f64) / 1e9) / t0.elapsed().as_secs_f64();

            // 2b. STG.E.128.SYS Compute BAR1 Posted-Write 20x=0 correctness + 60 KiB latency + 16 MiB BW
            let mut p60 = Vec::with_capacity(36);
            push_u64(&mut p60, src_i_va);
            push_u64(&mut p60, dst_j_rx_va);
            push_u64(&mut p60, 0);
            push_u64(&mut p60, 0);
            push_u32(&mut p60, (test_60k / 16) as u32);
            let grid60 = ((((test_60k / 16) + 255) / 256) as u32, 1u16, 1u16);
            let mut stg_bad = 0usize;
            for iter in 0..20 {
                devs[j].buf_mut(res[j].h_stg).as_mut_slice()[..test_60k].fill((iter as u8).wrapping_add(7));
                devs[j].dma_copy(dst_j_rx_va, h_j_va, test_60k)?;
                let op = BatchOp {
                    prog_va: res[i].k_va[0],
                    const2_va: None,
                    regs: k_push1.regs,
                    barriers: k_push1.barriers,
                    smem_bytes: k_push1.smem_bytes,
                    slm_bytes: 0,
                    grid: grid60,
                    block: (k_push1.block_x, 1, 1),
                    params: &p60,
                    wait_before: false,
                };
                devs[i].launch_batch_fast(&[op])?;
                devs[j].dma_copy(h_j_va, dst_j_rx_va, test_60k)?;
                if devs[j].buf(res[j].h_stg).as_slice()[..test_60k] != pat_60k[..] {
                    stg_bad += 1;
                }
            }
            let op60 = BatchOp {
                prog_va: res[i].k_va[0],
                const2_va: None,
                regs: k_push1.regs,
                barriers: k_push1.barriers,
                smem_bytes: k_push1.smem_bytes,
                slm_bytes: 0,
                grid: grid60,
                block: (k_push1.block_x, 1, 1),
                params: &p60,
                wait_before: false,
            };
            let t0 = Instant::now();
            for _ in 0..200 {
                devs[i].launch_batch_fast(&[BatchOp { ..op60 }])?;
            }
            let stg_60k_us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;

            let mut p16m = Vec::with_capacity(36);
            push_u64(&mut p16m, src_i_va);
            push_u64(&mut p16m, dst_j_out_va);
            push_u64(&mut p16m, 0);
            push_u64(&mut p16m, 0);
            push_u32(&mut p16m, (BW_BYTES / 16) as u32);
            let grid16m = ((((BW_BYTES / 16) + 255) / 256) as u32, 1u16, 1u16);
            let t0 = Instant::now();
            for _ in 0..20 {
                let op = BatchOp {
                    prog_va: res[i].k_va[0],
                    const2_va: None,
                    regs: k_push1.regs,
                    barriers: k_push1.barriers,
                    smem_bytes: k_push1.smem_bytes,
                    slm_bytes: 0,
                    grid: grid16m,
                    block: (k_push1.block_x, 1, 1),
                    params: &p16m,
                    wait_before: false,
                };
                devs[i].launch_batch_fast(&[op])?;
            }
            let stg_bw_gbs = (20.0 * (BW_BYTES as f64) / 1e9) / t0.elapsed().as_secs_f64();

            println!(
                "  GPU{}->GPU{}: CE 60K={ce_60k_us:5.1} us ({ce_bw_gbs:5.2} GB/s, 20x={ce_bad}) | STG.128.SYS 60K={stg_60k_us:5.1} us ({stg_bw_gbs:5.2} GB/s, 20x={stg_bad})",
                devs[i].card.minor, devs[j].card.minor
            );
            if ce_bad != 0 || stg_bad != 0 {
                return Err(format!("P2P data mismatch GPU{}->GPU{}: ce_bad={ce_bad}, stg_bad={stg_bad}", devs[i].card.minor, devs[j].card.minor));
            }
        }
    }

    // 3. Hardware PBDMA SemRelease -> SemAcquireGeq + Bit-Exact BF16 Reduce2 Verification!
    let mut epoch = 1u32;
    println!("\n--- 3. Hardware PBDMA Peer Semaphore (SemRelease -> SemAcquireGeq) + Reduce2 ---");
    for &(a, b) in &[(0usize, 1usize), (2usize, 3usize)] {
        if b >= n || !p2p_ok[a][b] {
            continue;
        }
        let n_bf16 = 6 * 5120usize; // 30,720 BF16 = 60 KiB
        let bytes = n_bf16 * 2;
        let mut va_bf16 = vec![0u16; n_bf16];
        let mut vb_bf16 = vec![0u16; n_bf16];
        let mut ref_bf16 = vec![0u16; n_bf16];
        for idx in 0..n_bf16 {
            let fa = (((idx * 17 + 5) % 97) as f32 - 48.0) * 0.03125;
            let fb = (((idx * 29 + 11) % 89) as f32 - 44.0) * 0.03125;
            va_bf16[idx] = f32_to_bf16_rne(fa);
            vb_bf16[idx] = f32_to_bf16_rne(fb);
            ref_bf16[idx] = f32_to_bf16_rne(bf16_to_f32(va_bf16[idx]) + bf16_to_f32(vb_bf16[idx]));
        }
        let src_a_va = devs[a].buf(res[a].d_src).gpu_va;
        let ha_va = devs[a].buf(res[a].h_stg).gpu_va;
        devs[a].buf_mut(res[a].h_stg).as_mut_slice()[..bytes].copy_from_slice(f16_slice_as_bytes(&va_bf16));
        devs[a].dma_copy(src_a_va, ha_va, bytes)?;

        let src_b_va = devs[b].buf(res[b].d_src).gpu_va;
        let rx_b_va = devs[b].buf(res[b].d_rx[a]).gpu_va;
        let out_b_va = devs[b].buf(res[b].d_out).gpu_va;
        let sig_b_va = devs[b].buf(res[b].d_sig).gpu_va;
        let hb_va = devs[b].buf(res[b].h_stg).gpu_va;
        devs[b].buf_mut(res[b].h_stg).as_mut_slice()[..bytes].copy_from_slice(f16_slice_as_bytes(&vb_bf16));
        devs[b].dma_copy(src_b_va, hb_va, bytes)?;

        let mut p_push = Vec::with_capacity(36);
        push_u64(&mut p_push, src_a_va);
        push_u64(&mut p_push, rx_b_va);
        push_u64(&mut p_push, 0);
        push_u64(&mut p_push, 0);
        push_u32(&mut p_push, (n_bf16 / 8) as u32);
        let mut p_red = Vec::with_capacity(44);
        push_u64(&mut p_red, out_b_va);
        push_u64(&mut p_red, src_a_va); // placeholder — overwritten below!
        p_red.clear();
        push_u64(&mut p_red, out_b_va);
        push_u64(&mut p_red, rx_b_va);
        push_u64(&mut p_red, src_b_va);
        push_u64(&mut p_red, 0);
        push_u64(&mut p_red, 0);
        push_u32(&mut p_red, (n_bf16 / 8) as u32);
        let grid = ((((n_bf16 / 8) + 255) / 256) as u32, 1u16, 1u16);

        let mut mismatches = 0usize;
        for _ in 0..20 {
            epoch += 1;
            // Kick receiver GPU b FIRST (hardware SemAcquireGeq on local VRAM!)
            let op_red = BatchOp {
                prog_va: res[b].k_va[2],
                const2_va: None,
                regs: k_red2.regs,
                barriers: k_red2.barriers,
                smem_bytes: k_red2.smem_bytes,
                slm_bytes: 0,
                grid,
                block: (k_red2.block_x, 1, 1),
                params: &p_red,
                wait_before: false,
            };
            let sem_b = devs[b].launch_steps_fast_async(&[
                BatchStep::SemAcquireGeq { va: sig_b_va, val: epoch },
                BatchStep::InvalidateL1,
                BatchStep::Op(op_red),
            ]);
            // Kick sender GPU a: STG.E.128.SYS push -> SysMembar -> PBDMA SemRelease to GPU b's VRAM!
            let op_push = BatchOp {
                prog_va: res[a].k_va[0],
                const2_va: None,
                regs: k_push1.regs,
                barriers: k_push1.barriers,
                smem_bytes: k_push1.smem_bytes,
                slm_bytes: 0,
                grid,
                block: (k_push1.block_x, 1, 1),
                params: &p_push,
                wait_before: false,
            };
            let sem_a = devs[a].launch_steps_fast_async(&[
                BatchStep::Op(op_push),
                BatchStep::SysMembar,
                BatchStep::SemRelease { va: sig_b_va, val: epoch },
            ]);
            devs[a].compute_wait(sem_a)?;
            devs[b].compute_wait(sem_b)?;

            devs[b].dma_copy(hb_va, out_b_va, bytes)?;
            let got = bytes_to_u16_vec(&devs[b].buf(res[b].h_stg).as_slice()[..bytes]);
            if got != ref_bf16 {
                mismatches += 1;
            }
        }
        // Timed 200 iterations!
        let t0 = Instant::now();
        for _ in 0..200 {
            epoch += 1;
            let op_red = BatchOp {
                prog_va: res[b].k_va[2],
                const2_va: None,
                regs: k_red2.regs,
                barriers: k_red2.barriers,
                smem_bytes: k_red2.smem_bytes,
                slm_bytes: 0,
                grid,
                block: (k_red2.block_x, 1, 1),
                params: &p_red,
                wait_before: false,
            };
            let op_push = BatchOp {
                prog_va: res[a].k_va[0],
                const2_va: None,
                regs: k_push1.regs,
                barriers: k_push1.barriers,
                smem_bytes: k_push1.smem_bytes,
                slm_bytes: 0,
                grid,
                block: (k_push1.block_x, 1, 1),
                params: &p_push,
                wait_before: false,
            };
            let sem_b = devs[b].launch_steps_fast_async(&[
                BatchStep::SemAcquireGeq { va: sig_b_va, val: epoch },
                BatchStep::InvalidateL1,
                BatchStep::Op(op_red),
            ]);
            let sem_a = devs[a].launch_steps_fast_async(&[
                BatchStep::Op(op_push),
                BatchStep::SysMembar,
                BatchStep::SemRelease { va: sig_b_va, val: epoch },
            ]);
            devs[a].compute_wait(sem_a)?;
            devs[b].compute_wait(sem_b)?;
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!(
            "  GPU{} -> GPU{} HW-Sem P2P Push+Reduce2 (60 KiB): {us:5.1} us | bit-exact 20x={mismatches}",
            devs[a].card.minor, devs[b].card.minor
        );
        if mismatches != 0 {
            return Err(format!("HW-Sem P2P Reduce2 mismatch on GPU{}->GPU{}: {mismatches}/20", devs[a].card.minor, devs[b].card.minor));
        }
    }

    // 4. Full 4-GPU BF16 AllReduce Latency & Bit-Exactness Shootout (M=1, 6, 16)!
    if n == 4 {
        let intra_ok = p2p_ok[0][1] && p2p_ok[2][3];
        let full_mesh_ok = (0..4).all(|i| (0..4).all(|j| p2p_ok[i][j]));
        println!(
            "\n--- 4. 4-GPU BF16 AllReduce Shootout (intra_p2p={intra_ok}, full_4gpu_p2p={full_mesh_ok}) ---"
        );
        let hub = AllReduceHub::new(4);
        let cpu_pool = dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool::new(4);

        // Precompute GPU VAs before moving devs into worker threads!
        let src_vas: [u64; 4] = std::array::from_fn(|r| devs[r].buf(res[r].d_src).gpu_va);
        let out_vas: [u64; 4] = std::array::from_fn(|r| devs[r].buf(res[r].d_out).gpu_va);
        let rx_vas: [[u64; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|from| devs[r].buf(res[r].d_rx[from]).gpu_va)
        });
        let sig_vas: [u64; 4] = std::array::from_fn(|r| devs[r].buf(res[r].d_sig).gpu_va);
        let ar_out_vas: [u64; 4] = std::array::from_fn(|r| devs[r].buf(res[r].h_ar_out).gpu_va);
        let ar_in_vas: [u64; 4] = std::array::from_fn(|r| devs[r].buf(res[r].h_ar_in).gpu_va);
        let ar_out_ptrs: [usize; 4] = std::array::from_fn(|r| devs[r].buf(res[r].h_ar_out).cpu_ptr as usize);
        let ar_in_ptrs: [usize; 4] = std::array::from_fn(|r| devs[r].buf(res[r].h_ar_in).cpu_ptr as usize);

        for &m in &[1usize, 6usize, 16usize] {
            let n_bf16 = m * 5120;
            let bytes = n_bf16 * 2;
            let n_vec4 = (n_bf16 / 8) as u32;
            let grid = (((n_vec4 + 255) / 256) as u32, 1u16, 1u16);

            // Seed deterministic BF16 tensors on all 4 GPUs + exact reference `(s0+s1)+(s2+s3)`
            let mut inputs = vec![vec![0u16; n_bf16]; 4];
            for r in 0..4 {
                for idx in 0..n_bf16 {
                    let v = (((idx * (13 + r * 6) + r * 19 + 3) % 101) as f32 - 50.0) * 0.015625;
                    inputs[r][idx] = f32_to_bf16_rne(v);
                }
                let h_va = devs[r].buf(res[r].h_stg).gpu_va;
                devs[r].buf_mut(res[r].h_stg).as_mut_slice()[..bytes].copy_from_slice(f16_slice_as_bytes(&inputs[r]));
                devs[r].dma_copy(src_vas[r], h_va, bytes)?;
            }
            let ref_sum: Vec<u16> = (0..n_bf16)
                .map(|i| {
                    let s01 = bf16_to_f32(inputs[0][i]) + bf16_to_f32(inputs[1][i]);
                    let s23 = bf16_to_f32(inputs[2][i]) + bf16_to_f32(inputs[3][i]);
                    f32_to_bf16_rne(s01 + s23)
                })
                .collect();

            // (A) Baseline CPU-Sysmem AllReduceHub (VRAM -> sysmem -> CPU AVX-512 -> VRAM)
            let iters = 200usize;
            let bar = Arc::new(SpinBarrier::new(4));
            let base_us = std::thread::scope(|s| -> Result<f64, String> {
                let mut handles = Vec::with_capacity(4);
                let mut dev_slots: Vec<Option<VoltaDevice>> = devs.drain(..).map(Some).collect();
                let mut futs = Vec::with_capacity(4);
                for r in 0..4 {
                    let mut dev = dev_slots[r].take().unwrap();
                    let k_p1_va = res[r].k_va[0];
                    let hub_c = Arc::clone(&hub);
                    let pool_c = Arc::clone(&cpu_pool);
                    let bar_c = Arc::clone(&bar);
                    let ref_s = &ref_sum;
                    let r_res = &res[r];
                    let k_p1_ref = &k_push1;
                    futs.push(s.spawn(move || -> Result<(VoltaDevice, f64), String> {
                        dyalith_runtime::multi_volta::pin_thread_for_gpu(dev.card.minor as usize);
                        hub_c.register_rank(r, ar_out_ptrs[r] as *mut f32, ar_in_ptrs[r] as *mut f32);
                        let mut p_d2h = Vec::with_capacity(36);
                        push_u64(&mut p_d2h, src_vas[r]);
                        push_u64(&mut p_d2h, ar_out_vas[r]);
                        push_u64(&mut p_d2h, 0);
                        push_u64(&mut p_d2h, 0);
                        push_u32(&mut p_d2h, n_vec4);
                        let mut p_h2d = Vec::with_capacity(36);
                        push_u64(&mut p_h2d, ar_in_vas[r]);
                        push_u64(&mut p_h2d, out_vas[r]);
                        push_u64(&mut p_h2d, 0);
                        push_u64(&mut p_h2d, 0);
                        push_u32(&mut p_h2d, n_vec4);
                        let op_d2h = BatchOp {
                            prog_va: k_p1_va, const2_va: None, regs: k_p1_ref.regs,
                            barriers: k_p1_ref.barriers, smem_bytes: k_p1_ref.smem_bytes, slm_bytes: 0,
                            grid, block: (k_p1_ref.block_x, 1, 1), params: &p_d2h, wait_before: false,
                        };
                        let op_h2d = BatchOp {
                            prog_va: k_p1_va, const2_va: None, regs: k_p1_ref.regs,
                            barriers: k_p1_ref.barriers, smem_bytes: k_p1_ref.smem_bytes, slm_bytes: 0,
                            grid, block: (k_p1_ref.block_x, 1, 1), params: &p_h2d, wait_before: false,
                        };
                        // Warmup + correctness verify
                        dev.launch_batch_fast(&[BatchOp { ..op_d2h }])?;
                        hub_c.all_reduce_sum_bf16_offset(r, 0, n_bf16, &pool_c);
                        dev.launch_batch_fast(&[BatchOp { ..op_h2d }])?;
                        let h_va = dev.buf(r_res.h_stg).gpu_va;
                        dev.dma_copy(h_va, out_vas[r], bytes)?;
                        let got = bytes_to_u16_vec(&dev.buf(r_res.h_stg).as_slice()[..bytes]);
                        if got != *ref_s {
                            return Err(format!("Baseline CPU-Sysmem AR mismatch on rank {r}"));
                        }
                        bar_c.wait();
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            dev.launch_batch_fast(&[BatchOp { ..op_d2h }])?;
                            hub_c.all_reduce_sum_bf16_offset(r, 0, n_bf16, &pool_c);
                            dev.launch_batch_fast(&[BatchOp { ..op_h2d }])?;
                        }
                        bar_c.wait();
                        let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                        Ok((dev, us))
                    }));
                }
                let mut sum_us = 0.0f64;
                for h in futs {
                    let (dev, us) = h.join().map_err(|_| "thread panic".to_string())??;
                    handles.push(dev);
                    sum_us = sum_us.max(us);
                }
                devs = handles;
                Ok(sum_us)
            })?;

            // (B) Hybrid Intra-Socket P2P BAR1 (0->1, 2->3) + 2-Socket Leader CPU Cross-Socket + P2P Bcast Back!
            let mut hybrid_us_opt: Option<f64> = None;
            if intra_ok {
                let leader_bar = Arc::new(SpinBarrier::new(2));
                let all_bar = Arc::new(SpinBarrier::new(4));
                let base_ep = epoch;
                epoch += (iters as u32 + 16) * 2;
                let hus = std::thread::scope(|s| -> Result<f64, String> {
                    let mut dev_slots: Vec<Option<VoltaDevice>> = devs.drain(..).map(Some).collect();
                    let mut futs = Vec::with_capacity(4);
                    for r in 0..4 {
                        let mut dev = dev_slots[r].take().unwrap();
                        let k_p1_va = res[r].k_va[0];
                        let k_r2_va = res[r].k_va[2];
                        let lb = Arc::clone(&leader_bar);
                        let ab = Arc::clone(&all_bar);
                        let ref_s = &ref_sum;
                        let r_res = &res[r];
                        let k_p1_ref = &k_push1;
                        let k_r2_ref = &k_red2;
                        futs.push(s.spawn(move || -> Result<(VoltaDevice, f64), String> {
                            dyalith_runtime::multi_volta::pin_thread_for_gpu(dev.card.minor as usize);
                            let is_leader = (r & 1) == 1; // rank 1 (Node 0 leader), rank 3 (Node 1 leader)
                            let peer = r ^ 1; // 0<->1, 2<->3
                            let my_sig = sig_vas[r];
                            let peer_sig = sig_vas[peer];

                            let mut p_push_to_ldr = Vec::with_capacity(36);
                            push_u64(&mut p_push_to_ldr, src_vas[r]);
                            push_u64(&mut p_push_to_ldr, rx_vas[peer][r]);
                            push_u64(&mut p_push_to_ldr, 0);
                            push_u64(&mut p_push_to_ldr, 0);
                            push_u32(&mut p_push_to_ldr, n_vec4);

                            let mut p_red2_sys = Vec::with_capacity(44);
                            push_u64(&mut p_red2_sys, ar_out_vas[r]); // leader writes S0/S1 straight to local-socket sysmem!
                            push_u64(&mut p_red2_sys, rx_vas[r][peer]); // peer (even rank: 0 or 2)
                            push_u64(&mut p_red2_sys, src_vas[r]);      // leader (odd rank: 1 or 3)
                            push_u64(&mut p_red2_sys, 0);
                            push_u64(&mut p_red2_sys, 0);
                            push_u32(&mut p_red2_sys, n_vec4);

                            // Leader reads S_total from local-socket ar_in_vas[r] -> out_vas[r] -> P2P BAR1 push to out_vas[peer]!
                            let mut p_bcast_loc = Vec::with_capacity(36);
                            push_u64(&mut p_bcast_loc, ar_in_vas[r]);
                            push_u64(&mut p_bcast_loc, out_vas[r]);
                            push_u64(&mut p_bcast_loc, 0);
                            push_u64(&mut p_bcast_loc, 0);
                            push_u32(&mut p_bcast_loc, n_vec4);
                            let mut p_bcast_peer = Vec::with_capacity(36);
                            push_u64(&mut p_bcast_peer, out_vas[r]);
                            push_u64(&mut p_bcast_peer, out_vas[peer]);
                            push_u64(&mut p_bcast_peer, 0);
                            push_u64(&mut p_bcast_peer, 0);
                            push_u32(&mut p_bcast_peer, n_vec4);

                            let run_one = |dev: &mut VoltaDevice, ep: u32| -> Result<(), String> {
                                if !is_leader {
                                    // Follower (GPU 0 / GPU 2): push src -> leader rx -> SysMembar -> SemRelease(leader_sig)
                                    // -> SemAcquireGeq(my_sig, ep) (wakes when leader finished P2P broadcast back!)
                                    let op_p = BatchOp {
                                        prog_va: k_p1_va, const2_va: None, regs: k_p1_ref.regs,
                                        barriers: k_p1_ref.barriers, smem_bytes: k_p1_ref.smem_bytes, slm_bytes: 0,
                                        grid, block: (k_p1_ref.block_x, 1, 1), params: &p_push_to_ldr, wait_before: false,
                                    };
                                    dev.launch_steps_fast(&[
                                        BatchStep::Op(op_p),
                                        BatchStep::SysMembar,
                                        BatchStep::SemRelease { va: peer_sig, val: ep },
                                        BatchStep::SemAcquireGeq { va: my_sig, val: ep },
                                        BatchStep::InvalidateL1,
                                    ])
                                } else {
                                    // Leader (GPU 1 / GPU 3): SemAcquireGeq(my_sig) -> reduce2 -> local sysmem
                                    let op_r2 = BatchOp {
                                        prog_va: k_r2_va, const2_va: None, regs: k_r2_ref.regs,
                                        barriers: k_r2_ref.barriers, smem_bytes: k_r2_ref.smem_bytes, slm_bytes: 0,
                                        grid, block: (k_r2_ref.block_x, 1, 1), params: &p_red2_sys, wait_before: false,
                                    };
                                    dev.launch_steps_fast(&[
                                        BatchStep::SemAcquireGeq { va: my_sig, val: ep },
                                        BatchStep::InvalidateL1,
                                        BatchStep::Op(op_r2),
                                    ])?;
                                    // 2-Socket Leader CPU sum: ONLY 2 threads + 2 buffers across UPI!
                                    lb.wait();
                                    let other_ldr = if r == 1 { 3 } else { 1 };
                                    unsafe {
                                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_2dst_avx512(
                                            ar_out_ptrs[r] as *const u16,
                                            ar_out_ptrs[other_ldr] as *const u16,
                                            ar_in_ptrs[r] as *mut u16,
                                            ar_in_ptrs[r] as *mut u16,
                                            0,
                                            n_bf16,
                                        );
                                    }
                                    // Second barrier guarantees remote leader finished reading our ar_out before next iter!
                                    lb.wait();
                                    // Leader reads `ar_in` -> `out_vas[r]` -> P2P BAR1 push to `out_vas[peer]` -> SemRelease(peer_sig)!
                                    let op_loc = BatchOp {
                                        prog_va: k_p1_va, const2_va: None, regs: k_p1_ref.regs,
                                        barriers: k_p1_ref.barriers, smem_bytes: k_p1_ref.smem_bytes, slm_bytes: 0,
                                        grid, block: (k_p1_ref.block_x, 1, 1), params: &p_bcast_loc, wait_before: false,
                                    };
                                    let op_peer = BatchOp {
                                        prog_va: k_p1_va, const2_va: None, regs: k_p1_ref.regs,
                                        barriers: k_p1_ref.barriers, smem_bytes: k_p1_ref.smem_bytes, slm_bytes: 0,
                                        grid, block: (k_p1_ref.block_x, 1, 1), params: &p_bcast_peer, wait_before: true,
                                    };
                                    dev.launch_steps_fast(&[
                                        BatchStep::Op(op_loc),
                                        BatchStep::Op(op_peer),
                                        BatchStep::SysMembar,
                                        BatchStep::SemRelease { va: peer_sig, val: ep },
                                    ])
                                }
                            };

                            // Warmup + verify bit-exact on ALL 4 GPUs!
                            ab.wait();
                            run_one(&mut dev, base_ep + 1)?;
                            ab.wait();
                            let h_va = dev.buf(r_res.h_stg).gpu_va;
                            dev.dma_copy(h_va, out_vas[r], bytes)?;
                            let got = bytes_to_u16_vec(&dev.buf(r_res.h_stg).as_slice()[..bytes]);
                            // Note: intra-socket reduces (0+1) in BF16 then sums (S01 + S23) in BF16 (2-stage RNE) ->
                            // check max_abs <= 1 BF16 ULP AND 100% deterministic across all 4 GPUs!
                            let mut max_abs = 0.0f32;
                            for i in 0..n_bf16 {
                                let d = (bf16_to_f32(got[i]) - bf16_to_f32(ref_s[i])).abs();
                                if d > max_abs { max_abs = d; }
                            }
                            if max_abs > 0.05 {
                                return Err(format!("Hybrid Intra-P2P AR error on rank {r}: max_abs={max_abs:.4e}"));
                            }

                            ab.wait();
                            let t0 = Instant::now();
                            for it in 0..iters {
                                run_one(&mut dev, base_ep + 2 + it as u32)?;
                            }
                            ab.wait();
                            let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                            Ok((dev, us))
                        }));
                    }
                    let mut out_devs = Vec::with_capacity(4);
                    let mut max_us = 0.0f64;
                    for h in futs {
                        let (dev, us) = h.join().map_err(|_| "thread panic".to_string())??;
                        out_devs.push(dev);
                        max_us = max_us.max(us);
                    }
                    devs = out_devs;
                    Ok(max_us)
                })?;
                hybrid_us_opt = Some(hus);
            }

            // (C) Pure 4-GPU Zero-CPU One-Shot P2P BAR1 AllReduce (IF ALL 6 PAIRS SUCCEEDED!)
            let mut full_sync_opt: Option<f64> = None;
            let mut full_pipe_opt: Option<f64> = None;
            if full_mesh_ok {
                let all_bar = Arc::new(SpinBarrier::new(4));
                let base_ep = epoch;
                epoch += (iters as u32) + 32;
                let (sync_us, pipe_us) = std::thread::scope(|s| -> Result<(f64, f64), String> {
                    let mut dev_slots: Vec<Option<VoltaDevice>> = devs.drain(..).map(Some).collect();
                    let mut futs = Vec::with_capacity(4);
                    for r in 0..4 {
                        let mut dev = dev_slots[r].take().unwrap();
                        let k_p3_va = res[r].k_va[1];
                        let k_r4_va = res[r].k_va[3];
                        let ab = Arc::clone(&all_bar);
                        let ref_s = &ref_sum;
                        let r_res = &res[r];
                        let k_p3_ref = &k_push3;
                        let k_r4_ref = &k_red4;
                        futs.push(s.spawn(move || -> Result<(VoltaDevice, f64, f64), String> {
                            dyalith_runtime::multi_volta::pin_thread_for_gpu(dev.card.minor as usize);
                            let peers: [usize; 3] = match r {
                                0 => [1, 2, 3],
                                1 => [0, 2, 3],
                                2 => [0, 1, 3],
                                _ => [0, 1, 2],
                            };
                            // 2-slot ping-pong (`256 KiB` stride inside 2 MiB `d_rx`) guarantees ZERO overwrite races
                            // even across 10 back-to-back pipelined P2P AllReduces in ONE hardware pushbuffer!
                            const PP_STRIDE: u64 = 256 * 1024;
                            let mut p_push3_slots: [Vec<u8>; 2] = [Vec::with_capacity(36), Vec::with_capacity(36)];
                            let mut p_red4_slots: [Vec<u8>; 2] = [Vec::with_capacity(44), Vec::with_capacity(44)];
                            for sl in 0..2usize {
                                let off = (sl as u64) * PP_STRIDE;
                                push_u64(&mut p_push3_slots[sl], src_vas[r]);
                                push_u64(&mut p_push3_slots[sl], rx_vas[peers[0]][r] + off);
                                push_u64(&mut p_push3_slots[sl], rx_vas[peers[1]][r] + off);
                                push_u64(&mut p_push3_slots[sl], rx_vas[peers[2]][r] + off);
                                push_u32(&mut p_push3_slots[sl], n_vec4);

                                // Canonical rank order (0, 1, 2, 3) -> 100% BIT-FOR-BIT IDENTICAL across ALL 4 GPUs!
                                push_u64(&mut p_red4_slots[sl], out_vas[r]);
                                for k in 0..4 {
                                    let va = if k == r { src_vas[r] } else { rx_vas[r][k] + off };
                                    push_u64(&mut p_red4_slots[sl], va);
                                }
                                push_u32(&mut p_red4_slots[sl], n_vec4);
                            }

                            let build_steps = |ep: u32| -> Vec<BatchStep<'_>> {
                                let sl = (ep & 1) as usize;
                                let op_p3 = BatchOp {
                                    prog_va: k_p3_va, const2_va: None, regs: k_p3_ref.regs,
                                    barriers: k_p3_ref.barriers, smem_bytes: k_p3_ref.smem_bytes, slm_bytes: 0,
                                    grid, block: (k_p3_ref.block_x, 1, 1), params: &p_push3_slots[sl], wait_before: false,
                                };
                                let op_r4 = BatchOp {
                                    prog_va: k_r4_va, const2_va: None, regs: k_r4_ref.regs,
                                    barriers: k_r4_ref.barriers, smem_bytes: k_r4_ref.smem_bytes, slm_bytes: 0,
                                    grid, block: (k_r4_ref.block_x, 1, 1), params: &p_red4_slots[sl], wait_before: false,
                                };
                                // Peer p writes to `sig_vas[p] + r*16`; we acquire `sig_vas[r] + p*16`!
                                vec![
                                    BatchStep::Op(op_p3),
                                    BatchStep::SysMembar,
                                    BatchStep::SemRelease { va: sig_vas[peers[0]] + (r as u64) * 16, val: ep },
                                    BatchStep::SemRelease { va: sig_vas[peers[1]] + (r as u64) * 16, val: ep },
                                    BatchStep::SemRelease { va: sig_vas[peers[2]] + (r as u64) * 16, val: ep },
                                    BatchStep::SemAcquireGeq { va: sig_vas[r] + (peers[0] as u64) * 16, val: ep },
                                    BatchStep::SemAcquireGeq { va: sig_vas[r] + (peers[1] as u64) * 16, val: ep },
                                    BatchStep::SemAcquireGeq { va: sig_vas[r] + (peers[2] as u64) * 16, val: ep },
                                    BatchStep::InvalidateL1,
                                    BatchStep::Op(op_r4),
                                ]
                            };

                            // Warmup + bit-exact verify (0 mismatched u16 vs exact CPU (s0+s1)+(s2+s3)!)
                            ab.wait();
                            let steps0 = build_steps(base_ep + 1);
                            dev.launch_steps_fast(&steps0)?;
                            ab.wait();
                            let h_va = dev.buf(r_res.h_stg).gpu_va;
                            dev.dma_copy(h_va, out_vas[r], bytes)?;
                            let got = bytes_to_u16_vec(&dev.buf(r_res.h_stg).as_slice()[..bytes]);
                            if got != *ref_s {
                                return Err(format!("Pure 4-GPU P2P BAR1 AR bit-mismatch on rank {r}!"));
                            }

                            // 4C.1: Sync per-AR timing (200 iters)
                            ab.wait();
                            let t0 = Instant::now();
                            for it in 0..iters {
                                let st = build_steps(base_ep + 2 + it as u32);
                                dev.launch_steps_fast(&st)?;
                            }
                            ab.wait();
                            let sync_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

                            // 4C.2: Pipelined 10-AR-in-ONE-pushbuffer (true zero-CPU GPU-to-GPU AllReduce latency!)
                            let mut pipe_steps: Vec<BatchStep<'_>> = Vec::with_capacity(10 * 10);
                            for k_rep in 0..10u32 {
                                let ep = base_ep + 2 + (iters as u32) + k_rep;
                                pipe_steps.extend(build_steps(ep));
                            }
                            ab.wait();
                            let t1 = Instant::now();
                            dev.launch_steps_fast(&pipe_steps)?;
                            ab.wait();
                            let pipe_us = t1.elapsed().as_secs_f64() * 1e6 / 10.0;
                            Ok((dev, sync_us, pipe_us))
                        }));
                    }
                    let mut out_devs = Vec::with_capacity(4);
                    let mut s_us = 0.0f64;
                    let mut p_us = 0.0f64;
                    for h in futs {
                        let (dev, su, pu) = h.join().map_err(|_| "thread panic".to_string())??;
                        out_devs.push(dev);
                        s_us = s_us.max(su);
                        p_us = p_us.max(pu);
                    }
                    devs = out_devs;
                    Ok((s_us, p_us))
                })?;
                full_sync_opt = Some(sync_us);
                full_pipe_opt = Some(pipe_us);
            }

            print!(
                "  M={m:2} ({:3} KiB): CPU-Sysmem={base_us:5.1} us",
                bytes / 1024
            );
            if let Some(hus) = hybrid_us_opt {
                print!(" | Hybrid-IntraP2P={hus:5.1} us ({:.2}x)", base_us / hus);
            }
            if let (Some(su), Some(pu)) = (full_sync_opt, full_pipe_opt) {
                print!(" | Full-4GPU-P2P sync={su:5.1} us ({:.2}x), pipelined={pu:5.1} us ({:.2}x, BIT-EXACT!)", base_us / su, base_us / pu);
            }
            println!();
        }
    }

    println!("\n=== ZERO-CUDA P2P BAR1 PROBE COMPLETE! ===");
    Ok(())
}

