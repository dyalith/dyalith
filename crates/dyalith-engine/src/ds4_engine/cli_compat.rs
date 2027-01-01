use std::fs::File;
use std::io::{BufRead, Read, Write, self};
use std::path::Path;
use std::time::Instant;
use dyalith_config::maya_config::MayaConfig;

use super::engine::Ds4Engine;
use super::types::{ChatMessage, GenerateRequest, GenerateStats, PromptInput, StreamEvent};

// ============================================================================
// CLI Compatibility Layer (`--ds4-gen`, `--stream`, `--interactive`, `--bench-repeat`)
// ============================================================================

pub struct Ds4RunConfig {
    pub maya: MayaConfig,
    pub bench_repeat: usize,
    pub stream: bool,
    pub interactive: bool,
    pub prompt: String,
}

/// Sequentially preload the Engram shards (`model-00047/48` for SafeTensors OR `00005/00006` for `Maya-S`) into OS RAM!
pub fn preload_engram_shards_to_ram(model_dir: &str) -> Result<(), String> {
    let mut buf = vec![0u8; 16 * 1024 * 1024];
    for shard in [
        "model-00047-of-00048.safetensors",
        "model-00048-of-00048.safetensors",
        "maya-ds4/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00006.gguf",
        "maya-ds4/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00006-of-00006.gguf",
        "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00006.gguf",
        "DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00006-of-00006.gguf",
    ] {
        let path = Path::new(model_dir).join(shard);
        if !path.exists() {
            continue;
        }
        let mut f = File::open(&path).map_err(|e| format!("preload open {}: {e}", path.display()))?;
        let total = f.metadata().map(|m| m.len()).unwrap_or(0);
        let t0 = Instant::now();
        let mut read_tot = 0u64;
        let mut next_log = 8u64 * 1024 * 1024 * 1024;
        print!("  [ENGRAM RAM] Preloading {shard} ({:.1} GiB)...", (total as f64) / 1073741824.0);
        let _ = io::stdout().flush();
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("preload read {shard}: {e}"))?;
            if n == 0 {
                break;
            }
            read_tot += n as u64;
            if read_tot >= next_log {
                let mb_s = (read_tot as f64) / (1024.0 * 1024.0) / t0.elapsed().as_secs_f64().max(1e-6);
                print!(" {:.0}G({:.0}MB/s)", (read_tot as f64) / 1073741824.0, mb_s);
                let _ = io::stdout().flush();
                next_log += 16u64 * 1024 * 1024 * 1024;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let mb_s = (read_tot as f64) / (1024.0 * 1024.0) / dt.max(1e-6);
        println!(" DONE ({:.1}s, {:.0} MB/s)", dt, mb_s);
    }
    Ok(())
}

fn print_cli_stats(st: &GenerateStats, use_dspark: bool, print_text: bool) {
    println!(
        "  [PREFILL] {} tokens (reused={}) in {:.3}s ({:.1} tok/s)",
        st.prompt_tokens,
        st.prefix_reused_tokens,
        st.prefill_ms / 1000.0,
        st.prefill_tok_s,
    );
    println!(
        "  [DECODE RESULT] {} tokens in {:.3}s => {:.2} tok/s ({:.2} ms/tok) | finish={} | ablate={}",
        st.completion_tokens,
        st.decode_ms / 1000.0,
        st.decode_tok_s,
        st.decode_ms / (st.completion_tokens.max(1) as f64),
        st.finish_reason,
        st.ablate_active,
    );
    if use_dspark && st.dspark_steps > 0 {
        let max_s = if st.prompt_lookup_hits > 0 { "16.0" } else { "6.0" };
        println!(
            "  [DSPARK STATS]  {} steps | avg accepted = {:.2} tok/step (max {max_s})",
            st.dspark_steps, st.dspark_avg_accept
        );
    }
    if st.prompt_lookup_hits > 0 {
        println!("  [PROMPT LOOKUP] accepted = {} draft tokens", st.prompt_lookup_hits);
    }
    println!(
        "  [TELEMETRY 4G]  Honest GPU Hit = {:.1}% | CPU Cold = {:.1}% ({:.2}/layer) | SyncDMA = {:.1}% (resident={}/{}, numa_2m={}) | ExpertDMA = {:.2} ms/tok | EngramRAM = {:.2} ms/tok | AllReduce = {:.2} ms/tok",
        st.lru_hit_rate * 100.0,
        st.cpu_offload_rate * 100.0,
        st.avg_cold_experts_per_layer,
        st.dma_miss_rate * 100.0,
        st.lru_resident,
        st.lru_capacity,
        st.numa_hugepage_experts,
        st.expert_dma_ms_per_tok,
        st.engram_ms_per_tok,
        st.allreduce_ms_per_tok,
    );
    let unit = if use_dspark && st.dspark_steps > 0 { "ms/step" } else { "ms/tok" };
    println!(
        "  [PROFILE   R0]  Attn={:.2} | MoE={:.2} | Head={:.2} | Draft={:.2} | Seed={:.2} ({unit})",
        st.attn_ms_per_step,
        st.moe_ms_per_step,
        st.head_ms_per_step,
        st.draft_ms_per_step,
        st.seed_ms_per_step,
    );
    if print_text {
        if !st.reasoning_text.is_empty() {
            println!("  [REASONING]\n{}\n", st.reasoning_text);
        }
        println!("  [OUTPUT TEXT]\n{}\n", st.content_text);
    }
}

pub fn run_ds4_generate(cfg: &Ds4RunConfig) -> Result<(), String> {
    let tp = cfg.maya.gpus.len();
    println!(
        "=== Bare-Metal Volta DeepSeek-V4.1-Flash-1214 Engine (TP={tp}, GPUs={:?}, layers={}, DSpark={}, kv={}/{}, ctx={}, repeats={}, stream={}, repl={}, ZERO CUDA!) ===",
        cfg.maya.gpus,
        cfg.maya.num_layers,
        cfg.maya.use_dspark,
        cfg.maya.kv_mode.as_str(),
        cfg.maya.kv_format.as_str(),
        cfg.maya.max_context,
        cfg.bench_repeat,
        cfg.stream,
        cfg.interactive
    );
    let engine = Ds4Engine::start(cfg.maya.clone())?;

    if cfg.interactive {
        println!("  [REPL] Persistent {}× Volta session ready (0.00s boot per prompt). Type prompt or /quit.", tp);
        let mut history: Vec<ChatMessage> = Vec::new();
        loop {
            print!("\n> ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            let nread = io::stdin().lock().read_line(&mut line).unwrap_or(0);
            let trimmed = line.trim();
            if nread == 0 || trimmed == "/quit" || trimmed == "/exit" {
                break;
            }
            if trimmed == "/reset" {
                history.clear();
                println!("  [REPL] Conversation cleared.");
                continue;
            }
            if trimmed.is_empty() {
                continue;
            }
            history.push(ChatMessage::simple("user", trimmed));
            let mut req = GenerateRequest::from_prompt("", &cfg.maya);
            req.input = PromptInput::ChatMessages(history.clone());
            req.slot_id = Some(0);
            let mut in_reason = false;
            let st = engine.generate_stream(req, |ev| match ev {
                StreamEvent::ReasoningDelta(d) => {
                    if !in_reason {
                        print!("<think>");
                        in_reason = true;
                    }
                    print!("{d}");
                    let _ = io::stdout().flush();
                }
                StreamEvent::ContentDelta(d) => {
                    if in_reason {
                        print!("</think>\n");
                        in_reason = false;
                    }
                    print!("{d}");
                    let _ = io::stdout().flush();
                }
                StreamEvent::Done(_) | StreamEvent::Error(_) => {}
            })?;
            println!();
            history.push(ChatMessage::simple("assistant", st.content_text.clone()));
            print_cli_stats(&st, cfg.maya.use_dspark, false);
        }
    } else {
        let repeats = cfg.bench_repeat.max(1);
        for pass in 0..repeats {
            if repeats > 1 {
                println!(
                    "\n--- PASS {}/{} ({}) ---",
                    pass + 1,
                    repeats,
                    if pass == 0 { "cold/warmup" } else { "WARM RAM+VRAM BENCH" }
                );
            }
            let req = GenerateRequest::from_prompt(&cfg.prompt, &cfg.maya);
            let show_stream = cfg.stream && pass == 0;
            let mut in_reason = false;
            let st = engine.generate_stream(req, |ev| {
                if !show_stream {
                    return;
                }
                match ev {
                    StreamEvent::ReasoningDelta(d) => {
                        if !in_reason {
                            print!("<think>");
                            in_reason = true;
                        }
                        print!("{d}");
                        let _ = io::stdout().flush();
                    }
                    StreamEvent::ContentDelta(d) => {
                        if in_reason {
                            print!("</think>\n");
                            in_reason = false;
                        }
                        print!("{d}");
                        let _ = io::stdout().flush();
                    }
                    StreamEvent::Done(_) | StreamEvent::Error(_) => {}
                }
            })?;
            if show_stream {
                println!();
            }
            print_cli_stats(&st, cfg.maya.use_dspark, !cfg.stream && pass == 0);
        }
    }
    engine.shutdown();
    Ok(())
}
