//! dyatop: Pure-Rust btop-style live console monitor for the Dyalith inference engine.
//! Zero external crates, zero CUDA, zero Python, read-only against /api/metrics, /proc, and nvidia-smi.

mod braille;
mod http;
mod sysinfo;
mod term;
mod ui;

use std::collections::VecDeque;
use std::env;
use std::io::{self, Write};
use std::time::Instant;

use http::{load_api_key_from_config, HttpClient, MetricsSnapshot, RecentRequest};
use sysinfo::SysCollector;
use term::RawTerminal;
use ui::{render_frame, FrameState, GraphMode, History, Theme};

struct Args {
    url: String,
    config_path: String,
    interval_ms: u64,
    theme: Theme,
    once: bool,
    width_override: Option<usize>,
    height_override: Option<usize>,
}

fn parse_args() -> Args {
    let home = env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let default_cfg = {
        let primary = format!("{home}/.config/dyalith/config.json");
        if std::path::Path::new(&primary).exists() {
            primary
        } else {
            format!("{home}/.config/volta-tc-nocuda/config.json")
        }
    };
    let mut a = Args {
        url: "http://127.0.0.1:8091".to_string(),
        config_path: default_cfg,
        interval_ms: 500,
        theme: Theme::Classic,
        once: false,
        width_override: None,
        height_override: None,
    };
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--url" if i + 1 < argv.len() => {
                a.url = argv[i + 1].clone();
                i += 2;
            }
            "--config" if i + 1 < argv.len() => {
                a.config_path = argv[i + 1].clone();
                i += 2;
            }
            "--interval" if i + 1 < argv.len() => {
                if let Ok(ms) = argv[i + 1].parse::<u64>() {
                    a.interval_ms = ms.clamp(150, 5000);
                }
                i += 2;
            }
            "--theme" if i + 1 < argv.len() => {
                a.theme = match argv[i + 1].as_str() {
                    "gruvbox" => Theme::Gruvbox,
                    "mono" => Theme::Mono,
                    _ => Theme::Classic,
                };
                i += 2;
            }
            "--once" => {
                a.once = true;
                i += 1;
            }
            "--size" if i + 1 < argv.len() => {
                if let Some((ws, hs)) = argv[i + 1].split_once('x') {
                    a.width_override = ws.parse().ok();
                    a.height_override = hs.parse().ok();
                }
                i += 2;
            }
            "-V" | "--version" => {
                println!("dyatop {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "-h" | "--help" => {
                println!(
                    concat!(
                        "dyatop {} — Pure-Rust live console monitor for Dyalith (0 external crates)\n\n",
                        "Usage: dyatop [OPTIONS]\n",
                        "  --url URL          Server endpoint (default: http://127.0.0.1:8091)\n",
                        "  --config PATH      Path to config.json for Bearer key\n",
                        "  --interval MS      Poll interval in ms (default: 500, range: 150..5000)\n",
                        "  --theme NAME       classic | gruvbox | mono (default: classic)\n",
                        "  --once             Render one snapshot and exit\n",
                        "  --size WxH         Override terminal size for --once\n",
                        "  -V, --version      Print version and exit\n",
                        "  -h, --help         Show this help message and exit\n\n",
                        "Keys: [q] quit  [r] reset graphs  [g] graph mode (auto/pf/dec)  [t] theme  [+/-] rate"
                    ),
                    env!("CARGO_PKG_VERSION")
                );
                std::process::exit(0);
            }
            _ => i += 1,
        }
    }
    a
}

fn main() {
    let mut args = parse_args();
    let api_key = env::var("DYALITH_API_KEY")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| load_api_key_from_config(&args.config_path));

    let client = HttpClient::new(&args.url, api_key);
    let mut sys = SysCollector::new();
    let mut hist = History::new(360);
    let mut tok_window: VecDeque<(Instant, u64)> = VecDeque::with_capacity(32);
    let mut pf_window: VecDeque<(Instant, u64)> = VecDeque::with_capacity(32);
    let mut graph_mode = GraphMode::Auto;

    let mut health = client.fetch_health().unwrap_or_default();
    let mut metrics = MetricsSnapshot::default();
    let mut reqs: Vec<RecentRequest> = Vec::new();
    let mut proc_proof = sys.inspect_dyalith_proc();
    let mut tick: u64 = 0;

    let _raw = if args.once {
        None
    } else {
        Some(RawTerminal::enter())
    };

    let mut stdout = io::stdout();

    loop {
        let loop_start = Instant::now();
        let mut last_err: Option<String> = None;

        if tick.is_multiple_of(10) {
            if let Ok(h) = client.fetch_health() {
                health = h;
            }
            proc_proof = sys.inspect_dyalith_proc();
        }

        match client.fetch_metrics() {
            Ok(m) => metrics = m,
            Err(e) => last_err = Some(e),
        }

        if tick.is_multiple_of(2) || reqs.is_empty() {
            if let Ok(r) = client.fetch_recent_requests() {
                reqs = r;
            }
        }

        let cpu = sys.sample_cpu();
        let mem = sys.sample_mem();
        let gpus = sys.sample_gpus();

        // Compute live instantaneous decode & prefill tok/s over a 2.5-second sliding window.
        let now = Instant::now();
        tok_window.push_back((now, metrics.total_tokens_generated));
        while tok_window.len() > 2
            && now.duration_since(tok_window[0].0).as_secs_f64() > 2.6
        {
            tok_window.pop_front();
        }
        let live_tok_s = if tok_window.len() >= 2 {
            let dt = now.duration_since(tok_window[0].0).as_secs_f64();
            let dtok = metrics
                .total_tokens_generated
                .saturating_sub(tok_window[0].1);
            if dt > 0.3 && dtok > 0 {
                dtok as f64 / dt
            } else {
                0.0
            }
        } else {
            0.0
        };

        let pf_counter = metrics.total_prefill_tokens.max(metrics.active_prefill_done);
        pf_window.push_back((now, pf_counter));
        while pf_window.len() > 2
            && now.duration_since(pf_window[0].0).as_secs_f64() > 2.6
        {
            pf_window.pop_front();
        }
        let window_pf_tok_s = if pf_window.len() >= 2 {
            let dt = now.duration_since(pf_window[0].0).as_secs_f64();
            let dtok = pf_counter.saturating_sub(pf_window[0].1);
            if dt > 0.3 && dtok > 0 {
                dtok as f64 / dt
            } else {
                0.0
            }
        } else {
            0.0
        };
        let live_prefill_tok_s = if metrics.active_prefill_total > 0 {
            if window_pf_tok_s >= 10.0 {
                window_pf_tok_s
            } else {
                metrics.active_prefill_tok_s
            }
        } else {
            window_pf_tok_s
        };

        hist.push(
            live_tok_s,
            live_prefill_tok_s,
            &gpus,
            metrics.gpu_hit_rate * 100.0,
            metrics.avg_cold_experts_per_layer,
            cpu.avx_workers_pct,
            &reqs,
        );

        let (tw, th) = RawTerminal::size();
        let width = args.width_override.unwrap_or(tw);
        let height = args.height_override.unwrap_or(th);

        let frame = render_frame(&FrameState {
            width,
            height,
            theme: args.theme,
            graph_mode,
            interval_ms: args.interval_ms,
            endpoint: &args.url,
            err: last_err.as_deref(),
            health: &health,
            metrics: &metrics,
            reqs: &reqs,
            gpus: &gpus,
            cpu: &cpu,
            mem: &mem,
            proc_proof: &proc_proof,
            live_tok_s,
            live_prefill_tok_s,
            hist: &hist,
        });

        let _ = stdout.write_all(frame.as_bytes());
        let _ = stdout.flush();

        if args.once {
            let _ = stdout.write_all(b"\r\n");
            let _ = stdout.flush();
            break;
        }

        tick = tick.wrapping_add(1);

        // Sleep remaining interval while polling keyboard input responsively.
        loop {
            let elapsed_ms = loop_start.elapsed().as_millis() as u64;
            if elapsed_ms >= args.interval_ms {
                break;
            }
            let wait_ms = (args.interval_ms - elapsed_ms).min(60) as i32;
            if let Some(key) = RawTerminal::poll_key(wait_ms) {
                match key {
                    b'q' | b'Q' | 3 => return, // q or Ctrl-C
                    b'r' | b'R' => {
                        hist.clear();
                        tok_window.clear();
                        pf_window.clear();
                    }
                    b'g' | b'G' => {
                        graph_mode = graph_mode.next();
                        break;
                    }
                    b't' | b'T' => {
                        args.theme = args.theme.next();
                        break;
                    }
                    b'+' | b'=' => {
                        args.interval_ms = args.interval_ms.saturating_sub(100).max(200);
                        break;
                    }
                    b'-' | b'_' => {
                        args.interval_ms = (args.interval_ms + 100).min(3000);
                        break;
                    }
                    _ => {}
                }
            }
        }
    }
}
