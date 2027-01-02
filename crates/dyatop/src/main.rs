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
use std::time::{Duration, Instant};

use http::{
    is_ds4_engine, is_unavailable_error, is_unauthorized_error, load_api_key_from_config,
    load_config_port, HealthSnapshot, HttpClient, MetricsSnapshot, RecentRequest,
};
use sysinfo::{format_endpoint_url, RunMode, SysCollector};
use term::RawTerminal;
use ui::{render_frame, FrameState, GraphMode, History, MonitorState, Theme};

struct Args {
    url: String,
    explicit_url: bool,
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
        explicit_url: false,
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
                a.explicit_url = true;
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
                        "  --url URL          Server endpoint (disables auto-discovery)\n",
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

/// Resolve Bearer API key with strict priority (never logged or displayed):
/// 1. `DYALITH_API_KEY` env var (if set),
/// 2. `load_api_key_from_config(proc_config_path)` (the running process's actual `--config`),
/// 3. `fallback_cfg_key` (`args.config_path`) when port matches `config_port`.
fn resolve_api_key<F>(
    env_api_key: Option<&str>,
    proc_config_path: Option<&str>,
    port: Option<u16>,
    config_port: Option<u16>,
    fallback_cfg_key: Option<&str>,
    mut load_from_path: F,
) -> Option<String>
where
    F: FnMut(&str) -> Option<String>,
{
    if let Some(k) = env_api_key {
        if !k.is_empty() {
            return Some(k.to_string());
        }
    }
    if let Some(cfg_path) = proc_config_path {
        if let Some(k) = load_from_path(cfg_path) {
            if !k.is_empty() {
                return Some(k);
            }
        }
    }
    if port.is_some() && port == config_port {
        if let Some(k) = fallback_cfg_key {
            if !k.is_empty() {
                return Some(k.to_string());
            }
        }
    }
    None
}

fn clear_server_state(
    health: &mut HealthSnapshot,
    metrics: &mut MetricsSnapshot,
    reqs: &mut Vec<RecentRequest>,
    tok_window: &mut VecDeque<(Instant, u64)>,
    pf_window: &mut VecDeque<(Instant, u64)>,
) {
    *health = HealthSnapshot::default();
    *metrics = MetricsSnapshot::default();
    reqs.clear();
    tok_window.clear();
    pf_window.clear();
}

fn main() {
    let mut args = parse_args();
    let app_start = Instant::now();
    let env_api_key = env::var("DYALITH_API_KEY").ok().filter(|s| !s.is_empty());
    let config_port = load_config_port(&args.config_path);
    let fallback_cfg_key = load_api_key_from_config(&args.config_path);
    let explicit_key = env_api_key.clone().or_else(|| fallback_cfg_key.clone());

    let mut sys = SysCollector::new();
    let mut client = HttpClient::with_timeout(
        if args.explicit_url { &args.url } else { "http://127.0.0.1:1" },
        if args.explicit_url { explicit_key.clone() } else { None },
        Duration::from_millis(800),
    );
    let mut active_url = if args.explicit_url {
        args.url.clone()
    } else {
        String::new()
    };
    let mut active_key: Option<String> = if args.explicit_url {
        explicit_key.clone()
    } else {
        None
    };
    let mut active_pid: Option<u32> = None;

    let mut hist = History::new(360);
    let mut tok_window: VecDeque<(Instant, u64)> = VecDeque::with_capacity(32);
    let mut pf_window: VecDeque<(Instant, u64)> = VecDeque::with_capacity(32);
    let mut graph_mode = GraphMode::Auto;

    let mut health = HealthSnapshot::default();
    let mut metrics = MetricsSnapshot::default();
    let mut reqs: Vec<RecentRequest> = Vec::new();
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
        let state: MonitorState;

        // Refresh /proc discovery on every tick so port switches, booting servers,
        // and one-shot CLI runs appear immediately.
        let proc_proof = sys.inspect_dyalith_proc();

        if args.explicit_url {
            if tick.is_multiple_of(10) || health.model.is_empty() {
                if let Ok(h) = client.fetch_health() {
                    health = h;
                }
            }
            match client.fetch_metrics() {
                Ok(m) => {
                    metrics = m;
                    state = MonitorState::Online;
                }
                Err(e) if is_unauthorized_error(&e) && active_key != fallback_cfg_key && fallback_cfg_key.is_some() => {
                    active_key = fallback_cfg_key.clone();
                    client.set_api_key(active_key.clone());
                    if let Ok(h) = client.fetch_health() {
                        health = h;
                    }
                    match client.fetch_metrics() {
                        Ok(m) => {
                            metrics = m;
                            state = MonitorState::Online;
                        }
                        Err(e2) => {
                            state = MonitorState::Online;
                            last_err = Some(e2);
                        }
                    }
                }
                Err(e) => {
                    state = if e.contains("connect") {
                        MonitorState::Idle
                    } else {
                        MonitorState::Online
                    };
                    last_err = Some(e);
                }
            }
        } else if let Some(port) = proc_proof.listen_port {
            // Local server is listening on `port`.
            let host = proc_proof.listen_host.as_deref().unwrap_or("127.0.0.1");
            let discovered_url = format_endpoint_url(host, port);
            let desired_key = resolve_api_key(
                env_api_key.as_deref(),
                proc_proof.config_path.as_deref(),
                Some(port),
                config_port,
                fallback_cfg_key.as_deref(),
                load_api_key_from_config,
            );
            let switched = discovered_url != active_url || proc_proof.pid != active_pid;
            if switched || desired_key != active_key {
                let keep_fallback_key = !switched
                    && desired_key.is_none()
                    && active_key.is_some()
                    && active_key == fallback_cfg_key;
                if switched {
                    active_url = discovered_url;
                    active_pid = proc_proof.pid;
                    clear_server_state(&mut health, &mut metrics, &mut reqs, &mut tok_window, &mut pf_window);
                    hist.clear();
                }
                if !keep_fallback_key {
                    active_key = desired_key;
                }
                client.set_endpoint(&active_url, active_key.clone());
                if let Ok(h) = client.fetch_health() {
                    health = h;
                }
            } else if tick.is_multiple_of(10) || health.model.is_empty() {
                if let Ok(h) = client.fetch_health() {
                    health = h;
                }
            }

            match client.fetch_metrics() {
                Ok(m) => {
                    metrics = m;
                    state = MonitorState::Online;
                }
                Err(e) if is_unauthorized_error(&e) && active_key != fallback_cfg_key && fallback_cfg_key.is_some() => {
                    // Fallback to --config key on HTTP 401.
                    active_key = fallback_cfg_key.clone();
                    client.set_api_key(active_key.clone());
                    if let Ok(h) = client.fetch_health() {
                        health = h;
                    }
                    match client.fetch_metrics() {
                        Ok(m) => {
                            metrics = m;
                            state = MonitorState::Online;
                        }
                        Err(e2) => {
                            state = MonitorState::Online;
                            last_err = Some(e2);
                        }
                    }
                }
                Err(e) if e.contains("connect") || is_unavailable_error(&e) => {
                    state = MonitorState::Booting;
                    clear_server_state(&mut health, &mut metrics, &mut reqs, &mut tok_window, &mut pf_window);
                }
                Err(e) => {
                    state = MonitorState::Online;
                    last_err = Some(e);
                }
            }
        } else if proc_proof.pid.is_some() {
            // Local dyalith process is running with no bound listening socket yet.
            // Do NOT poll dead :8090 / :8091!
            let next_state = if proc_proof.mode == RunMode::Server {
                MonitorState::Booting
            } else {
                MonitorState::CliActive
            };
            if !active_url.is_empty() || proc_proof.pid != active_pid {
                active_url.clear();
                active_key = None;
                active_pid = proc_proof.pid;
                clear_server_state(&mut health, &mut metrics, &mut reqs, &mut tok_window, &mut pf_window);
                hist.clear();
            }
            state = next_state;
        } else if let Some(cp) = config_port {
            // Bug 5: No local dyalith PID — quietly probe config_port on loopback.
            // If it responds 200 OK -> ONLINE (remote/service); otherwise stay cleanly in IDLE.
            let probe_url = format!("http://127.0.0.1:{cp}");
            let probe_key = env_api_key.clone().or_else(|| fallback_cfg_key.clone());
            if active_url != probe_url || active_key != probe_key || active_pid.is_some() {
                client.set_endpoint(&probe_url, probe_key.clone());
            }
            match client.fetch_metrics() {
                Ok(m) => {
                    if active_url != probe_url || active_pid.is_some() {
                        active_url = probe_url;
                        active_key = probe_key;
                        active_pid = None;
                        hist.clear();
                    }
                    if tick.is_multiple_of(10) || health.model.is_empty() {
                        if let Ok(h) = client.fetch_health() {
                            health = h;
                        }
                    }
                    metrics = m;
                    state = MonitorState::Online;
                }
                Err(_) => {
                    if !active_url.is_empty() || active_pid.is_some() {
                        active_url.clear();
                        active_key = None;
                        active_pid = None;
                        clear_server_state(&mut health, &mut metrics, &mut reqs, &mut tok_window, &mut pf_window);
                    }
                    state = MonitorState::Idle;
                }
            }
        } else {
            if !active_url.is_empty() || active_pid.is_some() {
                active_url.clear();
                active_key = None;
                active_pid = None;
                clear_server_state(&mut health, &mut metrics, &mut reqs, &mut tok_window, &mut pf_window);
            }
            state = MonitorState::Idle;
        }

        let eff_engine = if !metrics.engine.is_empty() {
            metrics.engine.as_str()
        } else {
            health.engine.as_str()
        };
        if state == MonitorState::Online
            && last_err.is_none()
            && is_ds4_engine(eff_engine)
            && (tick.is_multiple_of(2) || reqs.is_empty())
        {
            if let Ok(r) = client.fetch_recent_requests() {
                reqs = r;
            }
        }

        let cpu = sys.sample_cpu();
        let mem = sys.sample_mem();
        let gpus = sys.sample_gpus();
        let gpu_apps = if state == MonitorState::Idle {
            sys.sample_gpu_apps()
        } else {
            Vec::new()
        };

        // Compute live instantaneous decode & prefill tok/s over a 2.5-second sliding window.
        let now = Instant::now();
        let (live_tok_s, live_prefill_tok_s) = if state == MonitorState::Online && last_err.is_none() {
            tok_window.push_back((now, metrics.total_tokens_generated));
            while tok_window.len() > 2
                && now.duration_since(tok_window[0].0).as_secs_f64() > 2.6
            {
                tok_window.pop_front();
            }
            let dec = if tok_window.len() >= 2 {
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
            let pf = if metrics.active_prefill_total > 0 {
                if window_pf_tok_s >= 10.0 {
                    window_pf_tok_s
                } else {
                    metrics.active_prefill_tok_s
                }
            } else {
                window_pf_tok_s
            };
            (dec, pf)
        } else {
            (0.0, 0.0)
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
        let uptime_sec = match state {
            MonitorState::Online => {
                if metrics.uptime_sec > 0.0 {
                    metrics.uptime_sec
                } else if health.uptime_sec > 0.0 {
                    health.uptime_sec
                } else if proc_proof.uptime_sec > 0.0 {
                    proc_proof.uptime_sec
                } else {
                    app_start.elapsed().as_secs_f64()
                }
            }
            MonitorState::Booting | MonitorState::CliActive => {
                if proc_proof.uptime_sec > 0.0 {
                    proc_proof.uptime_sec
                } else {
                    app_start.elapsed().as_secs_f64()
                }
            }
            MonitorState::Idle => app_start.elapsed().as_secs_f64(),
        };

        let frame = render_frame(&FrameState {
            width,
            height,
            theme: args.theme,
            graph_mode,
            interval_ms: args.interval_ms,
            state,
            explicit_url: args.explicit_url,
            uptime_sec,
            endpoint: &active_url,
            err: last_err.as_deref(),
            health: &health,
            metrics: &metrics,
            reqs: &reqs,
            gpus: &gpus,
            gpu_apps: &gpu_apps,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_api_key_priority() {
        let loader = |p: &str| match p {
            "/tmp/ds4-scale-config.json" => Some("proc_secret".to_string()),
            "/tmp/empty.json" => None,
            _ => None,
        };

        // 1. Env var always wins over proc config and default config
        assert_eq!(
            resolve_api_key(
                Some("env_secret"),
                Some("/tmp/ds4-scale-config.json"),
                Some(8090),
                Some(8090),
                Some("cfg_secret"),
                loader
            )
            .as_deref(),
            Some("env_secret")
        );

        // 2. Proc --config wins even when port != default config_port (e.g., 18092 vs 8090!)
        assert_eq!(
            resolve_api_key(
                None,
                Some("/tmp/ds4-scale-config.json"),
                Some(18092),
                Some(8090),
                Some("cfg_secret"),
                loader
            )
            .as_deref(),
            Some("proc_secret")
        );

        // 3. Fallback config key used when port matches config_port
        assert_eq!(
            resolve_api_key(
                None,
                Some("/tmp/empty.json"),
                Some(8090),
                Some(8090),
                Some("cfg_secret"),
                loader
            )
            .as_deref(),
            Some("cfg_secret")
        );

        // 4. Returns None when no env, no proc key, and port differs from config_port
        assert_eq!(
            resolve_api_key(
                None,
                None,
                Some(18092),
                Some(8090),
                Some("cfg_secret"),
                loader
            ),
            None
        );
    }
}
