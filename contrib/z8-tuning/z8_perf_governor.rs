//! z8 Dynamic Inference Performance Governor (Pure `std` Rust, 0 crates, 0 CUDA)
//!
//! - DESKTOP IDLE (default & 300s after last inference activity):
//!   CPU governor = powersave, EPP = balance_performance, EPB = 6,
//!   Uncore min = 1.2 GHz, C1E/C6 enabled, Volta GPU SM clocks unlocked (P8 idle).
//! - BOOST (instant on inference request or active `dyalith` / `volta-tc*` CPU load, holds 300s):
//!   /dev/cpu_dma_latency = 2us (blocks C1E/C6), CPU governor = performance,
//!   EPP = performance, EPB = 0, Uncore min = 2.4 GHz,
//!   Volta SM clocks locked (PG500-216 = 1380 MHz, V100S = 1597 MHz).
//!
//! Build: `rustc -O contrib/z8-tuning/z8_perf_governor.rs -o z8-perf-governor`

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const HOLD_SECS: u64 = 300;
const POLL_MS: u64 = 100;
const PROC_SCAN_EVERY: u64 = 5; // 500ms
const STATE_FILE: &str = "/run/z8-perf-governor.state";
const PG500_BDFS: &[&str] = &["00000000:15:00.0", "00000000:99:00.0"];
const V100S_BDFS: &[&str] = &["00000000:2D:00.0", "00000000:8D:00.0"];

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn sysconf(name: i32) -> i64;
}

const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;
const SC_CLK_TCK: i32 = 2; // Linux _SC_CLK_TCK

extern "C" fn on_signal(_sig: i32) {
    STOP.store(true, Ordering::SeqCst);
}

struct SysfsPaths {
    gov: Vec<PathBuf>,
    epp: Vec<PathBuf>,
    epb: Vec<PathBuf>,
    uncore_min: Vec<PathBuf>,
}

impl SysfsPaths {
    fn discover() -> Self {
        let mut gov = Vec::new();
        let mut epp = Vec::new();
        let mut epb = Vec::new();
        if let Ok(rd) = fs::read_dir("/sys/devices/system/cpu") {
            for ent in rd.flatten() {
                let name = ent.file_name();
                let s = name.to_string_lossy();
                if let Some(rest) = s.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        let base = ent.path();
                        let g = base.join("cpufreq/scaling_governor");
                        if g.exists() {
                            gov.push(g);
                        }
                        let e = base.join("cpufreq/energy_performance_preference");
                        if e.exists() {
                            epp.push(e);
                        }
                        let b = base.join("power/energy_perf_bias");
                        if b.exists() {
                            epb.push(b);
                        }
                    }
                }
            }
        }
        gov.sort();
        epp.sort();
        epb.sort();

        let mut uncore_min = Vec::new();
        if let Ok(rd) = fs::read_dir("/sys/devices/system/cpu/intel_uncore_frequency") {
            for ent in rd.flatten() {
                let name = ent.file_name();
                if name.to_string_lossy().starts_with("package_") {
                    let p = ent.path().join("min_freq_khz");
                    if p.exists() {
                        uncore_min.push(p);
                    }
                }
            }
        }
        uncore_min.sort();

        Self {
            gov,
            epp,
            epb,
            uncore_min,
        }
    }
}

fn write_many_parallel(paths: &[PathBuf], val: &'static [u8]) {
    let n = paths.len();
    if n <= 8 {
        for p in paths {
            let _ = fs::write(p, val);
        }
        return;
    }
    let chunk = (n + 15) / 16;
    thread::scope(|s| {
        for slice in paths.chunks(chunk) {
            s.spawn(move || {
                for p in slice {
                    let _ = fs::write(p, val);
                }
            });
        }
    });
}

fn discover_volta_gpus() -> (Vec<String>, Vec<String>) {
    let mut pg500 = Vec::new();
    let mut v100s = Vec::new();
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
        .output();
    if let Ok(o) = out {
        if o.status.success() {
            let text = String::from_utf8_lossy(&o.stdout);
            for line in text.lines() {
                let mut parts = line.split(',').map(|x| x.trim());
                if let (Some(idx), Some(bdf)) = (parts.next(), parts.next()) {
                    let up = bdf.to_ascii_uppercase();
                    if PG500_BDFS.iter().any(|&b| b == up) {
                        pg500.push(idx.to_string());
                    } else if V100S_BDFS.iter().any(|&b| b == up) {
                        v100s.push(idx.to_string());
                    }
                }
            }
        }
    }
    eprintln!(
        "[z8-perf-governor] Discovered Volta GPUs: PG500={:?} (1380 MHz), V100S={:?} (1597 MHz)",
        pg500, v100s
    );
    (pg500, v100s)
}

fn resolve_config_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("DYALITH_CONFIG") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            for rel in [".config/dyalith/config.json", ".config/volta-tc-nocuda/config.json"] {
                let cand = PathBuf::from(&home).join(rel);
                if cand.exists() {
                    return Some(cand);
                }
            }
        }
    }
    let etc_cfg = PathBuf::from("/etc/dyalith/config.json");
    if etc_cfg.exists() {
        return Some(etc_cfg);
    }
    None
}

fn load_first_api_key() -> Option<String> {
    let cfg_path = resolve_config_path()?;
    let text = fs::read_to_string(cfg_path).ok()?;
    let key_pos = text.find("\"api_key\"")?;
    let after = &text[key_pos + 9..];
    let colon = after.find(':')?;
    let after_colon = after[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let rest = &after_colon[1..];
    let end = rest.find('"')?;
    let raw = &rest[..end];
    let first = raw.split(',').next()?.trim();
    if first.is_empty() {
        None
    } else {
        Some(first.to_string())
    }
}

fn extract_json_u64(body: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{}\"", key);
    let pos = body.find(&needle)?;
    let after = &body[pos + needle.len()..];
    let colon = after.find(':')?;
    let s = after[colon + 1..].trim_start();
    let end = s
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if end == 0 {
        return None;
    }
    s[..end].parse::<u64>().ok()
}

fn poll_metrics(api_key: Option<&str>) -> Option<(u64, u64, u64)> {
    let mut stream = TcpStream::connect_timeout(
        &"127.0.0.1:8090".parse().unwrap(),
        Duration::from_millis(200),
    )
    .ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(300)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    let req = match api_key {
        Some(k) => format!(
            "GET /api/metrics HTTP/1.1\r\nHost: 127.0.0.1:8090\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n",
            k
        ),
        None => "GET /api/metrics HTTP/1.1\r\nHost: 127.0.0.1:8090\r\nConnection: close\r\n\r\n"
            .to_string(),
    };
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = String::with_capacity(2048);
    let _ = stream.read_to_string(&mut buf);
    let body = buf.split("\r\n\r\n").nth(1)?;
    let active = extract_json_u64(body, "active_requests").unwrap_or(0);
    let tot_req = extract_json_u64(body, "total_requests").unwrap_or(0);
    let tot_tok = extract_json_u64(body, "total_tokens_generated").unwrap_or(0);
    Some((active, tot_req, tot_tok))
}

fn sample_volta_cpu_ticks() -> HashMap<u32, u64> {
    let mut map = HashMap::new();
    let Ok(rd) = fs::read_dir("/proc") else {
        return map;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        let Ok(pid) = s.parse::<u32>() else {
            continue;
        };
        let Ok(comm) = fs::read_to_string(format!("/proc/{}/comm", pid)) else {
            continue;
        };
        let trimmed = comm.trim();
        if !(trimmed == "dyalith"
            || trimmed.starts_with("dyalith")
            || trimmed.starts_with("volta-tc"))
        {
            continue;
        }
        let Ok(stat) = fs::read_to_string(format!("/proc/{}/stat", pid)) else {
            continue;
        };
        let Some(rparen) = stat.rfind(')') else {
            continue;
        };
        let fields: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
        if fields.len() > 12 {
            if let (Ok(utime), Ok(stime)) = (fields[11].parse::<u64>(), fields[12].parse::<u64>())
            {
                map.insert(pid, utime + stime);
            }
        }
    }
    map
}

fn lock_gpus_parallel(pg500: &[String], v100s: &[String]) {
    let mut handles = Vec::new();
    for idx in pg500 {
        let id = idx.clone();
        handles.push(thread::spawn(move || {
            let _ = Command::new("nvidia-smi")
                .args(["-i", &id, "-lgc", "1380,1380"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }));
    }
    for idx in v100s {
        let id = idx.clone();
        handles.push(thread::spawn(move || {
            let _ = Command::new("nvidia-smi")
                .args(["-i", &id, "-lgc", "1597,1597"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }));
    }
    for h in handles {
        let _ = h.join();
    }
}

fn unlock_gpus(pg500: &[String], v100s: &[String]) {
    let mut all = Vec::with_capacity(pg500.len() + v100s.len());
    all.extend(pg500.iter().cloned());
    all.extend(v100s.iter().cloned());
    if all.is_empty() {
        return;
    }
    let joined = all.join(",");
    let _ = Command::new("nvidia-smi")
        .args(["-i", &joined, "-rgc"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn write_state(mode: &str, reason: &str, rem_secs: u64, pg500: &[String], v100s: &[String]) {
    let epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let json = format!(
        "{{\"mode\":\"{}\",\"reason\":\"{}\",\"epoch\":{},\"hold_remaining_sec\":{},\"pg500\":{:?},\"v100s\":{:?}}}\n",
        mode, reason, epoch, rem_secs, pg500, v100s
    );
    let tmp = format!("{}.tmp", STATE_FILE);
    if fs::write(&tmp, json).is_ok() {
        let _ = fs::rename(&tmp, STATE_FILE);
    }
}

struct Governor {
    sysfs: SysfsPaths,
    pg500: Vec<String>,
    v100s: Vec<String>,
    boosted: bool,
    dma_lat_fd: Option<File>,
}

impl Governor {
    fn enter_boost(&mut self, reason: &str) {
        if self.boosted {
            return;
        }
        let t0 = Instant::now();
        // 1. Block C1E/C6 via /dev/cpu_dma_latency = 2us (instant)
        if self.dma_lat_fd.is_none() {
            if let Ok(mut f) = OpenOptions::new().write(true).open("/dev/cpu_dma_latency") {
                if f.write_all(&2i32.to_le_bytes()).is_ok() {
                    self.dma_lat_fd = Some(f);
                }
            }
        }
        // 2. Uncore 2.4 GHz (2 files, <1ms) + parallel CPU governor/EPP/EPB + GPU clocks concurrently!
        write_many_parallel(&self.sysfs.uncore_min, b"2400000");
        if self.pg500.is_empty() && self.v100s.is_empty() {
            let (p, v) = discover_volta_gpus();
            self.pg500 = p;
            self.v100s = v;
        }
        let pg = self.pg500.clone();
        let v1 = self.v100s.clone();
        let gpu_thr = thread::spawn(move || lock_gpus_parallel(&pg, &v1));
        write_many_parallel(&self.sysfs.gov, b"performance");
        write_many_parallel(&self.sysfs.epp, b"performance");
        write_many_parallel(&self.sysfs.epb, b"0");
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = gpu_thr.join();
        let tot_ms = t0.elapsed().as_secs_f64() * 1000.0;

        self.boosted = true;
        eprintln!(
            "[z8-perf-governor] -> BOOST ON ({}) cpu={:.1}ms total={:.1}ms",
            reason, cpu_ms, tot_ms
        );
        write_state("BOOST", reason, HOLD_SECS, &self.pg500, &self.v100s);
    }

    fn enter_idle(&mut self, reason: &str) {
        self.dma_lat_fd = None; // drops fd -> re-enables C1E/C6 immediately
        write_many_parallel(&self.sysfs.uncore_min, b"1200000");
        write_many_parallel(&self.sysfs.gov, b"powersave");
        write_many_parallel(&self.sysfs.epp, b"balance_performance");
        write_many_parallel(&self.sysfs.epb, b"6");
        unlock_gpus(&self.pg500, &self.v100s);
        let was = self.boosted;
        self.boosted = false;
        if was || reason == "startup" || reason == "shutdown" {
            eprintln!("[z8-perf-governor] -> DESKTOP IDLE ({})", reason);
        }
        write_state("IDLE", reason, 0, &self.pg500, &self.v100s);
    }
}

fn main() {
    unsafe {
        signal(SIGINT, on_signal);
        signal(SIGTERM, on_signal);
    }
    let clk_tck = unsafe { sysconf(SC_CLK_TCK) }.max(1) as f64;

    let sysfs = SysfsPaths::discover();
    let (pg500, v100s) = discover_volta_gpus();
    let mut gov = Governor {
        sysfs,
        pg500,
        v100s,
        boosted: false,
        dma_lat_fd: None,
    };
    gov.enter_idle("startup");

    let api_key = load_first_api_key();
    let mut last_tot_req: Option<u64> = None;
    let mut last_tot_tok: Option<u64> = None;
    let mut prev_ticks = sample_volta_cpu_ticks();
    let mut prev_tick_ts = Instant::now();
    let mut last_active = Instant::now();
    let mut last_state_write = Instant::now();
    let mut loop_i: u64 = 0;

    while !STOP.load(Ordering::Relaxed) {
        let mut active_reason: Option<String> = None;

        if let Some((act, tot_req, tot_tok)) = poll_metrics(api_key.as_deref()) {
            if act > 0 {
                active_reason = Some(format!("active_requests={}", act));
            } else if let (Some(pr), Some(pt)) = (last_tot_req, last_tot_tok) {
                if tot_req != pr || tot_tok != pt {
                    active_reason = Some(format!("metrics_delta req={} tok={}", tot_req, tot_tok));
                }
            }
            last_tot_req = Some(tot_req);
            last_tot_tok = Some(tot_tok);
        }

        if loop_i % PROC_SCAN_EVERY == 0 {
            let now = Instant::now();
            let dt = now.duration_since(prev_tick_ts).as_secs_f64().max(0.05);
            let cur_ticks = sample_volta_cpu_ticks();
            if active_reason.is_none() {
                for (&pid, &ticks) in &cur_ticks {
                    if let Some(&pt) = prev_ticks.get(&pid) {
                        let cores = ticks.saturating_sub(pt) as f64 / (dt * clk_tck);
                        if cores >= 0.35 {
                            active_reason = Some(format!("dyalith/volta-tc pid={} cpu={:.2}c", pid, cores));
                            break;
                        }
                    }
                }
            }
            prev_ticks = cur_ticks;
            prev_tick_ts = now;
        }

        if let Some(reason) = active_reason {
            last_active = Instant::now();
            if !gov.boosted {
                gov.enter_boost(&reason);
            }
        } else if gov.boosted {
            let elapsed = last_active.elapsed().as_secs();
            if elapsed >= HOLD_SECS {
                gov.enter_idle(&format!("idle {}s >= {}s", elapsed, HOLD_SECS));
            } else if last_state_write.elapsed() >= Duration::from_secs(5) {
                write_state(
                    "BOOST",
                    "holding",
                    HOLD_SECS.saturating_sub(elapsed),
                    &gov.pg500,
                    &gov.v100s,
                );
                last_state_write = Instant::now();
            }
        }

        loop_i = loop_i.wrapping_add(1);
        thread::sleep(Duration::from_millis(POLL_MS));
    }

    gov.enter_idle("shutdown");
}
