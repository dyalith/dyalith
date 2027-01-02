//! Read-only Linux /proc + nvidia-smi hardware and zero-CUDA process verifier.
//! Never writes to hardware or modifies GPU state.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::Path;
use std::process::Command;

use crate::http::read_config_hints;

#[derive(Debug, Clone, Default)]
pub struct GpuStat {
    pub idx: u32,
    pub name: String,
    pub util_pct: f64,
    pub mem_used_mib: u64,
    pub mem_total_mib: u64,
    pub temp_c: u32,
    pub power_w: f64,
    pub sm_mhz: u32,
    pub ecc_uncorr: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuApp {
    pub pid: u32,
    pub name: String,
    pub mem_used_mib: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RunMode {
    #[default]
    Unknown,
    Server,
    CliRun,
}

#[derive(Debug, Clone, Default)]
pub struct DyalithInstance {
    pub pid: u32,
    pub comm: String,
    pub mode: RunMode,
    pub model_hint: String,
    pub config_path: Option<String>,
    pub listen_host: Option<String>,
    pub listen_port: Option<u16>,
    pub port_hint: Option<u16>,
    pub gpus_hint: Option<String>,
    pub cuda_maps: usize,
    pub nvidia_fds: usize,
    pub rss_gib: f64,
    pub uptime_sec: f64,
}

#[derive(Debug, Clone, Default)]
pub struct ProcProof {
    pub pid: Option<u32>,
    pub comm: String,
    pub cuda_maps: usize,
    pub nvidia_fds: usize,
    pub rss_gib: f64,
    pub uptime_sec: f64,
    pub mode: RunMode,
    pub model_hint: String,
    pub config_path: Option<String>,
    pub listen_host: Option<String>,
    pub listen_port: Option<u16>,
    pub port_hint: Option<u16>,
    pub gpus_hint: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct MemInfo {
    pub total_gib: f64,
    pub avail_gib: f64,
    pub cached_gib: f64,
    pub swap_used_gib: f64,
    pub swap_total_gib: f64,
}

#[derive(Debug, Clone, Default)]
pub struct CpuSnapshot {
    pub per_core_pct: Vec<(usize, f64)>,
    pub total_pct: f64,
    pub io_core0_pct: f64,
    pub avx_workers_pct: f64,
    pub gpu_drv_pct: f64,
    pub smt_pct: f64,
    pub physical_count: usize,
}

pub struct SysCollector {
    prev_cpu: HashMap<usize, (u64, u64)>,
    prev_total: (u64, u64),
    gpu_drv_cores: [usize; 4],
}

impl SysCollector {
    pub fn new() -> Self {
        let mut s = Self {
            prev_cpu: HashMap::new(),
            prev_total: (0, 0),
            gpu_drv_cores: [2, 4, 26, 28],
        };
        let _ = s.sample_cpu();
        s
    }

    pub fn sample_cpu(&mut self) -> CpuSnapshot {
        let text = fs::read_to_string("/proc/stat").unwrap_or_default();
        let mut cur: HashMap<usize, (u64, u64)> = HashMap::new();
        let mut cur_total = (0u64, 0u64);

        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("cpu ") {
                cur_total = parse_cpu_line(rest);
            } else if let Some(rest) = line.strip_prefix("cpu") {
                let mut parts = rest.split_whitespace();
                if let Some(id_s) = parts.next() {
                    if let Ok(cid) = id_s.parse::<usize>() {
                        let vals: Vec<u64> = parts
                            .take(8)
                            .filter_map(|p| p.parse::<u64>().ok())
                            .collect();
                        if vals.len() >= 4 {
                            let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
                            let total: u64 = vals.iter().sum();
                            cur.insert(cid, (idle, total));
                        }
                    }
                }
            }
        }

        let total_pct = delta_pct(cur_total, self.prev_total);
        self.prev_total = cur_total;

        let mut ids: Vec<usize> = cur.keys().copied().collect();
        ids.sort_unstable();
        let n_logical = ids.len();
        let phys = if n_logical >= 2 { n_logical / 2 } else { n_logical };

        let mut per_core = Vec::with_capacity(n_logical);
        let mut avx_di = 0u64;
        let mut avx_dt = 0u64;
        let mut drv_di = 0u64;
        let mut drv_dt = 0u64;
        let mut smt_di = 0u64;
        let mut smt_dt = 0u64;
        let mut io0_pct = 0.0;

        for &cid in &ids {
            let cval = cur[&cid];
            let pval = self.prev_cpu.get(&cid).copied().unwrap_or(cval);
            let pct = delta_pct(cval, pval);
            per_core.push((cid, pct));

            let di = cval.0.saturating_sub(pval.0);
            let dt = cval.1.saturating_sub(pval.1);
            if cid == 0 {
                io0_pct = pct;
            } else if cid < phys {
                if self.gpu_drv_cores.contains(&cid) {
                    drv_di += di;
                    drv_dt += dt;
                } else {
                    avx_di += di;
                    avx_dt += dt;
                }
            } else {
                smt_di += di;
                smt_dt += dt;
            }
        }
        self.prev_cpu = cur;

        CpuSnapshot {
            per_core_pct: per_core,
            total_pct,
            io_core0_pct: io0_pct,
            avx_workers_pct: raw_pct(avx_di, avx_dt),
            gpu_drv_pct: raw_pct(drv_di, drv_dt),
            smt_pct: raw_pct(smt_di, smt_dt),
            physical_count: phys,
        }
    }

    pub fn sample_mem(&self) -> MemInfo {
        let text = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let mut kv: HashMap<&str, u64> = HashMap::new();
        for line in text.lines() {
            if let Some((k, rest)) = line.split_once(':') {
                if let Some(num) = rest.split_whitespace().next() {
                    if let Ok(v) = num.parse::<u64>() {
                        kv.insert(k.trim(), v);
                    }
                }
            }
        }
        let kib_to_gib = |k: &str| kv.get(k).copied().unwrap_or(0) as f64 / (1024.0 * 1024.0);
        let swap_total = kib_to_gib("SwapTotal");
        let swap_free = kib_to_gib("SwapFree");
        MemInfo {
            total_gib: kib_to_gib("MemTotal"),
            avail_gib: kib_to_gib("MemAvailable"),
            cached_gib: kib_to_gib("Cached") + kib_to_gib("Buffers"),
            swap_used_gib: (swap_total - swap_free).max(0.0),
            swap_total_gib: swap_total,
        }
    }

    pub fn sample_gpus(&self) -> Vec<GpuStat> {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,ecc.errors.uncorrected.volatile.total",
                "--format=csv,noheader,nounits",
            ])
            .output();
        let Ok(out) = out else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut gpus = Vec::new();
        for line in stdout.lines() {
            let p: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
            if p.len() < 10 {
                continue;
            }
            let mem_total = p[4].parse::<u64>().unwrap_or(0);
            // Skip tiny display-only helper GPUs (e.g., Quadro P400 2 GiB) when Volta compute GPUs exist.
            let name = p[1].to_string();
            gpus.push(GpuStat {
                idx: p[0].parse().unwrap_or(0),
                name,
                util_pct: p[2].parse().unwrap_or(0.0),
                mem_used_mib: p[3].parse().unwrap_or(0),
                mem_total_mib: mem_total,
                temp_c: parse_gpu_temp_c(p[5]),
                power_w: p[6].parse().unwrap_or(0.0),
                sm_mhz: p[8].parse().unwrap_or(0),
                ecc_uncorr: p[9].parse().unwrap_or(0),
            });
        }
        // Keep primary compute GPUs (mem >= 8 GiB) if any exist; otherwise keep all.
        let compute: Vec<GpuStat> = gpus
            .iter()
            .filter(|g| g.mem_total_mib >= 8192)
            .cloned()
            .collect();
        if !compute.is_empty() {
            compute
        } else {
            gpus
        }
    }

    pub fn sample_gpu_apps(&self) -> Vec<GpuApp> {
        let out = Command::new("nvidia-smi")
            .args([
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ])
            .output();
        let Ok(out) = out else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        parse_gpu_apps_csv(&stdout)
    }

    pub fn discover_dyalith_instances(&self) -> Vec<DyalithInstance> {
        let Ok(entries) = fs::read_dir("/proc") else {
            return Vec::new();
        };
        let self_pid = std::process::id();
        let sys_uptime_sec = fs::read_to_string("/proc/uptime")
            .ok()
            .and_then(|s| s.split_whitespace().next()?.parse::<f64>().ok())
            .unwrap_or(0.0);
        let clk_tck = linux_clk_tck();
        let tcp_v4 = fs::read_to_string("/proc/net/tcp").unwrap_or_default();
        let tcp_v6 = fs::read_to_string("/proc/net/tcp6").unwrap_or_default();
        let mut listen_map = parse_proc_net_tcp_listen(&tcp_v4);
        for (inode, hp) in parse_proc_net_tcp_listen(&tcp_v6) {
            listen_map.entry(inode).or_insert(hp);
        }

        let mut instances = Vec::new();
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(s) = name.to_str() else { continue };
            let Ok(pid) = s.parse::<u32>() else { continue };
            if pid == self_pid {
                continue;
            }
            let comm = fs::read_to_string(format!("/proc/{pid}/comm"))
                .unwrap_or_default()
                .trim()
                .to_string();
            let exe_base = fs::read_link(format!("/proc/{pid}/exe"))
                .ok()
                .map(|p| clean_exe_basename(&p.to_string_lossy()));
            if !is_dyalith_process(&comm, exe_base.as_deref()) {
                continue;
            }
            let display_comm = match exe_base.as_deref() {
                Some(eb) if is_dyalith_comm(eb) && (eb.len() > comm.len() || !is_dyalith_comm(&comm)) => {
                    eb.to_string()
                }
                _ => comm,
            };

            let mut nvidia_fds = 0usize;
            let mut socket_inodes = HashSet::new();
            if let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) {
                for fd in fds.flatten() {
                    if let Ok(link) = fs::read_link(fd.path()) {
                        let target = link.to_string_lossy();
                        if target.starts_with("/dev/nvidia") {
                            nvidia_fds += 1;
                        } else if let Some(inode) = parse_socket_inode(&target) {
                            socket_inodes.insert(inode);
                        }
                    }
                }
            }

            let listen_hp = match_listening_socket(&socket_inodes, &listen_map);
            let cmdline_bytes = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
            let argv = parse_cmdline_bytes(&cmdline_bytes);
            let proc_cwd = fs::read_link(format!("/proc/{pid}/cwd")).ok();
            let mut info = parse_cmdline_info(&argv, |cfg_path| {
                let resolved = resolve_proc_path(cfg_path, proc_cwd.as_deref());
                read_config_hints(&resolved)
            });
            let config_path = info
                .config_path
                .map(|p| resolve_proc_path(&p, proc_cwd.as_deref()));
            if let Some((host, port)) = listen_hp {
                info.listen_host = Some(host);
                info.listen_port = Some(port);
                info.port_hint = Some(port);
                info.mode = RunMode::Server;
            }

            let maps = fs::read_to_string(format!("/proc/{pid}/maps")).unwrap_or_default();
            let cuda_maps = maps
                .lines()
                .filter(|l| {
                    let low = l.to_ascii_lowercase();
                    low.contains("libcuda")
                        || low.contains("libcublas")
                        || low.contains("libcudnn")
                        || low.contains("libnccl")
                        || low.contains("libnvrtc")
                })
                .count();

            let mut rss_gib = 0.0;
            if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
                for line in status.lines() {
                    if let Some(rest) = line.strip_prefix("VmRSS:") {
                        if let Some(kb) =
                            rest.split_whitespace().next().and_then(|x| x.parse::<f64>().ok())
                        {
                            rss_gib = kb / (1024.0 * 1024.0);
                        }
                        break;
                    }
                }
            }

            let uptime_sec = if sys_uptime_sec > 0.0 && clk_tck > 0.0 {
                fs::read_to_string(format!("/proc/{pid}/stat"))
                    .ok()
                    .and_then(|st| parse_proc_stat_starttime_ticks(&st))
                    .map(|ticks| (sys_uptime_sec - (ticks as f64 / clk_tck)).max(0.0))
                    .unwrap_or(0.0)
            } else {
                0.0
            };

            instances.push(DyalithInstance {
                pid,
                comm: display_comm,
                mode: info.mode,
                model_hint: info.model_hint,
                config_path,
                listen_host: info.listen_host,
                listen_port: info.listen_port,
                port_hint: info.port_hint,
                gpus_hint: info.gpus_hint,
                cuda_maps,
                nvidia_fds,
                rss_gib,
                uptime_sec,
            });
        }

        instances.sort_by_key(|inst| {
            let rank = if inst.listen_port.is_some() {
                0u8
            } else if inst.mode == RunMode::Server {
                1u8
            } else if inst.mode == RunMode::CliRun {
                2u8
            } else {
                3u8
            };
            (rank, std::cmp::Reverse(inst.pid))
        });
        instances
    }

    pub fn inspect_dyalith_proc(&self) -> ProcProof {
        let Some(inst) = self.discover_dyalith_instances().into_iter().next() else {
            return ProcProof::default();
        };
        ProcProof {
            pid: Some(inst.pid),
            comm: inst.comm,
            cuda_maps: inst.cuda_maps,
            nvidia_fds: inst.nvidia_fds,
            rss_gib: inst.rss_gib,
            uptime_sec: inst.uptime_sec,
            mode: inst.mode,
            model_hint: inst.model_hint,
            config_path: inst.config_path,
            listen_host: inst.listen_host,
            listen_port: inst.listen_port,
            port_hint: inst.port_hint,
            gpus_hint: inst.gpus_hint,
        }
    }
}

extern "C" {
    fn sysconf(name: std::os::raw::c_int) -> std::os::raw::c_long;
}

fn linux_clk_tck() -> f64 {
    const SC_CLK_TCK: std::os::raw::c_int = 2;
    let v = unsafe { sysconf(SC_CLK_TCK) };
    if v > 0 { v as f64 } else { 100.0 }
}

pub fn parse_proc_stat_starttime_ticks(stat: &str) -> Option<u64> {
    let rparen = stat.rfind(')')?;
    let after = stat.get(rparen + 1..)?.trim_start();
    // Field 3 (`state`) is index 0; field 22 (`starttime`) is index 19.
    after.split_whitespace().nth(19)?.parse::<u64>().ok()
}

fn resolve_proc_path(raw: &str, cwd: Option<&Path>) -> String {
    let p = Path::new(raw);
    if p.is_relative() {
        if let Some(dir) = cwd {
            return dir.join(p).to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

pub fn clean_exe_basename(raw: &str) -> String {
    let stripped = raw.trim().strip_suffix(" (deleted)").unwrap_or(raw.trim());
    Path::new(stripped)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(stripped)
        .to_string()
}

fn is_excluded_proc_name(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.starts_with("dyatop")
        || low.starts_with("python")
        || matches!(
            low.as_str(),
            "rustc"
                | "cargo"
                | "rustup"
                | "bash"
                | "sh"
                | "dash"
                | "zsh"
                | "fish"
                | "grep"
                | "rg"
                | "vim"
                | "nvim"
                | "nano"
                | "less"
                | "cat"
                | "tail"
                | "head"
                | "strace"
                | "gdb"
                | "lldb"
                | "ssh"
                | "scp"
                | "rsync"
                | "tar"
                | "git"
        )
        || low.ends_with(".sh")
        || low.ends_with(".py")
}

pub fn is_dyalith_comm(comm: &str) -> bool {
    let c = clean_exe_basename(comm);
    !is_excluded_proc_name(&c) && (c.starts_with("dyalith") || c.starts_with("volta-tc"))
}

pub fn is_dyalith_process(comm: &str, exe_base: Option<&str>) -> bool {
    if let Some(eb) = exe_base {
        let clean_eb = clean_exe_basename(eb);
        if is_excluded_proc_name(&clean_eb) {
            return false;
        }
        if is_dyalith_comm(&clean_eb) {
            return true;
        }
    }
    is_dyalith_comm(comm)
}

pub fn parse_gpu_apps_csv(csv: &str) -> Vec<GpuApp> {
    let mut order: Vec<u32> = Vec::new();
    let mut by_pid: HashMap<u32, GpuApp> = HashMap::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(3, ',').map(str::trim);
        let Some(pid_s) = parts.next() else { continue };
        let Some(proc_name) = parts.next() else { continue };
        let mem_s = parts.next().unwrap_or("");
        let Ok(pid) = pid_s.parse::<u32>() else { continue };
        let name = clean_exe_basename(proc_name);
        if name.is_empty() || is_dyalith_comm(&name) || name.to_ascii_lowercase().starts_with("dyatop") {
            continue;
        }
        let mem_mib = mem_s.parse::<u64>().unwrap_or(0);
        if let Some(existing) = by_pid.get_mut(&pid) {
            existing.mem_used_mib = existing.mem_used_mib.saturating_add(mem_mib);
        } else {
            order.push(pid);
            by_pid.insert(
                pid,
                GpuApp {
                    pid,
                    name,
                    mem_used_mib: mem_mib,
                },
            );
        }
    }
    order.into_iter().filter_map(|p| by_pid.remove(&p)).collect()
}

pub fn parse_socket_inode(target: &str) -> Option<u64> {
    target
        .strip_prefix("socket:[")?
        .strip_suffix(']')?
        .parse::<u64>()
        .ok()
}

pub fn parse_proc_net_tcp_listen(text: &str) -> HashMap<u64, (String, u16)> {
    let mut out = HashMap::new();
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 10 {
            continue;
        }
        // TCP_LISTEN == 0x0A
        if !cols[3].eq_ignore_ascii_case("0A") {
            continue;
        }
        let Ok(inode) = cols[9].parse::<u64>() else {
            continue;
        };
        if inode == 0 {
            continue;
        }
        let Some((ip_hex, port_hex)) = cols[1].split_once(':') else {
            continue;
        };
        let Ok(port) = u16::from_str_radix(port_hex, 16) else {
            continue;
        };
        if port == 0 {
            continue;
        }
        if let Some(host) = decode_proc_net_ip(ip_hex) {
            out.insert(inode, (host, port));
        }
    }
    out
}

fn decode_proc_net_ip(ip_hex: &str) -> Option<String> {
    match ip_hex.len() {
        8 => {
            let raw = u32::from_str_radix(ip_hex, 16).ok()?;
            let ip = Ipv4Addr::from(raw.to_ne_bytes());
            if ip.is_unspecified() {
                Some("127.0.0.1".to_string())
            } else {
                Some(ip.to_string())
            }
        }
        32 => {
            let mut bytes = [0u8; 16];
            for i in 0..4 {
                let word = u32::from_str_radix(&ip_hex[i * 8..(i + 1) * 8], 16).ok()?;
                bytes[i * 4..(i + 1) * 4].copy_from_slice(&word.to_ne_bytes());
            }
            let ip = Ipv6Addr::from(bytes);
            if ip.is_unspecified() {
                Some("127.0.0.1".to_string())
            } else if let Some(v4) = ip.to_ipv4_mapped() {
                if v4.is_unspecified() {
                    Some("127.0.0.1".to_string())
                } else {
                    Some(v4.to_string())
                }
            } else {
                Some(ip.to_string())
            }
        }
        _ => None,
    }
}

fn match_listening_socket(
    inodes: &HashSet<u64>,
    listen_map: &HashMap<u64, (String, u16)>,
) -> Option<(String, u16)> {
    let mut best: Option<(String, u16)> = None;
    for inode in inodes {
        if let Some((host, port)) = listen_map.get(inode) {
            let replace = match &best {
                None => true,
                Some((_, bp)) => *port < *bp,
            };
            if replace {
                best = Some((host.clone(), *port));
            }
        }
    }
    best
}

pub fn format_endpoint_url(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("http://[{host}]:{port}")
    } else {
        format!("http://{host}:{port}")
    }
}

pub fn parse_cmdline_bytes(bytes: &[u8]) -> Vec<String> {
    bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

#[derive(Debug, Clone, Default)]
pub struct CmdlineInfo {
    pub mode: RunMode,
    pub model_hint: String,
    pub config_path: Option<String>,
    pub listen_host: Option<String>,
    pub listen_port: Option<u16>,
    pub port_hint: Option<u16>,
    pub gpus_hint: Option<String>,
}

fn clean_model_basename(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed)
        .to_string()
}

fn parse_port_from_bind(addr: &str) -> Option<u16> {
    let (_, port_s) = addr.rsplit_once(':')?;
    port_s.trim().parse::<u16>().ok().filter(|&p| p > 0)
}

fn is_secret_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--api-key" | "--api-keys" | "--token" | "--bearer" | "--auth-token" | "--hf-token"
    )
}

fn is_pr_bench_flag(flag: &str) -> bool {
    flag.strip_prefix("--pr")
        .and_then(|rest| rest.as_bytes().first())
        .map(|b| b.is_ascii_digit())
        .unwrap_or(false)
}

fn is_non_model_value_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--preset"
            | "--host"
            | "--cors-origins"
            | "--brain-dir"
            | "--layers"
            | "--parallel"
            | "--kv-shadow-ram-gib"
            | "--system-prefix-cache-mib"
            | "--prefix-cache-dir"
            | "--mtp-pruned-vocab"
            | "--max-seq"
            | "--max-context"
            | "--yarn-factor"
            | "--kv-mode"
            | "--embd-mmap"
            | "--kv-format"
            | "--expert-slots"
            | "--vram-reserve-mib"
            | "--prewarm"
            | "--ram-margin-gb"
            | "--dspark-conf"
            | "--coupled-draft-temp"
            | "--prefill-chunk"
            | "--candidate-mult"
            | "--dsa-recency-eps"
            | "--recency-eps"
            | "--dsa-head-filter"
            | "--lru-admit-hits"
            | "--ram-skip-w"
            | "--ablate"
            | "--ablate-scale"
            | "--focus-file"
            | "--focus-scale"
            | "--shield-policy"
            | "--shield-probe-file"
            | "--shield-countersteer-file"
            | "--shield-countersteer-scale"
            | "--shield-tier2-endpoint"
            | "--reasoning-effort"
            | "--max-new"
            | "--max-tokens"
            | "--temp"
            | "--temperature"
            | "--top-p"
            | "--top-k"
            | "--min-p"
            | "--repeat-penalty"
            | "--repetition-penalty"
            | "--presence-penalty"
            | "--frequency-penalty"
            | "--seed"
            | "--stop"
            | "--save-config"
            | "--bench-repeat"
            | "--bench-out"
            | "--prompt"
            | "--tile"
            | "--swiz"
            | "--hmma-stall"
            | "--func"
            | "--M"
            | "--N"
            | "--K"
            | "--iters"
            | "--gpu"
    )
}

fn is_cli_run_flag(flag: &str) -> bool {
    flag.starts_with("--verify-")
        || flag.starts_with("--audit-sass")
        || flag.starts_with("--sm120-")
        || flag.starts_with("--export-")
        || is_pr_bench_flag(flag)
        || matches!(
            flag,
            "--qwen35"
                | "--qwen35moe"
                | "--qwen35-verify"
                | "--qwen35moe-verify"
                | "--dense-gqa"
                | "--ds4-gen"
                | "--bench"
                | "--bench-tg"
                | "--bench-pp"
                | "--p2p-probe"
                | "--layer0-verify"
                | "--tok-test"
                | "--probe"
                | "--hmma16"
                | "--gemm"
                | "--gemv-suite"
                | "--pack-suite"
                | "--ns-suite"
                | "--suite-v2"
                | "--sass-suite"
                | "--sass-v3"
                | "--ternary-suite"
                | "--ds4-suite"
                | "--mla-ops-suite"
                | "--replay-experts"
                | "--replay-tree"
                | "--dump-ternary"
                | "--v3-one"
                | "--dump-v3"
                | "--sass-one"
                | "--dump-sass"
                | "--budget"
        )
}

fn looks_like_model_arg(arg: &str) -> bool {
    if arg.starts_with('-') || arg.is_empty() {
        return false;
    }
    let low = arg.to_ascii_lowercase();
    low.ends_with(".gguf") || low.ends_with(".safetensors")
}

/// Parse NUL-split `/proc/<pid>/cmdline` argv into safe non-secret discovery hints.
/// Secret flags (`--api-key`, `--api-keys`, `--token`, etc.) are consumed and discarded immediately.
pub fn parse_cmdline_info<F>(argv: &[String], mut load_cfg: F) -> CmdlineInfo
where
    F: FnMut(&str) -> (Option<String>, Option<u16>),
{
    let mut is_serve = false;
    let mut cli_label = String::new();
    let mut first_flag = String::new();
    let mut model_raw: Option<String> = None;
    let mut positional_model_raw: Option<String> = None;
    let mut port_hint: Option<u16> = None;
    let mut gpus_hint: Option<String> = None;
    let mut config_path: Option<String> = None;

    let mut i = 1usize; // skip argv[0]
    while i < argv.len() {
        let arg = argv[i].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v)),
            _ => (arg, None),
        };

        if is_secret_flag(flag) {
            // Immediately discard any secret value (both `--api-key VAL` and `--api-key=VAL`).
            if inline_val.is_none() && i + 1 < argv.len() {
                i += 1;
            }
            i += 1;
            continue;
        }

        if flag.starts_with("--") && first_flag.is_empty() && flag != "--config" && flag != "--gpus" && flag != "--port" && flag != "--host" && flag != "--bind" {
            first_flag = flag.trim_start_matches('-').to_string();
        }

        let take_val = |idx: &mut usize| -> Option<String> {
            if let Some(v) = inline_val {
                Some(v.to_string())
            } else if *idx + 1 < argv.len() {
                *idx += 1;
                Some(argv[*idx].clone())
            } else {
                None
            }
        };

        match flag {
            "--serve" => is_serve = true,
            "--serve-sm120" => {
                is_serve = true;
                if let Some(v) = inline_val {
                    if !v.is_empty() {
                        model_raw = Some(v.to_string());
                    }
                } else if i + 1 < argv.len() && !argv[i + 1].starts_with('-') {
                    i += 1;
                    model_raw = Some(argv[i].clone());
                }
            }
            "--model-dir" | "--model" => {
                if let Some(v) = take_val(&mut i) {
                    model_raw = Some(v);
                }
            }
            "--qwen35" | "--qwen35moe" | "--sm120-qwen35" | "--dense-gqa" => {
                if cli_label.is_empty() {
                    cli_label = flag.trim_start_matches('-').to_string();
                }
                if let Some(v) = take_val(&mut i) {
                    model_raw = Some(v);
                }
            }
            "--port" => {
                if let Some(v) = take_val(&mut i) {
                    port_hint = v.trim().parse::<u16>().ok().filter(|&p| p > 0);
                }
            }
            "--bind" => {
                if let Some(v) = take_val(&mut i) {
                    if let Some(p) = parse_port_from_bind(&v) {
                        port_hint = Some(p);
                    }
                }
            }
            "--gpus" => {
                if let Some(v) = take_val(&mut i) {
                    if !v.is_empty() {
                        gpus_hint = Some(v);
                    }
                }
            }
            "--config" => {
                if let Some(v) = take_val(&mut i) {
                    if !v.is_empty() {
                        config_path = Some(v);
                    }
                }
            }
            other if is_non_model_value_flag(other) => {
                if inline_val.is_none() && i + 1 < argv.len() {
                    i += 1;
                }
            }
            other if is_cli_run_flag(other) => {
                if cli_label.is_empty() {
                    cli_label = other.trim_start_matches('-').to_string();
                }
            }
            other if looks_like_model_arg(other) => {
                if positional_model_raw.is_none() {
                    positional_model_raw = Some(other.to_string());
                }
            }
            _ => {}
        }
        i += 1;
    }

    if model_raw.is_none() {
        model_raw = positional_model_raw;
    }

    if let Some(ref cfg_p) = config_path {
        let (cfg_model, cfg_port) = load_cfg(cfg_p);
        if model_raw.is_none() {
            model_raw = cfg_model;
        }
        if port_hint.is_none() {
            port_hint = cfg_port;
        }
    }

    let model_hint = model_raw
        .as_deref()
        .map(clean_model_basename)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if !is_serve && !cli_label.is_empty() {
                cli_label
            } else if !is_serve && !first_flag.is_empty() {
                first_flag
            } else {
                String::new()
            }
        });

    // Any matched dyalith process without --serve/--serve-sm120 defaults to CliRun.
    let mode = if is_serve {
        RunMode::Server
    } else {
        RunMode::CliRun
    };

    CmdlineInfo {
        mode,
        model_hint,
        config_path,
        listen_host: None,
        listen_port: None,
        port_hint,
        gpus_hint,
    }
}

fn parse_cpu_line(rest: &str) -> (u64, u64) {
    let vals: Vec<u64> = rest
        .split_whitespace()
        .take(8)
        .filter_map(|p| p.parse::<u64>().ok())
        .collect();
    if vals.len() >= 4 {
        let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
        (idle, vals.iter().sum())
    } else {
        (0, 0)
    }
}

fn delta_pct(cur: (u64, u64), prev: (u64, u64)) -> f64 {
    raw_pct(cur.0.saturating_sub(prev.0), cur.1.saturating_sub(prev.1))
}

fn raw_pct(di: u64, dt: u64) -> f64 {
    if dt == 0 {
        0.0
    } else {
        (100.0 * (1.0 - (di as f64 / dt as f64))).clamp(0.0, 100.0)
    }
}

/// Parse `nvidia-smi` `temperature.gpu` field — accepts both integer (`"42"`) and
/// Blackwell R620+ fractional Celsius (`"35.80"` -> `36`).
pub(crate) fn parse_gpu_temp_c(s: &str) -> u32 {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delta_pct_math() {
        assert!((delta_pct((50, 200), (0, 100)) - 50.0).abs() < 1e-6);
        assert!((delta_pct((100, 200), (0, 100)) - 0.0).abs() < 1e-6);
        assert!((delta_pct((0, 200), (0, 100)) - 100.0).abs() < 1e-6);
    }

    #[test]
    fn test_parse_gpu_temp_int_and_float() {
        assert_eq!(parse_gpu_temp_c("42"), 42);
        assert_eq!(parse_gpu_temp_c(" 35.80 "), 36);
        assert_eq!(parse_gpu_temp_c("48.40"), 48);
        assert_eq!(parse_gpu_temp_c("N/A"), 0);
        assert_eq!(parse_gpu_temp_c("-5.0"), 0);
    }

    #[test]
    fn test_is_dyalith_comm_matching() {
        assert!(is_dyalith_comm("dyalith"));
        assert!(is_dyalith_comm("dyalith-v040-be"));
        assert!(is_dyalith_comm("dyalith-qwen35"));
        assert!(is_dyalith_comm("volta-tc-nocuda"));
        assert!(is_dyalith_comm("volta-tc-bench"));
        assert!(is_dyalith_comm("/tmp/dyalith-long-benchmark-bin (deleted)"));
        assert!(!is_dyalith_comm("dyatop"));
        assert!(!is_dyalith_comm("dyatop-debug"));
        assert!(!is_dyalith_comm("python3"));
        assert!(!is_dyalith_comm("dyalith-run.sh"));

        // exe + comm combined matching
        assert!(is_dyalith_process("dyalith-long-bn", Some("dyalith-long-benchmark-bin (deleted)")));
        assert!(is_dyalith_process("renamed-worker", Some("dyalith-v041")));
        assert!(!is_dyalith_process("dyalith-bench", Some("bash")));
        assert!(!is_dyalith_process("dyalith", Some("rustc")));
        assert!(!is_dyalith_process("dyalith", Some("cargo")));
    }

    #[test]
    fn test_parse_gpu_apps_csv_and_proc_stat() {
        let csv = "\
            12345, /usr/local/bin/llama-bench, 9216\n\
            12345, /usr/local/bin/llama-bench, 9420\n\
            54321, /opt/dyalith/dyalith, 10240\n\
            77777, /usr/bin/python3, [N/A]\n";
        let apps = parse_gpu_apps_csv(csv);
        assert_eq!(apps.len(), 2);
        assert_eq!(
            apps[0],
            GpuApp {
                pid: 12345,
                name: "llama-bench".into(),
                mem_used_mib: 18636,
            }
        );
        assert_eq!(
            apps[1],
            GpuApp {
                pid: 77777,
                name: "python3".into(),
                mem_used_mib: 0,
            }
        );

        let stat = "42 (dyalith (v041)) R 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 987654 19 20";
        assert_eq!(parse_proc_stat_starttime_ticks(stat), Some(987654));
    }

    #[test]
    fn test_parse_proc_net_tcp_listen_v4_and_v6() {
        // Build endian-aware hex words for IPv4 & IPv6 tests.
        let v4_hex = |octets: [u8; 4]| format!("{:08X}", u32::from_ne_bytes(octets));
        let v6_hex = |bytes: [u8; 16]| {
            let mut s = String::with_capacity(32);
            for i in 0..4 {
                let mut w = [0u8; 4];
                w.copy_from_slice(&bytes[i * 4..(i + 1) * 4]);
                s.push_str(&format!("{:08X}", u32::from_ne_bytes(w)));
            }
            s
        };

        let sample_v4 = format!(
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n\
             0: {}:1F9F 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 424242 1 0\n\
             1: {}:1F9A 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 424243 1 0\n\
             2: {}:1F9B {}:C350 01 00000000:00000000 00:00000000 00000000  1000        0 424244 1 0\n\
             3: {}:46AA 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 0 1 0\n",
            v4_hex([0, 0, 0, 0]),     // 0.0.0.0:8095 LISTEN -> 127.0.0.1:8095
            v4_hex([127, 0, 0, 1]),   // 127.0.0.1:8090 LISTEN
            v4_hex([127, 0, 0, 1]),   // 127.0.0.1:8091 ESTABLISHED (must be ignored!)
            v4_hex([127, 0, 0, 1]),
            v4_hex([0, 0, 0, 0]),     // inode 0 (must be ignored!)
        );
        let m4 = parse_proc_net_tcp_listen(&sample_v4);
        assert_eq!(m4.len(), 2);
        assert_eq!(m4.get(&424242), Some(&("127.0.0.1".to_string(), 8095)));
        assert_eq!(m4.get(&424243), Some(&("127.0.0.1".to_string(), 8090)));
        assert!(!m4.contains_key(&424244));

        let v6_unspec = [0u8; 16];
        let v6_loopback = Ipv6Addr::LOCALHOST.octets();
        let v6_mapped = Ipv6Addr::new(0, 0, 0, 0, 0, 0xffff, 0x7f00, 0x0001).octets();
        let sample_v6 = format!(
            "  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n\
             0: {}:46AA 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 9001 1 0\n\
             1: {}:1FA0 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 9002 1 0\n\
             2: {}:1FA1 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 9003 1 0\n\
             3: {}:1FA2 00000000000000000000000000000000:0000 06 00000000:00000000 00:00000000 00000000 1000 0 9004 1 0\n",
            v6_hex(v6_unspec),   // :::18090 LISTEN -> 127.0.0.1:18090
            v6_hex(v6_loopback), // [::1]:8096 LISTEN -> ::1:8096
            v6_hex(v6_mapped),   // ::ffff:127.0.0.1:8097 LISTEN -> 127.0.0.1:8097
            v6_hex(v6_unspec),   // TIME_WAIT (must be ignored!)
        );
        let m6 = parse_proc_net_tcp_listen(&sample_v6);
        assert_eq!(m6.len(), 3);
        assert_eq!(m6.get(&9001), Some(&("127.0.0.1".to_string(), 18090)));
        assert_eq!(m6.get(&9002), Some(&("::1".to_string(), 8096)));
        assert_eq!(m6.get(&9003), Some(&("127.0.0.1".to_string(), 8097)));
        assert!(!m6.contains_key(&9004));
        assert_eq!(format_endpoint_url("::1", 8096), "http://[::1]:8096");
        assert_eq!(format_endpoint_url("127.0.0.1", 8095), "http://127.0.0.1:8095");
        assert_eq!(parse_socket_inode("socket:[424242]"), Some(424242));
        assert_eq!(parse_socket_inode("/dev/nvidia0"), None);
    }

    #[test]
    fn test_parse_cmdline_modes_and_secret_redaction() {
        let mk = |items: &[&str]| items.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let no_cfg = |_: &str| (None, None);

        // 1. --serve --port 8095 with --api-key SECRET (must NEVER leak!)
        let srv = mk(&[
            "dyalith",
            "--serve",
            "--model-dir",
            "/models/Qwen3.8-27B-UD-IQ4_XS.gguf",
            "--port",
            "8095",
            "--gpus",
            "0,1,2,3",
            "--api-key",
            "SECRET_KEY_12345",
        ]);
        let info = parse_cmdline_info(&srv, no_cfg);
        assert_eq!(info.mode, RunMode::Server);
        assert_eq!(info.model_hint, "Qwen3.8-27B-UD-IQ4_XS.gguf");
        assert_eq!(info.port_hint, Some(8095));
        assert_eq!(info.gpus_hint.as_deref(), Some("0,1,2,3"));
        assert!(!format!("{info:?}").contains("SECRET_KEY_12345"));

        // 2. Inline --api-key=SECRET and --bind host:port
        let srv_inline = mk(&[
            "dyalith",
            "--serve",
            "--api-key=TOP_SECRET_INLINE",
            "--bind=0.0.0.0:18090",
            "--config",
            "/etc/dyalith/config.json",
        ]);
        let info2 = parse_cmdline_info(&srv_inline, |p| {
            assert_eq!(p, "/etc/dyalith/config.json");
            (Some("/data/DeepSeek-V4.1-Flash-1214".to_string()), Some(8090))
        });
        assert_eq!(info2.mode, RunMode::Server);
        assert_eq!(info2.model_hint, "DeepSeek-V4.1-Flash-1214");
        assert_eq!(info2.port_hint, Some(18090)); // --bind overrides config port
        assert!(!format!("{info2:?}").contains("TOP_SECRET_INLINE"));

        // 3. CLI one-shot --qwen35
        let cli_q35 = mk(&[
            "dyalith-v040-bench",
            "--qwen35",
            "/models/Qwen3.8-27B-UD-IQ4_XS.gguf",
            "--gpus=0,1",
            "--api-key",
            "ANOTHER_SECRET",
        ]);
        let info3 = parse_cmdline_info(&cli_q35, no_cfg);
        assert_eq!(info3.mode, RunMode::CliRun);
        assert_eq!(info3.model_hint, "Qwen3.8-27B-UD-IQ4_XS.gguf");
        assert_eq!(info3.gpus_hint.as_deref(), Some("0,1"));
        assert!(!format!("{info3:?}").contains("ANOTHER_SECRET"));

        // 4. CLI one-shot --qwen35moe
        let cli_moe = mk(&["dyalith", "--qwen35moe", "/models/Qwen4-35B-A3B/"]);
        let info4 = parse_cmdline_info(&cli_moe, no_cfg);
        assert_eq!(info4.mode, RunMode::CliRun);
        assert_eq!(info4.model_hint, "Qwen4-35B-A3B");

        // 5. Verification CLI flag with no model path
        let cli_ver = mk(&["dyalith", "--verify-pascal"]);
        let info5 = parse_cmdline_info(&cli_ver, no_cfg);
        assert_eq!(info5.mode, RunMode::CliRun);
        assert_eq!(info5.model_hint, "verify-pascal");

        // 6. Blackwell --serve-sm120 server with positional GGUF and secret redaction
        let srv_sm120 = mk(&[
            "dyalith",
            "--serve-sm120",
            "/models/Qwen3.5-9B-Q4_K_M.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            "8097",
            "--api-key",
            "SECRET_SM120_TOKEN",
        ]);
        let info6 = parse_cmdline_info(&srv_sm120, no_cfg);
        assert_eq!(info6.mode, RunMode::Server);
        assert_eq!(info6.model_hint, "Qwen3.5-9B-Q4_K_M.gguf");
        assert_eq!(info6.port_hint, Some(8097));
        assert!(!format!("{info6:?}").contains("SECRET_SM120_TOKEN"));

        // 7. --serve-sm120 followed directly by a flag must not swallow the flag as model name
        let srv_sm120_flag = mk(&["dyalith", "--serve-sm120", "--port", "8098"]);
        let info7 = parse_cmdline_info(&srv_sm120_flag, no_cfg);
        assert_eq!(info7.mode, RunMode::Server);
        assert_eq!(info7.model_hint, "");
        assert_eq!(info7.port_hint, Some(8098));

        // 8. Combined model flag + --serve MUST remain Server while preserving model_hint & config_path
        let q35_srv = mk(&[
            "dyalith",
            "--qwen35",
            "/models/Qwen3.8-27B.gguf",
            "--serve",
            "--config",
            "/tmp/ds4-scale-config.json",
        ]);
        let info8 = parse_cmdline_info(&q35_srv, |p| {
            assert_eq!(p, "/tmp/ds4-scale-config.json");
            (None, Some(18092))
        });
        assert_eq!(info8.mode, RunMode::Server);
        assert_eq!(info8.model_hint, "Qwen3.8-27B.gguf");
        assert_eq!(info8.config_path.as_deref(), Some("/tmp/ds4-scale-config.json"));
        assert_eq!(info8.port_hint, Some(18092));

        // 9. Unknown non-serve flags default to CliRun (showing .gguf model or first --flag)
        let unk_gguf = mk(&["dyalith", "--custom-mode", "/models/test-model.gguf"]);
        let info9 = parse_cmdline_info(&unk_gguf, no_cfg);
        assert_eq!(info9.mode, RunMode::CliRun);
        assert_eq!(info9.model_hint, "test-model.gguf");

        let unk_flag = mk(&["dyalith", "--mystery-bench"]);
        let info10 = parse_cmdline_info(&unk_flag, no_cfg);
        assert_eq!(info10.mode, RunMode::CliRun);
        assert_eq!(info10.model_hint, "mystery-bench");

        // 10. --prefix-cache-dir / --preset / --bench-out must not be treated as --pr* bench flags or model paths
        let pfx = mk(&[
            "dyalith",
            "--serve",
            "--preset",
            "fast",
            "--prefix-cache-dir",
            "/tmp/pcache",
            "--bench-out",
            "/tmp/out.json",
            "--config",
            "/tmp/cfg.json",
        ]);
        let info11 = parse_cmdline_info(&pfx, no_cfg);
        assert_eq!(info11.mode, RunMode::Server);
        assert_eq!(info11.config_path.as_deref(), Some("/tmp/cfg.json"));
        assert_eq!(info11.model_hint, "");

        // 11. --pr24-verify IS a CliRun bench flag
        let pr24 = mk(&["dyalith", "--pr24-verify"]);
        let info12 = parse_cmdline_info(&pr24, no_cfg);
        assert_eq!(info12.mode, RunMode::CliRun);
        assert_eq!(info12.model_hint, "pr24-verify");

        // 12. NUL-byte splitting
        let raw = b"dyalith\0--qwen35\0/m/model.gguf\0\0";
        assert_eq!(
            parse_cmdline_bytes(raw),
            vec!["dyalith", "--qwen35", "/m/model.gguf"]
        );
    }
}
