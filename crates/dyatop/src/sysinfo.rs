//! Read-only Linux /proc + nvidia-smi hardware and zero-CUDA process verifier.
//! Never writes to hardware or modifies GPU state.

use std::collections::HashMap;
use std::fs;
use std::process::Command;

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

#[derive(Debug, Clone, Default)]
pub struct ProcProof {
    pub pid: Option<u32>,
    pub cuda_maps: usize,
    pub nvidia_fds: usize,
    pub rss_gib: f64,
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

    pub fn inspect_dyalith_proc(&self) -> ProcProof {
        let Ok(entries) = fs::read_dir("/proc") else {
            return ProcProof::default();
        };
        let mut target_pid = None;
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(s) = name.to_str() else { continue };
            let Ok(pid) = s.parse::<u32>() else { continue };
            let comm = fs::read_to_string(format!("/proc/{pid}/comm"))
                .unwrap_or_default()
                .trim()
                .to_string();
            if comm == "dyalith" || comm == "volta-tc-nocuda" {
                target_pid = Some(pid);
                break;
            }
        }
        let Some(pid) = target_pid else {
            return ProcProof::default();
        };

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

        let mut nvidia_fds = 0usize;
        if let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) {
            for fd in fds.flatten() {
                if let Ok(link) = fs::read_link(fd.path()) {
                    if link.to_string_lossy().starts_with("/dev/nvidia") {
                        nvidia_fds += 1;
                    }
                }
            }
        }

        let mut rss_gib = 0.0;
        if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|x| x.parse::<f64>().ok()) {
                        rss_gib = kb / (1024.0 * 1024.0);
                    }
                    break;
                }
            }
        }

        ProcProof {
            pid: Some(pid),
            cuda_maps,
            nvidia_fds,
            rss_gib,
        }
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
}
