//! Zero-cost static-dispatch GPU HAL and Linux sysfs topology discovery.

use std::fs;
use std::path::Path;

use dyalith_core::ir_contract::ControlPlaneKind;

use crate::volta_dev::{BatchOp, BatchStep, CardSummary, GpuBuffer, VoltaDevice};

const MAX_CPULIST_RANGE_LEN: usize = 1_048_576;

/// Hardware telemetry snapshot reported by a GPU backend.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuHwTelemetry {
    pub vram_total_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
    pub power_draw_w: Option<f32>,
    pub power_limit_w: Option<f32>,
    pub temp_c: Option<u32>,
}

/// CPU, memory, and GPU affinity descriptor for one Linux NUMA node.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NumaNodeInfo {
    pub node_id: usize,
    pub phys_cores: Vec<usize>,
    pub mem_total_bytes: u64,
    pub gpu_indices: Vec<usize>,
}

/// Directed interconnect capability estimate between two GPUs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GpuLinkEdge {
    pub src_gpu: usize,
    pub dst_gpu: usize,
    pub same_numa: bool,
    pub p2p_bar1_ok: bool,
    pub nvlink_ok: bool,
    pub est_bw_gb_s: f64,
}

/// Discovered host NUMA topology and inter-GPU links.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SystemTopology {
    pub numa_nodes: Vec<NumaNodeInfo>,
    pub gpu_links: Vec<GpuLinkEdge>,
}

/// Host CPU core placement plan for a GPU rank's driver and promotion threads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RankCorePlan {
    pub driver_core: Option<usize>,
    pub promo_core: Option<usize>,
    pub numa_node: Option<usize>,
}

/// Zero-cost static-dispatch hardware abstraction layer over a single GPU device.
pub trait GpuHal: Send + 'static {
    /// Opaque device buffer identifier.
    type BufId: Copy + Eq + Send + Sync + 'static;

    /// Host kernel-driver control plane backing this device.
    fn control_plane(&self) -> ControlPlaneKind;

    /// Card descriptor discovered during device initialization.
    fn card_info(&self) -> &CardSummary;

    /// Allocate device-local VRAM of at least `size` bytes.
    fn alloc_vram(&mut self, size: usize) -> Result<Self::BufId, String>;

    /// Allocate host-accessible pinned system memory of at least `size` bytes.
    fn alloc_sysmem(&mut self, size: usize) -> Result<Self::BufId, String>;

    /// Borrow buffer metadata and mapping for `id`.
    fn buf(&self, id: Self::BufId) -> &GpuBuffer;

    /// Mutably borrow buffer metadata and mapping for `id`.
    fn buf_mut(&mut self, id: Self::BufId) -> &mut GpuBuffer;

    /// Returns `true` when two independent hardware async copy engines are active.
    fn has_dual_ce(&self) -> bool;

    /// Synchronous hardware DMA copy from `src_va` to `dst_va`.
    fn dma_copy(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> Result<(), String>;

    /// Asynchronous hardware DMA copy on the primary copy engine.
    fn dma_copy_async(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32;

    /// Submit multiple asynchronous hardware DMA copies on the primary copy engine.
    fn dma_copy_batch_async(&mut self, transfers: &[(u64, u64, usize)]) -> u32;

    /// Submit multiple synchronous hardware DMA copies on the primary copy engine.
    fn dma_copy_batch_sync(&mut self, transfers: &[(u64, u64, usize)]) -> Result<(), String>;

    /// Asynchronous hardware DMA copy on the secondary copy engine.
    fn dma_copy_async_ch2(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32;

    /// Wait for an in-flight primary copy-engine token.
    fn dma_wait(&self, seq: u32) -> Result<(), String>;

    /// Wait for an in-flight secondary copy-engine token.
    fn dma2_wait(&self, seq: u32) -> Result<(), String>;

    /// Non-blocking completion check for a primary copy-engine token.
    fn dma_is_done(&self, seq: u32) -> bool;

    /// Submit a batched compute stream asynchronously and return its completion token.
    fn launch_batch_fast_async(&mut self, ops: &[BatchOp<'_>]) -> u32;

    /// Submit a mixed compute and semaphore command stream asynchronously.
    fn launch_steps_fast_async(&mut self, steps: &[BatchStep<'_>]) -> u32;

    /// Wait for an in-flight compute completion token.
    fn compute_wait(&self, seq: u32) -> Result<(), String>;

    /// Enable or disable pushbuffer replay and dependent-QMD chaining.
    fn set_replay_mode(&mut self, replay_enabled: bool, dependent_qmd_enabled: bool);

    /// Query live hardware telemetry (power, temperature, VRAM usage).
    fn telemetry(&self) -> Result<GpuHwTelemetry, String> {
        Err("native RM telemetry ioctl not wired on this backend".to_string())
    }
}

impl GpuHal for VoltaDevice {
    type BufId = usize;

    #[inline]
    fn control_plane(&self) -> ControlPlaneKind {
        if self.is_blackwell() || self.is_turing() || self.is_ampere() || self.is_ada() {
            ControlPlaneKind::OpenRmGsp
        } else if self.is_maxwell() {
            ControlPlaneKind::ProprietaryRmMaxwell
        } else if self.is_pascal() {
            ControlPlaneKind::ProprietaryRmPascal
        } else {
            ControlPlaneKind::ProprietaryRmVolta
        }
    }

    #[inline]
    fn card_info(&self) -> &CardSummary {
        &self.card
    }

    #[inline]
    fn alloc_vram(&mut self, size: usize) -> Result<Self::BufId, String> {
        VoltaDevice::alloc_vram(self, size)
    }

    #[inline]
    fn alloc_sysmem(&mut self, size: usize) -> Result<Self::BufId, String> {
        VoltaDevice::alloc_sysmem(self, size)
    }

    #[inline]
    fn buf(&self, id: Self::BufId) -> &GpuBuffer {
        VoltaDevice::buf(self, id)
    }

    #[inline]
    fn buf_mut(&mut self, id: Self::BufId) -> &mut GpuBuffer {
        VoltaDevice::buf_mut(self, id)
    }

    #[inline]
    fn has_dual_ce(&self) -> bool {
        VoltaDevice::has_dual_ce(self)
    }

    #[inline]
    fn dma_copy(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> Result<(), String> {
        VoltaDevice::dma_copy(self, dst_va, src_va, bytes)
    }

    #[inline]
    fn dma_copy_async(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32 {
        VoltaDevice::dma_copy_async(self, dst_va, src_va, bytes)
    }

    #[inline]
    fn dma_copy_batch_async(&mut self, transfers: &[(u64, u64, usize)]) -> u32 {
        VoltaDevice::dma_copy_batch_async(self, transfers)
    }

    #[inline]
    fn dma_copy_batch_sync(&mut self, transfers: &[(u64, u64, usize)]) -> Result<(), String> {
        VoltaDevice::dma_copy_batch_sync(self, transfers)
    }

    #[inline]
    fn dma_copy_async_ch2(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32 {
        VoltaDevice::dma_copy_async_ch2(self, dst_va, src_va, bytes)
    }

    #[inline]
    fn dma_wait(&self, seq: u32) -> Result<(), String> {
        VoltaDevice::dma_wait(self, seq)
    }

    #[inline]
    fn dma2_wait(&self, seq: u32) -> Result<(), String> {
        VoltaDevice::dma2_wait(self, seq)
    }

    #[inline]
    fn dma_is_done(&self, seq: u32) -> bool {
        VoltaDevice::dma_is_done(self, seq)
    }

    #[inline]
    fn launch_batch_fast_async(&mut self, ops: &[BatchOp<'_>]) -> u32 {
        VoltaDevice::launch_batch_fast_async(self, ops)
    }

    #[inline]
    fn launch_steps_fast_async(&mut self, steps: &[BatchStep<'_>]) -> u32 {
        VoltaDevice::launch_steps_fast_async(self, steps)
    }

    #[inline]
    fn compute_wait(&self, seq: u32) -> Result<(), String> {
        VoltaDevice::compute_wait(self, seq)
    }

    #[inline]
    fn set_replay_mode(&mut self, replay_enabled: bool, dependent_qmd_enabled: bool) {
        VoltaDevice::set_replay_mode(self, replay_enabled, dependent_qmd_enabled);
    }

    #[inline]
    fn telemetry(&self) -> Result<GpuHwTelemetry, String> {
        let (total, free) = VoltaDevice::query_vram_bytes(self)?;
        Ok(GpuHwTelemetry {
            vram_total_bytes: Some(total),
            vram_used_bytes: Some(total.saturating_sub(free)),
            power_draw_w: None,
            power_limit_w: None,
            temp_c: None,
        })
    }
}

/// Host NUMA and GPU-interconnect discovery interface.
pub trait TopologyDiscovery: Send + Sync {
    fn discover(&self) -> Result<SystemTopology, String>;
}

fn parse_cpu_id(raw: &str, full_spec: &str) -> Result<usize, String> {
    let s = raw.trim();
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid CPU id '{s}' in cpulist '{full_spec}'"));
    }
    s.parse::<usize>()
        .map_err(|e| format!("CPU id overflow '{s}' in cpulist '{full_spec}': {e}"))
}

/// Parse a Linux sysfs `cpulist` string (for example `"0-23,48-71"` or `"0,2,4"`).
///
/// An empty or whitespace-only string returns `Ok(Vec::new())`. Inverted ranges
/// (`"5-2"`), empty tokens (`"0,,2"`), non-digit tokens (`"abc"`), and oversized
/// ranges return `Err`.
pub fn parse_linux_cpulist(spec: &str) -> Result<Vec<usize>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut cpus = Vec::new();
    for token in trimmed.split(',') {
        let tok = token.trim();
        if tok.is_empty() {
            return Err(format!("empty token in cpulist '{spec}'"));
        }
        if let Some((start_s, end_s)) = tok.split_once('-') {
            let start = parse_cpu_id(start_s, spec)?;
            let end = parse_cpu_id(end_s, spec)?;
            if end < start {
                return Err(format!("inverted cpulist range '{tok}' in '{spec}'"));
            }
            let len = end
                .checked_sub(start)
                .and_then(|d| d.checked_add(1))
                .ok_or_else(|| format!("cpulist range overflow '{tok}' in '{spec}'"))?;
            if len > MAX_CPULIST_RANGE_LEN {
                return Err(format!("cpulist range '{tok}' exceeds max length {MAX_CPULIST_RANGE_LEN}"));
            }
            cpus.extend(start..=end);
        } else {
            cpus.push(parse_cpu_id(tok, spec)?);
        }
    }
    Ok(cpus)
}

fn parse_node_meminfo_total_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        let mut parts = line.split_whitespace();
        while let Some(tok) = parts.next() {
            if tok == "MemTotal:" {
                let kb = parts.next()?.parse::<u64>().ok()?;
                let unit = parts.next()?;
                if unit == "kB" {
                    return kb.checked_mul(1024);
                }
                return None;
            }
        }
    }
    None
}

fn discover_sysfs_topology_at(node_root: &Path) -> Result<SystemTopology, String> {
    let entries = fs::read_dir(node_root)
        .map_err(|e| format!("failed to read {}: {e}", node_root.display()))?;

    let mut nodes: Vec<(usize, std::path::PathBuf)> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to iterate {}: {e}", node_root.display()))?;
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let Some(suffix) = name.strip_prefix("node") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let node_id = suffix
            .parse::<usize>()
            .map_err(|e| format!("invalid NUMA node directory '{name}': {e}"))?;
        nodes.push((node_id, entry.path()));
    }

    if nodes.is_empty() {
        return Err(format!("no NUMA node directories found under {}", node_root.display()));
    }
    nodes.sort_unstable_by_key(|(id, _)| *id);

    let mut numa_nodes = Vec::with_capacity(nodes.len());
    for (node_id, node_path) in nodes {
        let cpulist_path = node_path.join("cpulist");
        let raw_cpulist = fs::read_to_string(&cpulist_path)
            .map_err(|e| format!("failed to read {}: {e}", cpulist_path.display()))?;
        let phys_cores = parse_linux_cpulist(&raw_cpulist)
            .map_err(|e| format!("invalid cpulist in {}: {e}", cpulist_path.display()))?;

        let mem_total_bytes = fs::read_to_string(node_path.join("meminfo"))
            .ok()
            .and_then(|s| parse_node_meminfo_total_bytes(&s))
            .unwrap_or(0);

        numa_nodes.push(NumaNodeInfo {
            node_id,
            phys_cores,
            mem_total_bytes,
            gpu_indices: Vec::new(),
        });
    }

    Ok(SystemTopology {
        numa_nodes,
        gpu_links: Vec::new(),
    })
}

/// Host topology discovery backed by Linux sysfs (`/sys/devices/system/node/node*/cpulist`).
///
/// Returns `Err` if sysfs is unavailable or contains unparseable data; never
/// guesses GPU-to-NUMA placement from device minor numbers.
pub struct LinuxSysfsTopology;

impl TopologyDiscovery for LinuxSysfsTopology {
    fn discover(&self) -> Result<SystemTopology, String> {
        discover_sysfs_topology_at(Path::new("/sys/devices/system/node"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::ir_contract::ARCH_SM70_VOLTA;

    fn assert_gpu_hal<H: GpuHal>() {}
    fn assert_topology_discovery<T: TopologyDiscovery>() {}

    #[test]
    fn parse_linux_cpulist_ranges_singles_empty_and_malformed() {
        let dual: Vec<usize> = (0..=23).chain(48..=71).collect();
        assert_eq!(parse_linux_cpulist("0-23,48-71").unwrap(), dual);
        assert_eq!(parse_linux_cpulist("0,2,4").unwrap(), vec![0, 2, 4]);
        assert_eq!(parse_linux_cpulist("7").unwrap(), vec![7]);
        assert_eq!(parse_linux_cpulist("3-3").unwrap(), vec![3]);
        assert_eq!(parse_linux_cpulist("").unwrap(), Vec::<usize>::new());
        assert_eq!(parse_linux_cpulist("  \n\t ").unwrap(), Vec::<usize>::new());
        assert_eq!(parse_linux_cpulist(" 0 - 2 , 5 \n").unwrap(), vec![0, 1, 2, 5]);

        for bad in [
            "5-2",
            "abc",
            "0-",
            "-3",
            "-",
            "0-1-2",
            "0,,2",
            ",0",
            "0,",
            "+1",
            "0-99999999",
        ] {
            assert!(
                parse_linux_cpulist(bad).is_err(),
                "expected error for malformed cpulist '{bad}'"
            );
        }
    }

    #[test]
    fn volta_control_plane_is_proprietary_rm() {
        assert_eq!(
            ARCH_SM70_VOLTA.control_plane,
            ControlPlaneKind::ProprietaryRmVolta
        );
    }

    #[test]
    fn static_dispatch_trait_bounds_hold() {
        assert_gpu_hal::<VoltaDevice>();
        assert_topology_discovery::<LinuxSysfsTopology>();
    }

    #[test]
    fn sysfs_meminfo_and_missing_root_behave_honestly() {
        let sample = "Node 0 MemTotal:       131914724 kB\nNode 0 MemFree: 1024 kB\n";
        assert_eq!(
            parse_node_meminfo_total_bytes(sample),
            Some(131_914_724u64 * 1024)
        );
        assert_eq!(parse_node_meminfo_total_bytes("Node 0 MemFree: 1024 kB\n"), None);
        assert!(discover_sysfs_topology_at(Path::new("/nonexistent/volta_sysfs_node")).is_err());
    }
}
