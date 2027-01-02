//! Pure-Rust `/sys/class/kfd/kfd/topology/nodes/*` discovery parser.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - Linux kernel `drivers/gpu/drm/amd/amdkfd/kfd_topology.c` sysfs schema.
//! - Linux kernel `include/uapi/linux/kfd_sysfs.h` (`HSA_CAP_*`, `HSA_MEM_HEAP_TYPE_*`, `HSA_IOLINK_*`).

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use dyalith_core::ir_contract::{
    ArchCaps, ARCH_GFX1030_RDNA2, ARCH_GFX1100_RDNA3, ARCH_GFX1200_RDNA4, ARCH_GFX906_VEGA20,
    ARCH_GFX90A_CDNA2, ARCH_GFX942_CDNA3, ARCH_GFX950_CDNA4,
};

// `kfd_sysfs.h` constants
pub const HSA_CAP_DOORBELL_TYPE_TOTALBITS_MASK: u32 = 0x0000_3000;
pub const HSA_CAP_DOORBELL_TYPE_TOTALBITS_SHIFT: u32 = 12;
pub const HSA_CAP_DOORBELL_TYPE_PRE_1_0: u32 = 0x0;
pub const HSA_CAP_DOORBELL_TYPE_1_0: u32 = 0x1;
pub const HSA_CAP_DOORBELL_TYPE_2_0: u32 = 0x2;

pub const HSA_MEM_HEAP_TYPE_SYSTEM: u32 = 0;
pub const HSA_MEM_HEAP_TYPE_FB_PUBLIC: u32 = 1;
pub const HSA_MEM_HEAP_TYPE_FB_PRIVATE: u32 = 2;
pub const HSA_MEM_HEAP_TYPE_GPU_GDS: u32 = 3;
pub const HSA_MEM_HEAP_TYPE_GPU_LDS: u32 = 4;
pub const HSA_MEM_HEAP_TYPE_GPU_SCRATCH: u32 = 5;

pub const HSA_IOLINK_TYPE_PCIEXPRESS: u32 = 2;
pub const HSA_IOLINK_TYPE_XGMI: u32 = 11;
pub const HSA_IOLINK_FLAGS_NO_PEER_TO_PEER_DMA: u32 = 1 << 4;

/// Default Linux sysfs root for upstream `amdkfd` topology.
pub const KFD_TOPOLOGY_NODES_ROOT: &str = "/sys/class/kfd/kfd/topology/nodes";

/// Decoded `gfx_target_version` (`major * 10000 + minor * 100 + stepping` in KFD sysfs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GfxTargetVersion {
    pub raw: u32,
    pub major: u32,
    pub minor: u32,
    pub stepping: u32,
}

impl GfxTargetVersion {
    /// Decode a raw KFD `gfx_target_version` decimal integer (e.g. `90006` -> `9.0.6`, `90402` -> `9.4.2`).
    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        let major = raw / 10_000;
        let rem = raw % 10_000;
        let minor = rem / 100;
        let stepping = rem % 100;
        Self {
            raw,
            major,
            minor,
            stepping,
        }
    }

    /// Map decoded `(major, minor, stepping)` to Dyalith's canonical `arch_tag` if supported.
    pub const fn arch_tag(self) -> Option<&'static str> {
        match (self.major, self.minor, self.stepping) {
            (9, 0, 6) => Some("gfx906"),
            (9, 0, 10) => Some("gfx90a"),
            (9, 4, 2) => Some("gfx942"),
            (9, 5, 0) => Some("gfx950"),
            (10, 3, 0) => Some("gfx1030"),
            (11, 0, 0) => Some("gfx1100"),
            (12, 0, 0) => Some("gfx1200"),
            _ => None,
        }
    }

    /// Map decoded version to its static [`ArchCaps`] template descriptor.
    pub const fn arch_caps(self) -> Option<ArchCaps> {
        match (self.major, self.minor, self.stepping) {
            (9, 0, 6) => Some(ARCH_GFX906_VEGA20),
            (9, 0, 10) => Some(ARCH_GFX90A_CDNA2),
            (9, 4, 2) => Some(ARCH_GFX942_CDNA3),
            (9, 5, 0) => Some(ARCH_GFX950_CDNA4),
            (10, 3, 0) => Some(ARCH_GFX1030_RDNA2),
            (11, 0, 0) => Some(ARCH_GFX1100_RDNA3),
            (12, 0, 0) => Some(ARCH_GFX1200_RDNA4),
            _ => None,
        }
    }
}

/// Parsed memory bank entry from `nodes/<id>/mem_banks/<idx>/properties`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KfdMemBank {
    pub index: u32,
    pub heap_type: u32,
    pub size_in_bytes: u64,
    pub flags: u32,
    pub width_bits: u32,
    pub mem_clk_max_mhz: u32,
}

impl KfdMemBank {
    /// Returns `true` for device-local HBM/GDDR VRAM banks (`FB_PUBLIC` or `FB_PRIVATE`).
    #[inline]
    pub const fn is_vram(&self) -> bool {
        self.heap_type == HSA_MEM_HEAP_TYPE_FB_PUBLIC
            || self.heap_type == HSA_MEM_HEAP_TYPE_FB_PRIVATE
    }
}

/// Parsed interconnect link entry from `nodes/<id>/io_links/<idx>/properties`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KfdIoLink {
    pub index: u32,
    pub link_type: u32,
    pub version_major: u32,
    pub version_minor: u32,
    pub node_from: u32,
    pub node_to: u32,
    pub weight: u32,
    pub min_latency: u32,
    pub max_latency: u32,
    pub min_bandwidth_mb_s: u32,
    pub max_bandwidth_mb_s: u32,
    pub recommended_transfer_size: u32,
    pub flags: u32,
}

impl KfdIoLink {
    /// Returns `true` when this link is an AMD XGMI (Infinity Fabric) peer link.
    #[inline]
    pub const fn is_xgmi(&self) -> bool {
        self.link_type == HSA_IOLINK_TYPE_XGMI
    }

    /// Returns `true` when this link is PCI Express.
    #[inline]
    pub const fn is_pcie(&self) -> bool {
        self.link_type == HSA_IOLINK_TYPE_PCIEXPRESS
    }

    /// Returns `true` when peer-to-peer DMA is not blocked by `HSA_IOLINK_FLAGS_NO_PEER_TO_PEER_DMA`.
    #[inline]
    pub const fn supports_p2p(&self) -> bool {
        (self.flags & HSA_IOLINK_FLAGS_NO_PEER_TO_PEER_DMA) == 0
    }
}

/// Complete parsed KFD topology node (CPU or GPU).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KfdNode {
    pub node_id: u32,
    pub gpu_id: u32,
    pub name: String,
    pub gfx_target_version: GfxTargetVersion,
    pub simd_count: u32,
    pub simd_per_cu: u32,
    pub array_count: u32,
    pub simd_arrays_per_engine: u32,
    pub wave_front_size: u32,
    pub lds_size_in_kb: u32,
    pub max_waves_per_simd: u32,
    pub drm_render_minor: Option<u32>,
    pub capability: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub location_id: u32,
    pub domain: u32,
    pub hive_id: u64,
    pub cwsr_size: u64,
    pub ctl_stack_size: u32,
    pub num_xcc: u32,
    pub max_engine_clk_fcompute_mhz: u32,
    pub mem_banks: Vec<KfdMemBank>,
    pub io_links: Vec<KfdIoLink>,
}

impl KfdNode {
    /// Returns `true` if this node represents a GPU compute agent (`gpu_id != 0`).
    #[inline]
    pub const fn is_gpu(&self) -> bool {
        self.gpu_id != 0
    }

    /// Effective XCC die count (`num_xcc` sysfs value, defaulting to `1` when zero/absent).
    #[inline]
    pub const fn effective_num_xcc(&self) -> u32 {
        if self.num_xcc == 0 {
            1
        } else {
            self.num_xcc
        }
    }

    /// Human-readable product name for known AMD PCI device IDs (e.g. `0x75a0` -> MI350X).
    pub const fn device_name(&self) -> Option<&'static str> {
        match self.device_id {
            0x75a0 => Some("AMD Instinct MI350X"),
            0x75a3 => Some("AMD Instinct MI355X"),
            0x74a0 => Some("AMD Instinct MI300A"),
            0x74a1 => Some("AMD Instinct MI300X"),
            0x74a2 => Some("AMD Instinct MI308X"),
            0x74a5 => Some("AMD Instinct MI325X"),
            0x7408 => Some("AMD Instinct MI250X"),
            0x740c => Some("AMD Instinct MI250/MI250X"),
            0x740f => Some("AMD Instinct MI210"),
            0x66a1 => Some("AMD Radeon VII / Instinct MI50"),
            _ => None,
        }
    }

    /// Compute unit count (`simd_count / simd_per_cu`), falling back to `simd_count / 4` when `simd_per_cu == 0`.
    #[inline]
    pub const fn cu_count(&self) -> u32 {
        let div = if self.simd_per_cu == 0 {
            4
        } else {
            self.simd_per_cu
        };
        self.simd_count / div
    }

    /// Doorbell ABI version decoded from `HSA_CAP_DOORBELL_TYPE_*` bits `[13:12]`.
    #[inline]
    pub const fn doorbell_type(&self) -> u32 {
        (self.capability & HSA_CAP_DOORBELL_TYPE_TOTALBITS_MASK)
            >> HSA_CAP_DOORBELL_TYPE_TOTALBITS_SHIFT
    }

    /// Total device-local VRAM bytes summed across `FB_PUBLIC`/`FB_PRIVATE` banks.
    pub fn total_vram_bytes(&self) -> u64 {
        self.mem_banks
            .iter()
            .filter(|b| b.is_vram())
            .map(|b| b.size_in_bytes)
            .fold(0u64, u64::saturating_add)
    }

    /// Widest reported VRAM bus width in bits across `FB_PUBLIC`/`FB_PRIVATE` banks.
    pub fn vram_bus_width_bits(&self) -> u32 {
        self.mem_banks
            .iter()
            .filter(|b| b.is_vram())
            .map(|b| b.width_bits)
            .max()
            .unwrap_or(0)
    }

    /// Linux DRM render node path (`/dev/dri/renderD<minor>`) for this GPU.
    pub fn render_node_path(&self) -> Option<String> {
        self.drm_render_minor
            .map(|m| format!("/dev/dri/renderD{m}"))
    }

    /// Returns `ArchCaps` with runtime-discovered CU count populated in `sm_count`.
    pub fn arch_caps(&self) -> Option<ArchCaps> {
        self.gfx_target_version.arch_caps().map(|mut c| {
            c.sm_count = Some(self.cu_count());
            c
        })
    }
}

/// Summary of peer interconnect path between two KFD nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerLinkRoute {
    pub from_node: u32,
    pub to_node: u32,
    pub hops: u32,
    pub is_xgmi: bool,
    pub p2p_supported: bool,
    pub bottleneck_bw_mb_s: u32,
    pub total_weight: u32,
}

/// Parsed snapshot of all `/sys/class/kfd/kfd/topology/nodes/*` entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KfdTopology {
    pub nodes: Vec<KfdNode>,
}

impl KfdTopology {
    /// Discover live host KFD topology from `/sys/class/kfd/kfd/topology/nodes`,
    /// skipping container-isolated nodes returning `EPERM`/`EACCES`/`ENOENT` or lacking
    /// an exposed `/dev/dri/renderD<minor>` device.
    pub fn discover_system() -> Result<Self, String> {
        Self::discover_at_with_options(Path::new(KFD_TOPOLOGY_NODES_ROOT), true)
    }

    /// Parse KFD topology rooted at `nodes_root` (enables deterministic mock-sysfs testing
    /// without checking host `/dev/dri/renderD*` nodes).
    pub fn discover_at(nodes_root: &Path) -> Result<Self, String> {
        Self::discover_at_with_options(nodes_root, false)
    }

    /// Parse KFD topology rooted at `nodes_root`, optionally filtering GPU nodes whose
    /// `/dev/dri/renderD<minor>` device node does not exist inside the container.
    pub fn discover_at_with_options(
        nodes_root: &Path,
        check_render_nodes: bool,
    ) -> Result<Self, String> {
        let entries = fs::read_dir(nodes_root)
            .map_err(|e| format!("failed to read {}: {e}", nodes_root.display()))?;

        let mut dirs: Vec<(u32, std::path::PathBuf)> = Vec::new();
        for ent in entries {
            let ent = ent.map_err(|e| format!("failed to iterate {}: {e}", nodes_root.display()))?;
            let os_name = ent.file_name();
            let Some(name) = os_name.to_str() else {
                continue;
            };
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let node_id = name
                .parse::<u32>()
                .map_err(|e| format!("invalid KFD node directory '{name}': {e}"))?;
            dirs.push((node_id, ent.path()));
        }
        dirs.sort_unstable_by_key(|(id, _)| *id);

        let mut nodes = Vec::with_capacity(dirs.len());
        for (node_id, dir) in dirs {
            if let Some(node) = parse_node_dir(node_id, &dir, check_render_nodes)? {
                nodes.push(node);
            }
        }
        Ok(Self { nodes })
    }

    /// Return only GPU compute nodes (`gpu_id != 0`), sorted by `node_id`.
    pub fn gpu_nodes(&self) -> Vec<&KfdNode> {
        self.nodes.iter().filter(|n| n.is_gpu()).collect()
    }

    /// Find the minimum-hop peer route between `from_node` and `to_node` using BFS/Dijkstra over `io_links`.
    pub fn find_peer_route(&self, from_node: u32, to_node: u32) -> Option<PeerLinkRoute> {
        if from_node == to_node {
            return Some(PeerLinkRoute {
                from_node,
                to_node,
                hops: 0,
                is_xgmi: false,
                p2p_supported: true,
                bottleneck_bw_mb_s: u32::MAX,
                total_weight: 0,
            });
        }
        // Simple shortest-hop search with best-bandwidth tie-breaking (topology graphs are small).
        let max_hops = self.nodes.len();
        let mut best: Option<PeerLinkRoute> = None;
        let mut frontier: Vec<(u32, u32, bool, bool, u32, u32)> =
            vec![(from_node, 0, true, true, u32::MAX, 0)];
        let mut visited: Vec<(u32, u32)> = vec![(from_node, 0)];

        while !frontier.is_empty() {
            let mut next = Vec::new();
            for (cur, hops, all_xgmi, all_p2p, bw, weight) in frontier {
                if hops as usize >= max_hops {
                    continue;
                }
                let Some(node) = self.nodes.iter().find(|n| n.node_id == cur) else {
                    continue;
                };
                for link in &node.io_links {
                    let nhops = hops + 1;
                    let n_xgmi = all_xgmi && link.is_xgmi();
                    let n_p2p = all_p2p && link.supports_p2p();
                    let nbw = if link.max_bandwidth_mb_s > 0 {
                        bw.min(link.max_bandwidth_mb_s)
                    } else {
                        bw
                    };
                    let nweight = weight.saturating_add(link.weight);
                    if link.node_to == to_node {
                        let cand = PeerLinkRoute {
                            from_node,
                            to_node,
                            hops: nhops,
                            is_xgmi: n_xgmi,
                            p2p_supported: n_p2p,
                            bottleneck_bw_mb_s: if nbw == u32::MAX { 0 } else { nbw },
                            total_weight: nweight,
                        };
                        let replace = match best {
                            None => true,
                            Some(cur_best) => {
                                cand.hops < cur_best.hops
                                    || (cand.hops == cur_best.hops
                                        && cand.is_xgmi && !cur_best.is_xgmi)
                                    || (cand.hops == cur_best.hops
                                        && cand.is_xgmi == cur_best.is_xgmi
                                        && cand.bottleneck_bw_mb_s > cur_best.bottleneck_bw_mb_s)
                            }
                        };
                        if replace {
                            best = Some(cand);
                        }
                    } else if best.map_or(true, |b| nhops < b.hops) {
                        let seen_better = visited
                            .iter()
                            .any(|(nid, h)| *nid == link.node_to && *h <= nhops);
                        if !seen_better {
                            visited.push((link.node_to, nhops));
                            next.push((link.node_to, nhops, n_xgmi, n_p2p, nbw, nweight));
                        }
                    }
                }
            }
            frontier = next;
        }
        best
    }
}

#[inline]
fn is_skippable_io_err(err: &std::io::Error) -> bool {
    matches!(err.kind(), ErrorKind::PermissionDenied | ErrorKind::NotFound)
}

fn read_to_string_opt(path: &Path) -> Result<Option<String>, String> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if is_skippable_io_err(&e) => Ok(None),
        Err(e) => Err(format!("failed to read {}: {e}", path.display())),
    }
}

fn parse_kv_file_opt(path: &Path) -> Result<Option<Vec<(String, u64)>>, String> {
    let Some(text) = read_to_string_opt(path)? else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_s) = parts.next() else {
            return Err(format!("missing value for key '{key}' in {}", path.display()));
        };
        let val = if let Some(hex) = val_s.strip_prefix("0x").or_else(|| val_s.strip_prefix("0X")) {
            u64::from_str_radix(hex, 16)
        } else {
            val_s.parse::<u64>()
        }
        .map_err(|e| format!("invalid integer '{val_s}' for key '{key}' in {}: {e}", path.display()))?;
        out.push((key.to_string(), val));
    }
    Ok(Some(out))
}

fn lookup(kvs: &[(String, u64)], key: &str) -> u64 {
    kvs.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
        .unwrap_or(0)
}

fn parse_indexed_subdirs_opt(parent: &Path) -> Result<Option<Vec<(u32, std::path::PathBuf)>>, String> {
    let entries = match fs::read_dir(parent) {
        Ok(rd) => rd,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Some(Vec::new())),
        Err(e) if e.kind() == ErrorKind::PermissionDenied => return Ok(None),
        Err(e) => return Err(format!("failed to read {}: {e}", parent.display())),
    };
    let mut items = Vec::new();
    for ent in entries {
        let ent = match ent {
            Ok(e) => e,
            Err(e) if is_skippable_io_err(&e) => return Ok(None),
            Err(e) => return Err(format!("failed to iterate {}: {e}", parent.display())),
        };
        let os_name = ent.file_name();
        let Some(name) = os_name.to_str() else {
            continue;
        };
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let idx = name
            .parse::<u32>()
            .map_err(|e| format!("invalid index dir '{name}' under {}: {e}", parent.display()))?;
        items.push((idx, ent.path()));
    }
    items.sort_unstable_by_key(|(idx, _)| *idx);
    Ok(Some(items))
}

fn parse_node_dir(
    node_id: u32,
    dir: &Path,
    check_render_node: bool,
) -> Result<Option<KfdNode>, String> {
    // Containerized runtimes (e.g. single-GPU passthrough on an 8-GPU host) expose all
    // node directories under /sys/class/kfd/kfd/topology/nodes but return EPERM on hidden GPUs.
    let Some(gpu_id_text) = read_to_string_opt(&dir.join("gpu_id"))? else {
        return Ok(None);
    };
    let gpu_id = gpu_id_text
        .trim()
        .parse::<u32>()
        .map_err(|e| format!("invalid gpu_id in {}: {e}", dir.display()))?;

    let name = read_to_string_opt(&dir.join("name"))?
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    let Some(props) = parse_kv_file_opt(&dir.join("properties"))? else {
        return Ok(None);
    };
    let render_minor_raw = lookup(&props, "drm_render_minor") as u32;
    let drm_render_minor = if render_minor_raw == 0 {
        None
    } else {
        Some(render_minor_raw)
    };
    if check_render_node && gpu_id != 0 {
        if let Some(minor) = drm_render_minor {
            if !Path::new(&format!("/dev/dri/renderD{minor}")).exists() {
                return Ok(None);
            }
        }
    }

    let mut mem_banks = Vec::new();
    let Some(bank_dirs) = parse_indexed_subdirs_opt(&dir.join("mem_banks"))? else {
        return Ok(None);
    };
    for (idx, bank_dir) in bank_dirs {
        let Some(bprops) = parse_kv_file_opt(&bank_dir.join("properties"))? else {
            return Ok(None);
        };
        mem_banks.push(KfdMemBank {
            index: idx,
            heap_type: lookup(&bprops, "heap_type") as u32,
            size_in_bytes: lookup(&bprops, "size_in_bytes"),
            flags: lookup(&bprops, "flags") as u32,
            width_bits: lookup(&bprops, "width") as u32,
            mem_clk_max_mhz: lookup(&bprops, "mem_clk_max") as u32,
        });
    }

    let mut io_links = Vec::new();
    let Some(link_dirs) = parse_indexed_subdirs_opt(&dir.join("io_links"))? else {
        return Ok(None);
    };
    for (idx, link_dir) in link_dirs {
        let Some(lprops) = parse_kv_file_opt(&link_dir.join("properties"))? else {
            return Ok(None);
        };
        io_links.push(KfdIoLink {
            index: idx,
            link_type: lookup(&lprops, "type") as u32,
            version_major: lookup(&lprops, "version_major") as u32,
            version_minor: lookup(&lprops, "version_minor") as u32,
            node_from: lookup(&lprops, "node_from") as u32,
            node_to: lookup(&lprops, "node_to") as u32,
            weight: lookup(&lprops, "weight") as u32,
            min_latency: lookup(&lprops, "min_latency") as u32,
            max_latency: lookup(&lprops, "max_latency") as u32,
            min_bandwidth_mb_s: lookup(&lprops, "min_bandwidth") as u32,
            max_bandwidth_mb_s: lookup(&lprops, "max_bandwidth") as u32,
            recommended_transfer_size: lookup(&lprops, "recommended_transfer_size") as u32,
            flags: lookup(&lprops, "flags") as u32,
        });
    }

    Ok(Some(KfdNode {
        node_id,
        gpu_id,
        name,
        gfx_target_version: GfxTargetVersion::from_raw(lookup(&props, "gfx_target_version") as u32),
        simd_count: lookup(&props, "simd_count") as u32,
        simd_per_cu: lookup(&props, "simd_per_cu") as u32,
        array_count: lookup(&props, "array_count") as u32,
        simd_arrays_per_engine: lookup(&props, "simd_arrays_per_engine") as u32,
        wave_front_size: lookup(&props, "wave_front_size") as u32,
        lds_size_in_kb: lookup(&props, "lds_size_in_kb") as u32,
        max_waves_per_simd: lookup(&props, "max_waves_per_simd") as u32,
        drm_render_minor,
        capability: lookup(&props, "capability") as u32,
        vendor_id: lookup(&props, "vendor_id") as u32,
        device_id: lookup(&props, "device_id") as u32,
        location_id: lookup(&props, "location_id") as u32,
        domain: lookup(&props, "domain") as u32,
        hive_id: lookup(&props, "hive_id"),
        cwsr_size: lookup(&props, "cwsr_size"),
        ctl_stack_size: lookup(&props, "ctl_stack_size") as u32,
        num_xcc: lookup(&props, "num_xcc") as u32,
        max_engine_clk_fcompute_mhz: lookup(&props, "max_engine_clk_fcompute") as u32,
        mem_banks,
        io_links,
    }))
}

/// Build and parse a realistic mock dual-MI300X + CPU topology under a temp directory.
#[cfg(test)]
pub(crate) fn write_mock_node(
    root: &Path,
    node_id: u32,
    gpu_id: u32,
    props: &str,
    mem_banks: &[&str],
    io_links: &[&str],
) {
    let nd = root.join(node_id.to_string());
    fs::create_dir_all(&nd).unwrap();
    fs::write(nd.join("gpu_id"), format!("{gpu_id}\n")).unwrap();
    fs::write(nd.join("properties"), props).unwrap();
    for (i, bank) in mem_banks.iter().enumerate() {
        let bd = nd.join("mem_banks").join(i.to_string());
        fs::create_dir_all(&bd).unwrap();
        fs::write(bd.join("properties"), bank).unwrap();
    }
    for (i, link) in io_links.iter().enumerate() {
        let ld = nd.join("io_links").join(i.to_string());
        fs::create_dir_all(&ld).unwrap();
        fs::write(ld.join("properties"), link).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn gfx_target_version_maps_all_seven_architectures() {
        let cases = [
            (90006, 9, 0, 6, "gfx906"),
            (90010, 9, 0, 10, "gfx90a"),
            (90402, 9, 4, 2, "gfx942"),
            (90500, 9, 5, 0, "gfx950"),
            (100300, 10, 3, 0, "gfx1030"),
            (110000, 11, 0, 0, "gfx1100"),
            (120000, 12, 0, 0, "gfx1200"),
        ];
        for (raw, maj, min, step, tag) in cases {
            let v = GfxTargetVersion::from_raw(raw);
            assert_eq!((v.major, v.minor, v.stepping), (maj, min, step));
            assert_eq!(v.arch_tag(), Some(tag));
            assert_eq!(v.arch_caps().unwrap().arch_tag, tag);
        }
        assert_eq!(GfxTargetVersion::from_raw(80300).arch_tag(), None);
        assert_eq!(GfxTargetVersion::from_raw(0).arch_caps(), None);
    }

    #[test]
    fn mock_sysfs_discovers_xgmi_cdna3_and_pcie_rdna4_nodes() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "dyalith_kfd_topo_{}_{}",
            std::process::id(),
            stamp
        ));
        fs::create_dir_all(&root).unwrap();

        // Node 0: CPU
        write_mock_node(
            &root,
            0,
            0,
            "cpu_cores_count 64\nsimd_count 0\ndrm_render_minor 0\ngfx_target_version 0\n",
            &["heap_type 0\nsize_in_bytes 274877906944\nflags 0\nwidth 512\nmem_clk_max 4800\n"],
            &["type 2\nversion_major 5\nversion_minor 0\nnode_from 0\nnode_to 1\nweight 20\nmin_bandwidth 0\nmax_bandwidth 63000\nflags 0\n"],
        );

        // Node 1: MI300X (gfx942, 304 CUs = 1216 SIMDs / 4, 192 GiB HBM3, XGMI to node 2)
        write_mock_node(
            &root,
            1,
            40111,
            "gfx_target_version 90402\nsimd_count 1216\nsimd_per_cu 4\nwave_front_size 64\nlds_size_in_kb 64\nmax_waves_per_simd 8\ndrm_render_minor 128\ncapability 8192\nvendor_id 4098\ndevice_id 29706\nlocation_id 1024\ndomain 0\nmax_engine_clk_fcompute 2100\n",
            &["heap_type 1\nsize_in_bytes 206158430208\nflags 0\nwidth 8192\nmem_clk_max 1300\n"],
            &[
                "type 2\nversion_major 5\nversion_minor 0\nnode_from 1\nnode_to 0\nweight 20\nmin_bandwidth 0\nmax_bandwidth 63000\nflags 0\n",
                "type 11\nversion_major 3\nversion_minor 0\nnode_from 1\nnode_to 2\nweight 15\nmin_bandwidth 100000\nmax_bandwidth 128000\nflags 0\n",
            ],
        );

        // Node 2: MI300X (gfx942, XGMI to node 1, PCIe to node 3 with no-P2P flag)
        write_mock_node(
            &root,
            2,
            40112,
            "gfx_target_version 90402\nsimd_count 1216\nsimd_per_cu 4\nwave_front_size 64\nlds_size_in_kb 64\nmax_waves_per_simd 8\ndrm_render_minor 129\ncapability 8192\nvendor_id 4098\ndevice_id 29706\n",
            &["heap_type 2\nsize_in_bytes 206158430208\nflags 0\nwidth 8192\nmem_clk_max 1300\n"],
            &[
                "type 11\nversion_major 3\nversion_minor 0\nnode_from 2\nnode_to 1\nweight 15\nmin_bandwidth 100000\nmax_bandwidth 128000\nflags 0\n",
                "type 2\nversion_major 4\nversion_minor 0\nnode_from 2\nnode_to 3\nweight 40\nmin_bandwidth 0\nmax_bandwidth 31500\nflags 16\n",
            ],
        );

        // Node 3: RDNA4 (gfx1200, wave32, 16 GiB GDDR6)
        write_mock_node(
            &root,
            3,
            50200,
            "gfx_target_version 120000\nsimd_count 128\nsimd_per_cu 2\nwave_front_size 32\nlds_size_in_kb 64\nmax_waves_per_simd 16\ndrm_render_minor 130\ncapability 8192\nvendor_id 4098\ndevice_id 30032\n",
            &["heap_type 1\nsize_in_bytes 17179869184\nflags 0\nwidth 256\nmem_clk_max 2500\n"],
            &[],
        );

        let topo = KfdTopology::discover_at(&root).unwrap();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(topo.nodes.len(), 4);
        let gpus = topo.gpu_nodes();
        assert_eq!(gpus.len(), 3);

        let n1 = gpus[0];
        assert_eq!(n1.gpu_id, 40111);
        assert_eq!(n1.gfx_target_version.arch_tag(), Some("gfx942"));
        assert_eq!(n1.cu_count(), 304);
        assert_eq!(n1.wave_front_size, 64);
        assert_eq!(n1.lds_size_in_kb, 64);
        assert_eq!(n1.max_waves_per_simd, 8);
        assert_eq!(n1.doorbell_type(), HSA_CAP_DOORBELL_TYPE_2_0);
        assert_eq!(n1.total_vram_bytes(), 206_158_430_208);
        assert_eq!(n1.vram_bus_width_bits(), 8192);
        assert_eq!(n1.render_node_path().as_deref(), Some("/dev/dri/renderD128"));
        assert_eq!(n1.arch_caps().unwrap().sm_count, Some(304));

        // Direct 1-hop XGMI route 1 -> 2
        let r12 = topo.find_peer_route(1, 2).unwrap();
        assert_eq!(r12.hops, 1);
        assert!(r12.is_xgmi);
        assert!(r12.p2p_supported);
        assert_eq!(r12.bottleneck_bw_mb_s, 128_000);

        // 2-hop route 1 -> 3 via 2 (downgrades to non-XGMI and no-P2P, bottleneck 31500 MB/s)
        let r13 = topo.find_peer_route(1, 3).unwrap();
        assert_eq!(r13.hops, 2);
        assert!(!r13.is_xgmi);
        assert!(!r13.p2p_supported);
        assert_eq!(r13.bottleneck_bw_mb_s, 31_500);

        let n3 = gpus[2];
        assert_eq!(n3.gfx_target_version.arch_tag(), Some("gfx1200"));
        assert_eq!(n3.wave_front_size, 32);
        assert_eq!(n3.cu_count(), 64);
    }

    #[test]
    fn missing_sysfs_root_returns_error() {
        assert!(KfdTopology::discover_at(Path::new("/nonexistent/dyalith_kfd_nodes")).is_err());
    }

    #[test]
    fn mi350x_container_layout_skips_inaccessible_nodes_and_parses_xcc() {
        assert!(is_skippable_io_err(&std::io::Error::from(ErrorKind::PermissionDenied)));
        assert!(is_skippable_io_err(&std::io::Error::from(ErrorKind::NotFound)));
        assert!(!is_skippable_io_err(&std::io::Error::from(ErrorKind::InvalidData)));

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "dyalith_kfd_mi350x_{}_{}",
            std::process::id(),
            stamp
        ));
        fs::create_dir_all(&root).unwrap();

        // Nodes 0 and 1: CPU sockets.
        for cpu_id in [0u32, 1] {
            write_mock_node(
                &root,
                cpu_id,
                0,
                "cpu_cores_count 128\nsimd_count 0\ndrm_render_minor 0\ngfx_target_version 0\n",
                &["heap_type 0\nsize_in_bytes 1217079214080\nflags 0\nwidth 80\nmem_clk_max 6400\n"],
                &[],
            );
        }

        // Hidden host GPU nodes 2, 3, 5, 6, 7, 8, 9 (simulate missing/EPERM files inside container).
        for hidden in [2u32, 3, 5, 6, 7, 8, 9] {
            let nd = root.join(hidden.to_string());
            fs::create_dir_all(nd.join("mem_banks/0")).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if hidden == 2 {
                    fs::write(nd.join("gpu_id"), "63539\n").unwrap();
                    let _ = fs::set_permissions(nd.join("gpu_id"), fs::Permissions::from_mode(0o000));
                }
            }
        }

        // Node 4: single exposed MI350X (gfx950, 0x75a0, num_xcc=8, 288 GiB HBM3e).
        write_mock_node(
            &root,
            4,
            63541,
            "cpu_cores_count 0\nsimd_count 1024\nmax_waves_per_simd 8\nlds_size_in_kb 160\nwave_front_size 64\narray_count 32\nsimd_arrays_per_engine 1\ncu_per_simd_array 9\nsimd_per_cu 4\ngfx_target_version 90500\nvendor_id 4098\ndevice_id 30112\nlocation_id 26880\ndomain 0\ndrm_render_minor 144\nhive_id 14641353743244634359\ncwsr_size 22687744\nctl_stack_size 12288\nmax_engine_clk_fcompute 2200\ncapability 2755109504\nnum_xcc 8\n",
            &["heap_type 1\nsize_in_bytes 309220868096\nflags 0\nwidth 8192\nmem_clk_max 2000\n"],
            &[],
        );
        fs::write(root.join("4/name"), "ip discovery\n").unwrap();

        let topo = KfdTopology::discover_at(&root).unwrap();
        // Restore perms on node 2/gpu_id before cleanup so non-root teardown succeeds.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let p = root.join("2/gpu_id");
            if p.exists() {
                let _ = fs::set_permissions(&p, fs::Permissions::from_mode(0o644));
            }
        }
        // When render node check is enabled on a non-MI350X host, node 4 (renderD144) is filtered out.
        let filtered = KfdTopology::discover_at_with_options(&root, true).unwrap();
        let _ = fs::remove_dir_all(&root);

        assert_eq!(topo.nodes.len(), 3); // CPU 0, CPU 1, GPU 4
        let gpus = topo.gpu_nodes();
        assert_eq!(gpus.len(), 1);
        let n = gpus[0];
        assert_eq!(n.node_id, 4);
        assert_eq!(n.gpu_id, 63541);
        assert_eq!(n.name, "ip discovery");
        assert_eq!(n.device_id, 0x75a0);
        assert_eq!(n.device_name(), Some("AMD Instinct MI350X"));
        assert_eq!(n.gfx_target_version.arch_tag(), Some("gfx950"));
        assert_eq!(n.cu_count(), 256);
        assert_eq!(n.effective_num_xcc(), 8);
        assert_eq!(n.array_count, 32);
        assert_eq!(n.simd_arrays_per_engine, 1);
        assert_eq!(n.lds_size_in_kb, 160);
        assert_eq!(n.hive_id, 14_641_353_743_244_634_359);
        assert_eq!(n.cwsr_size, 22_687_744);
        assert_eq!(n.ctl_stack_size, 12_288);
        assert_eq!(n.doorbell_type(), HSA_CAP_DOORBELL_TYPE_2_0);
        assert_eq!(n.total_vram_bytes(), 309_220_868_096);
        assert_eq!(n.render_node_path().as_deref(), Some("/dev/dri/renderD144"));

        if !Path::new("/dev/dri/renderD144").exists() {
            assert!(filtered.gpu_nodes().is_empty());
        }
    }
}
