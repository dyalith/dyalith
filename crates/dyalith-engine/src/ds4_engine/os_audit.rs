/// PR #38 Pillar 3: Read-only per-GPU PCIe link & `MaxReadReq`/`MaxPayload` snapshot (NEVER writes config!).
#[derive(Debug, Clone)]
pub struct PcieGpuAudit {
    pub bdf: String,
    pub numa_node: i32,
    pub link_speed: String,
    pub link_width: String,
    pub max_read_req_bytes: Option<u32>,
    pub max_payload_bytes: Option<u32>,
}

/// PR #38 Pillar 3: Strictly READ-ONLY OS & PCIe appliance hygiene audit (NEVER modifies GRUB or sysctl!).
#[derive(Debug, Clone)]
pub struct OsApplianceAudit {
    pub cmdline: String,
    pub has_isolcpus: bool,
    pub has_nohz_full: bool,
    pub has_intel_idle_cstate: bool,
    pub has_mitigations_off: bool,
    pub numa_balancing: Option<String>,
    pub zone_reclaim_mode: Option<String>,
    pub thp_enabled: Option<String>,
    pub thp_defrag: Option<String>,
    pub cpu_governor: Option<String>,
    pub gpus: Vec<PcieGpuAudit>,
}

impl OsApplianceAudit {
    /// Inspect `/proc` and `/sys` strictly read-only without requiring root privileges.
    pub fn probe() -> Self {
        let rd = |p: &str| -> Option<String> {
            std::fs::read_to_string(p).ok().map(|s| s.trim().to_string())
        };
        let cmdline = rd("/proc/cmdline").unwrap_or_default();
        let has_isolcpus = cmdline.contains("isolcpus=");
        let has_nohz_full = cmdline.contains("nohz_full=");
        let has_intel_idle_cstate = cmdline.contains("intel_idle.max_cstate=");
        let has_mitigations_off = cmdline.contains("mitigations=off");
        let numa_balancing = rd("/proc/sys/kernel/numa_balancing");
        let zone_reclaim_mode = rd("/proc/sys/vm/zone_reclaim_mode");
        let thp_enabled = rd("/sys/kernel/mm/transparent_hugepage/enabled");
        let thp_defrag = rd("/sys/kernel/mm/transparent_hugepage/defrag");
        let cpu_governor = rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");

        let mut gpus = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
            let mut bdfs: Vec<String> = entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .collect();
            bdfs.sort();
            for bdf in bdfs {
                let base = format!("/sys/bus/pci/devices/{bdf}");
                let vendor = rd(&format!("{base}/vendor")).unwrap_or_default();
                let class = rd(&format!("{base}/class")).unwrap_or_default();
                // NVIDIA (`0x10de`) Display/3D controller (`0x03xxxx`)
                if !vendor.eq_ignore_ascii_case("0x10de") || !class.starts_with("0x03") {
                    continue;
                }
                let numa_node = rd(&format!("{base}/numa_node"))
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(-1);
                let link_speed = rd(&format!("{base}/current_link_speed"))
                    .unwrap_or_else(|| "unknown".to_string());
                let link_width = rd(&format!("{base}/current_link_width"))
                    .unwrap_or_else(|| "unknown".to_string());
                let (max_read_req_bytes, max_payload_bytes) =
                    Self::parse_pcie_devctl_readonly(&format!("{base}/config"));
                gpus.push(PcieGpuAudit {
                    bdf,
                    numa_node,
                    link_speed,
                    link_width,
                    max_read_req_bytes,
                    max_payload_bytes,
                });
            }
        }
        Self {
            cmdline,
            has_isolcpus,
            has_nohz_full,
            has_intel_idle_cstate,
            has_mitigations_off,
            numa_balancing,
            zone_reclaim_mode,
            thp_enabled,
            thp_defrag,
            cpu_governor,
            gpus,
        }
    }

    fn parse_pcie_devctl_readonly(cfg_path: &str) -> (Option<u32>, Option<u32>) {
        let Ok(bytes) = std::fs::read(cfg_path) else {
            return (None, None);
        };
        if bytes.len() < 0x40 {
            return (None, None);
        }
        // Standard PCI status bit 4 = Capabilities List present
        let status = u16::from_le_bytes([bytes[0x06], bytes[0x07]]);
        if (status & 0x0010) == 0 {
            return (None, None);
        }
        let mut ptr = (bytes[0x34] & 0xFC) as usize;
        for _ in 0..48 {
            if ptr < 0x40 || ptr + 10 > bytes.len() {
                break;
            }
            let cap_id = bytes[ptr];
            let next_ptr = (bytes[ptr + 1] & 0xFC) as usize;
            if cap_id == 0x10 {
                // PCIe Capability: Device Control register is at cap + 0x08
                let devctl = u16::from_le_bytes([bytes[ptr + 8], bytes[ptr + 9]]);
                let mps_code = ((devctl >> 5) & 0x7) as u32;
                let mrrs_code = ((devctl >> 12) & 0x7) as u32;
                let mps = if mps_code <= 5 { Some(128u32 << mps_code) } else { None };
                let mrrs = if mrrs_code <= 5 { Some(128u32 << mrrs_code) } else { None };
                return (mrrs, mps);
            }
            if next_ptr == 0 || next_ptr == ptr {
                break;
            }
            ptr = next_ptr;
        }
        (None, None)
    }

    pub fn format_summary(&self) -> String {
        let nb = self.numa_balancing.as_deref().unwrap_or("n/a");
        let zr = self.zone_reclaim_mode.as_deref().unwrap_or("n/a");
        let gov = self.cpu_governor.as_deref().unwrap_or("n/a");
        let thp = self.thp_enabled.as_deref().unwrap_or("n/a");
        let gpu_s: Vec<String> = self
            .gpus
            .iter()
            .map(|g| {
                let mrrs = g
                    .max_read_req_bytes
                    .map(|b| format!("{b}B"))
                    .unwrap_or_else(|| "ro-unreadable".to_string());
                let mps = g
                    .max_payload_bytes
                    .map(|b| format!("{b}B"))
                    .unwrap_or_else(|| "ro-unreadable".to_string());
                format!(
                    "{}(numa={},{}x{},MRRS={},MPS={})",
                    g.bdf, g.numa_node, g.link_speed, g.link_width, mrrs, mps
                )
            })
            .collect();
        format!(
            "numa_balancing={nb} zone_reclaim={zr} gov={gov} thp=[{thp}] cmdline(isolcpus={},nohz={},cstate={},mitig_off={}) gpus=[{}]",
            self.has_isolcpus,
            self.has_nohz_full,
            self.has_intel_idle_cstate,
            self.has_mitigations_off,
            gpu_s.join(", ")
        )
    }

    /// Non-destructive optional GRUB/sysctl recipe for the operator (NEVER auto-applied!).
    pub fn optional_grub_recommendation(&self) -> String {
        "Optional manual appliance tuning (NOT applied by volta-tc-nocuda; operator discretion only): \
         GRUB_CMDLINE_LINUX_DEFAULT+=\" isolcpus=2-19,22-39 nohz_full=2-19,22-39 rcu_nocbs=2-19,22-39 \
         intel_idle.max_cstate=1 processor.max_cstate=1 intel_pstate=performance\"; \
         sysctl kernel.numa_balancing=0 vm.zone_reclaim_mode=0"
            .to_string()
    }
}
