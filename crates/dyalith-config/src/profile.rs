//! Deployment profile presets and strict host memory inspection helpers.
//!
//! Isolates hardware- and host-specific defaults from portable configuration
//! logic and avoids fabricating fallback RAM capacities when `/proc/meminfo`
//! is unavailable or malformed.

use std::fs;
use std::str::SplitWhitespace;

use crate::maya_config::{default_brain_dir, DEFAULT_PORT};

const BYTES_PER_KIB: u64 = 1024;
const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Exact memory counters parsed from Linux `/proc/meminfo`, stored in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedMemInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub free_bytes: u64,
    pub buffers_bytes: u64,
    pub cached_bytes: u64,
}

impl ParsedMemInfo {
    /// Total physical RAM in GiB (`1024^3` bytes).
    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / BYTES_PER_GIB
    }

    /// Available RAM reported by the kernel in GiB (`1024^3` bytes).
    pub fn available_gib(&self) -> f64 {
        self.available_bytes as f64 / BYTES_PER_GIB
    }
}

fn parse_meminfo_bytes(key: &str, mut parts: SplitWhitespace<'_>) -> Result<u64, String> {
    let raw_value = parts
        .next()
        .ok_or_else(|| format!("malformed /proc/meminfo field {key}: missing value"))?;
    let value = raw_value.parse::<u64>().map_err(|err| {
        format!("malformed /proc/meminfo field {key}: invalid integer {raw_value:?}: {err}")
    })?;
    let multiplier = match parts.next() {
        None | Some("kB") => BYTES_PER_KIB,
        Some(unit) => {
            return Err(format!(
                "malformed /proc/meminfo field {key}: unexpected unit {unit:?}"
            ));
        }
    };
    if let Some(extra) = parts.next() {
        return Err(format!(
            "malformed /proc/meminfo field {key}: unexpected trailing token {extra:?}"
        ));
    }
    value
        .checked_mul(multiplier)
        .ok_or_else(|| format!("malformed /proc/meminfo field {key}: byte count overflow"))
}

/// Parse Linux `/proc/meminfo` contents into exact byte counts.
///
/// Returns an explicit error if `MemTotal:` is missing, zero, or if any known
/// memory field is malformed. Never substitutes a fabricated fallback total.
pub fn parse_proc_meminfo(content: &str) -> Result<ParsedMemInfo, String> {
    let mut total_bytes: Option<u64> = None;
    let mut available_bytes = 0u64;
    let mut free_bytes = 0u64;
    let mut buffers_bytes = 0u64;
    let mut cached_bytes = 0u64;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        match key {
            "MemTotal:" => total_bytes = Some(parse_meminfo_bytes(key, parts)?),
            "MemAvailable:" => available_bytes = parse_meminfo_bytes(key, parts)?,
            "MemFree:" => free_bytes = parse_meminfo_bytes(key, parts)?,
            "Buffers:" => buffers_bytes = parse_meminfo_bytes(key, parts)?,
            "Cached:" => cached_bytes = parse_meminfo_bytes(key, parts)?,
            _ => {}
        }
    }

    let total_bytes = total_bytes
        .ok_or_else(|| "missing required MemTotal: entry in /proc/meminfo".to_string())?;
    if total_bytes == 0 {
        return Err("invalid MemTotal: entry in /proc/meminfo: must be > 0 bytes".to_string());
    }

    Ok(ParsedMemInfo {
        total_bytes,
        available_bytes,
        free_bytes,
        buffers_bytes,
        cached_bytes,
    })
}

/// Read and parse `/proc/meminfo` from the host operating system.
///
/// Returns an explicit error when the file cannot be read or fails validation.
pub fn read_host_meminfo() -> Result<ParsedMemInfo, String> {
    let content = fs::read_to_string("/proc/meminfo")
        .map_err(|err| format!("failed to read /proc/meminfo: {err}"))?;
    parse_proc_meminfo(&content)
}

/// Deployment profile isolating host- and hardware-specific defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentProfile {
    pub bind_host: String,
    pub bind_port: u16,
    pub model_dir: Option<String>,
    pub gpu_indices: Option<Vec<usize>>,
    pub served_model_name: Option<String>,
    pub data_dir: Option<String>,
}

impl Default for DeploymentProfile {
    fn default() -> Self {
        Self::generic_defaults()
    }
}

impl DeploymentProfile {
    /// Portable defaults with no host-specific paths or fixed GPU list.
    ///
    /// `model_dir: None` avoids silent filesystem probing, and
    /// `gpu_indices: None` delegates GPU selection to auto-discovery.
    pub fn generic_defaults() -> Self {
        Self {
            bind_host: "127.0.0.1".to_string(),
            bind_port: DEFAULT_PORT,
            model_dir: None,
            gpu_indices: None,
            served_model_name: None,
            data_dir: None,
        }
    }

    /// Reference preset for the 4x V100 (32 GiB) dual-Xeon host layout.
    ///
    /// Opt-in only; [`Self::generic_defaults`] never selects or probes these paths.
    pub fn reference_4x_v100_dual_xeon() -> Self {
        Self {
            bind_host: "127.0.0.1".to_string(),
            bind_port: DEFAULT_PORT,
            model_dir: Some("/mnt/raid0/models/DeepSeek-V4.1-Flash-1214".to_string()),
            gpu_indices: Some(vec![0, 1, 2, 3]),
            served_model_name: None,
            data_dir: Some(default_brain_dir()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_proc_meminfo_valid() {
        let sample = "\
MemTotal:       67108864 kB
MemFree:        16777216 kB
MemAvailable:   33554432 kB
Buffers:         1048576 kB
Cached:          8388608 kB
SwapTotal:             0 kB
HugePages_Total:       0
";
        let info = parse_proc_meminfo(sample).expect("valid /proc/meminfo");
        assert_eq!(info.total_bytes, 68_719_476_736);
        assert_eq!(info.available_bytes, 34_359_738_368);
        assert_eq!(info.free_bytes, 17_179_869_184);
        assert_eq!(info.buffers_bytes, 1_073_741_824);
        assert_eq!(info.cached_bytes, 8_589_934_592);
        assert!((info.total_gib() - 64.0).abs() < 1e-12);
        assert!((info.available_gib() - 32.0).abs() < 1e-12);
    }

    #[test]
    fn test_parse_proc_meminfo_rejects_missing_and_malformed() {
        let cases = [
            "",
            "MemFree: 1024 kB\n",
            "MemTotal: 0 kB\n",
            "MemTotal:\n",
            "MemTotal: notanumber kB\n",
            "MemTotal: 1024 MB\n",
            "MemTotal: 1048576 kB extra\n",
            "MemTotal: 1048576 kB\nMemAvailable: bad kB\n",
            "MemTotal: 18446744073709551615 kB\n",
        ];
        for input in cases {
            assert!(
                parse_proc_meminfo(input).is_err(),
                "expected Err for input: {input:?}"
            );
        }
    }

    #[test]
    fn test_deployment_profile_generic_defaults_portable() {
        let generic = DeploymentProfile::generic_defaults();
        assert_eq!(generic, DeploymentProfile::default());
        assert_eq!(generic.bind_host, "127.0.0.1");
        assert_eq!(generic.bind_port, 8091);
        assert_eq!(generic.model_dir, None);
        assert_eq!(generic.gpu_indices, None);
        assert_eq!(generic.served_model_name, None);
        assert_eq!(generic.data_dir, None);
        assert!(
            generic
                .model_dir
                .as_deref()
                .map(|p| !p.contains("/mnt/raid0"))
                .unwrap_or(true)
        );
        assert!(
            generic
                .data_dir
                .as_deref()
                .map(|p| !p.contains("/mnt/raid0"))
                .unwrap_or(true)
        );

        let reference = DeploymentProfile::reference_4x_v100_dual_xeon();
        assert_eq!(reference.bind_host, "127.0.0.1");
        assert_eq!(reference.bind_port, 8091);
        assert_eq!(reference.gpu_indices, Some(vec![0, 1, 2, 3]));
        assert!(
            reference
                .model_dir
                .as_deref()
                .is_some_and(|p| p.starts_with("/mnt/raid0/"))
        );
        assert!(reference.data_dir.is_some());
    }
}
