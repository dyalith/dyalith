//! Live zero-ROCm AMD silicon probe (`--amd-probe`) and smoke runner (`--amd-live-smoke`).
//!
//! Talks directly to `/dev/kfd`, `/dev/dri/renderD*`, and `/sys/class/kfd/kfd/topology/nodes/*`
//! via `dyalith-hal-amdkfd` with zero ROCm, zero HIP, zero HSA runtime, and zero LLVM at runtime.
//!
//! ## Verification Status
//! - Pure-Rust `.hsaco` round-trip, ABI, and `/proc/self/maps` checker tested offline.
//! - Live `/dev/kfd` execution ready for first physical AMD silicon run (MI350X `gfx950`,
//!   MI300X `gfx942`, MI210/MI250X `gfx90a`, Vega 20 `gfx906`, RX 6000 `gfx1030`,
//!   RX 7900 XTX `gfx1100`, RX 9070 `gfx1200`).
//!
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates.

use std::fs;
use std::mem::size_of;
use std::ptr;

use dyalith_hal_amdkfd::aql::{AmdSignal, DoorbellWidth};
use dyalith_hal_amdkfd::device::{compute_cwsr_eop_layout, errno_label, AmdKfdDevice};
use dyalith_hal_amdkfd::kfd_ioctl::{
    ioctl, last_errno, open, close, KfdIoctlGetVersionArgs, AMDKFD_IOC_GET_VERSION, O_CLOEXEC,
    O_RDWR,
};
use dyalith_hal_amdkfd::topology::{KfdNode, KfdTopology};
#[cfg(feature = "amd-cdna")]
use dyalith_isa_cdna::backend::CdnaTarget;
#[cfg(feature = "amd-cdna")]
use dyalith_isa_cdna::hsaco_cdna::{emit_hsaco_cdna_with_abi, ELFABIVERSION_AMDGPU_HSA_V4};
#[cfg(feature = "amd-cdna")]
use dyalith_isa_cdna::kernels_cdna::all_cdna_kernels;
#[cfg(feature = "amd-rdna")]
use dyalith_isa_rdna::hsaco_rdna::{emit_hsaco_rdna, AmhsaCodeObjectVersion};
#[cfg(feature = "amd-rdna")]
use dyalith_isa_rdna::kernels_rdna::{all_gfx1100_kernels, all_gfx1200_kernels};
#[cfg(feature = "amd-rdna")]
use dyalith_isa_rdna::isa_rdna::RdnaTarget;
#[cfg(feature = "amd-vega-rdna2")]
use dyalith_isa_vega_rdna2::arch_vega_rdna2::AmdTarget;
#[cfg(feature = "amd-vega-rdna2")]
use dyalith_isa_vega_rdna2::hsaco_vega_rdna2::emit_hsaco_v3;
#[cfg(feature = "amd-vega-rdna2")]
use dyalith_isa_vega_rdna2::kernels_vega_rdna2::{all_gfx1030_kernels, all_gfx906_kernels};

const MAGIC_DYAL: u32 = 0x4459_414C; // "DYAL"
const MAX_SPIN_ITERS: u64 = 50_000_000;

/// `/proc/self/maps` shared-library audit proving zero runtime GPU vendor/compiler libraries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ZeroRocmMapsProof {
    pub rocm_maps: usize,
    pub hip_maps: usize,
    pub hsa_maps: usize,
    pub cuda_maps: usize,
    pub llvm_maps: usize,
}

impl ZeroRocmMapsProof {
    pub const fn is_clean(&self) -> bool {
        self.rocm_maps == 0
            && self.hip_maps == 0
            && self.hsa_maps == 0
            && self.cuda_maps == 0
            && self.llvm_maps == 0
    }

    pub fn format_line(&self) -> String {
        format!(
            "rocm_maps={}, hip_maps={}, hsa_maps={}, cuda_maps={}, llvm_maps={}",
            self.rocm_maps, self.hip_maps, self.hsa_maps, self.cuda_maps, self.llvm_maps
        )
    }
}

/// Parse `/proc/self/maps` text counting mapped `.so` libraries matching vendor stacks.
pub fn parse_maps_zero_rocm(text: &str) -> ZeroRocmMapsProof {
    let mut proof = ZeroRocmMapsProof::default();
    for line in text.lines() {
        let Some(path) = line.split_whitespace().nth(5) else {
            continue;
        };
        let fname = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
        if !fname.contains(".so") {
            continue;
        }
        if fname.contains("librocm") || fname.contains("librocblas") || fname.contains("libmiopen") {
            proof.rocm_maps += 1;
        }
        if fname.contains("libamdhip") || fname.contains("libhip") {
            proof.hip_maps += 1;
        }
        if fname.contains("libhsa") || fname.contains("libhsakmt") {
            proof.hsa_maps += 1;
        }
        if fname.contains("libcuda") || fname.contains("libnvidia") {
            proof.cuda_maps += 1;
        }
        if fname.contains("libllvm") || fname.contains("libamd_comgr") {
            proof.llvm_maps += 1;
        }
    }
    proof
}

/// Read live `/proc/self/maps` and return the zero-ROCm/HIP/HSA/CUDA/LLVM proof.
pub fn proc_maps_zero_rocm_check() -> Result<ZeroRocmMapsProof, String> {
    let text = fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("failed to read /proc/self/maps: {e}"))?;
    Ok(parse_maps_zero_rocm(&text))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AmdBackendKind {
    #[cfg(feature = "amd-vega-rdna2")]
    VegaRdna2(AmdTarget),
    #[cfg(feature = "amd-cdna")]
    Cdna(CdnaTarget),
    #[cfg(feature = "amd-rdna")]
    Rdna(RdnaTarget),
}

impl AmdBackendKind {
    fn from_arch_tag(tag: &str) -> Result<Self, String> {
        match tag {
            #[cfg(feature = "amd-vega-rdna2")]
            "gfx906" => Ok(Self::VegaRdna2(AmdTarget::Gfx906)),
            #[cfg(feature = "amd-vega-rdna2")]
            "gfx1030" => Ok(Self::VegaRdna2(AmdTarget::Gfx1030)),
            #[cfg(feature = "amd-cdna")]
            "gfx90a" => Ok(Self::Cdna(CdnaTarget::Gfx90a)),
            #[cfg(feature = "amd-cdna")]
            "gfx942" => Ok(Self::Cdna(CdnaTarget::Gfx942)),
            #[cfg(feature = "amd-cdna")]
            "gfx950" => Ok(Self::Cdna(CdnaTarget::Gfx950)),
            #[cfg(feature = "amd-rdna")]
            "gfx1100" => Ok(Self::Rdna(RdnaTarget::Gfx1100)),
            #[cfg(feature = "amd-rdna")]
            "gfx1200" => Ok(Self::Rdna(RdnaTarget::Gfx1200)),
            other => Err(format!(
                "AMD architecture '{other}' not enabled in this build (enable amd-cdna, amd-vega-rdna2, or amd-rdna)"
            )),
        }
    }

    const fn wave_size(self) -> u32 {
        match self {
            #[cfg(feature = "amd-vega-rdna2")]
            Self::VegaRdna2(AmdTarget::Gfx906) => 64,
            #[cfg(feature = "amd-cdna")]
            Self::Cdna(_) => 64,
            #[cfg(feature = "amd-vega-rdna2")]
            Self::VegaRdna2(AmdTarget::Gfx1030) => 32,
            #[cfg(feature = "amd-rdna")]
            Self::Rdna(_) => 32,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            #[cfg(feature = "amd-vega-rdna2")]
            Self::VegaRdna2(AmdTarget::Gfx906) => "dyalith-isa-vega-rdna2 (gfx906, Wave64)",
            #[cfg(feature = "amd-vega-rdna2")]
            Self::VegaRdna2(AmdTarget::Gfx1030) => "dyalith-isa-vega-rdna2 (gfx1030, Wave32)",
            #[cfg(feature = "amd-cdna")]
            Self::Cdna(CdnaTarget::Gfx90a) => "dyalith-isa-cdna (gfx90a CDNA2, Wave64)",
            #[cfg(feature = "amd-cdna")]
            Self::Cdna(CdnaTarget::Gfx942) => "dyalith-isa-cdna (gfx942 CDNA3, Wave64)",
            #[cfg(feature = "amd-cdna")]
            Self::Cdna(CdnaTarget::Gfx950) => "dyalith-isa-cdna (gfx950 CDNA4, Wave64)",
            #[cfg(feature = "amd-rdna")]
            Self::Rdna(RdnaTarget::Gfx1100) => "dyalith-isa-rdna (gfx1100 RDNA3, Wave32)",
            #[cfg(feature = "amd-rdna")]
            Self::Rdna(RdnaTarget::Gfx1200) => "dyalith-isa-rdna (gfx1200 RDNA4, Wave32)",
        }
    }

    fn is_cdna(self) -> bool {
        #[cfg(feature = "amd-cdna")]
        {
            if matches!(self, Self::Cdna(_)) {
                return true;
            }
        }
        false
    }

    fn is_rdna(self) -> bool {
        #[cfg(feature = "amd-rdna")]
        {
            if matches!(self, Self::Rdna(_)) {
                return true;
            }
        }
        false
    }

    fn is_vega_rdna2(self) -> bool {
        #[cfg(feature = "amd-vega-rdna2")]
        {
            if matches!(self, Self::VegaRdna2(_)) {
                return true;
            }
        }
        false
    }

    fn is_gfx950(self) -> bool {
        #[cfg(feature = "amd-cdna")]
        {
            if matches!(self, Self::Cdna(CdnaTarget::Gfx950)) {
                return true;
            }
        }
        false
    }

    fn emit_hsaco(self) -> Result<(Vec<u8>, &'static str), String> {
        match self {
            #[cfg(feature = "amd-vega-rdna2")]
            Self::VegaRdna2(AmdTarget::Gfx906) => {
                let k = all_gfx906_kernels();
                let refs: Vec<_> = k.iter().collect();
                Ok((emit_hsaco_v3(AmdTarget::Gfx906, &refs)?, "gfx906"))
            }
            #[cfg(feature = "amd-vega-rdna2")]
            Self::VegaRdna2(AmdTarget::Gfx1030) => {
                let k = all_gfx1030_kernels();
                let refs: Vec<_> = k.iter().collect();
                Ok((emit_hsaco_v3(AmdTarget::Gfx1030, &refs)?, "gfx1030"))
            }
            #[cfg(feature = "amd-cdna")]
            Self::Cdna(t) => {
                let k = all_cdna_kernels(t);
                Ok((emit_hsaco_cdna_with_abi(t, &k, ELFABIVERSION_AMDGPU_HSA_V4)?, t.arch_tag()))
            }
            #[cfg(feature = "amd-rdna")]
            Self::Rdna(RdnaTarget::Gfx1100) => {
                let k = all_gfx1100_kernels();
                Ok((emit_hsaco_rdna(RdnaTarget::Gfx1100, AmhsaCodeObjectVersion::V5, &k), "gfx1100"))
            }
            #[cfg(feature = "amd-rdna")]
            Self::Rdna(RdnaTarget::Gfx1200) => {
                let k = all_gfx1200_kernels();
                Ok((emit_hsaco_rdna(RdnaTarget::Gfx1200, AmhsaCodeObjectVersion::V5, &k), "gfx1200"))
            }
        }
    }
}

fn query_kfd_version_only() -> Result<(u32, u32), String> {
    let path = b"/dev/kfd\0";
    let fd = unsafe { open(path.as_ptr() as *const i8, O_RDWR | O_CLOEXEC) };
    if fd < 0 {
        let e = last_errno();
        return Err(format!("open('/dev/kfd') failed: errno={e} [{}]", errno_label(e)));
    }
    let mut ver = KfdIoctlGetVersionArgs::default();
    let rc = unsafe { ioctl(fd, AMDKFD_IOC_GET_VERSION, &mut ver as *mut KfdIoctlGetVersionArgs) };
    let e = last_errno();
    unsafe { close(fd) };
    if rc < 0 {
        return Err(format!("AMDKFD_IOC_GET_VERSION failed: errno={e} [{}]", errno_label(e)));
    }
    Ok((ver.major_version, ver.minor_version))
}

fn print_node_summary(n: &KfdNode) {
    let arch = n.gfx_target_version.arch_tag().unwrap_or("unsupported");
    let vram_gib = n.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let db = match DoorbellWidth::from_kfd_doorbell_type(n.doorbell_type()) {
        DoorbellWidth::Bit64 => "64-bit (v2.0)",
        DoorbellWidth::Bit32 => "32-bit (legacy)",
    };
    let layout = compute_cwsr_eop_layout(n);
    let model = n.device_name().unwrap_or(if n.name.is_empty() { "AMD GPU" } else { n.name.as_str() });
    println!(
        "  GPU node {} (gpu_id={}): {} — {} (gfx_target_version={} -> {}.{}.{})",
        n.node_id,
        n.gpu_id,
        model,
        arch,
        n.gfx_target_version.raw,
        n.gfx_target_version.major,
        n.gfx_target_version.minor,
        n.gfx_target_version.stepping
    );
    println!(
        "    compute: {} CUs ({} SIMDs, {} SIMD/CU, {} XCC), wave={}, LDS={} KiB, max_waves/SIMD={}, fclk={} MHz",
        n.cu_count(),
        n.simd_count,
        n.simd_per_cu,
        n.effective_num_xcc(),
        n.wave_front_size,
        n.lds_size_in_kb,
        n.max_waves_per_simd,
        n.max_engine_clk_fcompute_mhz
    );
    println!(
        "    memory:  {:.2} GiB VRAM ({} bytes, {}b bus), vendor=0x{:04x}, device=0x{:04x}, hive_id={}",
        vram_gib,
        n.total_vram_bytes(),
        n.vram_bus_width_bits(),
        n.vendor_id,
        n.device_id,
        n.hive_id
    );
    println!(
        "    kernel:  render={}, doorbell={}, domain={}, loc=0x{:x}, cwsr={:.2} MiB/XCC (bo={:.2} MiB, ctl={} KiB, dbg={} KiB), eop={} KiB",
        n.render_node_path().as_deref().unwrap_or("<missing>"),
        db,
        n.domain,
        n.location_id,
        layout.ctx_save_restore_size as f64 / (1024.0 * 1024.0),
        layout.total_cwsr_bo_size as f64 / (1024.0 * 1024.0),
        layout.ctl_stack_size / 1024,
        layout.debug_memory_size / 1024,
        layout.eop_buffer_size / 1024
    );
    for link in &n.io_links {
        let kind = if link.is_xgmi() {
            "XGMI"
        } else if link.is_pcie() {
            "PCIe"
        } else {
            "OTHER"
        };
        println!(
            "    link:    {} -> node {} (v{}.{}, bw={}..{} MB/s, weight={}, p2p={})",
            kind,
            link.node_to,
            link.version_major,
            link.version_minor,
            link.min_bandwidth_mb_s,
            link.max_bandwidth_mb_s,
            link.weight,
            link.supports_p2p()
        );
    }
}

/// CLI entrypoint for `--amd-probe` (topology, KFD version, and zero-ROCm proof).
pub fn run_amd_probe_cli() -> Result<(), String> {
    println!("=== Dyalith Zero-ROCm AMD Silicon Probe (--amd-probe) ===");
    match query_kfd_version_only() {
        Ok((maj, min)) => println!("  /dev/kfd ABI version: {maj}.{min}"),
        Err(e) => println!("  /dev/kfd probe: UNAVAILABLE ({e})"),
    }

    let topo = KfdTopology::discover_system()?;
    let gpus = topo.gpu_nodes();
    println!(
        "  Topology nodes: {} total ({} GPU compute node(s), {} CPU/non-GPU skipped)",
        topo.nodes.len(),
        gpus.len(),
        topo.nodes.len().saturating_sub(gpus.len())
    );
    if gpus.is_empty() {
        return Err("no AMD GPU nodes (gpu_id != 0) found under /sys/class/kfd/kfd/topology/nodes".to_string());
    }
    for n in &gpus {
        print_node_summary(n);
    }

    let proof = proc_maps_zero_rocm_check()?;
    println!("  /proc/self/maps check: {}", proof.format_line());
    if !proof.is_clean() {
        return Err(format!("non-zero vendor/LLVM libraries mapped: {}", proof.format_line()));
    }
    println!("[PASS] --amd-probe complete ({} GPU(s), zero ROCm/HIP/HSA/CUDA/LLVM).", gpus.len());
    Ok(())
}

/// Minimal pure-Rust IEEE-754 binary32 -> binary16 (round-to-nearest-even) encoder.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if mant != 0 { sign | 0x7E00 } else { sign | 0x7C00 };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 0x1F {
        return sign | 0x7C00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp16);
        let round = (m >> 12) & 1;
        return sign | (((m >> 13) + round) as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = (mant & 0x0FFF) != 0;
    let lsb = (mant >> 13) & 1;
    let inc = if round_bit != 0 && (sticky || lsb != 0) { 1 } else { 0 };
    let h = ((exp16 as u32) << 10) + (mant >> 13) + inc;
    sign | (h as u16)
}

/// Minimal pure-Rust IEEE-754 binary16 -> binary32 decoder for CPU reference checks.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

unsafe fn write_buf<T: Copy>(dev: &AmdKfdDevice, buf_id: usize, data: &[T]) -> Result<(), String> {
    let b = dev.buffer(buf_id)?;
    let bytes = data.len() * size_of::<T>();
    if bytes > b.size {
        return Err(format!("buffer write overflow: {bytes} > {}", b.size));
    }
    let ptr = b.cpu_ptr().ok_or("buffer missing CPU map")?;
    ptr::copy_nonoverlapping(data.as_ptr() as *const u8, ptr, bytes);
    Ok(())
}

unsafe fn zero_buf(dev: &AmdKfdDevice, buf_id: usize, bytes: usize) -> Result<(), String> {
    let b = dev.buffer(buf_id)?;
    let n = bytes.min(b.size);
    let ptr = b.cpu_ptr().ok_or("buffer missing CPU map")?;
    ptr::write_bytes(ptr, 0, n);
    Ok(())
}

unsafe fn read_buf<T: Copy + Default>(dev: &AmdKfdDevice, buf_id: usize, count: usize) -> Result<Vec<T>, String> {
    let b = dev.buffer(buf_id)?;
    let bytes = count * size_of::<T>();
    if bytes > b.size {
        return Err(format!("buffer read overflow: {bytes} > {}", b.size));
    }
    let ptr = b.cpu_ptr().ok_or("buffer missing CPU map")?;
    let mut out = vec![T::default(); count];
    ptr::copy_nonoverlapping(ptr, out.as_mut_ptr() as *mut u8, bytes);
    Ok(out)
}

fn format_kd_diag(dev: &AmdKfdDevice, code_buf: usize, kd_va: u64) -> String {
    let Ok(cb) = dev.buffer(code_buf) else {
        return "kd_diag=unavailable".to_string();
    };
    let Some(base) = cb.cpu_ptr() else {
        return "kd_diag=no_cpu_map".to_string();
    };
    let Some(off) = kd_va.checked_sub(cb.gpu_va).map(|v| v as usize) else {
        return format!("kd_diag=va_below_base({kd_va:#x}<{:#x})", cb.gpu_va);
    };
    if off + 64 > cb.size {
        return format!("kd_diag=oob(off={off:#x}, size={:#x})", cb.size);
    }
    unsafe {
        let entry_off = ptr::read_volatile(base.add(off + 0x10) as *const i64);
        let rsrc3 = ptr::read_volatile(base.add(off + 0x2C) as *const u32);
        let rsrc1 = ptr::read_volatile(base.add(off + 0x30) as *const u32);
        let rsrc2 = ptr::read_volatile(base.add(off + 0x34) as *const u32);
        let kcp = ptr::read_volatile(base.add(off + 0x38) as *const u16);
        let entry_words = match (off as i64).checked_add(entry_off) {
            Some(eo) if eo >= 0 && (eo as usize) + 8 <= cb.size => {
                let w0 = ptr::read_volatile(base.add(eo as usize) as *const u32);
                let w1 = ptr::read_volatile(base.add(eo as usize + 4) as *const u32);
                format!("[{w0:#010x}, {w1:#010x}]")
            }
            _ => "oob".to_string(),
        };
        format!(
            "kd={{entry_off={entry_off:#x}, rsrc3={rsrc3:#010x}, rsrc1={rsrc1:#010x}, rsrc2={rsrc2:#010x}, kcp={kcp:#06x}, entry[0..2]={entry_words}}}"
        )
    }
}

fn format_diag_on_err(
    dev: &AmdKfdDevice,
    q_idx: usize,
    out_buf: usize,
    code_info: Option<(usize, u64)>,
    err: String,
) -> String {
    let q_info = match dev.queue_diagnostics(q_idx) {
        Ok(qd) => format!(
            "queue_id={}, doorbell_offset={:#x} (byte_off={}), read_ptr={}, write_ptr={}, eop={}B, ctx={}B/XCC (bo={}B), ctl_stack={}B",
            qd.queue_id,
            qd.doorbell_offset_raw,
            qd.doorbell_byte_off,
            qd.read_ptr,
            qd.write_ptr,
            qd.eop_size,
            qd.ctx_size,
            qd.total_cwsr_bo_size,
            qd.ctl_stack_size
        ),
        Err(de) => format!("queue_diag_unavailable={de}"),
    };
    let kd_info = code_info
        .map(|(cb, va)| format!(" | {}", format_kd_diag(dev, cb, va)))
        .unwrap_or_default();
    let out_info = match unsafe { read_buf::<u32>(dev, out_buf, 4) } {
        Ok(w) => format!(
            "output[0..4]=[{:#010x}, {:#010x}, {:#010x}, {:#010x}]",
            w[0], w[1], w[2], w[3]
        ),
        Err(oe) => format!("output_read_err={oe}"),
    };
    format!("{err} | diag: {q_info}{kd_info} | {out_info}")
}

fn max_abs_err(got: &[f32], expected: &[f32]) -> f32 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

/// CLI entrypoint for `--amd-live-smoke`: runs live zero-ROCm `/dev/kfd` execution across
/// 6 smoke kernels + bandwidth micro-timing + `/proc/self/maps` vendor-library proof.
pub fn run_amd_live_smoke_cli() -> Result<(), String> {
    println!("=== Dyalith Live Zero-ROCm AMD Silicon Smoke (--amd-live-smoke) ===");

    println!("[STEP 1/8] Discovering KFD topology & verifying zero-ROCm process maps...");
    let pre_maps = proc_maps_zero_rocm_check()?;
    println!("  pre-run /proc/self/maps: {}", pre_maps.format_line());
    if !pre_maps.is_clean() {
        return Err(format!("non-zero vendor/LLVM libraries mapped before start: {}", pre_maps.format_line()));
    }
    let topo = KfdTopology::discover_system()?;
    let gpus = topo.gpu_nodes();
    if gpus.is_empty() {
        return Err("no AMD GPU nodes discovered under /sys/class/kfd/kfd/topology/nodes".to_string());
    }
    let gpu_idx: usize = std::env::var("DYALITH_AMD_GPU_INDEX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let node = *gpus
        .get(gpu_idx)
        .ok_or_else(|| format!("DYALITH_AMD_GPU_INDEX={gpu_idx} out of range ({} GPU(s))", gpus.len()))?;
    print_node_summary(node);
    let arch_tag = node
        .gfx_target_version
        .arch_tag()
        .ok_or_else(|| format!("unsupported gfx_target_version {}", node.gfx_target_version.raw))?;
    let backend = AmdBackendKind::from_arch_tag(arch_tag)?;
    let wave = backend.wave_size();
    println!("  selected backend: {}", backend.label());

    println!("[STEP 2/8] Opening /dev/kfd + {} & acquiring GPU VM...", node.render_node_path().as_deref().unwrap_or("?"));
    let mut dev = AmdKfdDevice::open(Some(gpu_idx))?;
    let (kmaj, kmin) = dev.kfd_version();
    let ap = *dev.aperture();
    let avail_vram = dev.query_available_vram().unwrap_or(0);
    println!(
        "  KFD ABI {kmaj}.{kmin}, gpuvm=[{:#x}, {:#x}), avail_vram={:.2} GiB",
        ap.gpuvm_base,
        ap.gpuvm_limit,
        avail_vram as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    println!("[STEP 3/8] Emitting pure-Rust AMDHSA ELF64 .hsaco & loading executable memory...");
    let (hsaco, suffix) = backend.emit_hsaco()?;
    let co = dev.load_code_object(&hsaco)?;
    println!(
        "  loaded {} bytes ELF64 -> base_va={:#x} ({} kernels)",
        hsaco.len(),
        co.base_va,
        co.kernels.len()
    );
    let k_noop = co.kernel(&format!("smoke_noop_store_{suffix}")).ok_or("missing smoke_noop_store")?.clone();
    let k_add = co.kernel(&format!("residual_add_f32_{suffix}")).ok_or("missing residual_add_f32")?.clone();
    let k_rms = co.kernel(&format!("rmsnorm_f32_{suffix}")).ok_or("missing rmsnorm_f32")?.clone();
    let k_swiglu = co.kernel(&format!("swiglu_f32_{suffix}")).ok_or("missing swiglu_f32")?.clone();
    let k_gemv_f16 = co.kernel(&format!("gemv_f16_f32_{suffix}")).ok_or("missing gemv_f16_f32")?.clone();
    let k_gemv_s8 = co.kernel(&format!("gemv_s8_ubyte_unpack_{suffix}")).ok_or("missing gemv_s8_ubyte_unpack")?.clone();
    println!(
        "  smoke_noop_store kd_va={:#x}, wave={}, kernarg={}B",
        k_noop.descriptor_gpu_va, k_noop.wavefront_size, k_noop.kernarg_size
    );

    println!("[STEP 4/8] Creating HSA AQL compute queue (1024 packets)...");
    let q_idx = dev.create_aql_queue(1024)?;
    let qd = dev.queue_diagnostics(q_idx)?;
    println!(
        "  queue_id={}, mem={}, amd_queue_va={:#x}, ring_va={:#x} (cpu==gpu: {}), wptr_va={:#x} (cpu==gpu: {}), rptr_va={:#x} (cpu==gpu: {})",
        qd.queue_id,
        qd.queue_mem_mode,
        qd.amd_queue_va,
        qd.ring_va,
        qd.ring_va == qd.ring_cpu_va,
        qd.ctrl_va,
        qd.ctrl_va == qd.ctrl_cpu_va,
        qd.rptr_va,
        qd.rptr_va == qd.rptr_cpu_va
    );
    println!(
        "  doorbell_offset={:#x} (map_len={}, byte_off={}), eop={}B, ctx={}B/XCC (bo={}B), ctl_stack={}B",
        qd.doorbell_offset_raw,
        qd.doorbell_map_len,
        qd.doorbell_byte_off,
        qd.eop_size,
        qd.ctx_size,
        qd.total_cwsr_bo_size,
        qd.ctl_stack_size
    );

    println!("[STEP 5/8] Allocating host-pinned coherent GTT staging & reusable launch buffers...");
    const BW_BYTES: usize = 4 * 1024 * 1024;
    let ka_buf = dev.alloc_host_pinned(256)?;
    let (sig_buf, sig_mode) = dev.alloc_queue_bo(size_of::<AmdSignal>(), false)?;
    println!("  sig_mem={sig_mode}");
    let buf_a = dev.alloc_host_pinned(BW_BYTES)?;
    let buf_b = dev.alloc_host_pinned(BW_BYTES)?;
    let buf_c = dev.alloc_host_pinned(BW_BYTES)?;
    let buf_out = dev.alloc_host_pinned(BW_BYTES)?;
    let va_a = dev.buffer(buf_a)?.gpu_va;
    let va_b = dev.buffer(buf_b)?.gpu_va;
    let va_c = dev.buffer(buf_c)?.gpu_va;
    let va_out = dev.buffer(buf_out)?.gpu_va;
    println!("  buf_a={va_a:#x}, buf_b={va_b:#x}, buf_c={va_c:#x}, buf_out={va_out:#x}");

    println!("[STEP 5.5/8] Running zero-shader AQL BARRIER_AND queue/signal probe...");
    let bar_us = dev
        .dispatch_barrier_sync_with_buffers(q_idx, [0; 5], sig_buf, MAX_SPIN_ITERS)
        .map_err(|e| format_diag_on_err(&dev, q_idx, buf_out, None, e))?;
    let qd_bar = dev.queue_diagnostics(q_idx)?;
    println!(
        "  [PASS] BARRIER_AND zero-shader probe: signal 1->0 ({bar_us:.1} us, wp={}, rp={})",
        qd_bar.write_ptr, qd_bar.read_ptr
    );

    println!("[STEP 6/8] Executing & verifying 6 pure-Rust AMDGPU kernels vs CPU reference...");
    let wg = (wave as u16, 1, 1);

    // 6.1 smoke_noop_store
    {
        let n = wave;
        unsafe { zero_buf(&dev, buf_out, (n as usize) * 4)? };
        let mut ka = Vec::with_capacity(16);
        if backend.is_cdna() {
            // [p_out: u64, n: u32, magic: u32]
            push_u64(&mut ka, va_out);
            push_u32(&mut ka, n);
            push_u32(&mut ka, MAGIC_DYAL);
        } else if backend.is_rdna() {
            // [p_out: u64, val: u32, n: u32]
            push_u64(&mut ka, va_out);
            push_u32(&mut ka, MAGIC_DYAL);
            push_u32(&mut ka, n);
        } else {
            // [p_out: u64, val: u32]
            push_u64(&mut ka, va_out);
            push_u32(&mut ka, MAGIC_DYAL);
        }
        let us = dev
            .dispatch_sync_with_buffers(q_idx, &k_noop, (n, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)
            .map_err(|e| {
                format_diag_on_err(
                    &dev,
                    q_idx,
                    buf_out,
                    Some((k_noop.code_buf_index, k_noop.descriptor_gpu_va)),
                    e,
                )
            })?;
        let got: Vec<u32> = unsafe { read_buf(&dev, buf_out, n as usize)? };
        let adds_gid = !backend.is_vega_rdna2();
        for (i, &v) in got.iter().enumerate() {
            let exp = if adds_gid { MAGIC_DYAL.wrapping_add(i as u32) } else { MAGIC_DYAL };
            if v != exp {
                return Err(format_diag_on_err(
                    &dev,
                    q_idx,
                    buf_out,
                    Some((k_noop.code_buf_index, k_noop.descriptor_gpu_va)),
                    format!("smoke_noop_store mismatch at [{i}]: got {v:#x}, expected {exp:#x}"),
                ));
            }
        }
        println!("  [PASS] 1/6 smoke_noop_store:       exact magic 0x{MAGIC_DYAL:08X} ({n} lanes, {us:.1} us)");
    }

    // 6.2 residual_add_f32
    {
        let n_elems: usize = if backend.is_vega_rdna2() {
            wave as usize
        } else {
            (wave as usize) * 4 // vectorized float4 per lane
        };
        let a: Vec<f32> = (0..n_elems).map(|i| (i as f32) * 0.25 - 7.5).collect();
        let b: Vec<f32> = (0..n_elems).map(|i| (i as f32) * 0.5 + 3.25).collect();
        let exp: Vec<f32> = a.iter().zip(b.iter()).map(|(x, y)| x + y).collect();
        unsafe {
            write_buf(&dev, buf_a, &a)?;
            write_buf(&dev, buf_b, &b)?;
            zero_buf(&dev, buf_out, n_elems * 4)?;
        }
        let mut ka = Vec::with_capacity(32);
        let (out_buf, grid_x) = if backend.is_vega_rdna2() {
            // in-place: [x*, res*, n]
            push_u64(&mut ka, va_a);
            push_u64(&mut ka, va_b);
            push_u32(&mut ka, n_elems as u32);
            (buf_a, wave)
        } else {
            // out-of-place vec4: [a*, b*, out*, n_vec4]
            push_u64(&mut ka, va_a);
            push_u64(&mut ka, va_b);
            push_u64(&mut ka, va_out);
            push_u32(&mut ka, (n_elems / 4) as u32);
            (buf_out, wave)
        };
        let us = dev.dispatch_sync_with_buffers(q_idx, &k_add, (grid_x, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)?;
        let got: Vec<f32> = unsafe { read_buf(&dev, out_buf, n_elems)? };
        let err = max_abs_err(&got, &exp);
        if err != 0.0 {
            return Err(format!("residual_add_f32 mismatch: max_abs_err={err} (got[0]={}, exp[0]={})", got[0], exp[0]));
        }
        println!("  [PASS] 2/6 residual_add_f32:       max_abs_err={err:.2e} (0 ULP exact, {n_elems} f32, {us:.1} us)");
    }

    // 6.3 rmsnorm_f32
    {
        let dim = wave as usize;
        let eps = 1e-5_f32;
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 2.0 + 0.5).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.75 + (i as f32) * 0.01).collect();
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (dim as f32);
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let exp: Vec<f32> = x.iter().zip(w.iter()).map(|(xi, wi)| xi * inv_rms * wi).collect();
        unsafe {
            write_buf(&dev, buf_a, &x)?;
            write_buf(&dev, buf_b, &w)?;
            zero_buf(&dev, buf_out, dim * 4)?;
        }
        let mut ka = Vec::with_capacity(32);
        push_u64(&mut ka, va_a);
        push_u64(&mut ka, va_b);
        push_u64(&mut ka, va_out);
        push_u32(&mut ka, dim as u32);
        push_f32(&mut ka, eps);
        let us = dev.dispatch_sync_with_buffers(q_idx, &k_rms, (wave, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)?;
        let got: Vec<f32> = unsafe { read_buf(&dev, buf_out, dim)? };
        let err = max_abs_err(&got, &exp);
        if err > 1e-4 {
            let (wi, _, _) = got
                .iter()
                .zip(exp.iter())
                .enumerate()
                .max_by(|a, b| (a.1 .0 - a.1 .1).abs().partial_cmp(&(b.1 .0 - b.1 .1).abs()).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, (g, e))| (i, *g, *e))
                .unwrap_or((0, got[0], exp[0]));
            return Err(format!(
                "rmsnorm_f32 mismatch: max_abs_err={err} > 1e-4 at [{wi}] (got={:.6}, exp={:.6}) | got[0..4]={:?} exp[0..4]={:?}",
                got[wi], exp[wi], &got[..got.len().min(4)], &exp[..exp.len().min(4)]
            ));
        }
        println!("  [PASS] 3/6 rmsnorm_f32:            max_abs_err={err:.2e} (< 1e-4, dim={dim}, {us:.1} us)");
    }

    // 6.4 swiglu_f32
    {
        let n = wave as usize;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) - (n as f32) * 0.5) * 0.1).collect();
        let up: Vec<f32> = (0..n).map(|i| 1.0 + ((i as f32) * 0.2).cos()).collect();
        let exp: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        unsafe {
            write_buf(&dev, buf_a, &gate)?;
            write_buf(&dev, buf_b, &up)?;
            zero_buf(&dev, buf_out, n * 4)?;
        }
        let mut ka = Vec::with_capacity(32);
        push_u64(&mut ka, va_a);
        push_u64(&mut ka, va_b);
        push_u64(&mut ka, va_out);
        push_u32(&mut ka, n as u32);
        let us = dev.dispatch_sync_with_buffers(q_idx, &k_swiglu, (wave, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)?;
        let got: Vec<f32> = unsafe { read_buf(&dev, buf_out, n)? };
        let err = max_abs_err(&got, &exp);
        if err > 1e-3 {
            return Err(format!(
                "swiglu_f32 mismatch: max_abs_err={err} > 1e-3 | got[0..4]={:?} exp[0..4]={:?}",
                &got[..got.len().min(4)], &exp[..exp.len().min(4)]
            ));
        }
        println!("  [PASS] 4/6 swiglu_f32:             max_abs_err={err:.2e} (< 1e-3, n={n}, {us:.1} us)");
    }

    // 6.5 gemv_f16_f32 (1 row x `wave` cols)
    {
        let k_dim = wave as usize;
        let w_f16: Vec<u16> = (0..k_dim)
            .map(|i| f32_to_f16_bits((((i as f32) * 0.37).sin()) * 0.5))
            .collect();
        let x: Vec<f32> = (0..k_dim).map(|i| ((i as f32) * 0.19).cos()).collect();
        let exp_dot: f32 = w_f16
            .iter()
            .zip(x.iter())
            .map(|(&h, &xv)| f16_bits_to_f32(h) * xv)
            .sum();
        unsafe {
            write_buf(&dev, buf_a, &w_f16)?;
            write_buf(&dev, buf_b, &x)?;
            zero_buf(&dev, buf_out, 16)?;
        }
        let mut ka = Vec::with_capacity(32);
        push_u64(&mut ka, va_a);
        push_u64(&mut ka, va_b);
        push_u64(&mut ka, va_out);
        push_u32(&mut ka, k_dim as u32);
        let us = dev.dispatch_sync_with_buffers(q_idx, &k_gemv_f16, (wave, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)?;
        let got: Vec<f32> = unsafe { read_buf(&dev, buf_out, 1)? };
        let err = (got[0] - exp_dot).abs();
        if err > 1e-2 {
            return Err(format!("gemv_f16_f32 mismatch: got={}, exp={exp_dot}, err={err}", got[0]));
        }
        println!("  [PASS] 5/6 gemv_f16_f32:           err={err:.2e} (< 1e-2, k={k_dim}, {us:.1} us)");
    }

    // 6.6 gemv_s8_ubyte_unpack (`v_cvt_f32_ubyte0..3`, 1 row x `wave` s8x4 words)
    {
        let n_words = wave as usize;
        let scale = 0.03125_f32;
        let mut w_words = Vec::with_capacity(n_words);
        let mut x = Vec::with_capacity(n_words * 4);
        let mut exp_dot = 0.0f32;
        for widx in 0..n_words {
            let mut bytes = [0u8; 4];
            for j in 0..4 {
                let idx = widx * 4 + j;
                let s = ((idx as i32 * 17 - 120) % 251) - 125;
                let s8 = s.clamp(-127, 127) as i8;
                bytes[j] = s8 as u8;
                let xv = ((idx as f32) * 0.07).sin();
                x.push(xv);
                exp_dot += (s8 as f32) * xv;
            }
            w_words.push(u32::from_le_bytes(bytes));
        }
        exp_dot *= scale;
        unsafe {
            write_buf(&dev, buf_a, &w_words)?;
            write_buf(&dev, buf_b, &x)?;
            zero_buf(&dev, buf_out, 16)?;
        }
        let mut ka = Vec::with_capacity(32);
        push_u64(&mut ka, va_a);
        push_u64(&mut ka, va_b);
        push_u64(&mut ka, va_out);
        push_u32(&mut ka, n_words as u32);
        push_f32(&mut ka, scale);
        let us = dev.dispatch_sync_with_buffers(q_idx, &k_gemv_s8, (wave, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)?;
        let got: Vec<f32> = unsafe { read_buf(&dev, buf_out, 1)? };
        let err = (got[0] - exp_dot).abs();
        if err > 1e-3 {
            return Err(format!("gemv_s8_ubyte_unpack mismatch: got={}, exp={exp_dot}, err={err}", got[0]));
        }
        println!("  [PASS] 6/6 gemv_s8_ubyte_unpack:   err={err:.2e} (< 1e-3, words={n_words}, {us:.1} us)");
    }

    // 6.7 Optional CDNA 4 Matrix Core check (`v_mfma_f32_16x16x32_f16`, 2 KiB LDS + AGPRs + s_nop 7)
    let mut ran_mfma = false;
    if backend.is_gfx950() {
        if let Some(k_mfma) = co.kernel("mfma_gemm_f16_16x16x32_gfx950").cloned() {
            let one_f16 = f32_to_f16_bits(1.0);
            let ones_512 = vec![one_f16; 512]; // 64 lanes * 8 f16 = 1024 B (16x32 / 32x16 tile)
            unsafe {
                write_buf(&dev, buf_a, &ones_512)?;
                write_buf(&dev, buf_b, &ones_512)?;
                zero_buf(&dev, buf_out, 256 * 4)?;
            }
            let mut ka = Vec::with_capacity(32);
            push_u64(&mut ka, va_a);
            push_u64(&mut ka, va_b);
            push_u64(&mut ka, va_out);
            push_u32(&mut ka, 1);
            let us = dev
                .dispatch_sync_with_buffers(q_idx, &k_mfma, (64, 1, 1), wg, &ka, ka_buf, sig_buf, MAX_SPIN_ITERS)
                .map_err(|e| {
                    format_diag_on_err(
                        &dev,
                        q_idx,
                        buf_out,
                        Some((k_mfma.code_buf_index, k_mfma.descriptor_gpu_va)),
                        e,
                    )
                })?;
            let got: Vec<f32> = unsafe { read_buf(&dev, buf_out, 256)? };
            let exp = vec![32.0f32; 256];
            let err = max_abs_err(&got, &exp);
            if err != 0.0 {
                return Err(format_diag_on_err(
                    &dev,
                    q_idx,
                    buf_out,
                    Some((k_mfma.code_buf_index, k_mfma.descriptor_gpu_va)),
                    format!(
                        "mfma_gemm_f16_16x16x32_gfx950 mismatch: max_abs_err={err} | got[0..4]={:?} exp[0..4]={:?}",
                        &got[..got.len().min(4)], &exp[..exp.len().min(4)]
                    ),
                ));
            }
            println!("  [PASS] 7/7 mfma_f16_16x16x32:      max_abs_err={err:.2e} (all 256 f32 == 32.0, LDS=2 KiB, {us:.1} us)");
            ran_mfma = true;
        }
    }

    println!("[STEP 7/8] Running 100-iteration host-visible GTT bandwidth micro-timing...");
    let mut times_us = Vec::with_capacity(100);
    let (bw_grid, bw_bytes_moved, bw_ka) = if backend.is_vega_rdna2() {
        // In-place 1-wave dispatch latency check on Vega20/RDNA2 (4*wave*3 bytes)
        let mut ka = Vec::with_capacity(20);
        push_u64(&mut ka, va_c);
        push_u64(&mut ka, va_b);
        push_u32(&mut ka, wave);
        (wave, (wave as usize) * 4 * 3, ka)
    } else {
        // Vectorized float4 out-of-place across full 4 MiB buffers (read A + read B + write Out = 12 MiB)
        let n_vec4 = (BW_BYTES / 16) as u32;
        let mut ka = Vec::with_capacity(32);
        push_u64(&mut ka, va_a);
        push_u64(&mut ka, va_b);
        push_u64(&mut ka, va_out);
        push_u32(&mut ka, n_vec4);
        (n_vec4, BW_BYTES * 3, ka)
    };
    for _ in 0..100 {
        let us = dev.dispatch_sync_with_buffers(q_idx, &k_add, (bw_grid, 1, 1), wg, &bw_ka, ka_buf, sig_buf, MAX_SPIN_ITERS)?;
        times_us.push(us);
    }
    times_us.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let min_us = times_us[0];
    let med_us = times_us[times_us.len() / 2];
    let eff_gb_s = (bw_bytes_moved as f64) / (med_us * 1e-6) / 1e9;
    println!(
        "  residual_add_f32 (100 iters, {} B moved): min={min_us:.1} us, median={med_us:.1} us, eff_bw={eff_gb_s:.2} GB/s",
        bw_bytes_moved
    );

    println!("[STEP 8/8] Verifying post-run /proc/self/maps zero-ROCm proof...");
    let post_maps = proc_maps_zero_rocm_check()?;
    println!("  post-run /proc/self/maps: {}", post_maps.format_line());
    if !post_maps.is_clean() {
        return Err(format!("non-zero vendor/LLVM libraries mapped after run: {}", post_maps.format_line()));
    }
    let passed_label = if ran_mfma { "7/7 (incl. CDNA4 MFMA)" } else { "6/6" };
    println!("[PASS] LIVE ZERO-ROCm AMD SILICON SMOKE PASSED {passed_label} on {arch_tag} ({})!", post_maps.format_line());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_hal_amdkfd::amdhsa::parse_amdhsa_elf64;

    #[test]
    fn f16_roundtrip_is_accurate() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, -0.25, 3.5, 42.0, 0.001953125] {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            assert!((back - v).abs() <= 1e-3, "f16 roundtrip failed for {v}: got {back}");
        }
    }

    #[test]
    fn proc_maps_parser_ignores_binary_path_and_catches_vendor_libs() {
        let clean = "55a00000-55a20000 r-xp 00000000 08:01 123 /tmp/rocm_free/dyalith-zero-rocm\n\
                     7f000000-7f010000 r-xp 00000000 08:01 456 /lib/x86_64-linux-gnu/libc.so.6\n";
        assert!(parse_maps_zero_rocm(clean).is_clean());

        let dirty = "7f000000-7f010000 r-xp 00000000 08:01 1 /opt/rocm/lib/libamdhip64.so.6\n\
                     7f020000-7f030000 r-xp 00000000 08:01 2 /opt/rocm/lib/libhsa-runtime64.so.1\n\
                     7f040000-7f050000 r-xp 00000000 08:01 3 /opt/rocm/lib/librocm_smi64.so.1\n\
                     7f060000-7f070000 r-xp 00000000 08:01 4 /usr/lib/libcuda.so.1\n\
                     7f080000-7f090000 r-xp 00000000 08:01 5 /usr/lib/libLLVM-23.so\n";
        let p = parse_maps_zero_rocm(dirty);
        assert_eq!((p.hip_maps, p.hsa_maps, p.rocm_maps, p.cuda_maps, p.llvm_maps), (1, 1, 1, 1, 1));
        assert!(!p.is_clean());
    }

    #[test]
    #[cfg(all(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
    fn all_seven_amd_backends_emit_loadable_hsaco_with_all_six_smoke_kernels() {
        let tags = ["gfx906", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1200"];
        let required = [
            "smoke_noop_store",
            "residual_add_f32",
            "rmsnorm_f32",
            "swiglu_f32",
            "gemv_f16_f32",
            "gemv_s8_ubyte_unpack",
        ];
        for tag in tags {
            let backend = AmdBackendKind::from_arch_tag(tag).unwrap();
            let (elf, suffix) = backend.emit_hsaco().unwrap();
            assert_eq!(suffix, tag);
            let parsed = parse_amdhsa_elf64(&elf)
                .unwrap_or_else(|e| panic!("parse_amdhsa_elf64 failed for {tag}: {e}"));
            if tag == "gfx950" {
                assert_eq!(parsed.e_flags, 0x54F, "unexpected gfx950 e_flags");
            }
            let expected_w32 = backend.wave_size() == 32;
            for req in required {
                let name = format!("{req}_{tag}");
                let pk = parsed
                    .kernels
                    .iter()
                    .find(|k| k.name == name)
                    .unwrap_or_else(|| panic!("missing kernel {name} in {tag} HSACO"));
                assert_eq!(pk.descriptor_offset_in_rodata % 64, 0, "{name} KD not 64B aligned");
                assert_eq!(pk.code_offset_in_text % 256, 0, "{name} code not 256B aligned");
                assert_ne!(
                    pk.descriptor.kernel_code_properties & (1 << 3),
                    0,
                    "{name} missing ENABLE_SGPR_KERNARG_SEGMENT_PTR"
                );
                let is_w32 = (pk.descriptor.kernel_code_properties & (1 << 10)) != 0;
                assert_eq!(is_w32, expected_w32, "{name} wavefront_size32 flag mismatch");
            }
            if tag == "gfx950" {
                assert!(
                    parsed.kernels.iter().any(|k| k.name == "mfma_gemm_f16_16x16x32_gfx950"),
                    "missing mfma_gemm_f16_16x16x32_gfx950 in gfx950 HSACO"
                );
            }
        }
    }

    #[test]
    #[cfg(feature = "amd-cdna")]
    fn gfx950_smoke_kernel_descriptors_match_llvm_mc_byte_for_byte() {
        if !std::path::Path::new("/usr/bin/llvm-mc").exists() {
            return;
        }
        let backend = AmdBackendKind::from_arch_tag("gfx950").unwrap();
        let (elf, _) = backend.emit_hsaco().unwrap();
        let parsed = parse_amdhsa_elf64(&elf).unwrap();

        let cases = [
            ("smoke_noop_store_gfx950", 0u32, 16u32, 8u32, 16u32, 8u32),
            ("residual_add_f32_gfx950", 0u32, 32u32, 24u32, 16u32, 24u32),
            ("rmsnorm_f32_gfx950", 0u32, 32u32, 20u32, 24u32, 20u32),
            ("swiglu_f32_gfx950", 0u32, 32u32, 16u32, 16u32, 16u32),
            ("gemv_f16_f32_gfx950", 0u32, 32u32, 16u32, 24u32, 16u32),
            ("gemv_s8_ubyte_unpack_gfx950", 0u32, 32u32, 24u32, 24u32, 24u32),
            ("mfma_gemm_f16_16x16x32_gfx950", 2048u32, 32u32, 28u32, 16u32, 24u32),
        ];
        for (kname, lds, ka, vgpr, sgpr, ao) in cases {
            let pk = parsed
                .kernels
                .iter()
                .find(|k| k.name == kname)
                .unwrap_or_else(|| panic!("missing {kname}"));
            let off = pk.descriptor_offset_in_rodata;
            let mut our_bytes = [0u8; 64];
            our_bytes.copy_from_slice(&parsed.rodata[off..off + 64]);
            // Zero entry offset (+0x10..+0x18) when comparing against standalone llvm-mc object.
            our_bytes[0x10..0x18].fill(0);

            let asm = format!(
                ".section .rodata,\"a\",@progbits\n\
                 .p2align 6, 0x0\n\
                 .amdhsa_kernel {kname}\n\
                   .amdhsa_group_segment_fixed_size {lds}\n\
                   .amdhsa_private_segment_fixed_size 0\n\
                   .amdhsa_kernarg_size {ka}\n\
                   .amdhsa_user_sgpr_count 2\n\
                   .amdhsa_user_sgpr_kernarg_segment_ptr 1\n\
                   .amdhsa_system_sgpr_workgroup_id_x 1\n\
                   .amdhsa_system_vgpr_workitem_id 0\n\
                   .amdhsa_next_free_vgpr {vgpr}\n\
                   .amdhsa_next_free_sgpr {sgpr}\n\
                   .amdhsa_accum_offset {ao}\n\
                   .amdhsa_reserve_vcc 1\n\
                   .amdhsa_float_denorm_mode_32 3\n\
                   .amdhsa_float_denorm_mode_16_64 3\n\
                   .amdhsa_dx10_clamp 1\n\
                   .amdhsa_ieee_mode 1\n\
                 .end_amdhsa_kernel\n\
                 .text\n\
                 .globl {kname}\n\
                 {kname}:\n\
                   s_endpgm\n"
            );
            let s_path = std::env::temp_dir().join(format!("dyalith_kd_{kname}_{}.s", std::process::id()));
            let o_path = std::env::temp_dir().join(format!("dyalith_kd_{kname}_{}.o", std::process::id()));
            std::fs::write(&s_path, asm).unwrap();
            let st = std::process::Command::new("/usr/bin/llvm-mc")
                .args([
                    "-filetype=obj",
                    "-triple=amdgcn-amd-amdhsa",
                    "-mcpu=gfx950",
                    "--amdhsa-code-object-version=4",
                ])
                .arg(&s_path)
                .args(["-o"])
                .arg(&o_path)
                .status()
                .unwrap();
            assert!(st.success(), "llvm-mc failed for {kname}");
            let obj = std::fs::read(&o_path).unwrap();
            let _ = std::fs::remove_file(&s_path);
            let _ = std::fs::remove_file(&o_path);
            let ref_parsed = parse_amdhsa_elf64(&obj).unwrap();
            assert_eq!(ref_parsed.e_flags, 0x54F, "llvm-mc e_flags mismatch for gfx950");
            let roff = ref_parsed.kernels[0].descriptor_offset_in_rodata;
            let mut ref_bytes = [0u8; 64];
            ref_bytes.copy_from_slice(&ref_parsed.rodata[roff..roff + 64]);
            ref_bytes[0x10..0x18].fill(0);
            assert_eq!(
                our_bytes, ref_bytes,
                "{kname} 64-byte kernel_descriptor_t mismatch vs llvm-mc -mcpu=gfx950"
            );
        }
    }
}
