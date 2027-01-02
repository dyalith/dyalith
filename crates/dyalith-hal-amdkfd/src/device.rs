//! High-level safe Linux `amdkfd` device, buffer, AQL queue, P2P pool, and kernel launch API.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - Linux kernel `include/uapi/linux/kfd_ioctl.h` and `drivers/gpu/drm/amd/amdkfd/`.
//! - HSA Foundation System Architecture Specification v1.2 (AQL queue lifecycle, `amd_signal_t`,
//!   and `hsa_barrier_and_packet_t` inter-queue producer/consumer synchronization).
//! - Classic double-buffered DMA/compute overlap (IBM 709 / CDC 6600 I/O channels, 1958–1964).
//!
//! ## Open-Source Engineering Inspirations
//! - `@casual_joker` (magneto): engineering adaptation for aux-stream PCIe/XGMI P2P overlap
//!   using a dedicated SDMA/aux queue synchronized with HSA barrier signal handoff.

use std::ffi::CString;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{fence, Ordering};
use std::time::Instant;

use dyalith_core::ir_contract::ArchCaps;

use crate::amdhsa::{parse_amdhsa_elf64, ParsedCodeObject};
use crate::aql::{
    AmdQueueV2, AmdSignal, AqlBarrierPacket, AqlDispatchPacket, AqlFenceScope, AqlRingAllocator,
    DoorbellWidth, AMD_QUEUE_DOORBELL_SIGNAL_OFFSET, AMD_QUEUE_READ_DISPATCH_ID_OFFSET,
    AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET, AQL_PACKET_SIZE,
};
use crate::kfd_ioctl::*;
use crate::topology::{KfdNode, KfdTopology};

const PAGE_SIZE: usize = 4096;
const DEFAULT_EOP_BYTES_GFX9_10: usize = 4096;
const DEFAULT_EOP_BYTES_GFX11_12: usize = 32 * 1024;
const UNIFIED_VA_MIN_HINT: u64 = 0x0000_1000_0000_0000;
const UNIFIED_VA_MAX_HINT: u64 = 0x0000_7000_0000_0000;
/// Maximum canonical x86_64 user virtual address (`TASK_SIZE` ceiling for `access_ok()`).
const USER_VA_MAX_48BIT: u64 = 0x0000_7FFF_FFFF_F000;
const USER_VA_MIN_48BIT: u64 = 0x0000_0000_0001_0000;

/// Select the aperture entry matching `target_gpu_id`.
///
/// Matches `a.gpu_id == target_gpu_id` strictly first; only allows a guarded fallback when KFD
/// returns a single entry with sentinel `gpu_id == u32::MAX` and a non-empty GPUVM range.
fn select_process_aperture(
    aps: &[KfdProcessDeviceApertures],
    target_gpu_id: u32,
) -> Result<KfdProcessDeviceApertures, String> {
    if let Some(ap) = aps.iter().copied().find(|a| a.gpu_id == target_gpu_id) {
        return Ok(ap);
    }
    if aps.len() == 1 && aps[0].gpu_id == u32::MAX && aps[0].gpuvm_limit > aps[0].gpuvm_base {
        eprintln!(
            "[WARN] GET_PROCESS_APERTURES_NEW returned single entry with gpu_id=0xffffffff; using it for gpu_id={target_gpu_id} (gpuvm={:#x}..{:#x})",
            aps[0].gpuvm_base, aps[0].gpuvm_limit
        );
        return Ok(aps[0]);
    }
    let seen: Vec<u32> = aps.iter().map(|a| a.gpu_id).collect();
    Err(format!(
        "aperture missing for gpu_id {target_gpu_id} (KFD returned {} node(s): {seen:?})",
        aps.len()
    ))
}

/// Choose a unified `cpu_ptr == gpu_va` bump-allocator window inside Linux x86_64 `TASK_SIZE`.
///
/// On `gfx950` (Linux 6.12, `/dev/kfd` ABI 1.23), `GET_PROCESS_APERTURES_NEW` can report the
/// synthetic 49-bit legacy aperture `0x2000000000000..0x20000ffffffff`, which fails both
/// `MAP_FIXED_NOREPLACE` (`ENOMEM`) and `kfd_chardev.c` `access_ok()` (`EFAULT`). Clamp any
/// aperture above bit 47 (or covering `[UNIFIED_VA_MIN_HINT, UNIFIED_VA_MAX_HINT)`) to the
/// canonical 48-bit SVM window.
fn select_unified_va_window(gpuvm_base: u64, gpuvm_limit: u64) -> (u64, u64) {
    if gpuvm_base >= (1u64 << 47) || gpuvm_limit > USER_VA_MAX_48BIT {
        return (UNIFIED_VA_MIN_HINT, UNIFIED_VA_MAX_HINT);
    }
    if gpuvm_base < UNIFIED_VA_MIN_HINT && gpuvm_limit >= UNIFIED_VA_MAX_HINT {
        return (UNIFIED_VA_MIN_HINT, UNIFIED_VA_MAX_HINT);
    }
    (gpuvm_base, gpuvm_limit)
}

/// Validate whether an anonymous `USERPTR` host mapping `[va, va + aligned_size)` is usable.
///
/// When KFD reports a canonical 48-bit GPUVM window, require containment in `[gpuvm_base, gpuvm_limit]`.
/// When KFD reports a synthetic >47-bit aperture (e.g., MI350X `0x2000000000000..0x20000ffffffff`),
/// accept any canonical user VA in `[0x1_0000, 0x7FFF_FFFF_F000]` so `amdgpu_amdkfd_gpuvm.c` and
/// `kfd_chardev.c` `access_ok()` both succeed without re-mapping at an unmappable >47-bit VA.
fn is_userptr_va_in_bounds(
    va: u64,
    aligned_size: u64,
    aperture: &KfdProcessDeviceApertures,
) -> bool {
    let Some(end) = va.checked_add(aligned_size) else {
        return false;
    };
    if aperture.gpuvm_limit <= USER_VA_MAX_48BIT {
        va >= aperture.gpuvm_base && end <= aperture.gpuvm_limit
    } else {
        va >= USER_VA_MIN_48BIT && end <= USER_VA_MAX_48BIT
    }
}

/// Canonical two-step `AMDKFD_IOC_GET_PROCESS_APERTURES_NEW` query.
///
/// Step A queries with `ptr = 0, num_of_nodes = 0` to learn exact `p->n_pdds` (required by
/// patched Linux 6.12 kernels carrying CVE-2026-53376 upper-bound validation, which reject
/// oversized probes like `num_of_nodes = 16` with `-EINVAL`). Step B allocates the exact count
/// and fetches the `56`-byte `KfdProcessDeviceApertures` entries (retrying once if the count
/// grew concurrently).
unsafe fn query_process_apertures_new(
    kfd_fd: i32,
) -> Result<Vec<KfdProcessDeviceApertures>, String> {
    let mut ap_args = KfdIoctlGetProcessAperturesNewArgs {
        kfd_process_device_apertures_ptr: 0,
        num_of_nodes: 0,
        pad: 0,
    };
    kfd_ioctl_call(
        kfd_fd,
        AMDKFD_IOC_GET_PROCESS_APERTURES_NEW,
        &mut ap_args,
        "GET_PROCESS_APERTURES_NEW(count)",
    )?;
    let mut count = ap_args.num_of_nodes as usize;
    if count == 0 {
        return Err("GET_PROCESS_APERTURES_NEW returned 0 nodes".to_string());
    }
    for attempt in 0..2 {
        let mut aps = vec![KfdProcessDeviceApertures::default(); count];
        ap_args.kfd_process_device_apertures_ptr = aps.as_mut_ptr() as u64;
        ap_args.num_of_nodes = count as u32;
        kfd_ioctl_call(
            kfd_fd,
            AMDKFD_IOC_GET_PROCESS_APERTURES_NEW,
            &mut ap_args,
            if attempt == 0 {
                "GET_PROCESS_APERTURES_NEW"
            } else {
                "GET_PROCESS_APERTURES_NEW(retry)"
            },
        )?;
        let returned = ap_args.num_of_nodes as usize;
        if returned <= aps.len() {
            aps.truncate(returned);
            return Ok(aps);
        }
        count = returned;
    }
    Err(format!(
        "GET_PROCESS_APERTURES_NEW node count kept growing (last={count})"
    ))
}

/// Exact Linux `kfd_queue.c` CWSR, control stack, debugger, and EOP sizing for queue creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CwsrEopLayout {
    /// Per-XCC `ctx_save_restore_size` passed to `AMDKFD_IOC_CREATE_QUEUE`.
    pub ctx_save_restore_size: usize,
    /// Per-XCC `ctl_stack_size` passed to `AMDKFD_IOC_CREATE_QUEUE`.
    pub ctl_stack_size: usize,
    /// Per-XCC `debug_memory_size` (`ALIGN(wave_num * 32, 64)`).
    pub debug_memory_size: usize,
    /// Total backing BO size (`ALIGN((cwsr_size + debug_memory_size) * num_xcc, PAGE_SIZE)`).
    pub total_cwsr_bo_size: usize,
    /// `eop_buffer_size` passed to `AMDKFD_IOC_CREATE_QUEUE` (4096 on GFX9/10 including `gfx950`).
    pub eop_buffer_size: usize,
}

/// Compute hardware-exact CWSR/control-stack/debug/BO/EOP sizes matching Linux 6.12
/// `drivers/gpu/drm/amd/amdkfd/kfd_queue.c` (`kfd_queue_ctx_save_restore_size` + `kfd_queue_acquire_buffers`).
pub fn compute_cwsr_eop_layout(node: &KfdNode) -> CwsrEopLayout {
    const HSA_USER_CONTEXT_SAVE_AREA_HEADER_BYTES: usize = 40;
    const DEBUGGER_BYTES_PER_WAVE: usize = 32;
    const DEBUGGER_BYTES_ALIGN: usize = 64;

    let gfxv = node.gfx_target_version.raw;
    let major = node.gfx_target_version.major;
    let minor = node.gfx_target_version.minor;
    let stepping = node.gfx_target_version.stepping;
    // Linux 6.12 `kfd_queue.c`: `eop_buffer_size` is 4096 for all GFX9 (even multi-XCC gfx942/gfx950);
    // multiplying by `num_xcc` fails `!= topo_dev->node_props.eop_buffer_size` with `-EINVAL`.
    let eop_buffer_size = if major >= 11 {
        DEFAULT_EOP_BYTES_GFX11_12
    } else {
        DEFAULT_EOP_BYTES_GFX9_10
    };

    let num_xcc = node.effective_num_xcc() as usize;
    let cu_per_xcc = (node.cu_count() as usize / num_xcc).max(1);
    let wave_num = if gfxv < 100_100 {
        if node.array_count > 0 && node.simd_arrays_per_engine > 0 {
            let cap = (node.array_count / node.simd_arrays_per_engine) as usize * 512;
            (cu_per_xcc * 40).min(cap)
        } else {
            let simd_per_cu = if node.simd_per_cu == 0 {
                4usize
            } else {
                node.simd_per_cu as usize
            };
            let max_waves_per_simd = node.max_waves_per_simd.max(8) as usize;
            cu_per_xcc * (simd_per_cu * max_waves_per_simd).max(16)
        }
    } else {
        cu_per_xcc * 32
    };

    let align_up = |n: usize, a: usize| -> usize { (n.saturating_add(a - 1)) & !(a - 1) };
    let debug_memory_size = align_up(wave_num * DEBUGGER_BYTES_PER_WAVE, DEBUGGER_BYTES_ALIGN);

    let (ctx_save_restore_size, ctl_stack_size) =
        if node.cwsr_size > 0 && node.ctl_stack_size > 0 {
            (node.cwsr_size as usize, node.ctl_stack_size as usize)
        } else {
            let cntl_bytes_per_wave = if gfxv >= 100_100 { 12usize } else { 8usize };
            let mut ctl = align_up(
                HSA_USER_CONTEXT_SAVE_AREA_HEADER_BYTES + wave_num * cntl_bytes_per_wave + 8,
                PAGE_SIZE,
            );
            if (gfxv / 10_000) == 10 {
                ctl = ctl.min(0x7000);
            }
            let default_lds_kb = match (major, minor, stepping) {
                (9, 5, _) => 160u32, // CDNA4 (gfx950) has 160 KiB LDS/CU
                _ => 64u32,
            };
            let lds_per_cu = (node.lds_size_in_kb.max(default_lds_kb) as usize) * 1024;
            let vgpr_per_cu = match (major, minor, stepping) {
                (9, 0, 10) | (9, 4, 2) | (9, 5, 0) => 512 * 1024, // CDNA2/3/4 unified 512 VGPR+AGPR file
                (11, _, _) | (12, _, _) => 384 * 1024,            // RDNA3/4 SIMD32 WGP VGPR file
                _ => 256 * 1024,                                  // Vega20 / RDNA2
            };
            let sgpr_per_cu = 16 * 1024;
            let hwreg_per_cu = 4 * 1024;
            let wg_data_size =
                align_up(cu_per_xcc * (lds_per_cu + vgpr_per_cu + sgpr_per_cu + hwreg_per_cu), PAGE_SIZE);
            (align_up(ctl + wg_data_size, PAGE_SIZE), ctl)
        };

    let total_cwsr_bo_size = align_up((ctx_save_restore_size + debug_memory_size) * num_xcc, PAGE_SIZE);
    CwsrEopLayout {
        ctx_save_restore_size,
        ctl_stack_size,
        debug_memory_size,
        total_cwsr_bo_size,
        eop_buffer_size,
    }
}

/// Compute per-XCC `(ctx_save_restore_size, ctl_stack_size, eop_buffer_size)` for queue creation.
///
/// For the backing CWSR BO allocation size on multi-XCC parts (`num_xcc > 1`), use
/// [`compute_cwsr_eop_layout`]'s `total_cwsr_bo_size`.
pub fn compute_cwsr_and_eop_sizes(node: &KfdNode) -> (usize, usize, usize) {
    let layout = compute_cwsr_eop_layout(node);
    (
        layout.ctx_save_restore_size,
        layout.ctl_stack_size,
        layout.eop_buffer_size,
    )
}

/// Pure-Rust human-readable Linux errno label for clear RunPod hardware diagnostics.
pub fn errno_label(errno: i32) -> &'static str {
    match errno {
        1 => "EPERM (operation not permitted)",
        2 => "ENOENT (no such file or directory)",
        5 => "EIO (input/output error)",
        9 => "EBADF (bad file descriptor)",
        11 => "EAGAIN (resource temporarily unavailable)",
        12 => "ENOMEM (out of memory)",
        13 => "EACCES (permission denied)",
        14 => "EFAULT (bad address)",
        16 => "EBUSY (device or resource busy)",
        17 => "EEXIST (address/file already mapped)",
        19 => "ENODEV (no such device)",
        22 => "EINVAL (invalid argument)",
        28 => "ENOSPC (no space left on device)",
        95 => "EOPNOTSUPP (operation not supported)",
        _ => "errno",
    }
}

#[inline]
const fn align_up_u64(v: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return Some(v);
    }
    let mask = align - 1;
    match v.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Simple deterministic GPUVM bump allocator backed by KFD `gpuvm_base..gpuvm_limit`.
#[derive(Debug, Clone)]
pub struct VaBumpAllocator {
    base: u64,
    limit: u64,
    cursor: u64,
}

impl VaBumpAllocator {
    /// Create an allocator over the inclusive-exclusive range `[base, limit)`.
    pub fn new(base: u64, limit: u64) -> Result<Self, String> {
        if base == 0 || limit <= base {
            return Err(format!("invalid GPUVM aperture [{base:#x}, {limit:#x})"));
        }
        Ok(Self {
            base,
            limit,
            cursor: base,
        })
    }

    pub fn alloc(&mut self, size: u64, align: u64) -> Result<u64, String> {
        if size == 0 {
            return Err("zero-byte GPUVM allocation rejected".to_string());
        }
        if align != 0 && !align.is_power_of_two() {
            return Err(format!("GPUVM alignment {align} is not a power of two"));
        }
        let eff_align = align.max(PAGE_SIZE as u64);
        let aligned = align_up_u64(self.cursor, eff_align)
            .ok_or_else(|| "GPUVM address overflow".to_string())?;
        let end = aligned
            .checked_add(size)
            .ok_or_else(|| "GPUVM allocation size overflow".to_string())?;
        if end > self.limit {
            return Err(format!(
                "GPUVM exhausted: requested {size:#x} at {aligned:#x} exceeds limit {:#x}",
                self.limit
            ));
        }
        self.cursor = end;
        Ok(aligned)
    }

    #[inline]
    pub const fn base(&self) -> u64 {
        self.base
    }

    #[inline]
    pub const fn limit(&self) -> u64 {
        self.limit
    }

    #[inline]
    pub const fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.cursor)
    }
}

/// Device or host-pinned buffer managed by `/dev/kfd`.
#[derive(Debug)]
pub struct AmdGpuBuffer {
    pub handle: u64,
    pub gpu_va: u64,
    pub size: usize,
    pub mmap_offset: u64,
    pub flags: u32,
    pub owner_gpu_id: u32,
    pub mapped_gpu_ids: Vec<u32>,
    pub is_userptr: bool,
    cpu_ptr: *mut u8,
    cpu_mapped_len: usize,
}

unsafe impl Send for AmdGpuBuffer {}

impl AmdGpuBuffer {
    /// Host pointer when this buffer is CPU-mapped (pinned GTT / host-visible VRAM).
    #[inline]
    pub fn cpu_ptr(&self) -> Option<*mut u8> {
        if self.cpu_ptr.is_null() {
            None
        } else {
            Some(self.cpu_ptr)
        }
    }

    /// Borrow host-mapped bytes mutably (caller guarantees GPU is not concurrently writing).
    pub unsafe fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        if self.cpu_ptr.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts_mut(self.cpu_ptr, self.size))
        }
    }
}

/// Loaded AMDHSA kernel ready for AQL dispatch.
#[derive(Debug, Clone)]
pub struct AmdLoadedKernel {
    pub name: String,
    pub descriptor_gpu_va: u64,
    pub code_buf_index: usize,
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub wavefront_size: u32,
}

/// Loaded AMDHSA ELF64 code object holding one or more kernels in executable GPU memory.
#[derive(Debug)]
pub struct AmdCodeObject {
    pub code_buf_index: usize,
    pub base_va: u64,
    pub parsed: ParsedCodeObject,
    pub kernels: Vec<AmdLoadedKernel>,
}

impl AmdCodeObject {
    pub fn kernel(&self, name: &str) -> Option<&AmdLoadedKernel> {
        self.kernels.iter().find(|k| k.name == name)
    }
}

/// User-mode HSA AQL compute queue created via `AMDKFD_IOC_CREATE_QUEUE`.
#[derive(Debug)]
pub struct AmdAqlQueue {
    pub queue_id: u32,
    pub gpu_id: u32,
    pub ring_buf_index: usize,
    pub amd_queue_buf_index: usize,
    pub queue_mem_mode: &'static str,
    pub eop_buf_index: usize,
    pub ctx_save_buf_index: usize,
    doorbell_map: *mut u8,
    doorbell_map_len: usize,
    doorbell_byte_off: usize,
    pub doorbell_offset_raw: u64,
    pub ctx_save_restore_size: usize,
    pub total_cwsr_bo_size: usize,
    pub ctl_stack_size: usize,
    pub eop_buffer_size: usize,
    pub ring: AqlRingAllocator,
}

unsafe impl Send for AmdAqlQueue {}

/// Multi-GPU P2P buffer pool mapping allocations across XGMI/PCIe peers.
#[derive(Debug, Default)]
pub struct AmdP2pPool {
    pub peer_gpu_ids: Vec<u32>,
    pub pooled_handles: Vec<(u64, Vec<u32>)>,
}

impl AmdP2pPool {
    pub fn new(peer_gpu_ids: Vec<u32>) -> Self {
        Self {
            peer_gpu_ids,
            pooled_handles: Vec::new(),
        }
    }

    pub fn record_mapping(&mut self, handle: u64, gpu_ids: &[u32]) {
        self.pooled_handles.push((handle, gpu_ids.to_vec()));
    }
}

/// Queue engine class for [`AmdAuxP2pStream`]'s auxiliary transfer stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmdAuxQueueKind {
    /// PCIe DMA engine (`KFD_IOC_QUEUE_TYPE_SDMA`), used on RDNA 2/3/4 and PCIe CDNA links.
    SdmaPcie,
    /// XGMI-dedicated DMA engine (`KFD_IOC_QUEUE_TYPE_SDMA_XGMI`), used on Instinct MI2xx/MI3xx hives.
    SdmaXgmi,
}

impl AmdAuxQueueKind {
    /// Select queue class from a discovered KFD peer route's `is_xgmi` flag.
    #[inline]
    pub const fn from_is_xgmi(is_xgmi: bool) -> Self {
        if is_xgmi {
            Self::SdmaXgmi
        } else {
            Self::SdmaPcie
        }
    }

    /// Return the exact Linux `kfd_ioctl.h` queue type constant.
    #[inline]
    pub const fn kfd_queue_type(self) -> u32 {
        match self {
            Self::SdmaPcie => KFD_IOC_QUEUE_TYPE_SDMA,
            Self::SdmaXgmi => KFD_IOC_QUEUE_TYPE_SDMA_XGMI,
        }
    }
}

/// One overlapped compute <-> SDMA/P2P stage synchronized by two 64-byte HSA signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pOverlapHandoff {
    pub stage_id: u64,
    pub peer_gpu_id: u32,
    pub link_kind: AmdAuxQueueKind,
    pub bytes: usize,
    /// Signaled by the aux SDMA/P2P queue once inbound peer shard bytes are visible in VRAM.
    pub tx_ready_signal_va: u64,
    /// Signaled by the compute AQL queue once outbound shard bytes are ready for DMA transmit.
    pub compute_done_signal_va: u64,
}

impl P2pOverlapHandoff {
    /// Build an `hsa_barrier_and_packet_t` for the compute queue waiting on inbound P2P completion.
    pub const fn build_compute_wait_barrier(&self, completion_signal: u64) -> AqlBarrierPacket {
        AqlBarrierPacket::new([self.tx_ready_signal_va, 0, 0, 0, 0], completion_signal)
    }

    /// Build an `hsa_barrier_and_packet_t` for the compute queue releasing the outbound shard to SDMA.
    pub const fn build_compute_release_barrier(&self, dep_signals: [u64; 5]) -> AqlBarrierPacket {
        AqlBarrierPacket::new(dep_signals, self.compute_done_signal_va)
    }
}

/// Dual-queue compute + auxiliary SDMA/P2P overlap coordinator.
///
/// Models a primary `COMPUTE_AQL` queue overlapping layer compute with an auxiliary
/// `SDMA` (PCIe) or `SDMA_XGMI` queue exchanging peer shards, coordinated strictly via
/// 64-byte `AmdSignal` values and `AqlBarrierPacket` handoffs (zero host spin-wait between queues).
///
/// ## Primary Sources
/// - HSA Foundation System Architecture Specification v1.2 (`amd_signal_t`, `hsa_barrier_and_packet_t`).
/// - Linux kernel `include/uapi/linux/kfd_ioctl.h` (`KFD_IOC_QUEUE_TYPE_SDMA`, `KFD_IOC_QUEUE_TYPE_SDMA_XGMI`).
///
/// ## Open-Source Engineering Inspiration
/// - `@casual_joker` (magneto): engineering adaptation for aux-stream PCIe P2P overlap.
#[derive(Debug, Clone)]
pub struct AmdAuxP2pStream {
    pub compute_queue_idx: usize,
    pub aux_queue_idx: usize,
    pub peer_gpu_id: u32,
    pub queue_kind: AmdAuxQueueKind,
    pub sdma_engine_id: u32,
    pub tx_ready_signal_va: u64,
    pub compute_done_signal_va: u64,
    next_stage_id: u64,
    in_flight_stages: u64,
    completed_stages: u64,
}

impl AmdAuxP2pStream {
    /// Construct a validated dual-queue overlap stream targeting `peer_gpu_id`.
    ///
    /// Rejects identical queue indices, zero/unaligned signal VAs (must be 64-byte aligned per HSA),
    /// or aliased tx/compute signal addresses.
    pub fn new(
        compute_queue_idx: usize,
        aux_queue_idx: usize,
        peer_gpu_id: u32,
        queue_kind: AmdAuxQueueKind,
        sdma_engine_id: u32,
        tx_ready_signal_va: u64,
        compute_done_signal_va: u64,
    ) -> Result<Self, String> {
        if compute_queue_idx == aux_queue_idx {
            return Err(format!(
                "aux P2P stream requires distinct compute ({compute_queue_idx}) and aux ({aux_queue_idx}) queues"
            ));
        }
        if tx_ready_signal_va == 0 || tx_ready_signal_va % 64 != 0 {
            return Err(format!(
                "tx_ready_signal_va {tx_ready_signal_va:#x} must be non-zero and 64-byte aligned"
            ));
        }
        if compute_done_signal_va == 0 || compute_done_signal_va % 64 != 0 {
            return Err(format!(
                "compute_done_signal_va {compute_done_signal_va:#x} must be non-zero and 64-byte aligned"
            ));
        }
        if tx_ready_signal_va == compute_done_signal_va {
            return Err(
                "tx_ready_signal_va and compute_done_signal_va must be distinct signals"
                    .to_string(),
            );
        }
        Ok(Self {
            compute_queue_idx,
            aux_queue_idx,
            peer_gpu_id,
            queue_kind,
            sdma_engine_id,
            tx_ready_signal_va,
            compute_done_signal_va,
            next_stage_id: 1,
            in_flight_stages: 0,
            completed_stages: 0,
        })
    }

    #[inline]
    pub const fn in_flight_stages(&self) -> u64 {
        self.in_flight_stages
    }

    #[inline]
    pub const fn completed_stages(&self) -> u64 {
        self.completed_stages
    }

    /// Begin an overlapped transfer/compute stage for `bytes > 0`.
    pub fn begin_overlap_stage(&mut self, bytes: usize) -> Result<P2pOverlapHandoff, String> {
        if bytes == 0 {
            return Err("P2P overlap stage byte count must be non-zero".to_string());
        }
        let stage_id = self.next_stage_id;
        self.next_stage_id = self.next_stage_id.wrapping_add(1);
        self.in_flight_stages += 1;
        Ok(P2pOverlapHandoff {
            stage_id,
            peer_gpu_id: self.peer_gpu_id,
            link_kind: self.queue_kind,
            bytes,
            tx_ready_signal_va: self.tx_ready_signal_va,
            compute_done_signal_va: self.compute_done_signal_va,
        })
    }

    /// Submit a barrier-AND packet on the compute AQL ring waiting on `tx_ready_signal_va`.
    ///
    /// # Safety
    /// `ring_base`, `write_ptr`, `read_ptr`, and `doorbell_ptr` must be valid mapped queue buffers.
    pub unsafe fn enqueue_compute_wait_for_p2p(
        &self,
        compute_ring: &mut AqlRingAllocator,
        ring_base: *mut u8,
        write_ptr: *mut u64,
        read_ptr: *const u64,
        doorbell_ptr: *mut u8,
        handoff: &P2pOverlapHandoff,
        completion_signal: u64,
    ) -> Result<u64, String> {
        let bar = handoff.build_compute_wait_barrier(completion_signal);
        let hdr = AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);
        compute_ring.submit_barrier(ring_base, write_ptr, read_ptr, doorbell_ptr, &bar, hdr)
    }

    /// Submit a barrier-AND packet on the compute AQL ring signaling `compute_done_signal_va`
    /// so the aux SDMA/XGMI queue can start transmitting outbound shards without host sync.
    ///
    /// # Safety
    /// `ring_base`, `write_ptr`, `read_ptr`, and `doorbell_ptr` must be valid mapped queue buffers.
    pub unsafe fn enqueue_compute_signal_p2p_ready(
        &self,
        compute_ring: &mut AqlRingAllocator,
        ring_base: *mut u8,
        write_ptr: *mut u64,
        read_ptr: *const u64,
        doorbell_ptr: *mut u8,
        handoff: &P2pOverlapHandoff,
        dep_signals: [u64; 5],
    ) -> Result<u64, String> {
        let bar = handoff.build_compute_release_barrier(dep_signals);
        let hdr = AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);
        compute_ring.submit_barrier(ring_base, write_ptr, read_ptr, doorbell_ptr, &bar, hdr)
    }

    /// Mark an in-flight overlap stage completed.
    pub fn complete_stage(&mut self, handoff: &P2pOverlapHandoff) -> Result<(), String> {
        if handoff.peer_gpu_id != self.peer_gpu_id {
            return Err(format!(
                "handoff peer_gpu_id {} does not match stream peer {}",
                handoff.peer_gpu_id, self.peer_gpu_id
            ));
        }
        if self.in_flight_stages == 0 {
            return Err("cannot complete stage when no P2P stages are in flight".to_string());
        }
        self.in_flight_stages -= 1;
        self.completed_stages += 1;
        Ok(())
    }
}

/// Snapshot of AQL queue hardware parameters and live pointer state for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AqlQueueDiagnostics {
    pub queue_id: u32,
    pub ring_va: u64,
    pub ring_cpu_va: u64,
    pub amd_queue_va: u64,
    pub queue_mem_mode: &'static str,
    pub ctrl_va: u64,
    pub ctrl_cpu_va: u64,
    pub rptr_va: u64,
    pub rptr_cpu_va: u64,
    pub write_ptr: u64,
    pub read_ptr: u64,
    pub doorbell_offset_raw: u64,
    pub doorbell_map_len: usize,
    pub doorbell_byte_off: usize,
    pub eop_va: u64,
    pub eop_size: usize,
    pub ctx_va: u64,
    pub ctx_size: usize,
    pub total_cwsr_bo_size: usize,
    pub ctl_stack_size: usize,
}

/// Raw Linux `ioctl` wrapper returning `Err` with errno + label on failure.
unsafe fn kfd_ioctl_call<T>(fd: i32, req: u64, arg: &mut T, name: &str) -> Result<(), String> {
    let rc = ioctl(fd, req, arg as *mut T);
    if rc < 0 {
        let e = last_errno();
        return Err(format!("{name} failed: errno={e} [{}]", errno_label(e)));
    }
    Ok(())
}

fn open_rw_cloexec(path: &str) -> Result<i32, String> {
    let cpath = CString::new(path).map_err(|_| format!("interior NUL in path '{path}'"))?;
    let fd = unsafe { open(cpath.as_ptr(), O_RDWR | O_CLOEXEC) };
    if fd < 0 {
        let e = last_errno();
        return Err(format!("open('{path}') failed: errno={e} [{}]", errno_label(e)));
    }
    Ok(fd)
}

/// Safe high-level handle to one AMD GPU exposed via Linux `/dev/kfd` + `/dev/dri/renderD*`.
///
/// Zero ROCm, zero HIP, zero HSA runtime. Uses raw `amdkfd` ioctls and user-mode AQL queues.
///
/// Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
pub struct AmdKfdDevice {
    kfd_fd: i32,
    render_fd: i32,
    kfd_version: (u32, u32),
    aperture: KfdProcessDeviceApertures,
    node: KfdNode,
    topology: KfdTopology,
    caps: ArchCaps,
    va_alloc: VaBumpAllocator,
    buffers: Vec<Option<AmdGpuBuffer>>,
    queues: Vec<Option<AmdAqlQueue>>,
    events: Vec<u32>,
    p2p_pool: AmdP2pPool,
}

unsafe impl Send for AmdKfdDevice {}

impl AmdKfdDevice {
    /// Open `/dev/kfd`, discover host KFD topology, and bind the requested GPU node index.
    pub fn open(gpu_index: Option<usize>) -> Result<Self, String> {
        let topology = KfdTopology::discover_system()?;
        let gpus = topology.gpu_nodes();
        if gpus.is_empty() {
            return Err("no AMD GPU nodes discovered under /sys/class/kfd/kfd/topology/nodes".to_string());
        }
        let idx = gpu_index.unwrap_or(0);
        let node = (*gpus
            .get(idx)
            .ok_or_else(|| format!("GPU index {idx} out of range ({} discovered)", gpus.len()))?)
        .clone();
        Self::open_node(node, topology)
    }

    /// Open a specific discovered [`KfdNode`] directly.
    pub fn open_node(node: KfdNode, topology: KfdTopology) -> Result<Self, String> {
        let caps = node.arch_caps().ok_or_else(|| {
            format!(
                "unsupported AMD gfx_target_version {}.{}.{}",
                node.gfx_target_version.major,
                node.gfx_target_version.minor,
                node.gfx_target_version.stepping
            )
        })?;
        let render_path = node
            .render_node_path()
            .ok_or_else(|| format!("KFD node {} missing drm_render_minor", node.node_id))?;

        let kfd_fd = open_rw_cloexec("/dev/kfd")?;
        let render_fd = match open_rw_cloexec(&render_path) {
            Ok(fd) => fd,
            Err(e) => {
                unsafe { close(kfd_fd) };
                return Err(e);
            }
        };

        let init = (|| -> Result<(KfdIoctlGetVersionArgs, KfdProcessDeviceApertures), String> {
            let mut ver = KfdIoctlGetVersionArgs::default();
            unsafe {
                kfd_ioctl_call(kfd_fd, AMDKFD_IOC_GET_VERSION, &mut ver, "GET_VERSION")?;
            }
            if ver.major_version != KFD_IOCTL_MAJOR_VERSION {
                return Err(format!(
                    "incompatible KFD ABI major version {} (expected {})",
                    ver.major_version, KFD_IOCTL_MAJOR_VERSION
                ));
            }
            let mut vm = KfdIoctlAcquireVmArgs {
                drm_fd: render_fd as u32,
                gpu_id: node.gpu_id,
            };
            unsafe {
                kfd_ioctl_call(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &mut vm, "ACQUIRE_VM")?;
            }
            let aps = unsafe { query_process_apertures_new(kfd_fd)? };
            let my_ap = select_process_aperture(&aps, node.gpu_id)?;
            Ok((ver, my_ap))
        })();

        let (ver, ap) = match init {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    close(render_fd);
                    close(kfd_fd);
                }
                return Err(e);
            }
        };

        // Prefer a canonical 48-bit user VA slice so `MAP_FIXED_NOREPLACE` yields unified
        // `cpu_ptr == gpu_va` and passes Linux 6.12 `kfd_chardev.c` `access_ok()` checks.
        let (va_base, va_limit) = select_unified_va_window(ap.gpuvm_base, ap.gpuvm_limit);
        let va_alloc = match VaBumpAllocator::new(va_base, va_limit) {
            Ok(a) => a,
            Err(e) => {
                unsafe {
                    close(render_fd);
                    close(kfd_fd);
                }
                return Err(e);
            }
        };

        let peer_gpu_ids = topology
            .gpu_nodes()
            .into_iter()
            .map(|n| n.gpu_id)
            .collect();

        Ok(Self {
            kfd_fd,
            render_fd,
            kfd_version: (ver.major_version, ver.minor_version),
            aperture: ap,
            node,
            topology,
            caps,
            va_alloc,
            buffers: Vec::new(),
            queues: Vec::new(),
            events: Vec::new(),
            p2p_pool: AmdP2pPool::new(peer_gpu_ids),
        })
    }

    #[inline]
    pub const fn kfd_version(&self) -> (u32, u32) {
        self.kfd_version
    }

    #[inline]
    pub const fn aperture(&self) -> &KfdProcessDeviceApertures {
        &self.aperture
    }

    #[inline]
    pub const fn va_remaining(&self) -> u64 {
        self.va_alloc.remaining()
    }

    #[inline]
    pub const fn gpu_id(&self) -> u32 {
        self.node.gpu_id
    }

    #[inline]
    pub fn node(&self) -> &KfdNode {
        &self.node
    }

    #[inline]
    pub fn topology(&self) -> &KfdTopology {
        &self.topology
    }

    #[inline]
    pub const fn arch_caps(&self) -> &ArchCaps {
        &self.caps
    }

    #[inline]
    pub fn p2p_pool(&self) -> &AmdP2pPool {
        &self.p2p_pool
    }

    #[inline]
    pub fn buffer(&self, id: usize) -> Result<&AmdGpuBuffer, String> {
        self.buffers
            .get(id)
            .and_then(|b| b.as_ref())
            .ok_or_else(|| format!("invalid buffer id {id}"))
    }

    #[inline]
    pub fn buffer_mut(&mut self, id: usize) -> Result<&mut AmdGpuBuffer, String> {
        self.buffers
            .get_mut(id)
            .and_then(|b| b.as_mut())
            .ok_or_else(|| format!("invalid buffer id {id}"))
    }

    /// Query available VRAM bytes reported by `AMDKFD_IOC_AVAILABLE_MEMORY`.
    pub fn query_available_vram(&self) -> Result<u64, String> {
        let mut args = KfdIoctlGetAvailableMemoryArgs {
            available: 0,
            gpu_id: self.node.gpu_id,
            pad: 0,
        };
        unsafe {
            kfd_ioctl_call(
                self.kfd_fd,
                AMDKFD_IOC_AVAILABLE_MEMORY,
                &mut args,
                "AVAILABLE_MEMORY",
            )?;
        }
        Ok(args.available)
    }

    fn alloc_raw(&mut self, size: usize, flags: u32, cpu_map: bool) -> Result<usize, String> {
        let aligned_size = align_up_u64(size.max(PAGE_SIZE) as u64, PAGE_SIZE as u64)
            .ok_or_else(|| "allocation size overflow".to_string())?;
        let gpu_va = self.va_alloc.alloc(aligned_size, PAGE_SIZE as u64)?;
        let mut args = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: gpu_va,
            size: aligned_size,
            handle: 0,
            mmap_offset: 0,
            gpu_id: self.node.gpu_id,
            flags,
        };
        unsafe {
            kfd_ioctl_call(
                self.kfd_fd,
                AMDKFD_IOC_ALLOC_MEMORY_OF_GPU,
                &mut args,
                "ALLOC_MEMORY_OF_GPU",
            )?;
        }

        let (cpu_ptr, cpu_mapped_len) = if cpu_map {
            // VRAM|PUBLIC and GTT allocations mmap on the DRM render node fd (`render_fd`),
            // NOT `/dev/kfd` (doorbell/event/MMIO_REMAP mmap on `/dev/kfd`).
            // First try `MAP_FIXED_NOREPLACE` at `gpu_va` so `cpu_ptr == gpu_va` (unified SVM),
            // matching upstream ROCT-Thunk-Interface requirements for AQL queue pointers.
            let mut p = unsafe {
                mmap(
                    gpu_va as *mut u8,
                    aligned_size as usize,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_FIXED_NOREPLACE,
                    self.render_fd,
                    args.mmap_offset as i64,
                )
            };
            if p == MAP_FAILED {
                p = unsafe {
                    mmap(
                        ptr::null_mut(),
                        aligned_size as usize,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        self.render_fd,
                        args.mmap_offset as i64,
                    )
                };
            }
            if p == MAP_FAILED {
                let err = last_errno();
                let mut free_args = KfdIoctlFreeMemoryOfGpuArgs {
                    handle: args.handle,
                };
                unsafe {
                    let _ = ioctl(self.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free_args);
                }
                return Err(format!(
                    "render node mmap failed: errno={err} [{}] (va={gpu_va:#x}, mmap_off={:#x}, len={aligned_size})",
                    errno_label(err),
                    args.mmap_offset
                ));
            }
            (p, aligned_size as usize)
        } else {
            (ptr::null_mut(), 0)
        };

        let buf_id = self.buffers.len();
        self.buffers.push(Some(AmdGpuBuffer {
            handle: args.handle,
            gpu_va,
            size: aligned_size as usize,
            mmap_offset: args.mmap_offset,
            flags,
            owner_gpu_id: self.node.gpu_id,
            mapped_gpu_ids: Vec::new(),
            is_userptr: false,
            cpu_ptr,
            cpu_mapped_len,
        }));

        if let Err(e) = self.map_to_gpus(buf_id, &[self.node.gpu_id]) {
            let _ = self.free_buffer(buf_id);
            return Err(e);
        }
        Ok(buf_id)
    }

    /// Allocate host-anonymous `USERPTR` memory registered with KFD (`cpu_ptr == gpu_va`).
    ///
    /// Per `include/uapi/linux/kfd_ioctl.h`, `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR` overloads
    /// `mmap_offset` to pass the page-aligned host virtual address directly — zero SDMA copy,
    /// zero `render_fd` mmap required.
    pub fn alloc_userptr(&mut self, size: usize, executable: bool) -> Result<usize, String> {
        let aligned_size = align_up_u64(size.max(PAGE_SIZE) as u64, PAGE_SIZE as u64)
            .ok_or_else(|| "USERPTR allocation size overflow".to_string())?;
        let host_ptr = unsafe {
            mmap(
                ptr::null_mut(),
                aligned_size as usize,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if host_ptr == MAP_FAILED {
            let e = last_errno();
            return Err(format!("USERPTR anonymous mmap failed: errno={e} [{}]", errno_label(e)));
        }
        let mut chosen_ptr = host_ptr;
        let mut va = host_ptr as u64;
        if !is_userptr_va_in_bounds(va, aligned_size, &self.aperture) {
            unsafe {
                let _ = munmap(host_ptr, aligned_size as usize);
            }
            let fixed_va = self.va_alloc.alloc(aligned_size, PAGE_SIZE as u64)?;
            let p = unsafe {
                mmap(
                    fixed_va as *mut u8,
                    aligned_size as usize,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p == MAP_FAILED {
                let e = last_errno();
                return Err(format!(
                    "USERPTR fixed mmap at {fixed_va:#x} failed: errno={e} [{}]",
                    errno_label(e)
                ));
            }
            chosen_ptr = p;
            va = p as u64;
        }
        // Fault pages in before registering userptr with KFD.
        unsafe {
            ptr::write_bytes(chosen_ptr, 0, aligned_size as usize);
        }

        let mut flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        if executable {
            flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
        }

        let mut args = KfdIoctlAllocMemoryOfGpuArgs {
            va_addr: va,
            size: aligned_size,
            handle: 0,
            mmap_offset: va,
            gpu_id: self.node.gpu_id,
            flags,
        };
        if let Err(e) = unsafe {
            kfd_ioctl_call(
                self.kfd_fd,
                AMDKFD_IOC_ALLOC_MEMORY_OF_GPU,
                &mut args,
                "ALLOC_MEMORY_OF_GPU(USERPTR)",
            )
        } {
            unsafe {
                let _ = munmap(chosen_ptr, aligned_size as usize);
            }
            return Err(e);
        }

        let buf_id = self.buffers.len();
        self.buffers.push(Some(AmdGpuBuffer {
            handle: args.handle,
            gpu_va: va,
            size: aligned_size as usize,
            mmap_offset: va,
            flags,
            owner_gpu_id: self.node.gpu_id,
            mapped_gpu_ids: Vec::new(),
            is_userptr: true,
            cpu_ptr: chosen_ptr,
            cpu_mapped_len: aligned_size as usize,
        }));
        if let Err(e) = self.map_to_gpus(buf_id, &[self.node.gpu_id]) {
            let _ = self.free_buffer(buf_id);
            return Err(e);
        }
        Ok(buf_id)
    }

    /// Allocate device-local VRAM (writable, executable, non-substitutable) and map to this GPU.
    pub fn alloc_vram(&mut self, size: usize) -> Result<usize, String> {
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        self.alloc_raw(size, flags, false)
    }

    /// Allocate host-pinned coherent GTT memory mapped into both CPU and GPU address spaces
    /// (no `PUBLIC` flag on GTT per upstream `ROCT-Thunk-Interface` / `amdgpu_amdkfd_gpuvm.c`).
    pub fn alloc_host_pinned(&mut self, size: usize) -> Result<usize, String> {
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        self.alloc_raw(size, flags, true)
    }

    /// Allocate executable host-visible code-object memory (`GTT|EXECUTABLE` first,
    /// automatic `USERPTR|EXECUTABLE` fallback if a kernel rejects GTT exec).
    pub fn alloc_host_executable(&mut self, size: usize) -> Result<usize, String> {
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
            | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        self.alloc_raw(size, flags, true)
            .or_else(|_gtt_err| self.alloc_userptr(size, true))
    }

    /// Allocate a host-mapped VRAM/GTT buffer suitable for XGMI/PCIe peer-to-peer sharing.
    pub fn alloc_p2p_vram(&mut self, size: usize, peer_gpu_ids: &[u32]) -> Result<usize, String> {
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
            | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        let id = self.alloc_raw(size, flags, false)?;
        let mut all_ids = vec![self.node.gpu_id];
        for &gid in peer_gpu_ids {
            if !all_ids.contains(&gid) {
                all_ids.push(gid);
            }
        }
        self.map_to_gpus(id, &all_ids)?;
        let handle = self.buffer(id)?.handle;
        self.p2p_pool.record_mapping(handle, &all_ids);
        Ok(id)
    }

    /// Map a buffer handle into the GPUVM of one or more GPUs (XGMI / PCIe P2P).
    ///
    /// Implements the `n_success` partial-retry loop specified by `kfd_ioctl.h`.
    pub fn map_to_gpus(&mut self, buf_id: usize, gpu_ids: &[u32]) -> Result<(), String> {
        let (handle, pending): (u64, Vec<u32>) = {
            let buf = self.buffer(buf_id)?;
            let mut dedup = Vec::new();
            for &gid in gpu_ids {
                if !buf.mapped_gpu_ids.contains(&gid) && !dedup.contains(&gid) {
                    dedup.push(gid);
                }
            }
            (buf.handle, dedup)
        };
        if pending.is_empty() {
            return Ok(());
        }
        let mut args = KfdIoctlMapMemoryToGpuArgs {
            handle,
            device_ids_array_ptr: pending.as_ptr() as u64,
            n_devices: pending.len() as u32,
            n_success: 0,
        };
        while args.n_success < args.n_devices {
            let prev = args.n_success;
            unsafe {
                kfd_ioctl_call(
                    self.kfd_fd,
                    AMDKFD_IOC_MAP_MEMORY_TO_GPU,
                    &mut args,
                    "MAP_MEMORY_TO_GPU",
                )?;
            }
            if args.n_success == prev {
                return Err("MAP_MEMORY_TO_GPU made no forward progress".to_string());
            }
        }
        let buf = self.buffer_mut(buf_id)?;
        buf.mapped_gpu_ids.extend(pending);
        Ok(())
    }

    /// Unmap, munmap (if CPU-mapped), and free a GPU buffer cleanly.
    pub fn free_buffer(&mut self, buf_id: usize) -> Result<(), String> {
        let Some(buf) = self.buffers.get_mut(buf_id).and_then(|s| s.take()) else {
            return Ok(());
        };
        self.teardown_buffer(buf);
        Ok(())
    }

    fn teardown_buffer(&self, buf: AmdGpuBuffer) {
        if !buf.mapped_gpu_ids.is_empty() {
            let mut uargs = KfdIoctlUnmapMemoryFromGpuArgs {
                handle: buf.handle,
                device_ids_array_ptr: buf.mapped_gpu_ids.as_ptr() as u64,
                n_devices: buf.mapped_gpu_ids.len() as u32,
                n_success: 0,
            };
            unsafe {
                let _ = ioctl(self.kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &mut uargs);
            }
        }
        if !buf.cpu_ptr.is_null() && buf.cpu_mapped_len > 0 {
            unsafe {
                let _ = munmap(buf.cpu_ptr, buf.cpu_mapped_len);
            }
        }
        let mut fargs = KfdIoctlFreeMemoryOfGpuArgs { handle: buf.handle };
        unsafe {
            let _ = ioctl(self.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut fargs);
        }
    }

    /// Create a user-mode HSA AQL compute queue with `num_packets` power-of-two slots.
    pub fn create_aql_queue(&mut self, num_packets: usize) -> Result<usize, String> {
        self.create_queue_internal(num_packets, KFD_IOC_QUEUE_TYPE_COMPUTE_AQL, 0)
    }

    /// Create an auxiliary KFD SDMA queue (`SDMA` for PCIe or `SDMA_XGMI` for XGMI hives)
    /// for overlapping peer-to-peer transfers with compute via [`AmdAuxP2pStream`].
    pub fn create_sdma_queue(
        &mut self,
        num_packets: usize,
        queue_kind: AmdAuxQueueKind,
        sdma_engine_id: u32,
    ) -> Result<usize, String> {
        self.create_queue_internal(num_packets, queue_kind.kfd_queue_type(), sdma_engine_id)
    }

    /// Allocate queue/signal memory matching ROCR (`USERPTR | COHERENT` by default, with
    /// `EXECUTABLE` for ring buffers and automatic `GTT` fallback). Set
    /// `DYALITH_AMD_QUEUE_MEM=gtt` to force host-pinned `GTT | UNCACHED` for A/B diagnostics.
    pub fn alloc_queue_bo(&mut self, size: usize, executable: bool) -> Result<(usize, &'static str), String> {
        let prefer_gtt = std::env::var("DYALITH_AMD_QUEUE_MEM")
            .map(|v| v.eq_ignore_ascii_case("gtt"))
            .unwrap_or(false);
        if prefer_gtt {
            if let Ok(idx) = self.alloc_host_pinned(size) {
                let eq = self.buffer(idx)?.cpu_ptr().map(|p| p as u64)
                    == Some(self.buffer(idx)?.gpu_va);
                if eq {
                    return Ok((idx, "gtt"));
                }
                let _ = self.free_buffer(idx);
            }
            let idx = self.alloc_userptr(size, executable)?;
            return Ok((idx, "userptr-fallback"));
        }
        match self.alloc_userptr(size, executable) {
            Ok(idx) => Ok((idx, "userptr")),
            Err(_uerr) => {
                let idx = self.alloc_host_pinned(size)?;
                Ok((idx, "gtt-fallback"))
            }
        }
    }

    fn create_queue_internal(
        &mut self,
        num_packets: usize,
        queue_type: u32,
        sdma_engine_id: u32,
    ) -> Result<usize, String> {
        let ring_bytes = num_packets
            .checked_mul(AQL_PACKET_SIZE)
            .ok_or_else(|| "AQL ring byte size overflow".to_string())?;
        let doorbell_width = DoorbellWidth::from_kfd_doorbell_type(self.node.doorbell_type());
        let ring = AqlRingAllocator::new(ring_bytes, doorbell_width)?;

        let cwsr_layout = compute_cwsr_eop_layout(&self.node);
        let ctx_save_bytes = cwsr_layout.ctx_save_restore_size;
        let ctl_stack_bytes = cwsr_layout.ctl_stack_size;
        let eop_bytes = cwsr_layout.eop_buffer_size;
        let total_cwsr_bo_size = cwsr_layout.total_cwsr_bo_size;

        // Match ROCR `amd_aql_queue.cpp`: allocate `ring_buf_` (`USERPTR|EXECUTABLE`) and a
        // single 4 KiB page-aligned `amd_queue_v2_t` BO holding `write_dispatch_id` (+56),
        // `read_dispatch_id` (+128), and the doorbell `amd_signal_t` (+2560) inside the same
        // page so `kfd_queue_buffer_get` maps both pointers cleanly and MEC reads valid fields.
        let (ring_buf_index, ring_mode) = self.alloc_queue_bo(ring_bytes, true)?;
        let (amd_queue_buf_index, q_mode) = self.alloc_queue_bo(PAGE_SIZE, false)?;
        let queue_mem_mode = if ring_mode == q_mode { ring_mode } else { "mixed" };

        let eop_buf_index = self.alloc_vram(eop_bytes)?;
        // Per Linux 6.12 `kfd_queue.c`: `cwsr_bo` MUST equal `ALIGN((cwsr_size + debug_memory_size) * num_xcc, PAGE_SIZE)`,
        // while `qargs.ctx_save_restore_size` carries the per-XCC `cwsr_size`.
        // Prefer host-pinned GTT (zeroed) matching ROCT, falling back to VRAM if GTT is constrained.
        let ctx_save_buf_index = match self.alloc_host_pinned(total_cwsr_bo_size) {
            Ok(idx) => {
                if let Some(p) = self.buffer(idx)?.cpu_ptr() {
                    unsafe { ptr::write_bytes(p, 0, total_cwsr_bo_size) };
                }
                idx
            }
            Err(_) => self.alloc_vram(total_cwsr_bo_size)?,
        };

        let ring_va = self.buffer(ring_buf_index)?.gpu_va;
        let ring_ptr = self
            .buffer(ring_buf_index)?
            .cpu_ptr()
            .ok_or("AQL ring buffer missing CPU map")?;
        let amd_queue_va = self.buffer(amd_queue_buf_index)?.gpu_va;
        let amd_queue_ptr = self
            .buffer(amd_queue_buf_index)?
            .cpu_ptr()
            .ok_or("amd_queue_v2_t buffer missing CPU map")?;
        let wp_va = amd_queue_va + AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET as u64;
        let rp_va = amd_queue_va + AMD_QUEUE_READ_DISPATCH_ID_OFFSET as u64;
        let db_sig_va = amd_queue_va + AMD_QUEUE_DOORBELL_SIGNAL_OFFSET as u64;
        let eop_va = self.buffer(eop_buf_index)?.gpu_va;
        let ctx_va = self.buffer(ctx_save_buf_index)?.gpu_va;

        let simd_per_cu = if self.node.simd_per_cu == 0 {
            4
        } else {
            self.node.simd_per_cu
        };
        let max_cu_id = self.node.cu_count().saturating_sub(1);
        let max_wave_id = self
            .node
            .max_waves_per_simd
            .saturating_mul(simd_per_cu)
            .saturating_sub(1);

        unsafe {
            // Initialize every 64-byte slot header to `HSA_PACKET_TYPE_INVALID` (0x0001),
            // never 0x0000 (`VENDOR_SPECIFIC`).
            ptr::write_bytes(ring_ptr, 0, ring_bytes);
            for slot in 0..num_packets {
                ptr::write_volatile(
                    ring_ptr.add(slot * AQL_PACKET_SIZE) as *mut u16,
                    0x0001u16,
                );
            }
            ptr::write_bytes(amd_queue_ptr, 0, PAGE_SIZE);
            let aq = AmdQueueV2::new(
                ring_va,
                num_packets as u32,
                db_sig_va,
                self.aperture.lds_base,
                self.aperture.scratch_base,
                max_cu_id,
                max_wave_id,
            );
            ptr::write(amd_queue_ptr as *mut AmdQueueV2, aq);
            ptr::write(
                amd_queue_ptr.add(AMD_QUEUE_DOORBELL_SIGNAL_OFFSET) as *mut AmdSignal,
                AmdSignal::new_doorbell(0, amd_queue_va),
            );
        }

        let mut qargs = KfdIoctlCreateQueueArgs {
            ring_base_address: ring_va,
            write_pointer_address: wp_va,
            read_pointer_address: rp_va,
            doorbell_offset: 0,
            ring_size: ring_bytes as u32,
            gpu_id: self.node.gpu_id,
            queue_type,
            queue_percentage: KFD_MAX_QUEUE_PERCENTAGE,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: eop_va,
            eop_buffer_size: eop_bytes as u64,
            ctx_save_restore_address: ctx_va,
            ctx_save_restore_size: ctx_save_bytes as u32,
            ctl_stack_size: ctl_stack_bytes as u32,
            sdma_engine_id,
            metadata_ring_size: 0,
        };
        unsafe {
            kfd_ioctl_call(
                self.kfd_fd,
                AMDKFD_IOC_CREATE_QUEUE,
                &mut qargs,
                "CREATE_QUEUE",
            )
            .map_err(|e| {
                format!(
                    "{e} [gpu_id={}, type={queue_type}, num_xcc={}, ring={ring_va:#x}/{ring_bytes}B, wp={wp_va:#x}, rp={rp_va:#x}, eop={eop_va:#x}/{eop_bytes}B, cwsr={ctx_va:#x} (per_xcc={ctx_save_bytes}B, bo={total_cwsr_bo_size}B, dbg={}B), ctl_stack={ctl_stack_bytes}B]",
                    self.node.gpu_id,
                    self.node.effective_num_xcc(),
                    cwsr_layout.debug_memory_size
                )
            })?;
        }

        // Upstream `kfd_doorbell_process_slice()` is `roundup(1024 * doorbell_size, PAGE_SIZE)`:
        // 8192 bytes (2 pages) on GFX9/10/11/12 (64-bit doorbells), 4096 bytes on pre-GFX9.
        // Try the primary slice first, falling back to the alternate slice on `EINVAL`.
        let primary_slice = if matches!(doorbell_width, DoorbellWidth::Bit64) {
            2 * PAGE_SIZE
        } else {
            PAGE_SIZE
        };
        let alt_slice = if primary_slice == PAGE_SIZE {
            2 * PAGE_SIZE
        } else {
            PAGE_SIZE
        };
        let mut chosen_map = MAP_FAILED;
        let mut chosen_len = 0usize;
        let mut chosen_byte_off = 0usize;
        let mut last_db_err = 0i32;
        for slice in [primary_slice, alt_slice] {
            let db_page_off = qargs.doorbell_offset & !((slice as u64) - 1);
            let db_byte_off = (qargs.doorbell_offset & ((slice as u64) - 1)) as usize;
            let p = unsafe {
                mmap(
                    ptr::null_mut(),
                    slice,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    self.kfd_fd,
                    db_page_off as i64,
                )
            };
            if p != MAP_FAILED {
                chosen_map = p;
                chosen_len = slice;
                chosen_byte_off = db_byte_off;
                break;
            }
            last_db_err = last_errno();
        }
        if chosen_map == MAP_FAILED {
            let mut dargs = KfdIoctlDestroyQueueArgs {
                queue_id: qargs.queue_id,
                pad: 0,
            };
            unsafe {
                let _ = ioctl(self.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dargs);
            }
            return Err(format!(
                "doorbell mmap failed on /dev/kfd: errno={last_db_err} [{}] (doorbell_offset={:#x})",
                errno_label(last_db_err),
                qargs.doorbell_offset
            ));
        }

        // Populate `hsa_queue.id` and the doorbell `amd_signal_t` once KFD assigns them.
        unsafe {
            let db_va = chosen_map.add(chosen_byte_off) as u64;
            let aq_mut = &mut *(amd_queue_ptr as *mut AmdQueueV2);
            ptr::write_volatile(&mut aq_mut.hsa_queue.id, u64::from(qargs.queue_id));
            ptr::write(
                amd_queue_ptr.add(AMD_QUEUE_DOORBELL_SIGNAL_OFFSET) as *mut AmdSignal,
                AmdSignal::new_doorbell(db_va, amd_queue_va),
            );
            fence(Ordering::Release);
        }

        let qid = self.queues.len();
        self.queues.push(Some(AmdAqlQueue {
            queue_id: qargs.queue_id,
            gpu_id: self.node.gpu_id,
            ring_buf_index,
            amd_queue_buf_index,
            queue_mem_mode,
            eop_buf_index,
            ctx_save_buf_index,
            doorbell_map: chosen_map,
            doorbell_map_len: chosen_len,
            doorbell_byte_off: chosen_byte_off,
            doorbell_offset_raw: qargs.doorbell_offset,
            ctx_save_restore_size: ctx_save_bytes,
            total_cwsr_bo_size,
            ctl_stack_size: ctl_stack_bytes,
            eop_buffer_size: eop_bytes,
            ring,
        }));
        Ok(qid)
    }

    /// Inspect live queue hardware parameters and read/write dispatch indices.
    pub fn queue_diagnostics(&self, queue_idx: usize) -> Result<AqlQueueDiagnostics, String> {
        let q = self
            .queues
            .get(queue_idx)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| format!("invalid queue index {queue_idx}"))?;
        let ring_buf = self.buffer(q.ring_buf_index)?;
        let aq_buf = self.buffer(q.amd_queue_buf_index)?;
        let eop_buf = self.buffer(q.eop_buf_index)?;
        let ctx_buf = self.buffer(q.ctx_save_buf_index)?;
        let aq_cpu = aq_buf.cpu_ptr().ok_or("amd_queue_v2_t buffer missing CPU map")?;
        let wptr_ptr = unsafe { aq_cpu.add(AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET) };
        let rptr_ptr = unsafe { aq_cpu.add(AMD_QUEUE_READ_DISPATCH_ID_OFFSET) };
        let wp = unsafe { ptr::read_volatile(wptr_ptr as *const u64) };
        let rp = unsafe { ptr::read_volatile(rptr_ptr as *const u64) };
        Ok(AqlQueueDiagnostics {
            queue_id: q.queue_id,
            ring_va: ring_buf.gpu_va,
            ring_cpu_va: ring_buf.cpu_ptr().map(|p| p as u64).unwrap_or(0),
            amd_queue_va: aq_buf.gpu_va,
            queue_mem_mode: q.queue_mem_mode,
            ctrl_va: aq_buf.gpu_va + AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET as u64,
            ctrl_cpu_va: wptr_ptr as u64,
            rptr_va: aq_buf.gpu_va + AMD_QUEUE_READ_DISPATCH_ID_OFFSET as u64,
            rptr_cpu_va: rptr_ptr as u64,
            write_ptr: wp,
            read_ptr: rp,
            doorbell_offset_raw: q.doorbell_offset_raw,
            doorbell_map_len: q.doorbell_map_len,
            doorbell_byte_off: q.doorbell_byte_off,
            eop_va: eop_buf.gpu_va,
            eop_size: q.eop_buffer_size,
            ctx_va: ctx_buf.gpu_va,
            ctx_size: q.ctx_save_restore_size,
            total_cwsr_bo_size: q.total_cwsr_bo_size,
            ctl_stack_size: q.ctl_stack_size,
        })
    }

    /// Load an AMDHSA ELF64 code object into executable GPU memory and resolve kernel descriptors.
    pub fn load_code_object(&mut self, elf_bytes: &[u8]) -> Result<AmdCodeObject, String> {
        let parsed = parse_amdhsa_elf64(elf_bytes)?;
        if parsed.kernels.is_empty() {
            return Err("AMDHSA code object contains no kernel descriptors".to_string());
        }
        let ro_len = parsed.rodata.len();
        let text_off = align_up_u64(ro_len as u64, 0x1000)
            .ok_or_else(|| "code object alignment overflow".to_string())? as usize;
        let total = text_off
            .checked_add(parsed.text.len())
            .ok_or_else(|| "code object size overflow".to_string())?;
        // Prefer `GTT|EXECUTABLE`, automatically falling back to `USERPTR|EXECUTABLE`.
        let code_buf_index = self.alloc_host_executable(total)?;
        let base_va = self.buffer(code_buf_index)?.gpu_va;
        if base_va % 64 != 0 || (base_va + text_off as u64) % 256 != 0 {
            let _ = self.free_buffer(code_buf_index);
            return Err(format!(
                "code object GPU VA misaligned: base={base_va:#x}, text_off={text_off:#x}"
            ));
        }
        let ptr = self
            .buffer(code_buf_index)?
            .cpu_ptr()
            .ok_or("code buffer missing CPU pointer")?;

        unsafe {
            ptr::write_bytes(ptr, 0, total);
            ptr::copy_nonoverlapping(parsed.rodata.as_ptr(), ptr, ro_len);
            ptr::copy_nonoverlapping(parsed.text.as_ptr(), ptr.add(text_off), parsed.text.len());
        }

        // Recompute `kernel_code_entry_byte_offset` for our packed `(rodata@0, text@text_off)` layout.
        let mut kernels = Vec::with_capacity(parsed.kernels.len());
        for pk in &parsed.kernels {
            let kd_off = pk.descriptor_offset_in_rodata;
            let kd_va = base_va + kd_off as u64;
            let entry_va = base_va + text_off as u64 + pk.code_offset_in_text as u64;
            if kd_va % 64 != 0 || entry_va % 256 != 0 {
                let _ = self.free_buffer(code_buf_index);
                return Err(format!(
                    "kernel '{}' alignment invalid: kd_va={kd_va:#x} (need 64B), entry_va={entry_va:#x} (need 256B)",
                    pk.name
                ));
            }
            let new_entry_delta = (entry_va as i64) - (kd_va as i64);
            unsafe {
                let entry_ptr = ptr.add(kd_off + 0x10) as *mut i64;
                ptr::write_volatile(entry_ptr, new_entry_delta);
            }
            let wave = if (pk.descriptor.kernel_code_properties & (1 << 10)) != 0 {
                32
            } else {
                64
            };
            kernels.push(AmdLoadedKernel {
                name: pk.name.clone(),
                descriptor_gpu_va: kd_va,
                code_buf_index,
                group_segment_fixed_size: pk.descriptor.group_segment_fixed_size,
                private_segment_fixed_size: pk.descriptor.private_segment_fixed_size,
                kernarg_size: pk.descriptor.kernarg_size,
                wavefront_size: wave,
            });
        }
        fence(Ordering::Release);

        Ok(AmdCodeObject {
            code_buf_index,
            base_va,
            parsed,
            kernels,
        })
    }

    /// Create a KFD signal event (`AMDKFD_IOC_CREATE_EVENT`) tracked for cleanup on Drop.
    pub fn create_signal_event(&mut self) -> Result<KfdIoctlCreateEventArgs, String> {
        let mut args = KfdIoctlCreateEventArgs {
            event_type: KFD_IOC_EVENT_SIGNAL,
            auto_reset: 1,
            node_id: self.node.node_id,
            ..Default::default()
        };
        unsafe {
            kfd_ioctl_call(
                self.kfd_fd,
                AMDKFD_IOC_CREATE_EVENT,
                &mut args,
                "CREATE_EVENT",
            )?;
        }
        self.events.push(args.event_id);
        Ok(args)
    }

    /// Wait on one or more KFD events via `AMDKFD_IOC_WAIT_EVENTS`.
    pub fn wait_events(&self, events: &mut [KfdEventData], timeout_ms: u32) -> Result<u32, String> {
        let mut args = KfdIoctlWaitEventsArgs {
            events_ptr: events.as_mut_ptr() as u64,
            num_events: events.len() as u32,
            wait_for_all: 1,
            timeout: timeout_ms,
            wait_result: 0,
        };
        unsafe {
            kfd_ioctl_call(
                self.kfd_fd,
                AMDKFD_IOC_WAIT_EVENTS,
                &mut args,
                "WAIT_EVENTS",
            )?;
        }
        Ok(args.wait_result)
    }

    /// Dispatch a loaded kernel synchronously on `queue_idx` and spin-wait on its completion signal.
    pub fn dispatch_sync(
        &mut self,
        queue_idx: usize,
        kernel: &AmdLoadedKernel,
        grid: (u32, u32, u32),
        workgroup: (u16, u16, u16),
        kernargs: &[u8],
        max_spin_iters: u64,
    ) -> Result<(), String> {
        let ka_bytes = kernargs.len().max(64);
        let ka_buf = self.alloc_host_pinned(ka_bytes)?;
        let sig_buf = self.alloc_host_pinned(size_of::<AmdSignal>())?;
        let res = self.dispatch_sync_with_buffers(
            queue_idx,
            kernel,
            grid,
            workgroup,
            kernargs,
            ka_buf,
            sig_buf,
            max_spin_iters,
        );
        let _ = self.free_buffer(sig_buf);
        let _ = self.free_buffer(ka_buf);
        res.map(|_| ())
    }

    /// Dispatch a zero-shader `HSA_PACKET_TYPE_BARRIER_AND` packet on `queue_idx` to validate
    /// the AQL queue, doorbell, and `amd_signal_t` completion path independently of shader code.
    pub fn dispatch_barrier_sync_with_buffers(
        &mut self,
        queue_idx: usize,
        dep_signals: [u64; 5],
        sig_buf: usize,
        max_spin_iters: u64,
    ) -> Result<f64, String> {
        let sig_va = self.buffer(sig_buf)?.gpu_va;
        let sig_ptr = self.buffer(sig_buf)?.cpu_ptr().ok_or("signal missing CPU map")?;
        unsafe {
            ptr::write(sig_ptr as *mut AmdSignal, AmdSignal::new_user(1));
        }

        let bar = AqlBarrierPacket::new(dep_signals, sig_va);
        let hdr = AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);

        let (ring_buf_idx, aq_buf_idx, db_ptr) = {
            let q = self
                .queues
                .get(queue_idx)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| format!("invalid queue index {queue_idx}"))?;
            (
                q.ring_buf_index,
                q.amd_queue_buf_index,
                unsafe { q.doorbell_map.add(q.doorbell_byte_off) },
            )
        };
        let ring_ptr = self
            .buffer(ring_buf_idx)?
            .cpu_ptr()
            .ok_or("ring buffer missing CPU map")?;
        let aq_ptr = self
            .buffer(aq_buf_idx)?
            .cpu_ptr()
            .ok_or("amd_queue_v2_t buffer missing CPU map")?;
        let wp_ptr = unsafe { aq_ptr.add(AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET) as *mut u64 };
        let rp_ptr = unsafe { aq_ptr.add(AMD_QUEUE_READ_DISPATCH_ID_OFFSET) as *const u64 };

        let q = self
            .queues
            .get_mut(queue_idx)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| format!("invalid queue index {queue_idx}"))?;
        let t0 = Instant::now();
        let pkt_idx = unsafe { q.ring.submit_barrier(ring_ptr, wp_ptr, rp_ptr, db_ptr, &bar, hdr)? };

        let sig_ref = unsafe { &*(sig_ptr as *const AmdSignal) };
        sig_ref.spin_wait_le(0, max_spin_iters).map_err(|last| {
            let wp_now = unsafe { ptr::read_volatile(wp_ptr as *const u64) };
            let rp_now = unsafe { ptr::read_volatile(rp_ptr) };
            let kind = unsafe { ptr::read_volatile(&sig_ref.kind) };
            let sts = unsafe { ptr::read_volatile(&sig_ref.start_ts) };
            let ets = unsafe { ptr::read_volatile(&sig_ref.end_ts) };
            let slot_off = ((pkt_idx as usize) % q.ring.num_packets()) * AQL_PACKET_SIZE;
            let slot_w0 = unsafe { ptr::read_volatile(ring_ptr.add(slot_off) as *const u32) };
            let slot_sig = unsafe { ptr::read_volatile(ring_ptr.add(slot_off + 56) as *const u64) };
            format!(
                "AQL BARRIER_AND timed out (signal={last}, kind={kind}, start_ts={sts}, end_ts={ets}, wp={wp_now}, rp={rp_now}, db_pkt_idx={pkt_idx}, sig_va={sig_va:#x}, slot_w0={slot_w0:#010x}, slot_sig={slot_sig:#x})"
            )
        })?;
        Ok(t0.elapsed().as_secs_f64() * 1e6)
    }

    /// Dispatch a loaded kernel reusing pre-allocated `ka_buf` and `sig_buf` buffers,
    /// returning dispatch-to-signal-completion elapsed time in microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_sync_with_buffers(
        &mut self,
        queue_idx: usize,
        kernel: &AmdLoadedKernel,
        grid: (u32, u32, u32),
        workgroup: (u16, u16, u16),
        kernargs: &[u8],
        ka_buf: usize,
        sig_buf: usize,
        max_spin_iters: u64,
    ) -> Result<f64, String> {
        if workgroup.0 == 0 || workgroup.1 == 0 || workgroup.2 == 0 {
            return Err("AQL dispatch workgroup dimensions must be non-zero".to_string());
        }
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Err("AQL dispatch grid dimensions (total work-items) must be non-zero".to_string());
        }
        let ka_len = self.buffer(ka_buf)?.size;
        if kernargs.len() > ka_len {
            return Err(format!(
                "kernarg buffer too small: need {} bytes, have {ka_len}",
                kernargs.len()
            ));
        }
        let ka_va = self.buffer(ka_buf)?.gpu_va;
        let ka_ptr = self.buffer(ka_buf)?.cpu_ptr().ok_or("kernarg missing CPU map")?;
        let sig_va = self.buffer(sig_buf)?.gpu_va;
        let sig_ptr = self.buffer(sig_buf)?.cpu_ptr().ok_or("signal missing CPU map")?;

        unsafe {
            ptr::write_bytes(ka_ptr, 0, ka_len.min(256));
            if !kernargs.is_empty() {
                ptr::copy_nonoverlapping(kernargs.as_ptr(), ka_ptr, kernargs.len());
            }
            let sig = sig_ptr as *mut AmdSignal;
            ptr::write(sig, AmdSignal::new_user(1));
        }

        let dims = if grid.2 > 1 {
            3
        } else if grid.1 > 1 {
            2
        } else {
            1
        };
        let pkt = AqlDispatchPacket::new(
            dims,
            workgroup,
            grid,
            kernel.private_segment_fixed_size,
            kernel.group_segment_fixed_size,
            kernel.descriptor_gpu_va,
            ka_va,
            sig_va,
        );
        let hdr = AqlDispatchPacket::publish_header(
            true,
            AqlFenceScope::System,
            AqlFenceScope::System,
        );

        let (ring_buf_idx, aq_buf_idx, db_ptr) = {
            let q = self
                .queues
                .get(queue_idx)
                .and_then(|s| s.as_ref())
                .ok_or_else(|| format!("invalid queue index {queue_idx}"))?;
            (
                q.ring_buf_index,
                q.amd_queue_buf_index,
                unsafe { q.doorbell_map.add(q.doorbell_byte_off) },
            )
        };
        let ring_ptr = self
            .buffer(ring_buf_idx)?
            .cpu_ptr()
            .ok_or("ring buffer missing CPU map")?;
        let aq_ptr = self
            .buffer(aq_buf_idx)?
            .cpu_ptr()
            .ok_or("amd_queue_v2_t buffer missing CPU map")?;
        let wp_ptr = unsafe { aq_ptr.add(AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET) as *mut u64 };
        let rp_ptr = unsafe { aq_ptr.add(AMD_QUEUE_READ_DISPATCH_ID_OFFSET) as *const u64 };

        let q = self
            .queues
            .get_mut(queue_idx)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| format!("invalid queue index {queue_idx}"))?;
        let t0 = Instant::now();
        let pkt_idx = unsafe {
            q.ring
                .submit_dispatch(ring_ptr, wp_ptr, rp_ptr, db_ptr, &pkt, hdr)?
        };

        let sig_ref = unsafe { &*(sig_ptr as *const AmdSignal) };
        sig_ref.spin_wait_le(0, max_spin_iters).map_err(|last| {
            let wp_now = unsafe { ptr::read_volatile(wp_ptr as *const u64) };
            let rp_now = unsafe { ptr::read_volatile(rp_ptr) };
            let kind = unsafe { ptr::read_volatile(&sig_ref.kind) };
            let sts = unsafe { ptr::read_volatile(&sig_ref.start_ts) };
            let ets = unsafe { ptr::read_volatile(&sig_ref.end_ts) };
            let slot_off = ((pkt_idx as usize) % q.ring.num_packets()) * AQL_PACKET_SIZE;
            let slot_w0 = unsafe { ptr::read_volatile(ring_ptr.add(slot_off) as *const u32) };
            let slot_kd = unsafe { ptr::read_volatile(ring_ptr.add(slot_off + 32) as *const u64) };
            let slot_sig = unsafe { ptr::read_volatile(ring_ptr.add(slot_off + 56) as *const u64) };
            format!(
                "AQL dispatch timed out for '{}' (signal={last}, kind={kind}, start_ts={sts}, end_ts={ets}, wp={wp_now}, rp={rp_now}, db_pkt_idx={pkt_idx}, kd_va={:#x}, ka_va={ka_va:#x}, sig_va={sig_va:#x}, slot_w0={slot_w0:#010x}, slot_kd={slot_kd:#x}, slot_sig={slot_sig:#x})",
                kernel.name, kernel.descriptor_gpu_va
            )
        })?;
        Ok(t0.elapsed().as_secs_f64() * 1e6)
    }
}

impl Drop for AmdKfdDevice {
    fn drop(&mut self) {
        // 1. Destroy queues and unmap doorbells first.
        for q_opt in &mut self.queues {
            if let Some(q) = q_opt.take() {
                if !q.doorbell_map.is_null() && q.doorbell_map_len > 0 {
                    unsafe {
                        let _ = munmap(q.doorbell_map, q.doorbell_map_len);
                    }
                }
                let mut dargs = KfdIoctlDestroyQueueArgs {
                    queue_id: q.queue_id,
                    pad: 0,
                };
                unsafe {
                    let _ = ioctl(self.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dargs);
                }
            }
        }
        // 2. Unmap from GPUs, munmap CPU mappings, and free all GPU memory handles.
        let buffers = std::mem::take(&mut self.buffers);
        for buf in buffers.into_iter().flatten() {
            self.teardown_buffer(buf);
        }
        // 3. Destroy signal events.
        for event_id in self.events.drain(..) {
            let mut eargs = KfdIoctlDestroyEventArgs { event_id, pad: 0 };
            unsafe {
                let _ = ioctl(self.kfd_fd, AMDKFD_IOC_DESTROY_EVENT, &mut eargs);
            }
        }
        // 4. Close render node fd and /dev/kfd fd once.
        if self.render_fd >= 0 {
            unsafe {
                let _ = close(self.render_fd);
            }
            self.render_fd = -1;
        }
        if self.kfd_fd >= 0 {
            unsafe {
                let _ = close(self.kfd_fd);
            }
            self.kfd_fd = -1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_bump_allocator_bounds_and_alignment() {
        assert!(VaBumpAllocator::new(0, 0x1000).is_err());
        assert!(VaBumpAllocator::new(0x2000, 0x1000).is_err());
        let mut va = VaBumpAllocator::new(0x1000_0000, 0x1000_4000).unwrap();
        assert_eq!(va.alloc(0, 4096).is_err(), true);
        assert_eq!(va.alloc(4096, 3).is_err(), true);
        assert_eq!(va.alloc(100, 4096).unwrap(), 0x1000_0000);
        assert_eq!(va.alloc(4096, 8192).unwrap(), 0x1000_2000);
        assert!(va.alloc(16384, 4096).is_err());
        assert_eq!(va.remaining(), 0x1000);
    }

    #[test]
    fn p2p_pool_records_peer_handles() {
        let mut pool = AmdP2pPool::new(vec![40111, 40112]);
        pool.record_mapping(0x99, &[40111, 40112]);
        assert_eq!(pool.peer_gpu_ids, vec![40111, 40112]);
        assert_eq!(pool.pooled_handles.len(), 1);
        assert_eq!(pool.pooled_handles[0].0, 0x99);
    }

    #[test]
    fn aux_p2p_stream_validates_and_enqueues_barrier_handoff() {
        assert_eq!(
            AmdAuxQueueKind::from_is_xgmi(false).kfd_queue_type(),
            KFD_IOC_QUEUE_TYPE_SDMA
        );
        assert_eq!(
            AmdAuxQueueKind::from_is_xgmi(true).kfd_queue_type(),
            KFD_IOC_QUEUE_TYPE_SDMA_XGMI
        );

        // Reject bad configurations
        assert!(AmdAuxP2pStream::new(0, 0, 40112, AmdAuxQueueKind::SdmaPcie, 0, 0x1000, 0x1040).is_err());
        assert!(AmdAuxP2pStream::new(0, 1, 40112, AmdAuxQueueKind::SdmaPcie, 0, 0, 0x1040).is_err());
        assert!(AmdAuxP2pStream::new(0, 1, 40112, AmdAuxQueueKind::SdmaPcie, 0, 0x1004, 0x1040).is_err());
        assert!(AmdAuxP2pStream::new(0, 1, 40112, AmdAuxQueueKind::SdmaPcie, 0, 0x1000, 0x1000).is_err());

        let mut stream = AmdAuxP2pStream::new(
            0,
            1,
            40112,
            AmdAuxQueueKind::SdmaXgmi,
            1,
            0x4000_0000,
            0x4000_0040,
        )
        .unwrap();
        assert!(stream.begin_overlap_stage(0).is_err());
        let h = stream.begin_overlap_stage(64 * 1024).unwrap();
        assert_eq!(h.stage_id, 1);
        assert_eq!(h.link_kind, AmdAuxQueueKind::SdmaXgmi);
        assert_eq!(stream.in_flight_stages(), 1);

        #[repr(C, align(64))]
        struct Ring([u8; 1024]);
        let mut ring_mem = Ring([0u8; 1024]);
        let mut wp: u64 = 0;
        let rp: u64 = 0;
        let mut db: u64 = 0;
        let mut alloc = AqlRingAllocator::new(1024, DoorbellWidth::Bit64).unwrap();

        let idx_wait = unsafe {
            stream
                .enqueue_compute_wait_for_p2p(
                    &mut alloc,
                    ring_mem.0.as_mut_ptr(),
                    &mut wp as *mut u64,
                    &rp as *const u64,
                    &mut db as *mut u64 as *mut u8,
                    &h,
                    0x5000_0000,
                )
                .unwrap()
        };
        let idx_sig = unsafe {
            stream
                .enqueue_compute_signal_p2p_ready(
                    &mut alloc,
                    ring_mem.0.as_mut_ptr(),
                    &mut wp as *mut u64,
                    &rp as *const u64,
                    &mut db as *mut u64 as *mut u8,
                    &h,
                    [0x5000_0000, 0, 0, 0, 0],
                )
                .unwrap()
        };
        assert_eq!((idx_wait, idx_sig, wp, db), (0, 1, 2, 1));
        let b0 = unsafe { &*(ring_mem.0.as_ptr() as *const AqlBarrierPacket) };
        let b1 = unsafe { &*(ring_mem.0.as_ptr().add(64) as *const AqlBarrierPacket) };
        let exp_hdr = AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);
        assert_eq!(b0.header, exp_hdr);
        assert_eq!(b0.dep_signal[0], 0x4000_0000);
        assert_eq!(b0.completion_signal, 0x5000_0000);
        assert_eq!(b1.header, exp_hdr);
        assert_eq!(b1.dep_signal[0], 0x5000_0000);
        assert_eq!(b1.completion_signal, 0x4000_0040);

        let mut wrong = h;
        wrong.peer_gpu_id = 999;
        assert!(stream.complete_stage(&wrong).is_err());
        stream.complete_stage(&h).unwrap();
        assert_eq!(stream.in_flight_stages(), 0);
        assert_eq!(stream.completed_stages(), 1);
        assert!(stream.complete_stage(&h).is_err());
    }

    #[test]
    fn cwsr_and_eop_sizes_scale_with_architecture_and_cu_count() {
        use crate::topology::GfxTargetVersion;
        let mk_node = |raw: u32, simds: u32, simd_per_cu: u32, max_waves: u32| KfdNode {
            node_id: 1,
            gpu_id: 1001,
            name: String::new(),
            gfx_target_version: GfxTargetVersion::from_raw(raw),
            simd_count: simds,
            simd_per_cu,
            array_count: 0,
            simd_arrays_per_engine: 0,
            wave_front_size: if raw >= 100000 { 32 } else { 64 },
            lds_size_in_kb: 64,
            max_waves_per_simd: max_waves,
            drm_render_minor: Some(128),
            capability: 8192,
            vendor_id: 4098,
            device_id: 0,
            location_id: 0,
            domain: 0,
            hive_id: 0,
            cwsr_size: 0,
            ctl_stack_size: 0,
            num_xcc: 1,
            max_engine_clk_fcompute_mhz: 2100,
            mem_banks: Vec::new(),
            io_links: Vec::new(),
        };
        let (ctx_mi300, ctl_mi300, eop_mi300) = compute_cwsr_and_eop_sizes(&mk_node(90402, 1216, 4, 8));
        assert_eq!(eop_mi300, 4096);
        assert!(ctl_mi300 >= 304 * 32 * 8);
        assert!(ctx_mi300 > 150 * 1024 * 1024);

        let (ctx_7900, ctl_7900, eop_7900) = compute_cwsr_and_eop_sizes(&mk_node(110000, 192, 2, 16));
        assert_eq!(eop_7900, 32 * 1024);
        assert!(ctl_7900 >= 96 * 32 * 12);
        assert!(ctx_7900 > 32 * 1024 * 1024);
        assert_eq!(ctx_mi300 % PAGE_SIZE, 0);
        assert_eq!(ctl_7900 % PAGE_SIZE, 0);

        // Exact MI350X (gfx950, num_xcc=8, 256 CUs total / 32 CUs per XCC, 160 KiB LDS/CU):
        // verified both from formula alone and with sysfs cwsr_size/ctl_stack_size populated.
        let mut mi350x = mk_node(90500, 1024, 4, 8);
        mi350x.array_count = 32;
        mi350x.simd_arrays_per_engine = 1;
        mi350x.lds_size_in_kb = 160;
        mi350x.num_xcc = 8;
        let layout_calc = compute_cwsr_eop_layout(&mi350x);
        assert_eq!(layout_calc.ctl_stack_size, 12_288);
        assert_eq!(layout_calc.ctx_save_restore_size, 22_687_744);
        assert_eq!(layout_calc.debug_memory_size, 40_960);
        assert_eq!(layout_calc.total_cwsr_bo_size, 181_829_632);
        assert_eq!(layout_calc.eop_buffer_size, 4096);

        mi350x.ctl_stack_size = 12_288;
        mi350x.cwsr_size = 22_687_744;
        assert_eq!(compute_cwsr_eop_layout(&mi350x), layout_calc);
    }

    #[test]
    fn aperture_selection_and_49bit_va_window_clamp_for_mi350x() {
        let mi350x_ap = KfdProcessDeviceApertures {
            lds_base: 0x1_0000_0000_0000,
            lds_limit: 0x1_0000_ffff_ffff,
            gpuvm_base: 0x2_0000_0000_0000,
            gpuvm_limit: 0x2_0000_ffff_ffff,
            scratch_base: 0x1_0000,
            scratch_limit: 0xffff_ffff,
            gpu_id: 63541,
            pad: 0,
        };
        let other_ap = KfdProcessDeviceApertures {
            gpu_id: 12345,
            ..mi350x_ap
        };

        // Exact match wins over order.
        assert_eq!(
            select_process_aperture(&[other_ap, mi350x_ap], 63541).unwrap().gpu_id,
            63541
        );
        // Multi-node mismatch still fails cleanly.
        assert!(select_process_aperture(&[other_ap, mi350x_ap], 99999).is_err());
        // Single-node u32::MAX sentinel fallback succeeds safely.
        let sentinel = KfdProcessDeviceApertures {
            gpu_id: u32::MAX,
            ..mi350x_ap
        };
        assert_eq!(
            select_process_aperture(&[sentinel], 63541).unwrap().gpuvm_base,
            0x2_0000_0000_0000
        );
        // Empty or multi-node sentinel rejected.
        assert!(select_process_aperture(&[], 63541).is_err());
        assert!(select_process_aperture(&[sentinel, other_ap], 63541).is_err());

        // 49-bit synthetic aperture MUST clamp to canonical 48-bit unified SVM range.
        assert_eq!(
            select_unified_va_window(mi350x_ap.gpuvm_base, mi350x_ap.gpuvm_limit),
            (UNIFIED_VA_MIN_HINT, UNIFIED_VA_MAX_HINT)
        );
        // Standard 48-bit full aperture also selects unified hint window.
        assert_eq!(
            select_unified_va_window(0x1000_0000, 0x0000_7FFF_FFFF_F000),
            (UNIFIED_VA_MIN_HINT, UNIFIED_VA_MAX_HINT)
        );
        // Small canonical aperture stays unchanged.
        assert_eq!(
            select_unified_va_window(0x0000_2000_0000_0000, 0x0000_3000_0000_0000),
            (0x0000_2000_0000_0000, 0x0000_3000_0000_0000)
        );

        // USERPTR accepts normal 48-bit mmap(NULL) addresses on MI350X synthetic >47-bit aperture.
        assert!(is_userptr_va_in_bounds(0x0000_7f12_3456_0000, 4096, &mi350x_ap));
        assert!(!is_userptr_va_in_bounds(0x2_0000_0000_0000, 4096, &mi350x_ap));
        assert!(!is_userptr_va_in_bounds(0x1000, 4096, &mi350x_ap));
        // On canonical 48-bit aperture, strict bounds apply.
        let canon_ap = KfdProcessDeviceApertures {
            gpuvm_base: 0x0000_2000_0000_0000,
            gpuvm_limit: 0x0000_3000_0000_0000,
            ..mi350x_ap
        };
        assert!(is_userptr_va_in_bounds(0x0000_2000_0010_0000, 4096, &canon_ap));
        assert!(!is_userptr_va_in_bounds(0x0000_7f12_3456_0000, 4096, &canon_ap));
    }
}
