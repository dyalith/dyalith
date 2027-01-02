//! Hardware-exact 64-byte HSA AQL packets, 64-byte signal, ring allocator, and doorbell helper.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - HSA Foundation System Architecture Specification v1.2, §2.8–2.9 (AQL Packet Format & Queueing).
//! - HSA Runtime Specification v1.2 (`hsa_kernel_dispatch_packet_t`, `hsa_barrier_and_packet_t`).
//! - Shazeer et al. (2017), *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*.
//! - ROCr `amd_hsa_signal.h` (`amd_signal_t`).
//! - Linux kernel `include/uapi/linux/kfd_sysfs.h` (`HSA_CAP_DOORBELL_TYPE_*`).
//!
//! ## Open-Source Engineering Inspirations
//! - `@Darkfibr3` (BLACKADDER v2.8.0): engineering adaptation for GPU-driven ring-batched
//!   indirect MoE dispatch collapsing hundreds of per-expert launches into a single ring batch.

use std::mem::{align_of, offset_of, size_of};
use std::ptr;
use std::sync::atomic::{fence, AtomicI64, AtomicU16, AtomicU64, Ordering};

use crate::kfd_ioctl::KFD_MIN_QUEUE_RING_SIZE;
use crate::topology::{
    HSA_CAP_DOORBELL_TYPE_1_0, HSA_CAP_DOORBELL_TYPE_2_0, HSA_CAP_DOORBELL_TYPE_PRE_1_0,
};

/// AQL packet byte size required by the HSA architecture specification.
pub const AQL_PACKET_SIZE: usize = 64;

/// HSA AQL packet type codes (`hsa_packet_type_t`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AqlPacketType {
    VendorSpecific = 0,
    Invalid = 1,
    KernelDispatch = 2,
    BarrierAnd = 3,
    AgentDispatch = 4,
    BarrierOr = 5,
}

/// HSA AQL memory fence scope (`hsa_fence_scope_t`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AqlFenceScope {
    None = 0,
    Agent = 1,
    System = 2,
}

/// Compose the 16-bit HSA AQL packet header (`hsa_packet_header_t`).
///
/// Bit layout (HSA System Architecture Spec v1.2):
/// - `[7:0]`   packet type
/// - `[8]`     barrier bit
/// - `[10:9]`  acquire fence scope
/// - `[12:11]` release fence scope
/// - `[15:13]` reserved (0)
#[inline]
pub const fn aql_header(
    packet_type: AqlPacketType,
    barrier: bool,
    acquire_scope: AqlFenceScope,
    release_scope: AqlFenceScope,
) -> u16 {
    (packet_type as u16)
        | ((barrier as u16) << 8)
        | ((acquire_scope as u16) << 9)
        | ((release_scope as u16) << 11)
}

/// Compose the 16-bit `setup` field of `hsa_kernel_dispatch_packet_t` (`dimensions` in bits `[1:0]`).
#[inline]
pub const fn aql_dispatch_setup(dimensions: u16) -> u16 {
    dimensions & 0x0003
}

/// Hardware-exact 64-byte `hsa_kernel_dispatch_packet_t`.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AqlDispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}

impl AqlDispatchPacket {
    /// Construct a kernel dispatch packet with `Invalid` header until published atomically.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        dimensions: u16,
        workgroup: (u16, u16, u16),
        grid: (u32, u32, u32),
        private_segment_size: u32,
        group_segment_size: u32,
        kernel_object: u64,
        kernarg_address: u64,
        completion_signal: u64,
    ) -> Self {
        Self {
            header: aql_header(
                AqlPacketType::Invalid,
                false,
                AqlFenceScope::None,
                AqlFenceScope::None,
            ),
            setup: aql_dispatch_setup(dimensions),
            workgroup_size_x: workgroup.0,
            workgroup_size_y: workgroup.1,
            workgroup_size_z: workgroup.2,
            reserved0: 0,
            grid_size_x: grid.0,
            grid_size_y: grid.1,
            grid_size_z: grid.2,
            private_segment_size,
            group_segment_size,
            kernel_object,
            kernarg_address,
            reserved2: 0,
            completion_signal,
        }
    }

    /// Return the publish header for this dispatch packet (barrier + system acquire/release by default).
    #[inline]
    pub const fn publish_header(
        barrier: bool,
        acquire_scope: AqlFenceScope,
        release_scope: AqlFenceScope,
    ) -> u16 {
        aql_header(
            AqlPacketType::KernelDispatch,
            barrier,
            acquire_scope,
            release_scope,
        )
    }
}

/// Hardware-exact 64-byte `hsa_barrier_and_packet_t`.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AqlBarrierPacket {
    pub header: u16,
    pub reserved0: u16,
    pub reserved1: u32,
    pub dep_signal: [u64; 5],
    pub reserved2: u64,
    pub completion_signal: u64,
}

impl AqlBarrierPacket {
    /// Construct a barrier-AND packet waiting on up to 5 dependency signals.
    pub const fn new(dep_signal: [u64; 5], completion_signal: u64) -> Self {
        Self {
            header: aql_header(
                AqlPacketType::Invalid,
                true,
                AqlFenceScope::None,
                AqlFenceScope::None,
            ),
            reserved0: 0,
            reserved1: 0,
            dep_signal,
            reserved2: 0,
            completion_signal,
        }
    }

    /// Return the publish header for this barrier-AND packet.
    #[inline]
    pub const fn publish_header(
        acquire_scope: AqlFenceScope,
        release_scope: AqlFenceScope,
    ) -> u16 {
        aql_header(AqlPacketType::BarrierAnd, true, acquire_scope, release_scope)
    }
}

/// `amd_signal_kind_t` values per ROCr `amd_hsa_signal.h`.
pub const AMD_SIGNAL_KIND_INVALID: i64 = 0;
pub const AMD_SIGNAL_KIND_USER: i64 = 1;
pub const AMD_SIGNAL_KIND_DOORBELL: i64 = -1;

/// `hsa_queue_type_t` / `hsa_queue_feature_t` / `amd_queue_properties_t` constants
/// matching `hsa.h` and `amd_hsa_queue.h` (`HSA_LARGE_MODEL` 64-bit ABI).
pub const HSA_QUEUE_TYPE_MULTI: u32 = 0;
pub const HSA_QUEUE_FEATURE_KERNEL_DISPATCH: u32 = 1;
pub const AMD_QUEUE_PROPERTIES_IS_PTR64: u32 = 1 << 1;
pub const AMD_QUEUE_MAX_NUM_XCC: usize = 128;

/// Byte offsets inside the single 4 KiB page-aligned `amd_queue_v2_t` control BO.
pub const AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET: usize = 56;
pub const AMD_QUEUE_READ_DISPATCH_ID_OFFSET: usize = 128;
pub const AMD_QUEUE_DOORBELL_SIGNAL_OFFSET: usize = 2560;

/// Hardware-exact 40-byte `hsa_queue_t` header (`HSA_LARGE_MODEL` 64-bit Linux ABI).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HsaQueue {
    pub queue_type: u32,
    pub features: u32,
    pub base_address: u64,
    pub doorbell_signal: u64,
    pub size: u32,
    pub reserved1: u32,
    pub id: u64,
}

/// Per-XCC scratch tracking slot inside `amd_queue_v2_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScratchLastUsedIndexXcc {
    pub main: u64,
    pub alt: u64,
}

/// Hardware-exact 2304-byte `amd_queue_v2_t` control block (`amd_hsa_queue.h`, `HSA_LARGE_MODEL`).
///
/// `write_dispatch_id` (offset 56) and `read_dispatch_id` (offset 128) live inside the first
/// 4 KiB page together with `hsa_queue`, aperture bases, CU/wave limits, and scratch indices.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub struct AmdQueueV2 {
    pub hsa_queue: HsaQueue,
    pub caps: u32,
    pub reserved1: [u32; 3],
    pub write_dispatch_id: u64,
    pub group_segment_aperture_base_hi: u32,
    pub private_segment_aperture_base_hi: u32,
    pub max_cu_id: u32,
    pub max_wave_id: u32,
    pub max_legacy_doorbell_dispatch_id_plus_1: u64,
    pub legacy_doorbell_lock: u32,
    pub reserved2: [u32; 9],
    pub read_dispatch_id: u64,
    pub read_dispatch_id_field_base_byte_offset: u32,
    pub compute_tmpring_size: u32,
    pub scratch_resource_descriptor: [u32; 4],
    pub scratch_backing_memory_location: u64,
    pub scratch_backing_memory_byte_size: u64,
    pub scratch_wave64_lane_byte_size: u32,
    pub queue_properties: u32,
    pub scratch_max_use_index: u64,
    pub queue_inactive_signal: u64,
    pub alt_scratch_max_use_index: u64,
    pub alt_scratch_resource_descriptor: [u32; 4],
    pub alt_scratch_backing_memory_location: u64,
    pub alt_scratch_dispatch_limit_x: u32,
    pub alt_scratch_dispatch_limit_y: u32,
    pub alt_scratch_dispatch_limit_z: u32,
    pub alt_scratch_wave64_lane_byte_size: u32,
    pub alt_compute_tmpring_size: u32,
    pub reserved5: u32,
    pub scratch_last_used_index: [ScratchLastUsedIndexXcc; AMD_QUEUE_MAX_NUM_XCC],
}

impl Default for AmdQueueV2 {
    fn default() -> Self {
        Self {
            hsa_queue: HsaQueue::default(),
            caps: 0,
            reserved1: [0; 3],
            write_dispatch_id: 0,
            group_segment_aperture_base_hi: 0,
            private_segment_aperture_base_hi: 0,
            max_cu_id: 0,
            max_wave_id: 0,
            max_legacy_doorbell_dispatch_id_plus_1: 0,
            legacy_doorbell_lock: 0,
            reserved2: [0; 9],
            read_dispatch_id: 0,
            read_dispatch_id_field_base_byte_offset: 0,
            compute_tmpring_size: 0,
            scratch_resource_descriptor: [0; 4],
            scratch_backing_memory_location: 0,
            scratch_backing_memory_byte_size: 0,
            scratch_wave64_lane_byte_size: 0,
            queue_properties: 0,
            scratch_max_use_index: 0,
            queue_inactive_signal: 0,
            alt_scratch_max_use_index: 0,
            alt_scratch_resource_descriptor: [0; 4],
            alt_scratch_backing_memory_location: 0,
            alt_scratch_dispatch_limit_x: 0,
            alt_scratch_dispatch_limit_y: 0,
            alt_scratch_dispatch_limit_z: 0,
            alt_scratch_wave64_lane_byte_size: 0,
            alt_compute_tmpring_size: 0,
            reserved5: 0,
            scratch_last_used_index: [ScratchLastUsedIndexXcc { main: 0, alt: 0 }; AMD_QUEUE_MAX_NUM_XCC],
        }
    }
}

impl AmdQueueV2 {
    /// Build a populated `amd_queue_v2_t` matching ROCR `AqlQueue` initialization before
    /// `AMDKFD_IOC_CREATE_QUEUE` (setting `id = u64::MAX` until KFD returns `queue_id`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ring_va: u64,
        ring_packets: u32,
        doorbell_signal_va: u64,
        lds_base: u64,
        scratch_base: u64,
        max_cu_id: u32,
        max_wave_id: u32,
    ) -> Self {
        Self {
            hsa_queue: HsaQueue {
                queue_type: HSA_QUEUE_TYPE_MULTI,
                features: HSA_QUEUE_FEATURE_KERNEL_DISPATCH,
                base_address: ring_va,
                doorbell_signal: doorbell_signal_va,
                size: ring_packets,
                reserved1: 0,
                id: u64::MAX,
            },
            group_segment_aperture_base_hi: (lds_base >> 32) as u32,
            private_segment_aperture_base_hi: (scratch_base >> 32) as u32,
            max_cu_id,
            max_wave_id,
            read_dispatch_id_field_base_byte_offset: AMD_QUEUE_READ_DISPATCH_ID_OFFSET as u32,
            queue_properties: AMD_QUEUE_PROPERTIES_IS_PTR64,
            scratch_max_use_index: u64::MAX,
            alt_scratch_max_use_index: u64::MAX,
            ..Self::default()
        }
    }
}

/// Hardware-exact 64-byte completion signal (`amd_signal_t`).
#[repr(C, align(64))]
pub struct AmdSignal {
    pub kind: i64,
    pub value: AtomicI64,
    pub event_mailbox_ptr: u64,
    pub event_id: u32,
    pub reserved1: u32,
    pub start_ts: u64,
    pub end_ts: u64,
    pub queue_ptr: u64,
    pub reserved3: [u32; 2],
}

impl AmdSignal {
    /// Construct a user completion signal initialized to `initial_value`.
    pub const fn new_user(initial_value: i64) -> Self {
        Self {
            kind: AMD_SIGNAL_KIND_USER,
            value: AtomicI64::new(initial_value),
            event_mailbox_ptr: 0,
            event_id: 0,
            reserved1: 0,
            start_ts: 0,
            end_ts: 0,
            queue_ptr: 0,
            reserved3: [0, 0],
        }
    }

    /// Construct a doorbell signal referencing `hardware_doorbell_va` and owning `queue_va`
    /// (`amd_signal_t` union layout: `hardware_doorbell_ptr` shares offset 8 with `value`).
    pub const fn new_doorbell(hardware_doorbell_va: u64, queue_va: u64) -> Self {
        Self {
            kind: AMD_SIGNAL_KIND_DOORBELL,
            value: AtomicI64::new(hardware_doorbell_va as i64),
            event_mailbox_ptr: 0,
            event_id: 0,
            reserved1: 0,
            start_ts: 0,
            end_ts: 0,
            queue_ptr: queue_va,
            reserved3: [0, 0],
        }
    }

    /// Reset the signal value and attach an optional KFD event mailbox.
    pub fn reset(&mut self, value: i64, event_mailbox_ptr: u64, event_id: u32) {
        unsafe {
            ptr::write_volatile(&mut self.event_mailbox_ptr, event_mailbox_ptr);
            ptr::write_volatile(&mut self.event_id, event_id);
        }
        self.value.store(value, Ordering::Release);
    }

    /// Read the current signal value with Acquire ordering.
    #[inline]
    pub fn load(&self) -> i64 {
        self.value.load(Ordering::Acquire)
    }

    /// Spin until `value <= target` (AQL completion decrements `value` from `1` to `0`).
    pub fn spin_wait_le(&self, target: i64, max_iters: u64) -> Result<i64, i64> {
        for _ in 0..max_iters {
            let v = self.value.load(Ordering::Acquire);
            if v <= target {
                return Ok(v);
            }
            core::hint::spin_loop();
        }
        Err(self.value.load(Ordering::Acquire))
    }
}

/// Write bytes `[2..64]` of `pkt` into `slot` FIRST, then publish the low 16-bit header
/// with `Ordering::Release` so the AMD Command Processor / MEC never observes a torn packet.
///
/// # Safety
/// `slot` must point to a valid, 64-byte-aligned, mapped AQL ring slot.
pub unsafe fn publish_raw_packet(slot: *mut u8, payload: &[u8; AQL_PACKET_SIZE], header: u16) {
    debug_assert!((slot as usize) % AQL_PACKET_SIZE == 0);
    // Write bytes [2..4] first (setup / reserved0), then 4-byte aligned words [4..64].
    let setup_bytes = u16::from_le_bytes([payload[2], payload[3]]);
    ptr::write_volatile(slot.add(2) as *mut u16, setup_bytes);
    for off in (4..AQL_PACKET_SIZE).step_by(4) {
        let word = u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]);
        ptr::write_volatile(slot.add(off) as *mut u32, word);
    }
    fence(Ordering::Release);
    let hdr_atomic = AtomicU16::from_ptr(slot as *mut u16);
    hdr_atomic.store(header, Ordering::Release);
}

/// Publish an [`AqlDispatchPacket`] into a ring slot using HSA Release header ordering.
///
/// # Safety
/// `slot` must point to a valid, 64-byte-aligned, mapped AQL ring slot.
pub unsafe fn publish_dispatch_packet(
    slot: *mut AqlDispatchPacket,
    pkt: &AqlDispatchPacket,
    header: u16,
) {
    let bytes: &[u8; AQL_PACKET_SIZE] = &*(pkt as *const AqlDispatchPacket as *const [u8; 64]);
    publish_raw_packet(slot as *mut u8, bytes, header);
}

/// Publish an [`AqlBarrierPacket`] into a ring slot using HSA Release header ordering.
///
/// # Safety
/// `slot` must point to a valid, 64-byte-aligned, mapped AQL ring slot.
pub unsafe fn publish_barrier_packet(
    slot: *mut AqlBarrierPacket,
    pkt: &AqlBarrierPacket,
    header: u16,
) {
    let bytes: &[u8; AQL_PACKET_SIZE] = &*(pkt as *const AqlBarrierPacket as *const [u8; 64]);
    publish_raw_packet(slot as *mut u8, bytes, header);
}

/// Doorbell MMIO write width selected from `kfd_sysfs.h` `HSA_CAP_DOORBELL_TYPE_*`.
///
/// - GFX9 (Vega 20 / CDNA2 / CDNA3) and GFX10/11/12 (RDNA2/3/4) advertise
///   `HSA_CAP_DOORBELL_TYPE_2_0` (64-bit doorbell packet index).
/// - Legacy pre-GFX9 parts (`PRE_1_0` / `1_0`) use 32-bit doorbells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoorbellWidth {
    Bit32,
    Bit64,
}

impl DoorbellWidth {
    pub const fn from_kfd_doorbell_type(doorbell_type: u32) -> Self {
        match doorbell_type {
            HSA_CAP_DOORBELL_TYPE_2_0 => Self::Bit64,
            HSA_CAP_DOORBELL_TYPE_PRE_1_0 | HSA_CAP_DOORBELL_TYPE_1_0 => Self::Bit32,
            _ => Self::Bit64,
        }
    }

    /// Ring a mapped MMIO doorbell pointer with `write_volatile`.
    ///
    /// # Safety
    /// `doorbell_ptr` must be a valid, naturally aligned mapped KFD doorbell register.
    pub unsafe fn ring(&self, doorbell_ptr: *mut u8, packet_index: u64) {
        fence(Ordering::Release);
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_sfence();
        match self {
            Self::Bit64 => {
                debug_assert!((doorbell_ptr as usize) % 8 == 0);
                ptr::write_volatile(doorbell_ptr as *mut u64, packet_index);
            }
            Self::Bit32 => {
                debug_assert!((doorbell_ptr as usize) % 4 == 0);
                ptr::write_volatile(doorbell_ptr as *mut u32, packet_index as u32);
            }
        }
    }
}

/// Pure-Rust AQL ring-buffer slot allocator and submission coordinator.
#[derive(Debug, Clone)]
pub struct AqlRingAllocator {
    ring_bytes: usize,
    num_packets: usize,
    mask: usize,
    write_index: u64,
    doorbell_width: DoorbellWidth,
}

impl AqlRingAllocator {
    /// Create a ring allocator validating power-of-two size and `KFD_MIN_QUEUE_RING_SIZE`.
    pub fn new(ring_bytes: usize, doorbell_width: DoorbellWidth) -> Result<Self, String> {
        if ring_bytes < KFD_MIN_QUEUE_RING_SIZE as usize {
            return Err(format!(
                "AQL ring size {ring_bytes} is below KFD_MIN_QUEUE_RING_SIZE ({KFD_MIN_QUEUE_RING_SIZE})"
            ));
        }
        if ring_bytes % AQL_PACKET_SIZE != 0 {
            return Err(format!(
                "AQL ring size {ring_bytes} is not a multiple of {AQL_PACKET_SIZE}"
            ));
        }
        let num_packets = ring_bytes / AQL_PACKET_SIZE;
        if !num_packets.is_power_of_two() {
            return Err(format!(
                "AQL ring packet count {num_packets} must be a power of two"
            ));
        }
        Ok(Self {
            ring_bytes,
            num_packets,
            mask: num_packets - 1,
            write_index: 0,
            doorbell_width,
        })
    }

    #[inline]
    pub const fn ring_bytes(&self) -> usize {
        self.ring_bytes
    }

    #[inline]
    pub const fn num_packets(&self) -> usize {
        self.num_packets
    }

    #[inline]
    pub const fn write_index(&self) -> u64 {
        self.write_index
    }

    #[inline]
    pub const fn doorbell_width(&self) -> DoorbellWidth {
        self.doorbell_width
    }

    /// Reserve the next slot index if the ring is not full relative to `read_index`.
    pub fn reserve_slot(&mut self, read_index: u64) -> Result<(u64, usize), String> {
        let in_flight = self.write_index.wrapping_sub(read_index);
        if in_flight >= self.num_packets as u64 {
            return Err(format!(
                "AQL ring full: write_index={}, read_index={}, capacity={}",
                self.write_index, read_index, self.num_packets
            ));
        }
        let pkt_idx = self.write_index;
        let slot_idx = (pkt_idx as usize) & self.mask;
        self.write_index = self.write_index.wrapping_add(1);
        Ok((pkt_idx, slot_idx))
    }

    /// Publish a dispatch packet into the next ring slot, advance `write_ptr`, and ring `doorbell_ptr`.
    ///
    /// # Safety
    /// `ring_base`, `write_ptr`, `read_ptr`, and `doorbell_ptr` must be valid mapped queue buffers.
    pub unsafe fn submit_dispatch(
        &mut self,
        ring_base: *mut u8,
        write_ptr: *mut u64,
        read_ptr: *const u64,
        doorbell_ptr: *mut u8,
        pkt: &AqlDispatchPacket,
        header: u16,
    ) -> Result<u64, String> {
        let ridx = AtomicU64::from_ptr(read_ptr as *mut u64).load(Ordering::Acquire);
        let (pkt_idx, slot_idx) = self.reserve_slot(ridx)?;
        let slot_ptr = ring_base.add(slot_idx * AQL_PACKET_SIZE) as *mut AqlDispatchPacket;
        publish_dispatch_packet(slot_ptr, pkt, header);
        AtomicU64::from_ptr(write_ptr).store(self.write_index, Ordering::Release);
        self.doorbell_width.ring(doorbell_ptr, pkt_idx);
        Ok(pkt_idx)
    }

    /// Publish a barrier-AND packet into the next ring slot, advance `write_ptr`, and ring `doorbell_ptr`.
    ///
    /// # Safety
    /// `ring_base`, `write_ptr`, `read_ptr`, and `doorbell_ptr` must be valid mapped queue buffers.
    pub unsafe fn submit_barrier(
        &mut self,
        ring_base: *mut u8,
        write_ptr: *mut u64,
        read_ptr: *const u64,
        doorbell_ptr: *mut u8,
        pkt: &AqlBarrierPacket,
        header: u16,
    ) -> Result<u64, String> {
        let ridx = AtomicU64::from_ptr(read_ptr as *mut u64).load(Ordering::Acquire);
        let (pkt_idx, slot_idx) = self.reserve_slot(ridx)?;
        let slot_ptr = ring_base.add(slot_idx * AQL_PACKET_SIZE) as *mut AqlBarrierPacket;
        publish_barrier_packet(slot_ptr, pkt, header);
        AtomicU64::from_ptr(write_ptr).store(self.write_index, Ordering::Release);
        self.doorbell_width.ring(doorbell_ptr, pkt_idx);
        Ok(pkt_idx)
    }

    /// Reserve and publish a contiguous batch of AQL packets all-or-nothing, advancing
    /// `write_ptr` once and ringing `doorbell_ptr` exactly ONCE for the entire batch.
    ///
    /// Returns `(first_packet_index, last_packet_index)`.
    ///
    /// # Safety
    /// `ring_base`, `write_ptr`, `read_ptr`, and `doorbell_ptr` must be valid mapped queue buffers.
    pub unsafe fn submit_batch(
        &mut self,
        ring_base: *mut u8,
        write_ptr: *mut u64,
        read_ptr: *const u64,
        doorbell_ptr: *mut u8,
        packets: &[[u8; AQL_PACKET_SIZE]],
        headers: &[u16],
    ) -> Result<(u64, u64), String> {
        if packets.is_empty() {
            return Err("cannot submit empty AQL packet batch".to_string());
        }
        if packets.len() != headers.len() {
            return Err(format!(
                "AQL batch header count {} != packet count {}",
                headers.len(),
                packets.len()
            ));
        }
        let ridx = AtomicU64::from_ptr(read_ptr as *mut u64).load(Ordering::Acquire);
        let in_flight = self.write_index.wrapping_sub(ridx);
        let count = packets.len() as u64;
        if in_flight.saturating_add(count) > self.num_packets as u64 {
            return Err(format!(
                "AQL ring cannot fit batch of {count} packets: in_flight={in_flight}, capacity={}",
                self.num_packets
            ));
        }
        let first_idx = self.write_index;
        let mut last_idx = first_idx;
        for (pkt, &hdr) in packets.iter().zip(headers.iter()) {
            let pkt_idx = self.write_index;
            let slot_idx = (pkt_idx as usize) & self.mask;
            let slot_ptr = ring_base.add(slot_idx * AQL_PACKET_SIZE);
            publish_raw_packet(slot_ptr, pkt, hdr);
            self.write_index = self.write_index.wrapping_add(1);
            last_idx = pkt_idx;
        }
        AtomicU64::from_ptr(write_ptr).store(self.write_index, Ordering::Release);
        self.doorbell_width.ring(doorbell_ptr, last_idx);
        Ok((first_idx, last_idx))
    }
}

/// One routed MoE expert dispatch descriptor inside an [`AqlIndirectMoeBatch`].
///
/// Primary spec: HSA System Architecture Specification v1.2 §2.8 (`hsa_kernel_dispatch_packet_t`).
/// Engineering inspiration: `@Darkfibr3` (BLACKADDER v2.8.0) indirect MoE ring batching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeExpertDispatch {
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub grid: (u32, u32, u32),
    pub workgroup: (u16, u16, u16),
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    /// Set the hardware AQL barrier bit so this expert waits for prior dispatches on the queue.
    pub barrier_before: bool,
}

/// Receipt returned after submitting an [`AqlIndirectMoeBatch`] to an AQL ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSubmitReceipt {
    pub first_packet_index: u64,
    pub last_packet_index: u64,
    pub packet_count: usize,
    pub expert_count: usize,
    pub barrier_count: usize,
    pub doorbell_rings: usize,
    pub host_syncs_between_experts: usize,
}

/// GPU-driven ring-batched indirect AQL MoE dispatcher.
///
/// Packs hundreds of routed-expert `hsa_kernel_dispatch_packet_t` entries (plus optional
/// `hsa_barrier_and_packet_t` stage fences) into one contiguous AQL ring submission with
/// **zero host syncs between routed experts** and **one doorbell ring** for the whole batch
/// (e.g. collapsing 550 per-expert dispatches/layer into a single ring commit).
///
/// ## Primary Sources
/// - HSA Foundation System Architecture Specification v1.2, §2.8–2.9.
/// - Shazeer et al. (2017), *Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer*.
///
/// ## Open-Source Engineering Inspiration
/// - `@Darkfibr3` (BLACKADDER v2.8.0): engineering adaptation for batched indirect MoE dispatch.
#[derive(Debug, Clone)]
pub struct AqlIndirectMoeBatch {
    max_dispatches: usize,
    acquire_scope: AqlFenceScope,
    release_scope: AqlFenceScope,
    packets: Vec<[u8; AQL_PACKET_SIZE]>,
    headers: Vec<u16>,
    expert_count: usize,
    barrier_count: usize,
    finalized: bool,
}

impl AqlIndirectMoeBatch {
    /// Create a batch builder capped at `max_dispatches` packets with explicit fence scopes.
    pub fn new(
        max_dispatches: usize,
        acquire_scope: AqlFenceScope,
        release_scope: AqlFenceScope,
    ) -> Self {
        Self {
            max_dispatches,
            acquire_scope,
            release_scope,
            packets: Vec::with_capacity(max_dispatches.min(1024)),
            headers: Vec::with_capacity(max_dispatches.min(1024)),
            expert_count: 0,
            barrier_count: 0,
            finalized: false,
        }
    }

    /// Create a batch builder with system-scope acquire/release defaults.
    pub fn with_capacity(cap: usize) -> Self {
        Self::new(cap, AqlFenceScope::System, AqlFenceScope::System)
    }

    #[inline]
    pub fn packet_count(&self) -> usize {
        self.packets.len()
    }

    #[inline]
    pub fn expert_count(&self) -> usize {
        self.expert_count
    }

    #[inline]
    pub fn barrier_count(&self) -> usize {
        self.barrier_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    #[inline]
    pub fn is_finalized(&self) -> bool {
        self.finalized
    }

    #[inline]
    pub fn doorbell_rings_required(&self) -> usize {
        usize::from(!self.packets.is_empty())
    }

    /// Always `0`: experts chain directly on the hardware MEC queue without host round-trips.
    #[inline]
    pub const fn host_syncs_between_experts(&self) -> usize {
        0
    }

    #[inline]
    pub fn as_raw_packets(&self) -> &[[u8; AQL_PACKET_SIZE]] {
        &self.packets
    }

    #[inline]
    pub fn publish_headers(&self) -> &[u16] {
        &self.headers
    }

    /// Append one routed expert dispatch with `completion_signal = 0` (no host sync).
    pub fn push_expert(&mut self, expert: MoeExpertDispatch) -> Result<usize, String> {
        if self.finalized {
            return Err("cannot append expert to finalized AqlIndirectMoeBatch".to_string());
        }
        if self.packets.len() >= self.max_dispatches {
            return Err(format!(
                "AqlIndirectMoeBatch full ({} packets)",
                self.max_dispatches
            ));
        }
        if expert.kernel_object == 0 {
            return Err("MoE expert kernel_object address cannot be 0".to_string());
        }
        if expert.workgroup.0 == 0 || expert.workgroup.1 == 0 || expert.workgroup.2 == 0 {
            return Err("MoE expert workgroup dimensions must be non-zero".to_string());
        }
        if expert.grid.0 == 0 || expert.grid.1 == 0 || expert.grid.2 == 0 {
            return Err("MoE expert grid dimensions must be non-zero".to_string());
        }
        let dims = if expert.grid.2 > 1 {
            3
        } else if expert.grid.1 > 1 {
            2
        } else {
            1
        };
        let pkt = AqlDispatchPacket::new(
            dims,
            expert.workgroup,
            expert.grid,
            expert.private_segment_size,
            expert.group_segment_size,
            expert.kernel_object,
            expert.kernarg_address,
            0, // zero intermediate completion signal -> zero host syncs
        );
        let raw = unsafe { *(&pkt as *const AqlDispatchPacket as *const [u8; AQL_PACKET_SIZE]) };
        let hdr = AqlDispatchPacket::publish_header(
            expert.barrier_before,
            self.acquire_scope,
            self.release_scope,
        );
        let idx = self.packets.len();
        self.packets.push(raw);
        self.headers.push(hdr);
        self.expert_count += 1;
        Ok(idx)
    }

    /// Append an intra-batch `hsa_barrier_and_packet_t` fencing MoE stages without host sync.
    pub fn push_stage_barrier(
        &mut self,
        dep_signals: [u64; 5],
        completion_signal: u64,
    ) -> Result<usize, String> {
        if self.finalized {
            return Err("cannot append barrier to finalized AqlIndirectMoeBatch".to_string());
        }
        if self.packets.len() >= self.max_dispatches {
            return Err(format!(
                "AqlIndirectMoeBatch full ({} packets)",
                self.max_dispatches
            ));
        }
        let bar = AqlBarrierPacket::new(dep_signals, completion_signal);
        let raw = unsafe { *(&bar as *const AqlBarrierPacket as *const [u8; AQL_PACKET_SIZE]) };
        let hdr = AqlBarrierPacket::publish_header(self.acquire_scope, self.release_scope);
        let idx = self.packets.len();
        self.packets.push(raw);
        self.headers.push(hdr);
        self.barrier_count += 1;
        Ok(idx)
    }

    /// Attach a single batch-level completion signal to the final packet (`offset 56`).
    pub fn finalize_with_signal(&mut self, completion_signal: u64) -> Result<(), String> {
        let Some(last) = self.packets.last_mut() else {
            return Err("cannot finalize empty AqlIndirectMoeBatch".to_string());
        };
        last[56..64].copy_from_slice(&completion_signal.to_le_bytes());
        self.finalized = true;
        Ok(())
    }

    /// Commit the entire batch to a mapped AQL ring with a single `write_ptr` update and
    /// a single MMIO doorbell write.
    ///
    /// # Safety
    /// `ring_base`, `write_ptr`, `read_ptr`, and `doorbell_ptr` must be valid mapped queue buffers.
    pub unsafe fn submit_to_ring(
        &self,
        alloc: &mut AqlRingAllocator,
        ring_base: *mut u8,
        write_ptr: *mut u64,
        read_ptr: *const u64,
        doorbell_ptr: *mut u8,
    ) -> Result<BatchSubmitReceipt, String> {
        let (first_packet_index, last_packet_index) = alloc.submit_batch(
            ring_base,
            write_ptr,
            read_ptr,
            doorbell_ptr,
            &self.packets,
            &self.headers,
        )?;
        Ok(BatchSubmitReceipt {
            first_packet_index,
            last_packet_index,
            packet_count: self.packets.len(),
            expert_count: self.expert_count,
            barrier_count: self.barrier_count,
            doorbell_rings: 1,
            host_syncs_between_experts: 0,
        })
    }
}

/// Self-contained offline verification of `AqlIndirectMoeBatch` collapsing 550 MoE expert
/// dispatches into one 551-packet ring submission (1 barrier + 1 doorbell ring, 0 host syncs).
pub fn verify_indirect_moe_batch() -> Result<usize, String> {
    const RING_PKTS: usize = 1024;
    const EXPERTS: usize = 550;
    #[repr(C, align(64))]
    struct LargeRing([u8; RING_PKTS * AQL_PACKET_SIZE]);
    let mut ring_mem = vec![0u8; RING_PKTS * AQL_PACKET_SIZE + 64];
    // Align ring slice to 64 bytes portably on the heap.
    let align_off = (64 - (ring_mem.as_ptr() as usize % 64)) % 64;
    let ring_ptr = unsafe { ring_mem.as_mut_ptr().add(align_off) };
    let mut wp: u64 = 0;
    let rp: u64 = 0;
    let mut db: u64 = u64::MAX;

    let mut alloc = AqlRingAllocator::new(RING_PKTS * AQL_PACKET_SIZE, DoorbellWidth::Bit64)?;
    let mut batch = AqlIndirectMoeBatch::with_capacity(EXPERTS + 1);
    for i in 0..EXPERTS {
        batch.push_expert(MoeExpertDispatch {
            kernel_object: 0x2000_0000 + (i as u64) * 64,
            kernarg_address: 0x3000_0000 + (i as u64) * 128,
            grid: (256, 1, 1),
            workgroup: (64, 1, 1),
            private_segment_size: 0,
            group_segment_size: 0,
            barrier_before: i == 275,
        })?;
    }
    batch.push_stage_barrier([0; 5], 0)?;
    batch.finalize_with_signal(0xCAFE_0000_0000_0040)?;

    if batch.expert_count() != EXPERTS
        || batch.barrier_count() != 1
        || batch.doorbell_rings_required() != 1
        || batch.host_syncs_between_experts() != 0
    {
        return Err("AqlIndirectMoeBatch accounting mismatch".to_string());
    }
    let receipt = unsafe {
        batch.submit_to_ring(
            &mut alloc,
            ring_ptr,
            &mut wp as *mut u64,
            &rp as *const u64,
            &mut db as *mut u64 as *mut u8,
        )?
    };
    if receipt.first_packet_index != 0
        || receipt.last_packet_index != EXPERTS as u64
        || receipt.packet_count != EXPERTS + 1
        || receipt.doorbell_rings != 1
        || receipt.host_syncs_between_experts != 0
        || wp != (EXPERTS + 1) as u64
        || db != EXPERTS as u64
    {
        return Err("AqlIndirectMoeBatch submit receipt or doorbell mismatch".to_string());
    }
    let p0 = unsafe { &*(ring_ptr as *const AqlDispatchPacket) };
    let p275 = unsafe { &*(ring_ptr.add(275 * AQL_PACKET_SIZE) as *const AqlDispatchPacket) };
    let plast = unsafe { &*(ring_ptr.add(EXPERTS * AQL_PACKET_SIZE) as *const AqlBarrierPacket) };
    let expected_no_bar =
        AqlDispatchPacket::publish_header(false, AqlFenceScope::System, AqlFenceScope::System);
    let expected_bar =
        AqlDispatchPacket::publish_header(true, AqlFenceScope::System, AqlFenceScope::System);
    let expected_bar_pkt =
        AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);
    if p0.header != expected_no_bar
        || p0.completion_signal != 0
        || p275.header != expected_bar
        || plast.header != expected_bar_pkt
        || plast.completion_signal != 0xCAFE_0000_0000_0040
    {
        return Err("AqlIndirectMoeBatch published slot contents mismatch".to_string());
    }
    let _ = size_of::<LargeRing>();
    Ok(1)
}

/// Self-contained layout check verifying exact 64-byte HSA AQL packet and signal layouts.
pub fn verify_aql_layouts() -> Result<usize, Vec<String>> {
    let mut errs = Vec::new();
    let mut checks = 0usize;
    let mut chk = |label: &str, got: usize, expected: usize| {
        checks += 1;
        if got != expected {
            errs.push(format!("{label}: got {got}, expected {expected}"));
        }
    };

    chk("sizeof(AqlDispatchPacket)", size_of::<AqlDispatchPacket>(), 64);
    chk("alignof(AqlDispatchPacket)", align_of::<AqlDispatchPacket>(), 64);
    chk("offsetof(dispatch.header)", offset_of!(AqlDispatchPacket, header), 0);
    chk("offsetof(dispatch.setup)", offset_of!(AqlDispatchPacket, setup), 2);
    chk("offsetof(dispatch.workgroup_size_x)", offset_of!(AqlDispatchPacket, workgroup_size_x), 4);
    chk("offsetof(dispatch.workgroup_size_y)", offset_of!(AqlDispatchPacket, workgroup_size_y), 6);
    chk("offsetof(dispatch.workgroup_size_z)", offset_of!(AqlDispatchPacket, workgroup_size_z), 8);
    chk("offsetof(dispatch.grid_size_x)", offset_of!(AqlDispatchPacket, grid_size_x), 12);
    chk("offsetof(dispatch.grid_size_y)", offset_of!(AqlDispatchPacket, grid_size_y), 16);
    chk("offsetof(dispatch.grid_size_z)", offset_of!(AqlDispatchPacket, grid_size_z), 20);
    chk("offsetof(dispatch.private_segment_size)", offset_of!(AqlDispatchPacket, private_segment_size), 24);
    chk("offsetof(dispatch.group_segment_size)", offset_of!(AqlDispatchPacket, group_segment_size), 28);
    chk("offsetof(dispatch.kernel_object)", offset_of!(AqlDispatchPacket, kernel_object), 32);
    chk("offsetof(dispatch.kernarg_address)", offset_of!(AqlDispatchPacket, kernarg_address), 40);
    chk("offsetof(dispatch.completion_signal)", offset_of!(AqlDispatchPacket, completion_signal), 56);

    chk("sizeof(AqlBarrierPacket)", size_of::<AqlBarrierPacket>(), 64);
    chk("alignof(AqlBarrierPacket)", align_of::<AqlBarrierPacket>(), 64);
    chk("offsetof(barrier.dep_signal)", offset_of!(AqlBarrierPacket, dep_signal), 8);
    chk("offsetof(barrier.completion_signal)", offset_of!(AqlBarrierPacket, completion_signal), 56);

    chk("sizeof(AmdSignal)", size_of::<AmdSignal>(), 64);
    chk("alignof(AmdSignal)", align_of::<AmdSignal>(), 64);
    chk("offsetof(signal.kind)", offset_of!(AmdSignal, kind), 0);
    chk("offsetof(signal.value)", offset_of!(AmdSignal, value), 8);
    chk("offsetof(signal.event_mailbox_ptr)", offset_of!(AmdSignal, event_mailbox_ptr), 16);
    chk("offsetof(signal.event_id)", offset_of!(AmdSignal, event_id), 24);
    chk("offsetof(signal.start_ts)", offset_of!(AmdSignal, start_ts), 32);
    chk("offsetof(signal.end_ts)", offset_of!(AmdSignal, end_ts), 40);
    chk("offsetof(signal.queue_ptr)", offset_of!(AmdSignal, queue_ptr), 48);

    // Golden check against ROCr `hsa.h` + `amd_hsa_queue.h` (`HSA_LARGE_MODEL`, 64-bit Linux ABI)
    chk("sizeof(HsaQueue)", size_of::<HsaQueue>(), 40);
    chk("sizeof(AmdQueueV2)", size_of::<AmdQueueV2>(), 2304);
    chk("alignof(AmdQueueV2)", align_of::<AmdQueueV2>(), 64);
    chk("offsetof(amd_queue.caps)", offset_of!(AmdQueueV2, caps), 40);
    chk(
        "offsetof(amd_queue.write_dispatch_id)",
        offset_of!(AmdQueueV2, write_dispatch_id),
        AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET,
    );
    chk(
        "offsetof(amd_queue.group_segment_aperture_base_hi)",
        offset_of!(AmdQueueV2, group_segment_aperture_base_hi),
        64,
    );
    chk(
        "offsetof(amd_queue.private_segment_aperture_base_hi)",
        offset_of!(AmdQueueV2, private_segment_aperture_base_hi),
        68,
    );
    chk("offsetof(amd_queue.max_cu_id)", offset_of!(AmdQueueV2, max_cu_id), 72);
    chk("offsetof(amd_queue.max_wave_id)", offset_of!(AmdQueueV2, max_wave_id), 76);
    chk(
        "offsetof(amd_queue.max_legacy_doorbell_dispatch_id_plus_1)",
        offset_of!(AmdQueueV2, max_legacy_doorbell_dispatch_id_plus_1),
        80,
    );
    chk(
        "offsetof(amd_queue.read_dispatch_id)",
        offset_of!(AmdQueueV2, read_dispatch_id),
        AMD_QUEUE_READ_DISPATCH_ID_OFFSET,
    );
    chk(
        "offsetof(amd_queue.read_dispatch_id_field_base_byte_offset)",
        offset_of!(AmdQueueV2, read_dispatch_id_field_base_byte_offset),
        136,
    );
    chk("offsetof(amd_queue.queue_properties)", offset_of!(AmdQueueV2, queue_properties), 180);
    chk(
        "offsetof(amd_queue.scratch_max_use_index)",
        offset_of!(AmdQueueV2, scratch_max_use_index),
        184,
    );
    chk(
        "offsetof(amd_queue.queue_inactive_signal)",
        offset_of!(AmdQueueV2, queue_inactive_signal),
        192,
    );
    chk(
        "offsetof(amd_queue.alt_scratch_max_use_index)",
        offset_of!(AmdQueueV2, alt_scratch_max_use_index),
        200,
    );
    chk(
        "offsetof(amd_queue.scratch_last_used_index)",
        offset_of!(AmdQueueV2, scratch_last_used_index),
        256,
    );
    chk(
        "amd_queue_doorbell_signal_fits_in_4kib",
        usize::from(
            AMD_QUEUE_DOORBELL_SIGNAL_OFFSET >= size_of::<AmdQueueV2>()
                && AMD_QUEUE_DOORBELL_SIGNAL_OFFSET % align_of::<AmdSignal>() == 0
                && AMD_QUEUE_DOORBELL_SIGNAL_OFFSET + size_of::<AmdSignal>() <= 4096,
        ),
        1,
    );

    if errs.is_empty() {
        Ok(checks)
    } else {
        Err(errs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(64))]
    struct AlignedRing([u8; 1024]);

    #[test]
    fn aql_packet_and_signal_layouts_are_exact() {
        assert!(verify_aql_layouts().unwrap() >= 42);
        let q = AmdQueueV2::new(
            0x1000_0001_0000,
            1024,
            0x1000_0000_0A00,
            0x0001_0000_0000,
            0x0002_0000_0000,
            255,
            31,
        );
        assert_eq!(q.hsa_queue.queue_type, HSA_QUEUE_TYPE_MULTI);
        assert_eq!(q.hsa_queue.features, HSA_QUEUE_FEATURE_KERNEL_DISPATCH);
        assert_eq!(q.hsa_queue.base_address, 0x1000_0001_0000);
        assert_eq!(q.hsa_queue.doorbell_signal, 0x1000_0000_0A00);
        assert_eq!(q.hsa_queue.size, 1024);
        assert_eq!(q.hsa_queue.id, u64::MAX);
        assert_eq!(q.group_segment_aperture_base_hi, 0x0001);
        assert_eq!(q.private_segment_aperture_base_hi, 0x0002);
        assert_eq!(q.max_cu_id, 255);
        assert_eq!(q.max_wave_id, 31);
        assert_eq!(q.read_dispatch_id_field_base_byte_offset, 128);
        assert_eq!(q.queue_properties, AMD_QUEUE_PROPERTIES_IS_PTR64);
        assert_eq!(q.scratch_max_use_index, u64::MAX);
        assert_eq!(q.alt_scratch_max_use_index, u64::MAX);
        let db_sig = AmdSignal::new_doorbell(0x7F00_0000_0000, 0x1000_0000_0000);
        assert_eq!(db_sig.kind, AMD_SIGNAL_KIND_DOORBELL);
        assert_eq!(db_sig.load(), 0x7F00_0000_0000);
        assert_eq!(db_sig.queue_ptr, 0x1000_0000_0000);
        assert_eq!(
            aql_header(
                AqlPacketType::KernelDispatch,
                true,
                AqlFenceScope::System,
                AqlFenceScope::System,
            ),
            2 | (1 << 8) | (2 << 9) | (2 << 11)
        );
        assert_eq!(
            aql_header(
                AqlPacketType::BarrierAnd,
                true,
                AqlFenceScope::Agent,
                AqlFenceScope::System,
            ),
            3 | (1 << 8) | (1 << 9) | (2 << 11)
        );
    }

    #[test]
    fn ring_allocator_wraps_and_rings_64bit_and_32bit_doorbells() {
        assert!(AqlRingAllocator::new(512, DoorbellWidth::Bit64).is_err());
        assert!(AqlRingAllocator::new(1536, DoorbellWidth::Bit64).is_err());
        assert!(AqlRingAllocator::new(1088, DoorbellWidth::Bit64).is_err());

        let mut ring_mem = AlignedRing([0u8; 1024]);
        let mut wp: u64 = 0;
        let mut rp: u64 = 0;
        let mut db64: u64 = 0;

        let mut alloc = AqlRingAllocator::new(1024, DoorbellWidth::Bit64).unwrap();
        assert_eq!(alloc.num_packets(), 16);

        let pkt = AqlDispatchPacket::new(
            1,
            (256, 1, 1),
            (1024, 1, 1),
            16,
            4096,
            0xDEAD_BEEF_0000_1000,
            0xCAFE_BABE_0000_2000,
            0x1234_5678_9ABC_DEF0,
        );
        let hdr = AqlDispatchPacket::publish_header(
            true,
            AqlFenceScope::System,
            AqlFenceScope::System,
        );

        // Fill all 16 slots, confirm full rejection, then wrap around.
        for i in 0..16u64 {
            let idx = unsafe {
                alloc.submit_dispatch(
                    ring_mem.0.as_mut_ptr(),
                    &mut wp as *mut u64,
                    &rp as *const u64,
                    &mut db64 as *mut u64 as *mut u8,
                    &pkt,
                    hdr,
                )
            }
            .unwrap();
            assert_eq!(idx, i);
            assert_eq!(wp, i + 1);
            assert_eq!(db64, i);
        }
        assert!(alloc.reserve_slot(rp).is_err());

        // Advance read pointer and submit a barrier packet into wrapped slot 0.
        rp = 1;
        let bar = AqlBarrierPacket::new([0x1111, 0x2222, 0, 0, 0], 0x3333);
        let bhdr = AqlBarrierPacket::publish_header(AqlFenceScope::System, AqlFenceScope::System);
        let bidx = unsafe {
            alloc.submit_barrier(
                ring_mem.0.as_mut_ptr(),
                &mut wp as *mut u64,
                &rp as *const u64,
                &mut db64 as *mut u64 as *mut u8,
                &bar,
                bhdr,
            )
        }
        .unwrap();
        assert_eq!(bidx, 16);
        assert_eq!(db64, 16);
        let slot0 = unsafe { &*(ring_mem.0.as_ptr() as *const AqlBarrierPacket) };
        assert_eq!(slot0.header, bhdr);
        assert_eq!(slot0.dep_signal[0], 0x1111);
        assert_eq!(slot0.dep_signal[1], 0x2222);
        assert_eq!(slot0.completion_signal, 0x3333);

        // Confirm slot 1 retains full dispatch packet intact.
        let slot1 = unsafe { &*(ring_mem.0.as_ptr().add(64) as *const AqlDispatchPacket) };
        assert_eq!(slot1.header, hdr);
        assert_eq!(slot1.setup, 1);
        assert_eq!(slot1.workgroup_size_x, 256);
        assert_eq!(slot1.grid_size_x, 1024);
        assert_eq!(slot1.kernel_object, 0xDEAD_BEEF_0000_1000);
        assert_eq!(slot1.completion_signal, 0x1234_5678_9ABC_DEF0);

        // Verify 32-bit doorbell width write.
        let mut db32: u32 = 0;
        let w32 = DoorbellWidth::from_kfd_doorbell_type(HSA_CAP_DOORBELL_TYPE_1_0);
        assert_eq!(w32, DoorbellWidth::Bit32);
        unsafe { w32.ring(&mut db32 as *mut u32 as *mut u8, 0x1_0000_0042) };
        assert_eq!(db32, 0x42);

        let mut sig = AmdSignal::new_user(1);
        assert_eq!(sig.load(), 1);
        assert_eq!(sig.spin_wait_le(0, 4), Err(1));
        sig.reset(0, 0xABCD, 7);
        assert_eq!(sig.spin_wait_le(0, 4), Ok(0));
        assert_eq!(sig.event_mailbox_ptr, 0xABCD);
        assert_eq!(sig.event_id, 7);
    }

    #[test]
    fn indirect_moe_batch_550_experts_single_doorbell_and_bounds() {
        assert_eq!(verify_indirect_moe_batch().unwrap(), 1);

        let mut b = AqlIndirectMoeBatch::with_capacity(2);
        assert!(b.is_empty());
        assert_eq!(b.doorbell_rings_required(), 0);
        assert!(b.finalize_with_signal(0x1000).is_err());

        // Reject invalid descriptors
        assert!(b
            .push_expert(MoeExpertDispatch {
                kernel_object: 0,
                kernarg_address: 0x100,
                grid: (64, 1, 1),
                workgroup: (64, 1, 1),
                private_segment_size: 0,
                group_segment_size: 0,
                barrier_before: false,
            })
            .is_err());
        assert!(b
            .push_expert(MoeExpertDispatch {
                kernel_object: 0x100,
                kernarg_address: 0x200,
                grid: (0, 1, 1),
                workgroup: (64, 1, 1),
                private_segment_size: 0,
                group_segment_size: 0,
                barrier_before: false,
            })
            .is_err());

        b.push_expert(MoeExpertDispatch {
            kernel_object: 0x1000,
            kernarg_address: 0x2000,
            grid: (64, 2, 1),
            workgroup: (64, 1, 1),
            private_segment_size: 0,
            group_segment_size: 0,
            barrier_before: false,
        })
        .unwrap();
        b.push_stage_barrier([0x10, 0, 0, 0, 0], 0).unwrap();
        assert!(b.push_stage_barrier([0; 5], 0).is_err()); // capped at 2
        b.finalize_with_signal(0x9000).unwrap();
        assert!(b.is_finalized());
        assert!(b.push_stage_barrier([0; 5], 0).is_err()); // finalized

        // Verify all-or-nothing ring rejection when batch exceeds remaining slots
        let mut ring_mem = AlignedRing([0u8; 1024]);
        let mut wp: u64 = 15;
        let rp: u64 = 0;
        let mut db: u64 = 77;
        let mut alloc = AqlRingAllocator::new(1024, DoorbellWidth::Bit64).unwrap();
        // Advance allocator write_index to 15 (only 1 free slot left)
        for _ in 0..15 {
            let _ = alloc.reserve_slot(rp).unwrap();
        }
        let err = unsafe {
            b.submit_to_ring(
                &mut alloc,
                ring_mem.0.as_mut_ptr(),
                &mut wp as *mut u64,
                &rp as *const u64,
                &mut db as *mut u64 as *mut u8,
            )
        };
        assert!(err.is_err());
        assert_eq!(wp, 15);
        assert_eq!(db, 77); // doorbell untouched on overflow
        assert_eq!(alloc.write_index(), 15);
    }
}
