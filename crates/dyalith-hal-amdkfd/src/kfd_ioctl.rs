//! Exact Linux kernel `amdkfd` (`/dev/kfd`) UAPI structs, flags, and ioctl numbers.
//!
//! ## Verification Status
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! ## Primary Sources
//! - Linux kernel `include/uapi/linux/kfd_ioctl.h` (ABI 1.23) and `include/uapi/linux/kfd_sysfs.h`.
//! - Linux kernel `include/uapi/drm/amdgpu_drm.h`.
//! - Zero external crates, zero ROCm/HIP/HSA runtime libraries (`libc` symbols only).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::mem::{align_of, offset_of, size_of};

// ============================================================================
// Raw Linux syscall FFI (libc standard symbols only)
// ============================================================================
pub const O_RDWR: i32 = 2;
pub const O_CLOEXEC: i32 = 0o2000000;
pub const PROT_READ: i32 = 1;
pub const PROT_WRITE: i32 = 2;
pub const MAP_SHARED: i32 = 0x01;
pub const MAP_PRIVATE: i32 = 0x02;
pub const MAP_ANONYMOUS: i32 = 0x20;
pub const MAP_FIXED_NOREPLACE: i32 = 0x100000;
pub const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;

extern "C" {
    pub fn open(path: *const i8, oflag: i32, ...) -> i32;
    pub fn close(fd: i32) -> i32;
    pub fn ioctl(fd: i32, request: u64, ...) -> i32;
    pub fn mmap(
        addr: *mut u8,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut u8;
    pub fn munmap(addr: *mut u8, len: usize) -> i32;
    pub fn __errno_location() -> *mut i32;
}

/// Returns thread-local Linux `errno` after a failed raw syscall.
#[inline]
pub fn last_errno() -> i32 {
    unsafe { *__errno_location() }
}

// ============================================================================
// Linux generic `_IO` / `_IOR` / `_IOW` / `_IOWR` encoding (asm-generic/ioctl.h)
// ============================================================================
pub const AMDKFD_IOCTL_BASE: u8 = b'K';
pub const KFD_IOCTL_MAJOR_VERSION: u32 = 1;
pub const KFD_IOCTL_MINOR_VERSION: u32 = 23;

#[inline]
const fn linux_ioc(dir: u64, ty: u8, nr: u8, size: usize) -> u64 {
    (dir << 30) | (((size as u64) & 0x3FFF) << 16) | ((ty as u64) << 8) | (nr as u64)
}

#[inline]
pub const fn amdkfd_io(nr: u8) -> u64 {
    linux_ioc(0, AMDKFD_IOCTL_BASE, nr, 0)
}

#[inline]
pub const fn amdkfd_ior<T>(nr: u8) -> u64 {
    linux_ioc(2, AMDKFD_IOCTL_BASE, nr, size_of::<T>())
}

#[inline]
pub const fn amdkfd_iow<T>(nr: u8) -> u64 {
    linux_ioc(1, AMDKFD_IOCTL_BASE, nr, size_of::<T>())
}

#[inline]
pub const fn amdkfd_iowr<T>(nr: u8) -> u64 {
    linux_ioc(3, AMDKFD_IOCTL_BASE, nr, size_of::<T>())
}

// ============================================================================
// Queue types & constants (`kfd_ioctl.h`)
// ============================================================================
pub const KFD_IOC_QUEUE_TYPE_COMPUTE: u32 = 0x0;
pub const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 0x1;
pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
pub const KFD_IOC_QUEUE_TYPE_SDMA_XGMI: u32 = 0x3;
pub const KFD_IOC_QUEUE_TYPE_SDMA_BY_ENG_ID: u32 = 0x4;

pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;
pub const KFD_MAX_QUEUE_PRIORITY: u32 = 15;
pub const KFD_MIN_QUEUE_RING_SIZE: u32 = 1024;

// Cache policy constants
pub const KFD_IOC_CACHE_POLICY_COHERENT: u32 = 0;
pub const KFD_IOC_CACHE_POLICY_NONCOHERENT: u32 = 1;
pub const KFD_PROC_FLAG_MFMA_HIGH_PRECISION: u32 = 1 << 0;

// Allocation flags (`KFD_IOC_ALLOC_MEM_FLAGS_*`)
pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_USERPTR: u32 = 1 << 2;
pub const KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL: u32 = 1 << 3;
pub const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;

pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM: u32 = 1 << 27;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT: u32 = 1 << 24;
pub const KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS: u32 = 1 << 23;

// Event constants
pub const KFD_IOC_EVENT_SIGNAL: u32 = 0;
pub const KFD_IOC_EVENT_NODECHANGE: u32 = 1;
pub const KFD_IOC_EVENT_DEVICESTATECHANGE: u32 = 2;
pub const KFD_IOC_EVENT_HW_EXCEPTION: u32 = 3;
pub const KFD_IOC_EVENT_SYSTEM_EVENT: u32 = 4;
pub const KFD_IOC_EVENT_DEBUG_EVENT: u32 = 5;
pub const KFD_IOC_EVENT_PROFILE_EVENT: u32 = 6;
pub const KFD_IOC_EVENT_QUEUE_EVENT: u32 = 7;
pub const KFD_IOC_EVENT_MEMORY: u32 = 8;

pub const KFD_IOC_WAIT_RESULT_COMPLETE: u32 = 0;
pub const KFD_IOC_WAIT_RESULT_TIMEOUT: u32 = 1;
pub const KFD_IOC_WAIT_RESULT_FAIL: u32 = 2;
pub const KFD_SIGNAL_EVENT_LIMIT: u32 = 4096;

// SVM flags & enums
pub const KFD_IOCTL_SVM_FLAG_HOST_ACCESS: u32 = 0x0000_0001;
pub const KFD_IOCTL_SVM_FLAG_COHERENT: u32 = 0x0000_0002;
pub const KFD_IOCTL_SVM_FLAG_HIVE_LOCAL: u32 = 0x0000_0004;
pub const KFD_IOCTL_SVM_FLAG_GPU_RO: u32 = 0x0000_0008;
pub const KFD_IOCTL_SVM_FLAG_GPU_EXEC: u32 = 0x0000_0010;
pub const KFD_IOCTL_SVM_FLAG_GPU_READ_MOSTLY: u32 = 0x0000_0020;
pub const KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED: u32 = 0x0000_0040;
pub const KFD_IOCTL_SVM_FLAG_EXT_COHERENT: u32 = 0x0000_0080;

pub const KFD_IOCTL_SVM_OP_SET_ATTR: u32 = 0;
pub const KFD_IOCTL_SVM_OP_GET_ATTR: u32 = 1;

pub const KFD_IOCTL_SVM_LOCATION_SYSMEM: u32 = 0;
pub const KFD_IOCTL_SVM_LOCATION_UNDEFINED: u32 = 0xFFFF_FFFF;

pub const KFD_IOCTL_SVM_ATTR_PREFERRED_LOC: u32 = 0;
pub const KFD_IOCTL_SVM_ATTR_PREFETCH_LOC: u32 = 1;
pub const KFD_IOCTL_SVM_ATTR_ACCESS: u32 = 2;
pub const KFD_IOCTL_SVM_ATTR_ACCESS_IN_PLACE: u32 = 3;
pub const KFD_IOCTL_SVM_ATTR_NO_ACCESS: u32 = 4;
pub const KFD_IOCTL_SVM_ATTR_SET_FLAGS: u32 = 5;
pub const KFD_IOCTL_SVM_ATTR_CLR_FLAGS: u32 = 6;
pub const KFD_IOCTL_SVM_ATTR_GRANULARITY: u32 = 7;

// ============================================================================
// Exact `#[repr(C)]` Linux kernel UAPI structs (`include/uapi/linux/kfd_ioctl.h`)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,

    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,

    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub metadata_ring_size: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlSetMemoryPolicyArgs {
    pub alternate_aperture_base: u64,
    pub alternate_aperture_size: u64,
    pub gpu_id: u32,
    pub default_policy: u32,
    pub alternate_policy: u32,
    pub misc_process_flag: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdProcessDeviceApertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlGetProcessAperturesNewArgs {
    pub kfd_process_device_apertures_ptr: u64,
    pub num_of_nodes: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlAllocMemoryOfGpuArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlFreeMemoryOfGpuArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlMapMemoryToGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlUnmapMemoryFromGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlSetScratchBackingVaArgs {
    pub va_addr: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlCreateEventArgs {
    pub event_page_offset: u64,
    pub event_trigger_data: u32,
    pub event_type: u32,
    pub auto_reset: u32,
    pub node_id: u32,
    pub event_id: u32,
    pub event_slot_index: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlDestroyEventArgs {
    pub event_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlSetEventArgs {
    pub event_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlResetEventArgs {
    pub event_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdMemoryExceptionFailure {
    pub not_present: u32,
    pub read_only: u32,
    pub no_execute: u32,
    pub imprecise: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdHsaMemoryExceptionData {
    pub failure: KfdMemoryExceptionFailure,
    pub va: u64,
    pub gpu_id: u32,
    pub error_type: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdHsaHwExceptionData {
    pub reset_type: u32,
    pub reset_cause: u32,
    pub memory_lost: u32,
    pub gpu_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdHsaSignalEventData {
    pub last_event_age: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union KfdEventPayload {
    pub memory_exception_data: KfdHsaMemoryExceptionData,
    pub hw_exception_data: KfdHsaHwExceptionData,
    pub signal_event_data: KfdHsaSignalEventData,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KfdEventData {
    pub payload: KfdEventPayload,
    pub kfd_event_data_ext: u64,
    pub event_id: u32,
    pub pad: u32,
}

impl Default for KfdEventData {
    fn default() -> Self {
        Self {
            payload: KfdEventPayload {
                memory_exception_data: KfdHsaMemoryExceptionData::default(),
            },
            kfd_event_data_ext: 0,
            event_id: 0,
            pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlWaitEventsArgs {
    pub events_ptr: u64,
    pub num_events: u32,
    pub wait_for_all: u32,
    pub timeout: u32,
    pub wait_result: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlGetTileConfigArgs {
    pub tile_config_ptr: u64,
    pub macro_tile_config_ptr: u64,
    pub num_tile_configs: u32,
    pub num_macro_tile_configs: u32,
    pub gpu_id: u32,
    pub gb_addr_config: u32,
    pub num_banks: u32,
    pub num_ranks: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlSvmAttribute {
    pub attr_type: u32,
    pub value: u32,
}

/// Fixed header of `struct kfd_ioctl_svm_args` (followed in C by flexible array `attrs[]`).
///
/// Build a 8-byte-aligned buffer containing `KfdIoctlSvmArgs` followed by `nattr` entries of
/// [`KfdIoctlSvmAttribute`] when issuing [`AMDKFD_IOC_SVM`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlSvmArgs {
    pub start_addr: u64,
    pub size: u64,
    pub op: u32,
    pub nattr: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlGetAvailableMemoryArgs {
    pub available: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KfdIoctlSetXnackModeArgs {
    pub xnack_enabled: i32,
}

// ============================================================================
// Exact `AMDKFD_IOC_*` command numbers (`include/uapi/linux/kfd_ioctl.h`)
// ============================================================================
pub const AMDKFD_IOC_GET_VERSION: u64 = amdkfd_ior::<KfdIoctlGetVersionArgs>(0x01);
pub const AMDKFD_IOC_CREATE_QUEUE: u64 = amdkfd_iowr::<KfdIoctlCreateQueueArgs>(0x02);
pub const AMDKFD_IOC_DESTROY_QUEUE: u64 = amdkfd_iowr::<KfdIoctlDestroyQueueArgs>(0x03);
pub const AMDKFD_IOC_SET_MEMORY_POLICY: u64 = amdkfd_iow::<KfdIoctlSetMemoryPolicyArgs>(0x04);
pub const AMDKFD_IOC_CREATE_EVENT: u64 = amdkfd_iowr::<KfdIoctlCreateEventArgs>(0x08);
pub const AMDKFD_IOC_DESTROY_EVENT: u64 = amdkfd_iow::<KfdIoctlDestroyEventArgs>(0x09);
pub const AMDKFD_IOC_SET_EVENT: u64 = amdkfd_iow::<KfdIoctlSetEventArgs>(0x0A);
pub const AMDKFD_IOC_RESET_EVENT: u64 = amdkfd_iow::<KfdIoctlResetEventArgs>(0x0B);
pub const AMDKFD_IOC_WAIT_EVENTS: u64 = amdkfd_iowr::<KfdIoctlWaitEventsArgs>(0x0C);
pub const AMDKFD_IOC_SET_SCRATCH_BACKING_VA: u64 =
    amdkfd_iowr::<KfdIoctlSetScratchBackingVaArgs>(0x11);
pub const AMDKFD_IOC_GET_TILE_CONFIG: u64 = amdkfd_iowr::<KfdIoctlGetTileConfigArgs>(0x12);
pub const AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: u64 =
    amdkfd_iowr::<KfdIoctlGetProcessAperturesNewArgs>(0x14);
pub const AMDKFD_IOC_ACQUIRE_VM: u64 = amdkfd_iow::<KfdIoctlAcquireVmArgs>(0x15);
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: u64 = amdkfd_iowr::<KfdIoctlAllocMemoryOfGpuArgs>(0x16);
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: u64 = amdkfd_iow::<KfdIoctlFreeMemoryOfGpuArgs>(0x17);
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: u64 = amdkfd_iowr::<KfdIoctlMapMemoryToGpuArgs>(0x18);
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: u64 =
    amdkfd_iowr::<KfdIoctlUnmapMemoryFromGpuArgs>(0x19);
pub const AMDKFD_IOC_SVM: u64 = amdkfd_iowr::<KfdIoctlSvmArgs>(0x20);
pub const AMDKFD_IOC_SET_XNACK_MODE: u64 = amdkfd_iowr::<KfdIoctlSetXnackModeArgs>(0x21);
pub const AMDKFD_IOC_AVAILABLE_MEMORY: u64 = amdkfd_iowr::<KfdIoctlGetAvailableMemoryArgs>(0x23);

/// Self-contained compile-time/runtime ABI check table verified against `/usr/include/linux/kfd_ioctl.h`.
pub fn verify_kfd_abi_layout() -> Result<usize, Vec<String>> {
    let mut errs = Vec::new();
    let mut checks = 0usize;

    let mut check_eq = |label: &str, got: usize, expected: usize| {
        checks += 1;
        if got != expected {
            errs.push(format!("{label}: got {got}, expected {expected}"));
        }
    };

    check_eq("sizeof(get_version_args)", size_of::<KfdIoctlGetVersionArgs>(), 8);
    check_eq("sizeof(acquire_vm_args)", size_of::<KfdIoctlAcquireVmArgs>(), 8);
    check_eq("sizeof(create_queue_args)", size_of::<KfdIoctlCreateQueueArgs>(), 96);
    check_eq("offsetof(create_queue.doorbell_offset)", offset_of!(KfdIoctlCreateQueueArgs, doorbell_offset), 24);
    check_eq("offsetof(create_queue.queue_id)", offset_of!(KfdIoctlCreateQueueArgs, queue_id), 52);
    check_eq("offsetof(create_queue.eop_buffer_address)", offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_address), 56);
    check_eq("offsetof(create_queue.metadata_ring_size)", offset_of!(KfdIoctlCreateQueueArgs, metadata_ring_size), 92);
    check_eq("sizeof(destroy_queue_args)", size_of::<KfdIoctlDestroyQueueArgs>(), 8);
    check_eq("sizeof(set_memory_policy_args)", size_of::<KfdIoctlSetMemoryPolicyArgs>(), 32);
    check_eq("offsetof(set_memory_policy.misc_process_flag)", offset_of!(KfdIoctlSetMemoryPolicyArgs, misc_process_flag), 28);
    check_eq("sizeof(process_device_apertures)", size_of::<KfdProcessDeviceApertures>(), 56);
    check_eq("offsetof(apertures.gpu_id)", offset_of!(KfdProcessDeviceApertures, gpu_id), 48);
    check_eq("sizeof(get_process_apertures_new_args)", size_of::<KfdIoctlGetProcessAperturesNewArgs>(), 16);
    check_eq("sizeof(alloc_memory_of_gpu_args)", size_of::<KfdIoctlAllocMemoryOfGpuArgs>(), 40);
    check_eq("offsetof(alloc.mmap_offset)", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, mmap_offset), 24);
    check_eq("offsetof(alloc.flags)", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, flags), 36);
    check_eq("sizeof(free_memory_of_gpu_args)", size_of::<KfdIoctlFreeMemoryOfGpuArgs>(), 8);
    check_eq("sizeof(map_memory_to_gpu_args)", size_of::<KfdIoctlMapMemoryToGpuArgs>(), 24);
    check_eq("offsetof(map.n_success)", offset_of!(KfdIoctlMapMemoryToGpuArgs, n_success), 20);
    check_eq("sizeof(unmap_memory_from_gpu_args)", size_of::<KfdIoctlUnmapMemoryFromGpuArgs>(), 24);
    check_eq("sizeof(set_scratch_backing_va_args)", size_of::<KfdIoctlSetScratchBackingVaArgs>(), 16);
    check_eq("sizeof(create_event_args)", size_of::<KfdIoctlCreateEventArgs>(), 32);
    check_eq("offsetof(create_event.event_id)", offset_of!(KfdIoctlCreateEventArgs, event_id), 24);
    check_eq("sizeof(destroy_event_args)", size_of::<KfdIoctlDestroyEventArgs>(), 8);
    check_eq("sizeof(kfd_event_data)", size_of::<KfdEventData>(), 48);
    check_eq("offsetof(kfd_event_data.kfd_event_data_ext)", offset_of!(KfdEventData, kfd_event_data_ext), 32);
    check_eq("offsetof(kfd_event_data.event_id)", offset_of!(KfdEventData, event_id), 40);
    check_eq("sizeof(wait_events_args)", size_of::<KfdIoctlWaitEventsArgs>(), 24);
    check_eq("offsetof(wait_events.wait_result)", offset_of!(KfdIoctlWaitEventsArgs, wait_result), 20);
    check_eq("sizeof(get_tile_config_args)", size_of::<KfdIoctlGetTileConfigArgs>(), 40);
    check_eq("offsetof(get_tile_config.num_ranks)", offset_of!(KfdIoctlGetTileConfigArgs, num_ranks), 36);
    check_eq("sizeof(svm_attribute)", size_of::<KfdIoctlSvmAttribute>(), 8);
    check_eq("sizeof(svm_args)", size_of::<KfdIoctlSvmArgs>(), 24);
    check_eq("alignof(svm_args)", align_of::<KfdIoctlSvmArgs>(), 8);
    check_eq("sizeof(available_memory_args)", size_of::<KfdIoctlGetAvailableMemoryArgs>(), 16);
    check_eq("sizeof(set_xnack_mode_args)", size_of::<KfdIoctlSetXnackModeArgs>(), 4);

    let mut check_ioc = |label: &str, got: u64, expected: u64| {
        checks += 1;
        if got != expected {
            errs.push(format!("{label}: got 0x{got:08x}, expected 0x{expected:08x}"));
        }
    };

    check_ioc("AMDKFD_IOC_GET_VERSION", AMDKFD_IOC_GET_VERSION, 0x8008_4B01);
    check_ioc("AMDKFD_IOC_CREATE_QUEUE", AMDKFD_IOC_CREATE_QUEUE, 0xC060_4B02);
    check_ioc("AMDKFD_IOC_DESTROY_QUEUE", AMDKFD_IOC_DESTROY_QUEUE, 0xC008_4B03);
    check_ioc("AMDKFD_IOC_SET_MEMORY_POLICY", AMDKFD_IOC_SET_MEMORY_POLICY, 0x4020_4B04);
    check_ioc("AMDKFD_IOC_CREATE_EVENT", AMDKFD_IOC_CREATE_EVENT, 0xC020_4B08);
    check_ioc("AMDKFD_IOC_DESTROY_EVENT", AMDKFD_IOC_DESTROY_EVENT, 0x4008_4B09);
    check_ioc("AMDKFD_IOC_SET_EVENT", AMDKFD_IOC_SET_EVENT, 0x4008_4B0A);
    check_ioc("AMDKFD_IOC_RESET_EVENT", AMDKFD_IOC_RESET_EVENT, 0x4008_4B0B);
    check_ioc("AMDKFD_IOC_WAIT_EVENTS", AMDKFD_IOC_WAIT_EVENTS, 0xC018_4B0C);
    check_ioc("AMDKFD_IOC_SET_SCRATCH_BACKING_VA", AMDKFD_IOC_SET_SCRATCH_BACKING_VA, 0xC010_4B11);
    check_ioc("AMDKFD_IOC_GET_TILE_CONFIG", AMDKFD_IOC_GET_TILE_CONFIG, 0xC028_4B12);
    check_ioc("AMDKFD_IOC_GET_PROCESS_APERTURES_NEW", AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, 0xC010_4B14);
    check_ioc("AMDKFD_IOC_ACQUIRE_VM", AMDKFD_IOC_ACQUIRE_VM, 0x4008_4B15);
    check_ioc("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU", AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, 0xC028_4B16);
    check_ioc("AMDKFD_IOC_FREE_MEMORY_OF_GPU", AMDKFD_IOC_FREE_MEMORY_OF_GPU, 0x4008_4B17);
    check_ioc("AMDKFD_IOC_MAP_MEMORY_TO_GPU", AMDKFD_IOC_MAP_MEMORY_TO_GPU, 0xC018_4B18);
    check_ioc("AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU", AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, 0xC018_4B19);
    check_ioc("AMDKFD_IOC_SVM", AMDKFD_IOC_SVM, 0xC018_4B20);
    check_ioc("AMDKFD_IOC_SET_XNACK_MODE", AMDKFD_IOC_SET_XNACK_MODE, 0xC004_4B21);
    check_ioc("AMDKFD_IOC_AVAILABLE_MEMORY", AMDKFD_IOC_AVAILABLE_MEMORY, 0xC010_4B23);

    if errs.is_empty() {
        Ok(checks)
    } else {
        Err(errs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn static_kfd_abi_layout_matches_uapi() {
        let count = verify_kfd_abi_layout().expect("static kfd ABI check failed");
        assert!(count >= 50);
    }

    #[test]
    fn clang_cross_check_against_linux_kfd_ioctl_h() {
        if !Path::new("/usr/bin/clang").exists() || !Path::new("/usr/include/linux/kfd_ioctl.h").exists()
        {
            return;
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("dyalith_kfd_abi_{}_{}", std::process::id(), stamp));
        std::fs::create_dir_all(&dir).unwrap();
        let c_path = dir.join("check.c");
        let bin_path = dir.join("check");

        let c_src = r#"
#include <stdio.h>
#include <stddef.h>
#include <linux/kfd_ioctl.h>
#define CHK_SZ(name, ty) printf("SZ %s %zu\n", name, sizeof(ty))
#define CHK_OFF(name, ty, f) printf("OFF %s %zu\n", name, offsetof(ty, f))
#define CHK_IOC(name, expr) printf("IOC %s %llu\n", name, (unsigned long long)(expr))
int main(void) {
    CHK_SZ("get_version_args", struct kfd_ioctl_get_version_args);
    CHK_OFF("get_version.major_version", struct kfd_ioctl_get_version_args, major_version);
    CHK_OFF("get_version.minor_version", struct kfd_ioctl_get_version_args, minor_version);

    CHK_SZ("acquire_vm_args", struct kfd_ioctl_acquire_vm_args);
    CHK_OFF("acquire_vm.drm_fd", struct kfd_ioctl_acquire_vm_args, drm_fd);
    CHK_OFF("acquire_vm.gpu_id", struct kfd_ioctl_acquire_vm_args, gpu_id);

    CHK_SZ("create_queue_args", struct kfd_ioctl_create_queue_args);
    CHK_OFF("create_queue.ring_base_address", struct kfd_ioctl_create_queue_args, ring_base_address);
    CHK_OFF("create_queue.write_pointer_address", struct kfd_ioctl_create_queue_args, write_pointer_address);
    CHK_OFF("create_queue.read_pointer_address", struct kfd_ioctl_create_queue_args, read_pointer_address);
    CHK_OFF("create_queue.doorbell_offset", struct kfd_ioctl_create_queue_args, doorbell_offset);
    CHK_OFF("create_queue.ring_size", struct kfd_ioctl_create_queue_args, ring_size);
    CHK_OFF("create_queue.gpu_id", struct kfd_ioctl_create_queue_args, gpu_id);
    CHK_OFF("create_queue.queue_type", struct kfd_ioctl_create_queue_args, queue_type);
    CHK_OFF("create_queue.queue_percentage", struct kfd_ioctl_create_queue_args, queue_percentage);
    CHK_OFF("create_queue.queue_priority", struct kfd_ioctl_create_queue_args, queue_priority);
    CHK_OFF("create_queue.queue_id", struct kfd_ioctl_create_queue_args, queue_id);
    CHK_OFF("create_queue.eop_buffer_address", struct kfd_ioctl_create_queue_args, eop_buffer_address);
    CHK_OFF("create_queue.eop_buffer_size", struct kfd_ioctl_create_queue_args, eop_buffer_size);
    CHK_OFF("create_queue.ctx_save_restore_address", struct kfd_ioctl_create_queue_args, ctx_save_restore_address);
    CHK_OFF("create_queue.ctx_save_restore_size", struct kfd_ioctl_create_queue_args, ctx_save_restore_size);
    CHK_OFF("create_queue.ctl_stack_size", struct kfd_ioctl_create_queue_args, ctl_stack_size);
    CHK_OFF("create_queue.sdma_engine_id", struct kfd_ioctl_create_queue_args, sdma_engine_id);
    CHK_OFF("create_queue.metadata_ring_size", struct kfd_ioctl_create_queue_args, metadata_ring_size);

    CHK_SZ("destroy_queue_args", struct kfd_ioctl_destroy_queue_args);
    CHK_OFF("destroy_queue.queue_id", struct kfd_ioctl_destroy_queue_args, queue_id);
    CHK_OFF("destroy_queue.pad", struct kfd_ioctl_destroy_queue_args, pad);

    CHK_SZ("set_memory_policy_args", struct kfd_ioctl_set_memory_policy_args);
    CHK_OFF("set_memory_policy.alternate_aperture_base", struct kfd_ioctl_set_memory_policy_args, alternate_aperture_base);
    CHK_OFF("set_memory_policy.alternate_aperture_size", struct kfd_ioctl_set_memory_policy_args, alternate_aperture_size);
    CHK_OFF("set_memory_policy.gpu_id", struct kfd_ioctl_set_memory_policy_args, gpu_id);
    CHK_OFF("set_memory_policy.default_policy", struct kfd_ioctl_set_memory_policy_args, default_policy);
    CHK_OFF("set_memory_policy.alternate_policy", struct kfd_ioctl_set_memory_policy_args, alternate_policy);
    CHK_OFF("set_memory_policy.misc_process_flag", struct kfd_ioctl_set_memory_policy_args, misc_process_flag);

    CHK_SZ("process_device_apertures", struct kfd_process_device_apertures);
    CHK_OFF("apertures.lds_base", struct kfd_process_device_apertures, lds_base);
    CHK_OFF("apertures.lds_limit", struct kfd_process_device_apertures, lds_limit);
    CHK_OFF("apertures.scratch_base", struct kfd_process_device_apertures, scratch_base);
    CHK_OFF("apertures.scratch_limit", struct kfd_process_device_apertures, scratch_limit);
    CHK_OFF("apertures.gpuvm_base", struct kfd_process_device_apertures, gpuvm_base);
    CHK_OFF("apertures.gpuvm_limit", struct kfd_process_device_apertures, gpuvm_limit);
    CHK_OFF("apertures.gpu_id", struct kfd_process_device_apertures, gpu_id);
    CHK_OFF("apertures.pad", struct kfd_process_device_apertures, pad);

    CHK_SZ("get_process_apertures_new_args", struct kfd_ioctl_get_process_apertures_new_args);
    CHK_OFF("get_apertures_new.ptr", struct kfd_ioctl_get_process_apertures_new_args, kfd_process_device_apertures_ptr);
    CHK_OFF("get_apertures_new.num_of_nodes", struct kfd_ioctl_get_process_apertures_new_args, num_of_nodes);
    CHK_OFF("get_apertures_new.pad", struct kfd_ioctl_get_process_apertures_new_args, pad);

    CHK_SZ("alloc_memory_of_gpu_args", struct kfd_ioctl_alloc_memory_of_gpu_args);
    CHK_OFF("alloc.va_addr", struct kfd_ioctl_alloc_memory_of_gpu_args, va_addr);
    CHK_OFF("alloc.size", struct kfd_ioctl_alloc_memory_of_gpu_args, size);
    CHK_OFF("alloc.handle", struct kfd_ioctl_alloc_memory_of_gpu_args, handle);
    CHK_OFF("alloc.mmap_offset", struct kfd_ioctl_alloc_memory_of_gpu_args, mmap_offset);
    CHK_OFF("alloc.gpu_id", struct kfd_ioctl_alloc_memory_of_gpu_args, gpu_id);
    CHK_OFF("alloc.flags", struct kfd_ioctl_alloc_memory_of_gpu_args, flags);

    CHK_SZ("free_memory_of_gpu_args", struct kfd_ioctl_free_memory_of_gpu_args);
    CHK_OFF("free.handle", struct kfd_ioctl_free_memory_of_gpu_args, handle);

    CHK_SZ("map_memory_to_gpu_args", struct kfd_ioctl_map_memory_to_gpu_args);
    CHK_OFF("map.handle", struct kfd_ioctl_map_memory_to_gpu_args, handle);
    CHK_OFF("map.device_ids_array_ptr", struct kfd_ioctl_map_memory_to_gpu_args, device_ids_array_ptr);
    CHK_OFF("map.n_devices", struct kfd_ioctl_map_memory_to_gpu_args, n_devices);
    CHK_OFF("map.n_success", struct kfd_ioctl_map_memory_to_gpu_args, n_success);

    CHK_SZ("unmap_memory_from_gpu_args", struct kfd_ioctl_unmap_memory_from_gpu_args);
    CHK_OFF("unmap.handle", struct kfd_ioctl_unmap_memory_from_gpu_args, handle);
    CHK_OFF("unmap.device_ids_array_ptr", struct kfd_ioctl_unmap_memory_from_gpu_args, device_ids_array_ptr);
    CHK_OFF("unmap.n_devices", struct kfd_ioctl_unmap_memory_from_gpu_args, n_devices);
    CHK_OFF("unmap.n_success", struct kfd_ioctl_unmap_memory_from_gpu_args, n_success);

    CHK_SZ("set_scratch_backing_va_args", struct kfd_ioctl_set_scratch_backing_va_args);
    CHK_OFF("scratch.va_addr", struct kfd_ioctl_set_scratch_backing_va_args, va_addr);
    CHK_OFF("scratch.gpu_id", struct kfd_ioctl_set_scratch_backing_va_args, gpu_id);
    CHK_OFF("scratch.pad", struct kfd_ioctl_set_scratch_backing_va_args, pad);

    CHK_SZ("create_event_args", struct kfd_ioctl_create_event_args);
    CHK_OFF("create_event.event_page_offset", struct kfd_ioctl_create_event_args, event_page_offset);
    CHK_OFF("create_event.event_trigger_data", struct kfd_ioctl_create_event_args, event_trigger_data);
    CHK_OFF("create_event.event_type", struct kfd_ioctl_create_event_args, event_type);
    CHK_OFF("create_event.auto_reset", struct kfd_ioctl_create_event_args, auto_reset);
    CHK_OFF("create_event.node_id", struct kfd_ioctl_create_event_args, node_id);
    CHK_OFF("create_event.event_id", struct kfd_ioctl_create_event_args, event_id);
    CHK_OFF("create_event.event_slot_index", struct kfd_ioctl_create_event_args, event_slot_index);

    CHK_SZ("destroy_event_args", struct kfd_ioctl_destroy_event_args);
    CHK_OFF("destroy_event.event_id", struct kfd_ioctl_destroy_event_args, event_id);
    CHK_OFF("destroy_event.pad", struct kfd_ioctl_destroy_event_args, pad);

    CHK_SZ("set_event_args", struct kfd_ioctl_set_event_args);
    CHK_SZ("reset_event_args", struct kfd_ioctl_reset_event_args);

    CHK_SZ("mem_exc_failure", struct kfd_memory_exception_failure);
    CHK_SZ("mem_exc_data", struct kfd_hsa_memory_exception_data);
    CHK_OFF("mem_exc_data.va", struct kfd_hsa_memory_exception_data, va);
    CHK_OFF("mem_exc_data.gpu_id", struct kfd_hsa_memory_exception_data, gpu_id);
    CHK_OFF("mem_exc_data.ErrorType", struct kfd_hsa_memory_exception_data, ErrorType);
    CHK_SZ("hw_exc_data", struct kfd_hsa_hw_exception_data);
    CHK_SZ("sig_evt_data", struct kfd_hsa_signal_event_data);

    CHK_SZ("kfd_event_data", struct kfd_event_data);
    CHK_OFF("kfd_event_data.memory_exception_data", struct kfd_event_data, memory_exception_data);
    CHK_OFF("kfd_event_data.hw_exception_data", struct kfd_event_data, hw_exception_data);
    CHK_OFF("kfd_event_data.signal_event_data", struct kfd_event_data, signal_event_data);
    CHK_OFF("kfd_event_data.kfd_event_data_ext", struct kfd_event_data, kfd_event_data_ext);
    CHK_OFF("kfd_event_data.event_id", struct kfd_event_data, event_id);
    CHK_OFF("kfd_event_data.pad", struct kfd_event_data, pad);

    CHK_SZ("wait_events_args", struct kfd_ioctl_wait_events_args);
    CHK_OFF("wait_events.events_ptr", struct kfd_ioctl_wait_events_args, events_ptr);
    CHK_OFF("wait_events.num_events", struct kfd_ioctl_wait_events_args, num_events);
    CHK_OFF("wait_events.wait_for_all", struct kfd_ioctl_wait_events_args, wait_for_all);
    CHK_OFF("wait_events.timeout", struct kfd_ioctl_wait_events_args, timeout);
    CHK_OFF("wait_events.wait_result", struct kfd_ioctl_wait_events_args, wait_result);

    CHK_SZ("get_tile_config_args", struct kfd_ioctl_get_tile_config_args);
    CHK_OFF("tile.tile_config_ptr", struct kfd_ioctl_get_tile_config_args, tile_config_ptr);
    CHK_OFF("tile.macro_tile_config_ptr", struct kfd_ioctl_get_tile_config_args, macro_tile_config_ptr);
    CHK_OFF("tile.num_tile_configs", struct kfd_ioctl_get_tile_config_args, num_tile_configs);
    CHK_OFF("tile.num_macro_tile_configs", struct kfd_ioctl_get_tile_config_args, num_macro_tile_configs);
    CHK_OFF("tile.gpu_id", struct kfd_ioctl_get_tile_config_args, gpu_id);
    CHK_OFF("tile.gb_addr_config", struct kfd_ioctl_get_tile_config_args, gb_addr_config);
    CHK_OFF("tile.num_banks", struct kfd_ioctl_get_tile_config_args, num_banks);
    CHK_OFF("tile.num_ranks", struct kfd_ioctl_get_tile_config_args, num_ranks);

    CHK_SZ("svm_attribute", struct kfd_ioctl_svm_attribute);
    CHK_OFF("svm_attr.type", struct kfd_ioctl_svm_attribute, type);
    CHK_OFF("svm_attr.value", struct kfd_ioctl_svm_attribute, value);

    CHK_SZ("svm_args", struct kfd_ioctl_svm_args);
    CHK_OFF("svm.start_addr", struct kfd_ioctl_svm_args, start_addr);
    CHK_OFF("svm.size", struct kfd_ioctl_svm_args, size);
    CHK_OFF("svm.op", struct kfd_ioctl_svm_args, op);
    CHK_OFF("svm.nattr", struct kfd_ioctl_svm_args, nattr);
    CHK_OFF("svm.attrs", struct kfd_ioctl_svm_args, attrs);

    CHK_SZ("available_memory_args", struct kfd_ioctl_get_available_memory_args);
    CHK_SZ("set_xnack_mode_args", struct kfd_ioctl_set_xnack_mode_args);

    CHK_IOC("AMDKFD_IOC_GET_VERSION", AMDKFD_IOC_GET_VERSION);
    CHK_IOC("AMDKFD_IOC_CREATE_QUEUE", AMDKFD_IOC_CREATE_QUEUE);
    CHK_IOC("AMDKFD_IOC_DESTROY_QUEUE", AMDKFD_IOC_DESTROY_QUEUE);
    CHK_IOC("AMDKFD_IOC_SET_MEMORY_POLICY", AMDKFD_IOC_SET_MEMORY_POLICY);
    CHK_IOC("AMDKFD_IOC_CREATE_EVENT", AMDKFD_IOC_CREATE_EVENT);
    CHK_IOC("AMDKFD_IOC_DESTROY_EVENT", AMDKFD_IOC_DESTROY_EVENT);
    CHK_IOC("AMDKFD_IOC_SET_EVENT", AMDKFD_IOC_SET_EVENT);
    CHK_IOC("AMDKFD_IOC_RESET_EVENT", AMDKFD_IOC_RESET_EVENT);
    CHK_IOC("AMDKFD_IOC_WAIT_EVENTS", AMDKFD_IOC_WAIT_EVENTS);
    CHK_IOC("AMDKFD_IOC_SET_SCRATCH_BACKING_VA", AMDKFD_IOC_SET_SCRATCH_BACKING_VA);
    CHK_IOC("AMDKFD_IOC_GET_TILE_CONFIG", AMDKFD_IOC_GET_TILE_CONFIG);
    CHK_IOC("AMDKFD_IOC_GET_PROCESS_APERTURES_NEW", AMDKFD_IOC_GET_PROCESS_APERTURES_NEW);
    CHK_IOC("AMDKFD_IOC_ACQUIRE_VM", AMDKFD_IOC_ACQUIRE_VM);
    CHK_IOC("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU", AMDKFD_IOC_ALLOC_MEMORY_OF_GPU);
    CHK_IOC("AMDKFD_IOC_FREE_MEMORY_OF_GPU", AMDKFD_IOC_FREE_MEMORY_OF_GPU);
    CHK_IOC("AMDKFD_IOC_MAP_MEMORY_TO_GPU", AMDKFD_IOC_MAP_MEMORY_TO_GPU);
    CHK_IOC("AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU", AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU);
    CHK_IOC("AMDKFD_IOC_SVM", AMDKFD_IOC_SVM);
    CHK_IOC("AMDKFD_IOC_SET_XNACK_MODE", AMDKFD_IOC_SET_XNACK_MODE);
    CHK_IOC("AMDKFD_IOC_AVAILABLE_MEMORY", AMDKFD_IOC_AVAILABLE_MEMORY);

    CHK_IOC("KFD_IOC_QUEUE_TYPE_COMPUTE_AQL", KFD_IOC_QUEUE_TYPE_COMPUTE_AQL);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_VRAM", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_VRAM);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_GTT", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_GTT);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_USERPTR", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_USERPTR);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_COHERENT", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_COHERENT);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT);
    CHK_IOC("KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS", (unsigned int)KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS);
    return 0;
}
"#;
        std::fs::write(&c_path, c_src).unwrap();
        let compile = Command::new("/usr/bin/clang")
            .args(["-O0", "-Wall", "-Wextra", "-Werror"])
            .arg(&c_path)
            .arg("-o")
            .arg(&bin_path)
            .output()
            .expect("failed to invoke clang");
        assert!(
            compile.status.success(),
            "clang failed: {}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run = Command::new(&bin_path).output().expect("failed to run kfd abi probe");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(run.status.success());

        let out = String::from_utf8(run.stdout).unwrap();
        let rust_sz_off: &[(&str, usize)] = &[
            ("get_version_args", size_of::<KfdIoctlGetVersionArgs>()),
            ("get_version.major_version", offset_of!(KfdIoctlGetVersionArgs, major_version)),
            ("get_version.minor_version", offset_of!(KfdIoctlGetVersionArgs, minor_version)),
            ("acquire_vm_args", size_of::<KfdIoctlAcquireVmArgs>()),
            ("acquire_vm.drm_fd", offset_of!(KfdIoctlAcquireVmArgs, drm_fd)),
            ("acquire_vm.gpu_id", offset_of!(KfdIoctlAcquireVmArgs, gpu_id)),
            ("create_queue_args", size_of::<KfdIoctlCreateQueueArgs>()),
            ("create_queue.ring_base_address", offset_of!(KfdIoctlCreateQueueArgs, ring_base_address)),
            ("create_queue.write_pointer_address", offset_of!(KfdIoctlCreateQueueArgs, write_pointer_address)),
            ("create_queue.read_pointer_address", offset_of!(KfdIoctlCreateQueueArgs, read_pointer_address)),
            ("create_queue.doorbell_offset", offset_of!(KfdIoctlCreateQueueArgs, doorbell_offset)),
            ("create_queue.ring_size", offset_of!(KfdIoctlCreateQueueArgs, ring_size)),
            ("create_queue.gpu_id", offset_of!(KfdIoctlCreateQueueArgs, gpu_id)),
            ("create_queue.queue_type", offset_of!(KfdIoctlCreateQueueArgs, queue_type)),
            ("create_queue.queue_percentage", offset_of!(KfdIoctlCreateQueueArgs, queue_percentage)),
            ("create_queue.queue_priority", offset_of!(KfdIoctlCreateQueueArgs, queue_priority)),
            ("create_queue.queue_id", offset_of!(KfdIoctlCreateQueueArgs, queue_id)),
            ("create_queue.eop_buffer_address", offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_address)),
            ("create_queue.eop_buffer_size", offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_size)),
            ("create_queue.ctx_save_restore_address", offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_address)),
            ("create_queue.ctx_save_restore_size", offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_size)),
            ("create_queue.ctl_stack_size", offset_of!(KfdIoctlCreateQueueArgs, ctl_stack_size)),
            ("create_queue.sdma_engine_id", offset_of!(KfdIoctlCreateQueueArgs, sdma_engine_id)),
            ("create_queue.metadata_ring_size", offset_of!(KfdIoctlCreateQueueArgs, metadata_ring_size)),
            ("destroy_queue_args", size_of::<KfdIoctlDestroyQueueArgs>()),
            ("destroy_queue.queue_id", offset_of!(KfdIoctlDestroyQueueArgs, queue_id)),
            ("destroy_queue.pad", offset_of!(KfdIoctlDestroyQueueArgs, pad)),
            ("set_memory_policy_args", size_of::<KfdIoctlSetMemoryPolicyArgs>()),
            ("set_memory_policy.alternate_aperture_base", offset_of!(KfdIoctlSetMemoryPolicyArgs, alternate_aperture_base)),
            ("set_memory_policy.alternate_aperture_size", offset_of!(KfdIoctlSetMemoryPolicyArgs, alternate_aperture_size)),
            ("set_memory_policy.gpu_id", offset_of!(KfdIoctlSetMemoryPolicyArgs, gpu_id)),
            ("set_memory_policy.default_policy", offset_of!(KfdIoctlSetMemoryPolicyArgs, default_policy)),
            ("set_memory_policy.alternate_policy", offset_of!(KfdIoctlSetMemoryPolicyArgs, alternate_policy)),
            ("set_memory_policy.misc_process_flag", offset_of!(KfdIoctlSetMemoryPolicyArgs, misc_process_flag)),
            ("process_device_apertures", size_of::<KfdProcessDeviceApertures>()),
            ("apertures.lds_base", offset_of!(KfdProcessDeviceApertures, lds_base)),
            ("apertures.lds_limit", offset_of!(KfdProcessDeviceApertures, lds_limit)),
            ("apertures.scratch_base", offset_of!(KfdProcessDeviceApertures, scratch_base)),
            ("apertures.scratch_limit", offset_of!(KfdProcessDeviceApertures, scratch_limit)),
            ("apertures.gpuvm_base", offset_of!(KfdProcessDeviceApertures, gpuvm_base)),
            ("apertures.gpuvm_limit", offset_of!(KfdProcessDeviceApertures, gpuvm_limit)),
            ("apertures.gpu_id", offset_of!(KfdProcessDeviceApertures, gpu_id)),
            ("apertures.pad", offset_of!(KfdProcessDeviceApertures, pad)),
            ("get_process_apertures_new_args", size_of::<KfdIoctlGetProcessAperturesNewArgs>()),
            ("get_apertures_new.ptr", offset_of!(KfdIoctlGetProcessAperturesNewArgs, kfd_process_device_apertures_ptr)),
            ("get_apertures_new.num_of_nodes", offset_of!(KfdIoctlGetProcessAperturesNewArgs, num_of_nodes)),
            ("get_apertures_new.pad", offset_of!(KfdIoctlGetProcessAperturesNewArgs, pad)),
            ("alloc_memory_of_gpu_args", size_of::<KfdIoctlAllocMemoryOfGpuArgs>()),
            ("alloc.va_addr", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, va_addr)),
            ("alloc.size", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, size)),
            ("alloc.handle", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, handle)),
            ("alloc.mmap_offset", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, mmap_offset)),
            ("alloc.gpu_id", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, gpu_id)),
            ("alloc.flags", offset_of!(KfdIoctlAllocMemoryOfGpuArgs, flags)),
            ("free_memory_of_gpu_args", size_of::<KfdIoctlFreeMemoryOfGpuArgs>()),
            ("free.handle", offset_of!(KfdIoctlFreeMemoryOfGpuArgs, handle)),
            ("map_memory_to_gpu_args", size_of::<KfdIoctlMapMemoryToGpuArgs>()),
            ("map.handle", offset_of!(KfdIoctlMapMemoryToGpuArgs, handle)),
            ("map.device_ids_array_ptr", offset_of!(KfdIoctlMapMemoryToGpuArgs, device_ids_array_ptr)),
            ("map.n_devices", offset_of!(KfdIoctlMapMemoryToGpuArgs, n_devices)),
            ("map.n_success", offset_of!(KfdIoctlMapMemoryToGpuArgs, n_success)),
            ("unmap_memory_from_gpu_args", size_of::<KfdIoctlUnmapMemoryFromGpuArgs>()),
            ("unmap.handle", offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, handle)),
            ("unmap.device_ids_array_ptr", offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, device_ids_array_ptr)),
            ("unmap.n_devices", offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, n_devices)),
            ("unmap.n_success", offset_of!(KfdIoctlUnmapMemoryFromGpuArgs, n_success)),
            ("set_scratch_backing_va_args", size_of::<KfdIoctlSetScratchBackingVaArgs>()),
            ("scratch.va_addr", offset_of!(KfdIoctlSetScratchBackingVaArgs, va_addr)),
            ("scratch.gpu_id", offset_of!(KfdIoctlSetScratchBackingVaArgs, gpu_id)),
            ("scratch.pad", offset_of!(KfdIoctlSetScratchBackingVaArgs, pad)),
            ("create_event_args", size_of::<KfdIoctlCreateEventArgs>()),
            ("create_event.event_page_offset", offset_of!(KfdIoctlCreateEventArgs, event_page_offset)),
            ("create_event.event_trigger_data", offset_of!(KfdIoctlCreateEventArgs, event_trigger_data)),
            ("create_event.event_type", offset_of!(KfdIoctlCreateEventArgs, event_type)),
            ("create_event.auto_reset", offset_of!(KfdIoctlCreateEventArgs, auto_reset)),
            ("create_event.node_id", offset_of!(KfdIoctlCreateEventArgs, node_id)),
            ("create_event.event_id", offset_of!(KfdIoctlCreateEventArgs, event_id)),
            ("create_event.event_slot_index", offset_of!(KfdIoctlCreateEventArgs, event_slot_index)),
            ("destroy_event_args", size_of::<KfdIoctlDestroyEventArgs>()),
            ("destroy_event.event_id", offset_of!(KfdIoctlDestroyEventArgs, event_id)),
            ("destroy_event.pad", offset_of!(KfdIoctlDestroyEventArgs, pad)),
            ("set_event_args", size_of::<KfdIoctlSetEventArgs>()),
            ("reset_event_args", size_of::<KfdIoctlResetEventArgs>()),
            ("mem_exc_failure", size_of::<KfdMemoryExceptionFailure>()),
            ("mem_exc_data", size_of::<KfdHsaMemoryExceptionData>()),
            ("mem_exc_data.va", offset_of!(KfdHsaMemoryExceptionData, va)),
            ("mem_exc_data.gpu_id", offset_of!(KfdHsaMemoryExceptionData, gpu_id)),
            ("mem_exc_data.ErrorType", offset_of!(KfdHsaMemoryExceptionData, error_type)),
            ("hw_exc_data", size_of::<KfdHsaHwExceptionData>()),
            ("sig_evt_data", size_of::<KfdHsaSignalEventData>()),
            ("kfd_event_data", size_of::<KfdEventData>()),
            ("kfd_event_data.memory_exception_data", offset_of!(KfdEventData, payload)),
            ("kfd_event_data.hw_exception_data", offset_of!(KfdEventData, payload)),
            ("kfd_event_data.signal_event_data", offset_of!(KfdEventData, payload)),
            ("kfd_event_data.kfd_event_data_ext", offset_of!(KfdEventData, kfd_event_data_ext)),
            ("kfd_event_data.event_id", offset_of!(KfdEventData, event_id)),
            ("kfd_event_data.pad", offset_of!(KfdEventData, pad)),
            ("wait_events_args", size_of::<KfdIoctlWaitEventsArgs>()),
            ("wait_events.events_ptr", offset_of!(KfdIoctlWaitEventsArgs, events_ptr)),
            ("wait_events.num_events", offset_of!(KfdIoctlWaitEventsArgs, num_events)),
            ("wait_events.wait_for_all", offset_of!(KfdIoctlWaitEventsArgs, wait_for_all)),
            ("wait_events.timeout", offset_of!(KfdIoctlWaitEventsArgs, timeout)),
            ("wait_events.wait_result", offset_of!(KfdIoctlWaitEventsArgs, wait_result)),
            ("get_tile_config_args", size_of::<KfdIoctlGetTileConfigArgs>()),
            ("tile.tile_config_ptr", offset_of!(KfdIoctlGetTileConfigArgs, tile_config_ptr)),
            ("tile.macro_tile_config_ptr", offset_of!(KfdIoctlGetTileConfigArgs, macro_tile_config_ptr)),
            ("tile.num_tile_configs", offset_of!(KfdIoctlGetTileConfigArgs, num_tile_configs)),
            ("tile.num_macro_tile_configs", offset_of!(KfdIoctlGetTileConfigArgs, num_macro_tile_configs)),
            ("tile.gpu_id", offset_of!(KfdIoctlGetTileConfigArgs, gpu_id)),
            ("tile.gb_addr_config", offset_of!(KfdIoctlGetTileConfigArgs, gb_addr_config)),
            ("tile.num_banks", offset_of!(KfdIoctlGetTileConfigArgs, num_banks)),
            ("tile.num_ranks", offset_of!(KfdIoctlGetTileConfigArgs, num_ranks)),
            ("svm_attribute", size_of::<KfdIoctlSvmAttribute>()),
            ("svm_attr.type", offset_of!(KfdIoctlSvmAttribute, attr_type)),
            ("svm_attr.value", offset_of!(KfdIoctlSvmAttribute, value)),
            ("svm_args", size_of::<KfdIoctlSvmArgs>()),
            ("svm.start_addr", offset_of!(KfdIoctlSvmArgs, start_addr)),
            ("svm.size", offset_of!(KfdIoctlSvmArgs, size)),
            ("svm.op", offset_of!(KfdIoctlSvmArgs, op)),
            ("svm.nattr", offset_of!(KfdIoctlSvmArgs, nattr)),
            ("svm.attrs", size_of::<KfdIoctlSvmArgs>()),
            ("available_memory_args", size_of::<KfdIoctlGetAvailableMemoryArgs>()),
            ("set_xnack_mode_args", size_of::<KfdIoctlSetXnackModeArgs>()),
        ];

        let rust_ioc: &[(&str, u64)] = &[
            ("AMDKFD_IOC_GET_VERSION", AMDKFD_IOC_GET_VERSION),
            ("AMDKFD_IOC_CREATE_QUEUE", AMDKFD_IOC_CREATE_QUEUE),
            ("AMDKFD_IOC_DESTROY_QUEUE", AMDKFD_IOC_DESTROY_QUEUE),
            ("AMDKFD_IOC_SET_MEMORY_POLICY", AMDKFD_IOC_SET_MEMORY_POLICY),
            ("AMDKFD_IOC_CREATE_EVENT", AMDKFD_IOC_CREATE_EVENT),
            ("AMDKFD_IOC_DESTROY_EVENT", AMDKFD_IOC_DESTROY_EVENT),
            ("AMDKFD_IOC_SET_EVENT", AMDKFD_IOC_SET_EVENT),
            ("AMDKFD_IOC_RESET_EVENT", AMDKFD_IOC_RESET_EVENT),
            ("AMDKFD_IOC_WAIT_EVENTS", AMDKFD_IOC_WAIT_EVENTS),
            ("AMDKFD_IOC_SET_SCRATCH_BACKING_VA", AMDKFD_IOC_SET_SCRATCH_BACKING_VA),
            ("AMDKFD_IOC_GET_TILE_CONFIG", AMDKFD_IOC_GET_TILE_CONFIG),
            ("AMDKFD_IOC_GET_PROCESS_APERTURES_NEW", AMDKFD_IOC_GET_PROCESS_APERTURES_NEW),
            ("AMDKFD_IOC_ACQUIRE_VM", AMDKFD_IOC_ACQUIRE_VM),
            ("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU", AMDKFD_IOC_ALLOC_MEMORY_OF_GPU),
            ("AMDKFD_IOC_FREE_MEMORY_OF_GPU", AMDKFD_IOC_FREE_MEMORY_OF_GPU),
            ("AMDKFD_IOC_MAP_MEMORY_TO_GPU", AMDKFD_IOC_MAP_MEMORY_TO_GPU),
            ("AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU", AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU),
            ("AMDKFD_IOC_SVM", AMDKFD_IOC_SVM),
            ("AMDKFD_IOC_SET_XNACK_MODE", AMDKFD_IOC_SET_XNACK_MODE),
            ("AMDKFD_IOC_AVAILABLE_MEMORY", AMDKFD_IOC_AVAILABLE_MEMORY),
            ("KFD_IOC_QUEUE_TYPE_COMPUTE_AQL", u64::from(KFD_IOC_QUEUE_TYPE_COMPUTE_AQL)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_VRAM", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_VRAM)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_GTT", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_GTT)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_USERPTR", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_USERPTR)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_COHERENT", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_COHERENT)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT)),
            ("KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS", u64::from(KFD_IOC_ALLOC_MEM_FLAGS_CONTIGUOUS)),
        ];

        let mut verified = 0usize;
        for line in out.lines() {
            let mut parts = line.split_whitespace();
            let kind = parts.next().unwrap();
            let name = parts.next().unwrap();
            let val: u64 = parts.next().unwrap().parse().unwrap();
            match kind {
                "SZ" | "OFF" => {
                    let (_, expected) = rust_sz_off
                        .iter()
                        .find(|(k, _)| *k == name)
                        .unwrap_or_else(|| panic!("missing Rust entry for {kind} {name}"));
                    assert_eq!(*expected as u64, val, "mismatch on {kind} {name}");
                    verified += 1;
                }
                "IOC" => {
                    let (_, expected) = rust_ioc
                        .iter()
                        .find(|(k, _)| *k == name)
                        .unwrap_or_else(|| panic!("missing Rust entry for {kind} {name}"));
                    assert_eq!(*expected, val, "mismatch on {kind} {name}");
                    verified += 1;
                }
                _ => panic!("unexpected line: {line}"),
            }
        }
        assert_eq!(verified, rust_sz_off.len() + rust_ioc.len());
    }
}
